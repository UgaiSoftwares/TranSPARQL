package com.fujitsu.labs.transe

import org.apache.jena.graph.Node
import org.apache.jena.graph.Triple
import org.apache.jena.query.Query
import org.apache.jena.query.QueryFactory
import org.apache.jena.sparql.syntax.ElementGroup
import org.apache.jena.sparql.syntax.ElementPathBlock
import org.apache.jena.sparql.syntax.ElementTriplesBlock
import org.apache.jena.sparql.util.ModelUtils

/** Parses a SPARQL SELECT query with TranSPARQL predictors in its outer WHERE group. */
class LoadSparqlQuery(
    source: String,
) {
    private data class Predictor(
        val name: String,
        val threshold: Float,
        val range: IntRange,
    )

    val query: Query
    val exps: List<Exp>

    init {
        val predictors = linkedMapOf<String, Predictor>()
        var prefix = "__transparql_predictor_"
        while (prefix in source) prefix += "_"
        val tagged =
            tokens.replace(source) { token ->
                val name = token.groups["name"]?.value ?: return@replace token.value
                val threshold = token.groups["threshold"]!!.value.toFloat()
                require(threshold.isFinite()) { "The threshold for ??$name must be finite" }
                val tag = "$prefix${predictors.size}"
                predictors[tag] = Predictor(name, threshold, token.range)
                "?$tag"
            }

        val parsed = QueryFactory.create(tagged)
        require(parsed.isSelectType) { "The CLI expects a SPARQL SELECT query" }
        exps = readPredictions(parsed, predictors)

        // Rewrite only the original predictor tokens to preserve projection, aliases and ordinary joins.
        val rewritten = StringBuilder(source)
        for (predictor in predictors.values.toList().asReversed()) {
            rewritten.replace(predictor.range.first, predictor.range.last + 1, "?${predictor.name} ")
        }
        query = if (predictors.isEmpty()) parsed else QueryFactory.create(rewritten.toString())
    }

    private fun readPredictions(
        query: Query,
        predictors: Map<String, Predictor>,
    ): List<Exp> {
        val remaining = predictors.keys.toMutableSet()
        val predictions = mutableListOf<Exp>()

        fun collect(triple: Triple) {
            val (tag, prediction) = extractPrediction(triple, predictors) ?: return
            remaining.remove(tag)
            predictions.add(prediction)
        }
        val group = query.queryPattern as? ElementGroup
        for (element in group?.elements.orEmpty()) {
            when (element) {
                is ElementTriplesBlock -> {
                    element.patternElts().forEachRemaining(::collect)
                }

                is ElementPathBlock -> {
                    element.patternElts().forEachRemaining { path ->
                        if (path.isTriple) {
                            collect(path.asTriple())
                        } else {
                            require(listOf(path.subject, path.`object`).none { it.isVariable && it.name in predictors }) {
                                "Use predictors in simple triples without property paths"
                            }
                        }
                    }
                }
            }
        }
        require(remaining.isEmpty()) { "Use ??variable(threshold) in a simple triple in the outer WHERE group" }
        require(predictions.isEmpty() || !query.hasDatasetDescription()) {
            "Prediction uses the supplied graph without a FROM or FROM NAMED clause"
        }
        return predictions
    }

    private fun extractPrediction(
        triple: Triple,
        predictors: Map<String, Predictor>,
    ): Pair<String, Exp>? {
        val nodes = listOf(triple.subject, triple.predicate, triple.`object`)
        val predicted = nodes.indices.filter { index -> nodes[index].isVariable && nodes[index].name in predictors }
        if (predicted.isEmpty()) return null
        require(predicted.size == 1) { "Use only one predictor per triple" }

        val index = predicted.single()
        val tag = nodes[index].name
        val predictor = predictors.getValue(tag)
        val terms =
            nodes.mapIndexed { position, node ->
                if (position == index) predictor.name else constant(node)
            }
        val location = listOf("head", "relation", "tail")[index]
        return tag to Exp(terms[0], terms[1], terms[2], predictor.name, location, predictor.threshold)
    }

    private fun constant(node: Node): String {
        require(node.isURI || node.isLiteral) { "The other two terms of a prediction triple must be constants" }
        return if (node.isURI) node.uri else ModelUtils.convertGraphNodeToRDFNode(node).toString()
    }

    private companion object {
        // Consume comments, literals and IRIs as whole tokens before looking for prediction variables.
        val tokens =
            Regex(
                """\\[\s\S]|#[^\r\n]*|<[^<>"{}|^`\\\p{Cntrl} ]*>|""" +
                    """\"\"\"(?:\\[\s\S]|(?!\"\"\")[\s\S])*?\"\"\"|'''(?:\\[\s\S]|(?!''')[\s\S])*?'''|""" +
                    """"(?:\\[\s\S]|[^"\\\r\n])*"|'(?:\\[\s\S]|[^'\\\r\n])*'|""" +
                    """\?\?(?<name>[\p{L}\p{N}_][\p{L}\p{N}\p{M}_·‿⁀]*)\s*""" +
                    """\(\s*(?<threshold>[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)\s*\)""",
            )
    }
}
