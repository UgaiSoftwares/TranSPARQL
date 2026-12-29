package com.fujitsu.labs.transe

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import org.apache.jena.graph.compose.Union
import org.apache.jena.rdf.model.Model
import org.apache.jena.rdf.model.ModelFactory
import org.apache.jena.sparql.graph.GraphReadOnly
import java.util.concurrent.atomic.AtomicInteger

/**
 * Combines an RDF graph with predictions from a trained embedding.
 * The synchronous constructor computes predictions on the caller's thread.
 * Coroutine callers can use [create] to compute the predictions in parallel.
 */
class ExtendedModel private constructor(
    model0: Model,
    predictions: List<Prediction>,
    copySource: Boolean,
    val confidenceMode: Boolean,
    checkActive: () -> Unit,
) {
    private data class Prediction(
        val exp: Exp,
        val scores: Map<String, Float>,
    )

    constructor(transE: Embedding, model0: Model, expList: MutableList<Exp>) :
        this(model0, expList.map { predict(transE, it) }, true, transE.usesPredictionConfidence, {})

    companion object {
        private const val MAX_SEARCH_PARALLELISM = 8

        /**
         * A configured parallelism also lets workers divide a large candidate scan.
         * With copySource=false, keep the source open and unchanged while using the read-only result.
         */
        @JvmOverloads
        suspend fun create(
            transE: Embedding,
            model0: Model,
            expList: List<Exp>,
            parallelism: Int = transE.searchParallelism,
            copySource: Boolean = true,
        ): ExtendedModel = createWithModels(model0, expList, parallelism, copySource) { transE }

        internal suspend fun createWithModels(
            model0: Model,
            expList: List<Exp>,
            parallelism: Int,
            copySource: Boolean,
            selectModel: (Exp) -> Embedding,
        ): ExtendedModel =
            coroutineScope {
                require(parallelism in 1..MAX_SEARCH_PARALLELISM) {
                    "Search parallelism must be between 1 and $MAX_SEARCH_PARALLELISM"
                }
                val expressions = expList.toList()
                val embeddings = expressions.map(selectModel)
                val confidenceMode = embeddings.firstOrNull()?.usesPredictionConfidence ?: false
                require(embeddings.all { it.usesPredictionConfidence == confidenceMode }) {
                    "Use the same prediction score mode for all models in a query"
                }
                val predictions = arrayOfNulls<Prediction>(expressions.size)
                val next = AtomicInteger()
                val workerCount = minOf(expressions.size, parallelism, Runtime.getRuntime().availableProcessors())
                coroutineScope {
                    repeat(workerCount) {
                        launch(Dispatchers.Default) {
                            while (true) {
                                ensureActive()
                                val index = next.getAndIncrement()
                                if (index >= expressions.size) break
                                val scanWorkers = parallelism / workerCount
                                val expression = expressions[index]
                                predictions[index] =
                                    predict(embeddings[index], expression, scanWorkers) { ensureActive() }
                            }
                        }
                    }
                }
                ensureActive()
                ExtendedModel(model0, predictions.map { checkNotNull(it) }, copySource, confidenceMode) { ensureActive() }
            }

        private fun predict(
            embedding: Embedding,
            exp: Exp,
            parallelism: Int = 1,
            checkActive: () -> Unit = {},
        ): Prediction {
            val scores = embedding.predict(exp.head, exp.relation, exp.tail, exp.varLocation, exp.score, parallelism, checkActive)
            return Prediction(exp, scores)
        }
    }

    /** Candidates shared by all occurrences of a variable, ranked by their weakest score. */
    val predictMap: Map<String, Map<String, Float>> =
        predictions.fold(linkedMapOf()) { scores, prediction ->
            checkActive()
            val name = prediction.exp.valName
            val previous = scores[name]
            scores[name] =
                if (previous == null) {
                    prediction.scores
                } else {
                    previous.entries
                        .mapNotNull { (candidate, score) ->
                            checkActive()
                            prediction.scores[candidate]?.let {
                                candidate to if (confidenceMode) minOf(score, it) else maxOf(score, it)
                            }
                        }.sortedWith { first, second ->
                            if (confidenceMode) second.second.compareTo(first.second) else first.second.compareTo(second.second)
                        }.toMap()
                }
            scores
        }

    val model: Model

    init {
        val additions = ModelFactory.createDefaultModel()
        if (copySource) additions.add(model0)
        for ((exp, scores) in predictions) {
            checkActive()
            for (candidate in scores.keys) {
                checkActive()
                val head = additions.createResource(if (exp.varLocation == "head") candidate else exp.head)
                val relation = additions.createProperty(if (exp.varLocation == "relation") candidate else exp.relation)
                val tail = additions.createResource(if (exp.varLocation == "tail") candidate else exp.tail)
                head.addProperty(relation, tail)
            }
        }
        model =
            if (copySource) {
                additions
            } else {
                val union =
                    object : Union(additions.graph, model0.graph) {
                        override fun close() {
                            additions.close()
                            closed = true
                        }
                    }
                ModelFactory.createModelForGraph(GraphReadOnly(union))
            }
    }
}
