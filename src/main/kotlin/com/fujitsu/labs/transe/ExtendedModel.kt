package com.fujitsu.labs.transe

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import org.apache.jena.rdf.model.Model
import org.apache.jena.rdf.model.ModelFactory
import java.util.concurrent.atomic.AtomicInteger

/**
 * Copies an RDF graph and adds the predictions from a trained embedding.
 * The synchronous constructor computes predictions on the caller's thread.
 * Coroutine callers can use [create] to compute the predictions in parallel.
 */
class ExtendedModel private constructor(
    model0: Model,
    predictions: List<Prediction>,
    checkActive: () -> Unit,
) {
    private data class Prediction(
        val exp: Exp,
        val scores: Map<String, Double>,
    )

    constructor(transE: Embedding, model0: Model, expList: MutableList<Exp>) :
        this(model0, expList.map { predict(transE, it) }, {})

    companion object {
        /** Computes predictions with a bounded number of workers, then adds their triples to a graph copy. */
        suspend fun create(
            transE: Embedding,
            model0: Model,
            expList: List<Exp>,
        ): ExtendedModel =
            coroutineScope {
                val expressions = expList.toList()
                val predictions = arrayOfNulls<Prediction>(expressions.size)
                val next = AtomicInteger()
                val workerCount = minOf(expressions.size, Runtime.getRuntime().availableProcessors())
                coroutineScope {
                    repeat(workerCount) {
                        launch(Dispatchers.Default) {
                            while (true) {
                                ensureActive()
                                val index = next.getAndIncrement()
                                if (index >= expressions.size) break
                                predictions[index] = predict(transE, expressions[index]) { ensureActive() }
                            }
                        }
                    }
                }
                ensureActive()
                ExtendedModel(model0, predictions.map { checkNotNull(it) }) { ensureActive() }
            }

        private fun predict(
            embedding: Embedding,
            exp: Exp,
            checkActive: () -> Unit = {},
        ): Prediction = Prediction(exp, embedding.predict(exp.head, exp.relation, exp.tail, exp.varLocation, exp.score, checkActive))
    }

    /** Candidates shared by all occurrences of a variable, ranked by their largest distance. */
    val predictMap: Map<String, Map<String, Double>> =
        predictions.fold(linkedMapOf()) { scores, prediction ->
            checkActive()
            val name = prediction.exp.valName
            val previous = scores[name]
            scores[name] =
                if (previous == null) {
                    prediction.scores
                } else {
                    previous.entries
                        .mapNotNull { (candidate, distance) ->
                            checkActive()
                            prediction.scores[candidate]?.let { candidate to maxOf(distance, it) }
                        }.sortedBy { it.second }
                        .toMap()
                }
            scores
        }

    val model: Model = ModelFactory.createDefaultModel().add(model0)

    init {
        for ((exp, scores) in predictions) {
            checkActive()
            for (candidate in scores.keys) {
                checkActive()
                val head = model.createResource(if (exp.varLocation == "head") candidate else exp.head)
                val relation = model.createProperty(if (exp.varLocation == "relation") candidate else exp.relation)
                val tail = model.createResource(if (exp.varLocation == "tail") candidate else exp.tail)
                head.addProperty(relation, tail)
            }
        }
    }
}
