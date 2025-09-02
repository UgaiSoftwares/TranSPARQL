package com.fujitsu.labs.transe

import io.github.oshai.kotlinlogging.KotlinLogging
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.runBlocking
import org.apache.jena.rdf.model.Model
import org.apache.jena.rdf.model.ModelFactory

/**
 * Represents an RDF model extended with prediction results.
 *
 * This class takes an existing RDF model and a list of prediction results (`Exp`), uses the provided embedding model
 * (`Embedding`) to generate predictions, and augments the RDF model with these predicted triples.
 *
 * @property transE The embedding model used for making predictions.
 * @property model0 The original RDF model to be extended.
 * @property expList The mutable list of prediction targets (triples to be predicted and added).
 * @constructor Initializes the extended model by running predictions and updating the RDF model accordingly.
 */
class ExtendedModel(
    /**
     * The embedding model used for making predictions.
     */
    private val transE: Embedding,
    /**
     * The original RDF model to be extended.
     */
    private val model0: Model,
    /**
     * The mutable list of prediction targets (triples to be predicted and added).
     */
    private val expList: MutableList<Exp>,
) {
    /**
     * Logger for debugging and monitoring the prediction and model extension process.
     */
    private val logger = KotlinLogging.logger {}

    /**
     * 拡張されたモデル
     */
    val model: Model

    /**
     * 予測結果のマップ
     */
    val predictMap: Map<String, Map<String, Double>>

    init {
        logger.debug { "Start Predictions..." }
        model = ModelFactory.createDefaultModel().add(model0)
        predictMap =
            runBlocking {
                expList
                    .map { exp ->
                        async(Dispatchers.Default) {
                            logger.warn { "Start(${exp.valName})" }
                            val predict = transE.predict(exp.head, exp.relation, exp.tail, exp.varLocation, exp.score)
                            logger.warn { "End(${exp.valName})" }
                            exp.valName to predict
                        }
                    }.awaitAll()
                    .toMap()
            }
        logger.debug { "End Predictions..." }
        expList.forEach { exp ->
            if (exp.varLocation.equals("tail")) {
                val headResource = model.createResource(fixURI(exp.head))
                val relationProperty = model.createProperty(fixURI(exp.relation))
                predictMap[exp.valName]?.forEach { (tailKey, _) ->
                    val tailResource = model.createResource(fixURI(tailKey))
                    headResource.addProperty(relationProperty, tailResource)
                }
            } else if (exp.varLocation.equals("head")) {
                val tailResource = model.createResource(fixURI(exp.tail))
                val relationProperty = model.createProperty(fixURI(exp.relation))
                predictMap[exp.valName]?.forEach { (headKey, _) ->
                    val headResource = model.createResource(fixURI(headKey))
                    headResource.addProperty(relationProperty, tailResource)
                }
            } else if (exp.varLocation.equals("relation")) {
                val headResource = model.createResource(fixURI(exp.head))
                val tailResource = model.createResource(fixURI(exp.tail))
                predictMap[exp.valName]?.forEach { (relationKey, _) ->
                    val relationProperty = model.createProperty(fixURI(relationKey))
                    headResource.addProperty(relationProperty, tailResource)
                }
            }
        }
    }

    /**
     * Returns the URI string for a given input string.
     *
     * This method currently returns the input string unchanged, but can be overridden or modified to apply URI
     * normalization or transformation as needed.
     *
     * @param str The input string to be converted or fixed as a URI.
     * @return The resulting URI string.
     */
    private fun fixURI(str: String): String = str
}
