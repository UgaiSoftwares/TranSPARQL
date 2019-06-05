package com.fujitsu.labs.transe

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import mu.KotlinLogging
import org.apache.jena.rdf.model.Model
import org.apache.jena.rdf.model.ModelFactory

/**
 * 予測結果で拡張したRDFモデル.
 *
 * @param transE 予測モデル.
 * @param model0 拡張対象のRDFモデル.
 * @param expList 予測式のリスト.
 */
class ExtendedModel(transE: TransE, model0: Model, expList: MutableSet<Exp>) {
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
        logger.debug("Start Predictions...")
        model = ModelFactory.createDefaultModel().add(model0)
        predictMap = mutableMapOf()
        runBlocking {
            expList.forEach { exp ->
                launch(Dispatchers.Default) {
                    logger.info("Start(${exp.valName})")
                    predictMap[exp.valName] = transE.predict(exp.head, exp.relation, exp.tail, exp.varLocation, exp.score)
                    logger.info("End(${exp.valName})")
                }
            }
        }
        logger.debug("End Predictions...")
        expList.forEach { exp ->
            if (exp.varLocation.equals("tail")) {
                val head = fixURI(exp.head)
                val relation = fixURI(exp.relation)
                predictMap[exp.valName]!!.forEach {
                    val tail = fixURI(it.key)
                    model.createResource(head).addProperty(model.createProperty(relation), model.createResource(tail))
                }
            } else if (exp.varLocation.equals("head")) {
                val tail = fixURI(exp.tail)
                val relation = fixURI(exp.relation)
                predictMap[exp.valName]!!.forEach {
                    val head = fixURI(it.key)
                    model.createResource(head).addProperty(model.createProperty(relation), model.createResource(tail))
                }
            } else if (exp.varLocation.equals("relation")) {
                val head = fixURI(exp.head)
                val tail = fixURI(exp.tail)
                predictMap[exp.valName]!!.forEach {
                    val relation = fixURI(it.key)
                    model.createResource(head).addProperty(model.createProperty(relation), model.createResource(tail))
                }
            }
        }
    }

    private fun fixURI(str: String) : String {
//        if (!str.startsWith("http")) {
//            return "http://ex.com/" + str
//        } else {
            return str
//        }
    }
}