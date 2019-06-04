package com.fujitsu.labs.transe

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import mu.KotlinLogging
import org.apache.jena.rdf.model.Model

/**
 * 予測結果で拡張したRDFモデル.
 */
class ExtendedModel(transE: TransE, val model: Model, expList: MutableSet<Exp>) {
    private val logger = KotlinLogging.logger {}
    val predictMap: Map<String, MutableMap<String, Double>>
    init {
        logger.debug("Start Predictions...")
        predictMap = mutableMapOf()
//                expList.map { exp -> exp.valName to transE.predict(exp.head, exp.relation, exp.tail, exp.varLocation, exp.score) }.toMap()
        runBlocking {
            expList.forEach { exp ->
                launch(Dispatchers.Default) {
                    predictMap[exp.valName] = transE.predict(exp.head, exp.relation, exp.tail, exp.varLocation, exp.score)
                    logger.info("Default(${exp.valName}) : I'm working in thread ${Thread.currentThread().name}")
                }
            }
        }
        logger.debug("End Predictions...")
        expList.forEach { exp ->
            if (exp.varLocation.equals("tail")) {
                var head = exp.head
                if (!head.startsWith("http")) {
                    head = "http://ex.com/" + head
                }
                var relation = exp.relation
                if (!relation.startsWith("http")) {
                    relation = "http://ex.com/" + relation
                }
                predictMap[exp.valName]!!.forEach {
                    var tail = it.key
                    if (!tail.startsWith("http")) {
                        tail = "http://ex.com/" + tail
                    }
                    model.createResource(head).addProperty(model.createProperty(relation), model.createResource(tail))
                }
            } else if (exp.varLocation.equals("head")) {
                var tail = exp.tail
                if (!tail.startsWith("http")) {
                    tail = "http://ex.com/" + tail
                }
                var relation = exp.relation
                if (!relation.startsWith("http")) {
                    relation = "http://ex.com/" + relation
                }
                predictMap[exp.valName]!!.forEach {
                    var head = it.key
                    if (!head.startsWith("http")) {
                        head = "http://ex.com/" + head
                    }
                    model.createResource(head).addProperty(model.createProperty(relation), model.createResource(tail))
                }
            } else if (exp.varLocation.equals("relation")) {
                var head = exp.head
                if (!head.startsWith("http")) {
                    head = "http://ex.com/" + head
                }
                var tail = exp.tail
                if (!tail.startsWith("http")) {
                    tail = "http://ex.com/" + tail
                }
                predictMap[exp.valName]!!.forEach {
                    var relation = it.key
                    if (!relation.startsWith("http")) {
                        relation = "http://ex.com/" + relation
                    }
                    model.createResource(head).addProperty(model.createProperty(relation), model.createResource(tail))
                }
            }
        }
    }
}