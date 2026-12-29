package com.fujitsu.labs.transe

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.runBlocking
import org.apache.jena.query.QueryExecutionFactory
import org.apache.jena.query.QueryFactory
import org.apache.jena.rdf.model.ModelFactory
import org.apache.jena.shared.AddDeniedException
import org.assertj.core.api.Assertions.assertThat
import org.junit.Assert.assertThrows
import org.nd4j.linalg.factory.Nd4j
import java.util.concurrent.CyclicBarrier
import java.util.concurrent.TimeUnit

class ExtendedModelTest {
    private fun distanceModel(): TransE = TransE().also { it.configurePredictionScoreMode("distance") }

    @org.junit.Test
    fun parallelCandidateScanPreservesScoresThresholdAndTieOrder() {
        val embedding =
            distanceModel().apply {
                entityNdMap0 = (0 until 2048).associate { "urn:e$it" to Nd4j.create(floatArrayOf((it % 3).toFloat())) }
                relationNdMap0 = mapOf("urn:r" to Nd4j.create(floatArrayOf(0f)))
            }
        val expressions = listOf(Exp("urn:e0", "urn:r", "X", "X", "tail", 2f))
        val source = ModelFactory.createDefaultModel()
        val head = source.createResource("urn:e0")
        val relation = source.createProperty("urn:r")
        source.add(head, relation, head)
        val sequential = runBlocking { ExtendedModel.create(embedding, source, expressions, parallelism = 1) }
        val parallel = runBlocking { ExtendedModel.create(embedding, source, expressions, parallelism = 2, copySource = false) }

        assertThat(parallel.predictMap.getValue("X").entries)
            .containsExactlyElementsOf(sequential.predictMap.getValue("X").entries)
        assertThat(parallel.model.listStatements().toList())
            .containsExactlyInAnyOrderElementsOf(sequential.model.listStatements().toList())
        assertThrows(AddDeniedException::class.java) { parallel.model.add(head, relation, head) }
        parallel.model.close()
        assertThat(source.size()).isEqualTo(1L)
    }

    @org.junit.Test
    fun repeatedVariableDoesNotReuseAnotherExpressionsCandidates() {
        val embedding =
            distanceModel().apply {
                entityNdMap0 =
                    mapOf(
                        "urn:a" to Nd4j.create(floatArrayOf(0.0f)),
                        "urn:b" to Nd4j.create(floatArrayOf(2.0f)),
                    )
                relationNdMap0 = mapOf("urn:r" to Nd4j.create(floatArrayOf(0.0f)))
            }
        val expressions =
            mutableListOf(
                Exp("urn:a", "urn:r", "X", "X", "tail", 0.5f),
                Exp("urn:b", "urn:r", "X", "X", "tail", 0.5f),
            )
        val source = ModelFactory.createDefaultModel()
        val synchronous = ExtendedModel(embedding, source, expressions)
        val parallel = runBlocking { ExtendedModel.create(embedding, source, expressions, parallelism = 2) }

        assertThat(parallel.model.isIsomorphicWith(synchronous.model)).isTrue()
        for (result in listOf(synchronous, parallel)) {
            val model = result.model
            val a = model.createResource("urn:a")
            val b = model.createResource("urn:b")
            val r = model.createProperty("urn:r")
            assertThat(model.contains(a, r, a)).isTrue()
            assertThat(model.contains(b, r, b)).isTrue()
            assertThat(model.contains(a, r, b)).isFalse()
            assertThat(result.predictMap.getValue("X")).isEmpty()
        }
    }

    @org.junit.Test
    fun cancellationIsCheckedWhileScoringCandidates() {
        val embedding =
            distanceModel().apply {
                entityNdMap0 = (0 until 32).associate { "urn:e$it" to Nd4j.create(floatArrayOf(it.toFloat())) }
                relationNdMap0 = mapOf("urn:r" to Nd4j.create(floatArrayOf(0.0f)))
            }
        var checks = 0
        assertThrows(CancellationException::class.java) {
            embedding.predict("urn:e0", "urn:r", "X", "tail", Float.POSITIVE_INFINITY) {
                if (++checks == 5) throw CancellationException("test cancellation")
            }
        }
        assertThat(checks).isEqualTo(5)
    }

    @org.junit.Test(timeout = 10000)
    fun preparesTrainsAndPredictsFromDefaultWorkers() {
        val csv = LoadCSV(ClassLoader.getSystemResource("graph.csv").path)
        val query = LoadQuery(ClassLoader.getSystemResource("query.csv").path)
        val predictions = query.exps.map { it.copy(score = Float.POSITIVE_INFINITY) }.toMutableList()
        val barrier = CyclicBarrier(2)

        runBlocking {
            listOf(distanceModel(), TransR().also { it.configurePredictionScoreMode("distance") })
                .map { embedding ->
                    async(Dispatchers.Default) {
                        barrier.await(5, TimeUnit.SECONDS)
                        embedding.prepare(csv.entities, csv.relations, csv.triples).run()
                        barrier.await(5, TimeUnit.SECONDS)
                        val synchronous = ExtendedModel(embedding, csv.model, predictions)
                        val parallel = ExtendedModel.create(embedding, csv.model, predictions, parallelism = 2)
                        assertThat(parallel.predictMap).isEqualTo(synchronous.predictMap)
                        assertThat(parallel.model.isIsomorphicWith(synchronous.model)).isTrue()
                    }
                }.awaitAll()
        }
    }

    @org.junit.Test(timeout = 10000)
    fun predictsMultipleExpressionsWithColdCaches() {
        val csv = LoadCSV(ClassLoader.getSystemResource("graph.csv").path)
        val query = LoadQuery(ClassLoader.getSystemResource("query3.csv").path)
        val transE = distanceModel().prepare(csv.entities, csv.relations, emptyList())
        transE.run()
        val predictions =
            MutableList(12) { index ->
                query.exps[index % query.exps.size].copy(valName = "P$index", score = Float.POSITIVE_INFINITY)
            }

        val model = runBlocking { ExtendedModel.create(transE, csv.model, predictions, parallelism = 8) }
        assertThat(model.predictMap.keys).containsExactlyElementsOf(predictions.map { it.valName })
        for (prediction in predictions) {
            val expected = if (prediction.varLocation == "relation") csv.relations else csv.entities
            assertThat(model.predictMap.getValue(prediction.valName).keys).containsExactlyInAnyOrderElementsOf(expected)
        }
    }

    private fun fixedEmbeddings(csv: LoadCSV): TransE =
        distanceModel().apply {
            entityNdMap0 = csv.entities.associateWith { Nd4j.create(floatArrayOf(0.0f)) }
            relationNdMap0 =
                csv.relations.associateWith {
                    Nd4j.create(floatArrayOf(if (it == "http://ex.com/r2") 0.0f else 2.0f))
                }
        }

    @org.junit.Test
    fun test2() {
        val csv = LoadCSV(ClassLoader.getSystemResource("graph.csv").path)
        val queryObject = LoadQuery(ClassLoader.getSystemResource("query3.csv").path)
        val transE = fixedEmbeddings(csv)
        val predictions = queryObject.exps.map { it.copy(score = 1.1f) }.toMutableList()
        val extendedModel = ExtendedModel(transE, csv.model, predictions)
        val model = extendedModel.model
        val head = model.createResource("http://ex.com/C")
        val relation = model.createProperty("http://ex.com/r2")
        val tail = model.createResource("http://ex.com/A")
        assertThat(model.contains(head, relation, tail)).isTrue()
        assertThat(extendedModel.predictMap.getValue("RELATION").keys).containsExactly("http://ex.com/r2")
    }

    @org.junit.Test
    fun test4() {
        val csv = LoadCSV(ClassLoader.getSystemResource("graph.csv").path)
        val queryObject = LoadQuery(ClassLoader.getSystemResource("query.csv").path)
        val transE = fixedEmbeddings(csv)
        val extendedModel = ExtendedModel(transE, csv.model, queryObject.exps)
        val query = QueryFactory.create(queryObject.getQueryString())

        QueryExecutionFactory.create(query, extendedModel.model).use { execution ->
            val resultSet = execution.execSelect()
            val bindings = mutableListOf<Pair<String, String>>()
            while (resultSet.hasNext()) {
                val row = resultSet.next()
                bindings.add(row.get("TAIL").toString() to row.get("D").toString())
            }
            assertThat(bindings).containsExactlyInAnyOrder(
                "http://aaa.com/B" to "http://aaa.com/D",
                "http://ex.com/B" to "http://ex.com/D",
            )
        }
    }
}
