package com.fujitsu.labs.transe

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.rules.TemporaryFolder
import org.nd4j.linalg.factory.Nd4j
import java.io.ObjectOutputStream
import java.util.Properties
import java.util.concurrent.CyclicBarrier
import java.util.concurrent.TimeUnit
import kotlin.math.sqrt

class TransETest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    private fun singleBatchWith(vararg overrides: Pair<String, String>): TransE {
        val properties = Properties()
        ClassLoader.getSystemResourceAsStream("transe-single-batch.properties").use { properties.load(it) }
        for ((key, value) in overrides) properties.setProperty(key, value)
        val file = tempFolder.newFile()
        file.outputStream().use { properties.store(it, null) }
        return TransE(file.path)
    }

    @org.junit.Test
    fun restoresSavedDistanceAndTrainingFacts() {
        val transE = singleBatchWith("l1Flag" to "false", "nepoch" to "0")
        val test = listOf(Triple("A", "B", "r"))
        transE.prepare(listOf("A", "B"), listOf("r"), listOf(Triple("A", "A", "r"), Triple("B", "B", "r")))
        transE.train(
            arrayOf(floatArrayOf(1.0f, 0.0f), floatArrayOf(0.0f, 1.0f)),
            arrayOf(floatArrayOf(0.0f, 0.0f)),
        )
        val file = tempFolder.newFile()
        transE.saveVectors(file.path)
        val restored = TransE().apply { loadVectors(file.path) }

        assertEquals(sqrt(2.0f), restored.predictTail0("A", "r").getValue("B"), 1e-6f)
        assertEquals(transE.predictHead0("r", "B"), restored.predictHead0("r", "B"))
        assertEquals(transE.predictRelation0("A", "B"), restored.predictRelation0("A", "B"))
        assertEquals(transE.evaluate(test), restored.evaluate(test))
        assertEquals(2.0f, restored.evaluate(test).raw.meanRank, 0.0f)
        assertEquals(1.0f, restored.evaluate(test).filtered.meanRank, 0.0f)
    }

    @org.junit.Test
    fun rejectsLegacyFp64VectorFiles() {
        val file = tempFolder.newFile()
        ObjectOutputStream(file.outputStream()).use { output ->
            output.writeObject(arrayOf(doubleArrayOf(1.0, 0.0), doubleArrayOf(0.0, 1.0)))
            output.writeObject(arrayOf(doubleArrayOf(0.0, 0.0)))
            output.writeObject(linkedMapOf(0 to "A", 1 to "B"))
            output.writeObject(linkedMapOf(0 to "r"))
        }
        val error = assertThrows(IllegalArgumentException::class.java) { TransE().loadVectors(file.path) }
        assertTrue(error.message.orEmpty().contains("Only FP32"))
    }

    @org.junit.Test
    fun repeatsInitializationAndSamplingWithTheSameSeed() {
        val entities = listOf("A", "B", "C", "D")
        val relations = listOf("r", "s")
        val triples =
            listOf(
                Triple("A", "B", "r"),
                Triple("A", "C", "r"),
                Triple("C", "D", "r"),
                Triple("B", "D", "s"),
                Triple("C", "A", "s"),
            )
        val first =
            singleBatchWith("seed" to "123", "batchSize" to "2", "nepoch" to "4")
                .prepare(entities, relations, triples)
        first.run()
        val snapshot = first.entityVec.map { it.toList() }
        val scores = first.predictRelation0("A", "B")

        first.run()
        assertEquals(snapshot, first.entityVec.map { it.toList() })
        assertEquals(scores, first.predictRelation0("A", "B"))

        val second =
            singleBatchWith("seed" to "123", "batchSize" to "2", "nepoch" to "4")
                .prepare(entities, relations, triples)
        second.run()
        assertEquals(snapshot, second.entityVec.map { it.toList() })
        assertEquals(scores, second.predictRelation0("A", "B"))
    }

    @org.junit.Test
    fun restoresBestValidationCheckpoint() {
        val transE = singleBatchWith("nepoch" to "5")
        transE.prepare(
            listOf("A", "B"),
            listOf("r"),
            listOf(Triple("A", "A", "r"), Triple("A", "B", "r"), Triple("B", "B", "r")),
        )
        transE.train(
            arrayOf(floatArrayOf(1.0f, 0.0f), floatArrayOf(0.0f, 1.0f)),
            arrayOf(floatArrayOf(0.0f, 0.0f)),
            validation = listOf(Triple(1, 0, 0)),
            patience = 1,
        )

        val length = sqrt(1.2f * 1.2f + 0.2f * 0.2f)
        assertArrayEquals(floatArrayOf(1.2f / length, -0.2f / length), transE.entityVec[0], 1e-6f)
    }

    @org.junit.Test
    fun usesEuclideanNormGradient() {
        val transE = singleBatchWith("l1Flag" to "false")
        transE.prepare(
            listOf("A", "B"),
            listOf("r"),
            listOf(Triple("A", "A", "r"), Triple("A", "B", "r"), Triple("B", "B", "r")),
        )
        val relation = floatArrayOf(0.0f, 0.0f)
        transE.train(arrayOf(floatArrayOf(1.0f, 0.0f), floatArrayOf(0.0f, 1.0f)), arrayOf(relation))

        val update = 0.2f / sqrt(2.0f)
        assertArrayEquals(floatArrayOf(-update, update), relation, 1e-6f)
    }

    @org.junit.Test
    fun evaluatesRawAndFilteredRanks() {
        val transE = TransE(ClassLoader.getSystemResource("transe-single-batch.properties").path)
        transE.prepare(listOf("A", "B", "C"), listOf("r"), emptyList())
        transE.train(
            arrayOf(floatArrayOf(1.0f, 0.0f), floatArrayOf(0.0f, 1.0f), floatArrayOf(-1.0f, 0.0f)),
            arrayOf(floatArrayOf(0.0f, 0.0f)),
        )

        val result =
            transE.evaluate(
                listOf(Triple("A", "B", "r")),
                listOf(Triple("A", "A", "r"), Triple("B", "B", "r")),
            )
        assertEquals(TransE.RankingMetrics(2.5f, 1.0f), result.raw)
        assertEquals(TransE.RankingMetrics(1.5f, 1.0f), result.filtered)
        val test = listOf(Triple("A", "B", "r"), Triple("C", "B", "r"), Triple("A", "C", "r"))
        val known = listOf(Triple("A", "A", "r"), Triple("B", "B", "r"))
        val sequential = transE.evaluate(test, known, parallelism = 1)
        assertEquals(sequential, transE.evaluate(test, known))
        assertEquals(sequential, runBlocking { transE.evaluateParallel(test, known, parallelism = 2) })
    }

    @org.junit.Test(timeout = 10000)
    fun defaultEvaluationFinishesWhenCallerWorkersAreOccupied() {
        val transE = singleBatchWith("nepoch" to "0", "seed" to "1")
        transE.prepare(listOf("A", "B", "C"), listOf("r"), emptyList()).run()
        val test = listOf(Triple("A", "B", "r"), Triple("B", "C", "r"))
        val expected = transE.evaluate(test, parallelism = 1)
        val barrier = CyclicBarrier(2)

        runBlocking {
            List(2) {
                async(Dispatchers.Default) {
                    barrier.await(5, TimeUnit.SECONDS)
                    assertEquals(expected, transE.evaluate(test))
                }
            }.awaitAll()
        }
    }

    @org.junit.Test
    fun preparingSmallerGraphReplacesTrainedState() {
        val transE = TransE(ClassLoader.getSystemResource("transe-single-batch.properties").path)
        transE
            .prepare(
                listOf("A", "B", "C"),
                listOf("r", "s"),
                listOf(Triple("C", "B", "s")),
            ).run()
        transE.predictTail0("C", "s")

        transE.prepare(listOf("X"), listOf("t"), listOf(Triple("X", "X", "t"))).run()

        assertEquals(setOf("X"), transE.predictTail0("X", "t").keys)
        assertEquals(setOf("t"), transE.predictRelation0("X", "X").keys)
    }

    @org.junit.Test
    fun appliesSummedGradientFromOneBatch() {
        val transE = TransE(ClassLoader.getSystemResource("transe-single-batch.properties").path)
        transE.prepare(
            listOf("A", "B"),
            listOf("r"),
            listOf(Triple("A", "A", "r"), Triple("A", "B", "r"), Triple("B", "B", "r")),
        )
        // B-r-A is the only possible negative and is shared by both self-loops.
        val relation = floatArrayOf(0.0f, 0.0f)
        transE.train(arrayOf(floatArrayOf(1.0f, 0.0f), floatArrayOf(0.0f, 1.0f)), arrayOf(relation))

        val length = sqrt(1.2f * 1.2f + 0.2f * 0.2f)
        assertArrayEquals(floatArrayOf(1.2f / length, -0.2f / length), transE.entityVec[0], 1e-6f)
        assertArrayEquals(floatArrayOf(-0.2f / length, 1.2f / length), transE.entityVec[1], 1e-6f)
        assertArrayEquals(floatArrayOf(-0.2f, 0.2f), relation, 1e-6f)
    }

    @org.junit.Test
    fun usesTrainingDistanceForAllPredictionPositions() {
        for ((params, expected) in listOf(
            "params0.properties" to linkedMapOf("C" to 1.5f, "B" to 2.0f),
            "params1.properties" to linkedMapOf("B" to sqrt(2.0f), "C" to 1.5f),
        )) {
            val transE = TransE(ClassLoader.getSystemResource(params).path)
            val vectors =
                mapOf(
                    "A" to Nd4j.create(floatArrayOf(0.0f, 0.0f)),
                    "B" to Nd4j.create(floatArrayOf(1.0f, 1.0f)),
                    "C" to Nd4j.create(floatArrayOf(1.5f, 0.0f)),
                )
            transE.entityNdMap0 = vectors
            transE.relationNdMap0 = vectors
            val predictions =
                listOf(
                    transE.predictTail0("A", "A"),
                    transE.predictHead0("A", "A"),
                    transE.predictRelation0("A", "A"),
                )
            for (scores in predictions) {
                assertEquals(listOf("A") + expected.keys, scores.keys.toList())
                for ((candidate, distance) in expected) {
                    assertEquals(distance, scores.getValue(candidate), 1e-6f)
                }
            }
        }
    }

    @org.junit.Test(timeout = 5000)
    fun trainingFinishesWhenNeitherEndpointCanBeReplaced() {
        val transE = TransE(ClassLoader.getSystemResource("params0.properties").path)
        transE.prepare(listOf("A"), listOf("r"), listOf(Triple("A", "A", "r"))).run()

        val entity = transE.entityVec.single()
        assertEquals(1.0f, entity.fold(0f) { total, value -> total + value * value }, 1e-6f)
    }

    @org.junit.Test
    fun trainsSmallGraphWithDefaultBatchCount() {
        val transE = TransE()
        val entities = listOf("A", "B", "C", "D")
        val relations = listOf("r1", "r2")
        val triples = listOf(Triple("A", "B", "r1"), Triple("A", "C", "r1"), Triple("A", "D", "r2"))
        transE.prepare(entities, relations, triples).run()

        val scores = transE.predictTail0("A", "r2")
        assertEquals(entities.toSet(), scores.keys)
        assertTrue(scores.values.all { it.isFinite() })
        assertEquals(scores.values.sorted(), scores.values.toList())
        transE.entityVec.forEach { entity ->
            assertEquals(1.0f, entity.fold(0f) { total, value -> total + value * value }, 1e-6f)
        }
    }

    @org.junit.Test
    fun filtersRankedPredictionsForBothTrainingDistances() {
        val csv = LoadCSV(ClassLoader.getSystemResource("graph.csv").path)
        val query = LoadQuery(ClassLoader.getSystemResource("query.csv").path)
        val exp = query.exps[0]
        val tail = "http://ex.com/D"

        for (params in listOf("params0.properties", "params1.properties")) {
            val transE = TransE(ClassLoader.getSystemResource(params).path)
            transE.prepare(csv.entities, csv.relations, csv.triples).run()

            val tails = transE.predictTail0(exp.head, exp.relation)
            val heads = transE.predictHead0(exp.relation, tail)
            val relations = transE.predictRelation0(exp.head, tail)
            assertEquals(csv.entities.toSet(), tails.keys)
            assertEquals(csv.entities.toSet(), heads.keys)
            assertEquals(csv.relations.toSet(), relations.keys)

            for ((location, scores) in listOf("tail" to tails, "head" to heads, "relation" to relations)) {
                assertTrue(scores.values.all { it.isFinite() })
                assertEquals(scores.values.sorted(), scores.values.toList())
                val threshold = scores.values.last()
                val filtered = transE.predict(exp.head, exp.relation, tail, location, threshold)
                assertEquals(scores.filterValues { it < threshold }, filtered)
            }
        }
    }
}
