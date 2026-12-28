package com.fujitsu.labs.transe

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.rules.TemporaryFolder
import org.nd4j.linalg.factory.Nd4j
import java.util.Properties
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
    fun restoresBestValidationCheckpoint() {
        val transE = singleBatchWith("nepoch" to "5")
        transE.prepare(
            listOf("A", "B"),
            listOf("r"),
            listOf(Triple("A", "A", "r"), Triple("A", "B", "r"), Triple("B", "B", "r")),
        )
        transE.train(
            arrayOf(doubleArrayOf(1.0, 0.0), doubleArrayOf(0.0, 1.0)),
            arrayOf(doubleArrayOf(0.0, 0.0)),
            validation = listOf(Triple(1, 0, 0)),
            patience = 1,
        )

        val length = sqrt(1.2 * 1.2 + 0.2 * 0.2)
        assertArrayEquals(doubleArrayOf(1.2 / length, -0.2 / length), transE.entityVec[0], 1e-12)
    }

    @org.junit.Test
    fun usesEuclideanNormGradient() {
        val transE = singleBatchWith("l1Flag" to "false")
        transE.prepare(
            listOf("A", "B"),
            listOf("r"),
            listOf(Triple("A", "A", "r"), Triple("A", "B", "r"), Triple("B", "B", "r")),
        )
        val relation = doubleArrayOf(0.0, 0.0)
        transE.train(arrayOf(doubleArrayOf(1.0, 0.0), doubleArrayOf(0.0, 1.0)), arrayOf(relation))

        val update = 0.2 / sqrt(2.0)
        assertArrayEquals(doubleArrayOf(-update, update), relation, 1e-12)
    }

    @org.junit.Test
    fun evaluatesRawAndFilteredRanks() {
        val transE = TransE(ClassLoader.getSystemResource("transe-single-batch.properties").path)
        transE.prepare(listOf("A", "B", "C"), listOf("r"), emptyList())
        transE.train(
            arrayOf(doubleArrayOf(1.0, 0.0), doubleArrayOf(0.0, 1.0), doubleArrayOf(-1.0, 0.0)),
            arrayOf(doubleArrayOf(0.0, 0.0)),
        )

        val result =
            transE.evaluate(
                listOf(Triple("A", "B", "r")),
                listOf(Triple("A", "A", "r"), Triple("B", "B", "r")),
            )
        assertEquals(TransE.RankingMetrics(2.5, 1.0), result.raw)
        assertEquals(TransE.RankingMetrics(1.5, 1.0), result.filtered)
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
        val relation = doubleArrayOf(0.0, 0.0)
        transE.train(arrayOf(doubleArrayOf(1.0, 0.0), doubleArrayOf(0.0, 1.0)), arrayOf(relation))

        val length = sqrt(1.2 * 1.2 + 0.2 * 0.2)
        assertArrayEquals(doubleArrayOf(1.2 / length, -0.2 / length), transE.entityVec[0], 1e-12)
        assertArrayEquals(doubleArrayOf(-0.2 / length, 1.2 / length), transE.entityVec[1], 1e-12)
        assertArrayEquals(doubleArrayOf(-0.2, 0.2), relation, 1e-12)
    }

    @org.junit.Test
    fun usesTrainingDistanceForAllPredictionPositions() {
        for ((params, expected) in listOf(
            "params0.properties" to linkedMapOf("C" to 1.5, "B" to 2.0),
            "params1.properties" to linkedMapOf("B" to sqrt(2.0), "C" to 1.5),
        )) {
            val transE = TransE(ClassLoader.getSystemResource(params).path)
            val vectors =
                mapOf(
                    "A" to Nd4j.create(doubleArrayOf(0.0, 0.0)),
                    "B" to Nd4j.create(doubleArrayOf(1.0, 1.0)),
                    "C" to Nd4j.create(doubleArrayOf(1.5, 0.0)),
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
                    assertEquals(distance, scores.getValue(candidate), 1e-6)
                }
            }
        }
    }

    @org.junit.Test(timeout = 5000)
    fun trainingFinishesWhenNeitherEndpointCanBeReplaced() {
        val transE = TransE(ClassLoader.getSystemResource("params0.properties").path)
        transE.prepare(listOf("A"), listOf("r"), listOf(Triple("A", "A", "r"))).run()

        val entity = transE.entityVec.single()
        assertEquals(1.0, entity.sumOf { it * it }, 1e-12)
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
            assertEquals(1.0, entity.sumOf { it * it }, 1e-12)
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
