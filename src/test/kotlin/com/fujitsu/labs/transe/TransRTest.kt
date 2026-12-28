package com.fujitsu.labs.transe

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.nd4j.linalg.factory.Nd4j
import java.util.Properties
import kotlin.math.sqrt

class TransRTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    private fun model(vararg overrides: Pair<String, String>): TransR {
        val props = Properties()
        ClassLoader.getSystemResourceAsStream("transe-single-batch.properties").use { props.load(it) }
        props.setProperty("nbatches", "100")
        for ((key, value) in overrides) props.setProperty(key, value)
        val file = tempFolder.newFile()
        file.outputStream().use { props.store(it, null) }
        return TransR(file.path)
    }

    @Test
    fun updatesSmallGraphAndEnforcesProjectionConstraints() {
        val transR = model()
        transR.prepare(
            listOf("A", "B"),
            listOf("r"),
            listOf(Triple("A", "A", "r"), Triple("A", "B", "r"), Triple("B", "B", "r")),
        )
        // B-r-A is the only admissible negative for both self-loops.
        transR.train(arrayOf(doubleArrayOf(1.0, 0.0), doubleArrayOf(0.0, 1.0)), arrayOf(doubleArrayOf(0.0, 0.0)))

        val projection = transR.getRelationMatrixMap().getValue("r")
        assertNotEquals(0.0, transR.entityVec[0][1], 1e-12)
        assertNotEquals(0.0, projection.getDouble(0, 1), 1e-12)
        for (entity in transR.entityVec) {
            assertTrue(entity.sumOf { it * it } <= 1.0 + 1e-12)
            assertTrue(
                Nd4j
                    .create(entity)
                    .mmul(projection)
                    .norm2Number()
                    .toDouble() <= 1.0 + 1e-6,
            )
        }
    }

    @Test
    fun sumsBothPairGradientsBeforeApplyingOneBatchUpdate() {
        val transR = model("batchSize" to "3")
        transR.prepare(
            listOf("A", "B"),
            listOf("r"),
            listOf(Triple("A", "A", "r"), Triple("A", "B", "r"), Triple("B", "B", "r")),
        )
        transR.train(arrayOf(doubleArrayOf(1.0, 0.0), doubleArrayOf(0.0, 1.0)), arrayOf(doubleArrayOf(0.0, 0.0)))

        val length = sqrt(1.2 * 1.2 + 0.2 * 0.2)
        assertEquals(1.2 / length, transR.entityVec[0][0], 1e-12)
        assertEquals(-0.2 / length, transR.entityVec[0][1], 1e-12)
        assertEquals(0.4, transR.predictTail0("A", "r").getValue("A"), 1e-6)
        val divisor = sqrt(1.48 * 1.48 + 0.48 * 0.48) / length
        assertEquals(-0.2 / divisor, transR.getRelationMatrixMap().getValue("r").getDouble(0, 1), 1e-6)
    }

    @Test
    fun onlyScalesProjectionsThatExceedTheActualNormLimit() {
        val transR = model()
        val diagonal = sqrt(0.5)
        val rotation = arrayOf(doubleArrayOf(diagonal, diagonal), doubleArrayOf(-diagonal, diagonal))
        val entities = sequenceOf(doubleArrayOf(1.0, 0.0), doubleArrayOf(0.0, 1.0))
        assertSame(rotation, transR.constrainedProjection(rotation, entities))

        val stretch = arrayOf(doubleArrayOf(2.0, 0.0), doubleArrayOf(0.0, 0.5))
        assertSame(stretch, transR.constrainedProjection(stretch, sequenceOf(doubleArrayOf(0.0, 1.0))))
        val checkpoint = transR.constrainedProjection(stretch, entities)
        assertEquals(1.0, checkpoint[0][0], 0.0)
        assertEquals(0.25, checkpoint[1][1], 0.0)
        assertEquals(2.0, stretch[0][0], 0.0)
        assertEquals(0.5, stretch[1][1], 0.0)
    }

    @Test(timeout = 5000)
    fun finishesWhenEveryReplacementIsKnown() {
        val transR = model()
        transR.prepare(listOf("A"), listOf("r"), listOf(Triple("A", "A", "r"))).run()
        assertEquals(setOf("A"), transR.predictTail0("A", "r").keys)
    }

    @Test
    fun savesRectangularProjectionsAndRestoresPredictionsAndEvaluation() {
        val transR = model("relationDimension" to "1", "l1Flag" to "false")
        val test = listOf(Triple("B", "A", "r"))
        transR
            .prepare(
                listOf("A", "B"),
                listOf("r"),
                listOf(Triple("A", "A", "r"), Triple("A", "B", "r"), Triple("B", "B", "r")),
            ).run(test, patience = 1)
        assertEquals(2, transR.getRelationMatrixMap().getValue("r").rows())
        assertEquals(1, transR.getRelationMatrixMap().getValue("r").columns())

        val file = tempFolder.newFile()
        transR.saveVectors(file.path)
        val restored = TransR().apply { loadVectors(file.path) }
        assertEquals(transR.predictTail0("A", "r"), restored.predictTail0("A", "r"))
        assertEquals(transR.predictHead0("r", "A"), restored.predictHead0("r", "A"))
        assertEquals(transR.predictRelation0("A", "B"), restored.predictRelation0("A", "B"))
        assertEquals(transR.evaluate(test), restored.evaluate(test))
        assertEquals(1.0, restored.evaluate(test).filtered.meanRank, 0.0)
    }

    @Test
    fun scoresWithTheSameDistanceAsTraining() {
        for ((l1, expected) in listOf("true" to 3.0, "false" to 5.0)) {
            val transR = model("l1Flag" to l1, "nepoch" to "0")
            transR.prepare(listOf("A", "B"), listOf("r"), emptyList())
            transR.train(
                arrayOf(doubleArrayOf(1.0, 0.0), doubleArrayOf(0.0, 1.0)),
                arrayOf(doubleArrayOf(1.0, 0.0)),
            )
            assertEquals(expected, transR.predictTail0("A", "r").getValue("B"), 1e-6)
            assertEquals(expected, transR.predictHead0("r", "B").getValue("A"), 1e-6)
            assertEquals(expected, transR.predictRelation0("A", "B").getValue("r"), 1e-6)
        }
    }
}
