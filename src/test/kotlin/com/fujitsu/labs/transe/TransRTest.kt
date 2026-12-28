package com.fujitsu.labs.transe

import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertSame
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.nd4j.linalg.factory.Nd4j
import java.io.File
import java.util.Properties
import kotlin.math.sqrt

class TransRTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    private fun model(vararg overrides: Pair<String, String>): TransR = TransR(settingsFile(*overrides).path)

    private fun settingsFile(vararg overrides: Pair<String, String>): File {
        val props = Properties()
        ClassLoader.getSystemResourceAsStream("transe-single-batch.properties").use { props.load(it) }
        props.setProperty("nbatches", "100")
        for ((key, value) in overrides) props.setProperty(key, value)
        val file = tempFolder.newFile()
        file.outputStream().use { props.store(it, null) }
        return file
    }

    @Test
    fun rejectsDuplicateVocabularyBeforeReplacingThePreparedGraph() {
        val transR = model()
        transR.prepare(listOf("A"), listOf("r"), listOf(Triple("A", "A", "r"))).run()
        val scores = transR.predictTail0("A", "r")

        assertThrows(IllegalArgumentException::class.java) {
            transR.prepare(listOf("A", "A"), listOf("r"), emptyList())
        }
        assertThrows(IllegalArgumentException::class.java) {
            transR.prepare(listOf("A"), listOf("r", "r"), emptyList())
        }
        assertEquals(scores, transR.predictTail0("A", "r"))
    }

    @Test
    fun loadsForPredictionButRequiresPrepareBeforeTrainingAgain() {
        val graph = listOf(Triple("A", "A", "r"))
        val transR = model().prepare(listOf("A"), listOf("r"), graph)
        transR.run()
        val file = tempFolder.newFile()
        transR.saveVectors(file.path)
        val reused = model().prepare(listOf("X"), listOf("s"), listOf(Triple("X", "X", "s")))
        for (restored in listOf(model(), reused)) {
            restored.loadVectors(file.path)
            assertThrows(IllegalStateException::class.java) { restored.run() }
            assertEquals(transR.predictTail0("A", "r"), restored.predictTail0("A", "r"))
            restored.prepare(listOf("A"), listOf("r"), graph).run()
            assertEquals(setOf("A"), restored.predictTail0("A", "r").keys)
        }
    }

    @Test
    fun reusesFrozenTransEVectorsByNameFromMemoryAndFile() {
        val source = TransE(settingsFile("nepoch" to "0").path)
        source.prepare(listOf("B", "A"), listOf("s", "r"), emptyList())
        val b = floatArrayOf(0.0f, 1.0f)
        val a = floatArrayOf(1.0f, 0.0f)
        source.train(arrayOf(b, a), arrayOf(floatArrayOf(-0.5f, 0.0f), floatArrayOf(0.5f, 0.0f)))
        val file = tempFolder.newFile()
        source.saveVectors(file.path)

        val fromMemory = model("nepoch" to "0").prepare(listOf("A", "B"), listOf("r", "s"), emptyList())
        fromMemory.runFromTransE(source)
        val fromFile =
            model("nepoch" to "0", "transEVectors" to file.name)
                .prepare(listOf("A", "B"), listOf("r", "s"), emptyList())
        fromFile.run()
        assertArrayEquals(floatArrayOf(1.0f, 0.0f), fromFile.entityVec[0], 0.0f)
        assertEquals(2.5f, fromFile.predictTail0("A", "r").getValue("B"), 1e-6f)
        assertEquals(fromMemory.predictTail0("A", "r"), fromFile.predictTail0("A", "r"))

        val graph = listOf(Triple("A", "A", "r"), Triple("A", "B", "r"), Triple("B", "B", "r"))
        model().prepare(listOf("A", "B"), listOf("r", "s"), graph).runFromTransE(source)
        assertArrayEquals(floatArrayOf(0.0f, 1.0f), source.entityVec[0], 0.0f)
        assertArrayEquals(floatArrayOf(1.0f, 0.0f), source.entityVec[1], 0.0f)
    }

    @Test
    fun readsIndependentTransEPropertiesRelativeToTransRSettings() {
        val configuration = settingsFile("n" to "3")
        val transR = model("transEProperties" to configuration.name)
        transR.prepare(listOf("A"), listOf("r"), emptyList())
        val error = assertThrows(IllegalArgumentException::class.java) { transR.run() }
        assertTrue(error.message.orEmpty().contains("TransE n must equal TransR n"))
    }

    @Test
    fun preservesSeededWarmStartAndInitializationAcrossWorkerCounts() {
        val entities = listOf("C", "A", "B", "D")
        val relations = List(260) { "relation-$it" }
        val triples =
            listOf(
                Triple("A", "B", relations[1]),
                Triple("C", "B", relations[0]),
                Triple("A", "B", relations[1]),
                Triple("B", "D", relations[2]),
            )
        val pretrain = settingsFile("n" to "64", "seed" to "9", "nepoch" to "2", "batchSize" to "2")
        val independentlyTrained = TransE(pretrain.path).prepare(entities, relations, triples.distinct())
        independentlyTrained.run()
        val serial =
            model("n" to "64", "nepoch" to "0", "initializationParallelism" to "1")
                .prepare(entities, relations, triples)
        serial.runFromTransE(independentlyTrained)
        val parallel =
            model("n" to "64", "nepoch" to "0", "initializationParallelism" to "8", "transEProperties" to pretrain.name)
                .prepare(entities, relations, triples)
        parallel.run()

        val serialFile = tempFolder.newFile()
        val parallelFile = tempFolder.newFile()
        serial.saveVectors(serialFile.path)
        parallel.saveVectors(parallelFile.path)
        assertTrue(serialFile.readBytes().contentEquals(parallelFile.readBytes()))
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
        transR.train(arrayOf(floatArrayOf(1.0f, 0.0f), floatArrayOf(0.0f, 1.0f)), arrayOf(floatArrayOf(0.0f, 0.0f)))

        val projection = transR.getRelationMatrixMap().getValue("r")
        assertNotEquals(0.0f, transR.entityVec[0][1], 1e-6f)
        assertNotEquals(0.0f, projection.getFloat(0, 1), 1e-6f)
        for (entity in transR.entityVec) {
            assertTrue(entity.fold(0f) { total, value -> total + value * value } <= 1.0f + 1e-6f)
            assertTrue(
                Nd4j
                    .create(entity)
                    .mmul(projection)
                    .norm2Number()
                    .toFloat() <= 1.0f + 1e-6f,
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
        transR.train(arrayOf(floatArrayOf(1.0f, 0.0f), floatArrayOf(0.0f, 1.0f)), arrayOf(floatArrayOf(0.0f, 0.0f)))

        val length = sqrt(1.2f * 1.2f + 0.2f * 0.2f)
        assertEquals(1.2f / length, transR.entityVec[0][0], 1e-6f)
        assertEquals(-0.2f / length, transR.entityVec[0][1], 1e-6f)
        assertEquals(0.4f, transR.predictTail0("A", "r").getValue("A"), 1e-6f)
        val divisor = sqrt(1.48f * 1.48f + 0.48f * 0.48f) / length
        assertEquals(-0.2f / divisor, transR.getRelationMatrixMap().getValue("r").getFloat(0, 1), 1e-6f)
    }

    @Test
    fun onlyScalesProjectionsThatExceedTheActualNormLimit() {
        val transR = model()
        val diagonal = sqrt(0.5f)
        val rotation = arrayOf(floatArrayOf(diagonal, diagonal), floatArrayOf(-diagonal, diagonal))
        val entities = sequenceOf(floatArrayOf(1.0f, 0.0f), floatArrayOf(0.0f, 1.0f))
        assertSame(rotation, transR.constrainedProjection(rotation, entities))

        val stretch = arrayOf(floatArrayOf(2.0f, 0.0f), floatArrayOf(0.0f, 0.5f))
        assertSame(stretch, transR.constrainedProjection(stretch, sequenceOf(floatArrayOf(0.0f, 1.0f))))
        val checkpoint = transR.constrainedProjection(stretch, entities)
        assertEquals(1.0f, checkpoint[0][0], 0.0f)
        assertEquals(0.25f, checkpoint[1][1], 0.0f)
        assertEquals(2.0f, stretch[0][0], 0.0f)
        assertEquals(0.5f, stretch[1][1], 0.0f)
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
        assertEquals(1.0f, restored.evaluate(test).filtered.meanRank, 0.0f)
    }

    @Test
    fun splitsHitsAt10AcrossTiedCandidatesAfterFiltering() {
        val transR = model("nepoch" to "0")
        val names = List(19) { "entity-$it" }
        transR.prepare(names, listOf("r"), emptyList())
        transR.train(Array(names.size) { floatArrayOf(1.0f, 0.0f) }, arrayOf(floatArrayOf(0.0f, 0.0f)))

        val result =
            transR.evaluate(
                listOf(Triple(names[0], names[0], "r")),
                listOf(Triple(names[1], names[0], "r"), Triple(names[0], names[1], "r")),
            )
        assertEquals(10.0f, result.raw.meanRank, 0.0f)
        assertEquals(10.0f / 19, result.raw.hitsAt10, 1e-6f)
        assertEquals(9.5f, result.filtered.meanRank, 0.0f)
        assertEquals(10.0f / 18, result.filtered.hitsAt10, 1e-6f)
        val test = listOf(Triple(names[0], names[0], "r"), Triple(names[2], names[3], "r"))
        val known = listOf(Triple(names[1], names[0], "r"), Triple(names[0], names[1], "r"))
        val sequential = transR.evaluate(test, known, parallelism = 1)
        assertEquals(sequential, transR.evaluate(test, known))
        assertEquals(sequential, runBlocking { transR.evaluateParallel(test, known, parallelism = 2) })
    }

    @Test
    fun scoresWithTheSameDistanceAsTraining() {
        for ((l1, expected) in listOf("true" to 3.0f, "false" to 5.0f)) {
            val transR = model("l1Flag" to l1, "nepoch" to "0")
            transR.prepare(listOf("A", "B"), listOf("r"), emptyList())
            transR.train(
                arrayOf(floatArrayOf(1.0f, 0.0f), floatArrayOf(0.0f, 1.0f)),
                arrayOf(floatArrayOf(1.0f, 0.0f)),
            )
            assertEquals(expected, transR.predictTail0("A", "r").getValue("B"), 1e-6f)
            assertEquals(expected, transR.predictHead0("r", "B").getValue("A"), 1e-6f)
            assertEquals(expected, transR.predictRelation0("A", "B").getValue("r"), 1e-6f)
        }
    }
}
