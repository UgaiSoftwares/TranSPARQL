package com.fujitsu.labs.transe

import kotlinx.coroutines.runBlocking
import org.apache.jena.query.QueryExecutionFactory
import org.apache.jena.query.QueryFactory
import org.apache.jena.rdf.model.ModelFactory
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.ObjectOutputStream
import java.nio.file.Files

class ComplExTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun conjugationKeepsDirectionAndSearchUsesNegativeLogit() {
        val file = tempFolder.newFile()
        ObjectOutputStream(file.outputStream()).use { output ->
            output.writeObject(arrayOf(floatArrayOf(1f, 0f), floatArrayOf(0f, 1f)))
            output.writeObject(arrayOf(floatArrayOf(0f, 1f)))
            output.writeObject(linkedMapOf(0 to "http://ex.com/A", 1 to "http://ex.com/B"))
            output.writeObject(linkedMapOf(0 to "http://ex.com/r"))
            output.writeUTF("TranSPARQL-ComplEx-1")
            output.writeInt(1)
            output.writeInt(0)
        }
        val a = "http://ex.com/A"
        val b = "http://ex.com/B"
        val r = "http://ex.com/r"
        val model =
            ComplEx().apply {
                configurePredictionScoreMode("distance")
                loadVectors(file.path)
            }
        assertEquals(1f, model.logit(a, r, b), 0f)
        assertEquals(-1f, model.logit(b, r, a), 0f)
        assertEquals(mapOf(b to -1f), model.predictTail(a, r, 0f))
        assertEquals(-1f, model.predictHead0(r, b).getValue(a), 0f)
        assertEquals(-1f, model.predictRelation0(a, b).getValue(r), 0f)

        val query = LoadQuery(listOf(Triple(a, r, "??X(0)")))
        val source = ModelFactory.createDefaultModel()
        val extended = runBlocking { ExtendedModel.create(model, source, query.exps, copySource = false) }
        QueryExecutionFactory.create(QueryFactory.create(query.getQueryString()), extended.model).use { execution ->
            val results = execution.execSelect()
            assertEquals(b, results.next().getResource("X").uri)
            assertTrue(!results.hasNext())
        }
        extended.model.close()
        source.close()
    }

    @Test
    fun onePositiveAdaGradStepIncreasesItsLogit() {
        val h = "A"
        val t = "B"
        val r = "r"
        val facts = listOf(Triple(h, t, r))
        val initial = ComplEx(properties("0", "0")).prepare(listOf(h, t), listOf(r), facts)
        val trained = ComplEx(properties("1", "0")).prepare(listOf(h, t), listOf(r), facts)
        initial.run()
        trained.run()

        assertTrue(trained.logit(h, r, t) > initial.logit(h, r, t))
    }

    @Test
    fun seededTrainingEvaluationAndFp32RoundTripAgree() {
        val entities = listOf("A", "B", "C")
        val facts = listOf(Triple("A", "B", "r"), Triple("B", "C", "r"))
        val validation = listOf(Triple("C", "A", "r"))
        val settings = properties("12", "2")
        val first = ComplEx(settings).prepare(entities, listOf("r"), facts)
        val second = ComplEx(settings).prepare(entities, listOf("r"), facts)
        first.run(validation, validationInterval = 2)
        second.run(validation, validationInterval = 2)
        val expected = first.predictTail0("A", "r")
        assertEquals(expected, second.predictTail0("A", "r"))
        assertTrue(expected.values.all { it.isFinite() })

        val file = tempFolder.newFile()
        first.saveVectors(file.path)
        val restored = ComplEx().apply { loadVectors(file.path) }
        assertEquals(expected, restored.predictTail0("A", "r"))
        assertEquals(first.evaluate(validation, parallelism = 1), restored.evaluate(validation, parallelism = 2))
        val metrics = restored.evaluate(validation)
        assertTrue(metrics.filtered.meanReciprocalRank in 0f..1f)
        assertTrue(metrics.filtered.meanReciprocalRank >= metrics.raw.meanReciprocalRank)
    }

    @Test
    fun parallelTrainingPreservesSavedModelBytes() {
        val entities = List(48) { "E$it" }
        val facts = entities.flatMap { h -> entities.take(12).map { t -> Triple(h, t, "r") } }
        val saved =
            listOf("1", "8").map { workers ->
                val settings = properties("2", "2", "n" to "80", "batchSize" to "512", "complexParallelism" to workers)
                val model = ComplEx(settings).prepare(entities, listOf("r"), facts)
                model.run()
                tempFolder.newFile().also { model.saveVectors(it.path) }.toPath()
            }
        assertEquals(-1L, Files.mismatch(saved[0], saved[1]))
    }

    private fun properties(
        epochs: String,
        negatives: String,
        vararg overrides: Pair<String, String>,
    ): String {
        val settings = Embedding.readProperties()
        settings.setProperty("n", "3")
        settings.setProperty("nepoch", epochs)
        settings.setProperty("seed", "7")
        settings.setProperty("batchSize", "1")
        settings.setProperty("complexLearningRate", "0.05")
        settings.setProperty("complexRegularization", "0")
        settings.setProperty("complexNegatives", negatives)
        for ((name, value) in overrides) settings.setProperty(name, value)
        val file = tempFolder.newFile()
        file.outputStream().use { settings.store(it, null) }
        return file.path
    }
}
