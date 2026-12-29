package com.fujitsu.labs.transe

import kotlinx.coroutines.runBlocking
import org.apache.jena.query.QueryExecutionFactory
import org.apache.jena.rdf.model.ModelFactory
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.nd4j.linalg.factory.Nd4j
import kotlin.math.exp

class PredictionConfidenceTest {
    @get:Rule
    val temp = TemporaryFolder()

    @Test
    fun allThreeModelsApplyTheirCalibrationAndUseAnInclusiveCutoff() {
        val settings = config()
        val facts = listOf(Triple("a", "b", "r"))
        val models = listOf(TransE(settings), TransR(settings), ComplEx(settings))
        for ((index, model) in models.withIndex()) {
            model.prepare(listOf("a", "b", "c"), listOf("r"), facts).run()
            val raw = model.predictTail0("a", "r")
            val scores = model.predictTail("a", "r", 0f)
            assertEquals(raw.keys, scores.keys)
            assertEquals(scores.values.sortedDescending(), scores.values.toList())
            for ((candidate, cost) in raw) {
                val expected = 1f / (1f + exp(cost - (index + 1f)))
                assertEquals(expected, scores.getValue(candidate), 1e-6f)
            }
            val boundary = scores.getValue("b")
            assertEquals(boundary, model.predictTail("a", "r", boundary).getValue("b"), 0f)
            assertThrows(IllegalArgumentException::class.java) { model.predictTail("a", "r", 1.01f) }
        }
    }

    @Test
    fun repeatedPredictorUsesTheLowestConfidenceAndKeepsOriginalFacts() {
        val model =
            TransE(config()).apply {
                entityNdMap0 =
                    mapOf("urn:a" to 0f, "urn:b" to 1f, "urn:c" to 2f, "urn:d" to 8f)
                        .mapValues { Nd4j.create(floatArrayOf(it.value)) }
                relationNdMap0 =
                    mapOf("urn:r" to Nd4j.create(floatArrayOf(1f)), "urn:s" to Nd4j.create(floatArrayOf(2f)))
            }
        val source = ModelFactory.createDefaultModel()
        val subject = source.createResource("urn:a")
        val known = source.createResource("urn:d")
        source.add(subject, source.createProperty("urn:r"), known)
        source.add(subject, source.createProperty("urn:s"), known)
        val query = LoadSparqlQuery("SELECT ?x WHERE { <urn:a> <urn:r> ??x(0.5) ; <urn:s> ??x(0.5) }")
        val result = runBlocking { ExtendedModel.create(model, source, query.exps, parallelism = 2, copySource = false) }
        assertTrue(result.confidenceMode)
        assertEquals(mapOf("urn:b" to 0.5f, "urn:c" to 0.5f), result.predictMap.getValue("x"))
        QueryExecutionFactory.create(query.query, result.model).use { execution ->
            val rows = execution.execSelect()
            val candidates =
                buildSet {
                    while (rows.hasNext()) add(rows.next().getResource("x").uri)
                }
            assertEquals(setOf("urn:b", "urn:c", "urn:d"), candidates)
        }
        result.model.close()
        source.close()
    }

    @Test
    fun confidenceModeRequiresModelCoefficients() {
        val model = TransE(config(includeCoefficients = false))
        val error = assertThrows(IllegalArgumentException::class.java) { model.predictTail("a", "r", 0.9f) }
        assertTrue(error.message.orEmpty().contains("confidence.TransE.intercept"))
    }

    private fun config(includeCoefficients: Boolean = true): String {
        val file = temp.newFile()
        val settings = Embedding.readProperties()
        settings.remove("predictionScoreMode")
        settings.setProperty("n", "2")
        settings.setProperty("nepoch", "0")
        settings.setProperty("seed", "12")
        settings.setProperty("transEProperties", file.absolutePath)
        if (includeCoefficients) {
            for ((index, name) in listOf("TransE", "TransR", "ComplEx").withIndex()) {
                settings.setProperty("confidence.$name.intercept", (index + 1).toString())
                settings.setProperty("confidence.$name.slope", "1")
            }
        }
        file.outputStream().use { settings.store(it, null) }
        return file.path
    }
}
