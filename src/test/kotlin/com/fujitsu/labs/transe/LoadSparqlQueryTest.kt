package com.fujitsu.labs.transe

import kotlinx.coroutines.runBlocking
import org.apache.jena.query.QueryExecutionFactory
import org.apache.jena.rdf.model.ModelFactory
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test
import org.nd4j.linalg.factory.Nd4j

class LoadSparqlQueryTest {
    @Test
    fun runsPredictionWithAnOrdinarySparqlJoin() {
        val request =
            LoadSparqlQuery(
                """
                PREFIX ex: <http://ex.com/>
                SELECT ?tail ?label WHERE {
                    ex:a ex:r ??tail(1e-1) .
                    ?tail ex:label ?label .
                    FILTER(?label = "literal ??ignored(9)")
                    # ??ignored(9)
                }
                ORDER BY ?label
                """.trimIndent(),
            )
        assertEquals(listOf(Exp("http://ex.com/a", "http://ex.com/r", "tail", "tail", "tail", 0.1f)), request.exps)

        val source = ModelFactory.createDefaultModel()
        val a = source.createResource("http://ex.com/a")
        val b = source.createResource("http://ex.com/b")
        source.add(b, source.createProperty("http://ex.com/label"), "literal ??ignored(9)")
        val embedding =
            TransE().apply {
                configurePredictionScoreMode("distance")
                entityNdMap0 = mapOf(a.uri to Nd4j.create(floatArrayOf(0f)), b.uri to Nd4j.create(floatArrayOf(1f)))
                relationNdMap0 = mapOf("http://ex.com/r" to Nd4j.create(floatArrayOf(1f)))
            }
        val extended = runBlocking { ExtendedModel.create(embedding, source, request.exps, copySource = false) }
        QueryExecutionFactory.create(request.query, extended.model).use { execution ->
            val rows = execution.execSelect()
            assertEquals(b.uri, rows.next().getResource("tail").uri)
            assertEquals(false, rows.hasNext())
        }
        extended.model.close()
        source.close()
    }

    @Test
    fun resolvesHeadAndPredicatePredictionsAndPreservesLongLiterals() {
        val request =
            LoadSparqlQuery(
                """
                PREFIX ex: <http://ex.com/>
                SELECT * WHERE {
                    ??head(0.5) ex:r ex:b .
                    ex:a ??relation(-.25) ex:b .
                    ?head ex:label '''??untouched(0.5)''' .
                }
                """.trimIndent(),
            )
        assertEquals(listOf("head", "relation"), request.exps.map { it.varLocation })
        assertEquals(listOf(0.5f, -0.25f), request.exps.map { it.score })
        assertEquals(listOf("head", "relation"), request.query.resultVars)
    }

    @Test
    fun joinsBothHeadPredictionsInThePaperPersonQuery() {
        val request =
            LoadSparqlQuery(
                """
                PREFIX ex: <http://ex.com/>
                SELECT ?person WHERE {
                    ?person a ex:Person .
                    ??person(0.1) ex:Profession ex:Actor .
                    ??person(0.1) ex:Gender ex:Male .
                }
                """.trimIndent(),
            )
        val source = ModelFactory.createDefaultModel()
        val prefix = "http://ex.com/"
        val type = source.createProperty("http://www.w3.org/1999/02/22-rdf-syntax-ns#type")
        for (name in listOf("A", "B", "C")) {
            source.add(source.createResource(prefix + name), type, source.createResource(prefix + "Person"))
        }
        val embedding =
            TransE().apply {
                configurePredictionScoreMode("distance")
                entityNdMap0 =
                    mapOf("A" to 0f, "B" to 0.04f, "C" to 3f, "Actor" to 1f, "Male" to 2f)
                        .mapKeys { prefix + it.key }
                        .mapValues { Nd4j.create(floatArrayOf(it.value)) }
                relationNdMap0 =
                    mapOf(
                        prefix + "Profession" to Nd4j.create(floatArrayOf(1f)),
                        prefix + "Gender" to Nd4j.create(floatArrayOf(2f)),
                    )
            }
        val extended = runBlocking { ExtendedModel.create(embedding, source, request.exps, copySource = false) }
        QueryExecutionFactory.create(request.query, extended.model).use { execution ->
            val rows = execution.execSelect()
            val people =
                buildSet {
                    while (rows.hasNext()) add(rows.next().getResource("person").uri)
                }
            assertEquals(setOf(prefix + "A", prefix + "B"), people)
        }
        extended.model.close()
        source.close()
    }

    @Test
    fun rejectsTwoPredictorsOrAnUnboundTermInOneTriple() {
        assertThrows(IllegalArgumentException::class.java) {
            LoadSparqlQuery("SELECT * WHERE { ??h(1) <urn:r> ??t(1) }")
        }
        assertThrows(IllegalArgumentException::class.java) {
            LoadSparqlQuery("SELECT * WHERE { ?h <urn:r> ??t(1) }")
        }
    }
}
