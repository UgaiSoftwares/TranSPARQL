package com.fujitsu.labs.transe

import com.fujitsu.labs.transe.server.QueryServer
import jakarta.ws.rs.BadRequestException
import org.apache.jena.rdf.model.ModelFactory
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Test
import org.nd4j.linalg.factory.Nd4j
import tools.jackson.databind.JsonNode
import tools.jackson.databind.ObjectMapper

class QueryServerTest {
    @Test
    fun selectsModelsByPredicateAndReturnsNestedJson() {
        val (server, rdf) = fixture()
        val request =
            QueryServer.QueryRequest().apply {
                query =
                    """
                    SELECT ?left ?right WHERE {
                        <http://ex.com/a> <http://ex.com/r> ??left(0.1) .
                        <http://ex.com/a> <http://ex.com/s> ??right(0.1) .
                    }
                    """.trimIndent()
                modelsByPredicate = mapOf("http://ex.com/s" to "ComplEx")
            }
        val result = ObjectMapper().valueToTree<JsonNode>(server.postQuery(request))
        val binding =
            result
                .path("SPARQL")
                .path("results")
                .path("bindings")
                .get(0)

        assertEquals("http://ex.com/b", binding.path("left").path("value").asText())
        assertEquals("http://ex.com/c", binding.path("right").path("value").asText())
        assertEquals(
            0.0,
            result
                .path("Prediction")
                .path("left")
                .path("http://ex.com/b")
                .asDouble(),
            0.0,
        )
        assertEquals(
            0.0,
            result
                .path("Prediction")
                .path("right")
                .path("http://ex.com/c")
                .asDouble(),
            0.0,
        )
        assertFalse(rdf.model.isClosed)
        assertEquals(2L, rdf.model.size())
        rdf.model.close()
    }

    @Test
    fun keepsLegacyTripleRowsAndReturnsBadRequestForUnavailableQueries() {
        val (server, rdf) = fixture()
        val legacy = server.postDiseases(listOf(listOf("http://ex.com/a", "http://ex.com/r", "??tail(0.1)")))
        val mapper = ObjectMapper()
        assertEquals(setOf("resultset", "score"), legacy.keys)
        assertEquals("http://ex.com/b", mapper.readTree(legacy.getValue("resultset")).at("/results/bindings/0/tail/value").asText())
        assertEquals(
            0.0,
            mapper
                .readTree(legacy.getValue("score"))
                .path("tail")
                .path("http://ex.com/b")
                .asDouble(),
            0.0,
        )
        assertEquals(
            400,
            assertThrows(BadRequestException::class.java) {
                server.postQuery("SELECT * WHERE { <http://ex.com/unknown> <http://ex.com/r> ??tail(0.1) }", null)
            }.response.status,
        )
        assertEquals(
            400,
            assertThrows(BadRequestException::class.java) {
                server.postQuery("SELECT * WHERE { ?s ?p ?o }", "unknown")
            }.response.status,
        )
        assertEquals(
            400,
            assertThrows(BadRequestException::class.java) {
                server.postQuery("SELECT * WHERE { SERVICE <urn:external> { ?s ?p ?o } }", null)
            }.response.status,
        )
        rdf.model.close()
    }

    private fun fixture(): Pair<QueryServer, RDFModel> {
        val rdf =
            object : RDFModel {
                override val entities = listOf("http://ex.com/a", "http://ex.com/b", "http://ex.com/c")
                override val relations = listOf("http://ex.com/r", "http://ex.com/s")
                override val triples =
                    listOf(
                        Triple("http://ex.com/b", "http://ex.com/c", "http://ex.com/r"),
                        Triple("http://ex.com/c", "http://ex.com/b", "http://ex.com/s"),
                    )
                override val model =
                    ModelFactory.createDefaultModel().also { graph ->
                        for ((head, tail, relation) in triples) {
                            graph.add(graph.createResource(head), graph.createProperty(relation), graph.createResource(tail))
                        }
                    }
            }

        fun vectors(relation: Float): TransE =
            TransE().apply {
                configurePredictionScoreMode("distance")
                entityNdMap0 =
                    rdf.entities
                        .withIndex()
                        .associate { (index, entity) -> entity to Nd4j.create(floatArrayOf(index.toFloat())) }
                relationNdMap0 = rdf.relations.associateWith { Nd4j.create(floatArrayOf(relation)) }
            }
        return QueryServer(rdf, mapOf("transe" to vectors(1f), "complex" to vectors(2f)), "transe", 2) to rdf
    }
}
