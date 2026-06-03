package com.fujitsu.labs.transe.server

import tools.jackson.databind.ObjectMapper
import com.fujitsu.labs.transe.Embedding
import com.fujitsu.labs.transe.ExtendedModel
import com.fujitsu.labs.transe.LoadQuery
import com.fujitsu.labs.transe.LoadRDF
import com.fujitsu.labs.transe.TransE
import io.github.oshai.kotlinlogging.KotlinLogging
import io.swagger.v3.oas.annotations.Operation
import org.apache.jena.query.QueryExecutionFactory
import org.apache.jena.query.QueryFactory
import org.apache.jena.query.ResultSetFormatter
import java.io.ByteArrayOutputStream
import java.util.Properties
import jakarta.inject.Singleton
import jakarta.ws.rs.Consumes
import jakarta.ws.rs.DefaultValue
import jakarta.ws.rs.GET
import jakarta.ws.rs.POST
import jakarta.ws.rs.Path
import jakarta.ws.rs.Produces
import jakarta.ws.rs.QueryParam
import jakarta.ws.rs.core.MediaType

/**
 *
 * @author ugai
 */
@Path("/")
@Produces("application/json")
@Singleton
class QueryServer {
    private val logger = KotlinLogging.logger {}
    val rdf: LoadRDF
    val transE: Embedding

    init {
        val property = Properties()
        property.load(
            this.javaClass.classLoader
                .getResource("server.properties")
                .openStream(),
        )
        val rdfFile = property.getProperty("rdfFile")
        rdf = LoadRDF(rdfFile, property.getProperty("lang"))
        transE =
            TransE(
                this.javaClass.classLoader
                    .getResource("params.properties")
                    .path,
            )
        transE.prepare(rdf.entities, rdf.relations, rdf.triples).run()
        logger.info { "Loading RDF File" }
    }

    @Operation(
        summary = "Query API",
        description = "SPARQL Like Query API",
    )
    @Path("/query")
    @GET
    @Produces(MediaType.APPLICATION_JSON)
    fun getDiseases(
        @DefaultValue("") @QueryParam("query") query: String,
    ): List<String> = rdf.entities

    @Operation(
        summary = "Query API",
        description = "SPARQL Like Query API",
    )
    @Path("/query0")
    @POST
    @Consumes(MediaType.APPLICATION_JSON)
    @Produces(MediaType.APPLICATION_JSON)
    fun postDiseases(queryTriple: List<List<String>>): Map<String, String> {
        logger.info { "Query CSV Loading..." }
        val queryObject = LoadQuery(makeTripleList(queryTriple))
        val exps = queryObject.exps
        logger.debug { exps.toString() }
        logger.debug { queryObject.getQueryString() }
        val extendedModel = ExtendedModel(transE, rdf.model, exps)
        val query = QueryFactory.create(queryObject.getQueryString())
        logger.info { "Start Query Execution..." }
        val resultSet = QueryExecutionFactory.create(query, extendedModel.model).execSelect()
        logger.info { "End Query Execution..." }
        val st = ByteArrayOutputStream()
        ResultSetFormatter.outputAsJSON(st, resultSet)
        st.close()
        val mapper = ObjectMapper()
        val json = mapper.writeValueAsString(extendedModel.predictMap)
        return mapOf(Pair("resultset", st.toString("UTF-8")), Pair("score", json))
    }

    private fun makeTripleList(query: List<List<String>>): List<Triple<String, String, String>> {
        val list: MutableList<Triple<String, String, String>> = mutableListOf()
        query.forEach {
            list.add(Triple(it[0], it[1], it[2]))
        }
        return list
    }
}
