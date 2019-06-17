package com.fujitsu.labs.transe.server

import com.fujitsu.labs.transe.LoadRDF
import io.swagger.v3.oas.annotations.Operation
import mu.KotlinLogging
import java.util.Properties
import javax.ws.rs.GET
import javax.ws.rs.Path
import javax.ws.rs.QueryParam
import javax.ws.rs.DefaultValue
import javax.ws.rs.Produces
import javax.ws.rs.core.MediaType

/**
 *
 * @author ugai
 */
@Path("/")
@Produces("application/json")
class QueryServer {
    private val logger = KotlinLogging.logger {}
    val rdf : LoadRDF
    init {
        val property = Properties()
        property.load(this.javaClass.classLoader.getResource("server.properties").openStream())
        val rdfFile = property.getProperty("rdfFile")
        rdf = LoadRDF(rdfFile, property.getProperty("lang"))
        logger.info(rdf.entities.toString())
        logger.info("Loading RDF File")
    }

    @Operation(summary = "Query API",
            description = "SPARQL Like Query API")
    @Path("/query")
    @GET
    @Produces(MediaType.APPLICATION_JSON)
    fun getDiseases(@DefaultValue("") @QueryParam("query") query: String): List<String> {
        return rdf.entities
    }
}
