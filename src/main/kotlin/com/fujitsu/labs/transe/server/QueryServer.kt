package com.fujitsu.labs.transe.server

import javax.inject.Singleton
import com.fujitsu.labs.transe.LoadRDF
import com.fujitsu.labs.transe.Embedding
import com.fujitsu.labs.transe.TransE
import com.fujitsu.labs.transe.LoadQuery
import com.fujitsu.labs.transe.ExtendedModel
import io.swagger.v3.oas.annotations.Operation
import mu.KotlinLogging
import org.apache.jena.query.QueryExecutionFactory
import org.apache.jena.query.QueryFactory
import org.apache.jena.query.ResultSetFormatter
import java.io.ByteArrayOutputStream
import java.util.Properties
import javax.ws.rs.GET
import javax.ws.rs.POST
import javax.ws.rs.Path
import javax.ws.rs.QueryParam
import javax.ws.rs.DefaultValue
import javax.ws.rs.Produces
import javax.ws.rs.Consumes
import javax.ws.rs.core.MediaType

/**
 *
 * @author ugai
 */
@Path("/")
@Produces("application/json")
@Singleton
class QueryServer {
    private val logger = KotlinLogging.logger {}
    val rdf : LoadRDF
    val transE : Embedding
    init {
        val property = Properties()
        property.load(this.javaClass.classLoader.getResource("server.properties").openStream())
        val rdfFile = property.getProperty("rdfFile")
        rdf = LoadRDF(rdfFile, property.getProperty("lang"))
        logger.info(rdf.entities.toString())
        transE = TransE(this.javaClass.classLoader.getResource("params.properties").path)
        transE.prepare(rdf.entities, rdf.relations, rdf.triples).run()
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

    @Operation(summary = "Query API",
            description = "SPARQL Like Query API")
    @Path("/query0")
    @POST
    @Consumes(MediaType.APPLICATION_JSON)
    @Produces(MediaType.APPLICATION_JSON)
    fun postDiseases(queryTriple: List<Any>): String {
        logger.info("Query CSV Loading...")
        val queryObject = LoadQuery(makeTripleList(queryTriple))
        logger.info(queryObject.getQueryString())
        val exps = queryObject.exps
        logger.info(exps.toString())
        logger.info(queryObject.getQueryString())
        val extendedModel = ExtendedModel(transE, rdf.model, exps)
        val query = QueryFactory.create(queryObject.getQueryString())
        logger.info("Start Query Execution...")
        val resultSet = QueryExecutionFactory.create(query, extendedModel.model).execSelect()
        logger.info("End Query Execution...")
        val st = ByteArrayOutputStream()
        ResultSetFormatter.outputAsJSON(st, resultSet)
        st.close()
        return st.toString("UTF-8")
    }

   private fun makeTripleList(query: List<Any>):List<Triple<String, String, String>> {
        val list: MutableList<Triple<String, String, String>> = mutableListOf()
	query.forEach {
            val ary = it as List<String>
            list.add(Triple(ary[0]!!, ary[1]!!, ary[2]!!))
        }
       logger.info(list.toString())
       return list
   }
}
