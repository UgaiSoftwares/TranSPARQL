package com.fujitsu.labs.transe.server

import com.fujitsu.labs.transe.ComplEx
import com.fujitsu.labs.transe.Embedding
import com.fujitsu.labs.transe.Exp
import com.fujitsu.labs.transe.ExtendedModel
import com.fujitsu.labs.transe.LoadQuery
import com.fujitsu.labs.transe.LoadRDF
import com.fujitsu.labs.transe.LoadSparqlQuery
import com.fujitsu.labs.transe.RDFModel
import com.fujitsu.labs.transe.TransE
import com.fujitsu.labs.transe.TransR
import io.swagger.v3.oas.annotations.Operation
import jakarta.inject.Singleton
import jakarta.ws.rs.BadRequestException
import jakarta.ws.rs.Consumes
import jakarta.ws.rs.GET
import jakarta.ws.rs.POST
import jakarta.ws.rs.Path
import jakarta.ws.rs.Produces
import jakarta.ws.rs.QueryParam
import jakarta.ws.rs.core.MediaType
import jakarta.ws.rs.core.Response
import kotlinx.coroutines.runBlocking
import org.apache.jena.query.ARQ
import org.apache.jena.query.Query
import org.apache.jena.query.QueryExecution
import org.apache.jena.query.QueryFactory
import org.apache.jena.query.QueryParseException
import org.apache.jena.query.ResultSetFormatter
import org.apache.jena.sparql.syntax.ElementService
import org.apache.jena.sparql.syntax.ElementSubQuery
import org.apache.jena.sparql.syntax.ElementVisitorBase
import org.apache.jena.sparql.syntax.ElementWalker
import tools.jackson.databind.ObjectMapper
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.Properties

@Path("/")
@Produces(MediaType.APPLICATION_JSON)
@Singleton
class QueryServer internal constructor(
    val rdf: RDFModel,
    private val models: Map<String, Embedding>,
    private val defaultModel: String,
    private val parallelism: Int,
) {
    constructor() : this(loadConfiguration())

    private constructor(config: Configuration) : this(config.rdf, config.models, config.defaultModel, config.parallelism)

    val transE: Embedding = models.getValue(defaultModel)
    private val mapper = ObjectMapper()
    private val entities = rdf.entities.toSet()
    private val relations = rdf.relations.toSet()

    class QueryRequest {
        var query: String = ""
        var model: String? = null
        var modelsByPredicate: Map<String, String> = emptyMap()
    }

    private data class SearchResult(
        val sparql: ByteArray,
        val prediction: Map<String, Map<String, Float>>,
        val confidenceMode: Boolean,
    )

    @GET
    @Path("/query")
    fun getDiseases(): List<String> = rdf.entities

    @Operation(summary = "Execute a TranSPARQL SELECT query")
    @POST
    @Path("/query")
    @Consumes("application/sparql-query", MediaType.TEXT_PLAIN)
    fun postQuery(
        source: String,
        @QueryParam("model") model: String?,
    ): Map<String, Any> = queryResponse(source, model, emptyMap())

    @Operation(summary = "Execute TranSPARQL with predicate-specific prediction models")
    @POST
    @Path("/query")
    @Consumes(MediaType.APPLICATION_JSON)
    fun postQuery(request: QueryRequest): Map<String, Any> = queryResponse(request.query, request.model, request.modelsByPredicate)

    @Operation(summary = "Execute a query supplied as JSON triple rows")
    @Path("/query0")
    @POST
    @Consumes(MediaType.APPLICATION_JSON)
    fun postDiseases(queryTriple: List<List<String>>): Map<String, String> {
        val result =
            checkedQuery {
                val triples =
                    queryTriple.map { row ->
                        require(row.size == 3) { "Each query row must have three terms" }
                        Triple(row[0], row[1], row[2])
                    }
                val source = LoadQuery(triples)
                execute(QueryFactory.create(source.getQueryString()), source.exps) { transE }
            }
        return mapOf(
            "resultset" to result.sparql.toString(Charsets.UTF_8),
            "score" to mapper.writeValueAsString(result.prediction),
        )
    }

    private fun queryResponse(
        source: String,
        model: String?,
        modelsByPredicate: Map<String, String>,
    ): Map<String, Any> {
        val result =
            checkedQuery {
                val query = LoadSparqlQuery(source)
                val fallback = model?.let(::requireModel) ?: transE
                val overrides = modelsByPredicate.mapValues { (_, name) -> requireModel(name) }
                execute(query.query, query.exps) { exp ->
                    if (exp.varLocation == "relation") fallback else overrides[exp.relation] ?: fallback
                }
            }
        return buildMap {
            put("SPARQL", mapper.readTree(result.sparql))
            put("Prediction", result.prediction)
            if (result.confidenceMode) put("PredictionScoreMode", "confidence")
        }
    }

    private fun requireModel(name: String): Embedding =
        requireNotNull(models[name.trim().lowercase()]) { "Prediction model is not configured: $name" }

    private fun execute(
        query: Query,
        predictions: List<Exp>,
        selectModel: (Exp) -> Embedding,
    ): SearchResult {
        requireLocalQuery(query)
        predictions.forEach(::validatePrediction)
        val extended =
            runBlocking {
                ExtendedModel.createWithModels(rdf.model, predictions, parallelism, copySource = false, selectModel = selectModel)
            }
        try {
            val output = ByteArrayOutputStream()
            QueryExecution
                .model(extended.model)
                .query(query)
                .set(ARQ.httpServiceAllowed, false)
                .build()
                .use { execution -> ResultSetFormatter.outputAsJSON(output, execution.execSelect()) }
            return SearchResult(output.toByteArray(), extended.predictMap, extended.confidenceMode)
        } finally {
            extended.model.close()
        }
    }

    private fun requireLocalQuery(query: Query) {
        require(!query.hasDatasetDescription()) { "FROM and FROM NAMED are unavailable on this endpoint" }
        ElementWalker.walk(
            query.queryPattern,
            object : ElementVisitorBase() {
                override fun visit(element: ElementService): Unit =
                    throw IllegalArgumentException("SERVICE is unavailable on this endpoint")

                override fun visit(element: ElementSubQuery) {
                    requireLocalQuery(element.query)
                }
            },
        )
    }

    private fun validatePrediction(exp: Exp) {
        if (exp.varLocation != "head") require(exp.head in entities) { "Unknown prediction subject: ${exp.head}" }
        if (exp.varLocation != "relation") require(exp.relation in relations) { "Unknown prediction predicate: ${exp.relation}" }
        if (exp.varLocation != "tail") require(exp.tail in entities) { "Unknown prediction object: ${exp.tail}" }
    }

    private fun <T> checkedQuery(action: () -> T): T =
        try {
            action()
        } catch (error: QueryParseException) {
            throw invalidQuery(error)
        } catch (error: IllegalArgumentException) {
            throw invalidQuery(error)
        }

    private fun invalidQuery(error: RuntimeException): BadRequestException {
        val response =
            Response
                .status(Response.Status.BAD_REQUEST)
                .type(MediaType.APPLICATION_JSON)
                .entity(mapOf("error" to (error.message ?: "Invalid query")))
                .build()
        return BadRequestException(response, error)
    }

    private data class Configuration(
        val rdf: LoadRDF,
        val models: Map<String, Embedding>,
        val defaultModel: String,
        val parallelism: Int,
    )

    private companion object {
        fun loadConfiguration(): Configuration {
            val configFile = System.getProperty("transparql.serverConfig")?.let(::File)
            val property = Properties()
            val input = configFile?.inputStream() ?: QueryServer::class.java.getResourceAsStream("/server.properties")
            requireNotNull(input) { "Cannot find server.properties" }.use(property::load)
            val directory = configFile?.absoluteFile?.parentFile

            fun resolve(path: String): String =
                File(path).let { file -> if (directory != null && !file.isAbsolute) directory.resolve(path).path else path }

            val rdfFile = resolve(requireNotNull(property.getProperty("rdfFile")))
            val graph = LoadRDF(rdfFile, property.getProperty("lang", "TURTLE"))
            val settings = property.getProperty("paramsFile")?.let(::resolve)
            val names =
                property
                    .getProperty("predictionModels", "TransE")
                    .split(",")
                    .map { it.trim().lowercase() }
                    .distinct()
            val default = property.getProperty("defaultModel", names.first()).trim().lowercase()
            val parallelism = property.getProperty("searchParallelism", "8").toInt()
            require(default in names) { "defaultModel must be one of predictionModels" }
            require(parallelism in 1..8) { "Server searchParallelism must be between 1 and 8" }
            val models =
                names.associateWith { name ->
                    val model =
                        when (name) {
                            "transe" -> if (settings == null) TransE() else TransE(settings)
                            "transr" -> if (settings == null) TransR() else TransR(settings)
                            "complex" -> if (settings == null) ComplEx() else ComplEx(settings)
                            else -> error("Unknown prediction model: $name")
                        }
                    model.prepare(graph.entities, graph.relations, graph.triples).run()
                    model
                }
            return Configuration(graph, models, default, parallelism)
        }
    }
}
