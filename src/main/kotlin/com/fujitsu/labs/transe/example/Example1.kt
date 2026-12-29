package com.fujitsu.labs.transe.example

import com.fujitsu.labs.transe.ComplEx
import com.fujitsu.labs.transe.ExtendedModel
import com.fujitsu.labs.transe.LoadCSV
import com.fujitsu.labs.transe.LoadQuery
import com.fujitsu.labs.transe.LoadRDF
import com.fujitsu.labs.transe.LoadSparqlQuery
import com.fujitsu.labs.transe.TransE
import com.fujitsu.labs.transe.TransR
import io.github.oshai.kotlinlogging.KotlinLogging
import org.apache.commons.cli.DefaultParser
import org.apache.commons.cli.HelpFormatter
import org.apache.commons.cli.Options
import org.apache.jena.query.QueryExecutionFactory
import org.apache.jena.query.QueryFactory
import org.apache.jena.query.ResultSetFormatter
import java.io.File
import kotlin.system.exitProcess
import kotlin.system.measureTimeMillis

private val logger = KotlinLogging.logger {}

suspend fun main(args: Array<String>) {
    val options =
        Options().apply {
            addOption("h", false, "display this help")
            addOption("s", true, "save vectors to file")
            addOption("l", true, "load vectors from file")
            addOption("e", true, "embedding algorithm (default: TransE) TransE, TransR or ComplEx")
            addOption("r", true, "format of RDF (default: TURTLE) TURTLE, N-TRIPLES, N3, RDF/XML, CSV or TSV")
            addOption("p", true, "property file")
            addOption(null, "score-mode", true, "prediction score mode (confidence or distance)")
        }
    val cmd = DefaultParser().parse(options, args)
    if (cmd.hasOption("h")) {
        val formatter = HelpFormatter()
        formatter.printHelp("TranSPARQL [OPTIONS] graph.ttl query.{csv,rq,sparql}", options)
        exitProcess(0)
    }
    val cmds = cmd.args
    logger.info { "Start RDF Graph Loading..." }
    val csv =
        if (cmd.hasOption("r")) {
            val lang = cmd.getOptionValue("r")
            if (lang.equals("CSV")) {
                LoadCSV(cmds[0])
            } else if (lang.equals("TSV")) {
                LoadCSV(cmds[0], '\t')
            } else {
                LoadRDF(cmds[0], lang)
            }
        } else {
            LoadRDF(cmds[0])
        }
    logger.info { "End RDF Graph Loading..." }
    val properties = cmd.getOptionValue("p")
    val transE =
        when (cmd.getOptionValue("e", "TransE").lowercase()) {
            "transe" -> if (properties == null) TransE() else TransE(properties)
            "transr" -> if (properties == null) TransR() else TransR(properties)
            "complex" -> if (properties == null) ComplEx() else ComplEx(properties)
            else -> error("Unknown embedding algorithm: ${cmd.getOptionValue("e")}")
        }
    cmd.getOptionValue("score-mode")?.let(transE::configurePredictionScoreMode)
    if (cmd.hasOption("s")) {
        val entities = csv.entities
        val relations = csv.relations
        val triples = csv.triples
        logger.info { "Start Preparing" }
        var timeElapsed =
            measureTimeMillis {
                transE.prepare(entities, relations, triples)
            }
        logger.info { "End Preparing (${timeElapsed}ms)" }
        timeElapsed =
            measureTimeMillis {
                transE.run()
            }
        logger.info { "End Learning (${timeElapsed}ms)" }
        transE.saveVectors(cmd.getOptionValue("s"))
    } else {
        logger.info { "Loading query..." }
        val queryFile = File(cmds[1])
        val (query, exps) =
            when (queryFile.extension.lowercase()) {
                "rq", "sparql", "tsparql" -> LoadSparqlQuery(queryFile.readText()).let { it.query to it.exps }
                else -> LoadQuery(queryFile.path).let { QueryFactory.create(it.getQueryString()) to it.exps }
            }
        if (exps.isNotEmpty()) transE.validatePredictionConfiguration()
        if (cmd.hasOption("l")) {
            logger.info { "Vector Loading..." }
            transE.loadVectors(cmd.getOptionValue("l"))
        } else {
            val entities = csv.entities
            val relations = csv.relations
            val triples = csv.triples
            transE.prepare(entities, relations, triples)
            logger.info { "Start Learning" }
            val timeElapsed =
                measureTimeMillis {
                    transE.run()
                }
            logger.info { "End Learning (${timeElapsed}ms)" }
        }
        val extendedModel = ExtendedModel.create(transE, csv.model, exps, copySource = false)
        logger.info { "Start Query Execution..." }
        QueryExecutionFactory.create(query, extendedModel.model).use { execution ->
            ResultSetFormatter.out(System.out, execution.execSelect(), query)
        }
        logger.info { "End Query Execution..." }
        extendedModel.model.close()
        exps.forEach { exp ->
            val label = if (extendedModel.confidenceMode) "Confidence" else "Score"
            print("$label of ${exp.valName} = ")
            println(extendedModel.predictMap[exp.valName])
        }
    }
}
