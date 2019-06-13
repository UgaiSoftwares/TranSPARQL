package com.fujitsu.labs.transe.example

import com.fujitsu.labs.transe.TransE
import com.fujitsu.labs.transe.TransR
import com.fujitsu.labs.transe.LoadRDF
import com.fujitsu.labs.transe.LoadCSV
import com.fujitsu.labs.transe.LoadQuery
import com.fujitsu.labs.transe.ExtendedModel
import com.fujitsu.labs.transe.Embedding
import org.apache.jena.query.QueryExecutionFactory
import org.apache.jena.query.QueryFactory
import org.apache.jena.query.ResultSetFormatter
import mu.KotlinLogging
import org.apache.commons.cli.HelpFormatter
import org.apache.commons.cli.Options
import org.apache.commons.cli.DefaultParser
import kotlin.system.exitProcess

private val logger = KotlinLogging.logger {}

fun main(args: Array<String>) {
    val options = Options()
    options.addOption("h", false, "display this help")
    options.addOption("s", true, "save the vectors")
    options.addOption("l", true, "load the vectors")
    options.addOption("e", true, "algorithm (TransE, TransR")
    options.addOption("r", true, "format of RDF (default: TURTLE)")
    val parser = DefaultParser()
    val cmd = parser.parse(options, args)
    if (cmd.hasOption("h")) {
        val formatter = HelpFormatter()
        formatter.printHelp("TransE [OPTIONS] graph.ttl query.csv", options)
        exitProcess(0)
    }
    val cmds = cmd.args
    logger.info("RDF Graph Loading...")
    val csv =
            if (cmd.hasOption("r")) {
                val lang = cmd.getOptionValue("r")
                if (lang.equals("CSV")) {
                    LoadCSV(cmds[0])
                } else {
                    LoadRDF(cmds[0], lang)
                }
            } else {
                LoadRDF(cmds[0])
            }
    var transE: Embedding =
            if (cmd.hasOption("e") && cmd.getOptionValue("e").equals("TransR")) {
                TransR()
            } else {
                TransE()
            }
    if (cmd.hasOption("s")) {
        val entities = csv.entities
        val relations = csv.relations
        val triples = csv.triples
        transE.prepare(entities, relations, triples)
        logger.info("Start Learning")
        transE.run()
        logger.info("End Learning")
        transE.saveVectors(cmd.getOptionValue("s"))
    } else {
        if (cmd.hasOption("l")) {
            logger.info("Vector Loading...")
            transE.loadVectors(cmd.getOptionValue("l"))
        } else {
            val entities = csv.entities
            val relations = csv.relations
            val triples = csv.triples
            transE.prepare(entities, relations, triples)
            logger.info("Start Learning")
            transE.run()
            logger.info("End Learning")
        }
        logger.info("Query CSV Loading...")
        val queryObject = LoadQuery(cmds[1])
        val exps = queryObject.getExps()
        val extendedModel = ExtendedModel(transE, csv.model, exps)
        val query = QueryFactory.create(queryObject.getQueryString())
        logger.info("Start Query Execution...")
        val resultSet = QueryExecutionFactory.create(query, extendedModel.model).execSelect()
        logger.info("End Query Execution...")
        ResultSetFormatter.out(System.out, resultSet, query)
        exps.forEach { exp ->
            print("Score of " + exp.valName + " = ")
            println(extendedModel.predictMap[exp.valName])
        }
    }
}
