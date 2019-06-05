package com.fujitsu.labs.transe.example

import com.fujitsu.labs.transe.TransE
import com.fujitsu.labs.transe.ExtendedModel
import com.fujitsu.labs.transe.LoadQuery
import com.fujitsu.labs.transe.LoadCSV
import org.apache.jena.query.QueryExecutionFactory
import org.apache.jena.query.QueryFactory
import org.apache.jena.query.ResultSetFormatter
import mu.KotlinLogging

private val logger = KotlinLogging.logger {}

fun main(args: Array<String>) {
    if (args.isNotEmpty() && !args[0].equals("") && !args[1].equals("")) {
        logger.debug("Graph CSV Loading...")
        val csv = LoadCSV(args[0])
        val transE = TransE()
        val entities = csv.getEntities()
        val relations = csv.getRelations()
        val triples = csv.getTriples()
        logger.debug("Query CSV Loading...")
        val queryObject = LoadQuery(args[1])
        transE.prepare(entities, relations, triples)
        logger.debug("Start Learning")
        transE.run()
        logger.debug("End Learning")
        val exps = queryObject.getExps()
        val extendedModel = ExtendedModel(transE, csv.getModel(), exps)
        val query = QueryFactory.create(queryObject.getQueryString())
        logger.debug("Start Query Execution...")
        val resultSet = QueryExecutionFactory.create(query, extendedModel.getModel()).execSelect()
        logger.debug("End Query Execution...")
        ResultSetFormatter.out(System.out, resultSet, query)
        exps.forEach { exp ->
            print("Score of " + exp.valName + " = ")
            println(extendedModel.predictMap[exp.valName])
        }
    } else {
        println("Usage: java -jar TransE.jar graph.csv query.csv")
    }
}
