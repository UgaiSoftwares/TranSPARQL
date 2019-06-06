package com.fujitsu.labs.transe.example

import com.fujitsu.labs.transe.TransE
import com.fujitsu.labs.transe.LoadTSV
import com.fujitsu.labs.transe.LoadQuery
import com.fujitsu.labs.transe.ExtendedModel
import mu.KotlinLogging
import org.apache.jena.query.QueryExecutionFactory
import org.apache.jena.query.QueryFactory
import org.apache.jena.query.ResultSetFormatter

private val logger = KotlinLogging.logger {}

fun main(args: Array<String>) {
    if (args.isNotEmpty() && !args[0].equals("") && !args[1].equals("")) {
        logger.info("RDF Graph Loading...")
        val csv = LoadTSV(args[0])
        val transE = TransE()
        val entities = csv.getEntities()
        val relations = csv.getRelations()
        val triples = csv.getTriples()
        transE.prepare(entities, relations, triples)
        logger.info("Start Learning")
        transE.run()
        logger.info("End Learning")
/*
        logger.info("Query CSV Loading...")
        val queryObject = LoadQuery(args[1])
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
*/
    } else {
        println("Usage: java -jar TransE.jar graph.ttl query.csv")
    }
}
