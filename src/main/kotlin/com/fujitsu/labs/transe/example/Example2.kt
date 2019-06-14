package com.fujitsu.labs.transe.example

import com.fujitsu.labs.transe.TransE
import com.fujitsu.labs.transe.LoadTSV
import mu.KotlinLogging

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
    } else {
        println("Usage: java -jar TransE.jar graph.ttl query.csv")
    }
}
