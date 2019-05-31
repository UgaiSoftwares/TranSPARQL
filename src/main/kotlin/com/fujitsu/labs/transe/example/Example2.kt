package com.fujitsu.labs.transe.example

import com.fujitsu.labs.transe.TransE
import com.fujitsu.labs.transe.LoadCSV
import com.fujitsu.labs.transe.LoadExp

fun main(args: Array<String>) {
    if (args.isNotEmpty() && !args[0].equals("") && !args[1].equals("")) {
        val csv = LoadCSV(args[0])
        val transE = TransE()
        val entities = csv.getEntities()
        val relations = csv.getRelations()
        val triples = csv.getTriples()
        transE.prepare(entities, relations, triples)
        transE.run()
        val exp = LoadExp(args[1])
        val predict = transE.predict(exp.getHead()!!, exp.getRelation()!!, exp.getTail()!!, exp.getVar(), exp.getMaxScore()!!)
        println(predict)
        val model = csv.getModel()
        if(exp.getVar().equals("tail")) {
            predict.iterator().forEach {
                model.createResource(exp.getHead()).addProperty(model.createProperty(exp.getRelation()), model.createResource(it.key))
            }
        }

    } else {
        println("Usage: java -jar TransE.jar graph.csv exp.csv")
    }
}
