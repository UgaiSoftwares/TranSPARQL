package com.fujitsu.labs.transe

import org.apache.commons.lang3.tuple.ImmutableTriple
import org.junit.Assert.*
import org.apache.jena.query.QueryExecutionFactory
import org.apache.jena.query.QueryFactory
import org.apache.jena.query.ResultSetFormatter


class TransETest {

    @org.junit.Test
    fun he2() {
        val transE = TransE()
        val entities = listOf("A", "B", "C", "D")
        assertEquals(4, entities.size)
        val relations = listOf("r1", "r2")
        assertEquals(2, relations.size)
        val triples = listOf(ImmutableTriple("A", "B", "r1"), ImmutableTriple("A", "C", "r1"), ImmutableTriple("A", "D", "r2"))
        assertEquals(3, triples.size)
        transE.prepare(entities, relations, triples).run()
        assertEquals(4, transE.predictTail0("A", "r2").size)
        println(transE.predictTail0("A", "r2"))
        assertEquals(1, transE.predictTail("A", "r2", 0.7).size)
        println(transE.predictTail("A", "r1", -2.0))
    }

    @org.junit.Test
    fun exp() {
        val exp = LoadExp("exp.csv")
        println(exp.getHead())
        println(exp.getVar())
        println(exp.getTail())
        println(exp.getMaxScore())
        val result = exp.parseVar("  ??afo    (0.5)  ")
        println(result.first + ":" + result.second)
    }

    @org.junit.Test
    fun queryTest() {
        val query = LoadQuery("query.csv")
        println(query.getQueryString())
        println(query.getExps())
    }

    @org.junit.Test
    fun rdfTest() {
        val csv = LoadCSV("graph.csv")
        csv.getModel().write(System.out, "TURTLE")
    }


    @org.junit.Test
    fun test1() {
        val csv = LoadCSV("graph.csv")
        val transE = TransE()
        val entities = csv.getEntities()
        val relations = csv.getRelations()
        val triples = csv.getTriples()
        transE.prepare(entities, relations, triples)
        transE.run()
        val query = LoadQuery("query.csv")
        val exp = query.getExps()[0]
        println(exp)
        println(transE.predict(exp.head, exp.relation, exp.tail, exp.varLocation, exp.score))
        println(transE.predict(exp.head, exp.relation, "D", "relation", exp.score))
        println(transE.predict(exp.head, exp.relation, "D", "head", exp.score))
    }

    @org.junit.Test
    fun test2() {
        val csv = LoadCSV("graph.csv")
        val transE = TransE()
        val entities = csv.getEntities()
        val relations = csv.getRelations()
        val triples = csv.getTriples()
        val queryObject = LoadQuery("query.csv")
        transE.prepare(entities, relations, triples)
        transE.run()
        val exps = queryObject.getExps()
        val predictMap = exps.map{ exp -> exp.valName to transE.predict(exp.head, exp.relation, exp.tail, exp.varLocation, exp.score) }.toMap()
         println(predictMap)
        val model = csv.getModel()
        exps.forEach { exp ->
            if (exp.varLocation.equals("tail")) {
                var head = exp.head
                if (!head.startsWith("http")) {
                    head = "http://ex.com/" + head
                }
                var relation = exp.relation
                if (!relation.startsWith("http")) {
                    relation = "http://ex.com/" + relation
                }
                predictMap[exp.valName]!!.forEach {
                    var tail = it.key
                    if (!tail.startsWith("http")) {
                        tail = "http://ex.com/" + tail
                    }
                    model.createResource(head).addProperty(model.createProperty(relation), model.createResource(tail))
                }
            }
        }
        model.write(System.out, "TURTLE")

        println(queryObject.getQueryString())
        val query = QueryFactory.create(queryObject.getQueryString())

        val qexec = QueryExecutionFactory.create(query, model)
        val resultSet = qexec.execSelect()
        ResultSetFormatter.out(System.out,resultSet, query)
        exps.forEach { exp ->
            print("Score of " + exp.valName + " = ")
            println(predictMap[exp.valName])
        }
    }
}
