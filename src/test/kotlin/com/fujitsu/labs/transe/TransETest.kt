package com.fujitsu.labs.transe

import kotlinx.coroutines.async
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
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
        val triples = listOf(Triple("A", "B", "r1"), Triple("A", "C", "r1"), Triple("A", "D", "r2"))
        assertEquals(3, triples.size)
        transE.prepare(entities, relations, triples).run()
        assertEquals(4, transE.predictTail0("A", "r2").size)
        println(transE.predictTail0("A", "r2"))
        assertEquals(1, transE.predictTail("A", "r2", 0.7).size)
        println(transE.predictTail("A", "r1", -2.0))
    }

    @org.junit.Test
    fun queryTest() {
        val query = LoadQuery("query.csv")
        println(query.getQueryString())
        println(query.getExps())
    }

    @org.junit.Test
    fun coroutineTest() = runBlocking() {
        println("start")
        val text = async {
            println("test2")
            "coroutine!"
        }.await()
        val text2 = async {
            println("test3")
            "coroutine!111"
        }.await()
        println("end")
        println(text2)
        println(text)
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
        val exp = query.getExps().first()
        println(exp)
        println(transE.predict(exp.head, exp.relation, exp.tail, exp.varLocation, exp.score))
        println(transE.predict(exp.head, exp.relation, "D", "relation", exp.score))
        println(transE.predict(exp.head, exp.relation, "D", "head", exp.score))
    }
    @org.junit.Test
    fun loadTest() {
        val csv = LoadCSV("graph.csv")
        val transE = TransE()
        transE.loadVectors("VectorObject.save")
        val queryObject = LoadQuery("query.csv")
        val exps = queryObject.getExps()
        println(exps)
        val model = csv.getModel()
        val extendedModel = ExtendedModel(transE, model, exps)
        extendedModel.getModel().write(System.out, "TURTLE")
    }

    @org.junit.Test
    fun saveTest() {
            val csv = LoadCSV("graph.csv")
            val transE = TransE()
            val entities = csv.getEntities()
            val relations = csv.getRelations()
            val triples = csv.getTriples()
            transE.prepare(entities, relations, triples)
            transE.run()
            transE.saveVectors("VectorObject.save")
            transE.loadVectors("VectorObject.save")
        val queryObject = LoadQuery("query.csv")
        val exps = queryObject.getExps()
        println(exps)
        val model = csv.getModel()
        val extendedModel = ExtendedModel(transE, model, exps)
        extendedModel.getModel().write(System.out, "TURTLE")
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
        println(exps)
        val model = csv.getModel()
        val extendedModel = ExtendedModel(transE, model, exps)
        extendedModel.getModel().write(System.out, "TURTLE")

        println(queryObject.getQueryString())
        val query = QueryFactory.create(queryObject.getQueryString())

        val resultSet = QueryExecutionFactory.create(query, extendedModel.getModel()).execSelect()
        ResultSetFormatter.out(System.out, resultSet, query)
        exps.forEach { exp ->
            print("Score of " + exp.valName + " = ")
            println(extendedModel.predictMap[exp.valName])
        }
    }
}
