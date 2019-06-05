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
        val entities = listOf("http://ex.com/A", "http://ex.com/B", "http://ex.com/C", "http://ex.com/D")
        assertEquals(4, entities.size)
        val relations = listOf("http://ex.com/r1", "http://ex.com/r2")
        assertEquals(2, relations.size)
        val triples = listOf(Triple("http://ex.com/A", "http://ex.com/B", "http://ex.com/r1"), Triple("http://ex.com/A", "http://ex.com/C", "http://ex.com/r1"), Triple("http://ex.com/A", "http://ex.com/D", "http://ex.com/r2"))
        assertEquals(3, triples.size)
        transE.prepare(entities, relations, triples).run()
        assertEquals(4, transE.predictTail0("http://ex.com/A", "http://ex.com/r2").size)
        println(transE.predictTail0("http://ex.com/A", "http://ex.com/r2"))
        assertEquals(1, transE.predictTail("http://ex.com/A", "http://ex.com/r2", 0.7).size)
        println(transE.predictTail("http://ex.com/A", "http://ex.com/r1", -2.0))
    }

    @org.junit.Test
    fun rdfLoaderTest() {
        val loader = LoadRDF("sample.ttl")
    }

    @org.junit.Test
    fun rdfLoaderTest2() {
        val loader = LoadRDF("sample.ttl")
        val transE = TransE()
        transE.prepare(loader.getEntities(), loader.getRelations(), loader.getTriples())
        transE.run()
        println(transE.predict("http://ex.com/0", "http://purl.org/net/ns/doas#author", "D", "tail", 0.0))
    }

    @org.junit.Test
    fun rdfLoaderTest3() {
        val loader = LoadRDF("sample.ttl")
        val transE = TransE()
        transE.prepare(loader.getEntities(), loader.getRelations(), loader.getTriples())
        transE.run()
        val query = LoadQuery("query2.csv")
        val exp = query.getExps().first()
        println(exp)
        println(transE.predict(exp.head, exp.relation, exp.tail, exp.varLocation, exp.score))
    }

    @org.junit.Test
    fun rdfLoaderTest4() {
        val loader = LoadRDF("SpeckledBand.ttl")
        val transE = TransE()
        transE.prepare(loader.getEntities(), loader.getRelations(), loader.getTriples())
        transE.run()
        val queryObject = LoadQuery("query3.csv")
        val exps = queryObject.getExps()
        println(exps.first())
        val model = loader.model
        val extendedModel = ExtendedModel(transE, model, exps)
//        extendedModel.model.write(System.out, "TURTLE")

        println(queryObject.getQueryString())
        val query = QueryFactory.create(queryObject.getQueryString())

        val resultSet = QueryExecutionFactory.create(query, extendedModel.model).execSelect()
        ResultSetFormatter.out(System.out, resultSet, query)
        exps.forEach { exp ->
            print("Score of " + exp.valName + " = ")
            println(extendedModel.predictMap[exp.valName])
        }
    }

    @org.junit.Test
    fun queryTest() {
        val query = LoadQuery("query.csv")
        println(query.getQueryString())
        assertEquals(2,query.getExps().size)
    }

    @org.junit.Test
    fun rdfTest() {
        val csv = LoadCSV("graph.csv")
        csv.model.write(System.out, "TURTLE")
        assertEquals(4, csv.getEntities().size)
        assertEquals(3, csv.getRelations().size)
        assertEquals(4, csv.getTriples().size)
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
        println(transE.predict(exp.head, exp.relation, "http://ex.com/D", "relation", exp.score))
        println(transE.predict(exp.head, exp.relation, "http://ex.com/D", "head", exp.score))
    }
    @org.junit.Test
    fun loadTest() {
        val csv = LoadCSV("graph.csv")
        val transE = TransE()
        transE.loadVectors("VectorObject.save")
        val queryObject = LoadQuery("query.csv")
        val exps = queryObject.getExps()
        println(exps)
        val model = csv.model
        val extendedModel = ExtendedModel(transE, model, exps)
        extendedModel.model.write(System.out, "TURTLE")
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
        val model = csv.model
        val extendedModel = ExtendedModel(transE, model, exps)
        extendedModel.model.write(System.out, "TURTLE")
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
        val model = csv.model
        val extendedModel = ExtendedModel(transE, model, exps)
        extendedModel.model.write(System.out, "TURTLE")

        println(queryObject.getQueryString())
        val query = QueryFactory.create(queryObject.getQueryString())

        val resultSet = QueryExecutionFactory.create(query, extendedModel.model).execSelect()
        ResultSetFormatter.out(System.out, resultSet, query)
        exps.forEach { exp ->
            print("Score of " + exp.valName + " = ")
            println(extendedModel.predictMap[exp.valName])
        }
    }
}
