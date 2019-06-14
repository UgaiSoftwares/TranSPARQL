package com.fujitsu.labs.transe

import org.apache.jena.query.QueryExecutionFactory
import org.apache.jena.query.QueryFactory
import org.apache.jena.query.ResultSetFormatter
import org.assertj.core.api.Assertions.assertThat
import org.junit.Assert
import org.junit.Assert.assertTrue
import java.io.StringWriter

class LoadQueryTest {
    @org.junit.Test
    fun test1() {
        val query = LoadQuery(ClassLoader.getSystemResource("query.csv").path)
        println(query.getQueryString())
        assertTrue(query.getQueryString().startsWith("PREFIX ex: <http:"))
        println(query.exps)
        assertThat(query.exps.size).isEqualTo(2)
        assertThat(query.exps[0]).isEqualTo(Exp("http://ex.com/C", "http://ex.com/r2", "TAIL", "TAIL", "tail", -1.1))
    }

    @org.junit.Test
    fun test2() {
        val query = LoadQuery(ClassLoader.getSystemResource("query2.csv").path)
        println(query.getQueryString())
        assertTrue(query.getQueryString().startsWith("PREFIX ex: <http:"))
        println(query.exps)
        assertThat(query.exps.size).isEqualTo(2)
        assertThat(query.exps[0]).isEqualTo(Exp("http://ex.com/C", "http://ex.com/r2", "TAIL", "TAIL", "tail", -1.1))
    }

    @org.junit.Test
    fun test3() {
        val query = LoadQuery(ClassLoader.getSystemResource("query3.csv").path)
        println(query.getQueryString())
        assertTrue(query.getQueryString().startsWith("PREFIX ex: <http:"))
        println(query.exps)
        assertThat(query.exps.size).isEqualTo(3)
        assertThat(query.exps[0]).isEqualTo(Exp("http://ex.com/C", "http://ex.com/r2", "TAIL", "TAIL", "tail", -1.1))
        assertThat(query.exps[1].varLocation).isEqualTo("head")
        assertThat(query.exps[2].varLocation).isEqualTo("relation")
    }
}