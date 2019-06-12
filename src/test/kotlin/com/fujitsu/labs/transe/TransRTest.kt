package com.fujitsu.labs.transe

import org.junit.Assert

class TransRTest {
    @org.junit.Test
    fun he2() {
        val transE = TransR()
        val entities = listOf("http://ex.com/A", "http://ex.com/B", "http://ex.com/C", "http://ex.com/D")
        Assert.assertEquals(4, entities.size)
        val relations = listOf("http://ex.com/r1", "http://ex.com/r2")
        Assert.assertEquals(2, relations.size)
        val triples = listOf(Triple("http://ex.com/A", "http://ex.com/B", "http://ex.com/r1"), Triple("http://ex.com/A", "http://ex.com/C", "http://ex.com/r1"), Triple("http://ex.com/A", "http://ex.com/D", "http://ex.com/r2"))
        Assert.assertEquals(3, triples.size)
        transE.prepare(entities, relations, triples)
        transE.run()
        println(transE.entityVec[0].toList())
        Assert.assertEquals(4, transE.predictTail0("http://ex.com/A", "http://ex.com/r2").size)
        println(transE.predictTail0("http://ex.com/A", "http://ex.com/r2"))
        Assert.assertEquals(0, transE.predictTail("http://ex.com/A", "http://ex.com/r2", 0.7).size)
        println(transE.predictTail("http://ex.com/A", "http://ex.com/r1", -2.0))
    }
}