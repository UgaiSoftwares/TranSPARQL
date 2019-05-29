package com.fujitsu.labs.transe

import org.apache.commons.lang3.tuple.ImmutableTriple
import org.junit.Assert.*

class TransETest {

    @org.junit.Test
    fun he2() {
        val transE = TransE()
        val entities = listOf("A", "B", "C", "D")
        assertEquals(4, entities.size)
        val relations = listOf("r1", "r2")
        assertEquals(2, relations.size)
        val triples = listOf(ImmutableTriple("A", "B", "r1"),ImmutableTriple("A", "C", "r1"),ImmutableTriple("A", "D", "r2"))
        assertEquals(3, triples.size)
        transE.prepare(entities, relations, triples).run()
        assertEquals(4, transE.predictTail0("A","r2").size)
        println(transE.predictTail0("A","r2"))
        assertEquals(1, transE.predictTail("A","r2", 0.7).size)
        println(transE.predictTail("A","r2", 0.7))
    }
}
