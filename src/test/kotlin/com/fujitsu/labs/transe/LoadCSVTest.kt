package com.fujitsu.labs.transe

import org.apache.jena.rdf.model.ModelFactory
import org.assertj.core.api.Assertions.assertThat
import java.io.StringReader

class LoadCSVTest {
    private val sharedGraph =
        """
        @prefix ex: <http://ex.com/> .
        ex:A ex:r1 ex:B, ex:C .
        ex:C ex:r2 ex:D .
        ex:B ex:r3 ex:D .
        <http://aaa.com/B> ex:r3 <http://aaa.com/D> .
        """.trimIndent()

    @org.junit.Test
    fun test1() {
        val file = ClassLoader.getSystemResource("graph.csv").path
        val csv = LoadCSV(file)
        assertThat(csv.entities.size).isEqualTo(6)
        assertThat(csv.relations.size).isEqualTo(3)
        assertThat(csv.triples.size).isEqualTo(6)

        val expected = ModelFactory.createDefaultModel().read(StringReader("$sharedGraph\nex:D ex:r2 ex:A ."), null, "TURTLE")
        assertThat(csv.model.isIsomorphicWith(expected)).describedAs("CSV graph matches the expected RDF triples").isTrue()
    }

    @org.junit.Test
    fun test2() {
        val file = ClassLoader.getSystemResource("graph.tsv").path
        val csv = LoadCSV(file, '\t')
        assertThat(csv.entities.size).isEqualTo(6)
        assertThat(csv.relations.size).isEqualTo(3)
        assertThat(csv.triples.size).isEqualTo(5)

        val expected = ModelFactory.createDefaultModel().read(StringReader(sharedGraph), null, "TURTLE")
        assertThat(csv.model.isIsomorphicWith(expected)).describedAs("TSV graph matches the expected RDF triples").isTrue()
    }
}
