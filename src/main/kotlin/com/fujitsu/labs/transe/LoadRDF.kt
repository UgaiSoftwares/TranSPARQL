package com.fujitsu.labs.transe
import com.opencsv.CSVReader
import mu.KotlinLogging
import org.apache.jena.rdf.model.ModelFactory
import org.apache.jena.rdf.model.Model
import java.io.BufferedReader

class LoadRDF(fileName: String) {
    private val logger = KotlinLogging.logger {}
    private val entitySet: MutableSet<String> = mutableSetOf()
    private val relationSet: MutableSet<String> = mutableSetOf()
    private val tripleSet: MutableSet<Triple<String, String, String>> = mutableSetOf()
    val model: Model = ModelFactory.createDefaultModel()

    init {
        model.read(fileName, "TURTLE")
        model.listStatements().forEach {
            entitySet.add(it.subject.toString())
            relationSet.add(it.predicate.toString())
            entitySet.add(it.getObject().toString())
            tripleSet.add(Triple(it.subject.toString(),it.getObject().toString(),it.predicate.toString()))
        }
        println(entitySet)
        println(relationSet)
    }

    /**
     * エンティティのリストを得る.
     */
    fun getEntities(): List<String> = entitySet.toList()

    /**
     * リレーションのリストを得る.
     */
    fun getRelations(): List<String> = relationSet.toList()

    /**
     * 3つ組のリストを得る.
     */
    fun getTriples(): List<Triple<String, String, String>> = tripleSet.toList()

}