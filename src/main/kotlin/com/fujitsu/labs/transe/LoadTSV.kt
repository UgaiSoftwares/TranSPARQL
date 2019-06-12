package com.fujitsu.labs.transe

import com.opencsv.CSVParserBuilder
import com.opencsv.CSVReader
import com.opencsv.CSVReaderBuilder
import java.io.BufferedReader
import java.io.FileReader
import java.io.IOException
import mu.KotlinLogging
import org.apache.jena.rdf.model.ModelFactory
import org.apache.jena.rdf.model.Model

/**
 * CSVからグラフデータを読み込む.
 *
 * @constructor
 * CSVのファイル名を入力として、予測モジュールの入力を作成する
 * @param fileName ファイル名.
 */
class LoadTSV(fileName: String) {
    private val logger = KotlinLogging.logger {}
    private val entitySet: MutableSet<String> = mutableSetOf()
    private val relationSet: MutableSet<String> = mutableSetOf()
    private val tripleSet: MutableSet<Triple<String, String, String>> = mutableSetOf()

    /**
     * RDFのモデルを得る.
     */
    val model: Model = ModelFactory.createDefaultModel()

    init {
        var fileReader: BufferedReader? = null
        var csvReader: CSVReader? = null

        try {
            logger.info("--- Read line by line ---")

            fileReader = BufferedReader(FileReader(fileName))
            val parser = CSVParserBuilder()
                    .withSeparator('\t')
                    .withIgnoreQuotations(true)
                    .build()
            csvReader = CSVReaderBuilder(fileReader)
                    .withCSVParser(parser)
                    .build()

            var record: Array<String>?

            record = csvReader.readNext()
            while (record != null) {
                logger.debug(record[0] + " | " + record[1] + " | " + record[2])
                entitySet.add(record[0])
                entitySet.add(record[2])
                relationSet.add(record[1])
                tripleSet.add(Triple(record[0], record[2], record[1]))
                var head = record[0]
                if (!head.startsWith("http")) {
                    head = "http://ex.com/" + head
                }
                var relation = record[1]
                if (!relation.startsWith("http")) {
                    relation = "http://ex.com/" + relation
                }
                var tail = record[2]
                if (!tail.startsWith("http")) {
                    tail = "http://ex.com/" + tail
                }

                model.createResource(head).addProperty(model.createProperty(relation), model.createResource(tail))
                record = csvReader.readNext()
            }

            csvReader.close()
        } catch (e: IOException) {
            logger.error("Reading CSV Error!")
            e.printStackTrace()
        } finally {
            try {
                fileReader!!.close()
                csvReader!!.close()
            } catch (e: IOException) {
                logger.error("Closing fileReader/csvParser Error!")
            }
        }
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
