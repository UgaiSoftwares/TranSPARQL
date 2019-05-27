package com.fujitsu.labs.transe
import com.opencsv.CSVReader
import org.apache.commons.lang3.tuple.ImmutableTriple
import org.apache.commons.lang3.tuple.Triple
import java.io.BufferedReader
import java.io.FileReader
import java.io.IOException
import mu.KotlinLogging

class LoadCSV(fileName: String) {
    private val logger = KotlinLogging.logger {}
    private val entitySet: MutableSet<String> = mutableSetOf()
    private val relationSet: MutableSet<String> = mutableSetOf()
    private val tripleSet: MutableSet<Triple<String, String, String>> = mutableSetOf()

    init {
        var fileReader: BufferedReader? = null
        var csvReader: CSVReader? = null

        try {
            logger.info("--- Read line by line ---")

            fileReader = BufferedReader(FileReader(fileName))
            csvReader = CSVReader(fileReader)

            var record: Array<String>?

            record = csvReader.readNext()
            while (record != null) {
                logger.debug(record[0] + " | " + record[1] + " | " + record[2])
                entitySet.add(record[0])
                entitySet.add(record[2])
                relationSet.add(record[1])
                tripleSet.add(ImmutableTriple(record[0], record[2], record[1]))
                record = csvReader.readNext()
            }

            csvReader.close()
        } catch (e: Exception) {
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

    fun getEntities(): List<String> = entitySet.toList()
    fun getRelations(): List<String> = relationSet.toList()
    fun getTriples(): List<Triple<String, String, String>> =  tripleSet.toList()

}