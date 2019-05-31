package com.fujitsu.labs.transe
import com.opencsv.CSVReader
import java.io.BufferedReader
import java.io.FileReader
import java.io.IOException
import mu.KotlinLogging

class LoadQuery(fileName:String) {
    private val logger = KotlinLogging.logger {}
    private var head: String? = null
    private var relation: String? = null
    private var tail: String? = null
    private var maxScore: Double? = null
    private var varLocation = "head"

    init {
        var fileReader: BufferedReader? = null
        var csvReader: CSVReader? = null

        try {
            logger.info("--- Read line by line ---")

            fileReader = BufferedReader(FileReader(fileName))
            csvReader = CSVReader(fileReader)

            var record: Array<String>? = csvReader.readNext()
            while (record != null) {
                logger.debug(record[0] + " | " + record[1] + " | " + record[2])
                if (isVar(record[0])) {
                    val variable = parseVar(record[0])
                    head = variable.first
                    maxScore = variable.second.toDouble()
                    varLocation = "head"
                    relation = record[1]
                    tail = record[2]
                } else if (isVar(record[1])) {
                    val variable = parseVar(record[1])
                    relation = variable.first
                    maxScore = variable.second.toDouble()
                    varLocation = "relation"
                    head = record[0]
                    tail = record[2]
                } else if (isVar(record[2])) {
                    val variable = parseVar(record[2])
                    tail = variable.first
                    maxScore = variable.second.toDouble()
                    varLocation = "tail"
                    head = record[0]
                    relation = record[1]
                } else {
                    head = record[0]
                    if(!isVar0(head!!) && !head!!.startsWith("http")) {
                        head
                    }
                }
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

    private fun isVar(str: String): Boolean = str.startsWith("??")

    private fun isVar0(str: String): Boolean = str.startsWith("?")

    fun parseVar(str: String): Pair<String, String> {
        val regex = """\s*\?\?(\S*)\s*\(([0-9.-]+)\)\s*""".toRegex()
        val result = regex.matchEntire(str)
        return Pair(result!!.groupValues[1], result.groupValues[2])
    }

}