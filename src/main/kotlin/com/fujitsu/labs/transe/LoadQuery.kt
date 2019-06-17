package com.fujitsu.labs.transe

import com.opencsv.CSVReader
import java.io.BufferedReader
import java.io.FileReader
import java.io.IOException
import mu.KotlinLogging

/**
 * CSVからQueryを読み込んで SPARQLの構文を生成する..
 */
class LoadQuery {
    private val logger = KotlinLogging.logger {}

    /**
     * CSVから生成された SPARQL 構文
     */
    private var queryString = ""

    /**
     * CSVから生成された予測構文
     */
    val exps: MutableList<Exp> = mutableListOf()

    constructor(triples: List<Triple<String, String, String>>) {
        triples.forEach { record ->
            val head: String
            val relation: String
            val tail: String
            logger.debug(record.first + " | " + record.second + " | " + record.third)
            if (isVar(record.first)) {
                val variable = parseVar(record.first)
                head = variable.first
                relation = fixURI(record.second)
                tail = fixURI(record.third)
                exps.add(Exp(head, record.second, record.third, head, "head", variable.second.toDouble()))
                queryString = queryString + "?$head $relation $tail .\n"
            } else if (isVar(record.second)) {
                val variable = parseVar(record.second)
                relation = variable.first
                head = fixURI(record.first)
                tail = fixURI(record.third)
                exps.add(Exp(record.first, relation, record.third, relation, "relation", variable.second.toDouble()))
                queryString = queryString + "$head ?$relation $tail .\n"
            } else if (isVar(record.third)) {
                logger.debug("Third")
                val variable = parseVar(record.third)
                tail = variable.first
                head = fixURI(record.first)
                relation = fixURI(record.second)
                exps.add(Exp(record.first, record.second, tail, tail, "tail", variable.second.toDouble()))
                queryString = queryString + "$head $relation ?$tail .\n"
            } else {
                head = fixURI0(record.first)
                relation = fixURI0(record.second)
                tail = fixURI0(record.third)
                queryString = queryString + "$head $relation $tail .\n"
            }
            logger.debug(queryString)
        }
        queryString = "PREFIX ex: <http://ex.com/>\nSELECT * WHERE {\n $queryString}"
        logger.debug(queryString)
    }

    constructor(fileName: String) {
        var fileReader: BufferedReader? = null
        var csvReader: CSVReader? = null

        try {
            logger.info("--- Read line by line ---")

            fileReader = BufferedReader(FileReader(fileName))
            csvReader = CSVReader(fileReader)

            var record: Array<String>? = csvReader.readNext()
            while (record != null) {
                val head: String
                val relation: String
                val tail: String
                logger.debug(record[0] + " | " + record[1] + " | " + record[2])
                if (isVar(record[0])) {
                    val variable = parseVar(record[0])
                    head = variable.first
                    relation = fixURI(record[1])
                    tail = fixURI(record[2])
                    exps.add(Exp(head, record[1], record[2], head, "head", variable.second.toDouble()))
                    queryString = queryString + "?$head $relation $tail .\n"
                } else if (isVar(record[1])) {
                    val variable = parseVar(record[1])
                    relation = variable.first
                    head = fixURI(record[0])
                    tail = fixURI(record[2])
                    exps.add(Exp(record[0], relation, record[2], relation, "relation", variable.second.toDouble()))
                    queryString = queryString + "$head ?$relation $tail .\n"
                } else if (isVar(record[2])) {
                    val variable = parseVar(record[2])
                    tail = variable.first
                    head = fixURI(record[0])
                    relation = fixURI(record[1])
                    exps.add(Exp(record[0], record[1], tail, tail, "tail", variable.second.toDouble()))
                    queryString = queryString + "$head $relation ?$tail .\n"
                } else {
                    head = fixURI0(record[0])
                    relation = fixURI0(record[1])
                    tail = fixURI0(record[2])
                    queryString = queryString + "$head $relation $tail .\n"
                }
                record = csvReader.readNext()
            }
            queryString = "PREFIX ex: <http://ex.com/>\nSELECT * WHERE {\n $queryString}"
            logger.debug(queryString)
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

    private fun parseVar(str: String): Pair<String, String> {
        val regex0 = """\s*\?\?(\S*)\s*\(([0-9.-]+)\)\s*""".toRegex()
        var result = regex0.matchEntire(str)
        if (result != null) {
            return Pair(result.groupValues[1], result.groupValues[2])
        } else {
            result = """\s*\?\?(\S*)\s*""".toRegex().matchEntire(str)
            return Pair(result!!.groupValues[1], "0.0")
        }
    }

    fun getQueryString() = queryString

    private fun fixURI(str: String): String {
        if (!str.startsWith("http")) {
            return "ex:" + str
        } else {
            return "<$str>"
        }
    }

    private fun fixURI0(str: String): String {
        if (isVar0(str)) {
            return str
        } else if (!str.startsWith("http")) {
            return "ex:" + str
        } else {
            return "<$str>"
        }
    }
}
