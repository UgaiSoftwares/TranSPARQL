package com.fujitsu.labs.transe
import com.opencsv.CSVReader
import java.io.BufferedReader
import java.io.FileReader
import java.io.IOException
import mu.KotlinLogging

/**
 * CSVからQueryを読み込んで SPARQLの構文を生成する..
 */
class LoadQuery(fileName:String) {
    private val logger = KotlinLogging.logger {}
    private var head: String? = null
    private var relation: String? = null
    private var tail: String? = null
    private var queryString = ""
    private val expList: MutableList<Exp> = mutableListOf()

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
                    relation = record[1]
                    if(!relation!!.startsWith("http")) {
                        relation = "ex:" + relation
                    }
                    tail = record[2]
                    if(!tail!!.startsWith("http")) {
                        tail = "ex:" + tail
                    }
                    expList.add(Exp(head!!,record[1],record[2],head!!, "head", variable.second.toDouble()))
                    queryString = queryString + "?${head} ${relation} ${tail} .\n"
                } else if (isVar(record[1])) {
                    val variable = parseVar(record[1])
                    relation = variable.first
                    head = record[0]
                    if(!head!!.startsWith("http")) {
                        head = "ex:" + head
                    }
                    tail = record[2]
                    if(!tail!!.startsWith("http")) {
                        tail = "ex:" + tail
                    }
                    expList.add(Exp(record[0],relation!!,record[2],relation!!, "relation", variable.second.toDouble()))
                    queryString = queryString +  "${head} ?${relation} ${tail} .\n"
                } else if (isVar(record[2])) {
                    val variable = parseVar(record[2])
                    tail = variable.first
                    head = record[0]
                    if(!head!!.startsWith("http")) {
                        head = "ex:" + head
                    }
                    relation = record[1]
                    if(!relation!!.startsWith("http")) {
                        relation = "ex:" + relation
                    }
                    expList.add(Exp(record[0],record[1],tail!!,tail!!, "tail", variable.second.toDouble()))
                    queryString = queryString +  "${head} ${relation} ?${tail} .\n"
                } else {
                    head = record[0]
                    if(!isVar0(head!!) && !head!!.startsWith("http")) {
                        head = "ex:" + head
                    }
                    relation = record[1]
                    if(!isVar0(relation!!) && !relation!!.startsWith("http")) {
                        relation = "ex:" + relation
                    }
                    tail = record[2]
                    if(!isVar0(tail!!) && !tail!!.startsWith("http")) {
                        tail = "ex:" + tail
                    }
                    queryString = queryString +  "${head} ${relation} ${tail} .\n"
                }
                record = csvReader.readNext()
            }
            queryString = "PREFIX ex: <http://ex.com/>\nSELECT * WHERE {\n ${queryString}}"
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
        val regex = """\s*\?\?(\S*)\s*\(([0-9.-]+)\)\s*""".toRegex()
        val result = regex.matchEntire(str)
        return Pair(result!!.groupValues[1], result.groupValues[2])
    }

    fun getQueryString() = queryString

    fun getExps() = expList

}