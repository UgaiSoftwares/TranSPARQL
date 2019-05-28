package com.fujitsu.labs.transe
import com.opencsv.CSVReader
import java.io.BufferedReader
import java.io.FileReader
import java.io.IOException
import mu.KotlinLogging

/**
 * 問い合わせを記述したCSVをロードして、問い合わせデータを作成する
 *
 * @constructor
 * 問い合わせを記述したCSVのファイル名を入力とする.
 * @param fileName 問い合わせを記述したCSVのファイル名
 */
class LoadExp(fileName: String) {
    private val logger = KotlinLogging.logger {}
    private var head: String? = null
    private var relation: String? = null
    private var maxScore: Double? = null

    init {
        var fileReader: BufferedReader? = null
        var csvReader: CSVReader? = null

        try {
            logger.info("--- Read line by line ---")

            fileReader = BufferedReader(FileReader(fileName))
            csvReader = CSVReader(fileReader)

            val record: Array<String>? = csvReader.readNext()
            if (record != null) {
                logger.debug(record[0] + " | " + record[1] + " | " + record[2])
                head = record[0]
                relation = record[1]
                maxScore = record[2].toDouble()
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

    /**
     * ヘッドを得る.
     */
    fun getHead(): String? = head

    /**
     * リレーションを得る.
     */
    fun getRelation(): String? = relation

    /**
     * スコアを得る.
     */
    fun getMaxScore(): Double? = maxScore
}
