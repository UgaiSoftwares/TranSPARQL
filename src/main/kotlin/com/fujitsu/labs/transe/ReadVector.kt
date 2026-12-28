package com.fujitsu.labs.transe

import com.opencsv.CSVParserBuilder
import com.opencsv.CSVReaderBuilder
import io.github.oshai.kotlinlogging.KotlinLogging
import org.nd4j.linalg.api.ndarray.INDArray
import org.nd4j.linalg.factory.Nd4j
import java.io.BufferedReader
import java.io.FileReader

/**
 * CSVからグラフデータを読み込む.
 *
 * @constructor
 * CSVのファイル名を入力として、予測モジュールの入力を作成する
 * @param fileName ファイル名.
 */
class ReadVector(
    private val entityVector: String,
    private val relationVector: String,
    private val separator: Char = ',',
) {
    private val logger = KotlinLogging.logger {}
    val entityMap: MutableMap<String, INDArray> = mutableMapOf()
    val relationMap: MutableMap<String, INDArray> = mutableMapOf()

    init {
        Embedding.ensureFloatNd4j()

        logger.info { "--- Read line by line ---" }

        val parser =
            CSVParserBuilder()
                .withSeparator(separator)
                .withIgnoreQuotations(true)
                .build()
        var fileReader = BufferedReader(FileReader(entityVector))
        var csvReader =
            CSVReaderBuilder(fileReader)
                .withCSVParser(parser)
                .build()

        var record: Array<String>? = csvReader.readNext()
        while (record != null) {
            val row = record
            logger.debug { row[0] + " | " + row[1] + " | " + row[2] }
            val vec0 = FloatArray(row.size - 1)
            for (i in 1 until row.size) {
                vec0[i - 1] = row[i].toFloat()
            }
            entityMap[row[0]] = Nd4j.create(vec0)
            record = csvReader.readNext()
        }

        fileReader.close()
        csvReader.close()

        fileReader = BufferedReader(FileReader(relationVector))
        csvReader =
            CSVReaderBuilder(fileReader)
                .withCSVParser(parser)
                .build()
        record = csvReader.readNext()
        while (record != null) {
            val row = record
            logger.debug { row[0] + " | " + row[1] + " | " + row[2] }
            val vec0 = FloatArray(row.size - 1)
            for (i in 1 until row.size) {
                vec0[i - 1] = row[i].toFloat()
            }
            relationMap[row[0]] = Nd4j.create(vec0)
            record = csvReader.readNext()
        }

        fileReader.close()
        csvReader.close()
    }
}
