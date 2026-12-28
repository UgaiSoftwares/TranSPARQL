package com.fujitsu.labs.transe

import org.nd4j.linalg.api.ndarray.INDArray
import org.nd4j.linalg.factory.Nd4j
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.InputStream
import java.io.ObjectInputStream
import java.io.ObjectOutputStream
import java.util.Properties
import java.util.SplittableRandom
import java.util.concurrent.ThreadLocalRandom

/**
 * Mutable training state and prediction vectors for one graph.
 *
 * Finish preparing, training, or loading vectors before sharing an instance with prediction callers.
 * While an instance is serving predictions, keep its vectors and caches read-only. To replace a model,
 * train or load a separate instance and publish it only after it is ready.
 */
abstract class Embedding {
    protected val property = Properties()
    protected val l1Flag: Boolean

    /**
     * Dimension
     */
    protected val n: Int
    protected val method: Int
    protected val rate: Double
    protected val margin: Double

    /**
     *  学習がヘッドのエンティティの数/nbatches 回動くので, エンティティの数が少ない場合は nbatches も小さくする
     */
    protected val nbatches: Int
    protected val nepoch: Int
    protected var id2entity: MutableMap<Int, String> = mutableMapOf()
    protected var id2relation: MutableMap<Int, String> = mutableMapOf()
    protected var relationVec: Array<DoubleArray> = arrayOf()
    var entityVec: Array<DoubleArray> = arrayOf()
    protected var relationNum: Int = 0
    protected var entityNum: Int = 0
    protected val relation2id: MutableMap<String, Int> = mutableMapOf()
    protected val entity2id: MutableMap<String, Int> = mutableMapOf()
    protected val entity2num: MutableMap<Int, Int> = mutableMapOf()

    protected val ok: MutableSet<Triple<Int, Int, Int>> = mutableSetOf()
    protected var res: Double = 0.0
    protected val fbH: MutableList<Int> = mutableListOf()
    protected val fbL: MutableList<Int> = mutableListOf()
    protected val fbR: MutableList<Int> = mutableListOf()

    @Volatile
    var entityNdMap0: Map<String, INDArray> = mapOf()

    @Volatile
    var relationNdMap0: Map<String, INDArray> = mapOf()
    private val srandom = SplittableRandom(System.currentTimeMillis())

    @Synchronized
    protected fun getEntityNdMap(): Map<String, INDArray> {
        if (entityNdMap0.isEmpty()) {
            entityNdMap0 = id2entity.asIterable().associate { it.value to Nd4j.create(entityVec[it.key]) }.toMap()
        }
        return entityNdMap0
    }

    @Synchronized
    protected fun getRelationNdMap(): Map<String, INDArray> {
        if (relationNdMap0.isEmpty()) {
            relationNdMap0 = id2relation.asIterable().associate { it.value to Nd4j.create(relationVec[it.key]) }.toMap()
        }
        return relationNdMap0
    }

    protected class PredictionOptions(
        val threshold: Double? = null,
        val checkActive: () -> Unit = {},
    )

    protected fun rankCandidates(
        candidates: Map<String, INDArray>,
        options: PredictionOptions,
        score: (Map.Entry<String, INDArray>) -> Double,
    ): Map<String, Double> {
        val accepted = mutableListOf<Pair<String, Double>>()
        for (candidate in candidates.entries) {
            options.checkActive()
            val distance = score(candidate)
            if (options.threshold == null || distance < options.threshold) {
                accepted.add(candidate.key to distance)
            }
        }
        options.checkActive()
        accepted.sortWith { first, second ->
            options.checkActive()
            first.second.compareTo(second.second)
        }
        options.checkActive()
        return accepted.toMap()
    }

    constructor() : this(ClassLoader.getSystemResource("params.properties").openStream())

    constructor(fileName: String) : this(FileInputStream(fileName))

    private constructor(stream: InputStream) {
        property.load(stream)
        rate = property.getProperty("rate").toDouble()
        method = property.getProperty("method").toInt()
        margin = property.getProperty("margin").toDouble()
        n = property.getProperty("n").toInt()
        l1Flag = property.getProperty("l1Flag").toBoolean()
        nbatches = property.getProperty("nbatches").toInt()
        nepoch = property.getProperty("nepoch").toInt()
    }

    abstract fun run()

    abstract fun prepare(
        entities: List<String>,
        relations: List<String>,
        triples: List<Triple<String, String, String>>,
    ): Embedding

    /**
     * ヘッドとテールからリレーションを予測するメソッド.
     */
    abstract fun predictRelation0(
        head: String,
        tail: String,
    ): Map<String, Double>

    /**
     * リレーションとテールからヘッドを予測するメソッド.
     */
    abstract fun predictHead0(
        relation: String,
        tail: String,
    ): Map<String, Double>

    /**
     * ヘッドとリレーションからテールを予測するメソッド.
     */
    abstract fun predictTail0(
        head: String,
        relation: String,
    ): Map<String, Double>

    fun predict(
        head: String,
        relation: String,
        tail: String,
        location: String,
        score: Double,
    ): Map<String, Double> = predict(head, relation, tail, location, score) {}

    internal fun predict(
        head: String,
        relation: String,
        tail: String,
        location: String,
        score: Double,
        checkActive: () -> Unit,
    ): Map<String, Double> {
        checkActive()
        val options = PredictionOptions(score, checkActive)
        return when (location) {
            "head" -> scoreHead(relation, tail, options)
            "relation" -> scoreRelation(head, tail, options)
            "tail" -> scoreTail(head, relation, options)
            else -> emptyMap()
        }
    }

    fun predictTail(
        head: String,
        relation: String,
        minScore: Double,
    ): Map<String, Double> = scoreTail(head, relation, PredictionOptions(minScore))

    protected open fun scoreHead(
        relation: String,
        tail: String,
        options: PredictionOptions,
    ): Map<String, Double> = filterPredictions(predictHead0(relation, tail), options)

    protected open fun scoreRelation(
        head: String,
        tail: String,
        options: PredictionOptions,
    ): Map<String, Double> = filterPredictions(predictRelation0(head, tail), options)

    protected open fun scoreTail(
        head: String,
        relation: String,
        options: PredictionOptions,
    ): Map<String, Double> = filterPredictions(predictTail0(head, relation), options)

    private fun filterPredictions(
        scores: Map<String, Double>,
        options: PredictionOptions,
    ): Map<String, Double> =
        scores.filterValues { distance ->
            options.checkActive()
            options.threshold == null || distance < options.threshold
        }

    protected fun rand(
        min: Double,
        max: Double,
    ): Double = min + (max - min) * ThreadLocalRandom.current().nextDouble()

    protected fun normal(
        x: Double,
        miu: Double,
        sigma: Double,
    ): Double = 1.0 / Math.sqrt(2.0 * Math.PI) / sigma * Math.exp(-1.0 * (x - miu) * (x - miu) / (2.0 * sigma * sigma))

    protected fun randn(
        miu: Double,
        sigma: Double,
        min: Double,
        max: Double,
    ): Double {
        var x: Double
        var y: Double
        var dScope: Double
        do {
            x = rand(min, max)
            y = normal(x, miu, sigma)
            dScope = rand(0.0, normal(miu, miu, sigma))
        } while (dScope > y)
        return x
    }

    protected fun vecLen(a: DoubleArray): Double {
        var ret = 0.0
        a.forEach {
            ret += it * it
        }
        return Math.sqrt(ret)
    }

    protected fun norm(a: DoubleArray) {
        val x = vecLen(a)
        if (x > 1) {
            for (ii in a.indices) {
                a[ii] /= x
            }
        }
    }

    protected fun randMax(x: Int): Int = (srandom.nextDouble() * x).toInt()

    protected fun add(
        e1: Int,
        e2: Int,
        r: Int,
    ) {
        fbH.add(e1)
        fbR.add(r)
        fbL.add(e2)
        ok.add(Triple(e1, r, e2))
    }

    data class RankingMetrics(
        val meanRank: Double,
        val hitsAt10: Double,
    )

    data class LinkPredictionMetrics(
        val raw: RankingMetrics,
        val filtered: RankingMetrics,
    )

    protected fun rankLinkPredictions(
        test: List<Triple<Int, Int, Int>>,
        known: Set<Triple<Int, Int, Int>>,
        score: (head: Int, tail: Int, relation: Int) -> Double,
    ): LinkPredictionMetrics {
        var rawRankSum = 0.0
        var filteredRankSum = 0.0
        var rawHits = 0
        var filteredHits = 0
        for ((head, relation, tail) in test) {
            val targetDistance = score(head, tail, relation)
            for (predictHead in listOf(true, false)) {
                var rawRank = 1.0
                var filteredRank = 1.0
                for (entity in 0 until entityNum) {
                    val candidateHead = if (predictHead) entity else head
                    val candidateTail = if (predictHead) tail else entity
                    if (candidateHead == head && candidateTail == tail) continue
                    val distance = score(candidateHead, candidateTail, relation)
                    // Average the tied positions so ranks do not depend on entity ordering.
                    val rankIncrement =
                        when {
                            distance < targetDistance -> 1.0
                            distance == targetDistance -> 0.5
                            else -> continue
                        }
                    rawRank += rankIncrement
                    if (Triple(candidateHead, relation, candidateTail) !in known) {
                        filteredRank += rankIncrement
                    }
                }
                rawRankSum += rawRank
                filteredRankSum += filteredRank
                if (rawRank <= 10.0) rawHits++
                if (filteredRank <= 10.0) filteredHits++
            }
        }
        val count = 2.0 * test.size
        return LinkPredictionMetrics(
            RankingMetrics(rawRankSum / count, rawHits / count),
            RankingMetrics(filteredRankSum / count, filteredHits / count),
        )
    }

    internal fun copyRelationVectors(): Array<DoubleArray> = Array(relationVec.size) { relationVec[it].copyOf() }

    fun saveVectors(fileName: String) {
        ObjectOutputStream(FileOutputStream(fileName)).use { output ->
            output.writeObject(entityVec)
            output.writeObject(relationVec)
            output.writeObject(id2entity)
            output.writeObject(id2relation)
            writeExtraVectors(output)
        }
    }

    @Suppress("UNCHECKED_CAST")
    fun loadVectors(fileName: String) {
        ObjectInputStream(FileInputStream(fileName)).use { input ->
            val entities = input.readObject() as Array<DoubleArray>
            val relations = input.readObject() as Array<DoubleArray>
            val entityNames = input.readObject() as MutableMap<Int, String>
            val relationNames = input.readObject() as MutableMap<Int, String>
            readExtraVectors(input, entities, relations)
            entityVec = entities
            relationVec = relations
            id2entity = entityNames
            id2relation = relationNames
            entityNum = entities.size
            relationNum = relations.size
            entity2id.clear()
            entityNames.forEach { (id, name) -> entity2id[name] = id }
            relation2id.clear()
            relationNames.forEach { (id, name) -> relation2id[name] = id }
            entityNdMap0 = emptyMap()
            relationNdMap0 = emptyMap()
        }
    }

    protected open fun writeExtraVectors(output: ObjectOutputStream) = Unit

    protected open fun readExtraVectors(
        input: ObjectInputStream,
        entities: Array<DoubleArray>,
        relations: Array<DoubleArray>,
    ) = Unit
}
