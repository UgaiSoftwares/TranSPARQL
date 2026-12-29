package com.fujitsu.labs.transe

import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import org.nd4j.linalg.api.buffer.DataBuffer
import org.nd4j.linalg.api.ndarray.INDArray
import org.nd4j.linalg.api.ops.impl.accum.distances.EuclideanDistance
import org.nd4j.linalg.api.ops.impl.accum.distances.ManhattanDistance
import org.nd4j.linalg.factory.Nd4j
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.ObjectInputStream
import java.io.ObjectOutputStream
import java.util.Properties
import java.util.SplittableRandom
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.sqrt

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
    protected val rate: Float
    protected val margin: Float

    /**
     *  学習がヘッドのエンティティの数/nbatches 回動くので, エンティティの数が少ない場合は nbatches も小さくする
     */
    protected val nbatches: Int
    protected val nepoch: Int
    protected var id2entity: MutableMap<Int, String> = mutableMapOf()
    protected var id2relation: MutableMap<Int, String> = mutableMapOf()
    protected var relationVec: Array<FloatArray> = arrayOf()
    var entityVec: Array<FloatArray> = arrayOf()
    protected var relationNum: Int = 0
    protected var entityNum: Int = 0
    protected val relation2id: MutableMap<String, Int> = mutableMapOf()
    protected val entity2id: MutableMap<String, Int> = mutableMapOf()
    protected val entity2num: MutableMap<Int, Int> = mutableMapOf()

    protected val ok: MutableSet<Triple<Int, Int, Int>> = mutableSetOf()
    protected var res: Float = 0f
    protected val fbH: MutableList<Int> = mutableListOf()
    protected val fbL: MutableList<Int> = mutableListOf()
    protected val fbR: MutableList<Int> = mutableListOf()

    @Volatile
    var entityNdMap0: Map<String, INDArray> = mapOf()
        set(value) {
            field = floatVectors(value)
        }

    @Volatile
    var relationNdMap0: Map<String, INDArray> = mapOf()
        set(value) {
            field = floatVectors(value)
        }
    private val srandom = SplittableRandom(System.currentTimeMillis())

    @Synchronized
    protected fun getEntityNdMap(): Map<String, INDArray> {
        ensureFloatNd4j()
        if (entityNdMap0.isEmpty()) {
            entityNdMap0 = id2entity.asIterable().associate { it.value to Nd4j.create(entityVec[it.key]) }.toMap()
        }
        return entityNdMap0
    }

    @Synchronized
    protected fun getRelationNdMap(): Map<String, INDArray> {
        ensureFloatNd4j()
        if (relationNdMap0.isEmpty()) {
            relationNdMap0 = id2relation.asIterable().associate { it.value to Nd4j.create(relationVec[it.key]) }.toMap()
        }
        return relationNdMap0
    }

    protected class PredictionOptions(
        val threshold: Float? = null,
        val checkActive: () -> Unit = {},
        val parallelism: Int = 1,
        val confidence: ((Float) -> Float)? = null,
    ) {
        fun score(raw: Float): Float = confidence?.invoke(raw) ?: raw

        fun accepts(value: Float): Boolean = threshold == null || if (confidence == null) value < threshold else value >= threshold

        fun compare(
            first: Float,
            second: Float,
        ): Int = if (confidence == null) first.compareTo(second) else second.compareTo(first)
    }

    internal val usesPredictionConfidence: Boolean
        get() =
            when (val mode = property.getProperty("predictionScoreMode", "confidence").trim()) {
                "distance" -> false
                "confidence" -> true
                else -> throw IllegalArgumentException("Unknown predictionScoreMode: $mode")
            }

    private val predictionCalibration =
        lazy {
            if (!usesPredictionConfidence) {
                null
            } else {
                val prefix = "confidence.${javaClass.simpleName}"

                fun coefficient(name: String): Float =
                    requireNotNull(property.getProperty("$prefix.$name")?.toFloatOrNull()?.takeIf(Float::isFinite)) {
                        "Confidence mode requires a finite $prefix.$name"
                    }
                val intercept = coefficient("intercept")
                val slope = coefficient("slope")
                require(slope > 0f) { "$prefix.slope must be positive" }
                val calibrate: (Float) -> Float = { raw ->
                    val logit = intercept - slope * raw
                    val e = exp(-abs(logit))
                    if (logit >= 0f) 1f / (1f + e) else e / (1f + e)
                }
                calibrate
            }
        }

    internal fun configurePredictionScoreMode(mode: String) {
        check(!predictionCalibration.isInitialized()) { "Set the prediction score mode before running a prediction" }
        require(mode == "confidence" || mode == "distance") { "Unknown predictionScoreMode: $mode" }
        property.setProperty("predictionScoreMode", mode)
    }

    internal fun validatePredictionConfiguration() {
        predictionCalibration.value
    }

    private fun predictionOptions(
        threshold: Float,
        checkActive: () -> Unit = {},
        parallelism: Int = 1,
    ): PredictionOptions {
        val calibration = predictionCalibration.value
        require(calibration == null || threshold in 0f..1f) { "Confidence thresholds must be between 0 and 1" }
        return PredictionOptions(threshold, checkActive, parallelism, calibration)
    }

    protected fun <T> rankCandidates(
        candidates: Map<String, T>,
        options: PredictionOptions,
        score: (Map.Entry<String, T>) -> Float,
    ): Map<String, Float> {
        fun scan(
            entries: Iterable<Map.Entry<String, T>>,
            checkActive: () -> Unit,
        ) = buildList {
            for (candidate in entries) {
                checkActive()
                val value = options.score(score(candidate))
                if (options.accepts(value)) {
                    add(candidate.key to value)
                }
            }
        }

        val workers = (candidates.size / MIN_CANDIDATES_PER_WORKER).coerceIn(1, options.parallelism)
        val accepted =
            if (workers == 1) {
                scan(candidates.entries, options.checkActive).toMutableList()
            } else {
                val entries = candidates.entries.toList()
                runBlocking {
                    List(workers) { worker ->
                        val from = (entries.size.toLong() * worker / workers).toInt()
                        val until = (entries.size.toLong() * (worker + 1) / workers).toInt()
                        async(computeDispatcher) {
                            scan(entries.subList(from, until)) {
                                ensureActive()
                                options.checkActive()
                            }
                        }
                    }.awaitAll().flatten().toMutableList()
                }
            }
        options.checkActive()
        accepted.sortWith { first, second ->
            options.checkActive()
            options.compare(first.second, second.second)
        }
        options.checkActive()
        return accepted.toMap()
    }

    companion object {
        const val DEFAULT_EVALUATION_PARALLELISM = 8
        private const val MIN_CANDIDATES_PER_WORKER = 1024

        private val computeDispatcher by lazy {
            // Synchronous callers may occupy Dispatchers.Default while waiting for evaluation.
            Executors
                .newFixedThreadPool(DEFAULT_EVALUATION_PARALLELISM) { task ->
                    Thread(task, "transparql-worker").apply { isDaemon = true }
                }.asCoroutineDispatcher()
        }

        // ND4J 0.9.1 allocates from a global dtype even when given a FloatArray.
        internal fun ensureFloatNd4j() {
            if (Nd4j.dataType() != DataBuffer.Type.FLOAT) Nd4j.setDataType(DataBuffer.Type.FLOAT)
        }

        private fun floatVectors(vectors: Map<String, INDArray>): Map<String, INDArray> {
            if (vectors.isEmpty()) return vectors
            ensureFloatNd4j()
            if (vectors.values.all { it.data().dataType() == DataBuffer.Type.FLOAT }) return vectors
            return vectors.mapValues { (_, vector) ->
                if (vector.data().dataType() == DataBuffer.Type.FLOAT) {
                    vector
                } else {
                    Nd4j.create(FloatArray(vector.length()) { vector.getFloat(it) }).reshape(*vector.shape())
                }
            }
        }

        internal fun readProperties(fileName: String? = null): Properties {
            val input =
                if (fileName == null) {
                    checkNotNull(Embedding::class.java.getResourceAsStream("/params.properties")) { "Cannot find params.properties" }
                } else {
                    FileInputStream(fileName)
                }
            return input.use { stream -> Properties().apply { load(stream) } }
        }
    }

    protected val evaluationParallelism: Int
        get() = property.getProperty("evaluationParallelism")?.toInt() ?: DEFAULT_EVALUATION_PARALLELISM

    internal val searchParallelism: Int
        get() = property.getProperty("searchParallelism")?.toInt() ?: 1

    protected fun initializeIndices(
        size: Int,
        workPerIndex: Long,
        initialize: (Int) -> Unit,
    ) {
        val parallelism = property.getProperty("initializationParallelism")?.toInt() ?: DEFAULT_EVALUATION_PARALLELISM
        require(parallelism in 1..DEFAULT_EVALUATION_PARALLELISM) {
            "Initialization parallelism must be between 1 and $DEFAULT_EVALUATION_PARALLELISM"
        }
        val workers = if (size * workPerIndex < 1_000_000) 1 else parallelism
        forParallelRanges(size, workers) { start, end ->
            for (index in start until end) initialize(index)
        }
    }

    protected fun forParallelRanges(
        size: Int,
        parallelism: Int,
        action: (Int, Int) -> Unit,
    ) {
        val workers = minOf(parallelism, size)
        if (workers <= 1) {
            action(0, size)
        } else {
            runBlocking {
                repeat(workers) { worker ->
                    launch(computeDispatcher) {
                        val start = (size.toLong() * worker / workers).toInt()
                        val end = (size.toLong() * (worker + 1) / workers).toInt()
                        action(start, end)
                    }
                }
            }
        }
    }

    protected fun nd4jDistance(
        target: INDArray,
        candidate: INDArray,
        useL1: Boolean,
    ): Float {
        Nd4j.getCompressor().autoDecompress(target)
        val operation = if (useL1) ManhattanDistance(target, candidate) else EuclideanDistance(target, candidate)
        return Nd4j
            .getExecutioner()
            .execAndReturn(operation)
            .finalResult
            .toFloat()
    }

    constructor() : this(readProperties())

    constructor(fileName: String) : this(readProperties(fileName))

    protected constructor(settings: Properties) {
        property.putAll(settings)
        rate = property.getProperty("rate").toFloat()
        method = property.getProperty("method").toInt()
        margin = property.getProperty("margin").toFloat()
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
    ): Map<String, Float>

    /**
     * リレーションとテールからヘッドを予測するメソッド.
     */
    abstract fun predictHead0(
        relation: String,
        tail: String,
    ): Map<String, Float>

    /**
     * ヘッドとリレーションからテールを予測するメソッド.
     */
    abstract fun predictTail0(
        head: String,
        relation: String,
    ): Map<String, Float>

    fun predict(
        head: String,
        relation: String,
        tail: String,
        location: String,
        score: Float,
    ): Map<String, Float> = predict(head, relation, tail, location, score) {}

    internal fun predict(
        head: String,
        relation: String,
        tail: String,
        location: String,
        score: Float,
        parallelism: Int = 1,
        checkActive: () -> Unit,
    ): Map<String, Float> {
        checkActive()
        val options = predictionOptions(score, checkActive, parallelism)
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
        minScore: Float,
    ): Map<String, Float> = scoreTail(head, relation, predictionOptions(minScore))

    protected open fun scoreHead(
        relation: String,
        tail: String,
        options: PredictionOptions,
    ): Map<String, Float> = filterPredictions(predictHead0(relation, tail), options)

    protected open fun scoreRelation(
        head: String,
        tail: String,
        options: PredictionOptions,
    ): Map<String, Float> = filterPredictions(predictRelation0(head, tail), options)

    protected open fun scoreTail(
        head: String,
        relation: String,
        options: PredictionOptions,
    ): Map<String, Float> = filterPredictions(predictTail0(head, relation), options)

    private fun filterPredictions(
        scores: Map<String, Float>,
        options: PredictionOptions,
    ): Map<String, Float> =
        buildMap {
            for ((candidate, raw) in scores) {
                options.checkActive()
                val value = options.score(raw)
                if (options.accepts(value)) put(candidate, value)
            }
        }

    protected fun vecLen(a: FloatArray): Float {
        var ret = 0f
        a.forEach {
            ret += it * it
        }
        return sqrt(ret)
    }

    protected fun norm(a: FloatArray) {
        val x = vecLen(a)
        if (x > 1f) {
            for (ii in a.indices) {
                a[ii] /= x
            }
        }
    }

    protected fun randMax(x: Int): Int = srandom.nextInt(x)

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

    /** Copies an already encoded training graph while preserving its vocabulary and example order. */
    internal fun copyTrainingGraphTo(target: Embedding) {
        require(target !== this)
        target.entityNum = entityNum
        target.relationNum = relationNum
        target.id2entity = LinkedHashMap(id2entity)
        target.id2relation = LinkedHashMap(id2relation)
        target.entity2id.clear()
        target.entity2id.putAll(entity2id)
        target.relation2id.clear()
        target.relation2id.putAll(relation2id)
        target.fbH.clear()
        target.fbH.addAll(fbH)
        target.fbL.clear()
        target.fbL.addAll(fbL)
        target.fbR.clear()
        target.fbR.addAll(fbR)
        target.ok.clear()
        target.ok.addAll(ok)
    }

    data class RankingMetrics
        @JvmOverloads
        constructor(
            val meanRank: Float,
            val hitsAt10: Float,
            val meanReciprocalRank: Float = 0f,
        )

    data class LinkPredictionMetrics(
        val raw: RankingMetrics,
        val filtered: RankingMetrics,
    )

    protected fun rankLinkPredictions(
        test: List<Triple<Int, Int, Int>>,
        known: Set<Triple<Int, Int, Int>>,
        parallelism: Int = evaluationParallelism,
        score: (head: Int, tail: Int, relation: Int) -> Float,
    ): LinkPredictionMetrics =
        rankLinkPredictionsByRelation(test, known, parallelism) { relation ->
            { head, tail -> score(head, tail, relation) }
        }

    protected fun rankLinkPredictionsByRelation(
        test: List<Triple<Int, Int, Int>>,
        known: Set<Triple<Int, Int, Int>>,
        parallelism: Int = evaluationParallelism,
        scoreForRelation: (Int) -> (head: Int, tail: Int) -> Float,
    ): LinkPredictionMetrics =
        if (parallelism == 1) {
            rankLinkPredictionsSequential(test, known, scoreForRelation)
        } else {
            runBlocking { rankLinkPredictionsParallel(test, known, parallelism, scoreForRelation) }
        }

    private fun rankLinkPredictionsSequential(
        test: List<Triple<Int, Int, Int>>,
        known: Set<Triple<Int, Int, Int>>,
        scoreForRelation: (Int) -> (head: Int, tail: Int) -> Float,
    ): LinkPredictionMetrics {
        val totals = LinkPredictionTotals()
        for ((relation, triples) in test.groupBy { it.second }) {
            val score = scoreForRelation(relation)
            val counts = IntArray(8)
            for (triple in triples) {
                collectRankCounts(triple, known, score, counts, 0)
                totals.add(counts, 0)
            }
        }
        return totals.average(test.size)
    }

    protected suspend fun rankLinkPredictionsParallel(
        test: List<Triple<Int, Int, Int>>,
        known: Set<Triple<Int, Int, Int>>,
        parallelism: Int,
        scoreForRelation: (Int) -> (head: Int, tail: Int) -> Float,
    ): LinkPredictionMetrics {
        require(parallelism in 1..DEFAULT_EVALUATION_PARALLELISM) {
            "Evaluation parallelism must be between 1 and $DEFAULT_EVALUATION_PARALLELISM"
        }
        return withContext(computeDispatcher) {
            val totals = LinkPredictionTotals()
            for ((relation, triples) in test.groupBy { it.second }) {
                ensureActive()
                // Build one relation's projection table and share it read-only across workers.
                val score = scoreForRelation(relation)
                val counts = IntArray(triples.size * 8)
                val workers = minOf(parallelism, triples.size)
                coroutineScope {
                    repeat(workers) { worker ->
                        launch {
                            val start = (triples.size.toLong() * worker / workers).toInt()
                            val end = (triples.size.toLong() * (worker + 1) / workers).toInt()
                            for (index in start until end) {
                                ensureActive()
                                collectRankCounts(triples[index], known, score, counts, index * 8) { ensureActive() }
                            }
                        }
                    }
                }
                // Use the sequential accumulation order even when workers finish out of order.
                for (index in triples.indices) totals.add(counts, index * 8)
            }
            totals.average(test.size)
        }
    }

    private fun collectRankCounts(
        triple: Triple<Int, Int, Int>,
        known: Set<Triple<Int, Int, Int>>,
        score: (head: Int, tail: Int) -> Float,
        counts: IntArray,
        offset: Int,
        checkActive: (() -> Unit)? = null,
    ) {
        val (head, relation, tail) = triple
        val targetDistance = score(head, tail)
        for (side in 0..1) {
            val predictHead = side == 0
            var better = 0
            var tied = 0
            var filteredBetter = 0
            var filteredTied = 0
            for (entity in 0 until entityNum) {
                if (checkActive != null && (entity and 1023) == 0) checkActive()
                val candidateHead = if (predictHead) entity else head
                val candidateTail = if (predictHead) tail else entity
                if (candidateHead == head && candidateTail == tail) continue
                val distance = score(candidateHead, candidateTail)
                if (distance < targetDistance) {
                    better++
                    if (Triple(candidateHead, relation, candidateTail) !in known) filteredBetter++
                } else if (distance == targetDistance) {
                    tied++
                    if (Triple(candidateHead, relation, candidateTail) !in known) filteredTied++
                }
            }
            val index = offset + side * 4
            counts[index] = better
            counts[index + 1] = tied
            counts[index + 2] = filteredBetter
            counts[index + 3] = filteredTied
        }
    }

    private class LinkPredictionTotals {
        private val raw = RankTotals()
        private val filtered = RankTotals()

        fun add(
            counts: IntArray,
            offset: Int,
        ) {
            for (side in 0..1) {
                val index = offset + side * 4
                raw.add(counts[index], counts[index + 1])
                filtered.add(counts[index + 2], counts[index + 3])
            }
        }

        fun average(tripleCount: Int): LinkPredictionMetrics {
            val count = 2L * tripleCount
            return LinkPredictionMetrics(raw.average(count), filtered.average(count))
        }
    }

    private class RankTotals {
        private var doubledRanks = 0L
        private var hits = 0f
        private var compensation = 0f
        private var reciprocalRanks = 0f
        private var reciprocalCompensation = 0f

        fun add(
            better: Int,
            otherTied: Int,
        ) {
            doubledRanks += 2L + better * 2L + otherTied
            // Compensated FP32 summation avoids losing fractional hits over large evaluation sets.
            val hit = ((10f - better) / (1f + otherTied)).coerceIn(0f, 1f)
            val adjusted = hit - compensation
            val next = hits + adjusted
            compensation = (next - hits) - adjusted
            hits = next
            val reciprocal = 1f / (1f + better + 0.5f * otherTied)
            val adjustedReciprocal = reciprocal - reciprocalCompensation
            val nextReciprocal = reciprocalRanks + adjustedReciprocal
            reciprocalCompensation = (nextReciprocal - reciprocalRanks) - adjustedReciprocal
            reciprocalRanks = nextReciprocal
        }

        fun average(count: Long): RankingMetrics =
            RankingMetrics(doubledRanks.toFloat() / (2f * count), hits / count, reciprocalRanks / count)
    }

    protected fun copyRelationVectors(): Array<FloatArray> = Array(relationVec.size) { relationVec[it].copyOf() }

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
            val entities = asFloatVectors(input.readObject())
            val relations = asFloatVectors(input.readObject())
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

    protected fun asFloatVectors(stored: Any): Array<FloatArray> {
        require(stored is Array<*> && stored.javaClass.componentType == FloatArray::class.java) {
            "Only FP32 vector files are supported. Retrain and save the model in FP32."
        }
        return Array(stored.size) { index -> stored[index] as FloatArray }
    }

    protected open fun writeExtraVectors(output: ObjectOutputStream) = Unit

    protected open fun readExtraVectors(
        input: ObjectInputStream,
        entities: Array<FloatArray>,
        relations: Array<FloatArray>,
    ) = Unit
}
