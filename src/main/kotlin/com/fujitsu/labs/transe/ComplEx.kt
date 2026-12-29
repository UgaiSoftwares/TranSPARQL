package com.fujitsu.labs.transe

import io.github.oshai.kotlinlogging.KotlinLogging
import java.io.ObjectInputStream
import java.io.ObjectOutputStream
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.sqrt
import kotlin.random.Random
import kotlin.system.measureNanoTime

/** ComplEx with FP32 real and imaginary parts stored consecutively in each vector. */
class ComplEx : Embedding {
    constructor() : super()
    constructor(fileName: String) : super(fileName)

    private companion object {
        const val MODEL_FORMAT = "TranSPARQL-ComplEx-1"
        const val ADAGRAD_EPSILON = 1e-6f
        const val MIN_PARALLEL_BATCH_WORK = 100_000L
        val logger = KotlinLogging.logger {}
    }

    private var prepared = false
    private var rank = 0
    private val workers: Int
        get() =
            (property.getProperty("complexParallelism")?.toInt() ?: DEFAULT_EVALUATION_PARALLELISM).also {
                require(it in 1..DEFAULT_EVALUATION_PARALLELISM) { "complexParallelism must be between 1 and 8" }
            }

    override fun prepare(
        entities: List<String>,
        relations: List<String>,
        triples: List<Triple<String, String, String>>,
    ): ComplEx {
        val entityIds = entities.withIndex().associate { (id, name) -> name to id }
        val relationIds = relations.withIndex().associate { (id, name) -> name to id }
        require(entityIds.size == entities.size && relationIds.size == relations.size) {
            "Entity and relation names must be unique"
        }
        val input = if (triples is RandomAccess) triples else triples.toList()
        val encoded = arrayOfNulls<Triple<Int, Int, Int>>(input.size)
        forParallelRanges(encoded.size, workers) { start, end ->
            for (i in start until end) {
                val (head, tail, relation) = input[i]
                encoded[i] = Triple(entityIds.getValue(head), relationIds.getValue(relation), entityIds.getValue(tail))
            }
        }
        entity2id.clear()
        entity2id.putAll(entityIds)
        relation2id.clear()
        relation2id.putAll(relationIds)
        id2entity = entities.withIndex().associateTo(linkedMapOf()) { (id, name) -> id to name }
        id2relation = relations.withIndex().associateTo(linkedMapOf()) { (id, name) -> id to name }
        entityNum = entities.size
        relationNum = relations.size
        ok.clear()
        for (triple in encoded) ok.add(checkNotNull(triple))
        entityVec = emptyArray()
        relationVec = emptyArray()
        rank = 0
        prepared = true
        return this
    }

    override fun run() = run(emptyList())

    /** Trains from scratch and selects the best checkpoint by filtered validation MRR. */
    fun run(
        validationTriples: List<Triple<String, String, String>>,
        validationInterval: Int = 50,
        patience: Int = 1,
    ) {
        check(prepared) { "Call prepare() with training triples before training ComplEx" }
        require(n in 1..Int.MAX_VALUE / 2 && nepoch >= 0 && nbatches > 0) { "Invalid ComplEx rank, epoch or batch count" }
        require(validationInterval > 0 && patience > 0) { "Validation interval and patience must be positive" }
        val learningRate = property.getProperty("complexLearningRate", "0.5").toFloat()
        val regularization = property.getProperty("complexRegularization", "0.01").toFloat()
        val negatives = property.getProperty("complexNegatives", "10").toInt()
        val batchSize = property.getProperty("batchSize")?.toInt() ?: (ok.size / nbatches).coerceAtLeast(1)
        require(learningRate.isFinite() && learningRate > 0f) { "complexLearningRate must be positive and finite" }
        require(regularization.isFinite() && regularization >= 0f) { "complexRegularization must be non-negative and finite" }
        require(negatives >= 0 && batchSize > 0) { "complexNegatives must be non-negative and batchSize must be positive" }

        val random = property.getProperty("seed")?.toLong()?.let { Random(it) } ?: Random.Default
        val validation = validationTriples.map(::encode)
        val known = ok + validation
        val training = ok.toList()
        val parallelism = workers
        rank = n
        val initializationNanos =
            measureNanoTime {
                entityVec = initializeVectors(entityNum, random, parallelism)
                relationVec = initializeVectors(relationNum, random, parallelism)
            }
        logger.info { "ComplEx vector initialization: $initializationNanos ns" }
        val learningStart = System.nanoTime()
        val entities = AdaGrad(entityVec, learningRate)
        val relations = AdaGrad(relationVec, learningRate)
        val batch = Batch(entities, relations, 2f * regularization, negatives, parallelism)
        var bestEntities = entityVec
        var bestRelations = relationVec
        var bestMrr = Float.NEGATIVE_INFINITY
        var stale = 0
        for (epoch in 1..nepoch) {
            batch.trainEpoch(training, batchSize, random)
            if (validation.isNotEmpty() && (epoch % validationInterval == 0 || epoch == nepoch)) {
                val mrr = rankLinkPredictions(validation, known, score = ::cost).filtered.meanReciprocalRank
                if (mrr > bestMrr) {
                    bestMrr = mrr
                    bestEntities = Array(entityNum) { entityVec[it].copyOf() }
                    bestRelations = copyRelationVectors()
                    stale = 0
                } else if (++stale >= patience) {
                    break
                }
            }
        }
        entityVec = bestEntities
        relationVec = bestRelations
        logger.info { "ComplEx training and validation: ${System.nanoTime() - learningStart} ns" }
    }

    private fun initializeVectors(
        size: Int,
        random: Random,
        parallelism: Int,
    ): Array<FloatArray> {
        if (parallelism == 1) return Array(size) { FloatArray(2 * rank) { normal(random) } }
        val vectors = Array(size) { FloatArray(2 * rank) }
        val radii = Array(size) { FloatArray(2 * rank) }
        // Consume the same RNG stream in row order, including rejected proposals.
        for (row in vectors.indices) {
            for (i in vectors[row].indices) vectors[row][i] = normal(random, radii[row], i)
        }
        forParallelRanges(size, parallelism) { start, end ->
            for (row in start until end) {
                val vector = vectors[row]
                val radius = radii[row]
                for (i in vector.indices) vector[i] = normalFromProposal(vector[i], radius[i])
            }
        }
        return vectors
    }

    private fun normal(
        random: Random,
        radii: FloatArray? = null,
        index: Int = 0,
    ): Float {
        // Marsaglia polar transform, with FP32 inputs and arithmetic.
        while (true) {
            val x = 2f * random.nextFloat() - 1f
            val y = 2f * random.nextFloat() - 1f
            val radiusSquared = x * x + y * y
            if (radiusSquared > 0f && radiusSquared < 1f) {
                if (radii == null) return normalFromProposal(x, radiusSquared)
                radii[index] = radiusSquared
                return x
            }
        }
    }

    private fun normalFromProposal(
        x: Float,
        radiusSquared: Float,
    ): Float = x * sqrt(-2f * ln(radiusSquared) / radiusSquared)

    private class AdaGrad(
        private val vectors: Array<FloatArray>,
        private val rate: Float,
    ) {
        private val squared = Array(vectors.size) { FloatArray(vectors[it].size) }
        private val gradients = linkedMapOf<Int, FloatArray>()

        fun gradient(id: Int): FloatArray = gradients.getOrPut(id) { FloatArray(vectors[id].size) }

        fun apply(
            start: Int,
            end: Int,
            rank: Int,
        ) {
            for ((id, gradient) in gradients) {
                val vector = vectors[id]
                val accumulator = squared[id]
                for (part in 0..1) {
                    val offset = part * rank
                    for (i in (start + offset) until (end + offset)) {
                        val value = gradient[i]
                        accumulator[i] += value * value
                        vector[i] -= rate * value / sqrt(accumulator[i] + ADAGRAD_EPSILON)
                    }
                }
            }
        }

        fun clear() = gradients.clear()
    }

    private class Sample(
        val h: FloatArray,
        val r: FloatArray,
        val t: FloatArray,
        val hg: FloatArray,
        val rg: FloatArray,
        val tg: FloatArray,
        val label: Float,
    ) {
        var weight = 0f
    }

    private inner class Batch(
        private val entities: AdaGrad,
        private val relations: AdaGrad,
        private val l2Gradient: Float,
        private val negatives: Int,
        private val parallelism: Int,
    ) {
        fun trainEpoch(
            training: List<Triple<Int, Int, Int>>,
            batchSize: Int,
            random: Random,
        ) {
            val pending = ArrayList<Sample>()
            var remaining = training.size
            while (remaining > 0) {
                val samples = minOf(batchSize, remaining)
                val work = samples.toLong() * (negatives.toLong() + 1) * rank
                val useWorkers = parallelism > 1 && work >= MIN_PARALLEL_BATCH_WORK

                fun visit(
                    head: Int,
                    relation: Int,
                    tail: Int,
                    label: Float,
                ) {
                    val sample =
                        Sample(
                            entityVec[head],
                            relationVec[relation],
                            entityVec[tail],
                            entities.gradient(head),
                            relations.gradient(relation),
                            entities.gradient(tail),
                            label,
                        )
                    if (useWorkers) {
                        pending.add(sample)
                    } else {
                        setWeight(sample)
                        accumulate(sample, 0, rank)
                    }
                }
                repeat(samples) {
                    val (head, relation, tail) = training[random.nextInt(training.size)]
                    visit(head, relation, tail, 1f)
                    repeat(negatives) {
                        val replacement = random.nextInt(entityNum)
                        if (random.nextBoolean()) {
                            visit(replacement, relation, tail, -1f)
                        } else {
                            visit(head, relation, replacement, -1f)
                        }
                    }
                }
                if (useWorkers) {
                    forParallelRanges(pending.size, parallelism) { start, end ->
                        for (i in start until end) setWeight(pending[i])
                    }
                    // Each worker owns its dimensions and adds samples in the original order.
                    forParallelRanges(rank, parallelism) { start, end ->
                        for (i in pending.indices) accumulate(pending[i], start, end)
                        entities.apply(start, end, rank)
                        relations.apply(start, end, rank)
                    }
                    pending.clear()
                } else {
                    entities.apply(0, rank, rank)
                    relations.apply(0, rank, rank)
                }
                entities.clear()
                relations.clear()
                remaining -= samples
            }
        }

        private fun setWeight(sample: Sample) {
            val label = sample.label
            val margin = label * -logit(sample.h, sample.r, sample.t)
            val e = exp(-kotlin.math.abs(margin))
            sample.weight = -label * (if (margin >= 0f) 1f / (1f + e) else e / (1f + e))
        }

        private fun accumulate(
            sample: Sample,
            start: Int,
            end: Int,
        ) {
            val h = sample.h
            val r = sample.r
            val t = sample.t
            val hg = sample.hg
            val rg = sample.rg
            val tg = sample.tg
            val weight = sample.weight
            for (real in start until end) {
                val imag = real + rank
                val hr = h[real]
                val hi = h[imag]
                val rr = r[real]
                val ri = r[imag]
                val tr = t[real]
                val ti = t[imag]
                hg[real] += weight * (rr * tr + ri * ti) + l2Gradient * hr
                hg[imag] += weight * (rr * ti - ri * tr) + l2Gradient * hi
                rg[real] += weight * (hr * tr + hi * ti) + l2Gradient * rr
                rg[imag] += weight * (hr * ti - hi * tr) + l2Gradient * ri
                tg[real] += weight * (hr * rr - hi * ri) + l2Gradient * tr
                tg[imag] += weight * (hr * ri + hi * rr) + l2Gradient * ti
            }
        }
    }

    /** Higher logits indicate more plausible triples. */
    fun logit(
        head: String,
        relation: String,
        tail: String,
    ): Float = -cost(entity2id.getValue(head), entity2id.getValue(tail), relation2id.getValue(relation))

    private fun cost(
        head: Int,
        tail: Int,
        relation: Int,
    ): Float = -logit(entityVec[head], relationVec[relation], entityVec[tail])

    private fun logit(
        h: FloatArray,
        r: FloatArray,
        t: FloatArray,
    ): Float {
        var logit = 0f
        for (real in 0 until rank) {
            val imag = real + rank
            logit += (h[real] * r[real] - h[imag] * r[imag]) * t[real]
            logit += (h[real] * r[imag] + h[imag] * r[real]) * t[imag]
        }
        return logit
    }

    override fun predictHead0(
        relation: String,
        tail: String,
    ): Map<String, Float> = scoreHead(relation, tail, PredictionOptions())

    override fun predictTail0(
        head: String,
        relation: String,
    ): Map<String, Float> = scoreTail(head, relation, PredictionOptions())

    override fun predictRelation0(
        head: String,
        tail: String,
    ): Map<String, Float> = scoreRelation(head, tail, PredictionOptions())

    override fun scoreHead(
        relation: String,
        tail: String,
        options: PredictionOptions,
    ): Map<String, Float> {
        val r = relation2id.getValue(relation)
        val t = entity2id.getValue(tail)
        return rankCandidates(entity2id, options) { (_, h) -> cost(h, t, r) }
    }

    override fun scoreTail(
        head: String,
        relation: String,
        options: PredictionOptions,
    ): Map<String, Float> {
        val h = entity2id.getValue(head)
        val r = relation2id.getValue(relation)
        return rankCandidates(entity2id, options) { (_, t) -> cost(h, t, r) }
    }

    override fun scoreRelation(
        head: String,
        tail: String,
        options: PredictionOptions,
    ): Map<String, Float> {
        val h = entity2id.getValue(head)
        val t = entity2id.getValue(tail)
        return rankCandidates(relation2id, options) { (_, r) -> cost(h, t, r) }
    }

    /** Triples use the Kotlin API order (head, tail, relation). */
    fun evaluate(
        testTriples: List<Triple<String, String, String>>,
        otherKnownTriples: List<Triple<String, String, String>> = emptyList(),
        parallelism: Int = evaluationParallelism,
    ): LinkPredictionMetrics {
        require(testTriples.isNotEmpty()) { "Evaluation needs at least one triple" }
        val test = testTriples.map(::encode)
        return rankLinkPredictions(test, ok + test + otherKnownTriples.map(::encode), parallelism, ::cost)
    }

    private fun encode(triple: Triple<String, String, String>): Triple<Int, Int, Int> {
        val (head, tail, relation) = triple
        return Triple(entity2id.getValue(head), relation2id.getValue(relation), entity2id.getValue(tail))
    }

    override fun writeExtraVectors(output: ObjectOutputStream) {
        check(rank > 0) { "Train or load ComplEx before saving vectors" }
        output.writeUTF(MODEL_FORMAT)
        output.writeInt(rank)
        output.writeInt(ok.size)
        for ((head, relation, tail) in ok) {
            output.writeInt(head)
            output.writeInt(relation)
            output.writeInt(tail)
        }
    }

    override fun readExtraVectors(
        input: ObjectInputStream,
        entities: Array<FloatArray>,
        relations: Array<FloatArray>,
    ) {
        require(input.readUTF() == MODEL_FORMAT) { "Unsupported ComplEx vector format" }
        val savedRank = input.readInt()
        require(
            savedRank in 1..Int.MAX_VALUE / 2 &&
                entities.all { it.size == 2 * savedRank } &&
                relations.all { it.size == 2 * savedRank },
        ) { "Invalid ComplEx vector dimensions" }
        val count = input.readInt()
        require(count >= 0) { "Invalid ComplEx training triple count" }
        val known = mutableSetOf<Triple<Int, Int, Int>>()
        repeat(count) {
            val head = input.readInt()
            val relation = input.readInt()
            val tail = input.readInt()
            require(head in entities.indices && tail in entities.indices && relation in relations.indices) {
                "Saved ComplEx triple references an unknown vector"
            }
            known.add(Triple(head, relation, tail))
        }
        rank = savedRank
        ok.clear()
        ok.addAll(known)
        prepared = false
    }
}
