/*
 * To change this license header, choose License Headers in Project Properties.
 * To change this template file, choose Tools | Templates
 * and open the template in the editor.
 */
package com.fujitsu.labs.transe

import io.github.oshai.kotlinlogging.KotlinLogging
import java.io.ObjectInputStream
import java.io.ObjectOutputStream
import java.util.Properties
import kotlin.math.sqrt
import kotlin.random.Random
import kotlin.system.measureTimeMillis

/**
 * TransEを用いた学習、予測を行うクラス.
 * @author ugai@fujitsu.com
 */
class TransE : Embedding {
    private val logger = KotlinLogging.logger {}
    private var useL1 = l1Flag
    private var preparedForTraining = false

    private companion object {
        const val VECTOR_FORMAT_VERSION = 2
    }

    data class RankingMetrics(
        val meanRank: Float,
        val hitsAt10: Float,
    )

    data class LinkPredictionMetrics(
        val raw: RankingMetrics,
        val filtered: RankingMetrics,
    )

    constructor(fileName: String) : super(fileName)
    constructor() : super() {
        logger.debug { property.toString() }
    }

    internal constructor(settings: Properties) : super(settings)

    internal fun initialVectorsFor(
        entities: List<String>,
        relations: List<String>,
        dimension: Int,
    ): Pair<Array<FloatArray>, Array<FloatArray>> {
        val entityVectors =
            entities
                .map { name ->
                    val vector = entity2id[name]?.let { entityVec.getOrNull(it) }
                    require(vector != null && vector.size == dimension) {
                        "Expected a trained TransE entity vector of dimension $dimension for '$name'"
                    }
                    vector
                }.toTypedArray()
        val relationVectors =
            relations
                .map { name ->
                    val vector = relation2id[name]?.let { relationVec.getOrNull(it) }
                    require(vector != null && vector.size == dimension) {
                        "Expected a trained TransE relation vector of dimension $dimension for '$name'"
                    }
                    vector
                }.toTypedArray()
        return entityVectors to relationVectors
    }

    /**
     * ヘッドとテールからリレーションを予測するメソッド.
     */
    override fun predictRelation0(
        head: String,
        tail: String,
    ): Map<String, Float> = scoreRelation(head, tail, PredictionOptions())

    override fun scoreRelation(
        head: String,
        tail: String,
        options: PredictionOptions,
    ): Map<String, Float> {
        val entityMap = getEntityNdMap()
        val relationMap = getRelationNdMap()
        val vecA = entityMap[head]
        val vecR1 = entityMap[tail]!!
        //    val r = vecA + vecR1
        val vecC = vecR1.sub(vecA)
        return rankCandidates(relationMap, options) { (_, vector) -> nd4jDistance(vecC, vector, useL1) }
    }

    /**
     * リレーションとテールからヘッドを予測するメソッド.
     */
    override fun predictHead0(
        relation: String,
        tail: String,
    ): Map<String, Float> = scoreHead(relation, tail, PredictionOptions())

    override fun scoreHead(
        relation: String,
        tail: String,
        options: PredictionOptions,
    ): Map<String, Float> {
        val entityMap = getEntityNdMap()
        val relationMap = getRelationNdMap()
        val vecA = relationMap[relation]
        val vecR1 = entityMap[tail]
        //    val r = vecA + vecR1
        val vecC = vecR1!!.sub(vecA)
        return rankCandidates(entityMap, options) { (_, vector) -> nd4jDistance(vecC, vector, useL1) }
    }

    /**
     * ヘッドとリレーションからテールを予測するメソッド.
     */
    override fun predictTail0(
        head: String,
        relation: String,
    ): Map<String, Float> = scoreTail(head, relation, PredictionOptions())

    override fun scoreTail(
        head: String,
        relation: String,
        options: PredictionOptions,
    ): Map<String, Float> {
        val entityMap = getEntityNdMap()
        val relationMap = getRelationNdMap()
        val vecA = entityMap[head]
        val vecR1 = relationMap[relation]
        //    val r = vecA + vecR1
        val vecC = vecA!!.add(vecR1)
        return rankCandidates(entityMap, options) { (_, vector) -> nd4jDistance(vecC, vector, useL1) }
    }

    override fun prepare(
        entities: List<String>,
        relations: List<String>,
        triples: List<Triple<String, String, String>>,
    ): TransE {
        val newEntityIds = entities.withIndex().associate { (id, name) -> name to id }
        val newRelationIds = relations.withIndex().associate { (id, name) -> name to id }
        val heads = IntArray(triples.size)
        val tails = IntArray(triples.size)
        val relationIds = IntArray(triples.size)
        for ((index, triple) in triples.withIndex()) {
            val (head, tail, relation) = triple
            val headId = newEntityIds[head]
            val tailId = newEntityIds[tail]
            val relationId = newRelationIds[relation]
            require(headId != null && tailId != null && relationId != null) {
                "Triple ($head, $relation, $tail) references an unknown entity or relation"
            }
            heads[index] = headId
            tails[index] = tailId
            relationIds[index] = relationId
        }

        entity2id.clear()
        entity2id.putAll(newEntityIds)
        relation2id.clear()
        relation2id.putAll(newRelationIds)
        id2entity = entities.withIndex().associateTo(mutableMapOf()) { (id, name) -> id to name }
        id2relation = relations.withIndex().associateTo(mutableMapOf()) { (id, name) -> id to name }
        entityNum = entities.size
        relationNum = relations.size
        fbH.clear()
        fbL.clear()
        fbR.clear()
        ok.clear()
        for (index in heads.indices) add(heads[index], tails[index], relationIds[index])
        return finishPreparation()
    }

    internal fun prepareFromEncodedGraph(source: Embedding): TransE {
        source.copyTrainingGraphTo(this)
        return finishPreparation()
    }

    private fun finishPreparation(): TransE {
        res = 0f
        entityVec = emptyArray()
        relationVec = emptyArray()
        entityNdMap0 = emptyMap()
        relationNdMap0 = emptyMap()
        logger.info { "relationNum=$relationNum" }
        logger.info { "entityNum=$entityNum" }
        preparedForTraining = true
        return this
    }

    override fun run() = run(emptyList())

    /**
     * Trains on the prepared graph and restores the best checkpoint by raw validation mean rank.
     * Triples are ordered as (head, tail, relation).
     */
    fun run(
        validationTriples: List<Triple<String, String, String>>,
        patience: Int = nepoch.coerceAtLeast(1),
    ) {
        check(preparedForTraining) { "Call prepare() with training triples before training TransE" }
        require(patience > 0) { "patience must be positive" }
        val validation = validationTriples.map(::encodeTriple)
        require(n > 0) { "Embedding dimension must be positive" }
        val random = trainingRandom()
        val bound = 6f / sqrt(n.toFloat())
        logger.info { "Start Initializing" }
        val initialEntities = Array(entityNum) { FloatArray(n) }
        val initialRelations = Array(relationNum) { FloatArray(n) }
        val timeElapsed =
            measureTimeMillis {
                for (i in 0 until relationNum) {
                    for (ii in 0 until n) {
                        initialRelations[i][ii] = (2f * random.nextFloat() - 1f) * bound
                    }
                    normalizeToUnitLength(initialRelations[i])
                }
                for (i in 0 until entityNum) {
                    for (ii in 0 until n) {
                        initialEntities[i][ii] = (2f * random.nextFloat() - 1f) * bound
                    }
                }
            }
        logger.info { "End Initializing (${timeElapsed}ms)" }
        train(initialEntities, initialRelations, validation, patience, random)
    }

    private fun trainingRandom(): Random = property.getProperty("seed")?.toLong()?.let { Random(it) } ?: Random.Default

    private fun normalizeToUnitLength(vector: FloatArray) {
        val length = vecLen(vector)
        if (length > 0f) {
            for (i in vector.indices) {
                vector[i] /= length
            }
        }
    }

    internal fun train(
        initialEntities: Array<FloatArray>,
        initialRelations: Array<FloatArray>,
        validation: List<Triple<Int, Int, Int>> = emptyList(),
        patience: Int = nepoch.coerceAtLeast(1),
        random: Random = trainingRandom(),
    ) {
        check(preparedForTraining) { "Call prepare() with training triples before training TransE" }
        val configuredBatchSize = property.getProperty("batchSize")?.toInt()
        require(configuredBatchSize == null || configuredBatchSize > 0) { "batchSize must be positive" }
        require(configuredBatchSize != null || nbatches > 0) { "nbatches must be positive" }
        useL1 = l1Flag
        entityVec = initialEntities
        relationVec = initialRelations
        entityNdMap0 = emptyMap()
        relationNdMap0 = emptyMap()
        logger.info { "Start minibatch SGD" }
        val examples = IntArray(fbH.size) { it }
        val batchSize =
            if (examples.isEmpty()) {
                0
            } else {
                minOf(configuredBatchSize ?: ((examples.size - 1) / nbatches + 1), examples.size)
            }
        val batchesPerEpoch = if (batchSize == 0) 0 else (examples.size - 1) / batchSize + 1
        val filterTrainingNegatives = property.getProperty("filterTrainingNegatives", "false").toBoolean()
        var bestMeanRank = Float.POSITIVE_INFINITY
        var bestEpoch = 0
        var bestEntities: Array<FloatArray>? = null
        var bestRelations: Array<FloatArray>? = null

        for (epoch in 1..nepoch) {
            res = 0f
            for (batch in 0 until batchesPerEpoch) {
                entityVec.forEach(::normalizeToUnitLength)

                val entityGradients = mutableMapOf<Int, FloatArray>()
                val relationGradients = mutableMapOf<Int, FloatArray>()
                // Partial Fisher–Yates shuffle gives an independent sample without replacement per batch.
                for (position in 0 until batchSize) {
                    val selected = position + random.nextInt(examples.size - position)
                    val example = examples[selected]
                    examples[selected] = examples[position]
                    examples[position] = example
                    val head = fbH[example]
                    val tail = fbL[example]
                    val relation = fbR[example]
                    val (negativeHead, _, negativeTail) = sampleNegative(head, relation, tail, filterTrainingNegatives, random) ?: continue
                    val positiveDistance = tripleDistance(head, tail, relation)
                    val negativeDistance = tripleDistance(negativeHead, negativeTail, relation)
                    val loss = margin + positiveDistance - negativeDistance
                    if (loss > 0f) {
                        res += loss
                        val relationGradient = relationGradients.getOrPut(relation) { FloatArray(n) }
                        accumulateGradient(head, tail, relation, positiveDistance, 1f, entityGradients, relationGradient)
                        accumulateGradient(negativeHead, negativeTail, relation, negativeDistance, -1f, entityGradients, relationGradient)
                    }
                }
                for ((id, gradient) in entityGradients) {
                    for (i in gradient.indices) {
                        entityVec[id][i] -= rate * gradient[i]
                    }
                }
                for ((id, gradient) in relationGradients) {
                    for (i in gradient.indices) {
                        relationVec[id][i] -= rate * gradient[i]
                    }
                }
            }
            logger.info { "epoch:$epoch $res" }
            if (validation.isNotEmpty()) {
                entityVec.forEach(::normalizeToUnitLength)
                val meanRank = rankTriples(validation, emptySet()).raw.meanRank
                logger.info { "validation mean rank: $meanRank" }
                if (meanRank < bestMeanRank) {
                    bestMeanRank = meanRank
                    bestEpoch = epoch
                    bestEntities = Array(entityNum) { entityVec[it].copyOf() }
                    bestRelations = Array(relationNum) { relationVec[it].copyOf() }
                }
                if (epoch - bestEpoch >= patience) break
            }
        }
        if (bestEntities != null && bestRelations != null) {
            entityVec = bestEntities
            relationVec = bestRelations
        } else {
            entityVec.forEach(::normalizeToUnitLength)
        }
    }

    private fun sampleNegative(
        head: Int,
        relation: Int,
        tail: Int,
        filtered: Boolean,
        random: Random,
    ): Triple<Int, Int, Int>? {
        if (entityNum < 2) return null
        if (!filtered) {
            if (random.nextBoolean()) {
                val entity = random.nextInt(entityNum - 1)
                return Triple(if (entity < head) entity else entity + 1, relation, tail)
            }
            val entity = random.nextInt(entityNum - 1)
            return Triple(head, relation, if (entity < tail) entity else entity + 1)
        }
        repeat(16) {
            val entity = random.nextInt(entityNum)
            val candidate = if (random.nextBoolean()) Triple(entity, relation, tail) else Triple(head, relation, entity)
            if (candidate !in ok) {
                return candidate
            }
        }

        // Dense neighborhoods can exhaust either or both sides. Sample uniformly from the valid candidates.
        var chosen: Triple<Int, Int, Int>? = null
        var validCount = 0
        for (entity in 0 until entityNum) {
            val headCandidate = Triple(entity, relation, tail)
            if (headCandidate !in ok && random.nextInt(++validCount) == 0) {
                chosen = headCandidate
            }
            val tailCandidate = Triple(head, relation, entity)
            if (tailCandidate !in ok && random.nextInt(++validCount) == 0) {
                chosen = tailCandidate
            }
        }
        return chosen
    }

    private fun tripleDistance(
        head: Int,
        tail: Int,
        relation: Int,
    ): Float {
        var sum = 0f
        for (i in relationVec[relation].indices) {
            val residual = entityVec[head][i] + relationVec[relation][i] - entityVec[tail][i]
            sum += if (useL1) Math.abs(residual) else residual * residual
        }
        return if (useL1) sum else sqrt(sum)
    }

    override fun writeExtraVectors(output: ObjectOutputStream) {
        output.writeByte(VECTOR_FORMAT_VERSION)
        output.writeBoolean(useL1)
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
        val version = input.read()
        require(version == VECTOR_FORMAT_VERSION) { "Unsupported TransE vector format" }
        val savedL1 = input.readBoolean()
        val count = input.readInt()
        require(count >= 0) { "Invalid TransE training triple count" }
        val known = mutableSetOf<Triple<Int, Int, Int>>()
        repeat(count) {
            val head = input.readInt()
            val relation = input.readInt()
            val tail = input.readInt()
            require(head in entities.indices && tail in entities.indices && relation in relations.indices) {
                "Saved TransE training triple references an unknown vector"
            }
            known.add(Triple(head, relation, tail))
        }
        useL1 = savedL1
        preparedForTraining = false
        fbH.clear()
        fbL.clear()
        fbR.clear()
        ok.clear()
        ok.addAll(known)
    }

    private fun encodeTriple(triple: Triple<String, String, String>): Triple<Int, Int, Int> {
        val (head, tail, relation) = triple
        return Triple(entity2id.getValue(head), relation2id.getValue(relation), entity2id.getValue(tail))
    }

    /**
     * Evaluates head and tail prediction on a trained graph. Triples are (head, tail, relation).
     * Supply validation and other known triples for filtered evaluation; training and test triples are included automatically.
     */
    @JvmOverloads
    fun evaluate(
        testTriples: List<Triple<String, String, String>>,
        otherKnownTriples: List<Triple<String, String, String>> = emptyList(),
        parallelism: Int = evaluationParallelism,
    ): LinkPredictionMetrics {
        val (test, known) = evaluationInput(testTriples, otherKnownTriples)
        return rankTriples(test, known, parallelism)
    }

    /** Evaluates the same ranks as [evaluate], distributing each relation's test triples among workers. */
    suspend fun evaluateParallel(
        testTriples: List<Triple<String, String, String>>,
        otherKnownTriples: List<Triple<String, String, String>> = emptyList(),
        parallelism: Int = evaluationParallelism,
    ): LinkPredictionMetrics {
        val (test, known) = evaluationInput(testTriples, otherKnownTriples)
        return toTransEMetrics(
            rankLinkPredictionsParallel(test, known, parallelism) { relation ->
                { head, tail -> tripleDistance(head, tail, relation) }
            },
        )
    }

    private fun evaluationInput(
        testTriples: List<Triple<String, String, String>>,
        otherKnownTriples: List<Triple<String, String, String>>,
    ): Pair<List<Triple<Int, Int, Int>>, Set<Triple<Int, Int, Int>>> {
        require(testTriples.isNotEmpty()) { "At least one test triple is required" }
        require(entityVec.isNotEmpty() && relationVec.isNotEmpty()) { "Prepare and train the model before evaluation" }
        val test = testTriples.map(::encodeTriple)
        val known = ok.toMutableSet()
        known.addAll(test)
        known.addAll(otherKnownTriples.map(::encodeTriple))
        return test to known
    }

    private fun rankTriples(
        test: List<Triple<Int, Int, Int>>,
        known: Set<Triple<Int, Int, Int>>,
        parallelism: Int = evaluationParallelism,
    ): LinkPredictionMetrics = toTransEMetrics(rankLinkPredictions(test, known, parallelism, ::tripleDistance))

    private fun toTransEMetrics(metrics: Embedding.LinkPredictionMetrics): LinkPredictionMetrics =
        LinkPredictionMetrics(
            RankingMetrics(metrics.raw.meanRank, metrics.raw.hitsAt10),
            RankingMetrics(metrics.filtered.meanRank, metrics.filtered.hitsAt10),
        )

    private fun accumulateGradient(
        head: Int,
        tail: Int,
        relation: Int,
        distance: Float,
        weight: Float,
        entityGradients: MutableMap<Int, FloatArray>,
        relationGradient: FloatArray,
    ) {
        if (distance == 0f) return
        val headGradient = entityGradients.getOrPut(head) { FloatArray(n) }
        val tailGradient = entityGradients.getOrPut(tail) { FloatArray(n) }
        for (i in 0 until n) {
            val residual = entityVec[head][i] + relationVec[relation][i] - entityVec[tail][i]
            val derivative = weight * if (l1Flag) Math.signum(residual) else residual / distance
            headGradient[i] += derivative
            relationGradient[i] += derivative
            tailGradient[i] -= derivative
        }
    }
}
