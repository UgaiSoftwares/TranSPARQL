/*
 * To change this license header, choose License Headers in Project Properties.
 * To change this template file, choose Tools | Templates
 * and open the template in the editor.
 */
package com.fujitsu.labs.transe

import io.github.oshai.kotlinlogging.KotlinLogging
import org.nd4j.linalg.api.ndarray.INDArray
import org.nd4j.linalg.ops.transforms.Transforms
import kotlin.math.sqrt
import kotlin.system.measureTimeMillis

/**
 * TransEを用いた学習、予測を行うクラス.
 * @author ugai@fujitsu.com
 */
class TransE : Embedding {
    private val logger = KotlinLogging.logger {}

    data class RankingMetrics(
        val meanRank: Double,
        val hitsAt10: Double,
    )

    data class LinkPredictionMetrics(
        val raw: RankingMetrics,
        val filtered: RankingMetrics,
    )

    constructor(fileName: String) : super(fileName)
    constructor() : super() {
        logger.debug { property.toString() }
    }

    /**
     * ヘッドとテールからリレーションを予測するメソッド.
     */
    override fun predictRelation0(
        head: String,
        tail: String,
    ): Map<String, Double> = scoreRelation(head, tail, PredictionOptions())

    override fun scoreRelation(
        head: String,
        tail: String,
        options: PredictionOptions,
    ): Map<String, Double> {
        val entityMap = getEntityNdMap()
        val relationMap = getRelationNdMap()
        val vecA = entityMap[head]
        val vecR1 = entityMap[tail]!!
        //    val r = vecA + vecR1
        val vecC = vecR1.sub(vecA)
        return rankCandidates(relationMap, options) { (_, vector) -> predictionDistance(vecC, vector) }
    }

    /**
     * リレーションとテールからヘッドを予測するメソッド.
     */
    override fun predictHead0(
        relation: String,
        tail: String,
    ): Map<String, Double> = scoreHead(relation, tail, PredictionOptions())

    override fun scoreHead(
        relation: String,
        tail: String,
        options: PredictionOptions,
    ): Map<String, Double> {
        val entityMap = getEntityNdMap()
        val relationMap = getRelationNdMap()
        val vecA = relationMap[relation]
        val vecR1 = entityMap[tail]
        //    val r = vecA + vecR1
        val vecC = vecR1!!.sub(vecA)
        return rankCandidates(entityMap, options) { (_, vector) -> predictionDistance(vecC, vector) }
    }

    /**
     * ヘッドとリレーションからテールを予測するメソッド.
     */
    override fun predictTail0(
        head: String,
        relation: String,
    ): Map<String, Double> = scoreTail(head, relation, PredictionOptions())

    override fun scoreTail(
        head: String,
        relation: String,
        options: PredictionOptions,
    ): Map<String, Double> {
        val entityMap = getEntityNdMap()
        val relationMap = getRelationNdMap()
        val vecA = entityMap[head]
        val vecR1 = relationMap[relation]
        //    val r = vecA + vecR1
        val vecC = vecA!!.add(vecR1)
        return rankCandidates(entityMap, options) { (_, vector) -> predictionDistance(vecC, vector) }
    }

    private fun predictionDistance(
        target: INDArray,
        candidate: INDArray,
    ): Double {
        if (l1Flag) {
            return Transforms.manhattanDistance(target, candidate)
        }
        return Transforms.euclideanDistance(target, candidate)
    }

    override fun prepare(
        entities: List<String>,
        relations: List<String>,
        triples: List<Triple<String, String, String>>,
    ): TransE {
        val newEntityIds = entities.withIndex().associate { (id, name) -> name to id }
        val newRelationIds = relations.withIndex().associate { (id, name) -> name to id }
        for ((head, tail, relation) in triples) {
            require(head in newEntityIds && tail in newEntityIds && relation in newRelationIds) {
                "Triple ($head, $relation, $tail) references an unknown entity or relation"
            }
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
        res = 0.0
        entityVec = emptyArray()
        relationVec = emptyArray()
        entityNdMap0 = emptyMap()
        relationNdMap0 = emptyMap()

        for ((head, tail, relation) in triples) {
            add(entity2id.getValue(head), entity2id.getValue(tail), relation2id.getValue(relation))
        }
        logger.info { "relationNum=$relationNum" }
        logger.info { "entityNum=$entityNum" }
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
        require(patience > 0) { "patience must be positive" }
        val validation = validationTriples.map(::encodeTriple)
        require(n > 0) { "Embedding dimension must be positive" }
        val bound = 6.0 / sqrt(n.toDouble())
        logger.info { "Start Initializing" }
        val initialEntities = Array(entityNum) { DoubleArray(n) }
        val initialRelations = Array(relationNum) { DoubleArray(n) }
        val timeElapsed =
            measureTimeMillis {
                for (i in 0 until relationNum) {
                    for (ii in 0 until n) {
                        initialRelations[i][ii] = rand(-bound, bound)
                    }
                    normalizeToUnitLength(initialRelations[i])
                }
                for (i in 0 until entityNum) {
                    for (ii in 0 until n) {
                        initialEntities[i][ii] = rand(-bound, bound)
                    }
                }
            }
        logger.info { "End Initializing (${timeElapsed}ms)" }
        train(initialEntities, initialRelations, validation, patience)
    }

    private fun normalizeToUnitLength(vector: DoubleArray) {
        val length = vecLen(vector)
        if (length > 0.0) {
            for (i in vector.indices) {
                vector[i] /= length
            }
        }
    }

    internal fun train(
        initialEntities: Array<DoubleArray>,
        initialRelations: Array<DoubleArray>,
        validation: List<Triple<Int, Int, Int>> = emptyList(),
        patience: Int = nepoch.coerceAtLeast(1),
    ) {
        val configuredBatchSize = property.getProperty("batchSize")?.toInt()
        require(configuredBatchSize == null || configuredBatchSize > 0) { "batchSize must be positive" }
        require(configuredBatchSize != null || nbatches > 0) { "nbatches must be positive" }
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
        var bestMeanRank = Double.POSITIVE_INFINITY
        var bestEpoch = 0
        var bestEntities: Array<DoubleArray>? = null
        var bestRelations: Array<DoubleArray>? = null

        for (epoch in 1..nepoch) {
            res = 0.0
            for (batch in 0 until batchesPerEpoch) {
                entityVec.forEach(::normalizeToUnitLength)

                val entityGradients = mutableMapOf<Int, DoubleArray>()
                val relationGradients = mutableMapOf<Int, DoubleArray>()
                // Partial Fisher–Yates shuffle gives an independent sample without replacement per batch.
                for (position in 0 until batchSize) {
                    val selected = position + randMax(examples.size - position)
                    val example = examples[selected]
                    examples[selected] = examples[position]
                    examples[position] = example
                    val head = fbH[example]
                    val tail = fbL[example]
                    val relation = fbR[example]
                    val (negativeHead, _, negativeTail) = sampleNegative(head, relation, tail, filterTrainingNegatives) ?: continue
                    val positiveDistance = tripleDistance(head, tail, relation)
                    val negativeDistance = tripleDistance(negativeHead, negativeTail, relation)
                    val loss = margin + positiveDistance - negativeDistance
                    if (loss > 0.0) {
                        res += loss
                        val relationGradient = relationGradients.getOrPut(relation) { DoubleArray(n) }
                        accumulateGradient(head, tail, relation, positiveDistance, 1.0, entityGradients, relationGradient)
                        accumulateGradient(negativeHead, negativeTail, relation, negativeDistance, -1.0, entityGradients, relationGradient)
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
    ): Triple<Int, Int, Int>? {
        if (entityNum < 2) return null
        if (!filtered) {
            if (randMax(2) == 0) {
                val entity = randMax(entityNum - 1)
                return Triple(if (entity < head) entity else entity + 1, relation, tail)
            }
            val entity = randMax(entityNum - 1)
            return Triple(head, relation, if (entity < tail) entity else entity + 1)
        }
        repeat(16) {
            val entity = randMax(entityNum)
            val candidate = if (randMax(2) == 0) Triple(entity, relation, tail) else Triple(head, relation, entity)
            if (candidate !in ok) {
                return candidate
            }
        }

        // Dense neighborhoods can exhaust either or both sides. Sample uniformly from the valid candidates.
        var chosen: Triple<Int, Int, Int>? = null
        var validCount = 0
        for (entity in 0 until entityNum) {
            val headCandidate = Triple(entity, relation, tail)
            if (headCandidate !in ok && randMax(++validCount) == 0) {
                chosen = headCandidate
            }
            val tailCandidate = Triple(head, relation, entity)
            if (tailCandidate !in ok && randMax(++validCount) == 0) {
                chosen = tailCandidate
            }
        }
        return chosen
    }

    private fun tripleDistance(
        head: Int,
        tail: Int,
        relation: Int,
    ): Double {
        var sum = 0.0
        for (i in 0 until n) {
            val residual = entityVec[head][i] + relationVec[relation][i] - entityVec[tail][i]
            sum += if (l1Flag) Math.abs(residual) else residual * residual
        }
        return if (l1Flag) sum else sqrt(sum)
    }

    private fun encodeTriple(triple: Triple<String, String, String>): Triple<Int, Int, Int> {
        val (head, tail, relation) = triple
        return Triple(entity2id.getValue(head), relation2id.getValue(relation), entity2id.getValue(tail))
    }

    /**
     * Evaluates head and tail prediction on a trained graph. Triples are (head, tail, relation).
     * Supply validation and other known triples for filtered evaluation; training and test triples are included automatically.
     */
    fun evaluate(
        testTriples: List<Triple<String, String, String>>,
        otherKnownTriples: List<Triple<String, String, String>> = emptyList(),
    ): LinkPredictionMetrics {
        require(testTriples.isNotEmpty()) { "At least one test triple is required" }
        require(entityVec.isNotEmpty() && relationVec.isNotEmpty()) { "Prepare and train the model before evaluation" }
        val test = testTriples.map(::encodeTriple)
        val known = ok.toMutableSet()
        known.addAll(test)
        known.addAll(otherKnownTriples.map(::encodeTriple))
        return rankTriples(test, known)
    }

    private fun rankTriples(
        test: List<Triple<Int, Int, Int>>,
        known: Set<Triple<Int, Int, Int>>,
    ): LinkPredictionMetrics {
        val metrics = rankLinkPredictions(test, known, ::tripleDistance)
        return LinkPredictionMetrics(
            RankingMetrics(metrics.raw.meanRank, metrics.raw.hitsAt10),
            RankingMetrics(metrics.filtered.meanRank, metrics.filtered.hitsAt10),
        )
    }

    private fun accumulateGradient(
        head: Int,
        tail: Int,
        relation: Int,
        distance: Double,
        weight: Double,
        entityGradients: MutableMap<Int, DoubleArray>,
        relationGradient: DoubleArray,
    ) {
        if (distance == 0.0) return
        val headGradient = entityGradients.getOrPut(head) { DoubleArray(n) }
        val tailGradient = entityGradients.getOrPut(tail) { DoubleArray(n) }
        for (i in 0 until n) {
            val residual = entityVec[head][i] + relationVec[relation][i] - entityVec[tail][i]
            val derivative = weight * if (l1Flag) Math.signum(residual) else residual / distance
            headGradient[i] += derivative
            relationGradient[i] += derivative
            tailGradient[i] -= derivative
        }
    }
}
