package com.fujitsu.labs.transe

import io.github.oshai.kotlinlogging.KotlinLogging
import org.nd4j.linalg.api.ndarray.INDArray
import org.nd4j.linalg.factory.Nd4j
import org.nd4j.linalg.ops.transforms.Transforms
import java.io.EOFException
import java.io.ObjectInputStream
import java.io.ObjectOutputStream
import kotlin.math.sqrt

/**
 * TransRを用いた学習、予測を行うクラス.
 * @author ugai@fujitsu.com
 */
class TransR : Embedding {
    private val logger = KotlinLogging.logger {}

    private class RelationGradient(
        n: Int,
        m: Int,
    ) {
        val vector = DoubleArray(m)
        val projection = Array(n) { DoubleArray(m) }
        val entities = mutableSetOf<Int>()
    }

    private var a: Array<Array<DoubleArray>> = emptyArray()
    private val m: Int
    private val createTransE: () -> TransE
    private var useL1 = l1Flag
    private var tailReplacementProbability: DoubleArray = doubleArrayOf()

    constructor(fileName: String) : super(fileName) {
        m = property.getProperty("relationDimension")?.toInt() ?: n
        createTransE = { TransE(fileName) }
    }

    constructor() : super() {
        m = property.getProperty("relationDimension")?.toInt() ?: n
        createTransE = { TransE() }
    }

    private var relationMatrixMap: Map<String, INDArray> = mapOf()

    @Synchronized
    fun getRelationMatrixMap(): Map<String, INDArray> {
        if (relationMatrixMap.isEmpty()) {
            relationMatrixMap = id2relation.asIterable().associate { it.value to Nd4j.create(a[it.key]) }.toMap()
        }
        return relationMatrixMap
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
        val erMatrix = getRelationMatrixMap()

        val vecA = entityMap[head]!!
        val vecR1 = relationMap[relation]!!
        val rMatrix = erMatrix[relation]!!
        //    val r = a*vecA + vecR1
        val vecC = vecA.mmul(rMatrix).add(vecR1)
        return rankCandidates(entityMap, options) { (_, vector) -> predictionDistance(vecC, vector.mmul(rMatrix)) }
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
        val erMatrix = getRelationMatrixMap()
        val vecA = entityMap[head]!!
        val vecR1 = entityMap[tail]!!
        //    val r = vecA + vecR1
        val vecC = vecR1.sub(vecA)
        return rankCandidates(relationMap, options) { (name, vector) ->
            predictionDistance(vecC.mmul(erMatrix.getValue(name)), vector)
        }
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
        val erMatrix = getRelationMatrixMap()
        val vecA = relationMap[relation]!!
        val vecR1 = entityMap[tail]!!
        val rMatrix = erMatrix[relation]!!
        //    val r = vecA + vecR1
        val vecC = vecR1.mmul(rMatrix).sub(vecA)
        return rankCandidates(entityMap, options) { (_, vector) -> predictionDistance(vecC, vector.mmul(rMatrix)) }
    }

    private fun predictionDistance(
        target: INDArray,
        candidate: INDArray,
    ): Double =
        if (useL1) {
            Transforms.manhattanDistance(target, candidate)
        } else {
            sqr(Transforms.euclideanDistance(target, candidate))
        }

    override fun prepare(
        entities: List<String>,
        relations: List<String>,
        triples: List<Triple<String, String, String>>,
    ): TransR {
        val entityIds = entities.withIndex().associate { (id, name) -> name to id }
        val relationIds = relations.withIndex().associate { (id, name) -> name to id }
        val encoded =
            triples.distinct().map { (head, tail, relation) ->
                Triple(entityIds.getValue(head), relationIds.getValue(relation), entityIds.getValue(tail))
            }
        entityNum = entities.size
        relationNum = relations.size
        entity2id.clear()
        entity2id.putAll(entityIds)
        relation2id.clear()
        relation2id.putAll(relationIds)
        id2entity = entities.withIndex().associateTo(mutableMapOf()) { (id, name) -> id to name }
        id2relation = relations.withIndex().associateTo(mutableMapOf()) { (id, name) -> id to name }
        fbH.clear()
        fbL.clear()
        fbR.clear()
        ok.clear()
        entityVec = emptyArray()
        relationVec = emptyArray()
        a = emptyArray()
        invalidatePredictionCaches()

        val heads = Array(relationNum) { mutableSetOf<Int>() }
        val tails = Array(relationNum) { mutableSetOf<Int>() }
        for ((head, relation, tail) in encoded) {
            add(head, tail, relation)
            heads[relation].add(head)
            tails[relation].add(tail)
        }
        tailReplacementProbability =
            DoubleArray(relationNum) {
                val count = heads[it].size.toDouble() + tails[it].size
                if (method == 0 || count == 0.0) 0.5 else heads[it].size / count
            }
        return this
    }

    private fun residuals(
        head: Int,
        tail: Int,
        relation: Int,
        matrix: Array<DoubleArray> = a[relation],
    ): DoubleArray =
        DoubleArray(relationVec[relation].size) { column ->
            var projectedHead = 0.0
            var projectedTail = 0.0
            for (row in entityVec[head].indices) {
                val projection = matrix[row][column]
                projectedHead += projection * entityVec[head][row]
                projectedTail += projection * entityVec[tail][row]
            }
            projectedTail - projectedHead - relationVec[relation][column]
        }

    private fun distance(residuals: DoubleArray): Double = residuals.sumOf { if (useL1) Math.abs(it) else sqr(it) }

    override fun run() = run(emptyList())

    /**
     * Uses TransE initialization, then selects the checkpoint with the best raw validation mean rank.
     * Triples are ordered as (head, tail, relation).
     */
    fun run(
        validationTriples: List<Triple<String, String, String>>,
        patience: Int = maxOf(1, nepoch),
    ) {
        require(n > 0 && m > 0) { "Embedding dimensions must be positive" }
        require(patience > 0) { "patience must be positive" }
        val validation = validationTriples.map(::encodeTriple)
        val triples = fbH.indices.map { Triple(id2entity.getValue(fbH[it]), id2entity.getValue(fbL[it]), id2relation.getValue(fbR[it])) }
        val warmStart = createTransE().prepare(id2entity.values.toList(), id2relation.values.toList(), triples)
        warmStart.run()
        train(warmStart.entityVec, warmStart.copyRelationVectors(), validation, patience)
    }

    internal fun train(
        initialEntities: Array<DoubleArray>,
        initialRelations: Array<DoubleArray>,
        validation: List<Triple<Int, Int, Int>> = emptyList(),
        patience: Int = maxOf(1, nepoch),
    ) {
        val examples = fbH.indices.toMutableList()
        val configuredBatchSize = property.getProperty("batchSize")?.toInt()
        require(configuredBatchSize == null || configuredBatchSize > 0) { "batchSize must be positive" }
        require(configuredBatchSize != null || nbatches > 0) { "nbatches must be positive" }
        val batchSize = configuredBatchSize ?: if (examples.isEmpty()) 1 else (examples.size - 1) / nbatches + 1
        useL1 = l1Flag
        entityVec = Array(entityNum) { initialEntities[it].copyOf(n).also(::norm) }
        relationVec = Array(relationNum) { initialRelations[it].copyOf(m).also(::norm) }
        a = Array(relationNum) { Array(n) { row -> DoubleArray(m) { column -> if (row == column) 1.0 else 0.0 } } }
        invalidatePredictionCaches()
        var bestRank = Double.POSITIVE_INFINITY
        var bestEpoch = 0
        var bestEntities: Array<DoubleArray>? = null
        var bestRelations: Array<DoubleArray>? = null
        var bestProjections: Array<Array<DoubleArray>>? = null

        for (epoch in 1..nepoch) {
            res = 0.0
            examples.shuffle()
            for (batch in examples.asSequence().chunked(batchSize)) {
                val entityGradients = mutableMapOf<Int, DoubleArray>()
                val relationGradients = mutableMapOf<Int, RelationGradient>()
                for (index in batch) {
                    val head = fbH[index]
                    val tail = fbL[index]
                    val relation = fbR[index]
                    val (negativeHead, negativeTail) = sampleNegative(head, tail, relation) ?: continue
                    accumulateGradients(head, tail, relation, negativeHead, negativeTail, entityGradients, relationGradients)
                }
                for ((id, gradient) in entityGradients) {
                    val vector = entityVec[id]
                    for (i in vector.indices) vector[i] += gradient[i]
                    norm(vector)
                }
                for ((id, gradient) in relationGradients) {
                    val vector = relationVec[id]
                    val matrix = a[id]
                    for (column in vector.indices) vector[column] += gradient.vector[column]
                    norm(vector)
                    for (row in matrix.indices) {
                        for (column in vector.indices) matrix[row][column] += gradient.projection[row][column]
                    }
                    val divisor = projectionDivisor(matrix, gradient.entities.asSequence().map { entityVec[it] })
                    if (divisor > 1.0) {
                        for (row in matrix) {
                            for (column in row.indices) row[column] /= divisor
                        }
                    }
                }
            }
            logger.info { "epoch:$epoch $res" }

            if (validation.isNotEmpty()) {
                // Validate the constrained parameters that would be exported without modifying training state.
                val checkpoint = constrainedProjections()
                val meanRank =
                    rankLinkPredictions(validation, emptySet()) { head, tail, relation ->
                        distance(residuals(head, tail, relation, checkpoint[relation]))
                    }.raw.meanRank
                logger.info { "validation mean rank: $meanRank" }
                if (meanRank < bestRank) {
                    bestRank = meanRank
                    bestEpoch = epoch
                    bestEntities = Array(entityNum) { entityVec[it].copyOf() }
                    bestRelations = copyRelationVectors()
                    bestProjections = Array(relationNum) { relation -> Array(n) { row -> checkpoint[relation][row].copyOf() } }
                }
                if (epoch - bestEpoch >= patience) break
            }
        }
        if (bestEntities != null && bestRelations != null && bestProjections != null) {
            entityVec = bestEntities
            relationVec = bestRelations
            a = bestProjections
        } else {
            a = constrainedProjections()
        }
    }

    private fun sampleNegative(
        head: Int,
        tail: Int,
        relation: Int,
    ): Pair<Int, Int>? {
        val replaceTail = rand(0.0, 1.0) < tailReplacementProbability[relation]
        return sampleEndpoint(head, tail, relation, replaceTail)
            ?: sampleEndpoint(head, tail, relation, !replaceTail)
    }

    private fun sampleEndpoint(
        head: Int,
        tail: Int,
        relation: Int,
        replaceTail: Boolean,
    ): Pair<Int, Int>? {
        fun candidate(entity: Int): Triple<Int, Int, Int> =
            if (replaceTail) Triple(head, relation, entity) else Triple(entity, relation, tail)

        repeat(16) {
            val sampled = candidate(randMax(entityNum))
            if (sampled !in ok) return sampled.first to sampled.third
        }
        var chosen: Pair<Int, Int>? = null
        var count = 0
        for (entity in 0 until entityNum) {
            val sampled = candidate(entity)
            if (sampled !in ok && randMax(++count) == 0) {
                chosen = sampled.first to sampled.third
            }
        }
        return chosen
    }

    private fun encodeTriple(triple: Triple<String, String, String>): Triple<Int, Int, Int> {
        val (head, tail, relation) = triple
        return Triple(entity2id.getValue(head), relation2id.getValue(relation), entity2id.getValue(tail))
    }

    private fun scoreTriple(
        head: Int,
        tail: Int,
        relation: Int,
    ): Double = distance(residuals(head, tail, relation))

    /** Evaluates head and tail predictions. Supply validation triples as additional known positives. */
    fun evaluate(
        testTriples: List<Triple<String, String, String>>,
        otherKnownTriples: List<Triple<String, String, String>> = emptyList(),
    ): LinkPredictionMetrics {
        require(testTriples.isNotEmpty()) { "At least one test triple is required" }
        require(a.isNotEmpty()) { "Train or load a TransR model before evaluation" }
        val test = testTriples.map(::encodeTriple)
        val known = ok.toMutableSet()
        known.addAll(test)
        known.addAll(otherKnownTriples.map(::encodeTriple))
        return rankLinkPredictions(test, known, ::scoreTriple)
    }

    override fun writeExtraVectors(output: ObjectOutputStream) {
        output.writeUTF("TranSPARQL-TransR-1")
        output.writeObject(a)
        output.writeBoolean(useL1)
        output.writeInt(ok.size)
        for ((head, relation, tail) in ok) {
            output.writeInt(head)
            output.writeInt(relation)
            output.writeInt(tail)
        }
    }

    @Suppress("UNCHECKED_CAST")
    override fun readExtraVectors(
        input: ObjectInputStream,
        entities: Array<DoubleArray>,
        relations: Array<DoubleArray>,
    ) {
        val format =
            try {
                input.readUTF()
            } catch (error: EOFException) {
                throw IllegalArgumentException("Saved TransR model has no projection matrices. Retrain and save it again.", error)
            }
        require(format == "TranSPARQL-TransR-1") { "Unsupported TransR vector format" }
        val projections = input.readObject() as Array<Array<DoubleArray>>
        val savedL1 = input.readBoolean()
        val entityDimension = entities.firstOrNull()?.size ?: n
        require(
            projections.size == relations.size &&
                projections.indices.all { relation ->
                    projections[relation].size == entityDimension &&
                        projections[relation].all { it.size == relations[relation].size }
                },
        ) { "Invalid TransR projection dimensions" }
        val known = List(input.readInt()) { Triple(input.readInt(), input.readInt(), input.readInt()) }
        a = projections
        useL1 = savedL1
        ok.clear()
        ok.addAll(known)
        relationMatrixMap = emptyMap()
    }

    private fun invalidatePredictionCaches() {
        entityNdMap0 = emptyMap()
        relationNdMap0 = emptyMap()
        relationMatrixMap = emptyMap()
    }

    private fun accumulateGradients(
        head: Int,
        tail: Int,
        relation: Int,
        negativeHead: Int,
        negativeTail: Int,
        entityGradients: MutableMap<Int, DoubleArray>,
        relationGradients: MutableMap<Int, RelationGradient>,
    ) {
        val positive = residuals(head, tail, relation)
        val negative = residuals(negativeHead, negativeTail, relation)
        val loss = margin + distance(positive) - distance(negative)
        if (loss <= 0.0) return
        res += loss

        for (column in 0 until m) {
            positive[column] = rate * if (l1Flag) Math.signum(positive[column]) else 2.0 * positive[column]
            negative[column] = rate * if (l1Flag) Math.signum(negative[column]) else 2.0 * negative[column]
        }

        val relationGradient = relationGradients.getOrPut(relation) { RelationGradient(n, m) }
        val headGradient = entityGradients.getOrPut(head) { DoubleArray(n) }
        val tailGradient = entityGradients.getOrPut(tail) { DoubleArray(n) }
        val negativeHeadGradient = entityGradients.getOrPut(negativeHead) { DoubleArray(n) }
        val negativeTailGradient = entityGradients.getOrPut(negativeTail) { DoubleArray(n) }
        relationGradient.entities.add(head)
        relationGradient.entities.add(tail)
        relationGradient.entities.add(negativeHead)
        relationGradient.entities.add(negativeTail)

        for (row in 0 until n) {
            val positiveDifference = entityVec[head][row] - entityVec[tail][row]
            val negativeDifference = entityVec[negativeHead][row] - entityVec[negativeTail][row]
            var positiveUpdate = 0.0
            var negativeUpdate = 0.0
            for (column in 0 until m) {
                val projection = a[relation][row][column]
                positiveUpdate += positive[column] * projection
                negativeUpdate += negative[column] * projection
                relationGradient.projection[row][column] +=
                    positive[column] * positiveDifference - negative[column] * negativeDifference
            }
            if (head != tail) {
                headGradient[row] += positiveUpdate
                tailGradient[row] -= positiveUpdate
            }
            if (negativeHead != negativeTail) {
                negativeHeadGradient[row] -= negativeUpdate
                negativeTailGradient[row] += negativeUpdate
            }
        }
        for (column in 0 until m) {
            relationGradient.vector[column] += positive[column] - negative[column]
        }
    }

    private fun constrainedProjections(): Array<Array<DoubleArray>> =
        Array(a.size) { relation -> constrainedProjection(a[relation], entityVec.asSequence()) }

    internal fun constrainedProjection(
        matrix: Array<DoubleArray>,
        entities: Sequence<DoubleArray>,
    ): Array<DoubleArray> {
        val divisor = projectionDivisor(matrix, entities)
        return if (divisor == 1.0) {
            matrix
        } else {
            Array(matrix.size) { row ->
                DoubleArray(matrix[row].size) { column -> matrix[row][column] / divisor }
            }
        }
    }

    private fun projectionDivisor(
        matrix: Array<DoubleArray>,
        entities: Sequence<DoubleArray>,
    ): Double {
        val columns = matrix.first().size
        val columnSums = DoubleArray(columns)
        var maxRowSum = 0.0
        for (row in matrix) {
            var rowSum = 0.0
            for (column in row.indices) {
                val magnitude = Math.abs(row[column])
                rowSum += magnitude
                columnSums[column] += magnitude
            }
            maxRowSum = maxOf(maxRowSum, rowSum)
        }
        // Unit-length inputs and this operator-norm bound let compliant matrices skip the scan.
        if (maxRowSum * columnSums.max() <= 1.0) return 1.0

        var maxNormSquared = 1.0
        for (entity in entities) {
            var normSquared = 0.0
            for (column in 0 until columns) {
                var projected = 0.0
                for (row in matrix.indices) {
                    projected += entity[row] * matrix[row][column]
                }
                normSquared += sqr(projected)
            }
            maxNormSquared = maxOf(maxNormSquared, normSquared)
        }
        return sqrt(maxNormSquared)
    }

    private fun sqr(x: Double): Double = x * x
}
