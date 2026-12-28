package com.fujitsu.labs.transe

import io.github.oshai.kotlinlogging.KotlinLogging
import org.nd4j.linalg.api.ndarray.INDArray
import org.nd4j.linalg.factory.Nd4j
import java.io.EOFException
import java.io.File
import java.io.ObjectInputStream
import java.io.ObjectOutputStream
import java.util.Properties
import java.util.concurrent.ThreadLocalRandom
import kotlin.math.sqrt

/**
 * TransRを用いた学習、予測を行うクラス.
 * @author ugai@fujitsu.com
 */
class TransR private constructor(
    settings: Properties,
    private val configDirectory: File,
) : Embedding(settings) {
    private val logger = KotlinLogging.logger {}

    private data class TrainingPair(
        val head: Int,
        val tail: Int,
        val relation: Int,
        val negativeHead: Int,
        val negativeTail: Int,
    )

    private class RelationGradient(
        n: Int,
        m: Int,
    ) {
        val vector = FloatArray(m)
        val projection = Array(n) { FloatArray(m) }
    }

    private var a: Array<Array<FloatArray>> = emptyArray()
    private val m = property.getProperty("relationDimension")?.toInt() ?: n
    private var useL1 = l1Flag
    private var preparedForTraining = false
    private var tailReplacementProbability: FloatArray = floatArrayOf()

    constructor(fileName: String) : this(Embedding.readProperties(fileName), File(fileName).absoluteFile.parentFile)

    constructor() : this(Embedding.readProperties(), File(".").absoluteFile)

    private var relationMatrixMap: Map<String, INDArray> = mapOf()

    @Synchronized
    fun getRelationMatrixMap(): Map<String, INDArray> {
        ensureFloatNd4j()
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
    ): Map<String, Float> = scoreTail(head, relation, PredictionOptions())

    override fun scoreTail(
        head: String,
        relation: String,
        options: PredictionOptions,
    ): Map<String, Float> {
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
    ): Map<String, Float> = scoreRelation(head, tail, PredictionOptions())

    override fun scoreRelation(
        head: String,
        tail: String,
        options: PredictionOptions,
    ): Map<String, Float> {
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
    ): Map<String, Float> = scoreHead(relation, tail, PredictionOptions())

    override fun scoreHead(
        relation: String,
        tail: String,
        options: PredictionOptions,
    ): Map<String, Float> {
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
    ): Float {
        val distance = nd4jDistance(target, candidate, useL1)
        return if (useL1) distance else sqr(distance)
    }

    override fun prepare(
        entities: List<String>,
        relations: List<String>,
        triples: List<Triple<String, String, String>>,
    ): TransR {
        val entityIds = entities.withIndex().associate { (id, name) -> name to id }
        val relationIds = relations.withIndex().associate { (id, name) -> name to id }
        require(entityIds.size == entities.size) { "Entity names must be unique" }
        require(relationIds.size == relations.size) { "Relation names must be unique" }
        val encoded = linkedSetOf<Triple<Int, Int, Int>>()
        for ((head, tail, relation) in triples) {
            encoded.add(Triple(entityIds.getValue(head), relationIds.getValue(relation), entityIds.getValue(tail)))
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

        val heads = if (method == 0) null else Array(relationNum) { mutableSetOf<Int>() }
        val tails = if (method == 0) null else Array(relationNum) { mutableSetOf<Int>() }
        for ((head, relation, tail) in encoded) {
            fbH.add(head)
            fbL.add(tail)
            fbR.add(relation)
            heads?.get(relation)?.add(head)
            tails?.get(relation)?.add(tail)
        }
        ok.addAll(encoded)
        tailReplacementProbability =
            FloatArray(relationNum) {
                val headCount = heads?.get(it)?.size ?: 0
                val count = headCount.toFloat() + (tails?.get(it)?.size ?: 0)
                if (count == 0f) 0.5f else headCount / count
            }
        preparedForTraining = true
        return this
    }

    private fun residuals(
        head: Int,
        tail: Int,
        relation: Int,
    ): FloatArray =
        FloatArray(relationVec[relation].size) { column ->
            var projectedHead = 0f
            var projectedTail = 0f
            for (row in entityVec[head].indices) {
                val projection = a[relation][row][column]
                projectedHead += projection * entityVec[head][row]
                projectedTail += projection * entityVec[tail][row]
            }
            projectedTail - projectedHead - relationVec[relation][column]
        }

    private fun distance(residuals: FloatArray): Float {
        var sum = 0f
        for (residual in residuals) sum += if (useL1) Math.abs(residual) else sqr(residual)
        return sum
    }

    override fun run() = run(emptyList())

    /**
     * Uses TransE initialization, then selects the checkpoint with the best raw validation mean rank.
     * Triples are ordered as (head, tail, relation).
     */
    fun run(
        validationTriples: List<Triple<String, String, String>>,
        patience: Int = maxOf(1, nepoch),
    ) {
        val validation = validateTrainingRequest(validationTriples, patience)
        val checkpoint = resolveConfigPath("transEVectors")
        val pretrainingConfig = resolveConfigPath("transEProperties")
        require(checkpoint == null || pretrainingConfig == null) { "Set either transEVectors or transEProperties" }

        val pretrained =
            if (checkpoint != null) {
                TransE().apply { loadVectors(checkpoint.path) }
            } else {
                val settings = Embedding.readProperties(pretrainingConfig?.path)
                if (pretrainingConfig == null) settings.setProperty("n", n.toString())
                require(settings.getProperty("n")?.toInt() == n) { "TransE n must equal TransR n ($n)" }
                TransE(settings).prepareFromEncodedGraph(this).apply { run() }
            }
        trainFromTransE(pretrained, validation, patience)
    }

    /** Reuses trained TransE vectors without modifying the source model. Vectors are matched by name. */
    fun runFromTransE(
        pretrained: TransE,
        validationTriples: List<Triple<String, String, String>> = emptyList(),
        patience: Int = maxOf(1, nepoch),
    ) {
        val validation = validateTrainingRequest(validationTriples, patience)
        trainFromTransE(pretrained, validation, patience)
    }

    private fun validateTrainingRequest(
        validationTriples: List<Triple<String, String, String>>,
        patience: Int,
    ): List<Triple<Int, Int, Int>> {
        check(preparedForTraining) { "Call prepare() with training triples before training TransR" }
        require(n > 0 && m > 0) { "Embedding dimensions must be positive" }
        require(patience > 0) { "patience must be positive" }
        return validationTriples.map(::encodeTriple)
    }

    private fun trainFromTransE(
        pretrained: TransE,
        validation: List<Triple<Int, Int, Int>>,
        patience: Int,
    ) {
        val (entities, relations) = pretrained.initialVectorsFor(id2entity.values.toList(), id2relation.values.toList(), n)
        train(entities, relations, validation, patience)
    }

    private fun resolveConfigPath(key: String): File? = property.getProperty(key)?.let { configDirectory.resolve(it) }

    internal fun train(
        initialEntities: Array<FloatArray>,
        initialRelations: Array<FloatArray>,
        validation: List<Triple<Int, Int, Int>> = emptyList(),
        patience: Int = maxOf(1, nepoch),
    ) {
        check(preparedForTraining) { "Call prepare() with training triples before training TransR" }
        val examples = fbH.indices.toMutableList()
        val configuredBatchSize = property.getProperty("batchSize")?.toInt()
        require(configuredBatchSize == null || configuredBatchSize > 0) { "batchSize must be positive" }
        require(configuredBatchSize != null || nbatches > 0) { "nbatches must be positive" }
        val batchSize = configuredBatchSize ?: if (examples.isEmpty()) 1 else (examples.size - 1) / nbatches + 1
        useL1 = l1Flag
        val emptyVector = FloatArray(0)
        val entities = Array(entityNum) { emptyVector }
        initializeIndices(entityNum, n.toLong()) { index ->
            entities[index] = initialEntities[index].copyOf(n).also(::norm)
        }
        val emptyMatrix = emptyArray<FloatArray>()
        val projections = Array(relationNum) { emptyMatrix }
        initializeIndices(relationNum, n.toLong() * m) { relation ->
            projections[relation] =
                Array(n) { row ->
                    FloatArray(m).also { if (row < m) it[row] = 1f }
                }
        }
        entityVec = entities
        relationVec = Array(relationNum) { initialRelations[it].copyOf(m).also(::norm) }
        a = projections
        invalidatePredictionCaches()
        var bestRank = Float.POSITIVE_INFINITY
        var bestEpoch = 0
        var bestEntities: Array<FloatArray>? = null
        var bestRelations: Array<FloatArray>? = null
        var bestProjections: Array<Array<FloatArray>>? = null

        for (epoch in 1..nepoch) {
            res = 0f
            examples.shuffle()
            for (batch in examples.asSequence().chunked(batchSize)) {
                val entitiesByRelation = mutableMapOf<Int, MutableSet<Int>>()
                val pairs =
                    batch.mapNotNull { index ->
                        val head = fbH[index]
                        val tail = fbL[index]
                        val relation = fbR[index]
                        val (negativeHead, negativeTail) = sampleNegative(head, tail, relation) ?: return@mapNotNull null
                        val entities = entitiesByRelation.getOrPut(relation) { mutableSetOf() }
                        entities.add(head)
                        entities.add(tail)
                        entities.add(negativeHead)
                        entities.add(negativeTail)
                        TrainingPair(head, tail, relation, negativeHead, negativeTail)
                    }
                // An entity updated under a different relation can invalidate this relation's projection.
                for ((relation, entities) in entitiesByRelation) {
                    constrainBatchProjection(relation, entities)
                }

                val entityGradients = mutableMapOf<Int, FloatArray>()
                val relationGradients = mutableMapOf<Int, RelationGradient>()
                for ((head, tail, relation, negativeHead, negativeTail) in pairs) {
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
                }
                for ((relation, entities) in entitiesByRelation) {
                    constrainBatchProjection(relation, entities)
                }
            }
            logger.info { "epoch:$epoch $res" }

            if (validation.isNotEmpty()) {
                // Validate the constrained parameters that would be exported without modifying training state.
                val checkpoint = constrainedProjections()
                val meanRank = evaluateRanks(validation, emptySet(), checkpoint).raw.meanRank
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
        val replaceTail = ThreadLocalRandom.current().nextFloat() < tailReplacementProbability[relation]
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

    private fun evaluateRanks(
        test: List<Triple<Int, Int, Int>>,
        known: Set<Triple<Int, Int, Int>>,
        projections: Array<Array<FloatArray>>,
        parallelism: Int = evaluationParallelism,
    ): LinkPredictionMetrics =
        rankLinkPredictionsByRelation(test, known, parallelism) { relation ->
            projectedScorer(relation, projections[relation])
        }

    private fun projectedScorer(
        relation: Int,
        matrix: Array<FloatArray>,
    ): (head: Int, tail: Int) -> Float {
        val relationVector = relationVec[relation]
        val projected =
            Array(entityNum) { entity ->
                val vector = entityVec[entity]
                FloatArray(relationVector.size) { column ->
                    var sum = 0f
                    for (row in vector.indices) sum += vector[row] * matrix[row][column]
                    sum
                }
            }
        return { head, tail ->
            var sum = 0f
            for (column in relationVector.indices) {
                val residual = projected[tail][column] - projected[head][column] - relationVector[column]
                sum += if (useL1) Math.abs(residual) else sqr(residual)
            }
            sum
        }
    }

    /** Evaluates head and tail predictions. Supply validation triples as additional known positives. */
    @JvmOverloads
    fun evaluate(
        testTriples: List<Triple<String, String, String>>,
        otherKnownTriples: List<Triple<String, String, String>> = emptyList(),
        parallelism: Int = evaluationParallelism,
    ): LinkPredictionMetrics {
        val (test, known) = evaluationInput(testTriples, otherKnownTriples)
        return evaluateRanks(test, known, a, parallelism)
    }

    /** Evaluates the same ranks as [evaluate], sharing each relation's projection table among workers. */
    suspend fun evaluateParallel(
        testTriples: List<Triple<String, String, String>>,
        otherKnownTriples: List<Triple<String, String, String>> = emptyList(),
        parallelism: Int = evaluationParallelism,
    ): LinkPredictionMetrics {
        val (test, known) = evaluationInput(testTriples, otherKnownTriples)
        return rankLinkPredictionsParallel(test, known, parallelism) { relation ->
            projectedScorer(relation, a[relation])
        }
    }

    private fun evaluationInput(
        testTriples: List<Triple<String, String, String>>,
        otherKnownTriples: List<Triple<String, String, String>>,
    ): Pair<List<Triple<Int, Int, Int>>, Set<Triple<Int, Int, Int>>> {
        require(testTriples.isNotEmpty()) { "At least one test triple is required" }
        require(a.isNotEmpty()) { "Train or load a TransR model before evaluation" }
        val test = testTriples.map(::encodeTriple)
        val known = ok.toMutableSet()
        known.addAll(test)
        known.addAll(otherKnownTriples.map(::encodeTriple))
        return test to known
    }

    override fun writeExtraVectors(output: ObjectOutputStream) {
        output.writeUTF("TranSPARQL-TransR-2")
        output.writeObject(a)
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
        val format =
            try {
                input.readUTF()
            } catch (error: EOFException) {
                throw IllegalArgumentException("Saved TransR model has no projection matrices. Retrain and save it again.", error)
            }
        require(format == "TranSPARQL-TransR-2") { "Unsupported TransR vector format" }
        val storedProjections = input.readObject()
        require(storedProjections is Array<*>) { "Expected saved TransR projection matrices" }
        val projections =
            Array(storedProjections.size) { relation ->
                asFloatVectors(requireNotNull(storedProjections[relation]))
            }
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
        preparedForTraining = false
        fbH.clear()
        fbL.clear()
        fbR.clear()
        tailReplacementProbability = floatArrayOf()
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
        entityGradients: MutableMap<Int, FloatArray>,
        relationGradients: MutableMap<Int, RelationGradient>,
    ) {
        val positive = residuals(head, tail, relation)
        val negative = residuals(negativeHead, negativeTail, relation)
        val loss = margin + distance(positive) - distance(negative)
        if (loss <= 0f) return
        res += loss

        for (column in 0 until m) {
            positive[column] = rate * if (l1Flag) Math.signum(positive[column]) else 2f * positive[column]
            negative[column] = rate * if (l1Flag) Math.signum(negative[column]) else 2f * negative[column]
        }

        val relationGradient = relationGradients.getOrPut(relation) { RelationGradient(n, m) }
        val headGradient = entityGradients.getOrPut(head) { FloatArray(n) }
        val tailGradient = entityGradients.getOrPut(tail) { FloatArray(n) }
        val negativeHeadGradient = entityGradients.getOrPut(negativeHead) { FloatArray(n) }
        val negativeTailGradient = entityGradients.getOrPut(negativeTail) { FloatArray(n) }

        for (row in 0 until n) {
            val positiveDifference = entityVec[head][row] - entityVec[tail][row]
            val negativeDifference = entityVec[negativeHead][row] - entityVec[negativeTail][row]
            var positiveUpdate = 0f
            var negativeUpdate = 0f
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

    private fun constrainBatchProjection(
        relation: Int,
        entities: Set<Int>,
    ) {
        val matrix = a[relation]
        val divisor = projectionDivisor(matrix, entities.asSequence().map { entityVec[it] })
        if (divisor > 1f) {
            for (row in matrix) {
                for (column in row.indices) row[column] /= divisor
            }
        }
    }

    private fun constrainedProjections(): Array<Array<FloatArray>> =
        Array(a.size) { relation -> constrainedProjection(a[relation], entityVec.asSequence()) }

    internal fun constrainedProjection(
        matrix: Array<FloatArray>,
        entities: Sequence<FloatArray>,
    ): Array<FloatArray> {
        val divisor = projectionDivisor(matrix, entities)
        return if (divisor == 1f) {
            matrix
        } else {
            Array(matrix.size) { row ->
                FloatArray(matrix[row].size) { column -> matrix[row][column] / divisor }
            }
        }
    }

    private fun projectionDivisor(
        matrix: Array<FloatArray>,
        entities: Sequence<FloatArray>,
    ): Float {
        val columns = matrix.first().size
        val columnSums = FloatArray(columns)
        var maxRowSum = 0f
        for (row in matrix) {
            var rowSum = 0f
            for (column in row.indices) {
                val magnitude = Math.abs(row[column])
                rowSum += magnitude
                columnSums[column] += magnitude
            }
            maxRowSum = maxOf(maxRowSum, rowSum)
        }
        // Unit-length inputs and this operator-norm bound let compliant matrices skip the scan.
        if (maxRowSum * columnSums.max() <= 1f) return 1f

        var maxNormSquared = 1f
        for (entity in entities) {
            var normSquared = 0f
            for (column in 0 until columns) {
                var projected = 0f
                for (row in matrix.indices) {
                    projected += entity[row] * matrix[row][column]
                }
                normSquared += sqr(projected)
            }
            maxNormSquared = maxOf(maxNormSquared, normSquared)
        }
        return sqrt(maxNormSquared)
    }

    private fun sqr(x: Float): Float = x * x
}
