/*
 * To change this license header, choose License Headers in Project Properties.
 * To change this template file, choose Tools | Templates
 * and open the template in the editor.
 */
package com.fujitsu.labs.transe

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import mu.KotlinLogging
import org.nd4j.linalg.api.ndarray.INDArray
import org.nd4j.linalg.ops.transforms.Transforms
import org.nd4j.linalg.factory.Nd4j
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.ObjectInputStream
import java.io.ObjectOutputStream
import java.util.Properties
import java.util.concurrent.ThreadLocalRandom

/**
 * TransEを用いた学習、予測を行うクラス.
 * @author ugai
 */
class TransE {

    private val logger = KotlinLogging.logger {}
    private val l1Flag: Boolean

    /**
     * dimension
     */
    private val n: Int
    private val method: Int
    private val rate: Double
    private val margin: Double

    /**
     *  学習がヘッドのエンティティの数/nbatches 回動くので, エンティティの数が少ない場合は nbatches も小さくする
     */
    private val nbatches: Int
    private val nepoch: Int

    private var relationNum: Int = 0
    private var entityNum: Int = 0
    private val relation2id: MutableMap<String, Int> = mutableMapOf()
    private val entity2id: MutableMap<String, Int> = mutableMapOf()
    private var id2entity: MutableMap<Int, String> = mutableMapOf()
    private var id2relation: MutableMap<Int, String> = mutableMapOf()
    private val leftEntity: MutableMap<Int, MutableMap<Int, Int>> = mutableMapOf()
    private val rightEntity: MutableMap<Int, MutableMap<Int, Int>> = mutableMapOf()
    private val leftNum: MutableMap<Int, Double?> = mutableMapOf()
    private val rightNum: MutableMap<Int, Double?> = mutableMapOf()
    private val ok: MutableSet<Triple<Int, Int, Int>> = mutableSetOf()
    private var res: Double = 0.0
    private val fbH: MutableList<Int> = mutableListOf()
    private val fbL: MutableList<Int> = mutableListOf()
    private val fbR: MutableList<Int> = mutableListOf()

    private var relationVec: Array<DoubleArray> = arrayOf()
    private var entityVec: Array<DoubleArray> = arrayOf()
    private var relationTmp: Array<DoubleArray> = arrayOf()
    private var entityTmp: Array<DoubleArray> = arrayOf()
    private var entityNdMap: MutableMap<String, INDArray>? = null
    private var relationNdMap: MutableMap<String, INDArray>? = null

    init {
        val property = Properties()
        property.load(ClassLoader.getSystemResource("params.properties").openStream())
        rate = property.getProperty("rate").toDouble()
        method = property.getProperty("method").toInt()
        margin = property.getProperty("margin").toDouble()
        n = property.getProperty("n").toInt()
        l1Flag = property.getProperty("l1Flag").toBoolean()
        nbatches = property.getProperty("nbatches").toInt()
        nepoch = property.getProperty("nepoch").toInt()
        logger.debug(property.toString())
    }

    fun predict(head: String, relation: String, tail: String, location: String, score: Double): MutableMap<String, Double> {
        if (location.equals("tail")) {
            return predictTail(head, relation, score)
        } else if (location.equals("relation")) {
            return predictRelation(head, tail, score)
        } else if (location.equals("head")) {
            return predictHead(relation, tail, score)
        } else {
            return mutableMapOf()
        }
    }

    /**
     * ヘッドとテールからリレーションを予測するメソッド.
     */
    fun predictRelation0(head: String, tail: String): MutableMap<String, Double> {
        val entityMap = getEntityNdMap()
        val relationMap = getRelationNdMap()
        val vecA = entityMap[head]
        val vecR1 = entityMap[tail]
        //    val r = vecA + vecR1
        val vecC = vecR1!!.sub(vecA)
        val map = relationMap.asIterable().associate { it.key to Transforms.cosineSim(vecC, relationMap[it.key]!!) }
        return map.toList().sortedByDescending { it.second }.associate { it.first to it.second }.toMutableMap()
    }

    /**
     * リレーションとテールからヘッドを予測するメソッド.
     */
    fun predictHead0(relation: String, tail: String): MutableMap<String, Double> {
        val entityMap = getEntityNdMap()
        val relationMap = getRelationNdMap()
        val vecA = relationMap[relation]
        val vecR1 = entityMap[tail]
        //    val r = vecA + vecR1
        val vecC = vecR1!!.sub(vecA)
        val map: MutableMap<String, Double> = mutableMapOf()
        runBlocking {
            entityMap.forEach {
                launch(Dispatchers.Default) {
                    logger.info("Start(${it.key})")
                    map[it.key] = Transforms.cosineSim(vecC, entityMap[it.key]!!)
                    logger.info("End(${it.key})")
                }
            }
        }
        return map.toList().sortedByDescending { it.second }.associate { it.first to it.second }.toMutableMap()
    }

    /**
     * ヘッドとリレーションからテールを予測するメソッド.
     */
    fun predictTail0(head: String, relation: String): MutableMap<String, Double> {
        val entityMap = getEntityNdMap()
        val relationMap = getRelationNdMap()
        val vecA = entityMap[head]
        val vecR1 = relationMap[relation]
        //    val r = vecA + vecR1
        val vecC = vecA!!.add(vecR1)
        val map: MutableMap<String, Double> = mutableMapOf()
        runBlocking {
            entityMap.forEach {
                launch(Dispatchers.Default) {
                    logger.info("Start(${it.key}): Predict Tail")
                    map[it.key] = Transforms.cosineSim(vecC, entityMap[it.key]!!)
                    logger.info("End(${it.key}): Predict Tail")
                }
            }
        }
        return map.toList().sortedByDescending { it.second }.associate { it.first to it.second }.toMutableMap()
    }

    /**
     * ヘッドとリレーションからテールを予測するメソッド.
     * コサイン類似度が0.7より大きい(45度より近い)ノードを出力.
     */
    fun predictTail(head: String, relation: String): MutableMap<String, Double> {
        return predictTail(head, relation, 0.707)
    }

    /**
     * ヘッドとリレーションからテールを予測するメソッド.
     * @param minScore コサイン類似度がminScoreより大きい場合に出力
     */
    fun predictTail(head: String, relation: String, minScore: Double): MutableMap<String, Double> {
        val r: MutableMap<String, Double> = mutableMapOf()
        val tails = predictTail0(head, relation)
        tails.forEach {
            if (it.value <= minScore) {
                return r
            } else {
                r[it.key] = it.value
            }
        }
        return r
    }

    /**
     * ヘッドとテールからリレーションを予測するメソッド.
     * @param minScore コサイン類似度がminScoreより大きい場合に出力
     */
    fun predictRelation(head: String, tail: String, minScore: Double): MutableMap<String, Double> {
        val r: MutableMap<String, Double> = mutableMapOf()
        val heads = predictRelation0(head, tail)
        heads.forEach {
            if (it.value <= minScore) {
                return r
            } else {
                r[it.key] = it.value
            }
        }
        return r
    }

    /**
     * ヘッドとリレーションからテールを予測するメソッド.
     * @param minScore コサイン類似度がminScoreより大きい場合に出力
     */
    fun predictHead(relation: String, tail: String, minScore: Double): MutableMap<String, Double> {
        val r: MutableMap<String, Double> = mutableMapOf()
        val heads = predictHead0(relation, tail)
        heads.forEach {
            if (it.value <= minScore) {
                return r
            } else {
                r[it.key] = it.value
            }
        }
        return r
    }

    fun getEntityNdMap(): MutableMap<String, INDArray> {
        if (entityNdMap == null) {
            entityNdMap = id2entity.asIterable().associate { it.value to Nd4j.create(entityVec[it.key]) }.toMutableMap()
        }
        return entityNdMap as MutableMap<String, INDArray>
    }

    fun getRelationNdMap(): Map<String, INDArray> {
        if (relationNdMap == null) {
            relationNdMap = id2relation.asIterable().associate { it.value to Nd4j.create(relationVec[it.key]) }.toMutableMap()
        }
        return relationNdMap as MutableMap<String, INDArray>
    }

    fun saveVectors(fileName: String) {
        val oos = ObjectOutputStream(FileOutputStream(fileName))
        oos.writeObject(entityVec)
        oos.writeObject(relationVec)
        oos.writeObject(id2entity)
        oos.writeObject(id2relation)
        oos.close()
    }

    fun loadVectors(fileName: String) {
        val oos = ObjectInputStream(FileInputStream(fileName))
        var x = oos.readObject()
        when (x) {
            is Array<*> -> entityVec = x as Array<DoubleArray>
        }
        x = oos.readObject()
        when (x) {
            is Array<*> -> relationVec = x as Array<DoubleArray>
        }
        x = oos.readObject()
        when (x) {
            is MutableMap<*, *> -> id2entity = x as MutableMap<Int, String>
        }
        x = oos.readObject()
        when (x) {
            is MutableMap<*, *> -> id2relation = x as MutableMap<Int, String>
        }
        oos.close()
    }

    fun prepare(entities: List<String>, relations: List<String>, triples: List<Triple<String, String, String>>): TransE {
        runBlocking {
            launch(Dispatchers.Default) {
                for (i in 0 until entities.size) {
                    entity2id[entities[i]] = i
                    id2entity[i] = entities[i]
                }
                entityNum = entities.size
            }
            launch(Dispatchers.Default) {
                for (i in 0 until relations.size) {
                    relation2id[relations[i]] = i
                    id2relation[i] = relations[i]
                }
                relationNum = relations.size
            }
        }

        for (triple in triples) {
                    if (!leftEntity.containsKey(relation2id[triple.third])) {
                        leftEntity[relation2id[triple.third]!!] = mutableMapOf()
                    }
                    if (!leftEntity[relation2id[triple.third]]!!.containsKey(entity2id[triple.first])) {
                        leftEntity[relation2id[triple.third]]!!.set(entity2id[triple.first]!!, 0)
                    }
                    leftEntity[relation2id[triple.third]]!!.set(entity2id[triple.first]!!,
                            leftEntity[relation2id[triple.third]]!!.get(entity2id[triple.first])!! + 1)
                    if (!rightEntity.containsKey(relation2id[triple.third]))
                        rightEntity.put(relation2id[triple.third]!!, mutableMapOf())
                    if (!rightEntity[relation2id[triple.third]]!!.containsKey(entity2id[triple.second])) {
                        rightEntity[relation2id[triple.third]]!!.set(entity2id[triple.second]!!, 0)
                    }
                    rightEntity[relation2id[triple.third]]!!.put(entity2id[triple.second]!!,
                            rightEntity[relation2id[triple.third]]!!.get(entity2id[triple.second])!! + 1)
            add(entity2id[triple.first]!!, entity2id[triple.second]!!, relation2id[triple.third]!!)
        }
        runBlocking {
            launch(Dispatchers.Default) {

                for (i in 0 until relationNum) {
                    var sum1 = 0.0
                    var sum2 = 0.0
                    for ((key, value) in leftEntity[i]!!) {
                        sum1++
                        sum2 += value
                    }
                    leftNum.put(i, sum2 / sum1)
                }
            }
            launch(Dispatchers.Default) {
                for (i in 0 until relationNum) {
                    var sum1 = 0.0
                    var sum2 = 0.0
                    for ((key, value) in rightEntity[i]!!) {
                        sum1++
                        sum2 += value
                    }
                    rightNum.put(i, sum2 / sum1)
                }
            }
        }
        logger.info("relationNum=$relationNum")
        logger.info("entityNum=$entityNum")
        return this
    }

    fun run() {
        relationVec = Array(relationNum) { DoubleArray(n) }
        for (i in 0 until relationNum) {
            runBlocking {
            for (ii in 0 until n) {
		launch(Dispatchers.Default) {
                relationVec[i][ii] = randn(0.0, 1.0 / n, -6.0 / Math.sqrt(n.toDouble()), 6.0 / Math.sqrt(n.toDouble()))
		}
	    }
            }
            norm(relationVec[i])
        }
        entityVec = Array(entityNum) { DoubleArray(n) }
        for (i in 0 until entityNum) {
            runBlocking {
            for (ii in 0 until n) {
		launch(Dispatchers.Default) {
                entityVec[i][ii] = randn(0.0, 1.0 / n, -6.0 / Math.sqrt(n.toDouble()), 6.0 / Math.sqrt(n.toDouble()))
		}
		}
            }
            norm(entityVec[i])
        }
        bfgs()
    }

    private fun bfgs() {
        logger.info("Start BFGS")
        res = 0.0
        val batchsize = fbH.size / nbatches
        logger.debug("batchsize: $batchsize")
        for (epoch in 0 until nepoch) {
            runBlocking {
            res = 0.0
            for (batch in 0 until nbatches) {
            launch(Dispatchers.Default) {
                relationTmp = relationVec.clone()
                entityTmp = entityVec.clone()
                for (k in 0 until batchsize) {
                    val i = randMax(fbH.size)
                    var j = randMax(entityNum)
                    var pr = 500.0
                    if (method != 0)
                        pr = 1000.0 * rightNum[fbR[i]]!! / (rightNum[fbR[i]]!! + leftNum[fbR[i]]!!)
                    if (randMax(1000) < pr) {
                        while (ok.contains(Triple(fbH[i], fbR[i], j))) {
                            j = randMax(entityNum)
                        }
                        trainKb(fbH[i], fbL[i], fbR[i], fbH[i], j, fbR[i])
                    } else {
                        while (ok.contains(Triple(j, fbR[i], fbL[i])))
                            j = randMax(entityNum)
                        trainKb(fbH[i], fbL[i], fbR[i], j, fbL[i], fbR[i])
                    }
                    norm(relationTmp[fbR[i]])
                    norm(entityTmp[fbH[i]])
                    norm(entityTmp[fbL[i]])
                    norm(entityTmp[j])
                }
                relationVec = relationTmp
                entityVec = entityTmp
            }
            }
            logger.info("epoch:$epoch $res")
            }
        }
    }

    private fun calcSum(e1: Int, e2: Int, rel: Int): Double {
        var sum = 0.0
        if (l1Flag) {
            for (ii in 0 until n)
                sum += Math.abs(entityVec[e2][ii] - entityVec[e1][ii] - relationVec[rel][ii])
        } else {
            for (ii in 0 until n)
                sum += Math.pow(entityVec[e2][ii] - entityVec[e1][ii] - relationVec[rel][ii], 2.0)
        }
        return sum
    }

    private fun gradient(e1_a: Int, e2_a: Int, rel_a: Int, e1_b: Int, e2_b: Int, rel_b: Int) {
        for (ii in 0 until n) {
                var x = 2.0 * (entityVec[e2_a][ii] - entityVec[e1_a][ii] - relationVec[rel_a][ii])
                if (l1Flag)
                    if (x > 0)
                        x = 1.0
                    else
                        x = -1.0
                relationTmp[rel_a][ii] -= -1.0 * rate * x
                entityTmp[e1_a][ii] -= -1.0 * rate * x
                entityTmp[e2_a][ii] += -1.0 * rate * x
                x = 2.0 * (entityVec[e2_b][ii] - entityVec[e1_b][ii] - relationVec[rel_b][ii])
                if (l1Flag)
                    if (x > 0)
                        x = 1.0
                    else
                        x = -1.0
                relationTmp[rel_b][ii] -= rate * x
                entityTmp[e1_b][ii] -= rate * x
                entityTmp[e2_b][ii] += rate * x
        }
    }

    private fun trainKb(e1_a: Int, e2_a: Int, rel_a: Int, e1_b: Int, e2_b: Int, rel_b: Int) {
        val sum1 = calcSum(e1_a, e2_a, rel_a)
    val sum2 = calcSum(e1_b, e2_b, rel_b)
        if (sum1 + margin > sum2) {
            res += margin + sum1 - sum2
            gradient(e1_a, e2_a, rel_a, e1_b, e2_b, rel_b)
        }
    }

    private fun rand(min: Double, max: Double): Double = min + (max - min) * ThreadLocalRandom.current().nextDouble()

    private fun normal(x: Double, miu: Double, sigma: Double): Double {
        return 1.0 / Math.sqrt(2.0 * Math.PI) / sigma * Math.exp(-1.0 * (x - miu) * (x - miu) / (2.0 * sigma * sigma))
    }

    private fun randn(miu: Double, sigma: Double, min: Double, max: Double): Double {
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

    private fun vecLen(a: DoubleArray): Double {
        return Math.sqrt(a.sumByDouble { it })
    }

    private fun norm(a: DoubleArray) {
        val x = vecLen(a)
        if (x > 1)
            a.forEachIndexed { index, value ->
                a[index] = value / x
            }
    }

    private fun randMax(x: Int): Int = (ThreadLocalRandom.current().nextDouble() * x).toInt()

    private fun add(e1: Int, e2: Int, r: Int) {
        fbH.add(e1)
        fbR.add(r)
        fbL.add(e2)
        ok.add(Triple(e1, r, e2))
    }
}
