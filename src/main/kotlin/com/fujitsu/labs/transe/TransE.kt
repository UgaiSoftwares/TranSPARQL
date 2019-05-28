/*
 * To change this license header, choose License Headers in Project Properties.
 * To change this template file, choose Tools | Templates
 * and open the template in the editor.
 */
package com.fujitsu.labs.transe

import mu.KotlinLogging
import org.apache.commons.lang3.tuple.ImmutableTriple
import org.apache.commons.lang3.tuple.Triple
import org.nd4j.linalg.api.ndarray.INDArray
import org.nd4j.linalg.factory.Nd4j

/**
 * TransEを用いた学習、予測を行うクラス.
 * @author ugai
 */
class TransE {

    private val logger = KotlinLogging.logger {}
    private val L1_flag = true
    private val n = 200 // dimension
    private val method = 0
    private val rate = 0.001
    private val margin = 1.0

    private var relation_num: Int = 0
    private var entity_num: Int = 0
    private val relation2id: MutableMap<String, Int> = mutableMapOf()
    private val entity2id: MutableMap<String, Int> = mutableMapOf()
    private val id2entity: MutableMap<Int, String> = mutableMapOf()
    private val id2relation: MutableMap<Int, String> = mutableMapOf()
    private val left_entity: MutableMap<Int, MutableMap<Int, Int>> = mutableMapOf()
    private val right_entity: MutableMap<Int, MutableMap<Int, Int>> = mutableMapOf()
    private val left_num: MutableMap<Int, Double?> = mutableMapOf()
    private val right_num: MutableMap<Int, Double?> = mutableMapOf()
    private val ok: MutableSet<Triple<Int, Int, Int>> = mutableSetOf()
    private var res: Double = 0.toDouble()
    private val fb_h: MutableList<Int> = mutableListOf()
    private val fb_l: MutableList<Int> = mutableListOf()
    private val fb_r: MutableList<Int> = mutableListOf()

    private var relation_vec: Array<DoubleArray> = arrayOf()
    private var entity_vec: Array<DoubleArray> = arrayOf()
    private var relation_tmp: Array<DoubleArray> = arrayOf()
    private var entity_tmp: Array<DoubleArray> = arrayOf()
    private var entityNdMap: MutableMap<String, INDArray>? = null
    private var relationNdMap: MutableMap<String, INDArray>? = null


    /**
     * ヘッドとリレーションからテールを予測するメソッド.
     */
    fun predictTail(head: String, relation: String): MutableMap<String, Double> {
        val entityMap = getEntityNdMap()
        val relationMap = getRelationNdMap()
        val vecA = entityMap[head]!!
        val vecR1 = relationMap[relation]
        //    val r = vecA + vecR1
        val vecC = vecA.add(vecR1)
        val map = entityMap.asIterable().associate { it.key to vecC.distance1(entityMap[it.key]) }
        val max = map.maxBy { it.value }
        return map.toList().sortedBy { it.second }.associate { it.first to it.second / max!!.value }.toMutableMap()
    }

    fun predictTail(head: String, relation: String, maxScore: Double): MutableMap<String, Double> {
        val r: MutableMap<String, Double> = mutableMapOf()
        val tails = predictTail(head, relation)
        tails.forEach {
            if (it.value > maxScore) {
                return r
            } else {
                r[it.key] = it.value
            }
        }
        return r
    }


    fun getEntityNdMap(): MutableMap<String, INDArray> {
        if (entityNdMap == null) {
            entityNdMap = id2entity.asIterable().associate { it.value to Nd4j.create(entity_vec[it.key]) }.toMutableMap()
        }
        return entityNdMap as MutableMap<String, INDArray>
    }

    fun getRelationNdMap(): Map<String, INDArray> {
        if (relationNdMap == null) {
            relationNdMap = id2relation.asIterable().associate { it.value to Nd4j.create(relation_vec[it.key]) }.toMutableMap()
        }
        return relationNdMap as MutableMap<String, INDArray>
    }

    fun prepare(entities: List<String>, relations: List<String>, triples: List<Triple<String, String, String>>): TransE {
        for (i in 0 until entities.size) {
            entity2id[entities[i]] = i
            id2entity[i] = entities[i]
        }
        entity_num = entities.size
        for (i in 0 until relations.size) {
            relation2id[relations[i]] = i
            id2relation[i] = relations[i]
        }
        relation_num = relations.size

        for (triple in triples) {
            if (!left_entity.containsKey(relation2id[triple.right])) {
                left_entity[relation2id[triple.right]!!] = mutableMapOf()
            }
            if (!left_entity[relation2id[triple.right]]!!.containsKey(entity2id[triple.left])) {
                left_entity[relation2id[triple.right]]!!.set(entity2id[triple.left]!!, 0)
            }
            left_entity[relation2id[triple.right]]!!.set(entity2id[triple.left]!!,
                    left_entity[relation2id[triple.right]]!!.get(entity2id[triple.left])!! + 1)
            if (!right_entity.containsKey(relation2id[triple.right]))
                right_entity.put(relation2id[triple.right]!!, mutableMapOf())
            if (!right_entity[relation2id[triple.right]]!!.containsKey(entity2id[triple.middle])) {
                right_entity[relation2id[triple.right]]!!.set(entity2id[triple.middle]!!, 0)
            }
            right_entity[relation2id[triple.right]]?.put(entity2id[triple.middle]!!,
                    right_entity[relation2id[triple.right]]!!.get(entity2id[triple.middle])!! + 1)
            add(entity2id[triple.left]!!, entity2id[triple.middle]!!, relation2id[triple.right]!!)
        }

        for (i in 0 until relation_num) {
            var sum1 = 0.0
            var sum2 = 0.0
            for ((key, value) in left_entity[i]!!) {
                sum1++
                sum2 += value
            }
            left_num.put(i, sum2 / sum1)
        }
        for (i in 0 until relation_num) {
            var sum1 = 0.0
            var sum2 = 0.0
            for ((key, value) in right_entity[i]!!) {
                sum1++
                sum2 += value
            }
            right_num.put(i, sum2 / sum1)
        }
        logger.info("relation_num=$relation_num")
        logger.info("entity_num=$entity_num")
        return this
    }

    fun run() {
        relation_vec = Array(relation_num) { DoubleArray(n) }
        entity_vec = Array(entity_num) { DoubleArray(n) }
//        relation_tmp = Array(relation_num) { DoubleArray(n) }
//        entity_tmp = Array(entity_num) { DoubleArray(n) }
        for (i in 0 until relation_num) {
            for (ii in 0 until n)
                relation_vec[i][ii] = randn(0.0, 1.0 / n, -6.0 / Math.sqrt(n.toDouble()), 6.0 / Math.sqrt(n.toDouble()))
            norm(relation_vec[i])
        }
        for (i in 0 until entity_num) {
            for (ii in 0 until n)
                entity_vec[i][ii] = randn(0.0, 1.0 / n, -6.0 / Math.sqrt(n.toDouble()), 6.0 / Math.sqrt(n.toDouble()))
            norm(entity_vec[i])
        }
        bfgs()
    }

    private fun bfgs() {
        logger.info("BFGS:")
        res = 0.0
        val nbatches = 100
        val nepoch = 1000
        val batchsize = fb_h.size / nbatches
        for (epoch in 0 until nepoch) {
            res = 0.0
            for (batch in 0 until nbatches) {
                relation_tmp = relation_vec.clone()
                entity_tmp = entity_vec.clone()
                for (k in 0 until batchsize) {
                    val i = rand_max(fb_h.size)
                    var j = rand_max(entity_num)
                    var pr = 500.0
                    if (method != 0)
                        pr = 1000.0 * right_num[fb_r[i]]!! / (right_num[fb_r[i]]!! + left_num[fb_r[i]]!!)
                    if (rand_max(1000) < pr) {
                        while (ok.contains(ImmutableTriple(fb_h[i], fb_r[i], j))) {
                            j = rand_max(entity_num)
                        }
                        train_kb(fb_h[i], fb_l[i], fb_r[i], fb_h[i], j, fb_r[i])
                    } else {
                        while (ok.contains(ImmutableTriple(j, fb_r[i], fb_l[i])))
                            j = rand_max(entity_num)
                        train_kb(fb_h[i], fb_l[i], fb_r[i], j, fb_l[i], fb_r[i])
                    }
                    norm(relation_tmp[fb_r[i]])
                    norm(entity_tmp[fb_h[i]])
                    norm(entity_tmp[fb_l[i]])
                    norm(entity_tmp[j])
                }
                relation_vec = relation_tmp
                entity_vec = entity_tmp
            }
            logger.info("epoch:$epoch $res")
        }
    }

    private fun calc_sum(e1: Int, e2: Int, rel: Int): Double {
        var sum = 0.0
        if (L1_flag) {
            for (ii in 0 until n)
                sum += Math.abs(entity_vec[e2][ii] - entity_vec[e1][ii] - relation_vec[rel][ii])
        } else {
            for (ii in 0 until n)
                sum += Math.pow(entity_vec[e2][ii] - entity_vec[e1][ii] - relation_vec[rel][ii], 2.0)
        }
        return sum
    }

    private fun gradient(e1_a: Int, e2_a: Int, rel_a: Int, e1_b: Int, e2_b: Int, rel_b: Int) {
        for (ii in 0 until n) {
            var x = 2.0 * (entity_vec[e2_a][ii] - entity_vec[e1_a][ii] - relation_vec[rel_a][ii])
            if (L1_flag)
                if (x > 0)
                    x = 1.0
                else
                    x = -1.0
            relation_tmp[rel_a][ii] -= -1.0 * rate * x
            entity_tmp[e1_a][ii] -= -1.0 * rate * x
            entity_tmp[e2_a][ii] += -1.0 * rate * x
            x = 2.0 * (entity_vec[e2_b][ii] - entity_vec[e1_b][ii] - relation_vec[rel_b][ii])
            if (L1_flag)
                if (x > 0)
                    x = 1.0
                else
                    x = -1.0
            relation_tmp[rel_b][ii] -= rate * x
            entity_tmp[e1_b][ii] -= rate * x
            entity_tmp[e2_b][ii] += rate * x
        }
    }

    private fun train_kb(e1_a: Int, e2_a: Int, rel_a: Int, e1_b: Int, e2_b: Int, rel_b: Int) {
        val sum1 = calc_sum(e1_a, e2_a, rel_a)
        val sum2 = calc_sum(e1_b, e2_b, rel_b)
        if (sum1 + margin > sum2) {
            res += margin + sum1 - sum2
            gradient(e1_a, e2_a, rel_a, e1_b, e2_b, rel_b)
        }
    }

    private fun rand(min: Double, max: Double): Double {
        return min + (max - min) * Math.random()
    }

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

    private fun vec_len(a: DoubleArray): Double {
        var res = 0.0
        for (anA in a) res += anA * anA
        res = Math.sqrt(res)
        return res
    }

    private fun norm(a: DoubleArray) {
        val x = vec_len(a)
        if (x > 1)
            for (ii in a.indices)
                a[ii] /= x
    }

    private fun rand_max(x: Int): Int {
        return (Math.random() * x).toInt()
    }

    private fun add(e1: Int, e2: Int, r: Int) {
        fb_h.add(e1)
        fb_r.add(r)
        fb_l.add(e2)
        val triple = ImmutableTriple(e1, r, e2)
        ok.add(triple)
    }

}
