/*
 * To change this license header, choose License Headers in Project Properties.
 * To change this template file, choose Tools | Templates
 * and open the template in the editor.
 */
package com.fujitsu.labs.transe

import org.apache.commons.lang3.tuple.ImmutableTriple
import org.apache.commons.lang3.tuple.Triple

import kotlin.collections.Map.Entry

/**
 * @author ugai
 */
class TransE {

    private val L1_flag = true
    private val n = 200 // dimension
    private val method = 0
    private val rate = 0.001
    private val margin = 1.0

    private var relation_num: Int = 0
    private var entity_num: Int = 0
    private lateinit var relation2id: Map<String, Any>
    private lateinit var entity2id: Map<String, Any>
    private lateinit var id2entity: Map<Any, String>
    private lateinit var id2relation: Map<Any, String>
    private lateinit var left_entity: Map<Any, Any?>
    private var right_entity: Map<Integer, Any>? = null
    private var left_num: Map<Integer, Double>? = null
    private var right_num: Map<Integer, Double>? = null
    private lateinit var ok: Set<Triple<Int, Int, Int>>
    private var res: Double = 0.toDouble()
    private var fb_h: List<Integer>? = null
    private var fb_l: List<Integer>? = null
    private var fb_r: List<Integer>? = null

    private var relation_vec: Array<DoubleArray>? = null
    private var entity_vec: Array<DoubleArray>? = null
    private var relation_tmp: Array<DoubleArray>? = null
    private var entity_tmp: Array<DoubleArray>? = null

    val entityVecMap: Map<String, DoubleArray>
        get() {
            val r = HashMap()
            for (i in 0 until entity_num) {
                val name = id2entity[i]
                val vec = entity_vec[i]
                r.put(name, vec)
            }
            return r
        }

    fun prepare(entities: List<String>, relations: List<String>, triples: List<Triple<String, String, String>>) {
        ok = HashSet()

        entity2id = HashMap()
        id2entity = HashMap()
        for (i in 0 until entities.size()) {
            entity2id.put(entities[i], i)
            id2entity.put(i, entities[i])
        }
        entity_num = entities.size()
        relation2id = HashMap()
        id2relation = HashMap()
        for (i in 0 until relations.size()) {
            relation2id.put(relations[i], i)
            id2relation.put(i, relations[i])
        }
        relation_num = relations.size()

        left_entity = HashMap()
        right_entity = HashMap()
        fb_h = ArrayList()
        fb_r = ArrayList()
        fb_l = ArrayList()
        for (triple in triples) {
            if (!left_entity!!.containsKey(relation2id[triple.getRight()]))
                left_entity!!.put(relation2id!![triple.getRight()], HashMap())
            if (!left_entity!![relation2id!![triple.getRight()]].containsKey(entity2id[triple.getLeft()]))
                left_entity!![relation2id!![triple.getRight()]].put(entity2id[triple.getLeft()], 0)
            left_entity!![relation2id!![triple.getRight()]].put(entity2id[triple.getLeft()],
                    left_entity!![relation2id[triple.getRight()]].get(entity2id[triple.getLeft()]) + 1)

            if (!right_entity!!.containsKey(relation2id!![triple.getRight()]))
                right_entity!!.put(relation2id!![triple.getRight()], HashMap())
            if (!right_entity!![relation2id!![triple.getRight()]].containsKey(entity2id!![triple.getMiddle()]))
                right_entity!![relation2id!![triple.getRight()]].put(entity2id!![triple.getMiddle()], 0)
            right_entity!![relation2id!![triple.getRight()]].put(entity2id!![triple.getMiddle()],
                    right_entity!![relation2id!![triple.getRight()]].get(entity2id!![triple.getMiddle()]) + 1)
            add(entity2id!![triple.getLeft()], entity2id!![triple.getMiddle()], relation2id!![triple.getRight()])
        }
        left_num = HashMap()
        right_num = HashMap()
        for (i in 0 until relation_num) {
            var sum1 = 0.0
            var sum2 = 0.0
            for (it in left_entity!![i].entrySet()) {
                sum1++
                sum2 += it.getValue()
            }
            left_num!!.put(i, sum2 / sum1)
        }
        for (i in 0 until relation_num) {
            var sum1 = 0.0
            var sum2 = 0.0
            for (it in right_entity!![i].entrySet()) {
                sum1++
                sum2 += it.getValue()
            }
            right_num!!.put(i, sum2 / sum1)
        }
        System.out.println("relation_num=$relation_num")
        System.out.println("entity_num=$entity_num")
    }

    fun run() {
        relation_vec = Array(relation_num) { DoubleArray(n) }
        entity_vec = Array(entity_num) { DoubleArray(n) }
        relation_tmp = Array(relation_num) { DoubleArray(n) }
        entity_tmp = Array(entity_num) { DoubleArray(n) }
        for (i in 0 until relation_num) {
            for (ii in 0 until n)
                relation_vec!![i][ii] = randn(0.0, 1.0 / n, -6.0 / Math.sqrt(n), 6.0 / Math.sqrt(n))
            norm(relation_vec!![i])
        }
        for (i in 0 until entity_num) {
            for (ii in 0 until n)
                entity_vec!![i][ii] = randn(0.0, 1.0 / n, -6.0 / Math.sqrt(n), 6.0 / Math.sqrt(n))
            norm(entity_vec!![i])
        }
        bfgs()
    }

    private fun bfgs() {
        System.out.println("BFGS:")
        res = 0.0
        val nbatches = 100
        val nepoch = 1000
        val batchsize = fb_h!!.size() / nbatches
        for (epoch in 0 until nepoch) {
            res = 0.0
            for (batch in 0 until nbatches) {
                relation_tmp = relation_vec!!.clone()
                entity_tmp = entity_vec!!.clone()
                for (k in 0 until batchsize) {
                    val i = rand_max(fb_h!!.size())
                    var j = rand_max(entity_num)
                    var pr = 1000.0 * right_num!![fb_r!![i]] / (right_num!![fb_r!![i]] + left_num!![fb_r!![i]])
                    if (method == 0)
                        pr = 500.0
                    if (rand_max(1000) < pr) {
                        while (ok!!.contains(ImmutableTriple(fb_h!![i], fb_r!![i], j)))
                            j = rand_max(entity_num)
                        train_kb(fb_h!![i], fb_l!![i], fb_r!![i], fb_h!![i], j, fb_r!![i])
                    } else {
                        while (ok!!.contains(ImmutableTriple(j, fb_r!![i], fb_l!![i])))
                            j = rand_max(entity_num)
                        train_kb(fb_h!![i], fb_l!![i], fb_r!![i], j, fb_l!![i], fb_r!![i])
                    }
                    norm(relation_tmp!![fb_r!![i]])
                    norm(entity_tmp!![fb_h!![i]])
                    norm(entity_tmp!![fb_l!![i]])
                    norm(entity_tmp!![j])
                }
                relation_vec = relation_tmp
                entity_vec = entity_tmp
            }
            System.out.println("epoch:$epoch $res")
        }
    }

    private fun calc_sum(e1: Int, e2: Int, rel: Int): Double {
        var sum = 0.0
        if (L1_flag)
            for (ii in 0 until n)
                sum += Math.abs(entity_vec!![e2][ii] - entity_vec!![e1][ii] - relation_vec!![rel][ii])
        else
            for (ii in 0 until n)
                sum += Math.pow(entity_vec!![e2][ii] - entity_vec!![e1][ii] - relation_vec!![rel][ii], 2)
        return sum
    }

    private fun gradient(e1_a: Int, e2_a: Int, rel_a: Int, e1_b: Int, e2_b: Int, rel_b: Int) {
        for (ii in 0 until n) {
            var x = 2.0 * (entity_vec!![e2_a][ii] - entity_vec!![e1_a][ii] - relation_vec!![rel_a][ii])
            if (L1_flag)
                if (x > 0)
                    x = 1.0
                else
                    x = -1.0
            relation_tmp!![rel_a][ii] -= -1.0 * rate * x
            entity_tmp!![e1_a][ii] -= -1.0 * rate * x
            entity_tmp!![e2_a][ii] += -1.0 * rate * x
            x = 2.0 * (entity_vec!![e2_b][ii] - entity_vec!![e1_b][ii] - relation_vec!![rel_b][ii])
            if (L1_flag)
                if (x > 0)
                    x = 1.0
                else
                    x = -1.0
            relation_tmp!![rel_b][ii] -= rate * x
            entity_tmp!![e1_b][ii] -= rate * x
            entity_tmp!![e2_b][ii] += rate * x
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
        return Math.random() * x
    }

    private fun add(e1: Int, e2: Int, r: Int) {
        fb_h!!.add(e1)
        fb_r!!.add(r)
        fb_l!!.add(e2)
        val triple = ImmutableTriple(e1, r, e2)
        ok!!.add(triple)
    }

}