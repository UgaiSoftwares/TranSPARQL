package com.fujitsu.labs.transe

/**
 * Stores a predicted triple (head, relation, tail) along with additional metadata and a score.
 *
 * @property head The subject entity of the triple.
 * @property relation The relationship or predicate connecting the head and tail entities.
 * @property tail The object entity of the triple.
 * @property valName The name associated with the value or variable in the prediction context.
 * @property varLocation The location or identifier for the variable within the prediction context.
 * @property score The confidence score or probability assigned to this predicted triple.
 */
data class Exp(
    /**
     * The subject entity of the predicted triple.
     */
    val head: String,
    /**
     * The relationship or predicate connecting the head and tail entities.
     */
    val relation: String,
    /**
     * The object entity of the predicted triple.
     */
    val tail: String,
    /**
     * The name associated with the value or variable in the prediction context.
     */
    val valName: String,
    /**
     * The location or identifier for the variable within the prediction context.
     */
    val varLocation: String,
    /**
     * The confidence score or probability assigned to this predicted triple.
     */
    val score: Double,
)
