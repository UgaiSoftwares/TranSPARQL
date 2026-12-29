#!/usr/bin/env python3
"""Fit a monotonic logistic calibration from held-out raw costs and binary labels."""

import argparse
import csv
import math
import statistics


def sigmoid(value):
    tail = math.exp(-abs(value))
    return 1 / (1 + tail) if value >= 0 else tail / (1 + tail)


def fit(scores, labels):
    if set(labels) != {0, 1}:
        raise ValueError("The validation set needs both positive and negative labels.")
    center = statistics.fmean(scores)
    scale = statistics.pstdev(scores)
    if scale == 0:
        raise ValueError("The raw costs must vary.")
    # Lower costs should support positive labels. Standardization keeps the fit well-conditioned.
    samples = [((center - cost) / scale, label) for cost, label in zip(scores, labels)]
    positives = sum(labels)
    intercept = math.log(positives / (len(labels) - positives))
    slope = 0.0
    ridge = 0.001

    def loss(bias, weight):
        terms = []
        for value, label in samples:
            margin = (1 - 2 * label) * (bias + weight * value)
            terms.append(max(0.0, margin) + math.log1p(math.exp(-abs(margin))))
        return statistics.fmean(terms) + 0.5 * ridge * weight ** 2

    count = len(samples)
    for _ in range(80):
        g0, g1, h00, h01, h11 = 0.0, ridge * slope, 0.0, 0.0, ridge
        for value, label in samples:
            probability = sigmoid(intercept + slope * value)
            error = (probability - label) / count
            curvature = probability * (1 - probability) / count
            g0 += error
            g1 += error * value
            h00 += curvature
            h01 += curvature * value
            h11 += curvature * value * value
        determinant = h00 * h11 - h01 * h01
        step0 = (h11 * g0 - h01 * g1) / determinant
        step1 = (h00 * g1 - h01 * g0) / determinant
        if max(abs(step0), abs(step1)) < 1e-8:
            break
        previous_loss = loss(intercept, slope)
        fraction = 1.0
        while fraction > 1e-8:
            new_intercept = intercept - fraction * step0
            new_slope = slope - fraction * step1
            if loss(new_intercept, new_slope) <= previous_loss:
                intercept, slope = new_intercept, new_slope
                break
            fraction *= 0.5
        else:
            break

    if slope <= 0:
        raise ValueError("The validation costs do not support higher confidence for lower costs.")
    return intercept + slope * center / scale, slope / scale


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("TransE", "TransR", "ComplEx"))
    parser.add_argument("validation", help="TSV file with raw_score and label columns")
    args = parser.parse_args()
    try:
        with open(args.validation, encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        scores = [float(row["raw_score"]) for row in rows]
        labels = [int(row["label"]) for row in rows]
        if not all(math.isfinite(score) for score in scores):
            raise ValueError("Raw costs must be finite.")
        intercept, slope = fit(scores, labels)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(f"confidence.{args.model}.intercept={intercept:.9g}")
    print(f"confidence.{args.model}.slope={slope:.9g}")


if __name__ == "__main__":
    main()
