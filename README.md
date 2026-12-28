# TranSPARQL

This repository is the reference implementation of TranSPARQL, the SPARQL extension proposed in [*Fuzzy Search of Knowledge Graph with Link Prediction*](https://dl.acm.org/doi/pdf/10.1145/3502223.3502238) by Takanori Ugai (IJCKG 2021).

The TransE implementation uses knowledge graph embeddings to predict the tail entity given a head entity and a relation.

## Usage

```sh
git clone https://github.com/UgaiSoftwares/TranSPARQL.git
cd TranSPARQL
./gradlew run --args='graph.ttl query.csv'
```

`graph.ttl` contains RDF in Turtle format. Each row in `query.csv` contains three fields in the order `head,relation,tail`.

Prefix a prediction variable with `??` and put a positive distance threshold in parentheses. TransE uses Manhattan distance when `l1Flag=true` (the default) and Euclidean distance when `l1Flag=false`. A candidate qualifies when its distance is strictly below the threshold. Convert thresholds from the previous squared Euclidean scoring to Euclidean units by taking their square root.

Save the following query as `query.csv` to try it with the repository's sample CSV graph.

```csv
http://ex.com/C,http://ex.com/r2,??TAIL(40.0)
?TAIL,http://ex.com/r3,?D
??D(40.0),http://ex.com/r2,http://ex.com/A
```

The query predicts `TAIL` from `C` and `r2`, follows `r3` from `TAIL` to `D`, and predicts which values of `D` link to `A` via `r2`. The broad threshold is for this example.

```sh
./gradlew run --args='-r CSV src/test/resources/graph.csv query.csv'
```

In one run, the result table contained these bindings. Distances and row order can vary between runs.

| TAIL | D |
| --- | --- |
| `http://aaa.com/B` | `http://aaa.com/D` |
| `http://ex.com/B` | `http://ex.com/D` |

To list the available command-line options, run the following command.

```sh
./gradlew run --args='-h'
```

## TransE training and evaluation

Set `batchSize` in the properties file to choose the number of training triples sampled per update. If omitted, TransE derives the batch size from the training set size and the existing `nbatches` setting. Each batch is sampled independently without replacement within the batch. By default, a negative replaces one endpoint with a different entity. Set `filterTrainingNegatives=true` to also exclude known training triples.

For validation and link prediction evaluation, prepare the model with the full entity and relation vocabulary and only the training triples. Triple lists passed to the Kotlin API use the order `head, tail, relation`.

```kotlin
val model = TransE().prepare(entities, relations, trainingTriples)
model.run(validationTriples, patience = 10)
val metrics = model.evaluate(testTriples, otherKnownTriples = validationTriples)
```

Validation uses raw mean rank and restores the best checkpoint. Here, training stops after 10 epochs without improvement or at `nepoch`, whichever comes first. Evaluation reports mean rank and Hits@10 for head and tail prediction, with average ranks for ties. Filtered evaluation excludes other known positives from the training, validation, and test splits. Hits@10 is returned as a fraction.

## TransR training and evaluation

Pass `-e TransR` to use TransR. The `n` setting controls entity dimensions, and the optional `relationDimension` setting controls relation dimensions. It defaults to `n`. Training initializes the embeddings with TransE and uses an identity projection along the shared dimensions. When the relation dimension differs, the initial relation vectors are truncated or zero-padded.

TransR shuffles and visits each training triple once per epoch. Set `batchSize` to control the number of triples per update in both TransR and its TransE warm start. TransR sums the gradients computed from the same parameters and applies them once per batch, including the final partial batch. If `batchSize` is omitted, TransR derives it from the training set size and `nbatches`.

Set `method=0` for uniform endpoint selection or `method=1` to use relation-specific Bernoulli probabilities. TransR uses L1 for training and prediction when `l1Flag=true`, and squared Euclidean distance when `l1Flag=false`. The CLI's `-s` and `-l` options save and restore the projection matrices along with the embeddings. TransR files saved by older versions need to be regenerated because they lack the matrices.

The same validation and evaluation workflow is available through the Kotlin API.

```kotlin
val model = TransR().prepare(entities, relations, trainingTriples)
model.run(validationTriples, patience = 10)
val metrics = model.evaluate(testTriples, otherKnownTriples = validationTriples)
```

Validation scores a constrained checkpoint without changing the parameters used for the next epoch. A relation's checkpoint projection is scaled only when at least one projected entity exceeds unit length.

## System requirements

JDK 21 or later is required. The program has been tested on Windows 10 and Linux and is expected to work on macOS.

## Implementation variants

- `master` is a straightforward implementation based on [KB2E's TransE implementation](https://github.com/thunlp/KB2E/blob/master/TransE/Train_TransE.cpp). It uses threads to speed up tasks such as initialization.
- `coroutine` implements the original TransE minibatch training procedure and supports validation-based model selection.
- `fastTransE` uses threading and adopts the [Fast-TransX algorithm](https://github.com/thunlp/Fast-TransX/blob/master/transE/transE.cpp).

In a local FB15K benchmark, `fastTransE` was about three times as fast as `master`. The timings include data loading and were measured with `n=50` and four CPU threads on a 3.0 GHz Intel Xeon.

| Branch | Training time |
| --- | ---: |
| `master` | 202 seconds |
| `coroutine` | 148 seconds |
| `fastTransE` | 63 seconds |

[Fast-TransX](https://github.com/thunlp/Fast-TransX) reports a two-order-of-magnitude speedup. The scope of its timing measurement is unclear.

## Citation

```bibtex
@inproceedings{ugai2021fuzzy,
  author    = {Ugai, Takanori},
  title     = {Fuzzy Search of Knowledge Graph with Link Prediction},
  booktitle = {Proceedings of the 10th International Joint Conference on Knowledge Graphs},
  series    = {IJCKG '21},
  year      = {2021},
  pages     = {121--125},
  publisher = {Association for Computing Machinery},
  doi       = {10.1145/3502223.3502238},
  url       = {https://doi.org/10.1145/3502223.3502238}
}
```
