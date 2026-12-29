# TranSPARQL

This repository is the reference implementation of TranSPARQL, the SPARQL extension proposed in [*Fuzzy Search of Knowledge Graph with Link Prediction*](https://dl.acm.org/doi/pdf/10.1145/3502223.3502238) by Takanori Ugai (IJCKG 2021).

The TransE implementation uses knowledge graph embeddings to predict the tail entity given a head entity and a relation.

AIFB reproduction results and instructions are available in [Experiments.md](Experiments.md).

## Usage

```sh
git clone https://github.com/UgaiSoftwares/TranSPARQL.git
cd TranSPARQL
./gradlew run --args='graph.ttl query.csv'
```

`graph.ttl` contains RDF in Turtle format. Each row in `query.csv` contains three fields in the order `head,relation,tail`.

Prefix a prediction variable with `??` and put a confidence threshold in
parentheses. By default, `??TYPE(0.9)` accepts candidates with at least 90%
calibrated confidence. Prediction queries require model-specific coefficients
in the properties file. See [Prediction confidence](#prediction-confidence)
for setup.

Save the following query as `query.csv` to try the repository's sample graph
in distance mode. TransE uses Manhattan distance with `l1Flag=true` and
Euclidean distance with `l1Flag=false`.

```csv
http://ex.com/C,http://ex.com/r2,??TAIL(40.0)
?TAIL,http://ex.com/r3,?D
??D(40.0),http://ex.com/r2,http://ex.com/A
```

The query predicts `TAIL` from `C` and `r2`, follows `r3` from `TAIL` to `D`, and predicts which values of `D` link to `A` via `r2`. The broad threshold is for this example.

```sh
./gradlew run --args='--score-mode distance -r CSV src/test/resources/graph.csv query.csv'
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

The CLI accepts SPARQL SELECT files with a `.rq`, `.sparql`, or `.tsparql`
extension. Save this query as `query.rq` to run the same search against the
sample graph.

```sparql
PREFIX ex: <http://ex.com/>
SELECT ?TAIL ?D WHERE {
  ex:C ex:r2 ??TAIL(40.0) .
  ?TAIL ex:r3 ?D .
  ??D(40.0) ex:r2 ex:A .
}
```

```sh
./gradlew run --args='--score-mode distance -r CSV src/test/resources/graph.csv query.rq'
```

Put each predictor in a simple triple in the outer `WHERE` group, with one
`??variable(threshold)` and two constant terms in that triple. Use ordinary
`?variable` references in the projection and elsewhere in the query. Standard
clauses such as `FILTER` and `ORDER BY` operate on the extended graph.

By default, the CLI scores predictions sequentially and queries a read-only union of
the source graph and predicted triples. Set `searchParallelism` to a value from 2 to 8
in the properties file passed with `-p` to score independent expressions and split
large candidate scans across workers.
Use `-l` to load a saved model when measuring search time separately from training.

See [Server.md](Server.md) for the HTTP query API, per-predicate model selection,
and the interactive query page.

## Prediction confidence

The default `predictionScoreMode=confidence` gives TransE, TransR, and
ComplEx the same threshold meaning. In this mode,
`??TYPE(0.9)` adds candidates whose **estimated probability of being a
correct link is at least 90%**. A confidence of exactly `0.9` passes.
Thresholds must be between `0` and `1`. Existing RDF facts can still match
the query under ordinary SPARQL rules.

The conversion is `confidence = sigmoid(intercept - slope * raw_score)`.
The raw score is the model's prediction distance for TransE or TransR and
the negative logit for ComplEx. Fit a separate intercept and positive
slope for each trained model. Use the same definition of a correct link
and comparable candidate selection when building the validation sets.
For example, for `rdf:type`, restrict the validation candidates to types
if that is the population for which you want to interpret the probabilities.
Unobserved links can include true but missing facts, so use reliable
negative labels and check calibration on independent examples.

To fit coefficients, collect raw scores from held-out labeled examples
using `predictHead0()`, `predictRelation0()`, or `predictTail0()`.
Write a tab-separated file with the header `raw_score<TAB>label`, where
`1` marks a correct link and `0` an incorrect one. Then run, for example,

```sh
python3 scripts/fit-confidence.py TransE transe-validation.tsv
```

Copy the generated `confidence.TransE.intercept` and
`confidence.TransE.slope` settings into the properties file. For TransR
and ComplEx, repeat with their own validation scores and model names.
Pass the file with `-p` in the CLI or use it as the server's `paramsFile`.
The coefficients belong to the trained model and scoring settings used
to collect the validation scores. Keep them alongside the model when
loading saved embeddings. Confidence queries require coefficients for
every model used in the prediction patterns. The bundled settings leave the
coefficients unset so that each deployment can fit them to its own models.
Plain SPARQL queries, training, and raw-score APIs are available before
calibration.

The CLI reports the confidence values, and the server returns them in
`Prediction` with `"PredictionScoreMode": "confidence"`. The query page
shows percentages. When a variable occurs in multiple prediction patterns,
the reported score is the lowest confidence among those patterns. It
summarizes the weakest match without estimating a joint probability.

For existing distance-based CSV and SPARQL queries, set
`predictionScoreMode=distance` or pass `--score-mode distance` to the CLI.
This mode uses the strict `raw_score < threshold` rule. Convert thresholds
from squared Euclidean scoring to Euclidean units by taking the square root.

## TransE training and evaluation

Set `batchSize` in the properties file to choose the number of training triples sampled per update. If omitted, TransE derives the batch size from the training set size and the existing `nbatches` setting. Each batch is sampled independently without replacement within the batch. By default, a negative replaces one endpoint with a different entity. Set `filterTrainingNegatives=true` to also exclude known training triples.

Set `seed` to an integer to reproduce initialization, minibatch selection, and negative sampling for the same ordered inputs, settings, and runtime. Each training run resets the random sequence to that seed.

Saved TransE models include the distance function and known training triples for filtered evaluation. TransE and TransR use FP32 for embedding storage, training, and prediction. The loader accepts only the current FP32 model format. Retrain and save any models previously stored in FP64.

For validation and link prediction evaluation, prepare the model with the full entity and relation vocabulary and only the training triples. Triple lists passed to the Kotlin API use the order `head, tail, relation`.

```kotlin
val model = TransE().prepare(entities, relations, trainingTriples)
model.run(validationTriples, patience = 10)
val metrics = model.evaluate(testTriples, otherKnownTriples = validationTriples)
```

Validation uses raw mean rank and restores the best checkpoint. Here, training stops after 10 epochs without improvement or at `nepoch`, whichever comes first. Evaluation reports mean rank and Hits@10 for head and tail prediction. Ties contribute their average rank and the fraction of tied positions in the top 10. Filtered evaluation excludes other known positives from the training, validation, and test splits. Hits@10 is returned as a fraction.

Both models use up to eight CPU workers for link prediction evaluation, including validation during training. Set `evaluationParallelism` between 1 and 8 in the properties file, or pass `parallelism` to `evaluate()` or the suspending `evaluateParallel()`. A value of 1 selects sequential evaluation. The workers share each relation's projection table and combine results in input order.

The prediction APIs return `Float` scores and accept `Float` thresholds. Mean rank and Hits@10 are also returned as `Float`.

## TransR training and evaluation

Pass `-e TransR` to use TransR. The `n` setting controls entity dimensions, and the optional `relationDimension` setting controls relation dimensions. It defaults to `n`. Training initializes the embeddings with TransE and uses an identity projection along the shared dimensions. When the relation dimension differs, the initial relation vectors are truncated or zero-padded.

TransR shuffles and visits each training triple once per epoch. Set `batchSize` to control the number of triples per TransR update. TransR sums gradients computed from the same parameters and applies them once per batch, including the final partial batch. If `batchSize` is omitted, TransR derives it from the training set size and `nbatches`.

The TransE warm start uses the standard TransE settings with its dimension set to TransR's `n`. Set `transEProperties` to use a separate TransE properties file with the same `n`. To reuse one initialization across experiments, set `transEVectors` to a saved TransE model or call `runFromTransE(pretrained)` from Kotlin. The file paths are relative to the TransR properties file. TransR matches saved vectors by entity and relation name.

TransR passes its encoded training graph directly to its internal TransE warm start. Large TransR vector copies and identity projection allocations use up to eight workers. Set `initializationParallelism=1` to run those steps sequentially. With the same seed and input order, both settings produce the same initial model.

Set `method=0` for uniform endpoint selection or `method=1` to use relation-specific Bernoulli probabilities. TransR uses L1 for training and prediction when `l1Flag=true`, and squared Euclidean distance when `l1Flag=false`. The CLI's `-s` and `-l` options save and restore the FP32 projection matrices along with the embeddings.

After loading a TransR model, call `prepare()` with the training graph before starting a new training run. The entity and relation vocabularies supplied to `prepare()` must each contain unique names.

The same validation and evaluation workflow is available through the Kotlin API.

```kotlin
val model = TransR().prepare(entities, relations, trainingTriples)
model.run(validationTriples, patience = 10)
val metrics = model.evaluate(testTriples, otherKnownTriples = validationTriples)
```

Before scoring a training batch, TransR checks the projection norm of each sampled head and tail under its relation. Validation scores a constrained checkpoint without changing the parameters used for the next epoch. A relation's checkpoint projection is scaled only when at least one projected entity exceeds unit length. During validation and test ranking, projected entities are reused across all queries for the same relation.

## ComplEx training and evaluation

Use `-e ComplEx` to select the FP32 implementation of
[*Complex Embeddings for Simple Link Prediction*](https://proceedings.mlr.press/v48/trouillon16.html).
The implementation follows the Hermitian score and summed minibatch gradients in
the [paper and supplement](https://proceedings.mlr.press/v48/trouillon16-supp.pdf).
Gaussian initialization, sampling with replacement, and uniform head or tail corruption
follow the [authors' implementation](https://github.com/ttrouill/complex).

`n` is the complex rank. Each embedding stores `n` real and `n` imaginary components.
The minibatch AdaGrad settings are `complexLearningRate` (default 0.5),
`complexRegularization` (0.01), and `complexNegatives` (10).
Set `batchSize` or let the model derive it from `nbatches`.
Set `seed` to repeat sampling and initialization.
ComplEx uses up to eight workers for triple encoding, Gaussian vector calculation,
and large training batches. Set `complexParallelism` from 1 to 8 to change the
worker count. Seeded training uses the same random draws and accumulates each
coordinate's gradients in the same order across worker counts.

The Kotlin `logit(head, relation, tail)` API returns the paper's score, with higher
values indicating stronger predictions. The raw prediction APIs use the
negative logit. In distance mode, `??TAIL(0)` keeps positive logits.
`-s` and `-l` save and restore ComplEx models and their known training triples.

```kotlin
val model = ComplEx().prepare(entities, relations, trainingTriples)
model.run(validationTriples, validationInterval = 50, patience = 1)
val metrics = model.evaluate(testTriples, otherKnownTriples = validationTriples)
```

Use the Kotlin triple order `head, tail, relation`. Validation selects the best
filtered MRR checkpoint. For a tie, reciprocal rank uses the average tied rank.
Evaluation reports raw and filtered mean rank, MRR, and Hits@10.

## System requirements

JDK 21 or later is required. The program has been tested on Windows 10 and Linux and is expected to work on macOS.

## Implementation variants

- `master` is a straightforward implementation based on [KB2E's TransE implementation](https://github.com/thunlp/KB2E/blob/master/TransE/Train_TransE.cpp). It uses threads to speed up tasks such as initialization.
- `coroutine` provides FP32 TransE, TransR, and ComplEx. It implements the
  original TransE minibatch training procedure and supports validation-based model
  selection and parallel link-prediction evaluation.
- `fastTransE` uses threading and adopts the [Fast-TransX algorithm](https://github.com/thunlp/Fast-TransX/blob/master/transE/transE.cpp).

### Current `coroutine` benchmark

The benchmark trains TransE on the FB15K training split (483,142 triples)
with `n=50`, `nepoch=100`, `nbatches=100`, `rate=0.001`, `margin=1.0`,
`l1Flag=true`, `method=0`, and `seed=42`. It ran on Linux with
Temurin JDK 21.0.12 and four physical cores of an Intel Xeon w5-3535X.
Each trial launched a fresh JVM with a 1 GiB initial heap and a 2 GiB
maximum heap.

| Trial | CLI wall-clock time | Initialization and training |
| --- | ---: | ---: |
| 1 | 28.297 s | 24.337 s |
| 2 | 27.667 s | 23.988 s |
| 3 | 27.721 s | 23.934 s |
| Median | **27.721 s** | **23.988 s** |

The CLI wall-clock time includes JVM startup, TSV loading, graph preparation,
training, and saving the model. The training column uses the CLI's `End Learning`
timer, which starts after graph preparation and includes vector initialization.
The hardware, implementation, and recorded settings differ from the historical
benchmark below.

Save the settings above to `fb15k.properties`, then run the training-only
CLI. This command uses CPU IDs 0 through 3, which were on separate physical
cores on the benchmark machine.

```sh
./gradlew shadowJar
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  taskset -c 0-3 java -Xms1g -Xmx2g -XX:ActiveProcessorCount=4 \
  -jar build/libs/TranSPARQL-all.jar -e TransE -r TSV \
  -p fb15k.properties -s fb15k-model.bin train.txt
```

### Historical branch benchmark

The historical FB15K benchmark included data loading and used `n=50` and four
CPU threads on a 3.0 GHz Intel Xeon. The `coroutine` row reflects the 2019
implementation.

| Branch | Historical training time |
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
