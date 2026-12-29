# TranSPARQL reproduction experiments

We reran the AIFB query from Section 5 of Takanori Ugai’s *Fuzzy Search of
Knowledge Graph with Link Prediction* (IJCKG 2021) using TranSPARQL at commit
`8e93582`. The measurements cover in-process query execution. The paper reports
API processing times, which have a different measurement boundary. The hybrid
run used a fully connected classifier on TransE embeddings. The GCN mentioned
in Section 5 remains unreproduced. [IJCKG 2021 paper](https://doi.org/10.1145/3502223.3502238)

## Dataset and query

The public AIFB N3 file contained 29,226 distinct triples, 8,284 entities, and
47 relations when loaded with Jena. Its MD5 checksum was
`42d74f5a23629a09de0f7e75845ee425`. We assigned blank-node identifiers in file
order and sorted entities, relations, and triples before training.
[Public AIFB dataset](https://figshare.com/articles/dataset/AIFB_DataSet/745364)

The paper uses `ex:0` as the query subject. Its source IRI is unspecified, so we
used the first person listed in the public `trainingSet.tsv`. We used the full
public RDF graph for embedding training. The query predicts `rdf:type` with a
strict score threshold of 0.5. [Public AIFB split](https://data.dws.informatik.uni-mannheim.de/rmlod/LOD_ML_Datasets/data/datasets/RDF_Datasets/AIFB/)

```sparql
SELECT ?TYPE WHERE {
  <http://www.aifb.uni-karlsruhe.de/Personen/viewPersonOWL/id1909instance>
    a ??TYPE(0.5) .
}
```

The exact-query baseline replaces `??TYPE(0.5)` with `?TYPE` and returns the
single recorded type `http://swrc.ontoware.org/ontology#Person`.

## Training and timing

- We used 32 dimensions, 20 epochs, `nbatches=100`, and seed 42. TransE and
  TransR used L1 distance, and TransR was initialized with TransE trained under
  the same settings. TransR’s training shuffle and negative sampling use
  independent random sources, so its minimum prediction score varied across
  runs. ComplEx used complex rank 32 and two negatives per positive example.
  Its retrieval cost is the negative logit.
- The hybrid used TransE vectors as input to a classifier with one 32-unit
  ReLU hidden layer and multilabel binary cross-entropy. We trained it for 10
  epochs on 2,828 subjects and 27 RDF types, excluding the query subject from
  classifier training. The architecture and weights of the original hybrid
  could not be recovered from the paper.
- Measurements ran on Linux with an Intel Xeon w5-3535X and Temurin JDK
  21.0.12.1. The JVM heap limit was 2 GiB. Query execution was sequential, and
  OpenMP and OpenBLAS each used one thread.
- Each method ran in three fresh JVMs. The first query included candidate
  scoring, RDF graph copying and merging, SPARQL execution, and reading all
  result rows. Cached queries reused candidate scores and repeated the
  threshold check, graph copy and merge, and SPARQL execution. The exact
  baseline queried the original RDF graph. Graph loading, model training,
  HTTP, and JSON serialization were outside the timed region.
- For cached and exact queries, each JVM ran 20 warm-up queries and 50 timed
  queries. The tables report the median across the three JVMs, using the median
  of the 50 queries for each cached or exact measurement.

## Table 2. TransE, TransR, and ComplEx

| Method | Query condition | Paper (ms) | Measured (ms) |
| --- | --- | ---: | ---: |
| TransE | First query | 251 | 576.718 |
| TransE | Cached candidate scores | 22 | 13.900 |
| TransR | First query | 260 | 678.555 |
| TransR | Cached candidate scores | 22 | 14.001 |
| ComplEx | First query | 309 | 111.518 |
| ComplEx | Cached candidate scores | 22 | 14.347 |
| SPARQL | Exact query | 15 | 0.270 |

The exact-query figure is the median of the nine per-JVM medians across the
three models. No TransE or TransR candidates passed the threshold. ComplEx
returned 42 candidates, including graph entities outside the RDF type
vocabulary. The experiment measured retrieval time and result counts.

## Table 3. Hybrid experiment

| Query condition | Paper (ms) | Measured (ms) |
| --- | ---: | ---: |
| First query | 543 | 94.633 |
| Cached candidate scores | 20 | 13.996 |
| Exact query | 15 | 0.298 |

The hybrid harness applies the paper’s `(sigmoid(f) + 1) / 2` formula to the
positive-label loss. That loss is nonnegative, so the resulting score is at
least 0.75. The strict `< 0.5` cutoff therefore admitted no candidates, and
the query returned the recorded `Person` type. The measured times describe
this fully connected classifier and query path.

## Rerun the experiments

From the repository root, download the public AIFB file and run the harness.
The second argument selects the number of trials.

```sh
curl -fL https://ndownloader.figshare.com/files/1118822 -o /tmp/aifb-fixed_complete.n3
bash experiments/ijckg-2021/run.sh /tmp/aifb-fixed_complete.n3 3
```

See the [per-trial measurements](experiments/ijckg-2021/measurements.tsv),
[training settings](experiments/ijckg-2021/params.properties), and
[benchmark source](experiments/ijckg-2021/AifbExperiment.java).
