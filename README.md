# TranSPARQL

This repository is the reference implementation of TranSPARQL, the SPARQL extension proposed in [*Fuzzy Search of Knowledge Graph with Link Prediction*](https://dl.acm.org/doi/pdf/10.1145/3502223.3502238) by Takanori Ugai (IJCKG 2021).

The TransE implementation uses knowledge graph embeddings to predict the tail entity given a head entity and a relation.

## Usage

```sh
git clone https://github.com/UgaiSoftwares/TranSPARQL.git
cd TranSPARQL
java -jar build/libs/transe-all.jar graph.ttl query.csv
```

`graph.ttl` contains RDF in Turtle format. Each row in `query.csv` contains three fields in the order `head,relation,tail`.

Prefix each prediction variable with `??` and specify its score in parentheses. Scores are based on Euclidean distance.

```csv
C,r2,??TAIL(-1.1)
?TAIL,r3,?D
??D(-1.1),r2,A
```

This query predicts a tail entity connected to `C` by `r2`. It then follows `r3` from that tail to find `D`, which must also be linked to `A` by `r2`.

Example output from a run with a CSV graph file follows.

```text
java -jar transe-all.jar graph.csv query.csv
SLF4J: Failed to load class "org.slf4j.impl.StaticLoggerBinder".
SLF4J: Defaulting to no-operation (NOP) logger implementation
SLF4J: See http://www.slf4j.org/codes.html#StaticLoggerBinder for further details.
---------------
| TAIL | D    |
===============
| ex:B | ex:D |
---------------
Score of TAIL = {D=0.774406373500824, B=0.06217465549707413, C=-0.016086755320429802, A=-0.39560461044311523}
Score of D = {A=0.6479932069778442, C=0.35318630933761597, B=-0.15827222168445587, D=-0.6884335279464722}
```

To list the available command-line options, run the following command.

```sh
java -jar build/libs/transe-all.jar -h
```

## System requirements

JDK 17 or later is required. The program has been tested on Windows 10 and Linux and is expected to work on macOS.

## Implementation variants

- `master` is a straightforward implementation based on [KB2E's TransE implementation](https://github.com/thunlp/KB2E/blob/master/TransE/Train_TransE.cpp). It uses threads to speed up tasks such as initialization.
- `coroutine` uses the same algorithm as `master` and improves performance through threading and a faster random number generator.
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
