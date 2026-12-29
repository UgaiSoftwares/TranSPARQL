# TranSPARQL の AIFB 実験

Takanori Ugai, *Fuzzy Search of Knowledge Graph with Link Prediction*, IJCKG
2021, §5 の Table 2 と Table 3 に対応する再実験。実装は TranSPARQL
のコミット `8e93582`。論文の API 時間に対し、今回の値は同一 JVM 内の
処理時間で、HTTP と JSON 直列化は計測範囲外。 [論文](https://doi.org/10.1145/3502223.3502238)

## データとクエリ

AIFB の公開 N3 を Jena で読み込んだ。29,226 トリプル、8,284 エンティティ、
47 関係。公開ファイルの MD5 は `42d74f5a23629a09de0f7e75845ee425`。
空白ノード ID をファイル内の出現順に割り当て、エンティティ名・関係名と
三つ組を整列してから学習した。
[公開 AIFB](https://figshare.com/articles/dataset/AIFB_DataSet/745364)

論文のクエリは `ex:0` の `rdf:type` を閾値0.5で予測する。
`ex:0` に対応する元の IRI は本文から特定できないため、公開
`trainingSet.tsv` の先頭の人物を使った。`label_affiliation` は
対象人物を特定するためにのみ使用し、検索対象は `rdf:type` とした。
埋め込みの入力には公開 RDF 全体を使用した。
[AIFB の公開分割](https://data.dws.informatik.uni-mannheim.de/rmlod/LOD_ML_Datasets/data/datasets/RDF_Datasets/AIFB/)

```sparql
SELECT ?TYPE WHERE {
  <http://www.aifb.uni-karlsruhe.de/Personen/viewPersonOWL/id1909instance>
    a ??TYPE(0.5) .
}
```

予測なしの照会では同じ位置に `?TYPE` を使用した。元グラフには
`http://swrc.ontoware.org/ontology#Person` が1件あった。

## 学習と計測条件

- Linux、Intel Xeon w5-3535X、Temurin JDK 21.0.12.1、JVM ヒープ上限2 GiB、
  OpenMP/OpenBLAS 各1スレッド。検索は1並列。
- 埋め込みは32次元、20エポック、seed 42、`nbatches=100`。
  TransE と TransR は L1、TransR の初期化には同条件の TransE を使用。
  ComplEx は複素ランク32、負例2件、検索コストは負の logit。
  学習条件は今回選定した値。TransR の学習時シャッフルと負例抽出は
  現行実装で seed に連動しておらず、3試行間で最小スコアが変動した。
- 方式ごとに新しい JVM で3回実行。グラフ読み込みと学習は計測範囲外。
  初回は候補の採点・RDF グラフの複製と結合・SPARQL の全行取得を計測。
  キャッシュありでは候補スコアを再利用し、閾値判定から全行取得までを計測。
  予測なしでは元グラフに対する SPARQL の実行を計測。
  キャッシュありと予測なしは各 JVM で20回のウォームアップ後、50回の中央値を取得。
  その後、3 JVM の中央値を集計。
- ハイブリッドは §4.3 の全結合層の記述に従って補った実装。
  TransE のベクトルを入力とし、ReLU 隠れ層32ユニットと多ラベル交差エントロピーを使用。
  対象人物を分類器の学習対象から除き、2,828主語・27種類の `rdf:type` で
  10エポック学習した。論文のモデル構成や学習済み重みは本文から特定できない。
  §5.2 記載の `(sigmoid(f)+1)/2` を候補の正例損失に適用すると、有限の値は
  常に0.5以上となる。この条件の厳密な `< 0.5` 判定では追加候補が0件になる。

## Table 2 相当

時間の単位は ms。元論文の値は Table 2 より。

| 方式 | 条件 | 論文 | 今回 |
| --- | --- | ---: | ---: |
| TransE | 初回 | 251 | 576.718 |
| TransE | キャッシュあり | 22 | 13.900 |
| TransR | 初回 | 260 | 678.555 |
| TransR | キャッシュあり | 22 | 14.001 |
| ComplEx | 初回 | 309 | 111.518 |
| ComplEx | キャッシュあり | 22 | 14.347 |
| SPARQL | 予測なし | 15 | 0.270 |

予測なしの値は3方式×3試行の中央値。閾値を通過した候補は TransE と
TransR で0件、ComplEx で42件。ComplEx は全エンティティを採点するため、
通過候補には型以外の語も含まれた。

## Table 3 相当

| 条件 | 論文 (ms) | 今回 (ms) |
| --- | ---: | ---: |
| 初回 | 543 | 94.633 |
| キャッシュあり | 20 | 13.996 |
| 予測なし | 15 | 0.298 |

追加候補は0件で、元グラフの `Person` が返った。各試行の時間と結果数は
[measurements.tsv](measurements.tsv) に収録。

## 実行

リポジトリのルートで実行する。第2引数で試行回数を変更できる。

```sh
curl -fL https://ndownloader.figshare.com/files/1118822 -o /tmp/aifb-fixed_complete.n3
bash experiments/ijckg-2021/run.sh /tmp/aifb-fixed_complete.n3 3
```
