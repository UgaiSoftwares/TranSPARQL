# TransE

グラフの埋め込みを利用したグラフ予測プログラム(headとrelationからtailを予測する)

利用方法

     git clone http://gitlab.forum.ac2.flab.fujitsu.co.jp/publicsoftware/transe.git
     cd transe
     java -jar build/libs/transe-all.jar graph.csv exp.csv

graph.csvは

     head,relation,tail

の列

exp.csvは

     head,relation,score

の1行。scoreは、0から１までの間の値。scoreが指定された値より小さいノードがスコアとともに出力される。scoreが省略された場合は、すべてのノードをスコア順で出力する

実行例

    java -jar transe-all.jar graph.csv exp.csv | less | cat
    SLF4J: Failed to load class "org.slf4j.impl.StaticLoggerBinder".
    SLF4J: Defaulting to no-operation (NOP) logger implementation
    SLF4J: See http://www.slf4j.org/codes.html#StaticLoggerBinder for further details.
    {B=0.5301074046047268, C=0.8997991546433991, A=0.9430130984284394}

scoreは距離の誤差を正規化したものなので小さいほど、順位が上になる

動作環境：Windows10とLinuxで確認済み (JDK8) MacOSでも動くはず