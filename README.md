# TransE

グラフの埋め込みを利用したグラフ予測プログラム(headとrelationからtailを予測する)

利用方法

     git clone http://gitlab.forum.ac2.flab.fujitsu.co.jp/publicsoftware/transe.git
     cd transe
     java -jar build/libs/transe-all.jar graph.ttl query.csv

graph.ttlは, TURTLEで書かれたRDF

query.csvは

     head,relation,tail

の列。予測する変数は ??で始め、（）でスコアをつける。例えば

    http://ex.com/C,http://ex.com/r2,??TAIL(-1.1)
    ?TAIL,http://ex.com/r3,?D
    ??D(-1.1),http://ex.com/r2,http://ex.com/A

でC,r2につながるテールを予測し、さらにそこからr3を通して, r2,AにつながるDを予測する. 予測する変数は必ず()でスコアをつける。スコアはコサイン距離なので -1.0から1.0の範囲で指定する。45度で0.7くらい。

    java -jar transe-all.jar sample0.rdf query.csv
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



動作環境：Windows10とLinuxで確認済み (JDK8) MacOSでも動くはず
