# TransE

グラフの埋め込みを利用したグラフ予測プログラム(headとrelationからtailを予測する)

利用方法

     git clone http://gitlab.forum.ac2.flab.fujitsu.co.jp/publicsoftware/transe.git
     cd transe
     java -jar build/libs/transe-all.jar graph.csv query.csv

graph.csvは

     head,relation,tail

の列

exp.csvは

     head,relation,tail

の1行。head,relation,tailのどれか一つを予測する変数にする。変数は ??で始め、（）でスコアをつける。例えば

    A,r2,??TAIL(0.7)
    
でA,r2につながるテールを予測する. 変数は必ず()でスコアをつける。スコアはコサイン距離なので -1.0から1.0の範囲で指定する。45度で0.7くらい。

    java -jar transe-all.jar graph.csv query.csv
    SLF4J: Failed to load class "org.slf4j.impl.StaticLoggerBinder".
    SLF4J: Defaulting to no-operation (NOP) logger implementation
    SLF4J: See http://www.slf4j.org/codes.html#StaticLoggerBinder for further details.
    {B=0.5301074046047268, C=0.8997991546433991, A=0.9430130984284394}
    ---------------
    | TAIL | D    |
    ===============
    | ex:B | ex:D |
    ---------------
    Score of TAIL = {D=0.774406373500824, B=0.06217465549707413, C=-0.016086755320429802, A=-0.39560461044311523}
    Score of D = {A=0.6479932069778442, C=0.35318630933761597, B=-0.15827222168445587, D=-0.6884335279464722}



動作環境：Windows10とLinuxで確認済み (JDK8) MacOSでも動くはず
