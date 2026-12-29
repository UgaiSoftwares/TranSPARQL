#!/usr/bin/env bash
set -euo pipefail

if (( $# < 1 || $# > 2 )); then
    echo "Usage: bash experiments/ijckg-2021/run.sh AIFB.n3 [trials]" >&2
    exit 2
fi

dataset="$(realpath "$1")"
trials="${2:-3}"
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd -- "$script_dir/../.." && pwd)"
work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT

cd "$repo"
./gradlew shadowJar
jar="$repo/build/libs/TranSPARQL-all.jar"
javac -proc:none -d "$work" -cp "$jar" "$script_dir/AifbExperiment.java"
for ((trial = 1; trial <= trials; trial++)); do
    for model in TransE TransR ComplEx Hybrid; do
        printf 'trial=%s\n' "$trial"
        OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 java -Xmx2g \
            -Dlogback.configurationFile="$script_dir/logback.xml" \
            -Dorg.bytedeco.javacpp.cachedir="$work/javacpp" \
            -cp "$jar:$work" AifbExperiment "$dataset" "$script_dir/params.properties" "$model"
    done
done
