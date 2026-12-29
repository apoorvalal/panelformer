#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
mkdir -p work/warm-baselines
g++ -std=c++17 -shared -fPIC -march=native -O3 -ffp-contract=fast -fno-math-errno -fassociative-math -fno-signed-zeros -fno-trapping-math warm_mc.cpp -Wl,-l:libopenblas.so.0 -o work/warm-baselines/mc.so.new
mv work/warm-baselines/mc.so.new work/warm-baselines/mc.so
