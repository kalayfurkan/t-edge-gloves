#!/bin/sh
# Repeats everything: split, development experiments, the test, the final model.
# usage: sh run_all.sh /path/to/send_to_Fable        (about 20 minutes; step 2 is the slow one)
set -e
DATA="${1:-../send_to_Fable}"
cd "$(dirname "$0")"
mkdir -p out
python3 01_make_split.py "$DATA"
python3 02_dev_experiments.py "$DATA"          # add "C" to run only the short refinement stage
python3 02b_robustness.py "$DATA"
python3 03_final_test.py "$DATA"
python3 04_train_final.py "$DATA"
