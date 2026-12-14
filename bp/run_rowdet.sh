#!/bin/bash
# Ночная очередь row-detector (crawler GPU). v3 само-содержательная разметка.
cd ~/bpwork
echo "=== row-detector train (GPU) ==="
python3 bp_rowdet_train.py --epochs 40 --device cuda 2>&1 | tail -12
echo "=== row-detector eval (holdout) ==="
python3 bp_rowdet_eval.py 2>&1 | tail -4
echo ROWDET_DONE
