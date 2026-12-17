#!/bin/bash
cd ~/bpwork
echo === row-det 4ch: rows + pulse-window ===
python3 bp_rowdet_train.py --epochs 40 --device cuda --out bp_rowdet4.pt
echo === e2e: RD sys/dia + PULSE_F on predicted window ===
python3 bp_rowdet_e2e.py --sys bp_SYS_RD.pt --dia bp_DIA_RD.pt --pulse bp_PULSE_F.pt --pulse-window
echo WIN_DONE
