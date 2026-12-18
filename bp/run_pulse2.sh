#!/bin/bash
cd ~/bpwork
echo === EXP1 pad ===
python3 bp_pulse.py --target pulse --rowdet --pad --out bp_PULSE_PAD.pt
python3 bp_rowdet_e2e.py --rowdet bp_rowdet.pt --sys bp_SYS_RD.pt --dia bp_DIA_RD.pt --pulse bp_PULSE_PAD.pt --pad
echo === EXP2 jitter2 ===
python3 bp_pulse.py --target pulse --rowdet --jitter2 --out bp_PULSE_J2.pt
python3 bp_rowdet_e2e.py --rowdet bp_rowdet.pt --sys bp_SYS_RD.pt --dia bp_DIA_RD.pt --pulse bp_PULSE_J2.pt
echo === EXP3 pad+jitter2 ===
python3 bp_pulse.py --target pulse --rowdet --pad --jitter2 --out bp_PULSE_PADJ2.pt
python3 bp_rowdet_e2e.py --rowdet bp_rowdet.pt --sys bp_SYS_RD.pt --dia bp_DIA_RD.pt --pulse bp_PULSE_PADJ2.pt --pad
echo === EXP4 tta voting on existing PULSE_RD ===
python3 bp_rowdet_e2e.py --rowdet bp_rowdet.pt --sys bp_SYS_RD.pt --dia bp_DIA_RD.pt --pulse bp_PULSE_RD.pt --pulse-tta
echo PULSE2_DONE
