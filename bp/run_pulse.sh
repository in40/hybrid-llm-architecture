#!/bin/bash
cd ~/bpwork
echo === pulse band on stretched row-det crop x2 ===
python3 bp_pulse.py --target pulse --rowdet --rowstretch 2.0 --out bp_PULSE_RD2.pt
echo === e2e: RD sys/dia + RD2 pulse stretched ===
python3 bp_rowdet_e2e.py --sys bp_SYS_RD.pt --dia bp_DIA_RD.pt --pulse bp_PULSE_RD2.pt --pulse-row --pulse-stretch 2.0
echo PULSEBET_DONE
