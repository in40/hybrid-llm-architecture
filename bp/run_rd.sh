#!/bin/bash
cd ~/bpwork
echo === bands on row-det crops (jitter aug) ===
python3 bp_pulse.py --target sys --rowdet --out bp_SYS_RD.pt
python3 bp_pulse.py --target dia --rowdet --out bp_DIA_RD.pt
python3 bp_pulse.py --target pulse --rowdet --out bp_PULSE_RD.pt
echo === e2e on row-det holdout ===
python3 bp_rowdet_e2e.py --sys bp_SYS_RD.pt --dia bp_DIA_RD.pt --pulse bp_PULSE_RD.pt --pulse-row
echo RD_DONE
