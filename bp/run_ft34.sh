#!/bin/bash
cd ~/bpwork
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "=== FT3 full ==="; python3 bp_finetune.py --steps 6000 --lr 2e-4 --out bp_FT3.pt 2>&1 | tail -3
echo "=== DIA3 band ==="; python3 bp_pulse.py --target dia --band 0.30,0.70 --out bp_DIA3.pt 2>&1 | tail -2
echo "=== PULSE3 band ==="; python3 bp_pulse.py --target pulse --band 0.60,0.98 --out bp_PULSE3.pt 2>&1 | tail -2
sed "s/bp_FT2.pt/bp_FT3.pt/; s/bp_DIA.pt/bp_DIA3.pt/; s/bp_PULSE.pt/bp_PULSE3.pt/" bp_tta.py > bp_tta3.py
echo "=== TTA3 combined ==="; python3 bp_tta3.py 2>&1 | tail -2
echo ALL3_DONE
#!/bin/bash
cd ~/bpwork
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "=== FT3 full (retry) ==="; python3 bp_finetune.py --steps 6000 --lr 2e-4 --out bp_FT3.pt 2>&1 | tail -3
echo "=== TTA3 combined ==="; python3 bp_tta3.py 2>&1 | tail -2
docker start vllm-qwen35-4b-32k
echo FT4_DONE
