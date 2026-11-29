#!/bin/bash
# usage: run_cand.sh TAG GROUP OFFICIAL REWRITES  (one fresh process, own log)
cd /root/dongjin/furyno5
export PYTHONPATH=/root/dongjin/furyno5 HF_HOME=/root/dongjin/hf TMPDIR=/root/dongjin/rfbuild/tmp RAYON_NUM_THREADS=24 OFFICIAL=$3 REWRITES=$4
timeout 3300 /root/miniconda3/envs/dongjin/bin/python /root/dongjin/rfbuild/compile_stage.py $2 > /root/dongjin/rfbuild/logs/cand_$1.log 2>&1
echo $? > /root/dongjin/rfbuild/logs/cand_$1.exit
