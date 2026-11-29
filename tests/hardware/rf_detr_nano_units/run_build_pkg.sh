#!/bin/bash
cd /root/dongjin/furyno5
export PYTHONPATH=/root/dongjin/furyno5 HF_HOME=/root/dongjin/hf TMPDIR=/root/dongjin/rfbuild/tmp RAYON_NUM_THREADS=12 FP32_PARTS=pos,loc,prop,box
rm -rf /root/dongjin/rfbuild/pkg1
mkdir -p /root/dongjin/rfbuild/pkg1
timeout 5400 /root/miniconda3/envs/dongjin/bin/python /root/dongjin/rfbuild/build_dag_package.py /root/dongjin/rfbuild/pkg1 2026.4.0-bf16-384-dag3-fxbx1 > /root/dongjin/rfbuild/logs/build_pkg.log 2>&1
echo $? > /root/dongjin/rfbuild/logs/build_pkg.exit
