#!/bin/bash
cd /root/dongjin/fha
export HF_HOME=/root/dongjin/hf TMPDIR=/root/dongjin/rfbuild/tmp
rm -rf /root/dongjin/rfbuild/rtcheck
timeout 3000 /root/miniconda3/envs/dongjin/bin/python -m forge_fxbex.runtime_checks --package /root/dongjin/rfbuild/pkg1/RF-DETR-Nano-BF16.fxbx --python /root/miniconda3/envs/dongjin/bin/python --data /root/dongjin/rfbuild/rtcheck > /root/dongjin/rfbuild/logs/rtcheck.log 2>&1
echo $? > /root/dongjin/rfbuild/logs/rtcheck.exit
