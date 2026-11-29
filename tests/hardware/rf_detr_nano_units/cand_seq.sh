#!/bin/bash
# one backbone candidate at a time (parallel runs overloaded the container twice)
cd /root/dongjin/rfbuild
./run_cand.sh c1 A "" qkv_fusion
./run_cand.sh c2 A layer_norm ""
./run_cand.sh c3 A sdpa ""
./run_cand.sh c4 A layer_norm,sdpa ""
