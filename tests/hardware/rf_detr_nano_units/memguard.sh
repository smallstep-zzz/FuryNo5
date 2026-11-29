#!/bin/bash
# stop the compile (never the container) when cgroup memory passes memory.max - 5 GiB
MAX=$(cat /sys/fs/cgroup/memory.max); LIMIT=$((MAX - 5*1024*1024*1024))
echo "memguard: max=$MAX limit=$LIMIT" >> /root/dongjin/rfbuild/logs/memguard.log
while true; do
  CUR=$(cat /sys/fs/cgroup/memory.current)
  if [ "$CUR" -gt "$LIMIT" ]; then
    echo "$(date +%T) memory $CUR > $LIMIT: stopping compile_stage" >> /root/dongjin/rfbuild/logs/memguard.log
    for p in $(pgrep -f "compile_stage.py"); do kill $p; done
  fi
  sleep 2
done
