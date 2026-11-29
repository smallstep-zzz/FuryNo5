#!/bin/bash
# Stop only my own compiles when their resident memory passes 130 GiB (user limit), or the container
# nears its hard limit (memory.max - 5 GiB) because of anyone. Never touches other users processes.
MINE=$((130*1024*1024))                      # KiB
MAX=$(cat /sys/fs/cgroup/memory.max); HARD=$((MAX - 5*1024*1024*1024))
echo "$(date +%T) memguard: mine<=${MINE}KiB container<=${HARD}B" >> /root/dongjin/rfbuild/logs/memguard.log
while true; do
  PIDS=$(pgrep -f "/root/dongjin/(rfbuild|furyno5)/.*\.py")
  RSS=0; for p in $PIDS; do r=$(awk "/^VmRSS/{print \$2}" /proc/$p/status 2>/dev/null); RSS=$((RSS + ${r:-0})); done
  CUR=$(cat /sys/fs/cgroup/memory.current)
  if [ "$RSS" -gt "$MINE" ] || [ "$CUR" -gt "$HARD" ]; then
    echo "$(date +%T) stop: mine=${RSS}KiB container=${CUR}B" >> /root/dongjin/rfbuild/logs/memguard.log
    for p in $PIDS; do kill $p; done
  fi
  sleep 2
done
