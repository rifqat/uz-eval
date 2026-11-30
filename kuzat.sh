#!/usr/bin/env bash
# CPU / GPU / xotira / sinov jurnalini jonli kuzatish. Hech narsa o'rnatish va parol shart emas.
# Mac (Apple Silicon) va Linux + NVIDIA (DGX) da ishlaydi.
# Ishga tushirish:  ./kuzat.sh        (har 5 soniyada yangilanadi)
#                   ./kuzat.sh 2      (har 2 soniyada)
# To'xtatish: Ctrl+C
cd "$(dirname "$0")"
INT=${1:-5}

gb() { awk -v b="$1" 'BEGIN { printf "%.1f GB", b / 1024 / 1024 / 1024 }'; }

mac_holat() {
  # top ning 2-namunasi olinadi: 1-namunadagi CPU% yuklanishdan beri o'rtacha bo'lib, noto'g'ri chiqadi.
  # MEM ustuni - jarayonning haqiqiy xotirasi (GPU/MPS xotirasi ham shu yerda; ps ning RSS'i uni ko'rsatmaydi).
  local TOP CPU MEM PROCS IO GPU GMEM SWAP FREE
  TOP=$(top -l 2 -s 1 -n 6 -o mem -stats pid,command,cpu,mem,time | awk '/^Processes:/{s++} s==2')
  CPU=$(echo "$TOP" | grep "CPU usage" | sed 's/CPU usage: //')
  MEM=$(echo "$TOP" | grep "PhysMem" | sed 's/PhysMem: //')
  PROCS=$(echo "$TOP" | sed -n '/^PID/,$p')
  IO=$(ioreg -r -d 1 -w 0 -c IOAccelerator)
  GPU=$(echo "$IO" | grep -o '"Device Utilization %"=[0-9]*' | head -1 | cut -d= -f2)
  GMEM=$(echo "$IO" | grep -o '"In use system memory"=[0-9]*' | head -1 | cut -d= -f2)
  SWAP=$(sysctl -n vm.swapusage | awk '{print $6 " / " $3 " band"}')
  FREE=$(memory_pressure 2>/dev/null | grep -o '[0-9]*%' | tail -1)
  echo "CPU     : $CPU"
  echo "GPU     : ${GPU:-?} % band,  GPU ishlatayotgan xotira: $( [ -n "$GMEM" ] && gb "$GMEM" || echo ?)"
  echo "RAM     : $MEM"
  echo "Swap    : $SWAP"
  echo "Bo'sh xotira (memory_pressure): ${FREE:-?}"
  echo
  echo "--- Eng ko'p xotira olgan jarayonlar"
  echo "$PROCS"
}

linux_holat() {
  local CPU
  # /proc/stat ning ikki o'lchovi orasidagi farq (1 s) - CPU bandligi %
  CPU=$(awk '/^cpu /{print $2+$3+$4+$6+$7+$8, $5}' /proc/stat; sleep 1; awk '/^cpu /{print $2+$3+$4+$6+$7+$8, $5}' /proc/stat)
  CPU=$(echo "$CPU" | awk -v n="$(nproc)" 'NR==1{b1=$1; i1=$2} NR==2{b=$1-b1; i=$2-i1; printf "%.1f%% band (%d yadro)", 100*b/(b+i), n}')
  echo "CPU     : $CPU   load: $(cut -d' ' -f1-3 /proc/loadavg)"
  free -h | awk 'NR==2{print "RAM     : " $3 " band / " $2 " (mavjud " $7 ")"} NR==3{print "Swap    : " $3 " / " $2 " band"}'
  echo
  if command -v nvidia-smi >/dev/null 2>&1; then
    echo "--- GPU'lar (benchmark: muhit.env dagi UZ_GPU=${UZ_GPU:-?})"
    nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw \
      --format=csv,noheader | awk -F', ' '{printf "  GPU%s %-22s %5s band  %9s / %-9s  %s  %s\n", $1, $2, $3, $4, $5, $6"C", $7}'
    echo "--- GPU'dagi hisoblash jarayonlari"
    nvidia-smi --query-compute-apps=gpu_bus_id,pid,process_name,used_memory --format=csv,noheader 2>/dev/null \
      | sed 's/^/  /' | head -12
  fi
  echo
  echo "--- Eng ko'p xotira olgan jarayonlar"
  ps -eo pid,pcpu,rss,etime,comm --sort=-rss | head -7 \
    | awk 'NR==1{printf "%8s %6s %9s %12s  %s\n", "PID", "CPU%", "RAM", "VAQT", "DASTUR"; next}
           {printf "%8s %6s %7.1fGB %12s  %s\n", $1, $2, $3/1024/1024, $4, $5}'
}

[ -f ./muhit.env ] && . ./muhit.env
while true; do
  if [ "$(uname)" = Darwin ]; then OUT=$(mac_holat); else OUT=$(linux_holat); fi
  printf '\033[H\033[2J'   # ekranni tozalash
  echo "=== $(date '+%H:%M:%S')  $(hostname)   (har ${INT} s, chiqish: Ctrl+C)"
  echo
  echo "$OUT"
  echo
  for LOG in loglar/run_B.log loglar/run_A.log; do
    [ -f "$LOG" ] || continue
    echo "--- $LOG (oxirgi qadam va qatorlar)"
    grep "^=== [0-9]" "$LOG" | tail -1
    grep -v "^[[:space:]]*$" "$LOG" | tail -n 3 | cut -c1-150
    echo
  done
  sleep "$INT"
done
