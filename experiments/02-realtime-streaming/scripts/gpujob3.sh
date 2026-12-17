#!/usr/bin/env bash
# gpujob3.sh NAME "GPU LIST" CMD...   (28 Nov; a NEW file: gpujob2.sh stays unchanged while launchers run it)
# gpujob2's rules, plus a disk recheck AFTER the GPU locks are taken (review 28 Nov: gpujob2 checked the disk only when
# a job was queued; nine eval jobs queued before a disk drop then started at 4-14 GB free). If free space on the
# storage volume is below DISK_MIN GB once the locks are held, the locks are released, the wait is logged, and the
# whole acquisition starts again.
# GPU sharing :
#   - a fully empty GPU (no compute process, < 2 GB in use): any job, util up to 0.95
#   - other users' processes on the GPU totalling <= 8 GB: only a single-GPU job that declares SHARE_OK=1, and it runs
#     with GPU_MEM_CAP=0.6 exported (the job must use ${GPU_MEM_CAP:-<its value>}); their memory stays >= 30 GB free
#   - other users over 8 GB: never
#   - TP=2, FSDP (NGPU > 1) and anything at util > 0.6: fully empty GPUs only
#   - never touch other users' processes
# Locks in $RTSTREAM_TRANSPORT/gpu_N (my own temp dirs; releases logged); disk >= DISK_MIN; markers/NAME.DONE|FAILED; run
# record. Overridable for tests: GJ_STORAGE (run record / markers root), GJ_LOCKS, GJ_VOLUME (df target), DISK_MIN,
# GJ_WAIT_S (disk wait), GJ_POLL_S (GPU poll).
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
NAME=$1; LIST=$2; shift 2
S=${GJ_STORAGE:-$RTSTREAM_ROOT}; R=$S/runs/rt_p3/run_record_p3.md; M=$S/runs/p2v2_gpu/markers
L=${GJ_LOCKS:-$RTSTREAM_TRANSPORT}; V=${GJ_VOLUME:-$S}; DMIN=${DISK_MIN:-30}; WAIT=${GJ_WAIT_S:-600}; POLL=${GJ_POLL_S:-30}
mkdir -p "$M" "$(dirname "$R")"
mkdir -p -m 700 "$L"
free_gb() { df -BG --output=avail $V | tail -1 | tr -dc 0-9; }
wait_disk() { while [ "$(free_gb)" -lt $DMIN ]; do
  echo "- $(date -u +%FT%TZ): $NAME WAITING: disk below $DMIN GB ($(free_gb) GB)" >> $R; sleep $WAIT; done; }
N=${NGPU:-1}
others() {   # MiB used on GPU $1 by processes that are not mine
  local uuid; uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $1)
  local tot=0 n=0
  while IFS=', ' read -r pid mem; do
    [ -z "$pid" ] && continue
    [ "$(ps -o user= -p $pid 2>/dev/null | tr -d ' ')" = "$USER" ] && { echo "MINE"; return; }
    tot=$((tot + ${mem%% *})); n=$((n + 1))
  done < <(nvidia-smi --query-compute-apps=pid,used_memory,gpu_uuid --format=csv,noheader,nounits | grep "$uuid" | cut -d, -f1,2)
  echo "$n $tot"
}
acquire() {  # sets GL, SHARED, u
  GL=""; SHARED=0
  while [ $(echo $GL | wc -w) -lt $N ]; do
    for g in $LIST; do
      case " $GL " in *" $g "*) continue ;; esac
      nvidia-smi -i $g > /dev/null 2>&1 || { echo "- $(date -u +%FT%TZ): $NAME NOT started: nvidia-smi fails" >> $R; for x in $GL; do rmdir $L/gpu_$x; done; echo "nvidia-smi fails" > $M/$NAME.FAILED; exit 1; }
      o=$(others $g); [ "$o" = "MINE" ] && continue
      np=${o%% *}; om=${o##* }
      u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g)
      if [ "$np" -eq 0 ] && [ "$u" -lt 2000 ]; then ok=1; sh=0
      elif [ "$np" -gt 0 ] && [ "$om" -le 8192 ] && [ "$N" -eq 1 ] && [ "${SHARE_OK:-0}" = 1 ]; then ok=1; sh=1
      else ok=0; fi
      if [ $ok = 1 ] && mkdir $L/gpu_$g 2>/dev/null; then
        GL="$GL $g"; [ $sh = 1 ] && SHARED=1
        [ $(echo $GL | wc -w) -ge $N ] && break
      fi
    done
    [ $(echo $GL | wc -w) -lt $N ] && sleep $POLL
  done
}
while true; do
  wait_disk
  acquire
  [ "$(free_gb)" -ge $DMIN ] && break          # the recheck with the locks held
  for x in $GL; do rmdir $L/gpu_$x; done
  echo "- $(date -u +%FT%TZ): $NAME locks released, disk below $DMIN GB after acquiring GPU $(echo $GL | tr ' ' ',')" >> $R
done
G=$(echo $GL | tr ' ' ','); export GPUS=$G
[ $SHARED = 1 ] && export GPU_MEM_CAP=0.6
echo "- $(date -u +%FT%TZ): $NAME start on GPU $G ($u MiB in use before; shared with other users: $SHARED${SHARED:+, util cap ${GPU_MEM_CAP:-none}}; disk $(free_gb) GB)" >> $R
CUDA_VISIBLE_DEVICES=$G "$@"; rc=$?
if [ $rc -eq 0 ]; then echo "rc=0" > $M/$NAME.DONE; else echo "rc=$rc" > $M/$NAME.FAILED; fi
for x in $GL; do rmdir $L/gpu_$x; done
echo "- $(date -u +%FT%TZ): $NAME end rc=$rc on GPU $G (locks $L/gpu_{$G} released)" >> $R
exit $rc
