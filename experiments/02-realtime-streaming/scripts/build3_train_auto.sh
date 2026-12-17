#!/usr/bin/env bash
# B3 candidate with automatic resume after host-memory stops. Run from a hashed snapshot:
#   B3_GUARD=control bash $D/scripts/build3_train_auto.sh VARIANT GPU
# Each attempt: the tightened host start rule (scripts/build3_host_rule.py: memwatch can_start, MemAvailable
# >= 128 GiB, load1 < 100, MemAvailable not falling > 2 GB/min over 10 min, all held 60 s), then
# scripts/build3_train.sh train. Exit 75 from the launcher (the memory floor) -> wait for the rule again and resume
# from candidate/resume/state.pt (B3_RESUME=1), at most B3_RESUME_MAX (5) times. A memory stop before the first
# resume state renames candidate/ to candidate_memstop_<n>/ (nothing deleted) and starts it again (counted).
# Other exits end the chain: 0 done, 3 CE trip, 9 host rule not met, anything else a failure.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.."
(( $# == 2 )) || { echo "Usage: B3_GUARD=... bash scripts/build3_train_auto.sh VARIANT GPU" >&2; exit 2; }
variant=$1 gpu=$2
case "$variant" in
    k2) arm=B3;;
    k2_released) arm=B3released;;
    k1) arm=B3k1;;
    *) echo "VARIANT must be k2, k2_released or k1" >&2; exit 2;;
esac
[[ -f COMMIT ]] || { echo "Run from a hashed snapshot (COMMIT missing)" >&2; exit 2; }
[[ -z "${B3_RESUME:-}" ]] || { echo "B3_RESUME is set by this script" >&2; exit 2; }
root="$RTSTREAM_ROOT/runs/timing/build3/train/$arm"
out="$root/candidate"
max=${B3_RESUME_MAX:-5}
wait_s=${B3_HOST_WAIT_S:-10800}
mkdir -p "$root/logs" || exit 1
auto="$root/logs/auto.log"
note() { echo "$(date -u +%FT%TZ) $*" | tee -a "$auto"; }
retries=0 resume=
while :; do
    note "attempt $((retries + 1)) (resume=${resume:-no}): waiting for the host start rule"
    # B3_HOST_RULE_ARGS: tests only (thresholds, a fake memwatch file)
    # shellcheck disable=SC2086
    python3 scripts/build3_host_rule.py --max-wait "$wait_s" ${B3_HOST_RULE_ARGS:-} | tee -a "$auto" | tail -1
    (( PIPESTATUS[0] == 0 )) || { note "NOT_STARTED: host rule not met within ${wait_s}s"; exit 9; }
    note "start (resume=${resume:-no})"
    rc=0
    B3_RESUME=$resume bash scripts/build3_train.sh train "$variant" "$gpu" || rc=$?
    note "launcher rc=$rc"
    case $rc in
        0) note "DONE"; exit 0;;
        3) note "CE_TRIP"; exit 3;;
        75) ;;
        *) note "FAILED rc=$rc"; exit "$rc";;
    esac
    if (( retries >= max )); then
        note "GIVE_UP: memory stop after $retries automatic restarts"; exit 75
    fi
    retries=$((retries + 1))
    if [[ -s "$out/resume/state.pt" ]]; then
        resume=1
        note "memory stop: resume $retries of $max (resume saves: $(grep -c '"saved": true' "$out/resume/log.jsonl" 2>/dev/null))"
    else
        aside="${out}_memstop_$retries"
        mv -T "$out" "$aside" || { note "FAILED: could not move $out aside"; exit 1; }
        resume=
        note "memory stop before the first resume state: moved to $aside, fresh start $retries of $max"
    fi
done
