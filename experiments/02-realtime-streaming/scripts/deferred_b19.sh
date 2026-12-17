#!/usr/bin/env bash
# Run from the B19 worktree. Pass one phase per invocation.
# GPU-h estimates: dev both .03-.08; relabel 8B .5-.8 or 32B 1.8-2.9;
# resume ~1.1 at the stub count; wait .55-.8; SFT 3.4-3.8; eval both .8-1.2.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
B17="$RTSTREAM_ROOT/runs/timing"
B18="$B17/b18"
R="$B17/b19"
VPY="$VLLM_PYTHON"
SPY="$TRAIN_PYTHON"
T8=$(rtstream_snapshot 8B)
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR="$R/scratch" NLTK_DATA="${NLTK_DATA:-$RTSTREAM_ROOT/nltk_data}"
export XDG_CACHE_HOME="$R/scratch/xdg" VLLM_CACHE_ROOT="$R/scratch/vllm" TRITON_CACHE_DIR="$R/scratch/triton"
export XDG_CONFIG_HOME="$R/scratch/config" VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export RT_ARM=A RT_V3=1 RT_V4=1 RT_V46=1 RT_SENT=punkt RT_THINK_AFTER=0 RT_SYS4=short
export RT_REPLY_CUE=1 RT_META4=0 RT_BUDGET=1 RT_LIVE_LABEL=1 RT_FMT=0
export RT_CLEAN5=1 RT_RELAYOUT2=1 RT_EARLYCUE=1 RT_FINALREPLY=1 RT_JOIN_DIGIT=1 RT_JOIN_LETTER=1
export RT_STRIP_BOX=1 RT_STRIP_BOX_ALL=1 RT_STRIP_BOX_THINK=1
mkdir -p "$TMPDIR/home"

gpu() {
    CUDA_VISIBLE_DEVICES="${GPU:?set an assigned GPU index}" env HOME="$TMPDIR/home" "$@"
}
cpu() {
    CUDA_VISIBLE_DEVICES="" env HOME="$TMPDIR/home" "$@"
}

judge_gpu() {
    nvidia-smi
    if [[ "$1" == 32b ]]; then
        local assigned="${GPU:?set an assigned GPU index}"
        local name used capacity processes
        IFS=, read -r used capacity < <(nvidia-smi -i "$assigned" --query-gpu=memory.used,memory.total --format=csv,noheader,nounits)
        processes="$(nvidia-smi -i "$assigned" --query-compute-apps=pid --format=csv,noheader,nounits)"
        if [[ -n "$processes" ]] || (( used > ${DEFERRED_MAX_USED_MIB:-64} || capacity < ${DEFERRED_MIN_MEMORY_MIB:-79000} )); then
            echo "32B requires an idle assigned GPU with sufficient memory" >&2
            return 2
        fi
    fi
}

wait_labels() {
    local labels_root="$R"
    if [[ ! -f "$labels_root/strict.json" ]]; then
        labels_root="$B18"
    fi
    cpu "$VPY" - "$1" "$labels_root" "$R/wait_sem_labels.json" <<'PY'
from pathlib import Path
import sys

from analysis.exp02.timing_wait import write_sem_labels

specs, labels_root, output = map(Path, sys.argv[1:])
write_sem_labels(specs, labels_root / "strict.json", labels_root / "judge_choice.json", output)
PY
}

case "${1:?dev, relabel, rebuild, resume, wait-wording, wait-labels, wait-generate, export, sft, eval or score}" in
    dev)
        # 8B first; 32B only if the 8B misses R precision >= 0.9 at recall >= 0.6. One model per call.
        model="${2:?dev 8b or dev 32b}"
        judge_gpu "$model"
        gpu "$VPY" -m analysis.exp02.timing_judge dev --model "$model" --dev "$B17/devset" --out "$R/dev"
        ;;
    relabel)
        model="${2:?use the selected dev model, 8b or 32b}"
        shard="${3:?give the zero-based relabel shard}"
        nshard="${4:?give the total relabel shard count}"
        judge_gpu "$model"
        gpu "$VPY" -m analysis.exp02.timing_judge relabel --model "$model" --prefixes "$R/relabel_strict.jsonl" \
            --shard "$shard" --nshard "$nshard" --out "$R/relabel"
        ;;
    rebuild)
        model="${2:?use the selected dev model, 8b or 32b}"
        threshold="${3:?use the selected dev threshold}"
        nshard="${4:?give the total relabel shard count}"
        cpu "$VPY" - "$R" "$model" "$threshold" "$nshard" <<'PY'
import json
from pathlib import Path
import sys

from analysis.exp02.timing_devset import read_rows
from analysis.exp02.timing_prepare import label_cache

root, model, threshold, shards = sys.argv[1:]
root, threshold, shards = Path(root), float(threshold), int(shards)
if model not in {"8b", "32b"} or shards <= 0:
    raise SystemExit("Expected model 8b or 32b and a positive shard count")
parts = [root / "relabel" / f"relabel_{model}_{i}_of_{shards}.json" for i in range(shards)]
labels, _ = label_cache(root, parts, threshold=threshold)
expected = {r["prefix"] for r in read_rows(root / "relabel_strict.jsonl")}
if labels.keys() != expected:
    raise SystemExit("Relabel shard keys differ from relabel_strict.jsonl")
(root / "strict.json").write_text(json.dumps(labels, ensure_ascii=False) + "\n")
(root / "judge_choice.json").write_text(json.dumps(dict(model=model, threshold=threshold)) + "\n")
PY
        cpu "$VPY" -m analysis.exp02.timing_prepare --labels "$R/strict.json" --threshold "$threshold" --out "$R/replanned"
        cpu "$VPY" -m analysis.exp02.timing_wait --prep "$R/replanned" --out "$R/wait_replanned" \
            --extra-specs "$B17/wait_full/supplement_specs.json"
        ;;
    resume)
        shard="${2:?use shard 0 through 7}"
        test ! -e "$R/resume_$shard"
        nvidia-smi
        gpu "$VPY" -m rtstream.resume --jobs "$R/replanned/JOBS.jsonl" --job-shard "$shard" --job-shards 8 \
            --out "$R/resume_$shard" --teacher "$T8" --seed 13 --resamples 3
        ;;
    wait-wording)
        wait_plan="$R/wait_replanned"
        if [[ ! -f "$wait_plan/wait_generate.json" ]]; then
            wait_plan="$B18/wait_replanned"
        fi
        nvidia-smi
        gpu "$VPY" -m analysis.exp02.timing_wait --wording-from "$wait_plan" --out "$R/wait_ready"
        ;;
    wait-labels)
        wait_labels "${2:-$R/wait_ready/wait_generate.json}"
        ;;
    wait-generate)
        test ! -e "$R/wait_gen"
        wait_labels "$R/wait_ready/wait_generate.json"
        nvidia-smi
        RT_WAIT=1 gpu "$VPY" -m rtstream.p2_build --teacher "$T8" --specs "$R/wait_ready/wait_generate.json" \
            --out "$R/wait_gen" --seed 13 --k 1 --sem_labels "$R/wait_sem_labels.json"
        RT_WAIT=1 cpu "$VPY" -m rtstream.p2_clean "$R/wait_gen"
        ;;
    export)
        resumed=()
        for shard in {0..7}; do
            test -s "$B18/resume_$shard/resume_info.json"
            resumed+=("$B18/resume_$shard/accepted.jsonl")
        done
        cpu "$VPY" -m analysis.exp02.p3v3_mix_export --out "$R/export" --timing-policy "$B18/replanned" \
            --timing-resumed "${resumed[@]}" --timing-wait "$R/wait_ready" --timing-wait-labels "$B18/strict.json" \
            --timing-generated "$R/wait_gen_clean/episodes.jsonl"
        ;;
    sft)
        cpu "$VPY" -c 'import json,sys; r=json.load(open(sys.argv[1])); assert r["gates"]["ok"] and not r["preview"]' \
            "$R/export/timing_export_report.json"
        nvidia-smi
        gpu "$SPY" -m smodel.train --p2_examples "$R/export/arm_S/train.jsonl" \
            --model "$RTSTREAM_ROOT/runs/rt_base_markers" --out "$R/sft_s0" \
            --open_w 0 --ts_w 1 --layout event --max_len 12288 --epochs 3 --micro_batch 8 --global_batch 64 \
            --backbone_lr 1e-5 --head_lr 1e-5 --warmup_ratio 0.1 --lr_scheduler cosine --weight_decay 1e-4 \
            --max_grad_norm 0.5 --seed 0 --workers 2
        ;;
    eval)
        arm="${2:?use timing or S}"
        case "$arm" in
            timing) model="$R/sft_s0/final" ;;
            S) model="$RTSTREAM_ROOT/runs/rt_p3/sft_P3v3S_s0/final" ;;
            *) exit 2 ;;
        esac
        nvidia-smi
        export RT_NOW_THINK=1 RT_TS_GREEDY=0 RT_STEP_TOPK=20 RT_CONTENT_T=0
        unset RT_TS_INJECT RT_TS_SAMPLE
        rt="$RTSTREAM_ROOT/runs/rt_p3"
        for suite in v2 null_heldout p1 wait_a wait_b content; do
            extra=()
            case "$suite" in
                v2) spec="$RTSTREAM_ROOT/runs/dolly_v2/specs/specs.jsonl" ;;
                null_heldout) spec="$rt/null_remarks_checked/specs_null_heldout.jsonl" ;;
                p1) spec="$rt/ood_probes/p1_release/specs_null_p1.jsonl" ;;
                wait_a) spec="$rt/final_tests/specs_wait.jsonl" ;;
                wait_b) spec="$rt/final_tests/specs_wait_b.jsonl" ;;
                content) spec="$rt/eval_specs/specs.jsonl"; extra=(--sweep --tasks gsm8k,corr) ;;
            esac
            out="$R/eval/$arm/$suite/$(basename "$spec" .jsonl)"
            mkdir -p "$out/dump"
            for seed in 0 1; do
                gpu "$VPY" -m rtstream.eval.threshold_eval --model "$model" --specs "$spec" "${extra[@]}" \
                    --rule tsample --rule_seed "$seed" --seed "$seed" --taus 1.0 --gpu_mem 0.5 \
                    --out "$out/summary_tsample1.0_s$seed.json" --dump "$out/dump"
            done
        done
        ;;
    score)
        threshold="$(cpu "$VPY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["threshold"])' "$B18/judge_choice.json")"
        cpu "$VPY" -m analysis.exp02.timing_eval --context "$B18/replanned/eval_context.jsonl" \
            --labels "$B18/strict.json" --threshold "$threshold" \
            --candidate "$R/eval/timing" --reference "$R/eval/S" --out "$R/eval_scores"
        ;;
    *)
        exit 2
        ;;
esac
