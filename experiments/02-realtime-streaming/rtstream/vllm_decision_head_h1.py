"""Opt-in Qwen3 adapter for vLLM 0.32's V1 runner, one local worker."""

from rtstream.checkpoint import load_vllm

import json
import math
import os
from pathlib import Path

import torch
from vllm import ModelRegistry
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM
from vllm.v1.sample.logits_processor.builtin import process_dict_updates
from vllm.v1.sample.logits_processor.interface import LogitsProcessor

from rtstream.decision_head_h1 import (
    ENV, REQUEST_KEY, R_ID, hidden_head_logits, listening_contexts, load_head, mid_thought_test,
    replace_reply_logit, restricted_query,
)

ARCH = "StreamingQwen3WithH1"
STREAM_MASK = None
MID_MASK = None
SMOKE_ATOL = .03
DIAGNOSIS_LIMIT = .046


class H1RequestMask(LogitsProcessor):
    """Supply the V1 persistent batch's request flags before compute_logits runs."""

    def __init__(self, vllm_config, device, is_pin_memory):
        global STREAM_MASK, MID_MASK
        STREAM_MASK = MID_MASK = None
        self.entries = {}
        self.device = device
        self.size = 0
        self.masked = None
        if restricted_query():
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(vllm_config.model_config.tokenizer, local_files_only=True)
            self.masked = mid_thought_test(tok)

    def listening(self, params, prompt, output):
        flags = params.extra_args or {}
        if flags.get(REQUEST_KEY) is not True:
            return None
        if self.masked is None:
            return True
        return flags["thinking"], flags["previous_model"], prompt[-1], output

    def mid_thought(self, thinking, previous_model, last, output):
        if output:
            return self.masked(thinking, True, output[-1])
        return self.masked(thinking, previous_model, last)

    def update_state(self, batch_update):
        global STREAM_MASK, MID_MASK
        changed = process_dict_updates(self.entries, batch_update, self.listening)
        if batch_update is not None and (changed or self.size != batch_update.batch_size):
            self.size = batch_update.batch_size
            STREAM_MASK = None
            if self.entries:
                STREAM_MASK = torch.tensor([i in self.entries for i in range(self.size)], device=self.device)
        # V1 mutates the output lists even when no requests moved this step.
        if self.masked is not None:
            MID_MASK = None
            if self.entries:
                blocked = [i in self.entries and self.mid_thought(*self.entries[i]) for i in range(self.size)]
                MID_MASK = torch.tensor(blocked, device=self.device)

    def is_argmax_invariant(self):
        return True

    def apply(self, logits):
        return logits


class Qwen3WithH1(Qwen3ForCausalLM):
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if vllm_config.parallel_config.world_size != 1 or vllm_config.speculative_config is not None:
            raise ValueError("H1 requires one worker without speculative decoding")
        head, saved = load_head(os.environ[ENV], deploy=True)
        if saved["inputs"] != self.config.hidden_size:
            raise ValueError("H1 input width differs from Qwen3 hidden size")
        # vLLM's model constructor selects the BF16 default dtype, so load explicit FP32 weights.
        self.h1_head = head

    def compute_logits(self, hidden_states):
        logits = super().compute_logits(hidden_states)
        listening = STREAM_MASK
        if logits is None or listening is None:
            return logits
        if len(listening) != len(logits):
            raise RuntimeError("H1 expected one V1 sample row per request")
        odds = hidden_head_logits(self.h1_head, hidden_states)
        if MID_MASK is not None:
            odds = odds.masked_fill(MID_MASK, -torch.inf)
        return replace_reply_logit(logits, odds, listening)

    def load_weights(self, weights):
        loaded = super().load_weights(weights)
        loaded.update(f"h1_head.{name}" for name, _ in self.h1_head.named_parameters())
        return loaded


def llm_options():
    if not os.environ.get(ENV):
        return {}
    if os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") != "0" or os.environ.get("VLLM_USE_V2_MODEL_RUNNER") != "0":
        raise ValueError("H1 requires VLLM_ENABLE_V1_MULTIPROCESSING=0 and VLLM_USE_V2_MODEL_RUNNER=0")
    ModelRegistry.register_model(ARCH, Qwen3WithH1)
    opts = dict(hf_overrides={"architectures": [ARCH]}, logprobs_mode="raw_logprobs",
                logits_processors=[H1RequestMask])
    if restricted_query():
        # Async output lists can still contain -1 placeholders at compute_logits.
        opts["async_scheduling"] = False
    return opts


def smoke_contexts(base, manifest, wanted):
    """Derive request flags from original rollouts independently of the offline position types."""
    from transformers import AutoTokenizer
    from analysis.exp02 import decision_head as h0
    from analysis.exp02.rl_eot_calibration import rows
    from rtstream.format import Ids

    markers = Ids.of(AutoTokenizer.from_pretrained(base, local_files_only=True))
    contexts = {}
    for path, digest in h0.read_json(manifest.parent / "collect.json")["source_dumps"].items():
        if h0.sha256(Path(path)) != digest:
            raise ValueError(f"Smoke rollout changed at {path}")
        for trace in rows(Path(path)):
            item = trace["spec"]["id"]
            if item in wanted:
                prefix = wanted[item]["ids"]
                if prefix != trace["ids"][:len(prefix)]:
                    raise ValueError(f"Smoke prefix mismatch for {item}")
                contexts[item] = dict(listening_contexts(trace, markers))
    return contexts


def query_error_stats(errors):
    import numpy as np

    maximum = max(errors, default=0.)
    p50, p90, p99 = np.percentile(errors, [50, 90, 99]).tolist() if errors else (None, None, None)
    return dict(max_error=maximum, mean_error=sum(errors) / max(1, len(errors)),
                error_quantiles=dict(p50=p50, p90=p90, p99=p99, max=maximum),
                error_counts_above={str(t): sum(e > t for e in errors) for t in (.01, .02, .03)})


def _smoke_report(run, base, features, positions_path, *, steps=None):
    """Run the same requests for both receipts. Only diagnosis retains individual steps."""
    import numpy as np
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    from analysis.exp02 import decision_head as h0
    from analysis.exp02.decision_head_h1 import POSITION_TYPES, PROBE
    from analysis.exp02.rl_eot_calibration import rows

    path = Path(os.environ[ENV]).resolve()
    head, saved = load_head(path, deploy=True)
    if saved["features"] != features:
        raise ValueError("Smoke head differs from the offline feature extraction")
    wanted = {}
    manifest = positions_path if positions_path is not None else run / "positions.jsonl.gz"
    if h0.sha256(manifest) != features["manifest_sha256"]:
        raise ValueError("Smoke positions manifest differs from the offline feature extraction")
    for row in rows(manifest):
        if row["source"] == "rollout" and row["split"] == "heldout" and any(
                p["target"] != PROBE for p in row["positions"]):
            wanted[row["item"]] = row
            if len(wanted) == 5:
                break
    if len(wanted) != 5:
        raise ValueError("Smoke requires five held-out BT traces")
    offline = {}
    expected = {(item, p["index"]) for item, row in wanted.items()
                for p in row["positions"] if p["target"] != PROBE}
    with torch.inference_mode():
        for shard in range(features["shards"]):
            with np.load(run / "feats" / f"{shard:03d}.npz", allow_pickle=False) as data:
                keep = ((data["source"] == "rollout") & (data["target"] != PROBE) &
                        np.isin(data["item"], list(wanted)))
                if keep.any():
                    p = head(torch.from_numpy(data["h"][keep].astype(np.float32))).sigmoid().tolist()
                    offline.update(zip(zip(data["item"][keep], data["index"][keep]), p, strict=True))
            if offline.keys() == expected:
                break
    if offline.keys() != expected:
        raise ValueError("Smoke features do not cover the five held-out traces")

    restricted = restricted_query()
    if restricted:
        contexts = smoke_contexts(base, manifest, wanted)
        position_types = {(item, p["index"]): POSITION_TYPES[p["position_type"]]
                          for item, row in wanted.items() for p in row["positions"] if p["target"] != PROBE}
        masked = {key for key, kind in position_types.items() if kind == "mid_thought"}
        if not masked or masked == expected:
            raise ValueError("Restricted smoke needs both query and masked steps")
    opts = llm_options()
    llm = load_vllm(LLM, str(base), dtype="bfloat16", gpu_memory_utilization=.5,
              enforce_eager=True, enable_prefix_caching=True, max_model_len=1 + max(len(r["ids"]) for r in wanted.values()),
              max_num_seqs=64, disable_log_stats=True, **opts)
    # Each request forces the original prefix, including all intervening environment and reply
    # tokens. Selective sample logprobs return [r] even when it ranks below the top k.
    def params(**flags):
        return SamplingParams(temperature=0, max_tokens=1, ignore_eos=True, detokenize=False,
                              logprob_token_ids=[R_ID], extra_args={REQUEST_KEY: True, **flags})

    default = params()
    records = []
    for item, row in wanted.items():
        errors = []
        blocked = []
        indices = [p["index"] for p in row["positions"] if p["target"] != PROBE]
        for batch in h0.chunks(indices, 64):
            prompts = [TokensPrompt(prompt_token_ids=row["ids"][:i]) for i in batch]
            sampling = [params(**contexts[item][i]) for i in batch] if restricted else default
            outputs = llm.generate(prompts, sampling, use_tqdm=False)
            for i, output in zip(batch, outputs, strict=True):
                logp = output.outputs[0].logprobs[0][R_ID].logprob
                is_masked = restricted and (item, i) in masked
                if is_masked:
                    blocked.append(logp)
                    if steps is None:
                        continue
                online = math.exp(logp)
                error = None if is_masked else abs(online - offline[item, i])
                if error is not None:
                    errors.append(error)
                if steps is not None:
                    step = dict(item=item, index=i, position_type=position_types[item, i], masked=is_masked,
                                offline_p=offline[item, i], online_p=online, abs_error=error)
                    if is_masked:
                        step["online_logp_is_neg_inf"] = bool(logp == -math.inf)
                    steps.append(step)
        records.append(dict(item=item, steps=len(indices), **query_error_stats(errors)))
        if restricted:
            records[-1].update(queries=len(errors), masked=len(blocked),
                               masked_nonzero=sum(1 for lp in blocked if lp != -math.inf))
        print(records[-1], flush=True)

    passed = all(row["max_error"] <= SMOKE_ATOL and row.get("masked_nonzero", 0) == 0 for row in records)
    report = dict(passed=passed, head_sha256=h0.sha256(path), features=features, absolute_tolerance=SMOKE_ATOL,
                  traces=records)
    if restricted:
        report["schedule"] = "restricted"
    return report


def smoke(run, base, features, *, positions_path=None, receipt=None):
    from analysis.exp02 import decision_head as h0

    report = _smoke_report(run, base, features, positions_path)
    h0.save_json(receipt or run / "smoke.json", report)
    if not report["passed"]:
        raise RuntimeError("H1 smoke failed the offline probability tolerance or exact-zero mask")


def error_histogram(errors):
    import numpy as np

    edges = [0, 1e-4, 1e-3, 3e-3, .01, .02, SMOKE_ATOL, DIAGNOSIS_LIMIT, math.inf]
    counts = np.histogram(errors, bins=edges)[0].tolist()
    bins = {f"[{lo}, {hi})": n for lo, hi, n in zip(edges[:-1], edges[1:], counts, strict=True)}
    return dict(bins=bins, total=len(errors))


def query_outliers(queries):
    def neighbour(i, item):
        if 0 <= i < len(queries) and queries[i]["item"] == item:
            return dict(index=queries[i]["index"], abs_error=queries[i]["abs_error"])
        return None

    outliers = []
    for i, step in enumerate(queries):
        if step["abs_error"] > SMOKE_ATOL:
            same_side = (step["offline_p"] < .5) == (step["online_p"] < .5)
            outliers.append(dict(step, previous=neighbour(i - 1, step["item"]),
                                 next=neighbour(i + 1, step["item"]), same_side_of_half=same_side))
    return outliers


def diagnosis_conditions(outliers, trace_stats, original_traces):
    traces = [*trace_stats, *original_traces]
    single = len(outliers) == 1
    conditions = dict(
        single_isolated=single and all(n is not None and n["abs_error"] <= SMOKE_ATOL
                                       for n in (outliers[0]["previous"], outliers[0]["next"])),
        means_ok=all(t["mean_error"] <= .003 for t in traces),
        masks_exact=all(t["masked_nonzero"] == 0 for t in traces),
        threshold_side=single and outliers[0]["same_side_of_half"],
        within_limit=all(t["max_error"] <= DIAGNOSIS_LIMIT for t in traces),
    )
    conditions["auto_accept"] = all(conditions.values())
    return conditions


def smoke_comparison(queries, outliers, trace_stats, original_traces):
    """The original receipt stores trace aggregates only. Locate the argmax in the rerun."""
    original = {t["item"]: t for t in original_traces}
    comparisons = []
    for trace in trace_stats:
        item = trace["item"]
        row = dict(item=item)
        for field in ("max_error", "mean_error"):
            before = original.get(item, {}).get(field)
            after = trace[field]
            row[field] = dict(smoke=before, diagnosis=after,
                              abs_difference=None if before is None else abs(after - before))
        comparisons.append(row)

    def location(step):
        return dict(item=step["item"], index=step["index"])

    argmax = location(max(queries, key=lambda step: step["abs_error"]))
    outlier = location(outliers[0]) if len(outliers) == 1 else None
    return dict(traces=comparisons, outlier=outlier, argmax=argmax, outlier_is_argmax=outlier == argmax)


def smoke_diagnose(run, base, features, *, original, smoke_sha256, positions_path=None):
    dest = run / "read_restricted/smoke_diagnosis.json"
    if dest.exists():
        raise FileExistsError(dest)
    if not restricted_query() or original["passed"] is not False:
        raise ValueError("smoke-diagnose requires a failing restricted smoke")
    steps = []
    report = _smoke_report(run, base, features, positions_path, steps=steps)
    if report["head_sha256"] != original["head_sha256"] or features != original["features"]:
        raise ValueError("Diagnosis and smoke require the same head and features")
    traces = report["traces"]
    queries = [s for s in steps if not s["masked"]]
    outliers = query_outliers(queries)
    diagnosis = dict(
        head_sha256=report["head_sha256"], features=features, smoke_sha256=smoke_sha256,
        schedule=report["schedule"], steps=steps, trace_stats=traces,
        histogram=error_histogram([q["abs_error"] for q in queries]), outliers=outliers,
        reproduces_smoke=smoke_comparison(queries, outliers, traces, original["traces"]),
        conditions=diagnosis_conditions(outliers, traces, original["traces"]),
    )
    payload = json.dumps(diagnosis, indent=2, allow_nan=False) + "\n"
    with dest.open("x") as f:
        f.write(payload)
    print(dest, diagnosis["conditions"])
    return diagnosis
