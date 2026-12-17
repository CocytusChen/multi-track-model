"""Build 3 collision fix, round 2: the two Qwen3-8B text jobs behind scripts/build3_texts.sh.

JOB confirm    build3_confirm_words: a confirm-only wording round (train and eval prompts, separate seeds)
JOB additions  build3_additions: item-specific addition texts for the pending-text fix rows (screen + resample)
JOB topup      build3_topup (round 3): confirm eval top-up + additions resample, one engine load

Per job, OUT holds the CPU-prepared requests (`<job> requests ...`), the GPU stage writes OUT/gen/ (the guard
watches it), the launcher touches OUT/DONE, and the CPU post stage screens and writes the blind review sheet.

  python -m analysis.exp02.build3_texts JOB preflight OUT        read-only: requests pinned, no generations
  python -m analysis.exp02.build3_texts JOB generate OUT [--stub] GPU stage (--stub: fixed text, no model)
  python -m analysis.exp02.build3_texts JOB post OUT [--allow-stub] CPU stage after DONE
  python -m analysis.exp02.build3_texts estimate                 GPU estimate for both jobs
  python -m analysis.exp02.build3_texts projection fixplan DIR  full projection (texts, regen, retry, resume) vs cap

Engine: Qwen3-8B through vLLM exactly as build3_wordings.engine (ENGINE, local snapshot, enable_thinking False),
with a per-request seed.
"""
from rtstream import paths as rtpaths

import argparse
import json
import os
from pathlib import Path
import time

STUB = 'stub'
# Measured (Qwen3-8B, vLLM, one GPU, this ENGINE): wordings_r2 sup_a / sup_g / sup_q receipts: the first output at
# 281 / 298 / 289 s (engine load + one request), then 2.5-3.7 s per further 30-line list request run one at a time;
# the step-5 resume stage: 1,178 greedy continuations (max 1024 tokens) in 391 s in batches of 128 (0.33 s each).
LOAD_S = 300.
LIST_REQUEST_S = 3.5        # a 30-line list request (~400 output tokens), run alone: upper bound when batched
SHORT_REQUEST_S = .1        # a <= 200-token request in batches of 128: 0.33 s x 200/1024, rounded up
LIMIT_S = dict(confirm=480, additions=600,   # inner timeouts; together 0.30 GPU-h (the budget for both jobs)
               topup=420)                   # round 3: one combined job, <= 420 s (budget <= 0.12 GPU-h)
# Round-2 measurements (generation.json): engine load 165 s (confirm) and 185 s (additions); confirm 24 list
# requests decoded in 11 s batched; additions 646 requests in 44 s (0.07 s each). LOAD_S stays the conservative 300 s.


def sha(path):
    from analysis.exp02.build3_uptake import sha as _sha
    return _sha(path)


def read_json(path):
    return json.loads(Path(path).read_text())


def estimate_topup(confirm_requests, addition_requests, resample_share=None):
    """Round 3: one engine load + the confirm top-up list requests + the addition requests (with resample)."""
    from analysis.exp02 import build3_additions as ad
    rs = ad.RESAMPLE_SHARE if resample_share is None else resample_share
    s = LOAD_S + confirm_requests * LIST_REQUEST_S + addition_requests * (1 + rs) * SHORT_REQUEST_S
    return dict(confirm_requests=confirm_requests, addition_requests=addition_requests, resample_share=rs,
                seconds=s, gpu_h=s / 3600, limit_s=LIMIT_S['topup'], budget_gpu_h=.12, within_budget=s / 3600 <= .12,
                rule=f'{LOAD_S:.0f} s load (measured 165-185 s) + {confirm_requests} x {LIST_REQUEST_S} s + '
                     f'{addition_requests} x {1 + rs:.1f} x {SHORT_REQUEST_S} s')


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + '\n')
    tmp.rename(path)


def write_rows(path, rows):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w') as f:
        for r in rows:
            print(json.dumps(r, ensure_ascii=False), file=f)
    tmp.rename(path)


def read_rows(path):
    from analysis.exp02.build3_uptake import read_rows as _read
    return list(_read(path))


def engine():
    """generate(jobs) -> texts; jobs: dicts with messages and sampling (incl. seed)."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from analysis.exp02.build3_wordings import ENGINE
    from rtstream import p3_wait_pilot as pilot
    from rtstream.checkpoint import load_vllm
    model_path = rtpaths.model_snapshot(pilot.T8)
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    llm = load_vllm(LLM, model_path, **ENGINE)

    def generate(jobs):
        prompts = [tok.apply_chat_template(j['messages'], tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False) for j in jobs]
        params = [SamplingParams(**j['sampling']) for j in jobs]
        return [r.outputs[0].text for r in llm.generate(prompts, params, use_tqdm=False)]
    return generate


def stub_engine(text):
    return lambda jobs: [text for _ in jobs]


class Progress:
    """OUT/gen/progress.json after every chunk; raises when the projection passes the job's budget."""

    def __init__(self, gen, total, budget_s, clock=time.monotonic):
        self.gen, self.total, self.budget, self.clock = Path(gen), total, budget_s, clock
        self.start = clock()
        self.ready = None
        self.log = []

    def loaded(self):
        self.ready = self.clock()

    def step(self, done, total=None):
        total = total or self.total
        now = self.clock()
        ready = self.ready if self.ready is not None else self.start
        projected = (ready - self.start) + (now - ready) * total / max(done, 1)
        p = dict(done=done, total=total, seconds=now - self.start, load_s=ready - self.start,
                 projected_seconds=projected)
        self.log.append(p)
        write_json(self.gen/'progress.json', p)
        print(json.dumps(p), flush=True)
        if projected > self.budget:
            raise RuntimeError(f'Projected {projected:.0f} s above the job budget {self.budget} s: {p}')
        return p


def preflight(out, requests_name, meta_name):
    out = Path(out)
    meta = json.loads((out/meta_name).read_text())
    if sha(out/requests_name) != meta['requests_sha256']:
        raise ValueError(f'{requests_name} changed')
    # gen/ may exist (the guard writes its logs there), generations may not
    for f in (out/'gen/generation.json', out/'DONE', out/'sheet_blind', out/'key'):
        if f.exists():
            raise ValueError(f'{f} exists; use a fresh directory')
    return meta


def ready(out, meta_name, allow_stub=False):
    """The post stage: DONE and gen/generation.json present, shas matching, stub only with allow_stub."""
    out = Path(out)
    if not (out/'DONE').is_file():
        raise ValueError(f'{out}/DONE missing')
    info = json.loads((out/'gen/generation.json').read_text())
    meta = json.loads((out/meta_name).read_text())
    if info['requests_sha256'] != meta['requests_sha256']:
        raise ValueError('generation.json is for other requests')
    for name, digest in info['files'].items():
        if sha(out/'gen'/name) != digest:
            raise ValueError(f'gen/{name} changed')
    if info['stub'] and not allow_stub:
        raise ValueError('Stub generations: never a pool or a training input')
    return info


def estimate(confirm_requests=None, addition_requests=None, resample_share=None):
    from analysis.exp02 import build3_additions as ad, build3_confirm_words as cw
    nc = confirm_requests if confirm_requests is not None else sum(cw.REQUESTS.values())
    na = addition_requests if addition_requests is not None else ad.EXPECTED_ROWS
    rs = ad.RESAMPLE_SHARE if resample_share is None else resample_share
    confirm = LOAD_S + nc * LIST_REQUEST_S
    additions = LOAD_S + na * (1 + rs) * SHORT_REQUEST_S
    return dict(confirm=dict(requests=nc, seconds=confirm, gpu_h=confirm/3600, limit_s=LIMIT_S['confirm']),
                additions=dict(requests=na, resample_share=rs, seconds=additions, gpu_h=additions/3600,
                               limit_s=LIMIT_S['additions']),
                total_gpu_h=(confirm + additions)/3600, cap_gpu_h=sum(LIMIT_S.values())/3600,
                rule=f'engine load {LOAD_S:.0f} s per job (measured 281-298 s) + confirm: list requests x '
                     f'{LIST_REQUEST_S} s (sequential bound) + additions: requests x (1 + resample share) x '
                     f'{SHORT_REQUEST_S} s (batched, <= 200 tokens)')


RESUME_ROWS = 322                 # resume continuations regenerated after the final confirm pool
RESUME_S_PER_ROW = 391 / 1178     # step-5 resume stage: 1,178 greedy continuations in 391 s (+ engine load)
REGEN_CAP_GPU_H = 4.0             # the cap for the regen total (14 Dec)


def projection(fixplan):
    """The full GPU projection : text jobs (confirm + additions, train and eval), the content regen
    (fix plan: detector rejects, pending-text rows; build3_regen.fix_projection), one direct-read retry round, and the
    resume continuations; against REGEN_CAP_GPU_H."""
    cost = json.loads((Path(fixplan)/'projection_fix.json').read_text())
    texts = estimate()
    resume = (LOAD_S + RESUME_ROWS * RESUME_S_PER_ROW) / 3600
    parts = dict(texts_confirm=texts['confirm']['gpu_h'], texts_additions=texts['additions']['gpu_h'],
                 regen=cost['full_regen_gpu_h'], retry_round=max(cost['retry_round_gpu_h'].values()),
                 resume=resume)
    total = sum(parts.values())
    return dict(parts_gpu_h=parts, total_gpu_h=total, cap_gpu_h=REGEN_CAP_GPU_H, above_cap=total > REGEN_CAP_GPU_H,
                regen_rows=dict(runnable=cost['runnable_rows'], pending_text=cost['pending_text_rows']),
                regen_by_group={k: dict(rows=v['rows'], p_struct=v['p_struct'], p_detector=v['p_detector'],
                                        retry_share=v['retry_share'],
                                        gpu_h=max(v['measured']['gpu_h'], v['pessimistic']['gpu_h']),
                                        retry_gpu_h=max(v['measured']['retry_gpu_h'], v['pessimistic']['retry_gpu_h']))
                                for k, v in cost['by_group'].items()},
                rules=dict(texts=texts['rule'], regen=cost['formula'] + '; headline = max(measured, pessimistic)',
                           retry='rows accepted x retry share (detector reject share + detector accept share x '
                                 'accept-check reject share) x E[attempts] x s/attempt + one teacher load',
                           resume=f'{LOAD_S:.0f} s load + {RESUME_ROWS} x {RESUME_S_PER_ROW:.3f} s'),
                fixplan=str(fixplan))


def module(job):
    from analysis.exp02 import build3_additions as ad, build3_confirm_words as cw, build3_topup as tp
    return {'confirm': cw, 'additions': ad, 'topup': tp}[job]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('job', choices=['confirm', 'additions', 'topup', 'estimate', 'projection'])
    parser.add_argument('stage', nargs='?', choices=['preflight', 'generate', 'post', 'fixplan'])
    parser.add_argument('out', nargs='?')
    parser.add_argument('--stub', action='store_true')
    parser.add_argument('--allow-stub', action='store_true')
    a = parser.parse_args()
    if a.job == 'estimate':
        print(json.dumps(estimate(), indent=1))
        return
    if a.job == 'projection':
        if not a.out:
            parser.error('projection FIXPLAN_DIR')
        print(json.dumps(projection(a.out), indent=1))
        return
    if not a.stage or not a.out:
        parser.error('JOB needs STAGE and OUT')
    m = module(a.job)
    if a.stage == 'preflight':
        r = m.preflight(a.out)
    elif a.stage == 'generate':
        if a.stub and os.environ.get('CUDA_VISIBLE_DEVICES', '') != '':
            raise SystemExit('--stub runs without a GPU (CUDA_VISIBLE_DEVICES=)')
        if not a.stub and not os.environ.get('B3_TEXTS_ALLOCATED'):
            raise SystemExit('generate runs on a GPU only through scripts/build3_texts.sh (or --stub)')
        r = m.generate(a.out, stub=a.stub)
    else:
        r = m.post(a.out, allow_stub=a.allow_stub)
    print(json.dumps(r, indent=1, ensure_ascii=False)[:4000])


if __name__ == '__main__':
    main()
