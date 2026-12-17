"""Assemble the P3v3 S/D mixes from the frozen export and A3 launch receipts."""

from rtstream import paths as rtpaths

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch

from analysis.exp02 import mix_export as mix, noise_reuse, p3v3_a3 as a3, strip_think_box
from analysis.exp02.mix_manual import load_manual
from analysis.exp02.mix_export_eval import question, source_ids
from analysis.exp02.p3v3_mix_gate import (RESPONSE_APPROVALS, REVIEWS, audit, build_eval_index, load_response_approvals,
                                         new_noise_hits, report_markdown)
from analysis.exp02.mix_export_eval import load_accepted
from analysis.exp02.stub_counts import episode_verdict, source_episodes
from rtstream.stub_check import VERDICTS, fragments, load_tokenizer


MAX_LEN = 12288
EARLY_ARMS = {'stub', 'arm_d'}
P2V2_EXCLUSIONS = REVIEWS.with_name('mix_exclude_manual.jsonl')
P3V3_EXCLUSIONS = REVIEWS.with_name('p3v3_mix_exclude_manual.jsonl')


def read_json(path):
    with path.open() as f:
        return json.load(f)


def indexed(entries, key):
    result = {}
    for row in entries:
        ident = key(row)
        if ident in result:
            raise ValueError(f'Duplicate row {ident}')
        result[ident] = row
    return result


def by_id(entries):
    return indexed(entries, lambda row: row['id'])


@dataclass
class Candidate:
    record: dict
    path: Path
    treatment: str
    launch: str | None = None

    @property
    def spec(self):
        return self.record['spec']


def early_verdict(record, tok):
    items = fragments(record, tok)
    return episode_verdict(items) if items else 'none'


def mix_reject(record, tok, arm, accepted):
    from rtstream import p2_filter as pf, reject_rules

    if not record['done'] or record['overlong']:
        return 'unfinished'
    if not accepted:
        return pf.reject_reason(record, tok) or 'answer_or_constraints'
    reply = pf.final_reply(record, tok) or pf.stream_text(record, tok, 'reply')
    if pf.latex_ext_hits(reply):
        return 'latex_ext'
    if reason := reject_rules.adopted(record, tok):
        return reason
    if record['spec']['task'] == 'null' and arm != 'cant_tell' and any(
            reason.startswith('d2_') for reason, *_ in reject_rules.null_remark(record, tok)):
        return 'd2'
    if len(record['ids']) > MAX_LEN:
        return 'episode_too_long'
    return None


def launch_candidates(root, b1_dir, plan, frozen_receipts, tok):
    from langdetect import DetectorFactory
    from rtstream import p2_filter as pf

    DetectorFactory.seed = 0
    b1_specs = {}
    b1_manifest = b1_dir / 'manifest.json'
    inputs = {b1_manifest, root / 'job_manifest.json'}
    for job in read_json(b1_manifest)['jobs']:
        if job['arm'] in EARLY_ARMS:
            path = Path(job['spec_file'])
            inputs.add(path)
            b1_specs.update({(job['arm'], sp['id']): (job['cell'], sp) for sp in mix.rows(path)})

    candidates, submitted, yields = defaultdict(dict), defaultdict(set), []
    for launch in read_json(root / 'job_manifest.json')['launches']:
        name, arm = launch['id'], launch['arm']
        batch, raw = Path(launch['spec_file']), Path(launch['output'])
        clean = raw.with_name(raw.name + '_clean') / 'episodes.jsonl'
        if batch != root / 'regen_batches' / f'{name}.jsonl' or raw != root / 'gpu' / name:
            raise ValueError(f'Unexpected launch paths for {name}')
        specs = by_id(mix.rows(batch))
        cells = {sid: cell['cell'] for cell in launch['cells'] for sid in cell['spec_ids']}
        if (len(specs) != launch['specs'] or sum(len(c['spec_ids']) for c in launch['cells']) != len(specs)
                or submitted[arm] & specs.keys() or specs.keys() != cells.keys()):
            raise ValueError(f'Spec membership mismatch for {name}')
        submitted[arm].update(specs)
        for sid, spec in specs.items():
            origin = frozen_receipts[sid]
            if (cells[sid] != origin['provenance']['cell'] or spec['task'] != origin['task']
                    or question(spec) != origin['question'] or sorted(source_ids(spec, training=True)) != origin['source_ids']):
                raise ValueError(f'Frozen source mismatch for {name}/{sid}')
            if arm in EARLY_ARMS:
                if b1_specs[arm, sid] != (cells[sid], spec):
                    raise ValueError(f'B1 submission mismatch for {name}/{sid}')
            else:
                assignment = plan[sid]
                if assignment['treatment'] != 'regenerate' or assignment['level'] != arm:
                    raise ValueError(f'Noise assignment mismatch for {name}/{sid}')
        inputs.update((batch, raw / 'specs.json', raw / 'episodes.jsonl', raw / 'DONE', clean,
                       clean.parent / 'eval.json', clean.parent / 'clean_report.json'))
        if not (raw / 'DONE').is_file() or by_id(read_json(raw / 'specs.json')) != specs:
            raise ValueError(f'Incomplete or mismatched launch {name}')
        raw_keys = indexed(({'identity': noise_reuse.identity(d)} for d in mix.rows(raw / 'episodes.jsonl')),
                           lambda row: row['identity'])
        clean_rows = indexed(mix.rows(clean), noise_reuse.identity)
        if not clean_rows.keys() <= raw_keys.keys() or not {key[0] for key in raw_keys} <= specs.keys():
            raise ValueError(f'Raw and cleaned identities disagree for {name}')
        env = {key: str(value) for key, value in launch['env'].items()}
        rejected = defaultdict(set)
        passed_filter = set()
        with patch.dict(os.environ, env), patch.object(pf, 'ANSWER_REF', env.get('RT_ANSWER_REF', '')):
            for key, d in sorted(clean_rows.items(), key=lambda item: (item[0][1:3], item[0][3] or 0)):
                sid = key[0]
                runtime = d['spec']
                if (question(runtime), runtime['task'], source_ids(runtime, training=True)) != (
                        question(specs[sid]), specs[sid]['task'], source_ids(specs[sid], training=True)):
                    raise ValueError(f'Candidate source mismatch for {name}/{sid}')
                if arm in EARLY_ARMS:
                    if runtime.get('asr_noise') or (arm == 'arm_d' and runtime.get('early_override') is not False):
                        raise ValueError(f'Unexpected early-arm settings for {name}/{sid}')
                else:
                    noise = runtime.get('asr_noise') or {}
                    if (not noise.get('align') or (noise.get('source') == a3.REAL) != (plan[sid]['source'] == a3.REAL)
                            or (noise.get('policy') == 'garble1') != (arm == 'cant_tell')):
                        raise ValueError(f'Unexpected noise for {name}/{sid}')
                # Fresh acceptance on the cleaned record is the frozen mix's criterion.
                accepted = pf.accept(d, tok)
                if accepted:
                    passed_filter.add(sid)
                reason = mix_reject(d, tok, arm, accepted)
                if not reason and arm in EARLY_ARMS:
                    required = 'stub' if arm == 'stub' else 'none'
                    if early_verdict(d, tok) != required:
                        reason = 'early_verdict'
                if reason:
                    rejected[sid].add(reason)
                else:
                    candidates[arm].setdefault(sid, Candidate(d, clean, 'regenerate', name))
        kept = specs.keys() & candidates[arm].keys()
        yields.append(dict(launch=name, arm=arm, submitted=len(specs), raw_candidates=len(raw_keys),
                           cleaned_candidates=len(clean_rows), launch_filter_kept=read_json(clean.parent / 'eval.json')['specs_kept'],
                           p2_filter_kept=len(passed_filter), kept=len(kept), yield_pct=100 * len(kept) / len(specs),
                           rejected_reasons=dict(Counter(reason for sid, reasons in rejected.items()
                                                       if sid not in kept for reason in reasons))))
        print(f'{name} kept {len(kept)}/{len(specs)}', flush=True)
    intended_noise = {sid for sid, row in plan.items() if row['treatment'] == 'regenerate'}
    if intended_noise != set.union(*(ids for arm, ids in submitted.items() if arm not in EARLY_ARMS)):
        raise ValueError('A3 and launch noise assignments disagree')
    if {(arm, sid) for arm in EARLY_ARMS for sid in submitted[arm]} != b1_specs.keys():
        raise ValueError('A3 and B1 early submissions disagree')
    return candidates, submitted, yields, inputs


def replay_assignments(reused):
    keys = ('level', 'policy', 'seed', 'delay_s', 'protect_words', 'confusions')
    for sid, row in reused.items():
        noise = row['asr_noise']
        yield sid, noise if noise.get('source') == a3.REAL else {k: noise[k] for k in keys if k in noise}


def load_reuse(root, replay, plan):
    consolidated_path = root / 'reused_streaming.jsonl'
    inputs = {consolidated_path}
    consolidated = by_id(mix.rows(consolidated_path))
    expected = {sid for sid, row in plan.items() if row['treatment'] == 'reuse'}
    if consolidated.keys() != expected:
        raise ValueError('A3 selected reuse IDs disagree with the plan')
    verification = {}
    paths = {}
    for source, name in ((a3.REAL, 'real_asr_reuse'), (a3.SIM, 'simulated_light_reuse')):
        path = root / name / 'streaming.jsonl'
        failure_path = path.with_name('ids_failed.jsonl')
        inputs.update((path, failure_path))
        accepted = by_id(mix.rows(path))
        failures = by_id(mix.rows(failure_path))
        planned = {sid for sid in expected if plan[sid]['source'] == source}
        if (accepted.keys() & failures.keys() or planned != accepted.keys() & expected
                or any(accepted[sid] != consolidated[sid] for sid in planned)):
            raise ValueError(f'Reuse receipts disagree for {source}')
        rerouted = Counter()
        for sid in failures:
            row = plan[sid]
            if row['source'] != source or row['treatment'] not in {'regenerate', 'excluded'}:
                raise ValueError(f'Failed reuse row has an invalid route: {sid}')
            rerouted[row['treatment']] += 1
        verification[source] = dict(selected=len(planned), other_successes=len(accepted) - len(planned),
                                    failed=len(failures), failure_routes=dict(rerouted))
        paths.update(dict.fromkeys(planned, path))
    episode_path = replay / 'episodes.jsonl'
    replay_path = replay / 'streaming.jsonl'
    failure_path = replay / 'ids_failed.jsonl'
    inputs.update((episode_path, replay_path, failure_path))
    reconstructed = by_id(mix.rows(replay_path))
    records = indexed(mix.rows(episode_path), lambda d: d['spec']['id'])
    failures = by_id(mix.rows(failure_path))
    if reconstructed.keys() != records.keys() or records.keys() | failures.keys() != expected:
        raise ValueError('Unexpected CPU replay coverage')
    matched = {}
    mismatches = {sid: row['reason'] for sid, row in failures.items()}
    for sid, record in records.items():
        if reconstructed[sid] == consolidated[sid]:
            matched[sid] = Candidate(record, paths[sid], 'reuse')
        else:
            mismatches[sid] = 'render_mismatch'
    return matched, dict(sources=verification, matched=len(matched), replay_mismatches=mismatches), inputs


def cap_clarifications(candidates, plan, cap, seed):
    candidates = set(candidates)
    real = {sid for sid in candidates if plan[sid]['source'] == a3.REAL}
    sim = candidates - real
    priority = a3.ordered_ids(real, seed) + a3.ordered_ids(sim, seed)
    return set(priority[:cap])


def heard_question(spec):
    noise = spec['asr_noise']
    heard = noise.get('heard_text') or ''.join(t for _, t, filler in spec['units'] if not filler)
    return question(dict(spec, text=heard))


def rendered(source, candidate):
    record = candidate.record
    p = source['provenance']
    path = candidate.path
    # Replay receipts point to the rendered A3 row. The original source is also recorded below.
    ex = mix.stream_example(source['task'], p['source'], source['id'], dict(record, _mix_input=path), p['cell'],
                            candidate.treatment == 'reuse' and p['repaired'])
    r = mix.receipt('streaming', ex, path, source['question'], source['source_ids'],
                    [int(kind == 'reply') for kind in record['kinds']])
    r['think'] = mix.compact_mask([int(role == 'model' and kind == 'think')
                                  for role, kind in zip(record['roles'], record['kinds'])])
    r['frozen_input'] = source['input']
    r['frozen_provenance'] = p
    r['treatment'] = candidate.treatment
    if candidate.launch:
        r['launch'] = candidate.launch
    if candidate.spec.get('asr_noise'):
        ex['asr_noise'] = candidate.spec['asr_noise']
        r['heard_question'] = heard_question(candidate.spec)
    return ex, r


def rebuild_branch(ex, r, candidate, delay, tok):
    from rtstream.p3_data import branch_of

    branch, why = branch_of(candidate.record, tok, delay)
    if branch is None:
        return None, why
    ex_b = mix.branch_example(ex, branch)
    o = branch['branch']['o']
    suffix = len(ex_b['input_ids']) - o - 2 * delay
    reply = mix.expand_mask(r['reply'], len(ex['input_ids']))
    r_b = mix.receipt('branch', ex_b, candidate.path, reply=[0] * (o + 2 * delay) + reply[o:o + suffix])
    return (ex_b, r_b), None


def arm_patches(base_ids, common, early):
    if not common.keys() <= base_ids or not all(patch_.keys() <= base_ids for patch_ in early.values()):
        raise ValueError('Replacement would add an example')
    if any(common.keys() & patch_.keys() for patch_ in early.values()):
        raise ValueError('Noise and early treatments would overwrite one another')
    return {arm: common | patch_ for arm, patch_ in early.items()}


def verify_early_sources(frozen, wanted, stub_ids, arm_d_ids, tok):
    verdicts = {}
    speech = set()
    for ex, d in source_episodes(frozen, wanted):
        verdicts[ex['id']] = early_verdict(d, tok)
        if d['spec']['kind'] == 'speech':
            speech.add(ex['id'])
    if {sid for sid, v in verdicts.items() if v == 'content'} != stub_ids:
        raise ValueError('Live B1 verdicts disagree with the recorded content IDs')
    if any(verdicts[sid] == 'none' for sid in arm_d_ids):
        raise ValueError('A submitted arm D source did not open early')
    return verdicts, speech


def manual_exclusions(base_manifest):
    keys, lists = set(), []
    for path in (P2V2_EXCLUSIONS, P3V3_EXCLUSIONS):
        metadata, entries = load_manual(path)
        if path == P2V2_EXCLUSIONS and metadata['sha256'] != base_manifest['manual_exclusions']['sha256']:
            raise ValueError(f'P2v2 manual exclusions differ from the frozen manifest: {path}')
        rows = [r for by_key in entries.values() for r in by_key.values()]
        keys.update((r['kind'], r['id']) for r in rows)
        keys.update(('branch', r['id'] + '#branch') for r in rows if r['kind'] == 'streaming')
        lists.append(dict(metadata, entries=rows))
    return keys, lists


def arm_drops(manual, unresolved):
    common = dict.fromkeys(manual, 'manual_exclusion')
    return {arm: {('streaming', sid): reason for sid, reason in missing.items()} | common
            for arm, missing in unresolved.items()}


def choose_candidates(plan, reuse, regen, submitted, frozen_early, branches, cap, seed, tok, noise_gate):
    excluded = {sid for sid, row in plan.items() if row['treatment'] == 'excluded'}
    reserved = submitted['stub'] | submitted['arm_d']
    noise, early = {}, {arm: {} for arm in ('S', 'D')}
    fallbacks = {}
    contamination_fallbacks = {}
    for sid, row in plan.items():
        treatment = row['treatment']
        if treatment not in {'reuse', 'regenerate'}:
            continue
        candidate = reuse.get(sid) if treatment == 'reuse' else regen[row['level']].get(sid)
        why = None
        if candidate is None:
            why = 'replay_verification' if treatment == 'reuse' else 'teacher_yield'
        elif sid in reserved:
            why = 'overlaps_early_treatment'
        else:
            original = frozen_early[sid]
            realized = early_verdict(candidate.record, tok)
            if original != realized or (original != 'none' and treatment == 'regenerate'):
                why = 'would_change_frozen_early_opening'
            elif hits := noise_gate(sid, candidate):
                why = 'contamination'
                contamination_fallbacks[sid] = hits
            elif sid in branches:
                from rtstream.p3_data import branch_of

                _, branch_failure = branch_of(candidate.record, tok, branches[sid])
                if branch_failure != 'ok':
                    why = 'branch_' + branch_failure
        if why:
            fallbacks[sid] = why
        else:
            noise[sid] = candidate
    clarification_eligible = {sid for sid in noise if plan[sid]['level'] == 'cant_tell'}
    chosen = cap_clarifications(clarification_eligible, plan, cap, seed)
    for sid in clarification_eligible - chosen:
        del noise[sid]
        fallbacks[sid] = 'clarification_cap'
    unresolved = {}
    for label, category in (('S', 'stub'), ('D', 'arm_d')):
        missing = {}
        for sid in submitted[category]:
            if label == 'S' and sid in excluded:
                missing[sid] = 'excluded_clean_source'
            elif sid in regen[category]:
                early[label][sid] = regen[category][sid]
            else:
                missing[sid] = 'teacher_yield'
        unresolved[label] = missing
    return noise, early, fallbacks, unresolved, clarification_eligible, contamination_fallbacks


def write_arm(out, base, patches, receipts, branch_patches, dependency_paths, base_manifest, storage, *, dropped=None):
    out.mkdir()
    dropped = {} if dropped is None else dropped
    written_receipts = {key: r for key, r in receipts.items() if key not in dropped}
    stats = defaultdict(Counter)
    cells = Counter()
    for kind, filename in mix.KINDS.items():
        def stream():
            for original in mix.rows(base / filename):
                sid = original['id']
                if (kind, sid) in dropped:
                    continue
                change = (patches if kind == 'streaming' else branch_patches if kind == 'branch' else {}).get(sid)
                ex = original
                if change:
                    ex, written_receipts[kind, sid] = change
                p = ex['provenance']
                count = stats[kind, ex['task'], p['source']]
                count.update(examples=1, tokens=len(ex['input_ids']), model_tokens=sum(ex['model']))
                cells[kind, p['cell'], ex['task'], p['source']] += 1
                yield ex
        mix.write_rows(out / filename, stream())
    mix.write_rows(out / 'selection_ids.jsonl', written_receipts.values())
    with (out / 'train.jsonl').open('xb') as combined:
        for name in mix.KINDS.values():
            with (out / name).open('rb') as part:
                shutil.copyfileobj(part, combined)
    counts = [dict(kind=kind, task=task, source=source, **stats[kind, task, source])
              for kind in mix.KINDS for k, task, source in sorted(stats) if k == kind]
    totals = {key: sum(c[key] for c in counts) for key in ('examples', 'tokens', 'model_tokens')}
    frozen = storage / strip_think_box.EXPORT
    output_names = [*mix.KINDS.values(), 'train.jsonl', 'selection_ids.jsonl']
    if (frozen / '_selection').is_dir():
        shutil.copytree(frozen / '_selection', out / '_selection')
        output_names.extend(str(path.relative_to(out)) for path in (out / '_selection').rglob('*.json*'))
    code = [str(Path(__file__).with_name(name).resolve()) for name in
            ('p3v3_mix_export.py', 'p3v3_mix_gate.py', 'strip_think_box.py', 'mix_export_eval.py')]
    manifest = dict(base_manifest, counts=counts, totals=totals, frozen_export=str(frozen),
                    v3_drops=[dict(kind=k, id=sid, reason=dropped[k, sid])
                              for k, sid in sorted(receipts.keys() & dropped.keys())],
                    by_cell=[dict(kind=k, cell=c, task=t, source=s, examples=n)
                             for (k, c, t, s), n in sorted(cells.items())],
                    box_stripped_base=str(base), base_code_commit=base_manifest.get('code_commit'),
                    code_commit=mix.code_commit(),
                    assembler_source={path: mix.sha256(path) for path in code},
                    inputs=base_manifest['inputs'] | dependency_paths,
                    outputs={name: mix.sha256(out / name) for name in output_names})
    mix.write_json(out / 'manifest.json', manifest)
    return manifest


def sft_command(storage, output, arm):
    return (f'set -euo pipefail\nsource scripts/lib.sh\n'
            f'PYTHONPATH=. CUDA_VISIBLE_DEVICES="${{GPU_{arm}:?assign one GPU}}" '
            '"${TRAIN_PYTHON:-python}" -m smodel.train \\\n'
            f'  --p2_examples {output}/arm_{arm}/train.jsonl --model {storage}/runs/rt_base_markers \\\n'
            f'  --out {storage}/runs/rt_p3/sft_P3v3_{arm}_s0 --layout event --max_len {MAX_LEN} \\\n'
            '  --epochs 3 --micro_batch 8 --global_batch 64 --backbone_lr 1e-5 --head_lr 1e-5 \\\n'
            '  --warmup_ratio 0.1 --lr_scheduler cosine --weight_decay 1e-4 --max_grad_norm 0.5 --seed 0 --workers 2')


def verify_sft_loader(storage, train_path, examples):
    code = ('import json, sys\nfrom smodel.train import P2Dataset\n'
            'ds = P2Dataset(sys.argv[1], int(sys.argv[2]))\n'
            'print(json.dumps(dict(examples=len(ds), dropped=ds.dropped, max_length=max(ds.lengths))))')
    result = json.loads(subprocess.check_output([rtpaths.train_python(), '-c', code,
                                                 train_path, str(MAX_LEN)], text=True))
    if result['examples'] != examples or result['dropped']:
        raise ValueError(f'SFT loader membership mismatch for {train_path}: {result}')
    return dict(result, max_len=MAX_LEN)


def speech_report(plan, noise, planned, fallbacks, speech):
    denominator = len(speech)
    levels = Counter(plan[sid]['level'] for sid in noise)
    levels['clean'] = denominator - len(noise)
    planned_counts = planned['projected_kept_counts']
    shares = {level: dict(realized=levels[level], realized_pct=round(100 * levels[level] / denominator, 3),
                          projected=planned_counts[level], projected_pct=pct,
                          delta_pp=round(100 * levels[level] / denominator - pct, 3))
              for level, pct in planned['projected_speech_percent'].items()}
    groups = defaultdict(Counter)
    for sid, row in plan.items():
        keys = (row['level'], row['source'] or 'none', row['treatment']), (row['cell'], row['task'])
        for key in keys:
            c = groups[key]
            c['planned'] += 1
            if sid not in speech:
                c['dropped'] += 1
                continue
            c['used_noise'] += sid in noise
            c['clean'] += sid not in noise
            if sid in fallbacks:
                c[fallbacks[sid]] += 1
    by_treatment = [dict(level=l, source=s, treatment=t, speech_pct=round(100 * c['used_noise'] / denominator, 3), **c)
                    for (l, s, t), c in sorted((k, c) for k, c in groups.items() if len(k) == 3)]
    by_cell = [dict(cell=cell, task=task, **c)
               for (cell, task), c in sorted((k, c) for k, c in groups.items() if len(k) == 2)]
    actual = Counter((plan[sid]['source'], plan[sid]['treatment']) for sid in noise)
    actual['none', 'clean'] = levels['clean']
    return dict(denominator=denominator, off_plan_clean_ids=sorted(speech - plan.keys()),
                levels=shares, by_treatment=by_treatment, by_cell=by_cell,
                realized_by_source_treatment=[dict(source=s, treatment=t, count=n, speech_pct=100 * n / denominator)
                                              for (s, t), n in sorted(actual.items())],
                by_cell_level=[dict(cell=c, task=t, level=l, source=s, treatment=tr, count=n)
                               for (c, t, l, s, tr), n in sorted(Counter(
                                   (r['cell'], r['task'], r['level'], r['source'], r['treatment'])
                                   for sid, r in plan.items() if sid in noise).items())])


def run(storage, out, replay, math_arrow):
    p3v3 = storage / 'runs/p3v3'
    root = p3v3 / 'a3/medium_fallback'
    frozen = storage / strip_think_box.EXPORT
    base = p3v3 / 'regen/think_strip/final'
    base_manifest = read_json(frozen / 'manifest.json')
    manual, manual_lists = manual_exclusions(base_manifest)
    planned = read_json(root / 'assembly_report.json')
    plan = by_id(mix.rows(root / 'assignments.jsonl'))
    if planned['speech_episodes'] != len(plan) or Path(planned['frozen_export']) != frozen:
        raise ValueError('A3 assembly report disagrees with assignments')
    receipts = indexed(mix.rows(base / 'selection_ids.jsonl'), lambda r: (r['kind'], r['id']))
    frozen_receipts = indexed(mix.rows(frozen / 'selection_ids.jsonl'), lambda r: (r['kind'], r['id']))
    if frozen_receipts.keys() != receipts.keys():
        raise ValueError('B5 base changed the frozen selection')
    frozen_stream = {sid: r for (kind, sid), r in frozen_receipts.items() if kind == 'streaming'}
    branches = {sid.removesuffix('#branch'): r['branch']['delay_s'] for (kind, sid), r in receipts.items()
                if kind == 'branch'}
    for key, original in frozen_receipts.items():
        if any(original.get(k) != receipts[key].get(k) for k in ('provenance', 'input', 'question', 'source_ids')):
            raise ValueError(f'B5 source receipt changed for {key}')
    tok = load_tokenizer(storage)
    b1_dir = p3v3 / 'regen/specs_b1_accepted'
    regen, submitted, yields, inputs = launch_candidates(root, b1_dir, plan, frozen_stream, tok)
    reuse, reuse_report, reuse_inputs = load_reuse(root, replay, plan)
    stub_dir = Path(read_json(b1_dir / 'manifest.json')['stub_dir'])
    content_file, arm_d_file = (stub_dir / name for name in ('train_content_ids.jsonl', 'constraint_free_early_ids.jsonl'))
    stub_ids, arm_d_ids = (set(by_id(mix.rows(path))) for path in (content_file, arm_d_file))
    if stub_ids != submitted['stub'] or arm_d_ids != submitted['arm_d'] or len(arm_d_ids) != 144:
        raise ValueError('B1 launch lists disagree with the early-opening lists')
    print('Verifying frozen early-opening verdicts', flush=True)
    frozen_early, speech = verify_early_sources(frozen, frozen_stream.keys(), stub_ids, arm_d_ids, tok)
    if not plan.keys() <= speech:
        raise ValueError('A3 assigned noise to a non-speech source')
    garbled = {sid for sid, r in plan.items() if r['reason'] == 'garbled_instruction'}
    if len(garbled) != 597 or len(garbled) != planned['garbled_instructions']['count']:
        raise ValueError('Expected 597 garbled-instruction exclusions')
    frozen_garbled = {row['id']: row for row in mix.rows(frozen / mix.KINDS['streaming']) if row['id'] in garbled}
    if frozen_garbled != {row['id']: row for row in mix.rows(base / mix.KINDS['streaming']) if row['id'] in garbled}:
        raise ValueError('A garbled-instruction exclusion was changed in the B5 base')
    cap, seed = planned['cant_tell']['projected_kept'], planned['seed']
    index, eval_paths = build_eval_index(storage, math_arrow)
    reviews = load_accepted(REVIEWS)
    approved_pairs = load_response_approvals()

    def noise_gate(sid, candidate):
        return new_noise_hits(index, reviews, frozen_stream[sid], heard_question(candidate.spec), sid in branches,
                              approved_pairs)

    noise, early, fallbacks, unresolved, eligible, contamination_fallbacks = choose_candidates(
        plan, reuse, regen, submitted, frozen_early, branches, cap, seed, tok, noise_gate)
    dropped = arm_drops(manual, unresolved)
    d_a3_exclusions = {sid for sid in arm_d_ids if plan.get(sid, {}).get('treatment') == 'excluded'}
    selections = arm_patches(frozen_stream.keys(), noise, early)
    if garbled & noise.keys() or (stub_ids | arm_d_ids) & branches.keys():
        raise ValueError('Garbled noise or an early recovery branch entered the replacements')
    print('Selected replacements', {arm: len(v) for arm, v in selections.items()}, flush=True)
    inputs.update(reuse_inputs | eval_paths | {P2V2_EXCLUSIONS, P3V3_EXCLUSIONS, RESPONSE_APPROVALS,
                  root / 'assignments.jsonl', root / 'assembly_report.json',
                  root / 'garbled_instructions.jsonl', content_file, arm_d_file, base / 'verification.json',
                  *(base / name for name in (*mix.KINDS.values(), 'selection_ids.jsonl')),
                  *(frozen / name for name in (*mix.KINDS.values(), 'selection_ids.jsonl', 'manifest.json')),
                  Path(__file__).resolve(), Path(__file__).with_name('p3v3_mix_gate.py').resolve()})
    dependency_paths = {str(path): mix.fingerprint(path) for path in sorted(inputs)}
    for name in (*mix.KINDS.values(), 'selection_ids.jsonl'):
        if dependency_paths[str(frozen / name)]['sha256'] != base_manifest['outputs'][name]:
            raise ValueError(f'Frozen input hash mismatch in {name}')
    common, updated_branches, stripped = {}, {}, Counter()
    for sid, candidate in noise.items():
        ex, r = rendered(frozen_stream[sid], candidate)
        if sid in branches:
            updated_branch, why = rebuild_branch(ex, r, candidate, branches[sid], tok)
            if why is not None:
                raise ValueError(f'{sid}: branch validation changed: {why}')
        else:
            updated_branch = None
        pair, branch_pair, count = strip_think_box.reclean_pair((ex, r), updated_branch, tok)
        common[sid] = pair
        stripped[candidate.treatment] += count
        if branch_pair:
            updated_branches[branch_pair[0]['id']] = branch_pair
    arms, usage = {}, Counter()
    for arm, patch_ in early.items():
        arm_dropped = dropped[arm]
        stream_ids = frozen_stream.keys() - {sid for kind, sid in arm_dropped if kind == 'streaming'}
        changes = {sid: pair for sid, pair in common.items() if sid in stream_ids}
        for sid, candidate in patch_.items():
            if sid not in stream_ids:
                continue
            pair, _, count = strip_think_box.reclean_pair(rendered(frozen_stream[sid], candidate), None, tok)
            changes[sid] = pair
            stripped[f'arm_{arm}'] += count
        usage.update(c.launch for sid, c in selections[arm].items() if c.launch and sid in stream_ids)
        dest = out / f'arm_{arm}'
        manifest = write_arm(dest, base, changes, receipts, updated_branches, dependency_paths, base_manifest, storage,
                             dropped=arm_dropped)
        gates = audit(dest, frozen_receipts, manifest, tok, index, MAX_LEN, dropped=arm_dropped.keys(), manual=manual,
                      approved_pairs=approved_pairs)
        examples = manifest['totals']['examples']
        if examples != base_manifest['totals']['examples'] - len(frozen_receipts.keys() & arm_dropped.keys()):
            raise ValueError(f'Unexpected example count for arm {arm}')
        verdicts = Counter(dict.fromkeys(VERDICTS, 0))
        # B5 edits only thinking tokens. Each emitted stream keeps the B1 verdict of its source record.
        for sid in stream_ids:
            candidate = selections[arm].get(sid)
            verdicts[early_verdict(candidate.record, tok) if candidate else frozen_early[sid]] += 1
        if (sum(verdicts.values()) != sum(c['examples'] for c in manifest['counts'] if c['kind'] == 'streaming')
                or (arm == 'S' and verdicts['content'])):
            raise ValueError(f'Unexpected B1 verdicts for arm {arm}: {verdicts}')
        loader = verify_sft_loader(storage, dest / 'train.jsonl', examples)
        print(f'Arm {arm}: {examples} examples, B1 {dict(verdicts)}, gates {gates["failures"]}, loader {loader}', flush=True)
        garbled_rewrites = garbled & stream_ids & patch_.keys()
        arms[arm] = dict(examples=examples, gates=gates, early_openings=dict(verdicts), sft_loader=loader,
                         garbled_instructions=dict(frozen_clean=len((garbled & stream_ids) - garbled_rewrites),
                                                   clean_rewrites=len(garbled_rewrites), dropped=len(garbled - stream_ids)),
                         by_cell=manifest['by_cell'], speech=speech_report(plan, noise.keys() & stream_ids, planned,
                                                                          fallbacks, speech & stream_ids),
                         sft_command=sft_command(storage, out, arm), gpu_hours=[3.3, 3.6])
    diff = audit_diff(out, stub_ids | arm_d_ids, dropped=dropped)
    for job in yields:
        job['used_S_and_D_total'] = usage[job['launch']]
    eligible_split = Counter(plan[sid]['source'] for sid in eligible)
    kept_split = Counter(plan[sid]['source'] for sid in noise if plan[sid]['level'] == 'cant_tell')
    report = dict(arms=arms, diff=diff, yields=yields,
                  contamination_fallbacks=contamination_fallbacks,
                  excluded_contamination_ids=sorted({sid for arm in arms.values()
                                                    for sid in arm['gates']['excluded_contamination_ids']}),
                  manual_exclusions=dict(lists=manual_lists, dropped_from_base=sorted(frozen_receipts.keys() & manual)),
                  response_approved_pairs=dict(path=str(RESPONSE_APPROVALS), count=len(approved_pairs)),
                  fallbacks=fallbacks, replay=reuse_report, garbled_instructions=dict(count=len(garbled)),
                  thinking_box_reclean=dict(base=read_json(base / 'summary.json'),
                  replacements=dict(stripped)), cant_tell=dict(cap=cap, seed=seed, submitted=planned['cant_tell'],
                  teacher_keep_split=dict(Counter(plan[sid]['source'] for sid in regen['cant_tell'])),
                  eligible_split=dict(eligible_split), selected_split=dict(kept_split), selected=sum(kept_split.values()),
                  surplus=len(eligible) - sum(kept_split.values())), early=dict(original_content=len(stub_ids),
                  frozen_verdicts=dict(Counter(frozen_early.values())),
                  stub_kept=len(early['S']), arm_d_kept=len(early['D']), unresolved=unresolved,
                  d_draft_unresolved=dict(a3_excluded=sorted(d_a3_exclusions),
                                         teacher_yield=sorted(unresolved['D'].keys() - d_a3_exclusions),
                                         a3_excluded_rewritten=sorted(d_a3_exclusions & early['D'].keys()),
                                         a3_excluded_dropped=sorted(d_a3_exclusions & unresolved['D'].keys())),
                  the_144=dict(submitted_stub=len(arm_d_ids & stub_ids), original_stub=sorted(arm_d_ids - stub_ids),
                  stub_applied=len(arm_d_ids & early['S'].keys()), stub_unresolved=sorted(arm_d_ids & unresolved['S'].keys()),
                  arm_d_applied=len(early['D']))))
    report['ready'] = all(arm['gates']['ok'] for arm in arms.values())
    mix.write_json(out / 'report.json', report)
    (out / 'report.md').write_text(report_markdown(report))
    return report


def audit_diff(out, allowed, *, dropped=None):
    dropped = {arm: {} for arm in ('S', 'D')} if dropped is None else dropped
    shared_differences, only = [], {'S': [], 'D': []}

    def shared_rows(arm, kind, name):
        other = 'D' if arm == 'S' else 'S'
        only_here = dropped[other].keys() - dropped[arm].keys()
        for row in mix.rows(out / f'arm_{arm}' / name):
            key = kind, row['id']
            if key in dropped[arm]:
                raise ValueError(f'Unexpected S/D difference: dropped row {key} in arm {arm}')
            if key in only_here:
                only[arm].append(row['id'])
            else:
                yield row

    for kind, name in mix.KINDS.items():
        for s, d in zip(shared_rows('S', kind, name), shared_rows('D', kind, name), strict=True):
            if s['id'] != d['id'] or (s != d and (kind != 'streaming' or s['id'] not in allowed
                                                or s.get('asr_noise') != d.get('asr_noise'))):
                raise ValueError(f'Unexpected S/D difference in {kind}: {s["id"]}, {d["id"]}')
            if s != d:
                shared_differences.append(s['id'])
    differ = set(shared_differences) | set(only['S']) | set(only['D'])
    return dict(count=len(differ), ids=sorted(differ), shared_changed=len(shared_differences),
                s_only=sorted(only['S']), d_only=sorted(only['D']))


def main():
    storage = Path(rtpaths.root())
    root = storage / 'runs/p3v3/mix_v3'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--replay', type=Path, default=root / 'scratch/replay')
    parser.add_argument('--build-replay', action='store_true')
    parser.add_argument('--math-arrow', type=Path)
    parser.add_argument('--mixfix-specs', type=Path, help='apply the mix-fix selection to the published arm S')
    parser.add_argument('--mixfix-long-branches', action='store_true', help='add the frozen 5/8 s Dolly branches')
    parser.add_argument('--latecons', type=Path, help='append accepted late-constraint episodes to the fixed arm S')
    parser.add_argument('--timing-policy', type=Path, help='apply a B17 timing preparation directory to fixed arm S')
    parser.add_argument('--timing-resumed', type=Path, nargs='+', default=[])
    parser.add_argument('--timing-wait', type=Path)
    parser.add_argument('--timing-generated', type=Path, nargs='+', default=[])
    parser.add_argument('--timing-wait-labels', type=Path, nargs='+', default=[],
                        help='override the timing plan label files for wait rows')
    parser.add_argument('--timing-preview', action='store_true', help='gate the CPU rows with pending GPU rows excluded')
    parser.add_argument('--timing-splice', default='earliest', help='earliest, single, or sleep5_mix:P')
    parser.add_argument('--timing-sl-branches', action='store_true',
                        help='append masked recovery branches from trained sleeping listeners')
    parser.add_argument('--timing-boundary-open', type=float, metavar='CAP_S',
                        help='extend teacher thoughts to a sentence boundary by CAP_S after final R onset')
    parser.add_argument('--timing-boundary-trim', action='store_true',
                        help='replace unfinished thought tails with trained sleeps when no forward move fits')
    parser.add_argument('--timing-boundary-b29', action='store_true',
                        help='allow a tick for already-late openings and guard reply continuations')
    parser.add_argument('--timing-boundary-b30', action='store_true',
                        help='apply the final-R cap to the first trained post-R opening and use a contextual guard')
    parser.add_argument('--timing-unrun-ok', action='store_true',
                        help='drop the rows of resume jobs whose shard never ran (option 1)')
    parser.add_argument('--timing-no-wait', action='store_true',
                        help='build the timing mix without explicit-wait and check-in rows (arm W0)')
    args = parser.parse_args()
    if args.timing_boundary_b29 and not args.timing_boundary_trim:
        parser.error('--timing-boundary-b29 requires --timing-boundary-trim')
    if args.timing_boundary_b30 and not args.timing_boundary_trim:
        parser.error('--timing-boundary-b30 requires --timing-boundary-trim')
    if args.timing_boundary_b29 and args.timing_boundary_b30:
        parser.error('select one of --timing-boundary-b29 and --timing-boundary-b30')
    if args.timing_boundary_trim and args.timing_boundary_open is None:
        parser.error('--timing-boundary-trim requires --timing-boundary-open')
    if args.timing_boundary_open is not None and (not math.isfinite(args.timing_boundary_open)
                                                  or args.timing_boundary_open <= 0):
        parser.error('--timing-boundary-open requires a positive finite cap')
    if args.timing_policy is not None:
        from analysis.exp02 import mixfix_export
        from analysis.exp02.timing_policy import parse_splice

        try:
            parse_splice(args.timing_splice)
        except ValueError as exc:
            parser.error(str(exc))
        if (args.out is None or args.build_replay or args.mixfix_specs is not None or args.mixfix_long_branches
                or args.latecons is not None):
            parser.error('--timing-policy requires a new --out and starts from fixed arm S')
        if args.timing_wait_labels and args.timing_wait is None:
            parser.error('--timing-wait-labels requires --timing-wait')
        source = storage / 'runs/mixfix/fixed2/arm_S'
        dest = args.out / 'arm_S'
        tok = load_tokenizer(storage)
        originals = None
        with ExitStack() as stack:
            baseline = dest
            if args.timing_boundary_open is not None:
                from analysis.exp02 import timing_boundary

                if dest.exists():
                    parser.error('--timing-boundary-open requires a new output arm')
                scratch = Path(os.environ.get("TMPDIR") or rtpaths.tmp())
                scratch.mkdir(parents=True, exist_ok=True)
                baseline = Path(stack.enter_context(TemporaryDirectory(dir=scratch, prefix='timing_boundary_'))) / 'arm_S'
            manifest, report = mixfix_export.run(
                storage, source, baseline, tok=tok, timing_policy=args.timing_policy.resolve(),
                timing_resumed=[p.resolve() for p in args.timing_resumed],
                timing_wait=args.timing_wait.resolve() if args.timing_wait else None,
                timing_generated=[p.resolve() for p in args.timing_generated],
                timing_wait_labels=[p.resolve() for p in args.timing_wait_labels], timing_preview=args.timing_preview,
                timing_unrun_ok=args.timing_unrun_ok, timing_no_wait=args.timing_no_wait,
                timing_splice=args.timing_splice, timing_sl_branches=args.timing_sl_branches)
            if args.timing_boundary_open is not None:
                manifest, report['boundary_open'], originals = timing_boundary.apply(
                    baseline, dest, source, tok, args.timing_boundary_open, MAX_LEN,
                    trim=args.timing_boundary_trim, b29=args.timing_boundary_b29, b30=args.timing_boundary_b30)
        frozen = Path(manifest['frozen_export'])
        receipts = indexed(mix.rows(frozen / 'selection_ids.jsonl'), lambda r: (r['kind'], r['id']))
        selected = {(r['kind'], r['id']) for r in mix.rows(dest / 'selection_ids.jsonl')}
        manual, _ = manual_exclusions(read_json(frozen / 'manifest.json'))
        index, _ = build_eval_index(storage, args.math_arrow)
        report['gates'] = audit(dest, receipts, manifest, tok, index, MAX_LEN, dropped=receipts.keys() - selected,
                                manual=manual, approved_pairs=load_response_approvals(), boundary_originals=originals)
        report['sft_loader'] = verify_sft_loader(storage, dest / 'train.jsonl', manifest['totals']['examples'])
        mix.write_json(args.out / 'timing_export_report.json', report)
        print(json.dumps({k: report[k] for k in ('realised', 'other_drops', 'sft_loader')}
                         | {'gates_ok': report['gates']['ok'], 'failures': report['gates']['failures']}), flush=True)
        if not report['gates']['ok']:
            raise SystemExit(1)
        return
    if (args.timing_resumed or args.timing_wait or args.timing_generated or args.timing_wait_labels or args.timing_preview
            or args.timing_unrun_ok or args.timing_no_wait or args.timing_splice != 'earliest'
            or args.timing_sl_branches or args.timing_boundary_open is not None):
        parser.error('timing inputs require --timing-policy')
    if args.latecons is not None:
        from analysis.exp02 import mixfix_export

        if args.out is None or args.build_replay or args.mixfix_specs is not None or args.mixfix_long_branches:
            parser.error('--latecons requires a new --out and uses the existing fixed arm S')
        source = storage / 'runs/mixfix/fixed2/arm_S'
        dest = args.out / 'arm_S'
        tok = load_tokenizer(storage)
        manifest, report = mixfix_export.run(storage, source, dest, latecons=args.latecons, tok=tok)
        frozen = Path(manifest['frozen_export'])
        frozen_receipts = indexed(mix.rows(frozen / 'selection_ids.jsonl'), lambda r: (r['kind'], r['id']))
        base_members = {(r['kind'], r['id']) for r in mix.rows(source / 'selection_ids.jsonl')}
        manual, _ = manual_exclusions(read_json(frozen / 'manifest.json'))
        index, _ = build_eval_index(storage, args.math_arrow)
        report['gates'] = audit(dest, frozen_receipts, manifest, tok, index, MAX_LEN,
                                dropped=frozen_receipts.keys() - base_members,
                                manual=manual, approved_pairs=load_response_approvals())
        report['sft_loader'] = verify_sft_loader(storage, dest / 'train.jsonl', manifest['totals']['examples'])
        mix.write_json(args.out / 'latecons_report.json', report)
        print(json.dumps(dict(added=report['added'], k_by_form=report['k_by_form'], ok=report['gates']['ok'],
                              failures=report['gates']['failures'], loader=report['sft_loader'])), flush=True)
        if not report['gates']['ok']:
            raise SystemExit(1)
        return
    if args.mixfix_specs is not None or args.mixfix_long_branches:
        from analysis.exp02 import mixfix_export

        if args.out is None or args.build_replay:
            parser.error('the mix fix requires a new --out and cannot build replay')
        args.out.mkdir(parents=True, exist_ok=True)
        dest = args.out / 'arm_S'
        manifest, report = mixfix_export.run(storage, root / 'final/arm_S', dest,
                                              spec_dir=args.mixfix_specs, long_branches=args.mixfix_long_branches)
        report['sft_loader'] = verify_sft_loader(storage, dest / 'train.jsonl', manifest['totals']['examples'])
        mix.write_json(args.out / 'mixfix_report.json', report)
        print(json.dumps({key: report[key] for key in ('selected', 'replaced', 'kept_original', 'long_branches',
                                                        'silences_over_5s')}), flush=True)
        return
    if args.build_replay:
        a3_dir = storage / 'runs/p3v3/a3/medium_fallback'
        reused = by_id(mix.rows(a3_dir / 'reused_streaming.jsonl'))
        args.replay.mkdir()
        noise_reuse.run(storage / strip_think_box.EXPORT, dict(replay_assignments(reused)), args.replay,
                        workers=2, save_episodes=True)
        return
    args.out = args.out or root / 'final'
    args.out.mkdir(parents=True, exist_ok=True)
    report = run(storage, args.out, args.replay, args.math_arrow)
    print(json.dumps(dict(ready=report['ready'], diff=report['diff']['count'],
                          arms={k: v['examples'] for k, v in report['arms'].items()})), flush=True)
    if not report['ready']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
