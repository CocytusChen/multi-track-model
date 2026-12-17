"""Integrity and contamination gates for the P3v3 replacement exports."""

from rtstream import paths as rtpaths

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from analysis.exp02 import mix_export as mix
from analysis.exp02.mix_export_eval import (EvalIndex, PARA_WHITELIST, chat_question, eval_items, hit_key, load_accepted,
                                            load_para_whitelist, normalize, question, source_ids)


REVIEWS = PARA_WHITELIST.with_name('contam_accepted_residual.jsonl')
RESPONSE_APPROVALS = REVIEWS.with_name('p3v3_response_approved_pairs.json')
# (mix fix): explicit re-keys of accepted residuals whose training text changed (constraint-free
# regeneration) or that sit on a new branch row of an accepted parent. Each entry names its original approval.
REKEYS = REVIEWS.with_name('contam_accepted_rekey.jsonl')
REKEY_FIELDS = {'id', 'kind', 'eval_set', 'eval_id', 'train_q', 'eval_q', 'reason', 'rekey_of'}


def load_rekeys(path, reviews):
    """key -> [entries]; every entry must re-key an existing accepted residual of the same eval item and text."""
    out = defaultdict(list)
    if not path.exists():
        return out
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            base = row.get('rekey_of') or {}
            base_key = (base.get('id'), base.get('eval_set'), base.get('eval_id'))
            ok = (row.keys() == REKEY_FIELDS and row['reason'] == 'mixfix_rekey'
                  and row['kind'] in ('streaming', 'branch') and base_key in reviews
                  and base_key[1:] == (row['eval_set'], row['eval_id'])
                  and reviews[base_key]['eval_q'] == row['eval_q']
                  and base_key[0] in (row['id'], row['id'].rsplit('#', 1)[0]))
            if not ok:
                raise ValueError(f'Invalid re-key in {path}: {row}')
            out[hit_key(row)].append(row)
    return out


def load_response_approvals(path=RESPONSE_APPROVALS):
    with path.open() as f:
        rows = json.load(f)['pairs']
    pairs = set()
    for row in rows:
        if (row.keys() != {'kind', 'id', 'eval_id'} or row['kind'] not in mix.KINDS
                or not isinstance(row['id'], str) or not row['id']
                or not isinstance(row['eval_id'], str) or not row['eval_id'].startswith('resp_bound_base/')
                or not row['eval_id'].rsplit('/', 1)[-1].startswith(('mid_reply_question-', 'repeat_request-'))):
            raise ValueError(f'Invalid bound response approval in {path}: {row}')
        pair = row['kind'], row['id'], 'response', row['eval_id']
        if pair in pairs:
            raise ValueError(f'Duplicate bound response approval in {path}: {pair}')
        pairs.add(pair)
    return pairs


def build_eval_index(storage, math_arrow=None):
    from scripts.p5_paired_check import CELLS, selected_specs

    p = storage / 'runs/p3v3'
    rt = storage / 'runs/rt_p3'
    paths = {'p1': rt / 'ood_probes/p1_release/specs_null_p1.jsonl',
             'ami': p / 'ami_heldout/specs_null_ami.jsonl',
             'response': p / 'resp_heldout/specs_resp_heldout_all.jsonl'}
    p3r = p / 'asr/p3r_fixed_20261202T161033Z'
    for cell in ('dolly', 'gsm8k', 'null'):
        for band in ('08', '12'):
            name = f'{cell}_p3rw{band}'
            paths[f'p3r/{name}'] = p3r / f'specs_{name}.jsonl'
    if math_arrow is None:
        pattern = 'HuggingFaceH4___math-500/*/*/*/math-500-test.arrow'
        roots = (rtpaths.datasets_cache(storage),)
        shards = {path.resolve() for root in roots for path in root.glob(pattern)}
        if len(shards) != 1:
            raise ValueError(f'Expected one local retention MATH-500 shard, found {sorted(shards)}')
        math_arrow = shards.pop()
    items = list(eval_items(storage, math_arrow=math_arrow))
    sources = {math_arrow, REVIEWS, PARA_WHITELIST, *paths.values(),
               rt / 'eval_specs/specs.jsonl', rt / 'null_remarks_checked/specs_null_heldout.jsonl',
               rt / 'null_remarks/specs_null_heldout.jsonl', *(rt / 'final_tests').glob('specs_wait*.jsonl'),
               *(rt / 'final_tests' / f'specs_ret_{n}.jsonl' for n in ('gsm8k', 'ifeval', 'math500', 't7')),
               *(storage / 'data/stage_b' / f'general_{s}.jsonl' for s in ('train', 'eval')),
               storage / 'data/t7/null_items.jsonl', storage / 'data/cf/gsm8k_test/groups.jsonl',
               storage / 'data/cf/t7/groups.jsonl'}
    for name, path in paths.items():
        count = 0
        for spec in mix.rows(path):
            ids = source_ids(spec) | {spec['id']}
            if spec.get('base_spec_id'):
                ids.add(spec['base_spec_id'])
            text = question(spec)
            items.append((name, spec['id'], text, ids))
            heard = (spec.get('asr_noise') or {}).get('heard_text')
            if heard:
                other = question(dict(spec, text=heard))
                if normalize(other) != normalize(text):
                    items.append((f'{name}/heard', spec['id'], other, ids))
            count += 1
        if not count:
            raise ValueError(f'Empty eval set {path}')
    for cell, (path, _, _) in CELLS.items():
        sources.add(storage / 'runs' / path)
        for spec in selected_specs(storage / 'runs', cell):
            items.append((f'paired_check/{cell}', spec['id'], question(spec), source_ids(spec) | {spec['id']}))
    return EvalIndex(items, load_para_whitelist()), sources


def contamination_hits(index, reviews, sid, kind, texts, source, approved_pairs=frozenset(), rekeys=None, *,
                       residual_parent=None, response_parent=None):
    hits = {}
    for text in dict.fromkeys(texts):
        for hit in index.hits(sid, kind, text, source):
            key = hit_key(hit)
            residual_key = (residual_parent, *key[1:]) if residual_parent is not None else key
            review = reviews.get(residual_key)
            if (kind, *key) in approved_pairs:
                approval = 'response_pair'
            elif response_parent is not None and ('streaming', response_parent, *key[1:]) in approved_pairs:
                approval = 'response_pair'
                hit['response_approval_parent'] = response_parent
            elif (review is not None and hit.keys().isdisjoint({'source_ids', 'exact'})
                  and all(review[k] == hit[k] for k in ('kind', 'train_q', 'eval_q'))):
                approval = 'p2v2_residual'
            elif (rekeys and hit.keys().isdisjoint({'source_ids', 'exact'})
                  and any(all(r[k] == hit[k] for k in ('kind', 'train_q', 'eval_q'))
                          for r in rekeys.get(residual_key, ()))):
                approval = 'p2v2_residual'
                hit['rekey'] = True
            else:
                approval = None
            hit['approval'] = approval
            if residual_parent is not None and approval == 'p2v2_residual':
                hit['residual_parent'] = residual_parent
            approved = approval is not None
            hit['accepted'] = approved
            if key not in hits:
                hits[key] = hit
            elif not approved:
                # Preserve all evidence when both the source text and heard text hit the same item.
                first = hits[key]
                first['accepted'] = False
                first['approval'] = None
                for field in ('source_ids', 'residual_13grams'):
                    if field in hit:
                        first[field] = sorted(set(first.get(field, ())) | set(hit[field]))
                if 'exact' in hit:
                    first['exact'] = hit['exact']
                if hit['train_q'] != first['train_q']:
                    first['alternate_train_q'] = hit['train_q']
    return hits.values()


def new_noise_hits(index, reviews, origin, heard, has_branch, approved_pairs=frozenset(), rekeys=None):
    clean = origin['question']
    if heard == clean:
        return []
    sid, source = origin['id'], origin['source_ids']
    targets = [('streaming', sid)]
    if has_branch:
        targets.append(('branch', f'{sid}#branch'))
    introduced = []
    for kind, target in targets:
        existing = {hit_key(h) for h in contamination_hits(index, reviews, target, kind, [clean], source, approved_pairs, rekeys)
                    if not h['accepted']}
        introduced.extend(h for h in contamination_hits(index, reviews, target, kind, [clean, heard], source, approved_pairs, rekeys)
                          if not h['accepted'] and hit_key(h) not in existing)
    return introduced


def box_gate(ids, origin, stop, tok, control):
    return mix.thought_text(ids, origin, stop, tok, control).count(r'\boxed')


def replacement_provenance(kind, ex, r, origin, frozen, manifest):
    p = ex.get('provenance', {})
    if (p != r['provenance'] or not mix.PROVENANCE <= p.keys() or p['task'] != ex['task']
            or any(p[key] != frozen['provenance'][key] for key in ('source', 'cell', 'spec_id', 'task'))
            or r['input'] not in manifest['inputs'] or Path(r['input']).parent != Path(p['clean_dir'])
            or any(type(p[k]) is not int or p[k] < 0 for k in ('round', 'cand')) or type(p['repaired']) is not bool):
        return False
    if kind == 'streaming':
        return (ex['id'] == p['spec_id'] and ex['round'] == p['round'] and p['branch'] is False
                and r['frozen_input'] == frozen['input'] and r['frozen_provenance'] == frozen['provenance']
                and r['question'] == frozen['question'] and r['source_ids'] == frozen['source_ids'])
    return (kind == 'branch' and ex['id'] == p['spec_id'] + '#branch' and r['input'] == origin['input']
            and ex['branch'] == r['branch'] and p['branch'] == frozen['provenance']['branch']
            and p == dict(origin['provenance'], branch=p['branch']))


def added_branch_provenance(ex, receipt, origin, manifest, delay):
    p = ex.get('provenance')
    branch = ex.get('branch', {})
    return (origin is not None and ex['id'] == origin['id'] + '#branch_long' and ex['task'] == 'dolly'
            and p == receipt['provenance'] == dict(origin['provenance'], branch=delay)
            and receipt['input'] == origin['input'] and receipt['input'] in manifest['inputs']
            and branch == receipt['branch'] and branch.get('mixfix_long') is True
            and branch.get('delay_s') == delay and mix.branch_delay_valid(branch))


def latecons_provenance(ex, receipt, parent, frozen_parent, manifest):
    p = ex.get('provenance', {})
    if not parent or not frozen_parent or not mix.PROVENANCE <= p.keys() or p != receipt['provenance']:
        return False
    sid = parent['id']
    return (ex['id'] == sid + '#latecons' and p['spec_id'] == sid
            and ex['task'] == receipt['task'] == p['task'] == parent['task'] == 'dolly'
            and all(p[k] == frozen_parent['provenance'][k] for k in ('source', 'cell', 'spec_id', 'task'))
            and ex['round'] == p['round'] and all(type(p[k]) is int and p[k] >= 0 for k in ('round', 'cand'))
            and p['branch'] is False and p['repaired'] is False and receipt.get('treatment') == 'latecons'
            and receipt['input'] == manifest['latecons']['input'] and receipt['input'] in manifest['inputs']
            and Path(receipt['input']).parent == Path(p['clean_dir'])
            and receipt['frozen_input'] == parent['input'] and receipt['frozen_provenance'] == parent['provenance']
            and receipt['question'] == parent['question'] == frozen_parent['question']
            and receipt['source_ids'] == parent['source_ids'] == frozen_parent['source_ids'])


def timing_provenance(ex, receipt, old, manifest, wait_pairs):
    p = ex.get('provenance')
    timing = ex.get('timing_policy') or {}
    if (p != receipt['provenance'] or p['task'] != ex['task'] or timing != receipt.get('timing_policy')
            or receipt['input'] not in manifest['inputs'] or p['branch'] is not False
            or p['spec_id'] != ex['id'] or ex['round'] != p['round']):
        return False
    treatment = timing.get('treatment')
    if old is None:
        return (treatment in ('explicit_wait', 'checkin') and p['source'] == 'p3_wait'
                and p['cell'] == 'timing_wait' and Path(receipt['input']).parent == Path(p['clean_dir'])
                and wait_pairs.get(ex['id']) == (ex, receipt))
    if any(receipt.get(k) != old.get(k) for k in ('question', 'source_ids', 'heard_question', 'mixfix_question')):
        return False
    if trim := timing.get('null_trim'):
        suffix_len = max(0, 2 * len(trim['timers']) - 1)
        if not (ex['task'] == 'null' and ex['prompt_len'] < trim['keep']
                and len(ex['input_ids']) == trim['keep'] + suffix_len
                and 300 <= trim['end'] - trim['remark'] <= 395
                and trim['old_end'] - trim['remark'] >= 400):
            return False
    if treatment in ('retime_later', 'null_trim'):
        return receipt['input'] == old['input'] and p == old['provenance']
    if treatment == 'think_until_open':
        from .timing_export import follows_thought
        from .timing_policy import R_ID

        if not follows_thought(ex, receipt, R_ID):
            return False
    return (treatment in ('absorb', 'retime_earlier', 'think_until_open') and receipt['treatment'] == 'timing_policy'
            and Path(receipt['input']).parent == Path(p['clean_dir'])
            and receipt['frozen_input'] == old['input'] and receipt['frozen_provenance'] == old['provenance'])


def audit(out, frozen, manifest, tok, index, max_len, *, dropped=frozenset(), manual=frozenset(),
          approved_pairs=frozenset(), branch_reference=None, boundary_originals=None):
    import torch
    from rtstream import p2_filter, p3_data
    from rtstream.format import Ids, TS_IDS
    from smodel.masks import single_collate

    torch.set_num_threads(1)
    added = tok.get_added_vocab()
    control = {i for t, i in added.items() if t.startswith('<|rt_')}
    markers = ({i for t, i in added.items() if t.startswith(p3_data.ENV_PREFIXES)},
               {i for t, i in added.items() if t.startswith('<|rt_sleep')}, control)
    branch_markers = tuple(tok.convert_tokens_to_ids(t) for t in ('<|rt_r|>', '<|rt_sleep_5|>', '<|rt_wake_5|>'))
    short_ids = Ids.of(tok) if branch_reference is not None else None
    turnstate = "turnstate" in manifest
    if turnstate:
        from .turnstate_gate import original_example
    reviews = load_accepted(REVIEWS)
    rekeys = load_rekeys(REKEYS, reviews)
    selected = {}
    failures, details = Counter(), defaultdict(list)
    stats, counts, hits = {}, defaultdict(Counter), []
    boxes = dict(thinking=mix.box_counts(), reply=mix.box_counts())
    d2, repairs = mix.repair_index(manifest)

    def fail(reason, sid):
        failures[reason] += 1
        if len(details[reason]) < 10:
            details[reason].append(sid)

    for r in mix.rows(out / 'selection_ids.jsonl'):
        key = r['kind'], r['id']
        if key in selected:
            fail('duplicate_receipt', key)
        selected[key] = r
    long_branches = {('branch', sid): delay for sid, delay in manifest.get('mixfix', {}).get('long_branches', {}).items()}
    latecons = {('streaming', sid) for sid in manifest.get('latecons', {}).get('ids', ())}
    timing = manifest.get('timing_policy', {})
    boundary_originals = boundary_originals or {}
    timing_added = {('streaming', sid) for sid in timing.get('added', ())}
    timing_replaced = {('streaming', sid) for sid in timing.get('replaced', ())}
    sl_config = timing.get('sleeping_listener_branches', {})
    sl_branches = {('branch', sid): delay for sid, delay in sl_config.get('delays', {}).items()}
    if sl_branches:
        from .timing_diag import input_phase, markers as diag_markers
        from .timing_export import sl_branch_delay, sl_branch_splice

        sl_markers = dict(diag_markers(tok), sleep5=branch_markers[1], wake5=branch_markers[2])
    timing_base, timing_parents = {}, {}
    wait_pairs = {}
    if timing:
        source = Path(timing['source'])
        source_manifest = (source / 'manifest.json').read_bytes()
        if (hashlib.sha256(source_manifest).hexdigest() != timing['source_manifest_sha256']
                or timing['rekeys'] != str(REKEYS)):
            fail('timing_source', source)
        timing_base = {(r['kind'], r['id']): r for r in mix.rows(Path(timing['source_receipts']))}
        excluded = {('branch', sid) for sid in timing.get('dropped_branches', ())}
        original = {key for key in timing_base if key[0] == 'branch'}
        retained = {key for key in selected if key[0] == 'branch'}
        if (not excluded <= original or original & sl_branches.keys()
                or retained != (original - excluded) | sl_branches.keys()):
            fail('timing_branch_membership', 'selection_ids.jsonl')
        source_branches = source / mix.KINDS['branch']
        expected, original_digest = hashlib.sha256(), hashlib.sha256()
        with source_branches.open('rb') as stream:
            for line in stream:
                original_digest.update(line)
                branch_key = ('branch', json.loads(line)['id']) if excluded or boundary_originals else None
                if branch_key in boundary_originals and json.loads(line) != boundary_originals[branch_key][0]:
                    fail('timing_branch_source', branch_key)
                if branch_key not in excluded and branch_key not in boundary_originals:
                    expected.update(line)
        if original_digest.hexdigest() != json.loads(source_manifest)['outputs'][source_branches.name]:
            fail('timing_branch_source', source_branches)
        if sl_branches or boundary_originals:
            retained_digest = hashlib.sha256()
            with (out / source_branches.name).open('rb') as stream:
                for line in stream:
                    branch_key = ('branch', json.loads(line)['id'])
                    if branch_key not in sl_branches and branch_key not in boundary_originals:
                        retained_digest.update(line)
            got = retained_digest.hexdigest()
        else:
            got = mix.sha256(out / source_branches.name)
        if got != expected.hexdigest():
            fail('timing_branch_bytes', source_branches)
        wanted = {sid.rsplit('#', 1)[0] for _, sid in retained - sl_branches.keys()}
        timing_parents = {row['id']: row for row in mix.rows(source / mix.KINDS['streaming']) if row['id'] in wanted}
        if timing_added and (wait := timing.get('wait')):
            from .timing_export import wait_rows
            from .timing_prepare import label_cache

            paths = [Path(p) for p in wait['labels']]
            labels, _ = label_cache(None, paths, threshold=wait['threshold'])
            pairs, inputs, _ = wait_rows(Path(wait['wait']), [Path(p) for p in wait['generated']], tok,
                                         labels=labels, seed=wait['seed'], threshold=wait['threshold'],
                                         only={sid for _, sid in timing_added})
            wait_pairs = {ex['id']: (ex, receipt) for ex, receipt in pairs}
            for path in inputs | set(paths):
                if manifest['inputs'].get(str(path)) != mix.fingerprint(path):
                    fail('timing_wait_input', str(path))
    expected_receipts = (frozen.keys() - dropped) | long_branches.keys() | latecons | timing_added | sl_branches.keys()
    if selected.keys() != expected_receipts:
        fail('frozen_receipt_membership', 'selection_ids.jsonl')
    if len(markers[0]) != 29 or len(markers[2]) != (44 if turnstate else 42):
        fail('marker_vocab', 'tokenizer')
    if mix.sha256(Path(manifest['tokenizer']['path']) / 'tokenizer.json') != manifest['tokenizer']['sha256']:
        fail('tokenizer_hash', manifest['tokenizer']['path'])
    seen, parents = set(), {}
    wanted_parents = {sid.rsplit('#', 1)[0] for kind, sid in (sl_branches if timing else selected) if kind == 'branch'}
    combined = hashlib.sha256()
    join_keys = ('RT_CLEAN5', 'RT_JOIN_DIGIT', 'RT_JOIN_LETTER', 'RT_PH_LEX')
    with patch.dict('os.environ', {key: manifest['env'].get(key) or '' for key in join_keys}):
        for kind, filename in mix.KINDS.items():
            metrics, lengths, batch = Counter(), [], []
            stream_boxes = dict(thinking=mix.box_counts(), reply=mix.box_counts())

            def check_batch():
                if not batch:
                    return
                collated = single_collate([item for _, item in batch], tok.pad_token_id)['labels']
                for i, (sid, item) in enumerate(batch):
                    labels = item['labels']
                    if collated[i, :len(labels)].tolist() != labels or (collated[i, len(labels):] != -100).any():
                        fail('collate_labels', sid)
                    metrics['collated'] += 1
                batch.clear()

            with (out / filename).open('rb') as f:
                for block in iter(lambda: f.read(1024 * 1024), b''):
                    combined.update(block)
            for ex in mix.rows(out / filename):
                sid, ids = ex['id'], ex['input_ids']
                key = kind, sid
                r = selected.get(key)
                if key in manual:
                    fail('manual_exclusion', key)
                if key in dropped:
                    fail('dropped_example', key)
                if key in seen or r is None or key not in expected_receipts:
                    fail('example_membership', key)
                    continue
                seen.add(key)
                base_ex, base_r = boundary_originals.get(key, (ex, r))
                if kind == 'streaming' and sid in wanted_parents:
                    parents[sid] = base_ex
                parent_id = sid.rsplit('#', 1)[0] if kind == 'branch' else sid
                origin = selected.get(('streaming', parent_id))
                if timing and kind == 'branch' and key not in sl_branches:
                    origin = timing_base.get(('streaming', parent_id))
                    if base_r != timing_base.get(key):
                        fail('timing_branch_receipt', key)
                base_origin = origin
                frozen_receipt = frozen.get(key)
                if branch_reference is not None and kind == 'branch':
                    reference = branch_reference[key]
                    b, old = ex['branch'], reference['branch']
                    delta = 2 * (len(p3_data.short_branch_timers(b['delay_ticks'])) - old['delay_s'])
                    changed = dict(reference, branch=b, provenance=dict(reference['provenance'], branch=b['delay_s']),
                                   model=[[i + delta, j + delta] for i, j in reference['model']],
                                   reply=[[i + delta, j + delta] for i, j in reference['reply']])
                    if r != changed or any(b[k] != old[k] for k in ('o', 'end')):
                        fail('branch_variant_receipt', key)
                    frozen_receipt = dict(frozen_receipt, provenance=dict(frozen_receipt['provenance'], branch=b['delay_s']))
                residual_parent = None
                response_parent = None
                if key in sl_branches:
                    parent = parents.get(parent_id)
                    base_origin = boundary_originals.get(('streaming', parent_id), (parent, origin))[1]
                    phase = input_phase(parent, sl_markers) if parent else None
                    delay = sl_branches[key]
                    valid = (origin is not None and origin['input'] in manifest['inputs'] and phase is not None
                             and phase[2] > 0 and phase[3] < 10 and type(delay) is int
                             and delay == sl_branch_delay(parent_id, sl_config['seed'])
                             and sl_branch_splice(parent, base_origin, phase[0], delay, sl_markers) == (base_ex, base_r))
                    metrics['sleeping_listener_branches_ok'] += valid
                    if valid:
                        response_parent = parent_id
                elif key in timing_added or key in timing_replaced:
                    old = timing_base.get(key)
                    valid = timing_provenance(base_ex, base_r, old, manifest, wait_pairs)
                    if key in timing_added and old is not None:
                        valid = False
                    if key in timing_replaced and old is None:
                        valid = False
                    if key in timing_added:
                        metrics['wait_policy_ok'] += valid
                        metrics['wait_retime_ok'] += bool(valid and ex['timing_policy']['final_opening']['treatment']
                                                        == 'retime_later')
                        metrics['wait_checkin_ok'] += bool(valid and ex['timing_policy']['treatment'] == 'checkin')
                elif key in latecons:
                    old_id = sid.removesuffix('#latecons')
                    parent_key = 'streaming', old_id
                    valid = latecons_provenance(ex, r, selected.get(parent_key), frozen.get(parent_key), manifest)
                    if valid:
                        residual_parent = old_id
                elif key in long_branches:
                    valid = added_branch_provenance(base_ex, base_r, origin, manifest, long_branches[key])
                elif origin and origin.get('treatment'):
                    valid = replacement_provenance(kind, base_ex, base_r, origin, frozen_receipt, manifest)
                else:
                    valid = (r['input'] == frozen_receipt['input'] and r['provenance'] == frozen_receipt['provenance']
                             and mix.verify_provenance(kind, base_ex, base_r, manifest, d2, repairs))
                if not valid:
                    fail('provenance', key)
                metrics['provenance_ok'] += valid
                metrics['examples'] += 1
                lengths.append(len(ids))
                if len(ids) > max_len:
                    fail('over_max_len', key)
                permitted_sleep_targets = ()
                if key in boundary_originals and kind == 'branch' and ex.get('boundary_edits'):
                    opens = [i for i in range(ex['prompt_len'], len(ids)) if ids[i] == branch_markers[0]]
                    permitted_sleep_targets = {i for edit in ex['boundary_edits'] if 'timers' in edit
                                               for point in (opens[edit['ordinal']],)
                                               for i in range(point - 2 * len(edit['timers']), point, 2)}
                lab, mask_failures = mix.check_mask(kind, ex, r, markers, permitted_sleep_targets=permitted_sleep_targets)
                for reason in mask_failures:
                    fail('mask_' + reason, key)
                if lab is not None:
                    batch.append((sid, dict(input_ids=ids, labels=lab)))
                    if len(batch) == 16:
                        check_batch()
                if kind == 'branch':
                    parent = (timing_parents if timing and key not in sl_branches else parents).get(parent_id)
                    branch_view, parent_view = base_ex, parent
                    if turnstate and parent is not None:
                        branch_view, parent_view = original_example(ex), original_example(parent)
                    if not mix.check_branch(branch_view, parent_view, branch_markers, short_ids):
                        fail('branch_splice', sid)
                    else:
                        metrics['branch_splices_ok'] += 1
                        count = box_gate(parent['input_ids'], base_origin, base_ex['branch']['o'], tok, control)
                        if count:
                            mix.add_box_count(stream_boxes['thinking'], sid, count)
                    reply = tok.decode([t for t, m in zip(ids, ex['model']) if m and (not turnstate or t not in TS_IDS)])
                elif kind == 'streaming':
                    count = box_gate(ids, r, len(ids), tok, control)
                    if count:
                        mix.add_box_count(stream_boxes['thinking'], sid, count)
                    reply_mask = mix.expand_mask(r['reply'], len(ids))
                    reply = p2_filter.stream_text(dict(ids=ids, kinds=['reply' if m else None for m in reply_mask]),
                                                  tok, 'reply')
                    think_mask = mix.expand_mask(r['think'], len(ids))
                    if any((rep or think) and not model or (rep and think)
                           for rep, think, model in zip(reply_mask, think_mask, ex['model'])):
                        fail('receipt_token_kind', key)
                if kind == 'chat':
                    texts = [chat_question(ex, tok)]
                    source = {sid.removeprefix('chat/')}
                else:
                    texts = [origin['question']]
                    source = set(origin['source_ids'])
                    if origin.get('heard_question'):
                        texts.append(origin['heard_question'])
                    if origin.get('mixfix_question'):
                        texts.append(origin['mixfix_question'])
                    if count := reply.count(r'\boxed'):
                        mix.add_box_count(stream_boxes['reply'], sid, count)
                    if p2_filter.cue_leak(reply):
                        fail('cue_leak', key)
                for hit in contamination_hits(index, reviews, sid, kind, texts, source, approved_pairs, rekeys,
                                              residual_parent=residual_parent, response_parent=response_parent):
                    hits.append(hit)
                    c = counts[hit['eval_set']]
                    c['hits'] += 1
                    c['source_id'] += 'source_ids' in hit
                    c['exact'] += 'exact' in hit
                    c['ngram13'] += 'residual_13grams' in hit
                    c['accepted_residual'] += hit['approval'] == 'p2v2_residual'
                    c['accepted_response_pair'] += hit['approval'] == 'response_pair'
                    if not hit['accepted']:
                        c['unapproved'] += 1
                        fail('contamination', (key, hit['eval_set'], hit['eval_id']))
            check_batch()
            for stream, bucket in stream_boxes.items():
                if bucket['occurrences']:
                    failures[f'{stream}_box'] += bucket['occurrences']
                    details[f'{stream}_box'].extend(bucket['first_ids'])
                    for sid in bucket['first_ids']:
                        if len(boxes[stream]['first_ids']) < 10:
                            boxes[stream]['first_ids'].append(sid)
                    for field in ('examples', 'occurrences'):
                        boxes[stream][field] += bucket[field]
            stats[kind] = dict(metrics, length=mix.distribution(lengths), boxes=stream_boxes)
    if selected.keys() != seen:
        fail('unmatched_receipt', len(selected.keys() - seen))
    if excluded_receipts := selected.keys() & manual:
        fail('manual_exclusion_receipts', sorted(excluded_receipts))
    if mix.sha256(out / 'train.jsonl') != combined.hexdigest():
        fail('train_concatenation', 'train.jsonl')
    for name, expected_hash in manifest['outputs'].items():
        if mix.sha256(out / name) != expected_hash:
            fail('output_hash', name)
    return dict(ok=not failures, failures=dict(failures), first_failures=dict(details), files=stats, boxes=boxes,
                receipts=dict(expected=len(expected_receipts), found=len(selected), matched=len(selected.keys() & seen)),
                excluded_contamination_ids=sorted({h['id'] for h in hits if (h['kind'], h['id']) in manual}),
                contamination={name: dict(eval_items=n, **{k: counts[name][k] for k in
                                   ('hits', 'source_id', 'exact', 'ngram13', 'accepted_residual',
                                    'accepted_response_pair', 'unapproved')})
                               for name, n in sorted(index.counts.items())}, contamination_hits=hits)


def report_markdown(report):
    arms, early = report['arms'], report['early']
    diff = report['diff']
    d = early['d_draft_unresolved']
    s_reasons = Counter(early['unresolved']['S'].values())
    lines = ['# P3v3 final SFT mix export', '',
             'Both arms passed the launch gates.' if report['ready'] else
             '**The launch gates failed.**', '',
             '| Arm | Total examples | Streaming examples | Content-committing | Stub | None |',
             '|---|---:|---:|---:|---:|---:|']
    for name, arm in arms.items():
        v = arm['early_openings']
        lines.append(f"| {name} | {arm['examples']:,} | {sum(v.values()):,} | {v['content']:,} | "
                     f"{v['stub']:,} | {v['none']:,} |")
    ct = report['cant_tell']
    garbled_s, garbled_d = (arms[k]['garbled_instructions'] for k in ('S', 'D'))
    lines.extend(['', f"S − D = {arms['S']['examples'] - arms['D']['examples']:+,} examples. "
                  f"There are {diff['count']:,} differing streaming IDs, including {diff['shared_changed']:,} with "
                  f"different contents, {len(diff['s_only']):,} present only in S, and {len(diff['d_only']):,} present only "
                  'in D. The full ID lists are in `report.json`.', '',
                  '## Early openings', '',
                  'The B1 checker classifies each retained streaming example by its pre-input-end spoken fragments. '
                  'Any content-committing fragment takes precedence over a stub. The B5 box strip edits thinking tokens.', '',
                  f"S regenerated {early['stub_kept']} stubs and dropped its {sum(s_reasons.values())} unresolved rows "
                  f"({s_reasons['teacher_yield']} yield failures and {s_reasons['excluded_clean_source']} A3 exclusions). "
                  f"Within the 144, S used {early['the_144']['stub_applied']} regenerated stubs and kept "
                  f"{len(early['the_144']['original_stub'])} original stubs.", '',
                  f"D's draft retained {len(d['teacher_yield'])} rows after rewrite yield failures and "
                  f"{len(d['a3_excluded'])} explicitly excluded A3 noise rows in the 144. The final D export uses "
                  f"{early['arm_d_kept']} clean flag-off rewrites, including {len(d['a3_excluded_rewritten'])} of those "
                  f"A3 rows. D drops {len(early['unresolved']['D'])} rows from the 144 for missing usable flag-off rewrites, "
                  f"including {len(d['a3_excluded_dropped'])} of the seven A3 rows. D preserves the frozen early-opening "
                  'verdicts outside the 144 for surviving rows.', '',
                  '## Contamination decisions', '',
                  f"The review accepted {report['response_approved_pairs']['count']} exact training/eval pairs on 2 Dec for "
                  '“unseen response wording on trained questions.” These bound `mid_reply_question` and `repeat_request` '
                  'items use their original B2 questions. The gate applies the approval to the listed pairs. '
                  f"[P3v3 eval changelog](docs/data.md)", '',
                  'The draft retained `gsm8k/58`, `gsm8k/fr_1140` and `null/265` through its A3 clean fallback. All three '
                  'appear in `a3/medium_fallback/assignments.jsonl` as `excluded` with reason `key_changed`. Their clean '
                  'rows were already in the frozen P2v2 receipts and the B5 base. The frozen manifest fingerprints '
                  '`analysis/exp02/data/mix_exclude_manual.jsonl`, which lists a different set of dropped rows. The final exporter '
                  'enforces that list and the three decisions in `analysis/exp02/data/p3v3_mix_exclude_manual.jsonl` before writing '
                  'examples and receipts. The three IDs accounted for four approved response pairs in the draft.', '',
                  f"{len(report['contamination_fallbacks'])} noise replacements reverted to their frozen source after "
                  'the heard text introduced a new unapproved match.', '',
                  f"A3 flagged {report['garbled_instructions']['count']} noisy inputs for garbled instructions. "
                  f"S keeps {garbled_s['frozen_clean']} with frozen clean input and drops {garbled_s['dropped']}. "
                  f"D keeps {garbled_d['frozen_clean']} with frozen clean input, uses {garbled_d['clean_rewrites']} "
                  f"clean flag-off rewrites, and drops {garbled_d['dropped']}.", '', '## Speech mix', '',
                  f"Shares use the retained speech rows in each arm, including clean fallbacks. S has "
                  f"{arms['S']['speech']['denominator']:,} speech rows and D has {arms['D']['speech']['denominator']:,}. "
                  'A3 projected shares after exclusions and projected losses.', '',
                  '| Level | S count | S % | S Δ pp | D count | D % | D Δ pp | A3 projected count | A3 projected % |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for level in ('clean', 'light', 'medium', 'heavy', 'cant_tell'):
        s, d_level = (arms[k]['speech']['levels'][level] for k in ('S', 'D'))
        lines.append(f"| {level} | {s['realized']:,} | {s['realized_pct']:.2f} | {s['delta_pp']:+.2f} | "
                     f"{d_level['realized']:,} | {d_level['realized_pct']:.2f} | {d_level['delta_pp']:+.2f} | "
                     f"{s['projected']:,} | {s['projected_pct']:.2f} |")
    lines.extend(['', f"The clarification cap was {ct['cap']}. Selected {ct['selected']} by seed {ct['seed']}, "
                  f"with {ct['selected_split'].get('real_asr', 0)} real ASR and "
                  f"{ct['selected_split'].get('simulated', 0)} simulated. The cap left {ct['surplus']} eligible unused.", '',
                  '| Planned level | Source | Treatment | Planned rows | S/D applied noise | S/D speech % | S/D teacher yield losses |',
                  '|---|---|---|---:|---:|---:|---:|'])
    for s, d_row in zip(*(arms[k]['speech']['by_treatment'] for k in ('S', 'D')), strict=True):
        lines.append(f"| {s['level']} | {s['source']} | {s['treatment']} | {s['planned']} | "
                     f"{s.get('used_noise', 0)} / {d_row.get('used_noise', 0)} | "
                     f"{s['speech_pct']:.2f} / {d_row['speech_pct']:.2f} | "
                     f"{s.get('teacher_yield', 0)} / {d_row.get('teacher_yield', 0)} |")
    lines.extend(['', 'Per-cell counts, fallback IDs, and the per-source clarification yields are in `report.json`.', '',
                  '## Regeneration yield', '',
                  '| Launch | Submitted | Launch filter kept | Usable candidates | Candidate yield % | Uses across S and D |',
                  '|---|---:|---:|---:|---:|---:|'])
    for r in report['yields']:
        lines.append(f"| {r['launch']} | {r['submitted']} | {r['launch_filter_kept']} | {r['kept']} | "
                     f"{r['yield_pct']:.1f} | {r['used_S_and_D_total']} |")
    lines.extend(['', '## Gates', ''])
    for name, arm in arms.items():
        gates = arm['gates']
        stats = gates['files']
        loader = arm['sft_loader']
        receipts = gates['receipts']
        lines.extend([f'### Arm {name}', '',
                      f"{sum(r.get('provenance_ok', 0) for r in stats.values()):,} provenance checks, "
                      f"{sum(r.get('collated', 0) for r in stats.values()):,} collator checks, "
                      f"{stats['branch'].get('branch_splices_ok', 0):,} recovery branch splice checks, and "
                      f"{receipts['matched']:,} matching receipts of {receipts['expected']:,} expected. "
                      f"{gates['boxes']['thinking']['occurrences']} thinking boxes, "
                      f"{gates['boxes']['reply']['occurrences']} reply boxes, and "
                      f"{len(gates['excluded_contamination_ids'])} contamination hits for manually excluded IDs.", '',
                      f"The SFT loader loaded {loader['examples']:,} examples at {loader['max_len']:,} tokens with "
                      f"{loader['dropped']} drops. The longest example has {loader['max_length']:,} tokens.", '',
                      '| Eval set | Items | Source ID | Exact | 13-gram | Reviewed P2v2 residual | Approved response pairs | Unapproved |',
                      '|---|---:|---:|---:|---:|---:|---:|---:|'])
        for tag, r in gates['contamination'].items():
            lines.append(f"| {tag} | {r['eval_items']} | {r['source_id']} | {r['exact']} | {r['ngram13']} | "
                         f"{r['accepted_residual']} | {r['accepted_response_pair']} | {r['unapproved']} |")
        lines.extend(['', 'Other failed checks ' + (', '.join(f'{k} ({v})' for k, v in gates['failures'].items()
                                                            if k != 'contamination') or 'none') + '.', ''])
    lines.extend(['## SFT commands', '', 'The commands use the P2v2 1.7B P3 recipe. Each arm is estimated at '
                  '3.3–3.6 GPU-hours on one assigned GPU. Run after the launch gates pass.', ''])
    for arm, result in arms.items():
        lines.extend([f'### Arm {arm}', '', '```bash', result['sft_command'], '```', ''])
    return '\n'.join(lines)
