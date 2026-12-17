"""One N1d-style epoch. Collision supervision is CE only. Replay retains native survival targets."""
import argparse
from collections import Counter
import gzip
import json
import math
import random

from analysis.exp02.collision_fix import ROOT, TIMING, STORAGE, read, write, sha, effective_plan, tokenizer, run_suffix
from analysis.exp02.collision_rows import audit, direct, export, synthetic, validate
from analysis.exp02.collision_specs import SEED, load_exclusion, phrases
from analysis.exp02.rl_eot_calibration import rows


def assemble(out, plan):
    raw, digest = load_exclusion(ROOT/plan)
    tok = tokenizer()
    policy = {}
    for x in rows(ROOT/'policy/recovery.jsonl'):
        validate(x)
        if x['provenance']['source'] != 'on_policy' or x['id'] in policy or 'branch' not in x:
            raise ValueError('Bad on-policy recovery')
        policy[x['id']] = x
    if not policy:
        raise ValueError('No on-policy recovery rows')
    data = {s['id']: s for s in effective_plan(plan)}
    if phrases(data.values()).intersection(json.loads(raw)['phrases']):
        raise ValueError('Effective plan overlaps phrase exclusion')
    examples = []
    for d in rows(ROOT/'regen/accepted.jsonl'):
        s = d['spec']
        planned = data.pop(s['id'])
        if any(s[k] != v for k,v in planned.items()) or audit(d, tok):
            raise ValueError(f"Bad teacher episode {s['id']}")
        if s['recovery']:
            x = policy.pop(s['id'], None) or synthetic(d, tok)
            if not x or x['provenance']['src'] != s['src']:
                raise ValueError('Missing recovery')
        else:
            x = direct(d)
        examples.append(x)
    if data or policy or len(examples) != 3000:
        raise ValueError('Incomplete training membership')
    result = export(STORAGE, out, examples)
    with (out/'phrase_exclusion.json').open('xb') as f:
        f.write(raw)
    write(out/'export.json', dict(result, phrase_exclusion_sha256=digest,
          sha256=sha(out/'mix.jsonl.gz'), train_sha256=sha(out/'train.jsonl')))


def batches(collision, replay, half=False, control=None):
    """Fixed total. Group by length within each stream, then shuffle complete microbatches."""
    rng = random.Random(SEED)
    n = len(collision)*4
    if half and control:
        raise ValueError('Choose one arm')
    share = 1 if half or control else 2
    if n % 8:
        raise ValueError('Incomplete microbatch')

    def sample(stream, width):
        chosen = rng.sample(stream, n//8*width)
        chosen.sort(key=lambda r: len(r['input_ids']))
        return [chosen[i:i+width] for i in range(0, len(chosen), width)]

    # Advance the same RNG as half-share before drawing replay, keeping
    # its replay sample nested in the control for this pool.
    collision_batches = sample(collision, share)
    if control:
        result = sample(replay, 8)
    else:
        result = [a+b for a,b in zip(collision_batches, sample(replay, 8-share), strict=True)]
    rng.shuffle(result)
    return result


def prepare(out, half, control=None):
    from smodel import joint_head_data as data
    path = ROOT/'export'
    receipt = read(path/'export.json')
    mix = path/'mix.jsonl.gz'
    digest = sha(path/'phrase_exclusion.json')
    if digest != receipt['phrase_exclusion_sha256']:
        raise ValueError('Export phrase exclusion changed')
    if (sha(mix) != receipt['sha256'] or sha(path/'train.jsonl') != receipt['train_sha256']
            or receipt['examples'] != 3000 or not receipt['min_labels']):
        raise ValueError('Collision export changed')
    collision = [r for batch in rows(mix) for r in batch]
    for x, row in zip(rows(path/'train.jsonl'), collision, strict=True):
        validate(x)
        if data.teacher_row(x, []) != row:
            raise ValueError('Corrupt collision labels')
    source = TIMING/'b38/N1d/mix.jsonl.gz'
    parent = read(TIMING/'b38/N1d160/run_info.json')
    if sha(source) != parent['data_sha256']:
        raise ValueError('Replay hash mismatch')
    held = {s['id'] for s in rows(TIMING/'rl_n1d160/train_code4/lock/heldout.jsonl')}
    replay = [r for batch in rows(source) for r in batch if r['item'] not in held]
    epoch = batches(collision, replay, half, control)
    if control and (len(epoch) != 1500 or any(r['id'].startswith('fix/') for b in epoch for r in b)):
        raise ValueError('Expected 1,500 replay-only microbatches')
    stats = Counter(collision=0)
    with gzip.open(out/'mix.jsonl.gz', 'xt') as f:
        for batch in epoch:
            stats.update('collision' if x['id'].startswith('fix/') else x['kind'] for x in batch)
            data.validate_rows(batch, held)
            print(json.dumps(batch), file=f)
    write(out/'prepared.json', dict(seed=SEED, half_share=half, control=control, replay_available=len(replay),
          phrase_exclusion_sha256=digest, collision_sha256=receipt['sha256'], replay_sha256=parent['data_sha256'], counts=stats,
          steps=math.ceil(len(epoch)/8), data_sha256=sha(out/'mix.jsonl.gz')))


def load_initial(base):
    import torch
    from rtstream import p4_grpo
    from rtstream.checkpoint import load_hf
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # Same as smodel.model.load_single_model (fp32), plus the 5.19 -> 4.57 options; smodel/model.py is decode-pinned.
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True,
                                        **p4_grpo.checkpoint_options(base, tokenizer=True))
    model = load_hf(AutoModelForCausalLM, str(base), torch_dtype=torch.float32, **p4_grpo.checkpoint_options(base))
    theta = getattr(model.config, 'rope_theta', None)
    if theta != 1e6:
        raise ValueError(f'Expected rope_theta=1000000 at {base}, got {theta}')
    return tok, model


def suffix(half, tag, control):
    return '_ctrl' if control else run_suffix(half, tag)


def train(out, half, tag=None, control=None, shadow_guard=False):
    import torch
    import transformers
    from smodel import train_joint_head as trainer, joint_head_data as data
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Expected one GPU')
    source = ROOT/('mix' + suffix(half, tag, control))
    recipe = read(source/'prepared.json')
    if (recipe['half_share'] != half or recipe.get('control') != control
            or sha(source/'mix.jsonl.gz') != recipe['data_sha256']):
        raise ValueError('Prepared mix changed')
    parent = read(TIMING/'b38/N1d160/run_info.json')
    base = TIMING/'b38/N1d160/final'
    guard_ids = set(data.verify_mix(TIMING/'b35')['guard_items'])
    guard = [r for r in rows(TIMING/'b35/mix.jsonl.gz') if r['item'] in guard_ids]
    data.validate_rows(guard, guard_ids, guard=True)
    if len(guard) != 256:
        raise ValueError('CE guard mismatch')
    epoch = list(rows(source/'mix.jsonl.gz'))
    torch.manual_seed(0)
    tok, model = load_initial(base)
    model = model.to('cuda').train()
    model.tie_weights()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    options = dict(guard_interval=1000 if shadow_guard else 10,
                   ce_log_interval=10 if shadow_guard else 0, no_save=bool(control),
                   save_at_step=[20] if half else None, grad_cap=True, s_cap_ratio=parent['s_cap_ratio'])
    if shadow_guard and recipe['steps'] >= options['guard_interval']:
        raise ValueError('Shadow guard interval must exceed the epoch')
    write(out/'run_info.json', dict(recipe, **options, shadow_guard=shadow_guard,
          init=str(base), epochs=1, micro_batch=8, global_batch=64,
          rope_theta=model.config.rope_theta, transformers_version=transformers.__version__,
          init_sha256=sha(base/'model.safetensors'), lambda_value=parent['lambda_value'],
          backbone_lr=trainer.BODY_LR))
    result = trainer.train_epoch(model, None, tok, epoch, guard, out, torch.device('cuda'), 'last',
              parent['lambda_value'], **options)
    try:
        if result['stopped'] or result['step'] != recipe['steps']:
            raise RuntimeError('Incomplete epoch')
        if shadow_guard:
            from analysis.exp02.collision_guard_judge import trajectory
            trajectory(out, result['step'])
        if half and not (out/'ckpt_step20/DONE').is_file():
            raise RuntimeError('Missing step-20 checkpoint')
        if control:
            (out/'DONE_PARTIAL.json').rename(out/'DONE')
    except Exception:
        # The trainer publishes model markers before returning to us.
        for marker in (out/'DONE', out/'final/DONE'):
            if marker.exists():
                marker.rename(marker.with_name('INVALID.json'))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['export', 'mix', 'topup'])
    parser.add_argument('--plan', choices=['plan_v2b'], default='plan_v2b')
    arm = parser.add_mutually_exclusive_group()
    arm.add_argument('--half-share', action='store_true')
    arm.add_argument('--control', choices=['replay'])
    parser.add_argument('--shadow-guard', action='store_true')
    parser.add_argument('--tag', choices=['r2'])
    a = parser.parse_args()
    if a.action == 'export' and (a.tag or a.half_share or a.control or a.shadow_guard):
        parser.error('Arm options require mix or topup')
    if a.control and a.tag:
        parser.error('--control cannot be tagged')
    out = ROOT/(a.action + suffix(a.half_share, a.tag, a.control))
    out.mkdir(exist_ok=a.action != 'mix')
    if a.action == 'export':
        assemble(out, a.plan)
    elif a.action == 'mix':
        prepare(out, a.half_share, a.control)
    else:
        train(out, a.half_share, a.tag, a.control, a.shadow_guard)


if __name__ == '__main__':
    main()
