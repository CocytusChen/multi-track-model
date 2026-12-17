"""Judge completed half-share and replay shadow runs against static and matched CE."""
import argparse
from pathlib import Path

from analysis.exp02.collision_fix import read, write
from smodel.train_joint_head import CE_LIMIT, ce_guard, guard_reference_ce, read_guard_reference


def trajectory(directory, steps):
    reference = read_guard_reference(directory/'train_log.jsonl')
    expected = range(0, steps+1, 10)
    if set(reference) != set(expected):
        raise ValueError(f'Unexpected CE steps in {directory}, expected {list(expected)}')
    return {step: guard_reference_ce(reference, step) for step in expected}


def completed(directory, half):
    info = read(directory/'run_info.json')
    done = read(directory/'DONE')
    if (not info['shadow_guard'] or info['half_share'] != half
            or info.get('control') != (None if half else 'replay')
            or done['stopped'] or (directory/'STOPPED_CE.json').exists()
            or info['steps'] != 188 or done['step'] != info['steps'] or done['step'] != done['total_steps']):
        raise ValueError(f'Wrong arm or incomplete shadow run in {directory}')
    return trajectory(directory, done['step'])


def first_trip(values, reference=None):
    for step in sorted(values):
        baseline = values[0] if reference is None else guard_reference_ce(reference, step)
        if ce_guard(baseline, values[step]):
            return step
    return None


def judge(half, ctrl):
    if half.keys() != ctrl.keys() or abs(half[0] - ctrl[0]) > 1e-6:
        raise ValueError('Shadow runs must have identical CE steps and matching baselines')
    h, c = first_trip(half), first_trip(ctrl)
    matched = first_trip(half, ctrl)
    if c is not None:
        branch = 1 if h is not None else 4
        advance = matched is None
    else:
        branch = 3 if h is not None else 2
        advance = h is None
    return dict(branch=branch, advance_to_gate=advance, relative_limit=CE_LIMIT,
                static_first_trip=dict(half=h, ctrl=c), matched_first_trip=dict(half=matched, ctrl=None),
                trajectory=[dict(step=s, half=half[s], ctrl=ctrl[s]) for s in sorted(half)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('half_dir', type=Path)
    parser.add_argument('ctrl_dir', type=Path)
    args = parser.parse_args()
    root = args.half_dir.resolve().parent
    if args.ctrl_dir.resolve().parent != root:
        parser.error('Expected sibling run directories')
    result = judge(completed(args.half_dir, True), completed(args.ctrl_dir, False))
    r2 = read_guard_reference(root/'topup_r2/train_log.jsonl')
    result['static_first_trip']['topup_r2'] = first_trip(r2)
    out = root/'guard_judge'
    out.mkdir()
    write(out/'guard_verdict.json', result)
    print(out/'guard_verdict.json')


if __name__ == '__main__':
    main()
