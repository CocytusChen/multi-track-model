"""Build 3 collision fix, round 3 : one combined Qwen3-8B job (one engine load) for
  - the confirm eval top-up (build3_confirm_words.topup_requests: eval prompt, new seed family, screened against the
    round-2 candidates and every train form), and
  - the additions resample for the train rows in FIXPLAN_TEXTS/no_text.jsonl and the eval cells without an accepted
    text (build3_additions.topup_prompts: round-3 prompt rules, new seeds, earlier reviewed texts excluded).
OUT/confirm and OUT/additions are ordinary round directories (requests / prompts, gen/, DONE, sheet_blind/, key/), so
finalize-rounds, apply --rounds and eval-suite --rounds merge them with the earlier rounds.

  python -m analysis.exp02.build3_topup requests OUT CONFIRM_R2 ADDITIONS_R1 FIXPLAN_TEXTS [--extra-eval CELL...]
  python -m analysis.exp02.build3_texts topup {preflight,generate,post} OUT                  (scripts/build3_texts.sh)
"""
import argparse
import json
from pathlib import Path
import shutil

from analysis.exp02 import build3_texts as bt


def requests(out, confirm_r2, additions_r1, fixplan_texts, extra_eval=()):
    from analysis.exp02 import build3_additions as ad, build3_confirm_words as cw
    out = Path(out)
    if (out/'requests.json').exists():
        raise ValueError(f'{out} already prepared')
    cm = cw.requests(out/'confirm', jobs=cw.topup_requests(), prior=confirm_r2)
    am = ad.topup_prompts(out/'additions', additions_r1, fixplan_texts, extra_eval)
    parts = [dict(part='confirm', file='confirm/requests.jsonl', sha256=cm['requests_sha256'], requests=cm['requests']),
             dict(part='additions', file='additions/prompts.jsonl', sha256=am['requests_sha256'],
                  requests=am['prompts'], prior_sha256=am['prior_sha256'])]
    bt.write_rows(out/'requests.jsonl', parts)
    est = bt.estimate_topup(cm['requests'], am['prompts'])
    meta = dict(created_by='analysis.exp02.build3_topup requests', requests_sha256=bt.sha(out/'requests.jsonl'),
                parts=parts, gpu=est, inputs=dict(confirm_r2=str(confirm_r2), additions_r1=str(additions_r1),
                                                  fixplan_texts=str(fixplan_texts)),
                additions=dict(by_split=am['by_split'], eval_without_text=am['eval_without_text'],
                               extra_eval=am['extra_eval'],
                               eval_no_candidate=am['eval_no_candidate']), status='prepared, not run')
    bt.write_json(out/'requests.json', meta)
    return meta


def preflight(out):
    from analysis.exp02 import build3_additions as ad, build3_confirm_words as cw
    out = Path(out)
    meta = bt.preflight(out, 'requests.jsonl', 'requests.json')
    for p in bt.read_rows(out/'requests.jsonl'):
        if bt.sha(out/p['file']) != p['sha256']:
            raise ValueError(f"{p['file']} changed")
    return dict(confirm=cw.preflight(out/'confirm'), additions=ad.preflight(out/'additions'), gpu=meta['gpu'])


def stub_engine():
    from analysis.exp02 import build3_additions as ad, build3_confirm_words as cw
    return lambda jobs: [cw.STUB_TEXT if 'pool' in j else ad.STUB_TEXT for j in jobs]


def generate(out, *, stub=False, factory=None, clock=None):
    import time
    from analysis.exp02 import build3_additions as ad, build3_confirm_words as cw
    out = Path(out)
    meta = preflight(out)
    gen = out/'gen'
    gen.mkdir(exist_ok=True)
    n = meta['gpu']['confirm_requests'] + round(meta['gpu']['addition_requests'] * (1 + ad.RESAMPLE_SHARE))
    prog = bt.Progress(gen, n, bt.LIMIT_S['topup'] - 30, clock or time.monotonic)
    run = factory() if factory else stub_engine() if stub else bt.engine()
    prog.loaded()
    ci = cw.generate(out/'confirm', stub=stub, run=run, prog=prog)
    ai = ad.generate(out/'additions', stub=stub, run=run, prog=prog)
    info = dict(stub=stub, wall_s=prog.log[-1]['seconds'], load_s=prog.log[-1]['load_s'],
                requests_sha256=bt.read_json(out/'requests.json')['requests_sha256'],
                confirm=dict(n=ci['n']), additions={k: ai[k] for k in ('n', 'chosen', 'missing', 'by_split', 'by_round')},
                files={'../confirm/gen/raw.jsonl': bt.sha(out/'confirm/gen/raw.jsonl'),
                       '../additions/gen/texts.jsonl': bt.sha(out/'additions/gen/texts.jsonl')})
    bt.write_json(gen/'generation.json', info)
    return info


def post(out, *, allow_stub=False):
    """After the launcher's DONE: each part gets its DONE (a copy), then its own post stage (confirm: screens +
    blind sheet; additions: blind sheet), with the questions of round 2."""
    from analysis.exp02 import build3_additions as ad, build3_confirm_words as cw
    out = Path(out)
    bt.ready(out, 'requests.json', allow_stub)
    for part in ('confirm', 'additions'):
        if not (out/part/'DONE').exists():
            shutil.copyfile(out/'DONE', out/part/'DONE')
    return dict(confirm=cw.post(out/'confirm', allow_stub=allow_stub),
                additions=ad.post(out/'additions', allow_stub=allow_stub))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', choices=['requests'])
    parser.add_argument('out')
    parser.add_argument('confirm_r2')
    parser.add_argument('additions_r1')
    parser.add_argument('fixplan_texts')
    parser.add_argument('--extra-eval', nargs='+', default=[], metavar='CELL',
                        help='round 3b: eval cells to resample although accepted (omission-only cells)')
    a = parser.parse_args()
    m = requests(a.out, a.confirm_r2, a.additions_r1, a.fixplan_texts, a.extra_eval)
    print(json.dumps({k: m[k] for k in ('requests_sha256', 'gpu', 'additions')}, indent=1))


if __name__ == '__main__':
    main()
