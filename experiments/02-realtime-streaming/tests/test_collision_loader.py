"""CPU checks for the collision trainer and paired retry."""
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from analysis.exp02 import collision_fix as fix, collision_read as reader, collision_topup as topup


def test_initial_options(tmp_path, monkeypatch):
    import torch
    import transformers as hf
    from rtstream import checkpoint

    (tmp_path/'config.json').write_text(json.dumps(dict(model_type='qwen3',
        rope_parameters=dict(rope_theta=1000000, rope_type='default'))))
    markers = ['<|rt_test|>']
    (tmp_path/'tokenizer_config.json').write_text(json.dumps(dict(extra_special_tokens=markers)))
    options = {}
    monkeypatch.setattr(hf.AutoTokenizer, 'from_pretrained', lambda path, **kw: kw)

    def fake_load(cls, path, **kw):
        assert cls is hf.AutoModelForCausalLM and path == str(tmp_path)
        options.update(kw)
        return SimpleNamespace(config=SimpleNamespace(rope_theta=1000000))

    monkeypatch.setattr(checkpoint, 'load_hf', fake_load)
    tok, _ = topup.load_initial(tmp_path)
    assert options.pop('torch_dtype') is torch.float32
    assert tok.pop('local_files_only')
    if hf.__version__.startswith('4.'):
        assert tok == dict(extra_special_tokens={}, additional_special_tokens=markers)
        assert options == dict(rope_theta=1000000)
    else:
        assert tok == options == {}

    monkeypatch.setattr(checkpoint, 'load_hf', lambda *a, **kw:
                        SimpleNamespace(config=SimpleNamespace(rope_theta=10000)))
    with pytest.raises(ValueError, match='rope_theta'):
        topup.load_initial(tmp_path)


@pytest.mark.parametrize('half', [False, True])
def test_retry(tmp_path, monkeypatch, half):
    suffix = '_half_r2' if half else '_r2'
    flags = ['--tag', 'r2'] + (['--half-share'] if half else [])
    root = tmp_path/'runs/timing/collision/fix'
    model = root/('topup'+suffix)/'final'
    retention = root/('retention'+suffix)
    gate = root/('gate'+suffix)
    env = dict(os.environ, RTSTREAM_ROOT=str(tmp_path))

    def launch(stage, mode):
        return subprocess.run(['bash', 'scripts/collision_fix.sh', stage, *flags, mode],
                              env=env, text=True, capture_output=True)

    dry = launch('topup', '--dry-run').stdout
    assert str(model.parent) in dry and str(root/('mix'+suffix)) in dry
    dry = launch('gate', '--dry-run').stdout
    assert all(str(path) in dry for path in (model, retention, gate))
    for stage in ('topup', 'gate'):
        assert suffix in launch(stage, '--check-output').stderr

    monkeypatch.setattr(topup, 'ROOT', root)
    calls = []
    monkeypatch.setattr(topup, 'prepare', lambda out, share, control: calls.append((out, share)))
    monkeypatch.setattr(topup, 'train', lambda out, share, tag, control, shadow: calls.append((out, share, tag)))
    root.mkdir(parents=True)
    for stage in ('mix', 'topup'):
        monkeypatch.setattr(sys, 'argv', ['collision_topup', stage, *flags])
        topup.main()
    assert calls == [(root/('mix'+suffix), half), (model.parent, half, 'r2')]
    model.mkdir()
    for path in (model/'model.safetensors', model/'DONE', model.parent/'DONE'):
        path.write_bytes(b'candidate')
    if half:
        checkpoint = model.parent/'ckpt_step20'
        checkpoint.mkdir()
        (checkpoint/'model.safetensors').write_bytes(b'candidate')
        (checkpoint/'DONE').write_bytes(b'done')
    assert launch('topup', '--check-output').returncode == 0
    retention.mkdir()
    gate.mkdir()
    monkeypatch.setattr(reader, 'ROOT', root)
    monkeypatch.setattr(reader, 'configure', lambda storage: dict(decode='exact_r_full'))
    monkeypatch.setattr(reader, 'retention', lambda path, out: dict(candidate=str(path)))
    monkeypatch.setattr(fix, 'tokenizer', lambda: None)
    monkeypatch.setattr(fix, 'load_specs', lambda paired: [])
    monkeypatch.setattr(reader, 'verified', lambda *args: [])
    monkeypatch.setattr(reader.collision_gate, 'score', lambda *args: {})

    def decode(path, out, data, seeds):
        fix.write(out/'read.json', dict(model=str(path), model_sha256=fix.sha(path/'model.safetensors')))

    monkeypatch.setattr(reader, 'decode', decode)
    for stage in ('retention', 'gate'):
        monkeypatch.setattr(sys, 'argv', ['collision_read', stage, *flags])
        reader.main()
    metrics = fix.read(gate/'metrics.json')
    assert metrics['model'] == metrics['retention']['candidate'] == str(model)
    assert metrics['model_sha256'] == fix.sha(model/'model.safetensors')
    for name in ('observations.jsonl', 'judged.jsonl'):
        (gate/name).write_text('{}')
    assert launch('gate', '--check-output').returncode == 0
