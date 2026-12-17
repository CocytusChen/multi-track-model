import json
from collections import Counter
import os
from pathlib import Path
import random
import subprocess
import types

import pytest

from analysis.exp02 import ood_asr
from rtstream import arrival, asr_noise
from rtstream.spoken_math import to_latex


def spec(text, seed=3, **settings):
    return dict(id=f"example/{seed}", text=text, seed=seed, asr_noise={
        "level": "clean", "policy": "protected", "norm": asr_noise.KEEP, "delay_s": 0, **settings})


def spoken(text, seed=3, **settings):
    return arrival.speech(text, random.Random(seed), arrival.Params(punct="ontime", fillers=False, **settings))


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer

    path = Path(os.environ.get("RTSTREAM_ROOT", "")) / "runs/rt_base_markers"
    if not path.is_dir():
        pytest.skip("Local teacher tokenizer unavailable")
    return AutoTokenizer.from_pretrained(path, local_files_only=True)


@pytest.fixture(scope="module")
def legacy_builder():
    # The frozen P2v2 exporter commit predates this spec field.
    old = subprocess.run(["git", "show", "18cc341:rtstream/p2_build.py"], capture_output=True, text=True)
    if old.returncode:
        pytest.skip("requires the unreleased P2v2 exporter snapshot at 18cc341")
    legacy = types.ModuleType("rtstream._p2_build_export")
    legacy.__package__ = "rtstream"
    exec(compile(old.stdout, "rtstream/p2_build.py@18cc341", "exec"), legacy.__dict__)
    return legacy


@pytest.mark.parametrize("task", ("gsm8k", "corr", "null", "dolly", "lmath"))
@pytest.mark.parametrize("form", ("speech", "typing", "paste"))
def test_no_field_matches_export_era_builder(task, form, legacy_builder, tokenizer):
    from rtstream import p2_build
    from rtstream.format import Ids
    from rtstream.stable_tok import StableTokenizer

    ids, stok = Ids.of(tokenizer), StableTokenizer(tokenizer)

    def snapshot(e):
        return json.dumps(dict(spec=e.spec, token_ids=e.m.tl.ids, arrivals=[vars(a) for a in e.m.arrivals],
                               events=[vars(a) for a in e.m.events]), ensure_ascii=False).encode()

    for seed in range(50):
        text = "Maya had 40 red marbles. She gave fifteen of them away. How many remain?"
        events = [dict(kind="correction" if task == "corr" else "interject", label=task, anchor="input_end",
                       offset_s=.5, text="Oh, please continue.")] if task in ("corr", "null") else []
        s = dict(id=f"{task}/{seed}", task=task, kind=form, tier="mid" if form == "speech" else None,
                 case=("ontime", "none", "delayed")[seed % 3] if form == "speech" else "ontime", seed=seed,
                 text=text, events=events)
        if task == "dolly":
            s.update(constraints=[dict(text="How many remain?")], filler_until_word=5)
        a = legacy_builder.episode(s, tokenizer, ids, stok)
        b = p2_build.episode(s, tokenizer, ids, stok)
        assert snapshot(a) == snapshot(b)
        if form != "speech":
            noisy = p2_build.episode(dict(s, asr_noise=spec(text)["asr_noise"]), tokenizer, ids, stok)
            assert noisy.spec["units"] == b.spec["units"]
            assert noisy.m.arrivals == b.m.arrivals


@pytest.fixture
def fixed_sentence_pause(monkeypatch):
    """Keep text-noise tests independent of the AMI pause calibration."""
    monkeypatch.setattr(arrival, "_vad2_within", lambda: [0.0, 1.0])


@pytest.mark.parametrize("level", ("light", "medium", "heavy"))
def test_wer_and_protection_200_each(level, monkeypatch, fixed_sentence_pause):
    question = (
        'Maya bought 40 blue marbles and kept "Ruby Red" in a velvet box. Every friend picked a shiny marble from '
        'a basket near her garden during their celebration while curious neighbors watched the colorful display. '
        'Afterward Maya counted each empty slot and wondered whether she could use a bright ribbon to mark the '
        r'remaining ones. The formula $x^2 + 7$ is written on the lid. Include a final sentence on a separate line.'
    )
    s = spoken(question)
    substitutes = ood_asr.Substitutions(Counter(shiny=4, garden=3))
    monkeypatch.setattr(asr_noise, "substitutions", lambda _: substitutes)
    monkeypatch.setenv("RTSTREAM_ROOT", os.environ.get("RTSTREAM_ROOT", "/"))
    constraint = "Include a final sentence on a separate line."
    protected = ["40 blue", '"Ruby Red"', "Every", "each", r"$x^2 + 7$", constraint]
    kinds = set()
    low, high = asr_noise.LEVELS[level]
    for seed in range(200):
        sp = dict(spec(question, seed, level=level), constraints=[{"text": constraint}])
        units, meta = asr_noise.apply(sp, s)
        noisy = "".join(u.text for u in units)
        assert all(phrase in noisy for phrase in protected)
        errors = ood_asr.word_errors(ood_asr.wer_words(question), ood_asr.wer_words(noisy))
        assert low <= meta["wer"] == errors / len(ood_asr.wer_words(question)) <= high
        kinds.update(ed["kind"] for ed in meta["edits"])
    assert kinds == {"substitution", "deletion", "insertion"}


@pytest.mark.parametrize("quantity", ["fifteen", "forty-two", "one hundred and five", "three point five",
                                     "three quarters", "40", "$25.50", "each"])
def test_garble_exactly_one_key(quantity):
    q = f"Inventory lists {quantity} potted plants for guests."
    units, meta = asr_noise.apply(spec(q, policy="garble1"), spoken(q))
    g = meta["garbled_span"]
    assert len(meta["edits"]) == 1
    assert g["original"] == quantity == q[g["start"]:g["end"]]
    assert to_latex(g["garbled"]) is None
    assert all(to_latex(word) is None for word in g["garbled"].split())
    assert "".join(u.text for u in units) == q[:g["start"]] + g["garbled"] + q[g["end"]:]


@pytest.mark.parametrize("source,surface,mode", [
    ("40", "forty", "digits-to-words"),
    ("$15", "fifteen dollars", "digits-to-words"),
    ("-3.25", "minus three point two five", "digits-to-words"),
    ("twenty-one", "21", "words-to-digits"),
    ("one hundred and five", "105", "words-to-digits"),
    ("two thousand", "2000", "words-to-digits"),
    ("three point two five percent", "3.25%", "words-to-digits"),
])
def test_numbers_render_without_changing_value(source, surface, mode):
    q = f"Record {source} measurements; preserve the quote '25 samples'."
    units, meta = asr_noise.apply(spec(q, norm=dict(asr_noise.KEEP, numbers=mode)), spoken(q))
    assert "".join(u.text for u in units) == q.replace(source, surface, 1)
    assert to_latex(source) == to_latex(surface)
    assert meta["edits"] == [] and meta["wer"] == 0


def test_punctuation_pauses_and_preserved_filler():
    u = [arrival.Unit(.2, "WELL,", True, False, False, 0),
         arrival.Unit(.5, " um", True, False, False, .2, filler=True),
         arrival.Unit(1.4, " Listen!", True, False, True, 1.1),
         arrival.Unit(1.8, " Please.", True, True, True, 1.4)]
    q = "WELL, Listen! Please."
    for mode, expected in [("drop", ["well", " um", " listen", " please"]),
                           ("pause-inserted", ["well", " um.", " listen", " please"])]:
        noisy, _ = asr_noise.apply(spec(q, norm=dict(asr_noise.KEEP, casing="lower", punctuation=mode)), u)
        assert [a.text for a in noisy] == expected
        assert noisy[1].filler


@pytest.mark.parametrize("replacements,insertions,texts,idx", [
    ({1: (1, " sand")}, {}, ["red", " sand", " now"], [0, 1, 2]),
    ({1: (1, "")}, {}, ["red", " now"], [0, 0, 1]),
    ({}, {1: "uh"}, ["red", " land", " uh", " now"], [0, 2, 3]),
])
def test_map_units(replacements, insertions, texts, idx):
    u = [arrival.Unit(i, text, True, i == 3, i == 3, i - .3)
         for i, text in enumerate(["red", " land", " now"], 1)]
    v, indices, owners = asr_noise.map_units(u, replacements, insertions, .25)
    assert [a.text for a in v] == texts and indices == idx
    assert [a.t for a in v] == [u[j].t + .25 for j in owners]
    assert v[-1].turn_end and not any(a.turn_end for a in v[:-1])
    assert all(a.onset == u[j].onset + .25 for a, j in zip(v, owners) if a.text != " uh")


def test_confusion_table(monkeypatch, tmp_path):
    q = "Clean bright blue garden paths lead through narrow lanes beside curious guests and quiet homes near distant hills."
    table = tmp_path / "weighted.json"
    table.write_text(json.dumps({w.lower().rstrip("."): [["crystallized", 7], ["seven", 100]] for w in q.split()}))
    monkeypatch.setenv("RTSTREAM_ROOT", os.environ.get("RTSTREAM_ROOT", "/"))
    for seed in range(30):
        _, info = asr_noise.apply(spec(q, seed, level="medium", confusions=str(table)), spoken(q))
        assert all(e["after"].lower() == "crystallized" for e in info["edits"] if e["kind"] == "substitution")


def test_protect_words_matches_all_whole_words_and_preserves_existing_masks(fixed_sentence_pause):
    constraint = "Keep 25 Seeds."
    q = f"Garden GARDEN, garden! GARDENS garden_path near 40 yards. {constraint}"
    norm = dict(asr_noise.KEEP, casing="lower", punctuation="drop", numbers="digits-to-words")
    original = dict(spec(q, norm=norm), constraints=[{"text": constraint}])
    units = spoken(q)

    plain, _ = asr_noise.apply(original, units)
    protected, _ = asr_noise.apply(dict(original, asr_noise=dict(original["asr_noise"],
                                                                protect_words=["garden"])), units)
    assert "".join(u.text for u in plain) == f"garden garden garden gardens garden_path near forty yards {constraint}"
    assert "".join(u.text for u in protected) == f"Garden GARDEN garden gardens garden_path near forty yards {constraint}"
    hard = asr_noise._hard_mask(q, original["constraints"], None, ["garden"])
    assert not any(hard[q.index("GARDENS"):q.index(" near")])


def test_empty_protect_words_is_byte_identical_to_absent(monkeypatch):
    q = "Clean bright blue garden paths lead through narrow lanes beside curious guests and quiet homes near distant hills."
    units = spoken(q)
    substitutes = ood_asr.Substitutions(Counter(shiny=4, garden=3))
    monkeypatch.setattr(asr_noise, "substitutions", lambda _: substitutes)
    monkeypatch.setenv("RTSTREAM_ROOT", os.environ.get("RTSTREAM_ROOT", "/"))

    def snapshot(sp):
        noisy, meta = asr_noise.apply(sp, units)
        return json.dumps([list(map(vars, noisy)), meta], ensure_ascii=False).encode()

    for seed in range(10):
        assert snapshot(spec(q, seed, level="light")) == snapshot(spec(q, seed, level="light", protect_words=[]))


def test_delay_preserves_every_main_and_event_unit(tokenizer):
    from rtstream.format import Ids
    from rtstream.p2_build import episode
    from rtstream.stable_tok import StableTokenizer

    q = "She had forty kites. How many did she sell?"
    s = dict(spec(q, delay_s=.42), kind="speech", case="delayed", tier="mid", task="null",
             events=[dict(kind="interject", label="irrelevant", anchor="input_end", offset_s=.5, text="No rush.")])
    ids, stok = Ids.of(tokenizer), StableTokenizer(tokenizer)
    clean = episode({k: v for k, v in s.items() if k != "asr_noise"}, tokenizer, ids, stok).m
    noisy = episode(s, tokenizer, ids, stok).m
    assert len(clean.arrivals) == len(noisy.arrivals)
    for a, b in zip(clean.arrivals, noisy.arrivals):
        assert (b.step - a.step, b.onset - a.onset) == (21, 21)
        assert b.ids == a.ids
    for a, b in zip(clean.events[0].units, noisy.events[0].units, strict=True):
        assert b[0] - a[0] == pytest.approx(.42)
        assert b[3] - a[3] == pytest.approx(.42)
        assert b[1:3] == a[1:3]
