"""Classify actual interjection surfaces, retaining overlapping inventories."""
from collections import Counter
import re

from analysis.exp02.collision_fix import ROOT, read, sha
from analysis.exp02.collision_specs import BANK
from analysis.exp02.dolly_panel_audit import records
from rtstream.machine import BACKCHANNEL, BACKCHANNEL_MAX_WORDS

ORDER = ('topup_trained', 'n1d160_lexicon', 'heldout_unseen', 'v2_panel_excluded', 'other')
PREFIXES = sorted((*BANK['prefixes'], 'uh, actually ', 'um, sorry, ', 'ah, wait, '),
                  key=len, reverse=True)


def normalize(text):
    text = clean(text)
    for prefix in PREFIXES:
        start = clean(prefix)+' '
        if text.startswith(start):
            return text[len(start):], True
    return text, False


def clean(text):
    return ' '.join(re.findall(r'[\w#]+', text.lower()))


def training(mix):
    recipe = read(mix/'prepared.json')
    if not recipe['half_share'] or sha(mix/'mix.jsonl.gz') != recipe['data_sha256']:
        raise ValueError('Expected verified half-share data')
    ids = [r['id'] for r in records(mix/'mix.jsonl.gz') if r['id'].startswith('fix/')]
    effective = {s['id']: s['events'][0]['text'] for s in records(ROOT/'regen/effective.jsonl')}
    if len(set(ids)) != len(ids) or len(ids) != recipe['counts']['collision']:
        raise ValueError('Unexpected mix membership')
    return {uid: effective[uid] for uid in ids}


class Classifier:
    def __init__(self, trained, heldout, excluded):
        self.trained = {normalize(t)[0] for t in trained}
        self.heldout = {normalize(t)[0] for t in heldout}
        # The panel's surface() already removed "um, " from "um, sorry, make that ...".
        self.excluded = {normalize('um '+t if t.startswith('sorry make that ') else t)[0] for t in excluded}
        self.lexicon = {clean(t) for t in BACKCHANNEL}
        if BACKCHANNEL_MAX_WORDS != 2:
            raise ValueError('Teacher lexicon changed')
        self.lexicon.update(clean(a+' '+b) for a in BACKCHANNEL for b in BACKCHANNEL)

    def classify(self, text):
        form, filler = normalize(text)
        # Exclusion phrases are numeric templates, unlike the exact training surfaces.
        template = re.sub(r'\d+', '#', form)
        matches = [k for k, hit in zip(ORDER[:-1], (form in self.trained, form in self.lexicon,
                   form in self.heldout, template in self.excluded), strict=True) if hit]
        return dict(form=form, filler=filler, matches=matches, form_class=matches[0] if matches else 'other')


def inventory(specs, train):
    held = [s['events'][0]['text'] for s in specs if s.get('heldout')]
    excluded = read(ROOT/'plan_v2b/phrase_exclusion.json')['phrases']
    return Classifier(train.values(), held, excluded)


def breakdown(forms):
    return dict(precedence=ORDER, counts={k: sum(f['form_class'] == k for f in forms) for k in ORDER},
                memberships=Counter('+'.join(f['matches']) or 'other' for f in forms),
                fillers=sum(f['filler'] for f in forms))
