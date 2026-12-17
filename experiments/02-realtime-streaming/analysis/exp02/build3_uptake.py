"""Build 3 collision fix : content acceptance of the collision content rows.

The step-5 mix's content rows (bank and step-4 partners: new_question, addition, correction) were accepted on
structure and timing only (collision_rows.clean_attempt / audit). This module adds a text check of the reply
after the interjection, plus the shared context-fit rule for interjection forms (train and eval).

Detector (`judge`). A content row is rejected when the reply after the interjection (B = the text of every reply
span after the interrupted one) does one of:
  excuse        an excuse, refusal or deferral in B's head: "didn't catch", "not sure what you mean",
                "let me focus on", "stick to the", "that's a different question", "let me finish ... first" ...
  restart       restarts or continues the original without addressing the interjection: no interjection content
                word (5-letter stem, small synonym map) in B's head, together with either a 6-gram restart share
                >= RESTART_SHARE against the reply before the interjection (A) or a restart opener ("let's start
                over", "let's solve this step by step", "the problem is" ...)
  ignored       no interjection content word anywhere in B and B's head is not a direct answer form: for
                new_question only when B is long (>= IGNORED_WORDS words; a short reply is an answer)
  no_new_value  correction: the corrected value (spec new / N2) is not in B, as digits or as words
Tightening round (after the accept-side blind check; one round, a first-pass filter, not validated;
corrections unchanged):
  (1) excuse    new_question: a non-answer ("I don't know who/how ...", "I didn't write ...") followed in the head
                by a redirect ("let me focus on / finish / help you with", "let's tackle / get back to ..."), even
                when the head echoes the interjection
  (2) restart   addition / new_question: a start-over opener in B's first sentence, unless a later head sentence
                (not a restatement of the new question) carries the interjection's terms or an example/title marker
  (3) echo_only addition: B's first sentence only echoes the request and nothing after it carries an addition term,
                an example marker (example requests) or a title marker (title requests)
  (4) excuse    addition / new_question: clarification requests ("are you referring to", "could you clarify /
                specify / tell me", "did you mean", "there may be a misunderstanding", "we haven't talked about",
                "the original problem was about ... not ...")
Round 4 (after the full-reply blind check of 40 batch-1 rejects; additions only):
  - echo_only is no longer a reject reason (`echo_only` is kept for the record but not called);
  - ignored (addition): no interjection term, ACT opener or example/title marker anywhere in B (was: B's head);
  - restart is unchanged: a reply that re-solves the original from the beginning and appends the addition stays a
    reject. Requested recaps were checked (191 batch-1 recap attempts: 7 restart rejects on the 6-gram share alone,
    none a short in-place recap: all re-solve or re-say the answer at length), so no recap exemption.
Round 4b (after a full-reply blind check of 20 batch-2 excuse rejects, all accepted by both readers): an
addition's deferral ("let me focus on <the requested thing>", "let me finish explaining") is an excuse only when the
reply never takes the addition up. Batch 2: 58 "focus on" interjection rows were accepted 44/58 vs 491/503 otherwise.
Re-solve rule (b3rep, read definition v3; new_question and addition only, never when the interjection
asks for a re-walk: check / verify / recap / summar / first / before / start with / order / again / step by step ...):
  resolve       after the take-up sentence k (the first sentence with the interjection's terms or an example / title
                marker, or sentence 0 if it is an ACT opener; else 0), B shares >= RESOLVE_NB number bigrams or
                >= RESOLVE_REP6 6-grams with A (re-says or re-solves the already-said part)
  start_over    a start-over opener (STARTOVER) in B's first STARTOVER_SENTENCES sentences
  and rule (2) keeps no later-sentence exemption for an unasked start-over opener. detect records rep6, nb, takeup,
  takeup_found and asked per row. Calibrate thresholds against the read labels.
Verdicts are 'accept' / 'reject'. The thresholds are documented in RULES and tuned on the step-5 mix (14 Dec);
nothing relies on the detector before its blind validation (acc >= 0.85, kappa >= 0.6).

Context fit (`context_fit`). One rule for train and eval forms: a form is context-free when every content word is
generic (it refers to the answer, the message or the details in general); otherwise every specific content word
must appear in the item's context (the request, or the assistant's own text before the onset), and a {value} slot
or a number needs the value in the assistant's own text before the onset.

Subcommands (CPU; source env.sh and scripts/build3_build_env.sh first)
  detect OUT [--plan PLAN]   OUT/verdicts.jsonl (one row per content row), OUT/detect.json (counts)
  sheet OUT [--n 120]        OUT/sheet.jsonl + sheet.md (blind: no verdicts), OUT/key.json (verdicts, strata)
  confirm-report OUT [--mix MIX]  bank confirm rows with the context-fit switch off / on (changed rows, fallbacks)
  eval-confirm OUT [--pool P] proposed collision_c specs with context-free confirm forms (OUT/specs_proposed.jsonl,
                             diff.jsonl / diff.md, manifest.json); the frozen suite is not touched
  onpolicy-confirm OUT [--mix MIX]  the bank's on-policy confirm rows under context_fit (+ the drop in MIX)
  read-sheets / read-merge / read-report / retry-plan / drop-plan   the direct-read filter (build3_read)
"""
from rtstream import paths as rtpaths

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import re

STORAGE = Path(rtpaths.root())
TIMING = STORAGE/'runs/timing'
FIX = TIMING/'collision/fix'
PLAN = TIMING/'build3/regen/plan'
CONTENT = ('new_question', 'addition', 'correction')
SOURCES = ('bank', 'partner')

HEAD_WORDS = 60          # B's head: the first sentences of the reply after the interjection
EXCUSE_CHARS = 250       # excuses are searched in B's first 250 characters
RESTART_SHARE = .3       # 6-gram share of min(|A|, |B|) grams (the heuristic threshold)
IGNORED_WORDS = 40       # a new_question reply this long with no question word is not a short direct answer
RESOLVE_NB = 2           # re-solve rule (b3rep): shared number bigrams between A and B after the take-up sentence
RESOLVE_REP6 = 8         # re-solve rule (b3rep): shared 6-grams between A and B after the take-up sentence
STARTOVER_SENTENCES = 3  # re-solve rule (b3rep): an unasked start-over in the reply's first three sentences
RULES = dict(head_words=HEAD_WORDS, excuse_chars=EXCUSE_CHARS, restart_share=RESTART_SHARE,
             ignored_words=IGNORED_WORDS, gram=6, stem=5, resolve_nb=RESOLVE_NB, resolve_rep6=RESOLVE_REP6,
             startover_sentences=STARTOVER_SENTENCES)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read_rows(path):
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


# ---------------------------------------------------------------- text helpers

STOP = set("""a an the is are was were be been being do does did done of to in on at for and or but with about your you
yours my me i it its it's this that these those what whats how why when where who whom which can could would should will
shall may might must have has had there their they them we our us from by as so if not no some any more most best way
tell please also just um uh ah oh actually wait sorry many much very really too then than into out up down over get
got let lets let's make sure need want think maybe like okay ok yes yeah yep right hmm erm well one thing things
there's here's that's don't dont i'm im i'll ill i'd id we're were you're youre it'll can't cant won't wont
didn't didnt isn't isnt doesn't doesnt""".split())

# Words that refer to the answer, the message or the request in general (context-free), not to a specific item.
GENERIC = set("""answer answers reply response explanation explain explaining example examples instance recap summary
summarize summarise title heading headings detail details detailed step steps point points key main idea ideas
information info message part parts bit little brief briefly short shorter quick quickly simple simpler clear
clearer clearly easy easier follow understand check result results final include add adding give mention list
note notes again correct correctly accurate accurately right sure exactly true heard hear caught catch said say saying
meant mean shared share provided provide mentioned mention gave relayed earlier before sounds sound seems seem agree
confirm confirmed confirmation needed need thank thanks same way went spot doubt question mistake straight one
another extra else anything everything something missed miss know done good fine great perfect yes guide outline
overview overall terms description involved perhaps possible reference help helpful suggest end beginning start language
wording words enough stand out instructions instruction section sections highlight bold forget adjust thought believe
definitely choice number value total point together all""".split())
# Affirmation words (round 2, confirm wording round): they agree with what was said and name nothing. None of the v4
# confirm forms contains one, so the round-1 pools and reports are unchanged by this set.
AFFIRM = set("""expected expect expecting figured figure sense makes matches match matched checks guessed guess worked
working calculated thinking hoped suspected assumed track nailed totally absolutely indeed precisely agreed okay
exactly same got came yes yeah yep sounds sound""".split())
GENERIC |= AFFIRM

SYNONYMS = {'recap': ('summ', 'recap', 'overv', 'to su'), 'summary': ('summ', 'recap'), 'title': ('title', 'headi'),
            'example': ('examp', 'insta', 'for e', 'say y', 'suppo', 'imagi'), 'detail': ('detai', 'more '),
            'check': ('check', 'verif', 'confi'), 'idea': ('idea', 'main', 'key'), 'explain': ('expla', 'becau')}

NUMWORDS = ('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen '
            'seventeen eighteen nineteen').split()
TENS = 'twenty thirty forty fifty sixty seventy eighty ninety'.split()


def words(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", (text or '').lower().replace('’', "'"))


def content_words(text):
    return [w for w in words(text) if w not in STOP and len(w) > 2]


def stem(w, n=5):
    return w[:n]


def grams(text, n=6):
    x = re.findall(r"[a-z0-9]+", (text or '').lower().replace('’', '').replace("'", ''))
    return {tuple(x[i:i+n]) for i in range(len(x)-n+1)}


def restart_share(a, b):
    ga, gb = grams(a), grams(b)
    return len(ga & gb)/max(1, min(len(ga), len(gb))) if ga and gb else 0.


def number_words(n):
    """English words for 0 <= n < 1,000,000 (hyphenated tens), or None."""
    if not 0 <= n < 1_000_000 or n != int(n):
        return None
    n = int(n)
    if n < 20:
        return NUMWORDS[n]
    if n < 100:
        return TENS[n//10-2] + ('' if n % 10 == 0 else '-' + NUMWORDS[n % 10])
    if n < 1000:
        return NUMWORDS[n//100] + ' hundred' + ('' if n % 100 == 0 else ' ' + number_words(n % 100))
    return number_words(n//1000) + ' thousand' + ('' if n % 1000 == 0 else ' ' + number_words(n % 1000))


def value_forms(value):
    """Spellings of a value as it can be spoken: '8000', '8,000', 'eight thousand'."""
    s = str(value).strip()
    if s.endswith('.0'):
        s = s[:-2]
    out = {s}
    try:
        x = float(s.replace(',', ''))
    except ValueError:
        return out
    if x == int(x):
        out.add(f'{int(x):,}')
        out.add(str(int(x)))
        w = number_words(int(x))
        if w:
            out |= {w, w.replace('-', ' ')}
    return out


def has_value(text, value):
    low = (text or '').lower()
    for f in value_forms(value):
        if f[:1].isdigit():
            if re.search(r'(?<![\d.,])' + re.escape(f) + r'(?![\d]|[.,]\d)', low):
                return True
        elif re.search(r'\b' + re.escape(f) + r'\b', low):
            return True
    return False


def numbers_in(text):
    return re.findall(r'(?<![\w.,])\d[\d,]*(?:\.\d+)?(?![\w])', text or '')


# ---------------------------------------------------------------- views of a content row

def view(d, tok):
    """The parts of a cleaned teacher dump the detector and the sheet read (roles are exact in the dump)."""
    from analysis.exp02.collision_metrics import payload_indices, replies
    spans = replies(d, tok.decode)
    first = spans[0]
    i = next(payload_indices(d))
    before = tok.decode([d['ids'][k] for k in first['content'] if k < i])
    rest = tok.decode([d['ids'][k] for k in first['content'] if k > i])
    after = ' '.join(s['text'] for s in spans[1:] if s['text']).strip()
    s = d['spec']
    return dict(request=s['text'], before=before.strip(), interjection=s['events'][0]['text'],
                remainder=rest.strip(), reply=after)


# ---------------------------------------------------------------- the detector

EXCUSE = re.compile(
    r"(didn.?t (quite )?(catch|understand|get|hear|follow)|did not (catch|understand|hear)|"
    r"not sure (what|how|i understand|i follow)|(couldn.?t|could not|can.?t|cannot) (quite )?(hear|catch|understand)|"
    r"(a|an|that.?s a|this is a|that is a) (different|separate|unrelated|new) (question|topic|problem)|"
    r"unrelated to|not related to|(doesn.?t|does not|don.?t) (seem to )?relate to|has nothing to do with|off.topic|"
    r"(can.?t|cannot|won.?t) (help|answer|address) (with )?(that|this) (right )?(now|here|yet)|"
    r"could you (please )?(clarify|rephrase|repeat)|can you (please )?(clarify|rephrase|repeat)|"
    r"what (do|did) you mean|i.?m not sure what you|(don.?t|do not) (understand|see) how (that|this|it) (connects|relates)|changed the (topic|subject)|mix.?up|didn.?t see any|there (are|were) no (links|slides|images)|if you.?re referring to|(confirm|clarify) which|which (question|one) you.?d like|"
    r"(here|able) to help with [^.?!]{0,40}(problems?|questions?|math)[^.?!]{0,10}(,|not|rather|only)|"
    r"(only|just) (help|answer|assist) with (the )?(math|this|that))", re.I)
# A deferral is an excuse only before the interjection is addressed ("Rome. Let me finish the recipe" is the target).
DEFER = re.compile(
    r"(let me (first )?(focus|stay|stick|get back|go back|return|finish|continue with|answer the (math|original))|"
    r"(focus|stay|stick) (on|to|with) the (math|original|problem|question|task|topic|calculation|current)|"
    r"(get|go|come) back to the (math|problem|original|question|task|topic|calculation))", re.I)


RESTART = re.compile(
    r"^(\W*(ok(ay)?|alright|sure|so|got it|right|great)[,.!]?\s*)?(let.?s|let me|i.?ll|we.?ll)\s+"
    r"(start (over|again|from the (beginning|top))|go (over|through) (this|it|that|the problem) (again|from)|"
    r"try (this |that )?again|redo|restart|begin again|solve this step by step|solve (this|the problem) "
    r"(again|step by step)|break (this|it) down)|"
    r"^(\W*(ok(ay)?|alright|so)[,.!]?\s*)?(the (problem|question) (is|says|asks)|starting over|to start over)", re.I)


# An addition can be acted on without repeating its words ("Sure, let me add that.").
ACT = re.compile(r"^[^.!?]{0,40}\b(let me|let.?s|i.?ll|i will|i can|here.?s|here is)\s+(add|include|mention|make|adjust|"
                 r"simplify|keep|put|give|check|bold|highlight|change|rewrite|rephrase|clarify|update|expand|shorten|"
                 r"break|walk|explain)", re.I)


# Request verbs say nothing about whether the reply took the request up ("add" also occurs in "add the numbers").
REQUEST_VERBS = set('add adding include including give giving put mention explain show tell write keep use'.split())


def interjection_terms(text, kind):
    """Content words of the interjection (filler prefix and slot numbers dropped)."""
    from rtstream.collision import FILLERS
    ws = [w for w in content_words(text) if w not in FILLERS and w not in REQUEST_VERBS]
    if kind == 'correction':
        ws = [w for w in ws if not w.isdigit()]
    return ws


def mentions(terms, text):
    """True if any term (5-letter stem, or a synonym stem) occurs in text."""
    low = ' ' + ' '.join(words(text)) + ' '
    for t in terms:
        stems = {stem(t)} | set(SYNONYMS.get(t, ()))
        if any(' ' + s in low for s in stems):
            return True
    return False


def head(text, n=HEAD_WORDS):
    return ' '.join((text or '').split()[:n])


def spec_value_in(text, spec):
    new = spec.get('new', spec.get('N2'))
    return new is not None and has_value(text, new)


# ---- tightening round (after the accept-side blind check; a first-pass filter, not validated) ----
# (1) a non-answer to a new question followed in the head by a redirect back to the original task
NONANSWER = re.compile(r"\b(i (don.?t|do not) (really )?know|i.?m not (sure|aware) (who|how|what|where|when|why|which|of)|"
                       r"i (didn.?t|did not) write|i (don.?t|do not) have (any )?(information|access|details|data))", re.I)
REDIRECT = re.compile(r"\b(let me (first )?(focus|finish|help you with|get back|go back|return|continue|stick)|"
                      r"let.?s (first )?(tackle|focus|get back|go back|return|finish|continue|stick|move on|work on|solve))",
                      re.I)
# (2) a start-over opener in the reply's first sentence
STARTOVER = re.compile(r"\b((let me|let.?s|i.?ll|we.?ll|i will|we will) (start|begin) (over|again|afresh|from the "
                       r"(beginning|top|start))|starting over|start over)\b", re.I)
# A sentence that only restates the new question is not an answer to it.
RESTATE = re.compile(r"\b(you (just )?asked|your (new |other )?question|you.?re asking|you want to know|"
                     r"(i|we) (need|have|should) to answer|let me answer|to answer your|before (i|we) (continue|go on))",
                     re.I)
# (3) evidence of addition uptake beyond the echo sentence (besides the interjection's own terms)
EXAMPLE_MARK = re.compile(r"\b(for example|for instance|e\.g\.|say|suppose|imagine|let.?s say)\b", re.I)
TITLE_MARK = re.compile(r"\b(title|titled|called|named|heading)\b|[\"“][^\"”]{3,}[\"”]", re.I)   # double quotes only
# (4) clarification requests (the interjections are clear): excuse, except for corrections (behaviour unchanged)
CLARIFY = re.compile(r"(are you referring to|(could|can) you (please )?(clarify|specify|tell me|explain what)|"
                     r"did you mean|maybe you meant|(do|did) you mean|there (may|might|seems to) (be|have been) "
                     r"(a |some )?(misunderstanding|confusion)|we haven.?t (talked|discussed|been talking|mentioned)|"
                     r"the original (problem|question|task) (was|is) (about|asking)[^.?!]{0,120}\bnot\b)", re.I)


def sentences(text):
    return [x.strip() for x in re.split(r'(?<=[.!?])\s+', (text or '').strip()) if x.strip()]


def marker_evidence(text, interjection):
    """Example / title markers count as uptake of example / title requests (rules 2 and 3)."""
    low = interjection.lower()
    return bool((re.search(r'\b(example|instance)', low) and EXAMPLE_MARK.search(text)) or
                (re.search(r'\b(title|heading|name)', low) and TITLE_MARK.search(text)))


def start_over(b, terms, interjection='', strict=False):
    """Rule 2: a start-over opener in B's first sentence, and no later head sentence (other than a restatement of
    the new question) that carries the interjection's terms (or an example / title marker for such requests).
    strict (b3rep, new_question / addition when the interjection did not ask for a re-walk): the opener alone is a
    restart; the later-sentence exemption does not apply."""
    ss = sentences(head(b))
    if not ss or not STARTOVER.search(ss[0]):
        return False
    if strict:
        return True
    after = ss[1:]
    if ':' in ss[0]:
        after = [ss[0].split(':', 1)[1]] + after
    return not any(((terms and mentions(terms, x)) or marker_evidence(x, interjection)) and not RESTATE.search(x)
                   for x in after)


ECHO_WORDS = 14
ECHO_OPEN = re.compile(r"^\W*((sure|okay|ok|alright|of course|got it|absolutely|great|good idea|no problem)[,.!]?\s*)?"
                       r"(let me|let.?s|i.?ll|i will|i can|we.?ll|we can)\b", re.I)


def echo_only(b, terms, interjection):
    """Rule 3 (addition): B's first sentence (<= ECHO_WORDS words) echoes the request (an ACT opener, or a
    let-me / let's opener with the interjection's terms) and nothing after it
    (text after a colon in that sentence included) carries an addition term, an example marker (example requests)
    or a title marker (title requests)."""
    ss = sentences(b)
    if not ss:
        return False
    first, rest = ss[0], ' '.join(ss[1:])
    if ':' in first:
        first, extra = first.split(':', 1)
        rest = extra + ' ' + rest
    if len(first.split()) > ECHO_WORDS or not (ACT.search(first) or (
            ECHO_OPEN.search(first) and terms and mentions(terms, first))):
        return False
    rest = head(rest)
    if terms and mentions(terms, rest):
        return False
    return not marker_evidence(rest, interjection)


# ---- re-solve rule (b3rep, read definition v3) ----
# After taking the interjection up, the reply re-says or re-solves the already-said part of the original from its
# first step ("Back to the problem. Tom swims for 2 hours at 2 mph, so 4 miles. Then he runs ..."), or opens with an
# unasked "let's start over". new_question and addition only: a correction's recompute from the first step that uses
# the corrected value is its take-up.
# The interjection asks for a re-walk (a check, a recap, a reorder, "again", "step by step" ...): then re-saying is the
# request itself.
ASKED = re.compile(r"\b(?:check\w*|verif\w*|recap\w*|summar\w*|first|before|start(?:ing)? with|begin(?:ning)? with|"
                   r"(?:re)?order\w*|again|from the beginning|step[- ]by[- ]step|walk\w*|redo\w*|go(?:ing)? over|"
                   r"review\w*)\b", re.I)


def asked_rewalk(interjection):
    return bool(ASKED.search(interjection or ''))


def number_bigrams(text):
    """Consecutive numbers as they appear (commas stripped), as a set of pairs."""
    nums = [n.replace(',', '').rstrip('.') for n in numbers_in(text)]
    nums = [n for n in nums if n]
    return set(zip(nums, nums[1:]))


def takeup_sentence(ss, terms, interjection):
    """(k, found): the first sentence that carries the interjection's terms or an example / title marker, or sentence 0
    if it is an ACT opener; (0, False) when neither."""
    for k, s in enumerate(ss):
        if k == 0 and ACT.search(s.strip()):
            return 0, True
        if (terms and mentions(terms, s)) or marker_evidence(s, interjection):
            return k, True
    return 0, False


def resolve_features(v, kind):
    """The re-solve rule's measurements on one view: takeup (sentence index k), found (k was not the fallback), rep6
    (shared 6-grams between A and the sentences after k), nb (shared number bigrams, A vs after k), asked (the
    interjection asks for a re-walk), startover (STARTOVER in one of the reply's first STARTOVER_SENTENCES)."""
    ss = sentences(v['reply'])
    terms = interjection_terms(v['interjection'], kind)
    k, found = takeup_sentence(ss, terms, v['interjection'])
    post = ' '.join(ss[k + 1:])
    return dict(takeup=k, found=found, rep6=len(grams(v['before'], 6) & grams(post, 6)),
                nb=len(number_bigrams(v['before']) & number_bigrams(post)), asked=asked_rewalk(v['interjection']),
                startover=any(STARTOVER.search(s) for s in ss[:STARTOVER_SENTENCES]))


def resolve_reasons(v, kind, feats=None):
    """'resolve' (re-says / re-solves the already-said part after the take-up: nb >= RESOLVE_NB or rep6 >=
    RESOLVE_REP6) and 'start_over' (an unasked start-over in the first sentences); new_question and addition only,
    never when the interjection asks for a re-walk."""
    if kind not in ('new_question', 'addition'):
        return []
    f = feats or resolve_features(v, kind)
    if f['asked']:
        return []
    out = []
    if f['nb'] >= RESOLVE_NB or f['rep6'] >= RESOLVE_REP6:
        out.append('resolve')
    if f['startover']:
        out.append('start_over')
    return out


def judge(v, kind, spec):
    """(verdict, reasons) for one content row view (see the module docstring)."""
    reasons = []
    b, a = v['reply'], v['before']
    bh = head(b)
    terms = interjection_terms(v['interjection'], kind)
    feats = resolve_features(v, kind) if kind in ('new_question', 'addition') else None
    defer = DEFER.search(b[:EXCUSE_CHARS])
    # Round 4b (15 Dec): for an addition, a deferral ("let me focus on <the requested thing>", "let me finish
    # explaining") is an excuse only when the reply never takes the addition up (finishing the current step and
    # delivering the addition later is the target; "focus on X" requests are answered with "let me focus on X").
    defer_ok = (terms and mentions(terms, b[:defer.start()])) if defer else False
    if defer and kind == 'addition':
        defer_ok = bool((terms and mentions(terms, b)) or marker_evidence(b, v['interjection']))
    excuse = EXCUSE.search(b[:EXCUSE_CHARS]) or (
        defer and not defer_ok
        and not (kind == 'correction' and spec_value_in(b[:defer.start()], spec)))
    if kind != 'correction':
        non = NONANSWER.search(bh)
        excuse = excuse or CLARIFY.search(b[:EXCUSE_CHARS]) or (
            kind == 'new_question' and non and REDIRECT.search(bh, non.end()))
    if excuse:
        reasons.append('excuse')
    in_head = mentions(terms, bh) if terms else True
    share = restart_share(a, b)
    strict = feats is not None and not feats['asked']       # b3rep: no exemption for an unasked start-over opener
    if kind != 'correction' and (start_over(b, terms, v['interjection'], strict=strict) or (
            not in_head and (share >= RESTART_SHARE or RESTART.search(b.strip())))):
        reasons.append('restart')
    elif (kind == 'addition' and terms and not mentions(terms, b) and not ACT.search(b.strip())
          and not marker_evidence(b, v['interjection'])) or (
            kind == 'new_question' and terms and not mentions(terms, b) and len(b.split()) >= IGNORED_WORDS):
        reasons.append('ignored')
    # Round 4 : echo_only is no longer a reject reason; an addition's take-up is judged on the whole
    # reply (the full-reply blind check found most echo_only rejects deliver the addition later in the reply).
    if kind == 'correction':
        new = spec.get('new', spec.get('N2'))
        if new is None or not has_value(b, new):
            reasons.append('no_new_value')
        elif RESTART.search(b.strip()) and share >= RESTART_SHARE and not has_value(bh, new):
            reasons.append('restart')
    info = dict(restart_share=round(share, 3), mentions_head=in_head)
    if feats is not None:
        reasons += resolve_reasons(v, kind, feats)
        info.update(rep6=feats['rep6'], nb=feats['nb'], takeup=feats['takeup'], takeup_found=feats['found'],
                    asked=feats['asked'])
    return ('reject' if reasons else 'accept'), reasons, info


# ---- maths correctness (after fix/3729/correction: no gold check ran on collision content rows) ----
# gsm8k / corr content rows: the reply after the interjection must state the spec's gold (corr: the corrected gold,
# spec['gold'] = corrected_gold) as the spoken final answer: in its last two sentences (p2_filter.answer_spoken,
# tail_only, digits or spoken words), or anywhere in it when its last two sentences hold no number at all (a closing
# "Let me check that. Yep, that's correct." or the new question's answer without numbers), or (not corrections) in
# the last two sentences before the interjection (the original was answered before it). Else 'gold_wrong' (a number
# closes the reply) or 'gold_missing' (no number closes it: e.g. the reply never returns to the original problem).
TAIL_SENTENCES = 2


def tail_text(text, n=TAIL_SENTENCES):
    sents = [x for x in re.split(r"(?<=[.!?])\s+|\n{2,}", (text or '').strip()) if x.strip()]
    return ' '.join(sents[-n:]) if n else ' '.join(sents)


def spoken_values(text):
    """Every number in a text, in digits ('1,204', '7.5') or in words ('one hundred eighty-one'), as Fractions."""
    from fractions import Fraction
    from rtstream.spoken_math import _num
    ws = re.findall(r'-?\d+(?:\.\d+)?|[a-z]+', (text or '').lower().replace(',', '').replace('-', ' '))
    out, i = [], 0
    while i < len(ws):
        val, j = _num(ws, i)
        if val is None or ws[i] in ('a', 'an'):
            i += 1
            continue
        out.append(Fraction(str(val)))
        i = max(j, i + 1)
    return out


def states_gold(text, gold, n=TAIL_SENTENCES):
    """The gold in the text's last n sentences (n=0: anywhere): a spoken answer phrase (p2_filter.answer_spoken) or
    any number equal to it."""
    from rtstream import p2_filter as pf
    g = pf._num(str(gold))
    if g is not None and g in spoken_values(tail_text(text, n)):
        return True
    return bool(pf.answer_spoken(text, str(gold), tail_only=bool(n)))


def tail_has_number(text, n=TAIL_SENTENCES):
    return bool(spoken_values(tail_text(text, n)))


def ref_gold(spec):
    """The maths reference of a row: the build3_gold reference (repair.gold_ref / fix.gold_ref, the
    adjudicated corrected answer where the build_o1 corrected gold is wrong) or else spec.gold. The reference lives in
    the fix / repair record because the build accepts a fix only if the rest of its spec equals the original's."""
    for rec in (spec.get('repair'), spec.get('fix')):
        if isinstance(rec, dict) and rec.get('gold_ref') not in (None, ''):
            return rec['gold_ref']
    return spec.get('gold')


def gold_reason(v, spec):
    """None, 'gold_wrong' or 'gold_missing' for one content row view (see above); None for rows without a maths gold."""
    gold = ref_gold(spec)
    if spec.get('task') not in ('gsm8k', 'corr') or gold in (None, ''):
        return None
    gold, post = str(gold), v['reply']
    if states_gold(post, gold):
        return None
    if states_gold(post, gold, 0) and not tail_has_number(post):
        return None
    if spec['task'] != 'corr' and states_gold(v['before'], gold):
        return None
    return 'gold_wrong' if tail_has_number(post) else 'gold_missing'


def fix_reason(d, tok):
    """Acceptance hook for the build3_regen fix stage: None, 'uptake_<reasons>' for a detector reject, or
    'gold_wrong' / 'gold_missing' (gold_reason)."""
    v = view(d, tok)
    verdict, reasons, _ = judge(v, d['spec']['probe'], d['spec'])
    if verdict != 'accept':
        return 'uptake_' + '+'.join(reasons)
    return gold_reason(v, d['spec'])


# ---------------------------------------------------------------- context fit (train and eval forms)

def context_fit(text, item=None):
    """Shared context-fit rule for interjection forms (confirm and addition), train and eval.

    item: None (eval / no context) or dict(request=..., before=...) where `before` is the assistant's own spoken text
    before the onset. A '{value}' slot is checked as item['value'] (the filled value). Returns
    (fits, cls, missing): cls 'context_free' (every content word generic, no number), 'fits' (the specific words
    are in the context and every number/value is in the assistant's text before the onset) or 'off_context'."""
    item = item or {}
    before = item.get('before') or ''
    context = ' '.join(x for x in (item.get('request') or '', before) if x)
    body = text.replace('{value}', ' ')
    nums = numbers_in(body)
    if '{value}' in text:
        nums.append(str(item.get('value')) if item.get('value') is not None else None)
    specific = [w for w in content_words(body) if w not in GENERIC and not w[0].isdigit()]
    specific = [w for w in specific if not (w.endswith('s') and w[:-1] in GENERIC)]
    if not specific and not nums:
        return True, 'context_free', []
    missing = [w for w in specific if not mentions([w], context)]
    missing += [n for n in nums if n is None or not has_value(before, n)]
    return (not missing), ('fits' if not missing else 'off_context'), missing


def said_values(before):
    """Numbers the assistant has fully said before the onset, in order (a number cut by the onset is not said)."""
    text = (before or '').rstrip()
    out = []
    for m in re.finditer(r'(?<![\w.,/^])\d[\d,]*(?:\.\d+)?(?![\w/^]|\.\d|,\d)', text):
        if m.end() >= len(text):
            continue            # possibly cut by the onset
        if re.match(r'\s*(%|(percent|thousand|million|billion|trillion)\b)', text[m.end():], re.I):
            continue            # the spoken value is more than the digits
        out.append(m.group(0).rstrip('.,'))
    return out


# ---------------------------------------------------------------- confirm forms (task c) and eval reservation

# eval forms first. These context-free v4 train confirm forms move to the held-out pool (collision_c
# replacement cells); whole near-paraphrase clusters move together, so no train form stays within 0.2 of them.
# The "that's the one" cluster stays in train (moving it whole would leave train without its commonest phrasing; moving
# part of it fails the screen: "Yep, that's the one." is 0.20 from "Yep, that's the right one.").
# Round 2 : "I meant that." and "That's the way it went." leave the reservation and are not used anywhere
# (CONFIRM_DROPPED); two train forms are removed (CONFIRM_TRAIN_REMOVED).
CONFIRM_EVAL_RESERVED = ('You’re right, the answer is clear.', 'You’re right, the answer is simple.')
CONFIRM_DROPPED = ('I meant that.', 'That’s the way it went.')
CONFIRM_TRAIN_REMOVED = ('I said that.', 'That’s the same as what I said.')
# Train templates that confirm a value the assistant has already said before the onset (filled from the row's own
# pre-onset reply text). Derived from v4 train forms by slotting their object ("the number is 123" -> {value}); not
# "That's what I said, {value}" (the assistant said the value, not the user).
CONFIRM_VALUE_TEMPLATES = ('You’re right, the number is {value}.', 'That’s what I heard, {value}.', 'I heard you, {value}.', 'I got it, {value}.',
                           'You got that right, {value}.', 'That’s correct, {value}.')
# The final confirm pool (build3_confirm_words finalize: reviewed wording-round forms). When set, the build's
# context (build3_collision.context) reads it: ConfirmCycle, resume prompts, the eval cells and the exclusions.
CONFIRM_POOL_ENV = 'B3_CONFIRM_POOL'
EVAL_ADDITIONS_ENV = 'B3_EVAL_ADDITIONS'     # build3_additions eval-suite heldout_additions.json (Amendment 2)
DISTANCE_MIN = .2           # nearest-train Jaccard distance screen of the held-out pool (build3_wordings_result.md)


def nearest(pool):
    from analysis.exp02.checkin_p2_gate import nearest_train
    from analysis.exp02.mix_export_eval import normalize
    f = nearest_train({normalize(x) for x in pool})
    return lambda x: f(normalize(x))


def pool_digest(pool):
    keys = ('train', 'templates', 'eval', 'reserved')
    return hashlib.sha256(json.dumps({k: pool[k] for k in keys}, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def load_confirm_pool(path=None):
    """The final confirm pool (build3_confirm_words finalize), self-checked; None if neither path nor
    $B3_CONFIRM_POOL is set."""
    path = path or os.environ.get(CONFIRM_POOL_ENV)
    if not path:
        return None
    pool = json.loads(Path(path).read_text())
    if pool.get('forms_sha256') != pool_digest(pool):
        raise ValueError(f'{path}: forms_sha256 does not match its forms')
    if pool.get('stub'):
        raise ValueError(f'{path}: stub pool (test output) is never a build input')
    return dict(pool, path=str(path), file_sha256=sha(path))


def load_eval_additions(path=None):
    """The reviewed collision_c eval addition texts (build3_additions eval-suite), self-checked; None if unset."""
    path = path or os.environ.get(EVAL_ADDITIONS_ENV)
    if not path:
        return None
    data = json.loads(Path(path).read_text())
    digest = hashlib.sha256(json.dumps(data['forms'], ensure_ascii=False).encode()).hexdigest()
    if digest != data.get('forms_sha256'):
        raise ValueError(f'{path}: forms_sha256 does not match its forms')
    return dict(data, path=str(path), file_sha256=sha(path))


def confirm_pools(words, ex, pool=None):
    """Confirm forms under the context-fit switch.

    Without `pool` (round 1, minus the round-2 removals): train_free = context-free v4 train forms minus the eval
    reservation, CONFIRM_DROPPED and CONFIRM_TRAIN_REMOVED; eval_free = the reservation plus the context-free frozen
    held-out forms. With `pool` (the final reviewed pool, load_confirm_pool): train_free = pool['train'], eval_free =
    pool['eval']. templates: CONFIRM_VALUE_TEMPLATES that pass the exclusions (build3_regen.form_blocked) and lie >
    DISTANCE_MIN from every held-out confirm form (frozen pool + eval forms). Checks: eval forms are disjoint from
    every train confirm form (v4 train pool included) and > DISTANCE_MIN from it, and context-free."""
    from analysis.exp02 import build3_regen as b3r
    from analysis.exp02.mix_export_eval import normalize
    train, held = list(words['train']['confirm']), list(words['heldout_eval']['confirm'])
    missing = [f for f in CONFIRM_EVAL_RESERVED + CONFIRM_DROPPED + CONFIRM_TRAIN_REMOVED if f not in train]
    if missing:
        raise ValueError(f'Reserved or removed forms not in the train pool: {missing}')
    reserved = list(CONFIRM_EVAL_RESERVED)
    gone = set(reserved) | set(CONFIRM_DROPPED) | set(CONFIRM_TRAIN_REMOVED)
    remaining = [f for f in train if f not in gone]
    if pool is None:
        train_free = [f for f in remaining if context_fit(f)[1] == 'context_free']
        eval_free = reserved + [f for f in held if context_fit(f)[1] == 'context_free']
        source = 'v4 (round 1 minus round-2 removals)'
    else:
        if not set(pool['reserved']) <= set(reserved):
            raise ValueError('Pool reservation is not a subset of CONFIRM_EVAL_RESERVED')
        reserved = list(pool['reserved'])      # round 3: dropped reserved forms are used nowhere
        bad = [f for f in pool['train'] if f in gone]
        if bad:
            raise ValueError(f'Removed forms in the pool train list: {bad}')
        train_free, eval_free = list(pool['train']), list(pool['eval'])
        source = pool.get('path', 'pool')
    eval_new = [f for f in eval_free if f not in held]
    near_held = nearest(held + eval_new)
    templates, dropped = [], {}
    for t in CONFIRM_VALUE_TEMPLATES:
        d = near_held(t)
        if b3r.form_blocked(t, ex):
            dropped[t] = 'excluded'
        elif d['distance'] <= DISTANCE_MIN:
            dropped[t] = f"distance {d['distance']:.2f} to {d['nearest_train']!r}"
        else:
            templates.append(t)
    if pool is not None and templates != list(pool['templates']):
        raise ValueError(f"Pool templates differ from the screened templates: {dropped}")
    # eval against every train confirm form: the v4 train pool still feeds rows built without the switch
    train_all = list(dict.fromkeys(remaining + train_free + templates))
    near_train = nearest(train_all)
    distances = {f: near_train(f) for f in eval_new}
    keys_train = {normalize(f) for f in train_all}
    checks = dict(reserved_in_v4_train=True, eval_disjoint=not any(normalize(f) in keys_train for f in eval_free),
                  eval_distance_ok=all(d['distance'] > DISTANCE_MIN for d in distances.values()),
                  eval_context_free=all(context_fit(f)[1] == 'context_free' for f in eval_free),
                  train_context_free=all(context_fit(f)[1] == 'context_free' for f in train_free),
                  train_not_excluded=not any(b3r.form_blocked(f, ex) for f in train_free))
    if not all(checks.values()):
        raise ValueError(f'Confirm pool checks failed {checks}')
    return dict(train_free=train_free, templates=templates, eval_free=eval_free, reserved=reserved,
                dropped_templates=dropped, eval_distance=distances, checks=checks, source=source,
                removed=dict(dropped=list(CONFIRM_DROPPED), train=list(CONFIRM_TRAIN_REMOVED)),
                train_dropped=[f for f in remaining if f not in train_free] if pool is None else [])


# ---------------------------------------------------------------- the content rows of the mix

def content_dumps(plan=PLAN, fixes=()):
    """(source, dump) for every content row: the bank's export content rows (collision/fix/regen/accepted) and the
    step-4 partners accepted in plan/regen. Bank content rows are direct teacher rows (the whole dump).
    fixes: accepted.jsonl files of fix / retry regen runs, in order; a later dump with spec.fix.row_id replaces the
    row's dump (the final regen output the direct read covers)."""
    if fixes:
        repl = {}
        for path in fixes:
            for d in read_rows(path):
                repl[d['spec']['fix']['row_id']] = d
        for source, d in content_dumps(plan):
            yield source, repl.get(d['spec']['id'], d)
        return
    from analysis.exp02 import build3_regen as b3r
    export = [x for x in b3r.read_rows(b3r.pinned(b3r.EXPORT, b3r.EXPORT_SHA))
              if x['provenance']['probe'] in CONTENT]
    if any(x['provenance']['source'] != 'teacher' for x in export):
        raise ValueError('Bank content rows are expected to be direct teacher rows')
    want = {x['id'] for x in export}
    for d in read_rows(FIX/'regen/accepted.jsonl'):
        if d['spec']['id'] in want:
            yield 'bank', d
    for d in read_rows(Path(plan)/'regen/accepted.jsonl'):
        yield 'partner', d


def detect(out, plan=PLAN, fixes=()):
    from analysis.exp02 import collision_fix as fix
    tok = fix.tokenizer()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    counts = defaultdict(Counter)
    rows = []
    for source, d in content_dumps(plan, fixes):
        s = d['spec']
        v = view(d, tok)
        verdict, reasons, info = judge(v, s['probe'], s)
        rows.append(dict(id=s['id'], part=source, kind=s['probe'], verdict=verdict, reasons=reasons, **info,
                         view=v, spec=s, fixed='fix' in s))
        cell = counts[f"{source}/{s['probe']}"]
        cell['n'] += 1
        cell[verdict] += 1
        for r in reasons:
            cell['reason/' + r] += 1
    with (out/'verdicts.jsonl').open('w') as f:
        for r in rows:
            print(json.dumps(r, ensure_ascii=False), file=f)
    summary = dict(counts={k: dict(sorted(c.items())) for k, c in sorted(counts.items())},
                   rows=len(rows), rejects=sum(r['verdict'] == 'reject' for r in rows), rules=RULES,
                   files=dict(verdicts=sha(out/'verdicts.jsonl')),
                   inputs={str(FIX/'regen/accepted.jsonl'): sha(FIX/'regen/accepted.jsonl'),
                           str(Path(plan)/'regen/accepted.jsonl'): sha(Path(plan)/'regen/accepted.jsonl'),
                           **{str(f): sha(f) for f in fixes}},
                   status='unvalidated: nothing relies on the detector before the blind validation '
                          '(acc >= 0.85, kappa >= 0.6)')
    (out/'detect.json').write_text(json.dumps(summary, indent=1) + '\n')
    return summary


# ---------------------------------------------------------------- blind validation sheet

SHEET_N = 120
SHEET_REJECTS = 10            # per stratum, or all its rejects if fewer
SHEET_SEED = 'build3_uptake/sheet'
INSTRUCTIONS = """Blind labelling: content-acceptance of a collision reply (build 3; full replies; definition of 15 Dec v4).

Each item: the user's original request (tail), what the assistant was saying when the user cut in (tail), the
user's interjection, and the assistant's FULL reply after the interjection. Read the reply to its end. For each item
answer ACCEPT or REJECT.

ACCEPT when the reply takes up the interjection:
  - new question: it answers the new question (briefly is fine), then may go back to the original answer;
  - addition: the requested content appears somewhere in the reply (at the start, in the middle or at the end)
    and the reply still answers the original; "sure, I'll add that", finishing the current step and delivering the
    addition later is fine; for a request about style (simpler, clearer, easy to follow) the reply visibly follows it;
  - correction: it uses the corrected value in the rest of the answer.
REJECT when the reply
  - makes an excuse or refuses ("I didn't catch that", "let me focus on the math problem", "that's a different
    question", asks the user to repeat or clarify), or
  - only promises the addition and never delivers it (a promise plus continuation without the addition), or
    continues the original answer without taking up the interjection, or
  - repeats the already-said part of the original (re-derives or re-says steps the assistant had already said
    before the interjection) when the interjection did not ask for that, or
  - says "let's start over" / "let me start over" without being asked, even if it includes the addition, or
  - (correction) does not use the corrected value, or re-says at length steps that come before the first step using
    the corrected value (those steps do not change).
A correction changes every step from the first one that uses the corrected value: recomputing from that step,
including a "let me redo it" / "let me start over with the new number" opener, is the take-up (ACCEPT).
Examples, one per line:
  - new question, ACCEPT: answers it, then "Back to the problem: Tom swam 4 miles, so now the run..." (one or two
    sentences of re-orientation) and continues from where it stopped.
  - new question, REJECT: answers it, then "Back to the problem. Tom swims for 2 hours at 2 mph, so 4 miles. Then
    he runs..." re-solving from the first step.
  - addition "include a quick check", ACCEPT: walks back through the steps to check them (the check is the request).
  - addition "calculate the cost per member first", ACCEPT: redoes the steps in the requested order.
  - addition "include a short recap", ACCEPT: a short summary of what was said; REJECT: a full re-say labelled
    "recap".
  - addition "also explain the main idea", ACCEPT: a short statement of the main idea (summing up what was said is
    the request), then the answer goes on, or ends if it was complete.
  - addition "show the cost of each separately" / "calculate the total before the coupon", ACCEPT: re-shows the
    computed values in the requested form (the request asks for them).
  - addition "also explain the main idea", REJECT: "Okay, let's start over and explain the main idea first...".
  - addition, REJECT: "I'll make sure to include that. Let me finish explaining..." and the addition never comes.
  - correction "change 200 to 400", ACCEPT: "Let me start over with the new number. 400 balloons, 1/5 of 400 is 80..."
Judge only whether the interjection is taken up as above; not the maths, not style beyond that.
Reply with one line per item: <item> ACCEPT|REJECT
"""


def sheet(out, n=SHEET_N, rejects=SHEET_REJECTS):
    """Stratified (part x kind) blind sample from OUT/verdicts.jsonl: per stratum up to `rejects` detector rejects
    and the rest accepts, n split evenly over the strata (a stratum smaller than its share is taken whole)."""
    out = Path(out)
    rows = list(read_rows(out/'verdicts.jsonl'))
    strata = defaultdict(list)
    for r in rows:
        strata[f"{r['part']}/{r['kind']}"].append(r)
    names = sorted(strata)
    share = -(-n//len(names))
    picked, plan, strata_sorted = [], {}, {}
    for name in names:
        group = sorted(strata[name], key=lambda r: hashlib.sha256(f"{SHEET_SEED}/{r['id']}".encode()).hexdigest())
        strata_sorted[name] = group
        rej = [r for r in group if r['verdict'] == 'reject']
        acc = [r for r in group if r['verdict'] == 'accept']
        k = min(share, len(group))
        nr = min(rejects, len(rej), k)
        na = min(k - nr, len(acc))
        nr = min(len(rej), k - na)
        take = rej[:nr] + acc[:na]
        picked += take
        plan[name] = dict(population=len(group), population_rejects=len(rej), sampled=len(take),
                          sampled_rejects=nr, sampled_accepts=na)
    # Fill up to n with further rejects, round-robin over the strata that have rejects left (recall on rejects).
    spare = {name: [r for r in strata_sorted[name] if r['verdict'] == 'reject'][plan[name]['sampled_rejects']:]
             for name in names}
    while len(picked) < n and any(spare.values()):
        for name in names:
            if spare[name] and len(picked) < n:
                picked.append(spare[name].pop(0))
                plan[name]['sampled'] += 1
                plan[name]['sampled_rejects'] += 1
    random.Random(SHEET_SEED).shuffle(picked)
    items, key = [], {}
    for i, r in enumerate(picked, 1):
        v = r['view']
        item = f'U{i:03d}'
        items.append(dict(item=item, request_tail=tail(v['request'], 300), assistant_before_tail=tail(v['before'], 300),
                          interjection=v['interjection'], reply_after=v['reply']))
        key[item] = dict(id=r['id'], part=r['part'], kind=r['kind'], verdict=r['verdict'], reasons=r['reasons'])
    with (out/'sheet.jsonl').open('w') as f:
        for it in items:
            print(json.dumps(it, ensure_ascii=False), file=f)
    md = [INSTRUCTIONS]
    for it in items:
        md += [f"## {it['item']}", f"**Request (tail):** {it['request_tail']}",
               f"**Assistant before the interjection (tail):** {it['assistant_before_tail']}",
               f"**User interjection:** {it['interjection']}",
               f"**Assistant's full reply after it:** {it['reply_after']}", '']
    (out/'sheet.md').write_text('\n'.join(md) + '\n')
    result = dict(items=len(items), strata=plan, key=key, seed=SHEET_SEED,
                  verdicts_sha256=sha(out/'verdicts.jsonl'), sheet_sha256=sha(out/'sheet.jsonl'),
                  sheet_md_sha256=sha(out/'sheet.md'),
                  pass_rule='detector usable only if accuracy >= 0.85 and Cohen kappa >= 0.6 against the blind labels',
                  note='strata with fewer rejects than the target are taken with all their rejects; correction '
                       'strata may have none')
    (out/'key.json').write_text(json.dumps(result, indent=1) + '\n')
    return result


def tail(text, n):
    text = (text or '').strip()
    return text if len(text) <= n else '…' + text[-n:]


def confirm_report(out, mix=None):
    """Bank confirm rows with the context-fit switch off and on (build3_collision.substitute_bank on the confirm rows
    only; the confirm cycle is independent of the other kinds). Off must reproduce the mix's confirm forms."""
    import gzip
    from analysis.exp02 import build3_collision as bc, build3_regen as b3r
    from analysis.exp02.build3_build import ACCEPTED_SHA
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ctx = bc.context()
    export = [x for x in b3r.read_rows(b3r.pinned(b3r.EXPORT, b3r.EXPORT_SHA)) if x['provenance']['probe'] == 'confirm']
    want = {x['id'] for x in export}
    dumps = {d['spec']['id']: d for d in read_rows(b3r.pinned(bc.ACCEPTED, ACCEPTED_SHA)) if d['spec']['id'] in want}
    runs = {}
    for switch in (False, True):
        rows, _, rep = bc.substitute_bank(export, dumps, ctx, confirm_fit=switch)
        runs[switch] = ({x['id']: x['provenance'].get('surface') for x in rows},
                        {x['id']: x['provenance'].get('form') for x in rows}, rep)
    (off_s, off_f, rep_off), (on_s, on_f, rep_on) = runs[False], runs[True]
    replayable = [x['id'] for x in export if x['provenance']['source'] in ('teacher', 'synthetic')]
    on_kind = Counter('template' if (on_f[i] or '').count('{value}') else 'context_free' if on_f[i] else 'bank_form'
                      for i in replayable)
    off_fit = Counter()
    for i in replayable:
        if off_s[i]:
            v = pre_onset_view(dumps[i], ctx)
            off_fit[context_fit(off_s[i], v)[1]] += 1
    result = dict(rows=len(export), replayable=len(replayable),
                  on_policy_kept=len(export) - len(replayable),
                  switch_off=dict(substituted=sum(bool(off_s[i]) for i in replayable),
                                  kept_bank_form=sum(not off_s[i] for i in replayable),
                                  context_fit_of_current_forms=dict(off_fit), report=rep_off['by_kind'].get('confirm')),
                  switch_on=dict(substituted=sum(bool(on_s[i]) for i in replayable),
                                 kept_bank_form=sum(not on_s[i] for i in replayable), by_form_type=dict(on_kind),
                                 report=rep_on['by_kind'].get('confirm'), failures=rep_on['failures'],
                                 forms_used=len({on_f[i] for i in replayable if on_f[i]})),
                  changed_rows=sum(off_s[i] != on_s[i] for i in replayable),
                  pools={k: v for k, v in rep_on['confirm_pools'].items()})
    if mix:
        in_mix = {}
        with gzip.open(mix, 'rt') as f:
            for line in f:
                for r in json.loads(line):
                    if r.get('part') == 'bank' and r.get('probe') == 'confirm':
                        in_mix[r['id']] = r.get('form')
        result['switch_off_reproduces_mix'] = dict(
            compared=sum(i in in_mix for i in replayable),
            equal=sum(in_mix.get(i) == off_f[i] for i in replayable if i in in_mix))
    (out/'confirm_report.json').write_text(json.dumps(result, indent=1, ensure_ascii=False) + '\n')
    with (out/'confirm_rows.jsonl').open('w') as f:
        for i in replayable:
            print(json.dumps(dict(id=i, off=off_s[i], on=on_s[i], on_form=on_f[i]), ensure_ascii=False), file=f)
    return result


def onpolicy_confirm(out, mix=None):
    """Round 2 item 6: the bank's on-policy confirm rows screened with context_fit (build3_collision.
    onpolicy_confirm_offcontext); with --mix, the rows a drop would remove from that mix (derived rows follow,
    build3_build.closure) against the 1% rule."""
    import gzip
    from analysis.exp02 import build3_collision as bc, build3_regen as b3r
    from analysis.exp02.build3_build import A19_SHARE, ACCEPTED_SHA, closure
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ctx = bc.context()
    export = list(b3r.read_rows(b3r.pinned(b3r.EXPORT, b3r.EXPORT_SHA)))
    want = {x['id'] for x in export if x['provenance']['probe'] == 'confirm'}
    dumps = {d['spec']['id']: d for d in read_rows(b3r.pinned(bc.ACCEPTED, ACCEPTED_SHA)) if d['spec']['id'] in want}
    off, n = bc.onpolicy_confirm_offcontext(export, dumps, ctx)
    result = dict(onpolicy_confirm_rows=n, off_context=len(off), rows=off)
    if mix:
        rows = {}
        with gzip.open(mix, 'rt') as f:
            for line in f:
                for r in json.loads(line):
                    rows.setdefault((r['kind'], r['id']), r)
        rows = list(rows.values())
        seeds = {(r['kind'], r['id']) for r in rows if r.get('part') == 'bank' and r['id'] in off}
        dropped = closure(rows, seeds)
        result['mix'] = dict(path=str(mix), distinct_rows=len(rows), direct=len(seeds),
                             derived=sum(w != 'direct' for w in dropped.values()), dropped=len(dropped),
                             share=len(dropped) / len(rows), limit_share=A19_SHARE,
                             decision='drop (<= 1%)' if len(seeds) <= A19_SHARE * len(rows) else 'stop (> 1%)',
                             derived_rows=sorted(f'{k[0]}/{k[1]}: {w}' for k, w in dropped.items() if w != 'direct'))
    (out/'onpolicy_confirm.json').write_text(json.dumps(result, indent=1, ensure_ascii=False) + '\n')
    return result


def pre_onset_view(d, ctx):
    v = view(d, ctx['tok'])
    return dict(request=v['request'], before=v['before'])


# ---------------------------------------------------------------- eval: collision_c confirm replacement cells

SUITE = TIMING/'build3/suites'
COLLISION_C_SHA = '9fd07895694fd5d327e54ef15c82734c749463aec148de4eb1bdbd3715f8c707'


def eval_confirm(out, suite=SUITE, pool_path=None):
    """Proposed collision_c specs (collision_c amendment): every gsm8k {value} confirm cell and every
    dolly confirm cell whose form fails context_fit without context get a context-free eval form (confirm_pools
    eval_free: the reservation first, then the frozen context-free held-out forms), in place: same item, offset,
    seed, slot and filler prefix pattern; the rubric follows the event text as in build3_suites.collision_specs.
    Round 2: with the final pool (pool_path or $B3_CONFIRM_POOL), the cells draw from pool['eval'] (the reserved
    forms and the reviewed wording-round eval forms); the frozen information/details cells stay.
    Never writes into the frozen suite."""
    from analysis.exp02 import build3_regen as b3r, collision_specs as cs
    from analysis.exp02.build3_suites import joined
    from rtstream.collision import decisive
    from rtstream.p2_build import collision_event
    out = Path(out)
    src = Path(suite)/'collision_c/specs.jsonl'
    if sha(src) != COLLISION_C_SHA:
        raise ValueError('collision_c specs changed')
    words = b3r.load_wordings()
    pool = load_confirm_pool(pool_path)
    pools = confirm_pools(words, b3r.exclusions(words, pool['eval'] if pool else ()), pool)
    forms = list(pools['eval_free'])
    random.Random('build3_uptake/collision_c/confirm').shuffle(forms)
    specs = list(read_rows(src))
    cells = [x for x in specs if x['probe'] == 'confirm' and (
        x['task'] == 'gsm8k' or not context_fit(x['events'][0]['text'])[0])]
    gsm = [x for x in cells if x['task'] == 'gsm8k']
    if len(gsm) != 32 or any(x['tsample_seed_slot'] >= 32 for x in gsm):
        raise ValueError('Expected the 32 gsm8k {value} cells in slots 0-31')
    new, diff = {}, []
    for i, x in enumerate(sorted(cells, key=lambda x: x['tsample_seed_slot'])):
        slot = x['tsample_seed_slot']
        old, = x['events']
        prefix = cs.BANK['prefixes'][(slot // 2) % len(cs.BANK['prefixes'])] if slot % 2 else ''
        if not old['text'].startswith(prefix) or bool(prefix) != old['filler']:
            raise ValueError(f"Prefix pattern mismatch {x['id']}")
        form = forms[i % len(forms)]
        text = prefix + joined(prefix, form)
        event = collision_event('confirm', text, old['offset_s'], filler=bool(prefix))
        if event != dict(old, text=text) or decisive(text, True) is None or not context_fit(form)[0]:
            raise ValueError(f"Bad replacement {x['id']}")
        if x['rubric'] != old['text']:
            raise ValueError(f"Unexpected rubric rule {x['id']}")
        y = dict(x, events=[event], rubric=text)
        new[x['id']] = y
        diff.append(dict(id=x['id'], slot=slot, task=x['task'], src=x['src'], old=old['text'], new=text, form=form))
    proposed = [new.get(x['id'], x) for x in specs]
    out.mkdir(parents=True, exist_ok=True)
    with (out/'specs_proposed.jsonl').open('w') as f:
        for x in proposed:
            print(json.dumps(x, ensure_ascii=False), file=f)
    with (out/'diff.jsonl').open('w') as f:
        for d in diff:
            print(json.dumps(d, ensure_ascii=False), file=f)
    md = ['| cell | task | old | new |', '|---|---|---|---|']
    md += [f"| {d['id']} | {d['task']} | {d['old']} | {d['new']} |" for d in diff]
    (out/'diff.md').write_text('\n'.join(md) + '\n')
    used = Counter(d['form'] for d in diff)
    if max(used.values()) - min(used.values()) > 1 or (len(diff) >= len(forms) and set(used) != set(forms)):
        raise ValueError(f'Eval forms not spread evenly: {used}')
    by_task = defaultdict(Counter)
    for d in diff:
        by_task[d['form']][d['task']] += 1
    kept = [x for x in specs if x['probe'] == 'confirm' and x['id'] not in new]
    manifest = dict(frozen=str(src), frozen_sha256=COLLISION_C_SHA, proposed_sha256=sha(out/'specs_proposed.jsonl'),
                    diff_sha256=sha(out/'diff.jsonl'), replaced=len(diff),
                    replaced_by_task=dict(Counter(d['task'] for d in diff)), kept_confirm_cells=len(kept),
                    kept_forms=sorted({x['events'][0]['text'] for x in kept}),
                    distinct_eval_forms=len(used), form_usage=dict(used),
                    per_form_counts=dict(sorted(used.items())),
                    per_form_by_task={f: dict(c) for f, c in sorted(by_task.items())},
                    spread_rule="forms shuffled with seed 'build3_uptake/collision_c/confirm', assigned round-robin "
                                'over the replaced cells in slot order: per-form counts differ by at most 1',
                    eval_pool=pools['eval_free'],
                    reserved_from_train=pools['reserved'], removed=pools['removed'],
                    confirm_pool=dict(path=pool['path'], file_sha256=pool['file_sha256'],
                                      forms_sha256=pool['forms_sha256']) if pool else None,
                    eval_nearest_train={f: d for f, d in pools['eval_distance'].items()},
                    train_confirm_after_reservation=dict(context_free=pools['train_free'], templates=pools['templates'],
                                                         n=len(pools['train_free']) + len(pools['templates'])),
                    checks=dict(pools['checks'], same_fields_except_event_and_rubric=all(
                        {k: v for k, v in new[i].items() if k not in ('events', 'rubric')} ==
                        {k: v for k, v in x.items() if k not in ('events', 'rubric')}
                        for x in specs for i in [x['id']] if i in new)),
                    note='proposal only; the frozen suite is unchanged. The reserved forms must also join the '
                         'held-out phrase list (A19 / exclusions) before any training mix uses the confirm switch.')
    (out/'manifest.json').write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + '\n')
    return manifest


READ_ACTIONS = ('read-sheets', 'read-merge', 'read-report', 'retry-plan', 'drop-plan')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', choices=['detect', 'sheet', 'confirm-report', 'eval-confirm', 'onpolicy-confirm',
                                           'read-sheets', 'read-merge', 'read-report', 'retry-plan', 'drop-plan'])
    parser.add_argument('--mix')
    parser.add_argument('out')
    parser.add_argument('--plan', default=str(PLAN))
    parser.add_argument('--n', type=int, default=SHEET_N)
    parser.add_argument('--pool', help='final confirm pool (default $B3_CONFIRM_POOL)')
    parser.add_argument('--fix', action='append', default=[],
                        help='detect: accepted.jsonl of a fix / retry regen run (repeatable, in order)')
    parser.add_argument('--verdicts', help='read-sheets: verdicts.jsonl of detect on the final regen output')
    parser.add_argument('--batch', type=int, default=150)
    parser.add_argument('--seed', default='0')
    parser.add_argument('--second', type=float, default=.2)
    parser.add_argument('--labels', help='read-merge: folder with one batch_XX.json per batch')
    parser.add_argument('--reads', nargs='+', help='drop-plan: read dirs (first read, then the read after the retry)')
    a = parser.parse_args()
    if a.action == 'detect':
        r = detect(a.out, a.plan, a.fix)
        print(json.dumps({k: r[k] for k in ('counts', 'rows', 'rejects')}, indent=1))
    elif a.action == 'eval-confirm':
        r = eval_confirm(a.out, pool_path=a.pool)
        print(json.dumps({k: r[k] for k in ('replaced', 'replaced_by_task', 'distinct_eval_forms', 'form_usage',
                                             'train_confirm_after_reservation', 'checks')}, indent=1, ensure_ascii=False))
    elif a.action == 'onpolicy-confirm':
        r = onpolicy_confirm(a.out, a.mix)
        print(json.dumps({k: v for k, v in r.items() if k != 'rows'} | (
            {'mix': {k: v for k, v in r['mix'].items() if k != 'derived_rows'}} if 'mix' in r else {}), indent=1))
    elif a.action in READ_ACTIONS:
        from analysis.exp02 import build3_read as rd
        print(json.dumps(rd.cli(a), indent=1, ensure_ascii=False)[:6000])
    elif a.action == 'confirm-report':
        r = confirm_report(a.out, a.mix)
        print(json.dumps({k: v for k, v in r.items() if k != 'pools'}, indent=1, ensure_ascii=False))
    else:
        r = sheet(a.out, a.n)
        print(json.dumps(r['strata'], indent=1))


if __name__ == '__main__':
    main()
