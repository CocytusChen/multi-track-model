"""Model-free P2 exercise. Never use stub completions as training targets."""
from rtstream import teacher, p2_build
from rtstream.format import Ids
from rtstream.stable_tok import StableTokenizer


def simulate(spec, tok, *, filtered=False, resume=None):
    """resume: forced token ids of the reply after an interjection (default: the fixed stub sentence); build3_repair's
    splice test compares a spliced dump with this simulator's dump for the same forced tokens."""
    t = teacher.Teacher.__new__(teacher.Teacher)
    t.tok, t.I = tok, Ids.of(tok)
    t.kc = teacher.kc_table()
    t.kc_i = teacher.kc_interject_table()
    t.kc_form = {'speech': teacher.kc_table('speech')}
    e = p2_build.episode(spec, tok, t.I, StableTokenizer(tok))
    # Deterministic plan long enough to cross all offsets and the filler window.
    plan = tok.encode((' First we calculate the distance, then we check the result against the original question.'
                       ' Next we examine each intermediate value and verify the calculation.') * 18,
                      add_special_tokens=False)
    if filtered:
        # Vary the fixture so P2's repeated eight-gram gate stays enabled.
        plan = tok.encode(''.join(f' For row {i} we add {i+1} and {i+2}, giving a total of {2*i+3}.'
                                  for i in range(32)), add_special_tokens=False)
    meta = tok.encode(' I should ask for clarification.', add_special_tokens=False) if filtered else []
    for _ in range(5000):
        t.advance(e)
        if e.m.done:
            e._pad()
            return p2_build.dump(e, tok)
        mode, e.gen = e.gen, None
        if t._room(e) <= 0:
            e.probe = False
            continue
        if mode == 'think':
            if meta and t._room(e) > len(meta)+2 and not e.main_done:
                t.absorb(e, mode, meta, True)
                meta = []
            else:
                t.absorb(e, mode, [], True)
        else:
            ids = plan[len(e.cur.reply):]
            if e.resume and resume is not None:
                ids = list(resume)[len(e.cur.reply):]
            elif e.resume:
                text = ' Thanks for the correction. I will fix the total.' if filtered else ' I will address the update.'
                ids = tok.encode(text, add_special_tokens=False)[len(e.cur.reply):]
            t.absorb(e, mode, ids, True)
    raise RuntimeError('Stub did not terminate')
