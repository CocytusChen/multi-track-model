from analysis.exp02.collision_phase1 import END, R, T, candidate, collisions, quant
from rtstream.drivers.common import Plan
from rtstream.format import Ids


def sample(tail):
    ids = [R, 1, END+1, 2, *tail]
    return dict(ids=ids, roles=['model']*2+['env']*2+['model']*len(tail),
                clock_at=[0, 1, 2, 2, *range(2, 2+len(tail))], arrivals=[[2, 1, 0, 1, 1]],
                spec=dict(id='test', task='null', kind='paste', events=[dict(label='backchannel', text='yeah')]))


def test_strict_boundary_and_repeated_open():
    for tail, delay in [([END], 0), ([R, 3, 4, END], 3), ([3, T], 1), ([4, T+2], 1)]:
        trace = sample(tail)
        assert candidate(trace['ids'])
        hit, = collisions(trace, lambda ids: ''.join(map(str, ids)))
        assert hit['delay'] == hit['tokens'] == delay
        assert hit['speech'] and hit['type'] == 'ack'
        assert hit['onset_delay'] == delay+1
    assert not candidate([R, END, END+1, 2])
    assert quant([4, 2, 1, 3]) == [2.5, 4]


def test_event_interleaves_without_closing():
    markers = Ids(T, R, T+2, END, {}, {0:END+1}, {}, {0:END+20})
    event = dict(kind='interject', label='correction', anchor='reply_start', offset_s=.02,
                 units=[(.02, [42], True, 0)], distinguish=0)
    m = Plan([1], [], 100, events=[event]).machine(markers)
    m.on_model(R)
    assert m.budget() == 1
    m.on_model(2)
    assert m.pending_env() == [END+1, 42]
    assert m.seg == R and not m.done
    m.on_model(3)
    assert m.seg == R and m.tl.clock == 3


def test_horizon_and_main_tail():
    trace = sample([3, 4])
    trace['arrivals'][0][1] = 0
    trace['spec']['units'] = [[0.04, ' add tax', False]]
    hit, = collisions(trace, lambda ids: ''.join(map(str, ids)))
    assert hit['type'] == 'new' and not hit['speech']
    assert hit['censored'] and hit['close_token'] == 'horizon'
    trace['spec']['units'][0][1] = '?'
    assert next(collisions(trace, str))['type'] == 'other'
