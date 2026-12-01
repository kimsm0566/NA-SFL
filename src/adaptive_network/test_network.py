from adaptive_network.network import generate,validate_trace,for_round
import pytest

def test_common_independent_trace():
    trace=generate();assert trace==generate() and trace!=generate(seed=43)
    s=dict(links=trace['1'],round_links=trace)
    validate_trace(s)
    values=[v for links in trace.values() for link in links for v in link.values()]
    assert len(set(values))==400
    assert for_round(s,2)['links']==trace['2'] and s['links']==trace['1']
    assert 'round_links' not in for_round(s,1)
    assert all(trace[str(r)][c]['ul_mbps']!=trace[str(r)][c]['dl_mbps'] for r in range(1,21) for c in range(10))

def test_bad_or_missing_round_rejected():
    trace=generate();s=dict(links=trace['1'],round_links=trace)
    with pytest.raises(KeyError):for_round(s,21)
    trace['2'][0]['ul_mbps']=12
    with pytest.raises(ValueError):validate_trace(s)
