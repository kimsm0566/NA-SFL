"""Precomputed common network trace; no global RNG or training-state dependence."""
from copy import deepcopy
import hashlib
import json
import math
import random

GROUPS=[(0,3,9.,11.),(3,7,45.,55.),(7,10,90.,110.)]
def generate(rounds=20,seed=42):
    trace={}
    for rid in range(1,rounds+1):
        links=[]
        for lo,hi,low,high in GROUPS:
            for cid in range(lo,hi):
                link={}
                for direction in ('ul_mbps','dl_mbps'):
                    digest=hashlib.sha256(f'adaptive_network_v1:{seed}:{rid}:{cid}:{direction}'.encode()).digest()
                    link[direction]=random.Random(int.from_bytes(digest,'big')).uniform(low,high)
                links.append(link)
        trace[str(rid)]=links
    return trace

def validate_trace(system):
    trace=system.get('round_links')
    if not isinstance(trace,dict) or not trace:raise ValueError('explicit frozen round links required')
    for rid,links in trace.items():
        if str(int(rid))!=rid or int(rid)<1 or len(links)!=10:raise ValueError('round trace shape')
        for lo,hi,low,high in GROUPS:
            for cid in range(lo,hi):
                if set(links[cid])!={'ul_mbps','dl_mbps'}:raise ValueError('directions')
                for v in links[cid].values():
                    if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not low<=v<=high:raise ValueError('out of range')
    if system['links']!=trace['1']:raise ValueError('initial trace mismatch')
    return system

def for_round(system,rid):
    validate_trace(system)
    result=deepcopy(system);result['links']=deepcopy(result['round_links'][str(rid)])
    del result['round_links']
    result['resolved_round']=rid
    return result
