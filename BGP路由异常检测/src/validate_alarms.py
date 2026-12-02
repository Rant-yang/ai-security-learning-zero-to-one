#!/usr/bin/env python3
import re
from pathlib import Path
import pandas as pd

HOME = Path.home()/'bgp-anomaly'
REL = HOME/'routing-anomaly-detection'/'data'/'caida_as_rel'/'serial-2'/'20240801.as-rel2.txt'

# provider -> customer 关系表
rel = {}
for line in open(REL):
    if line.startswith('#'): continue
    a, b, k = line.strip().split('|')[:3]
    if k == '0':
        rel[(a,b)] = 'p2p'; rel[(b,a)] = 'p2p'
    elif k == '-1':
        rel[(a,b)] = 'p2c'; rel[(b,a)] = 'c2p'
print(f'AC 关系记录: {len(rel)//2:,} 对')

PRIVATE = lambda a: 64512 <= a <= 65534 or 4200000000 <= a <= 4294967294

def clean(path):
    return [re.sub(r'[{}]', '', x).split(',')[0]
            for x in str(path).split(' ') if x.strip()]

def valley_free(path):
    '''合法路径 = c2p* [p2p]? p2c*'''
    types = []
    for u, v in zip(path, path[1:]):
        t = rel.get((u, v))
        if t is None: return False          # 无关系记录 -> 已经不是合法路径
        types.append(t)
    seen_peer = False
    state = 0                                # 0=上坡 1=已过 peer 2=下坡
    for t in types:
        if t == 'c2p':
            if state != 0: return False
        elif t == 'p2p':
            if state == 2: return False
            state = 1
        else:                                # p2c
            state = 2
    return True

def has_private(path):
    return any(PRIVATE(int(a)) for a in path)

def has_unknown_adj(path):
    return any((u, v) not in rel for u, v in zip(path, path[1:]))

ev = pd.read_csv(HOME/'alarm_events.csv')
rows = []
for _, r in ev.iterrows():
    p1, p2 = clean(r['path1']), clean(r['path2'])
    vf1, vf2 = valley_free(p1), valley_free(p2)
    priv = has_private(p1) or has_private(p2)
    unk = has_unknown_adj(p1) or has_unknown_adj(p2)
    rows.append(dict(prefix=r['prefix2'], vps=r['vps'], records=r['records'],
                     vf_before=vf1, vf_after=vf2, private=priv, unknown_adj=unk,
                     hit_p2=(not vf1) or (not vf2),
                     hit_p3=priv or unk,
                     path1=r['path1'], path2=r['path2']))
out = pd.DataFrame(rows)
out['hit_any'] = out['hit_p2'] | out['hit_p3']
out.to_csv(HOME/'alarm_validated.csv', index=False)

n = len(out)
print(f'\n=== 规则核对（共 {n} 个事件）===')
print(f'P2 valley-free 违反 : {out.hit_p2.sum():4d}  ({out.hit_p2.mean():.1%})')
print(f'P3 私有 ASN/无关系  : {out.hit_p3.sum():4d}  ({out.hit_p3.mean():.1%})')
print(f'至少命中一条        : {out.hit_any.sum():4d}  ({out.hit_any.mean():.1%})')
print(f'\n路由变更前合法、变更后违反 valley-free: {((out.vf_before) & (~out.vf_after)).sum()}')
print(f'变更前后都违反 valley-free          : {((~out.vf_before) & (~out.vf_after)).sum()}')
print(f'变更前后都合法                      : {(out.vf_before & out.vf_after).sum()}')
print('\n=== 命中事件示例 ===')
for _, r in out[out.hit_any].head(5).iterrows():
    print(f'{r.prefix:20s} vps={r.vps}  P2={r.hit_p2} P3={r.hit_p3}')
    print(f'   {r.path1}')
    print(f'-> {r.path2}')
