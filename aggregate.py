# Copyright 2026 Rajaramesh Reddy Guntakrindapalli
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json, numpy as np
rng = np.random.default_rng(0)
def ci(v, B=5000):
    v = np.array([x for x in v if x is not None], float); m = v.mean(); bs = [rng.choice(v, len(v)).mean() for _ in range(B)]
    return m, np.percentile(bs, 2.5), np.percentile(bs, 97.5)
def fmt(t, d=3): return f"{t[0]:.{d}f} [{t[1]:.{d}f}, {t[2]:.{d}f}]"
R = [json.loads(l) for l in open('fraud_main.jsonl')]; S = [json.loads(l) for l in open('fraud_sens.jsonl')]
assert all(r.get('att_reuse', 0.8) == 0.8 for r in R), 'fraud_main.jsonl must be generated with ATT_REUSE=0.8 (default)'
assert all(r.get('att_reuse', None) == 0.0 for r in S), 'fraud_sens.jsonl must be generated with ATT_REUSE=0.0: run  python3 fraud_sim.py 100 112 fraud_sens.jsonl 0.0'
out = {}
print('seeds', len(R), 'mean test txns', np.mean([r['n_test'] for r in R]), 'mean test positives', np.mean([r['n_pos_test'] for r in R]), 'prevalence', np.mean([r['n_pos_test']/r['n_test'] for r in R]))
systems = list(R[0]['systems'])
print('\nMAIN (30 seeds): AUPRC | recall@1%FPR')
for s in systems:
    print(f"{s:22s} AUPRC {fmt(ci([r['systems'][s]['auprc'] for r in R]))}  REC {fmt(ci([r['systems'][s]['recall'] for r in R]))}")
print('\nPer-threat recall @1%FPR')
for s in systems:
    print(f"{s:22s}", ' '.join(f"T{k}:{np.mean([r['systems'][s][f'rec_T{k}'] for r in R if r['systems'][s][f'rec_T{k}'] is not None]):.2f}" for k in (1,2,3,6,7)))
def paired(a, b, key, Rs=R):
    d = [r['systems'][a][key]-r['systems'][b][key] for r in Rs]; return ci(d)
print('\nPaired diffs (recall@1%FPR)')
for a, b in [('ARC-Pay','B2'),('ARC-Pay','B0'),('ARC-Pay','ARC w/o ICD'),('ARC-Pay','ARC w/o MUD'),('ARC-Pay','ARC w/o attestation'),('ARC-Pay','ARC w/o graph')]:
    print(a,'-',b, fmt(paired(a,b,'recall')), '| AUPRC', fmt(paired(a,b,'auprc')))
print('\nT1 recall diffs: ARC - ARC w/o ICD (main)', fmt(ci([r['systems']['ARC-Pay']['rec_T1']-r['systems']['ARC w/o ICD']['rec_T1'] for r in R])))
print('\nSENSITIVITY (no attacker-merchant reuse; 12 seeds)')
for s in ['B2','ARC-Pay','ARC w/o ICD','ARC w/o graph']:
    print(f"{s:22s} AUPRC {fmt(ci([r['systems'][s]['auprc'] for r in S]))} REC {fmt(ci([r['systems'][s]['recall'] for r in S]))} T1rec {fmt(ci([r['systems'][s]['rec_T1'] for r in S]))}")
print('ARC-ICD diff T1 (sens)', fmt(ci([r['systems']['ARC-Pay']['rec_T1']-r['systems']['ARC w/o ICD']['rec_T1'] for r in S])), ' overall rec', fmt(paired('ARC-Pay','ARC w/o ICD','recall',S)))
print('\nNOVEL-THREAT (leave-one-threat-out) recall@1%FPR')
for s in ['B2','ARC-Pay']:
    print(s, ' '.join(f"T{k}:{np.mean([r['novel'][s][f'T{k}'] for r in R if r['novel'][s][f'T{k}'] is not None]):.2f}" for k in (1,2,3,6,7)))
# selection
Z = [json.loads(l) for l in open('sel_main.jsonl')]
names = ['random','default','nominal','nominal-feasible','ARC-greedy','ARC-greedy(lam_u=100)','ARC-LA']
print('\nSELECTION (30 seeds x 80 customers)')
per_seed = {n: [] for n in names}; vio = {n: [] for n in names}; ab = {n: [] for n in names}; mu = {n: [] for n in names}
for z in Z:
    c = z['cust']
    for n in names:
        per_seed[n].append(np.mean([x[n]['rew']/x['oracle'] for x in c])); vio[n].append(np.mean([x[n]['viol']>0 for x in c]))
        ab[n].append(np.mean([x[n]['abst']/x['T'] for x in c])); mu[n].append(np.mean([x[n]['maxu'] for x in c]))
for n in names: print(f"{n:24s} RCR {fmt(ci(per_seed[n]))} viol-rate {np.mean(vio[n]):.3f} abstain {np.mean(ab[n]):.4f} peakUtil {np.mean(mu[n]):.3f}")
for a,b in [('ARC-LA','ARC-greedy'),('ARC-greedy','nominal-feasible'),('ARC-LA','nominal-feasible')]:
    print(a,'-',b, fmt(ci(np.array(per_seed[a])-np.array(per_seed[b])),4))
print('wins ARC-LA>ARC-greedy seeds', np.mean(np.array(per_seed['ARC-LA'])>np.array(per_seed['ARC-greedy'])))
