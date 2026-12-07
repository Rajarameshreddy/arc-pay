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

"""ARC-Pay agent-traffic simulator: fraud-detection experiment (Sections XI-B/C).
Synthetic data only. Embeddings are synthetic stand-ins (topic vectors + Gaussian noise)."""
import numpy as np, pandas as pd, json, sys, time, os
ATT_REUSE = float(os.environ.get('ATT_REUSE', 0.8))  # P(T1 attacker uses shared attacker-merchant pool)
from collections import defaultdict, deque
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

CATS = ['groceries','dining','fuel','travel','electronics','apparel','subscriptions','gift_cards']
K = len(CATS); D = 32
CAT_MU = np.log([90,55,45,400,250,90,20,100])
_tr = np.random.default_rng(12345)
TOPICS = _tr.normal(size=(K, D)); TOPICS /= np.linalg.norm(TOPICS, axis=1, keepdims=True)
DAY = 1440.0; WARM = 10*DAY; TEST_START = 20*DAY; END = 30*DAY
RISKY = [4, 7, 3, 5]  # electronics, gift_cards, travel, apparel
THREATS = {1:'T1 injection', 2:'T2 hijack', 3:'T3 split-spend', 6:'T6 card-testing', 7:'T7 collusion'}

def emb(mix, sigma, rng):
    v = mix + rng.normal(0, sigma/np.sqrt(D), D)
    return v/np.linalg.norm(v)
def icd(a, b): return 1.0 - float(a@b)

def simulate(seed, n_cust=150):
    rng = np.random.default_rng(seed)
    POOL = 600; ATT_POOL = list(range(POOL, POOL+30)); RING_POOL = list(range(POOL+30, POOL+36))
    custs = []; agents = []; card_id = 0
    for i in range(n_cust):
        s = float(np.exp(rng.normal(0, 0.3)))
        nc = int(rng.integers(2, 9)); cards = list(range(card_id, card_id+nc)); card_id += nc
        cp = rng.dirichlet(np.ones(K)*0.8)
        fam = rng.choice(POOL, 20, replace=False)
        custs.append(dict(s=s, cards=cards, cp=cp, fam=fam))
        for _ in range(1 + int(rng.random() < 0.3)):
            agents.append(dict(arid=len(agents), cust=i, Ld=450*s, Ltx=300*s))
    rows = []
    def add(t, kind, c, arid, card, m, cat, amt, y, th, icd_v=0.0, fa=1.0, iccm=0):
        rows.append((t, kind, c, arid, card, m, cat, amt, y, th, icd_v, fa, iccm))
    def legit_fa(): return float(rng.uniform(0.4,0.8)) if rng.random()<0.02 else float(rng.uniform(0.95,1.0))
    def pick_m(c, pnew=0.10):
        return int(rng.integers(0, POOL)) if rng.random() < pnew else int(rng.choice(c['fam']))
    # legitimate agent traffic
    for a in agents:
        c = custs[a['cust']]; nsess = rng.poisson(30*1.0)
        for ts in rng.uniform(0, END, nsess):
            size = 1 if rng.random() < 0.75 else int(rng.integers(2, 5))
            g0 = int(rng.choice(K, p=c['cp'])); intent = emb(TOPICS[g0], 0.6, rng)
            for j in range(size):
                g = g0 if rng.random() < 0.8 else int(rng.choice(K, p=c['cp']))
                if rng.random() < 0.15:
                    g2 = int(rng.choice(K)); w = rng.uniform(0.1, 0.4); mix = (1-w)*TOPICS[g]+w*TOPICS[g2]
                else: mix = TOPICS[g]
                cart = emb(mix, 0.6, rng)
                amt = float(np.exp(CAT_MU[g] + 0.55*rng.normal())*c['s'])
                add(ts+rng.uniform(0,10)*(j>0), 'A', a['cust'], a['arid'], int(rng.choice(c['cards'])), pick_m(c), g, amt, 0, 0,
                    icd(intent, cart), legit_fa(), int(rng.random()<0.02))
    # human traffic
    for i, c in enumerate(custs):
        n = rng.poisson(30*1.8)
        for ts in rng.uniform(0, END, n):
            hr = (rng.normal(14, 4)) % 24; t = np.floor(ts/DAY)*DAY + hr*60
            g = int(rng.choice(K, p=c['cp']))
            add(t, 'H', i, -1, int(rng.choice(c['cards'])), pick_m(c, 0.15), g, float(np.exp(CAT_MU[g]+0.6*rng.normal())*c['s']), 0, 0)
    # human fraud (stolen card): used to train the human-trained baseline B0
    for _ in range(25):
        c = custs[int(rng.integers(n_cust))]; card = int(rng.choice(c['cards'])); t0 = rng.uniform(WARM, END)
        for j in range(int(rng.integers(1, 6))):
            g = int(rng.choice(RISKY)); add(t0+rng.uniform(0,15), 'H', custs.index(c), -1, card, int(rng.integers(0, POOL)), g,
                float(np.exp(CAT_MU[g]+0.55*rng.normal())*c['s']*rng.uniform(1.5,4)), 1, 9)
    # --- agent attacks (days 10-30) ---
    def rand_agent(): return agents[int(rng.integers(len(agents)))]
    def tw(i, span=0.0):  # stratify incidents: even -> training window, odd -> test window
        lo, hi = (WARM, TEST_START) if i % 2 == 0 else (TEST_START, END)
        return rng.uniform(lo, hi - span)
    for ii in range(24):  # T1 prompt-injection purchases
        a = rand_agent(); c = custs[a['cust']]; g0 = int(rng.choice(K, p=c['cp'])); intent = emb(TOPICS[g0], 0.6, rng)
        t0 = tw(ii, 10)
        for j in range(int(rng.integers(1, 3))):
            g = int(rng.choice([7,4,3], p=[.5,.3,.2])); w = rng.uniform(0.3, 0.85)
            cart = emb((1-w)*TOPICS[g0]+w*TOPICS[g], 0.6, rng)
            m = int(rng.choice(ATT_POOL)) if rng.random()<ATT_REUSE else int(rng.integers(POOL))
            add(t0+rng.uniform(0,5)*j, 'A', a['cust'], a['arid'], int(rng.choice(c['cards'])), m, g,
                float(np.exp(CAT_MU[g]+0.55*rng.normal())*c['s']*rng.uniform(1,2.5)), 1, 1, icd(intent, cart), legit_fa(), int(rng.random()<0.02))
    for ii in range(6):   # T2 hijacked agent credential
        a = rand_agent(); c = custs[a['cust']]; top = int(np.argmax(c['cp'])); intent = emb(TOPICS[top], 0.6, rng)
        t0 = tw(ii, 40); span = rng.uniform(5, 30)
        for j in range(int(rng.integers(3, 9))):
            g = int(rng.choice(RISKY)); cart = emb(TOPICS[g], 0.6, rng)
            m = int(rng.choice(ATT_POOL)) if rng.random()<0.7 else int(rng.integers(POOL))
            fa = float(rng.uniform(0, 0.4)) if rng.random()<0.85 else legit_fa()
            add(t0+rng.uniform(0, span), 'A', a['cust'], a['arid'], int(rng.choice(c['cards'])), m, g,
                float(np.exp(CAT_MU[g]+0.55*rng.normal())*c['s']*rng.uniform(1.5,4)), 1, 2, icd(intent, cart), fa, int(rng.random()<0.8))
    for ii in range(6):   # T3 split-spend escalation across cards; only txns pushing burn above L_day are positives
        a = rand_agent(); c = custs[a['cust']]; k = rng.uniform(2, 4)
        m_n = int(np.ceil(k*a['Ld']/(0.725*a['Ltx']))); span = rng.uniform(60, 180); t0 = tw(ii, 200)
        times = np.sort(t0 + rng.uniform(0, span, m_n)); cum = 0.0
        g0 = int(rng.choice(K, p=c['cp'])); intent = emb(TOPICS[g0], 0.6, rng)
        for j, t in enumerate(times):
            amt = float(a['Ltx']*rng.uniform(0.5, 0.95)); cum += amt; pos = int(cum > a['Ld'])
            cart = emb(TOPICS[g0], 0.6, rng)
            add(t, 'A', a['cust'], a['arid'], c['cards'][j % len(c['cards'])], pick_m(c, 0.5), g0, amt, pos, 3*pos,
                icd(intent, cart), legit_fa(), int(rng.random()<0.02))
    for ii in range(4):   # T6 card testing
        a = rand_agent(); c = custs[a['cust']]; top = int(np.argmax(c['cp'])); intent = emb(TOPICS[top], 0.6, rng)
        span = rng.uniform(2, 15); t0 = tw(ii, 20); fl = rng.random() < 0.5
        for j in range(int(rng.integers(10, 26))):
            g = int(rng.integers(K)); cart = emb(TOPICS[g], 0.6, rng)
            add(t0+rng.uniform(0, span), 'A', a['cust'], a['arid'], c['cards'][j % len(c['cards'])], int(rng.integers(POOL)), g,
                float(rng.uniform(0.5, 3)), 1, 6, icd(intent, cart), float(rng.uniform(0,.4)) if fl else legit_fa(), int(fl and rng.random()<0.7))
    for ri in range(2):   # T7 collusive agent-merchant rings (one per window)
      ring = rng.choice(len(agents), 10, replace=False); rm = list(rng.choice(RING_POOL, 4, replace=False)); t0 = tw(ri, 6*DAY)
      for ai in ring:
          a = agents[ai]; c = custs[a['cust']]; g = 4
          for _ in range(int(rng.integers(2, 6))):
              intent = emb(TOPICS[g], 0.6, rng); cart = emb(TOPICS[g], 0.6, rng)
              add(t0+rng.uniform(0, 5*DAY), 'A', a['cust'], a['arid'], int(rng.choice(c['cards'])), int(rng.choice(rm)), g,
                  float(np.exp(CAT_MU[g]+0.55*rng.normal())*c['s']*rng.uniform(0.8,1.3)), 1, 7, icd(intent, cart), legit_fa(), int(rng.random()<0.02))
    df = pd.DataFrame(rows, columns=['t','kind','cust','arid','card','m','cat','amt','y','th','icd','fa','iccm'])
    return df.sort_values('t', kind='stable').reset_index(drop=True), agents

FEATS = ['log_amt','amt_z','m_new_card','card_c10','card_c60','hr_sin','hr_cos','cat',
         'ar_c10','ar_c60','burn24','ar_dmerch60','ar_dcard60','m_new_arid','mud','icd','fa','iccm','m_conv7','log_mprior']
BASE = FEATS[:8]; AGENT = FEATS[8:14]; MUD = ['mud']; ICD = ['icd']; ATT = ['fa','iccm']; GRAPH = ['m_conv7','log_mprior']

def features(df, agents):
    n = len(df); X = np.zeros((n, len(FEATS))); ix = {f:i for i,f in enumerate(FEATS)}
    t = df.t.values; kind = df.kind.values; arid = df.arid.values; card = df.card.values; m = df.m.values
    amt = df.amt.values; cat = df.cat.values; Ld = {a['arid']: a['Ld'] for a in agents}
    warm = df[df.t < WARM]
    cg = warm.assign(l=np.log(warm.amt)).groupby('card').l.agg(['mean','std'])
    gm, gs = np.log(df.amt[df.t<WARM]).mean(), np.log(df.amt[df.t<WARM]).std()
    wa = warm[warm.arid>=0].assign(day=lambda d: (d.t//DAY)).groupby(['arid','day']).amt.sum().reset_index()
    wa['f'] = wa.apply(lambda r: r.amt/Ld[int(r.arid)], axis=1)
    bl = wa.groupby('arid').f.agg(['mean','std']).fillna(0.0)
    card_t = defaultdict(deque); card_m = defaultdict(set); ar = defaultdict(deque); ar_m = defaultdict(set)
    m_first = defaultdict(deque); m_seen = defaultdict(set); m_cnt = defaultdict(int)
    for i in range(n):
        ti = t[i]; c = card[i]; q = card_t[c]
        while q and q[0] < ti-60: q.popleft()
        X[i, ix['card_c60']] = len(q); X[i, ix['card_c10']] = sum(1 for x in q if x >= ti-10)
        q.append(ti)
        X[i, ix['m_new_card']] = float(m[i] not in card_m[c]); card_m[c].add(m[i])
        mu, sd = (cg['mean'].get(c, gm), cg['std'].get(c, gs)); sd = gs if (sd is None or np.isnan(sd) or sd < 0.2) else sd
        X[i, ix['log_amt']] = np.log(amt[i]); X[i, ix['amt_z']] = (np.log(amt[i]) - (gm if np.isnan(mu) else mu))/sd
        hr = (ti % DAY)/60.0; X[i, ix['hr_sin']] = np.sin(2*np.pi*hr/24); X[i, ix['hr_cos']] = np.cos(2*np.pi*hr/24); X[i, ix['cat']] = cat[i]
        if arid[i] >= 0:
            a = arid[i]; w = ar[a]
            while w and w[0][0] < ti-DAY: w.popleft()
            X[i, ix['ar_c10']] = sum(1 for e in w if e[0] >= ti-10); X[i, ix['ar_c60']] = sum(1 for e in w if e[0] >= ti-60)
            burn = (sum(e[1] for e in w) + amt[i])/Ld[a]; X[i, ix['burn24']] = burn
            X[i, ix['ar_dmerch60']] = len({e[2] for e in w if e[0] >= ti-60}); X[i, ix['ar_dcard60']] = len({e[3] for e in w if e[0] >= ti-60})
            X[i, ix['m_new_arid']] = float(m[i] not in ar_m[a]); ar_m[a].add(m[i]); w.append((ti, amt[i], m[i], c))
            b_mu, b_sd = (bl['mean'].get(a, 0.0), bl['std'].get(a, 0.0)); X[i, ix['mud']] = (burn - b_mu)/max(b_sd, 0.05)
            X[i, ix['icd']] = df.icd.values[i]; X[i, ix['fa']] = df.fa.values[i]; X[i, ix['iccm']] = df.iccm.values[i]
            fq = m_first[m[i]]
            while fq and fq[0] < ti-7*DAY: fq.popleft()
            if a not in m_seen[m[i]]: m_seen[m[i]].add(a); fq.append(ti)
            X[i, ix['m_conv7']] = len(fq); X[i, ix['log_mprior']] = np.log1p(m_cnt[m[i]])
        m_cnt[m[i]] += 1
    return pd.DataFrame(X, columns=FEATS)

def fit(Xtr, ytr, cols, seed):
    clf = HistGradientBoostingClassifier(max_iter=80, learning_rate=0.1, max_leaf_nodes=15, class_weight='balanced', random_state=seed,
                                          categorical_features=[cols.index('cat')] if 'cat' in cols else None)
    return clf.fit(Xtr[cols].values, ytr)

def evaluate(score, y, th, target_fpr=0.01):
    neg = score[y == 0]; thr = np.quantile(neg, 1-target_fpr); flag = score > thr
    res = dict(auprc=float(average_precision_score(y, score)), auroc=float(roc_auc_score(y, score)),
               recall=float(flag[y==1].mean()), fpr=float(flag[y==0].mean()))
    for k, nm in THREATS.items():
        mk = (th == k)
        res[f'rec_T{k}'] = float(flag[mk].mean()) if mk.sum() else None
    return res

def run_seed(seed, novel=True):
    df, agents = simulate(seed); X = features(df, agents)
    tr_win = (df.t >= WARM) & (df.t < TEST_START); te_win = df.t >= TEST_START
    A = (df.kind == 'A').values; H = (df.kind == 'H').values
    trA = (tr_win.values & A); teA = (te_win.values & A); trH = (tr_win.values & H)
    y = df.y.values; th = df.th.values
    systems = {
        'B0': ('H', BASE),
        'B2': ('A', BASE+AGENT),
        'ARC-Pay': ('A', BASE+AGENT+MUD+ICD+ATT+GRAPH),
        'ARC w/o ICD': ('A', BASE+AGENT+MUD+ATT+GRAPH),
        'ARC w/o MUD': ('A', BASE+AGENT+ICD+ATT+GRAPH),
        'ARC w/o attestation': ('A', BASE+AGENT+MUD+ICD+GRAPH),
        'ARC w/o graph': ('A', BASE+AGENT+MUD+ICD+ATT),
    }
    out = dict(seed=seed, att_reuse=ATT_REUSE, n_test=int(teA.sum()), n_pos_test=int(y[teA].sum()), n_pos_train=int(y[trA].sum()), systems={}, novel={})
    for name, (dom, cols) in systems.items():
        tr = trH if dom == 'H' else trA
        clf = fit(X.loc[tr], y[tr], cols, seed)
        s = clf.predict_proba(X.loc[teA, cols].values)[:, 1]
        out['systems'][name] = evaluate(s, y[teA], th[teA])
    if novel:  # leave-one-threat-out: train without positives of threat k, test on threat k vs. all legit
        for name, cols in {'B2': BASE+AGENT, 'ARC-Pay': BASE+AGENT+MUD+ICD+ATT+GRAPH}.items():
            out['novel'][name] = {}
            for k in THREATS:
                keep = trA & ~((th == k))
                clf = fit(X.loc[keep], y[keep], cols, seed)
                s = clf.predict_proba(X.loc[teA, cols].values)[:, 1]; yy = y[teA]; tt = th[teA]
                mk = (yy == 0) | (tt == k)
                if (tt == k).sum() == 0: out['novel'][name][f'T{k}'] = None; continue
                thr = np.quantile(s[yy == 0], 0.99); out['novel'][name][f'T{k}'] = float((s[tt == k] > thr).mean())
    return out

if __name__ == '__main__':
    s0, s1 = int(sys.argv[1]), int(sys.argv[2]); fn = sys.argv[3]
    if len(sys.argv) > 4: ATT_REUSE = float(sys.argv[4])   # optional: P(T1 attacker reuses shared merchant pool); 0.0 = sensitivity run
    novel = not (len(sys.argv) > 4 and ATT_REUSE == 0.0)
    print('ATT_REUSE =', ATT_REUSE, '| novel-threat test:', novel, flush=True)
    with open(fn, 'a') as f:
        for sd in range(s0, s1):
            t = time.time(); r = run_seed(sd, novel=novel); r['sec'] = time.time()-t
            f.write(json.dumps(r)+'\n'); f.flush(); print(sd, round(r['sec'],1), r['n_test'], r['n_pos_test'], flush=True)
