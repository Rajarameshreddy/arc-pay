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


"""ARC-Pay reward-aware card selection experiment (Section XI-D). Synthetic wallets."""
import numpy as np, json, sys, time
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix

K = 8; SCALE = np.array([90,55,45,400,250,90,20,100.0])

def make_customer(rng, T=60):
    n = int(rng.integers(2, 9)); r0 = rng.choice([0.01,0.01,0.015,0.02], n)
    rate = np.tile(r0[:, None], (1, K)); cap = np.full((n, K), np.inf)
    for c in range(n):
        capped = rng.random() < 0.5
        for g in range(K):
            if rng.random() < 0.35:
                rate[c, g] = rng.choice([0.02,0.03,0.04,0.05])
                if capped: cap[c, g] = rng.choice([500,1000,1500])
        rate[c] = np.maximum(rate[c], r0[c])
    cp = rng.dirichlet(np.ones(K)*0.8); g = rng.choice(K, T, p=cp)
    a = np.exp(np.log(SCALE[g]) + 0.55*rng.normal(size=T)) * np.exp(rng.normal(0,0.3))
    total = a.sum()
    allowed = rng.random(n) < 0.8
    if allowed.sum() < 2: allowed[:2] = True
    m = rng.uniform(0.15, 0.6, n) * total * allowed
    if m.sum() < 1.25*total: m *= 1.25*total/m.sum()
    Lam = rng.uniform(3000, 15000, n); u0 = rng.uniform(0.05, 0.5, n)
    return dict(n=n, r0=r0, rate=rate, cap=cap, g=g, a=a, allowed=allowed, m=m, Lam=Lam, u0=u0, total=total)

def reward(cu, c, g, a, spent):
    capleft = max(0.0, cu['cap'][c, g] - spent[c, g]) if np.isfinite(cu['cap'][c, g]) else np.inf
    b = min(a, capleft); return cu['rate'][c, g]*b + cu['r0'][c]*(a-b)

def plan_milp(cu, idx, amts, m_rem, spent, tl=1.0):
    """Assign transactions idx (categories cu['g'][idx], amounts amts) to allowed cards maximizing reward."""
    cards = [c for c in range(cu['n']) if cu['allowed'][c]]; nt = len(idx); nc = len(cards)
    gs = cu['g'][idx]; capvars = [(ci, g) for ci, c in enumerate(cards) for g in range(K) if np.isfinite(cu['cap'][c, g])]
    nv = nt*nc + len(capvars); cost = np.zeros(nv)
    for t in range(nt):
        for ci, c in enumerate(cards): cost[t*nc+ci] = -cu['r0'][c]*amts[t]
    for k, (ci, g) in enumerate(capvars): cost[nt*nc+k] = -(cu['rate'][cards[ci], g] - cu['r0'][cards[ci]])
    # non-capped bonus: rate premium on all spend in that category
    for t in range(nt):
        for ci, c in enumerate(cards):
            if not np.isfinite(cu['cap'][c, gs[t]]): cost[t*nc+ci] -= (cu['rate'][c, gs[t]]-cu['r0'][c])*amts[t]
    rows = nt + nc + len(capvars); A = lil_matrix((rows, nv)); lo = np.zeros(rows); hi = np.zeros(rows); r = 0
    for t in range(nt):
        for ci in range(nc): A[r, t*nc+ci] = 1
        lo[r] = hi[r] = 1; r += 1
    for ci, c in enumerate(cards):
        for t in range(nt): A[r, t*nc+ci] = amts[t]
        lo[r] = -np.inf; hi[r] = m_rem[c]; r += 1
    for k, (ci, g) in enumerate(capvars):
        A[r, nt*nc+k] = 1
        for t in range(nt):
            if gs[t] == g: A[r, t*nc+ci] = -amts[t]
        lo[r] = -np.inf; hi[r] = 0; r += 1
    ub = np.ones(nv); lb = np.zeros(nv)
    for k, (ci, g) in enumerate(capvars): ub[nt*nc+k] = max(0.0, cu['cap'][cards[ci], g] - spent[cards[ci], g])
    integ = np.zeros(nv); integ[:nt*nc] = 1
    res = milp(cost, constraints=LinearConstraint(A.tocsr(), lo, hi), integrality=integ, bounds=Bounds(lb, ub),
               options=dict(time_limit=tl, mip_rel_gap=1e-3))
    if res.x is None: return None, 0.0
    x = res.x[:nt*nc].reshape(nt, nc); return [cards[int(np.argmax(x[t]))] for t in range(nt)], -res.fun

def run_strategy(cu, rng, strat, lam_u=0.0, replan=15, noise=0.25):
    n = cu['n']; spent = np.zeros((n, K)); m_rem = cu['m'].copy(); util = cu['u0'].copy(); budget = 1.1*cu['total']
    tot = 0.0; viol = 0; abst = 0; T = len(cu['a']); plan = None; maxu = util.max()
    for t in range(T):
        g, a = cu['g'][t], cu['a'][t]
        feas = [c for c in range(n) if cu['allowed'][c] and m_rem[c] >= a and a <= budget]
        if strat == 'random': c = int(rng.integers(n))
        elif strat == 'default': c = int(np.argmax(cu['allowed']))
        elif strat == 'nominal': c = int(np.argmax(cu['rate'][:, g]))   # best advertised multiplier, ignores caps/mandate
        else:
            if not feas: abst += 1; continue
            if strat == 'nominal_f': c = max(feas, key=lambda c: cu['rate'][c, g])
            if strat == 'la' and t % replan == 0:
                rem = np.arange(t, T); keep = rng.random(len(rem)) > 0.1
                fa = cu['a'][rem][keep]*np.exp(rng.normal(0, noise, keep.sum()))
                cards, _ = plan_milp(cu, rem[keep], fa, m_rem, spent)
                plan = {}
                if cards is not None:
                    for ti, cc, amt in zip(rem[keep], cards, fa): plan[(cc, cu['g'][ti])] = plan.get((cc, cu['g'][ti]), 0.0) + amt
            def util_pen(c): return lam_u*((util[c]+a/cu['Lam'][c])**2 - util[c]**2)
            if strat == 'la' and plan:
                c = max(feas, key=lambda c: (plan.get((c, g), 0.0) > 0, plan.get((c, g), 0.0)*0 + reward(cu, c, g, a, spent) - util_pen(c)))
                if plan.get((c, g), 0.0) > 0: plan[(c, g)] = max(0.0, plan[(c, g)] - a)
            elif strat != 'nominal_f': c = max(feas, key=lambda c: reward(cu, c, g, a, spent) - util_pen(c))
        ok = cu['allowed'][c] and m_rem[c] >= a and a <= budget
        if not ok: viol += 1
        tot += reward(cu, c, g, a, spent); spent[c, g] += a; m_rem[c] -= a; budget -= a; util[c] += a/cu['Lam'][c]
        maxu = max(maxu, util.max())
    return tot, viol, abst, float(util.max())

def run_seed(seed, ncust=40):
    rng = np.random.default_rng(1000+seed); out = []
    for _ in range(ncust):
        cu = make_customer(rng)
        cards, orew = plan_milp(cu, np.arange(len(cu['a'])), cu['a'], cu['m'], np.zeros((cu['n'], K)), tl=5.0)
        if cards is None or orew <= 0: continue
        # oracle reward from MILP objective omits nothing: base + premiums; recompute exactly for safety
        spent = np.zeros((cu['n'], K)); orw = 0.0
        for t, c in enumerate(cards): orw += reward(cu, c, cu['g'][t], cu['a'][t], spent); spent[c, cu['g'][t]] += cu['a'][t]
        rec = dict(oracle=orw)
        for name, (st, lam) in {'random': ('random',0), 'default': ('default',0), 'nominal': ('nominal',0), 'nominal-feasible': ('nominal_f',0), 'ARC-greedy': ('greedy',0),
                                'ARC-greedy(lam_u=100)': ('greedy',100), 'ARC-LA': ('la',0)}.items():
            r, v, ab, mu = run_strategy(cu, np.random.default_rng(int(rng.integers(1<<30))), st, lam)
            rec[name] = dict(rew=r, viol=v, abst=ab, maxu=mu)
        rec['T'] = len(cu['a']); out.append(rec)
    return out

if __name__ == '__main__':
    s0, s1, fn = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; nc = int(sys.argv[4]) if len(sys.argv) > 4 else 40
    with open(fn, 'a') as f:
        for sd in range(s0, s1):
            t = time.time(); r = run_seed(sd, nc); f.write(json.dumps(dict(seed=sd, cust=r))+'\n'); f.flush(); print(sd, len(r), round(time.time()-t,1), flush=True)
