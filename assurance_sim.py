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

"""Exposure / ledger atomicity (H2), CCM drift detection (H4), authorization-path latency (H5)."""
import numpy as np, json, threading, time, hmac, hashlib, os, platform, sys
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

# ---------- H2a: exposure under split-spend escalation ----------
def exposure(n_agents=5000, seed=7):
    rng = np.random.default_rng(seed); res = {'B0': [], 'B1': [], 'ARC': []}; viol = 0
    for _ in range(n_agents):
        n = int(rng.integers(2, 9)); Ld = 450*np.exp(rng.normal(0, .3)); Ltx = 0.67*Ld; S = rng.uniform(2, 5)*Ld
        H = rng.uniform(3000, 15000, n)*(1-rng.uniform(.05, .5, n))      # card-level headroom (B0 only knows card limits)
        spent_c = np.zeros(n); wallet = 0.0; tot_B0 = tot_B1 = tot_arc = 0.0; remaining = S; j = 0
        while remaining > 1e-9:
            a = min(remaining, Ltx*rng.uniform(.5, .95)); c = j % n; j += 1; remaining -= a
            if spent_c[c] + a <= H[c]: tot_B0 += a                          # B0: card limits only
            if spent_c[c] + a <= Ld: tot_B1 += a                            # B1: per-agent *per-card* limit L_day on each card
            if wallet + a <= Ld: wallet += a; tot_arc += a                  # ARC: wallet-level ledger
            spent_c[c] += a
        res['B0'].append(tot_B0/Ld); res['B1'].append(tot_B1/Ld); res['ARC'].append(tot_arc/Ld); viol += tot_arc > Ld + 1e-9
    return {k: dict(mean=float(np.mean(v)), p95=float(np.percentile(v, 95)), max=float(np.max(v))) for k, v in res.items()} | {'arc_violations': int(viol), 'n': n_agents}

# ---------- H2b: concurrency, atomic vs non-atomic ledger ----------
class Ledger:
    def __init__(self, B, atomic): self.B = B; self.atomic = atomic; self.lock = threading.Lock(); self.spent = 0.0
    def auth(self, a):
        if self.atomic:
            with self.lock:
                if self.spent + a <= self.B: self.spent += a; return True
                return False
        s = self.spent                                   # read ...
        time.sleep(1e-4)                                # ... yield (models network/DB round-trip) ...
        if s + a <= self.B: self.spent = s + a; return True   # ... then write based on stale read
        return False
def concurrency(trials=100, threads=16, per=60, a=10.0, B=1000.0):
    out = {}
    for atomic in (False, True):
        over = []
        for _ in range(trials):
            L = Ledger(B, atomic); approved = [0.0]*threads
            def w(i):
                for _ in range(per):
                    if L.auth(a): approved[i] += a      # count what was actually authorized (not the ledger's own counter)
            ts = [threading.Thread(target=w, args=(i,)) for i in range(threads)]
            [t.start() for t in ts]; [t.join() for t in ts]; over.append(max(0.0, sum(approved)-B))
        out['atomic' if atomic else 'non_atomic'] = dict(trials=trials, runs_over_cap=int(sum(o > 0 for o in over)), max_overshoot=float(max(over)), mean_overshoot=float(np.mean(over)))
    return out

# ---------- H4: control drift detection ----------
def calibrate_and_run(seed=11, reps=2000):
    rng = np.random.default_rng(seed); vol = 20000; p0 = 5e-4; mu_h = vol/24*p0; H90 = 90*24
    def far_target(per_period_periods): return 1-(0.95)**(1.0/per_period_periods)
    # Shewhart on daily counts (full stream): Poisson upper quantile
    from scipy.stats import poisson, binom
    q = far_target(90); thr_d = int(poisson.ppf(1-q, mu_h*24)) + 1
    # weekly audit sample n=1000, one-sided binomial
    nS = 1000; qa = far_target(90/7); thr_s = int(binom.ppf(1-qa, nS, p0)) + 1
    # CUSUM on hourly counts, reference shift 2x; calibrate h to 5% false alarm in 90 days
    k = mu_h/np.log(2)*(2-1)/1.0*1.0; k = (2*mu_h-mu_h)/np.log(2)
    def cusum_run(mu, T, h, shift_rng):
        x = shift_rng.poisson(mu, size=(reps, T)); S = np.zeros(reps); det = np.full(reps, np.inf)
        for t in range(T):
            S = np.maximum(0, S + x[:, t] - k); newly = (S > h) & np.isinf(det); det[newly] = t+1
        return det
    h = None
    for hc in np.arange(3.0, 60.0, 1.0):
        d = cusum_run(mu_h, H90, hc, rng); fa = np.mean(np.isfinite(d))
        if fa <= 0.05: h = float(hc); break
    out = dict(params=dict(volume_per_day=vol, p0=p0, shewhart_daily_threshold=thr_d, audit_sample=nS, audit_threshold=thr_s, cusum_h=h, cusum_k=float(k), far_target_90d=0.05), shifts={})
    # realized false-alarm check for Shewhart and audit
    for mult in (1.5, 2, 4, 10):
        mu1 = mu_h*mult; p1 = p0*mult; res = {}
        d = cusum_run(mu1, 90*24, h, rng); res['CUSUM (full stream, hourly)'] = d/24.0
        days = rng.poisson(mu1*24, size=(reps, 90)); sh = np.full(reps, np.inf)
        for dd in range(90):
            nw = (days[:, dd] >= thr_d) & np.isinf(sh); sh[nw] = dd+1
        res['Shewhart (full stream, daily)'] = sh
        ph = rng.uniform(0, 7, reps); au = np.full(reps, np.inf)
        for w in range(13):
            obs = rng.binomial(nS, p1, reps); tday = ph + 7*w; nw = (obs >= thr_s) & np.isinf(au); au[nw] = tday[nw]
        res['Weekly audit sample (n=1000)'] = au
        out['shifts'][str(mult)] = {nm: dict(mttd_days=float(np.mean(v[np.isfinite(v)])) if np.isfinite(v).any() else None,
                                              detected_within_90d=float(np.mean(np.isfinite(v)))) for nm, v in res.items()}
    return out

# ---------- H5: authorization-path microbenchmark ----------
def latency(N=3000):
    sk = Ed25519PrivateKey.generate(); pk = sk.public_key(); msg = os.urandom(200); sig = sk.sign(msg)
    key = os.urandom(32); L = Ledger(1e12, True); allowed = {1, 2, 3, 4}; times = {'policy_path': [], 'ed25519_verify_x2': [], 'hmac_arid_m': []}
    for _ in range(N):
        t0 = time.perf_counter_ns(); pk.verify(sig, msg); pk.verify(sig, msg); t1 = time.perf_counter_ns()
        hmac.new(key, b'arid:v1:xyz' + b'merchant-42', hashlib.sha256).digest(); t2 = time.perf_counter_ns()
        ok = (3 in allowed) and (125.0 <= 300.0) and (time.time() < time.time()+1000) and L.auth(125.0); t3 = time.perf_counter_ns()
        times['ed25519_verify_x2'].append((t1-t0)/1e3); times['hmac_arid_m'].append((t2-t1)/1e3); times['policy_path'].append((t3-t2)/1e3)
    tot = np.array(times['ed25519_verify_x2'])+np.array(times['hmac_arid_m'])+np.array(times['policy_path'])
    return {k: dict(p50_us=float(np.percentile(v, 50)), p99_us=float(np.percentile(v, 99))) for k, v in times.items()} | {'total_policy_stack': dict(p50_us=float(np.percentile(tot, 50)), p99_us=float(np.percentile(tot, 99)))}

def model_latency(n=500):
    """Single-row scoring latency of the full ARC-Pay gradient-boosted model (H5)."""
    import fraud_sim as f
    df, ag = f.simulate(0); X = f.features(df, ag); cols = f.BASE+f.AGENT+f.MUD+f.ICD+f.ATT+f.GRAPH
    tr = ((df.t >= f.WARM) & (df.t < f.TEST_START) & (df.kind == 'A')).values
    clf = f.fit(X.loc[tr], df.y.values[tr], cols, 0); ts = []
    for r in X[cols].values[:n]:
        t0 = time.perf_counter_ns(); clf.predict_proba(r.reshape(1, -1)); ts.append((time.perf_counter_ns()-t0)/1e3)
    return dict(p50_us=float(np.percentile(ts, 50)), p99_us=float(np.percentile(ts, 99)))

if __name__ == '__main__':
    out = {}; t = time.time()
    out['exposure'] = exposure(); print('exposure', time.time()-t, flush=True)
    out['concurrency'] = concurrency(); print('conc', time.time()-t, flush=True)
    out['ccm'] = calibrate_and_run(); print('ccm', time.time()-t, flush=True)
    out['latency'] = latency(); out['latency']['model_inference_single_row'] = model_latency(); print('lat', time.time()-t, flush=True)
    out['environment'] = dict(python=sys.version.split()[0], platform=platform.platform(), cpu_count=os.cpu_count())
    json.dump(out, open('assurance.json', 'w'), indent=1); print(json.dumps(out, indent=1))
