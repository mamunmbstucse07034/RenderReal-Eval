"""Idea 119: shortcut leakage and clustered uncertainty in render-vs-real evaluation. Assumed generator, no real footage."""
import json, os, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sim_out")

def gen(rng, n, d_sem=0.8, fmt_gap=2.0, hud_frac=0.4, hud_gap=3.0, deg=1.0):
    y = np.r_[np.zeros(n // 2), np.ones(n - n // 2)].astype(int); N = len(y)
    s = d_sem * deg * y + rng.normal(size=N)
    f = fmt_gap * y + rng.normal(size=N)
    hud = (rng.random(N) < hud_frac) & (y == 1)
    h = hud_gap * hud + rng.normal(size=N)
    return np.c_[s, f, h], y

TRAIN_RAW = dict(); TRAIN_HARM = dict(fmt_gap=0.0, hud_frac=0.0)
TESTS = {"raw collection": dict(), "format harmonized": dict(fmt_gap=0.0), "harmonized, no HUD": dict(fmt_gap=0.0, hud_frac=0.0),
         "harmonized, no HUD, re-recorded": dict(fmt_gap=0.0, hud_frac=0.0, deg=0.6)}

def shortcut(reps=100, ntr=4000, nte=4000, seed=1):
    rng = np.random.default_rng(seed); res = {d: {t: [] for t in TESTS} for d in ("trained on raw", "trained on harmonized")}
    for _ in range(reps):
        for name, kw in (("trained on raw", TRAIN_RAW), ("trained on harmonized", TRAIN_HARM)):
            X, y = gen(rng, ntr, **kw); m = LogisticRegression(max_iter=300).fit(X, y)
            for t, tk in TESTS.items():
                Xt, yt = gen(rng, nte, **tk); res[name][t].append(roc_auc_score(yt, m.decision_function(Xt)))
    out = {d: {t: float(np.mean(v)) for t, v in r.items()} for d, r in res.items()}
    # content-only reference (semantic feature alone)
    out["content only (oracle weights)"] = {}
    for t, tk in TESTS.items():
        Xt, yt = gen(np.random.default_rng(9), 20000, **tk); out["content only (oracle weights)"][t] = float(roc_auc_score(yt, Xt[:, 0]))
    return out

def cluster_ci(S, m, icc, reps=1500, B=200, mu=1.0, seed=2):
    """Coverage of naive Wilson vs session-bootstrap 95% CIs for false-authentic rate at the 1% real-FPR threshold."""
    from scipy.stats import norm
    rng = np.random.default_rng(seed); thr = norm.ppf(0.99); true = 1 - norm.cdf(thr - mu)
    cn = cb = 0; wn = []; wb = []
    for _ in range(reps):
        u = rng.normal(size=(S, 1)) * np.sqrt(icc); e = rng.normal(size=(S, m)) * np.sqrt(1 - icc)
        hit = (mu + u + e > thr)                     # S x m
        n = S * m; p = hit.mean()
        z = 1.96; c = (p + z * z / (2 * n)) / (1 + z * z / n); w = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        lo, hi = c - w, c + w; cn += (lo <= true <= hi); wn.append(hi - lo)
        sess = hit.mean(1); idx = rng.integers(0, S, size=(B, S)); bs = sess[idx].mean(1); lo, hi = np.percentile(bs, [2.5, 97.5]); cb += (lo <= true <= hi); wb.append(hi - lo)
    return dict(true=float(true), cover_naive=cn / reps, cover_boot=cb / reps, width_naive=float(np.mean(wn)), width_boot=float(np.mean(wb)))

def planning(p=0.092, half=0.02, icc=0.3):
    n_eff = 1.96 ** 2 * p * (1 - p) / half ** 2
    return {str(m): float(n_eff * (1 + (m - 1) * icc)) for m in (1, 5, 10, 20)} | {"n_eff": float(n_eff)}

if __name__ == "__main__":
    R = dict(shortcut=shortcut(), cluster={}, plan=planning())
    for S, m in ((20, 5), (60, 5), (60, 20), (200, 5)):
        R["cluster"][f"{S}x{m}"] = cluster_ci(S, m, 0.3)
    R["cluster"]["60x5_icc0"] = cluster_ci(60, 5, 0.0)
    print(json.dumps(R, indent=1)); json.dump(R, open(f"{OUT}/leak.json", "w"), indent=1)

def moderator(seed=3, n=200000):
    """Two assumed moderators with different baseline error and the same caption effect gamma on the logit scale."""
    from scipy.special import expit
    rng = np.random.default_rng(seed); out = {}
    for name, a in (("A (low base rate)", -2.2), ("B (high base rate)", -0.4)):
        for g in (0.0, 0.5, 1.0, 2.0):
            e = rng.normal(0.0, 1.0, n)                      # evidence for 'real' among renders, mean 0
            p0 = expit(a + 0.8 * e); p1 = expit(a + 0.8 * e + g)
            far0, far1 = p0.mean(), p1.mean()
            lor = np.log(far1 / (1 - far1)) - np.log(far0 / (1 - far0))
            out[f"{name}|{g}"] = dict(far_neutral=float(far0), far_claim=float(far1), cs_prob=float(far1 - far0), cs_logodds=float(lor))
    return out
if __name__ == "__main__":
    R = json.load(open(f"{OUT}/leak.json")); R["moderator"] = moderator(); json.dump(R, open(f"{OUT}/leak.json", "w"), indent=1)
    print({k: (round(v["cs_prob"], 3), round(v["cs_logodds"], 2)) for k, v in R["moderator"].items()})
