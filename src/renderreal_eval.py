"""RenderReal-Eval: metrics for render-versus-real verification (game footage passed off as real, and the reverse).

Conventions. A score is high when a verifier believes a clip is a game render. A real clip flagged as game is a
false fiction; a render not flagged is a false authentic. Everything here is pure numpy.
"""
import math

import numpy as np


def auroc(scores_real, scores_render):
    """AUROC for separating renders (positive) from real clips, ties counted half."""
    r, g = np.asarray(scores_real, float), np.asarray(scores_render, float)
    allv = np.concatenate([r, g]); order = allv.argsort(kind="mergesort"); ranks = np.empty(len(allv))
    sv = allv[order]; i = 0
    while i < len(sv):                                   # average ranks over ties
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]: j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    return (ranks[len(r):].sum() - len(g) * (len(g) + 1) / 2) / (len(r) * len(g))


def threshold_at_fpr(scores_real, fpr):
    """Smallest threshold t such that the share of real clips with score >= t is at most `fpr`."""
    s = np.sort(np.asarray(scores_real, float)); n = len(s); k = int(np.floor(fpr * n))
    t = s[n - k] if k > 0 else s[-1] + 1e-12
    while np.mean(s >= t) > fpr:                         # ties can push the flagged share above fpr
        t = s[s > t].min() if (s > t).any() else s[-1] + 1e-12
    return float(t)


def far_at_fpr(scores_real, scores_render, fpr=0.01):
    """False-authentic rate: share of renders scoring below the threshold that flags `fpr` of real clips."""
    thr = threshold_at_fpr(scores_real, fpr)
    return float(np.mean(np.asarray(scores_render, float) < thr))


def precision_at_base_rate(sensitivity, fpr, base_rate):
    """Share of flagged clips that are renders passed off as real, by Bayes' rule."""
    tp = sensitivity * base_rate; fp = fpr * (1 - base_rate)
    return tp / (tp + fp)


def session_bootstrap(values, sessions, stat=np.mean, B=2000, level=0.95, seed=0):
    """Percentile interval for stat(values) resampling whole sessions. Returns (estimate, lo, hi)."""
    values = np.asarray(values, float); sessions = np.asarray(sessions)
    ids = np.unique(sessions); groups = [values[sessions == s] for s in ids]
    rng = np.random.default_rng(seed); out = []
    for _ in range(B):
        pick = rng.integers(0, len(ids), len(ids)); out.append(stat(np.concatenate([groups[i] for i in pick])))
    a = (1 - level) / 2
    return float(stat(values)), float(np.quantile(out, a)), float(np.quantile(out, 1 - a))


def clips_needed(p, half_width, icc, clips_per_session, z=1.96):
    """Render clips needed to estimate a rate near p to +/- half_width, with design effect 1 + (m - 1) * icc."""
    n_eff = z * z * p * (1 - p) / half_width ** 2
    return n_eff * (1 + (clips_per_session - 1) * icc)


def claim_sensitivity(neutral_real, claim_real, sessions=None, B=2000, seed=0, *, method="corrected"):
    """Claim sensitivity as a paired log odds ratio. Inputs are 0/1 verdicts 'real' on the same clips under two
    captions. Estimate: log(n10 / n01) over discordant pairs (the conditional logistic estimate for one binary
    contrast), with 0.5 added to each count. Interval by session bootstrap when sessions are given.
    Also returns the difference in rates in points for reporting beside it.
    Use method='conditional' for the uncorrected conditional estimate.
    That method reports separation and zero-discordance explicitly."""
    if method == "conditional":
        if sessions is None:
            return conditional_caption_effect(neutral_real, claim_real)
        return bootstrap_caption_effect(neutral_real, claim_real, sessions, B=B, seed=seed)
    if method != "corrected":
        raise ValueError("method must be 'corrected' or 'conditional'.")

    a = np.asarray(neutral_real, int); b = np.asarray(claim_real, int)
    def est(a, b):
        return float(np.log((np.sum((b == 1) & (a == 0)) + .5) / (np.sum((b == 0) & (a == 1)) + .5)))
    out = {"log_or": est(a, b), "rate_diff_points": 100 * float(b.mean() - a.mean())}
    if sessions is not None:
        s = np.asarray(sessions); ids = np.unique(s); idx = [np.where(s == i)[0] for i in ids]
        rng = np.random.default_rng(seed); bs = []
        for _ in range(B):
            pick = rng.integers(0, len(ids), len(ids)); sel = np.concatenate([idx[i] for i in pick]); bs.append(est(a[sel], b[sel]))
        out["ci95"] = tuple(float(x) for x in np.quantile(bs, [.025, .975]))
    return out


def conditional_caption_effect(neutral_real, claim_real):
    """Fit a conditional logistic model for one paired binary contrast."""
    neutral = np.asarray(neutral_real)
    claim = np.asarray(claim_real)

    if neutral.ndim != 1 or claim.shape != neutral.shape or neutral.size == 0:
        raise ValueError("Provide two nonempty, one-dimensional paired arrays.")
    if not np.isin(neutral, (0, 1)).all() or not np.isin(claim, (0, 1)).all():
        raise ValueError("Verdicts must be coded as 0 or 1.")

    gains = int(np.count_nonzero((neutral == 0) & (claim == 1)))
    losses = int(np.count_nonzero((neutral == 1) & (claim == 0)))

    if gains and losses:
        log_or = math.log(gains / losses)
        status = "finite"
    elif gains or losses:
        log_or = math.inf if gains else -math.inf
        status = "separated"
    else:
        log_or = None
        status = "no_discordant_pairs"

    return {
        "log_or": log_or,
        "status": status,
        "gains": gains,
        "losses": losses,
        "rate_diff_points": 100 * (gains - losses) / neutral.size,
    }


def bootstrap_caption_effect(neutral_real, claim_real, sessions, B=2000, seed=21):
    """Estimate a paired caption effect and resample whole sessions."""
    result = conditional_caption_effect(neutral_real, claim_real)
    neutral = np.asarray(neutral_real)
    claim = np.asarray(claim_real)
    session_ids = np.asarray(sessions)

    if session_ids.shape != neutral.shape:
        raise ValueError("Provide one session ID per paired verdict.")
    if B < 1:
        raise ValueError("B must be positive.")

    unique_sessions, group_index = np.unique(session_ids, return_inverse=True)
    session_count = len(unique_sessions)

    result.update({
        "n_sessions": session_count,
        "ci95": None,
        "bootstrap_defined": 0,
        "bootstrap_undefined": 0,
        "bootstrap_infinite": 0,
        "interval_status": "not_estimated",
    })

    if session_count < 2 or result["status"] == "no_discordant_pairs":
        return result

    gains = (neutral == 0) & (claim == 1)
    losses = (neutral == 1) & (claim == 0)
    gains_by_session = np.bincount(group_index, weights=gains)
    losses_by_session = np.bincount(group_index, weights=losses)

    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, session_count, size=(B, session_count))
    sampled_gains = gains_by_session[sampled].sum(axis=1)
    sampled_losses = losses_by_session[sampled].sum(axis=1)
    defined = (sampled_gains + sampled_losses) > 0

    with np.errstate(divide="ignore"):
        estimates = np.log(sampled_gains[defined]) - np.log(sampled_losses[defined])

    result["bootstrap_defined"] = len(estimates)
    result["bootstrap_undefined"] = B - len(estimates)
    result["bootstrap_infinite"] = int(np.isinf(estimates).sum())

    # Report an interval only when all draws have a defined estimate.
    # Order statistics preserve infinite endpoints without interpolation.
    if result["bootstrap_undefined"]:
        result["interval_status"] = "undefined_bootstrap_draws"
        return result

    ordered = np.sort(estimates)
    lower_index = math.ceil(0.025 * B) - 1
    upper_index = math.ceil(0.975 * B) - 1
    result["ci95"] = (float(ordered[lower_index]), float(ordered[upper_index]))
    result["interval_status"] = "estimated"
    return result
