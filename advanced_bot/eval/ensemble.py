"""
Section 2: weighted ensemble analysis on stored eval forecasts (no new LLM calls).

  * member-level forecasts: samples of the same model family are pooled first
  * weights (with a floor, so no model is removed) are fitted by minimizing log loss on
    binary + multiple-choice questions; they are only recommended with 100+ questions
  * extremizing is NOT fitted: it hurt LLM ensembles in published tests
  * Platt scaling of the final binary probability (p' = sigmoid(a*logit(p)+b)) is fitted and
    tested out-of-sample; recommended only with 100+ resolved binary questions
  * everything is reported with 5-fold cross-validation, so the gain is out-of-sample
  * correlation matrix of members' log-odds (binary questions)
  * leave-one-out: how much worse the CV log loss gets when each member is removed
"""
from __future__ import annotations

import math

import numpy as np
import yaml
from scipy.optimize import minimize

from advanced_bot.config import Config
from advanced_bot.eval.data import load_questions, load_run
from advanced_bot.eval.metrics import paired_bootstrap

EPS = 1e-6
MIN_QUESTIONS_TO_FIT = 100
PLATT_A_BOUNDS = (0.3, 2.0)
PLATT_B_BOUNDS = (-1.5, 1.5)


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def build_matrix(cfg: Config):
    """
    Returns (members, items) where each item is
      ("binary", logits[k], y)                    logits: member log-odds
      ("mc", logprobs[k, n_options], idx_true)
    plus continuous items for reporting.
    """
    run = load_run(cfg)
    views = {qv.key: qv for qv in load_questions(cfg)}
    members = list(dict.fromkeys(m["member"] for rec in run.values() for m in rec["members"]))
    items, continuous = [], []
    for key, rec in run.items():
        qv = views[key]
        outcome = qv.outcome()
        if outcome is None:
            continue
        by_member: dict[str, list] = {}
        for m in rec["members"]:
            by_member.setdefault(m["member"], []).append(m["prediction"])
        if set(by_member) != set(members):
            continue
        if qv.kind == "binary":
            logits = np.array([np.mean(_logit(np.array([p["p"] for p in by_member[m]]))) for m in members])
            items.append(("binary", logits, 1.0 if outcome["yes"] else 0.0))
        elif qv.kind == "multiple_choice":
            opts = qv.options
            lp = np.array([np.mean([[math.log(max(p["probs"][o], EPS)) for o in opts] for p in by_member[m]], axis=0)
                           for m in members])
            lp = lp - np.log(np.exp(lp).sum(axis=1, keepdims=True))
            items.append(("mc", lp, opts.index(outcome["option"])))
        else:
            continuous.append((qv, {m: by_member[m] for m in members}, outcome["value"]))
    return members, items, continuous


def weights_from(theta: np.ndarray, floor: float) -> np.ndarray:
    k = len(theta) + 1
    z = np.concatenate([[0.0], theta])          # first weight's logit fixed at 0 (identifiability)
    soft = np.exp(z - z.max())
    soft /= soft.sum()
    return floor + (1 - k * floor) * soft


def item_losses(items, w: np.ndarray, d: float) -> np.ndarray:
    out = []
    for kind, x, y in items:
        if kind == "binary":
            z = d * float(w @ x)
            p = 1 / (1 + math.exp(-z)) if z >= 0 else math.exp(z) / (1 + math.exp(z))
            p_true = p if y == 1.0 else 1 - p
            out.append(-math.log(max(p_true, EPS)))
        else:
            s = d * (w @ x)
            s = s - s.max()
            lp = s - math.log(np.exp(s).sum())
            out.append(-float(lp[y]))
    return np.array(out)


def fit(items, k: int, floor: float, fit_extremize: bool, fit_weights: bool) -> tuple[np.ndarray, float]:
    if not items:
        return np.full(k, 1 / k), 1.0
    equal = np.full(k, 1 / k)

    def unpack(v):
        w = weights_from(v[: k - 1], floor) if fit_weights else equal
        d = float(np.exp(np.clip(v[-1], math.log(0.5), math.log(3.0)))) if fit_extremize else 1.0
        return w, d

    x0 = np.zeros(k)
    res = minimize(lambda v: item_losses(items, *unpack(v)).mean(), x0, method="Nelder-Mead",
                   options={"maxiter": 4000, "xatol": 1e-4, "fatol": 1e-7})
    return unpack(res.x)


def cv_losses(items, k: int, floor: float, fit_extremize: bool, fit_weights: bool, folds: int = 5,
              seed: int = 0) -> np.ndarray:
    """Out-of-sample per-item losses."""
    n = len(items)
    order = np.random.default_rng(seed).permutation(n)
    losses = np.zeros(n)
    for f in range(folds):
        test = order[f::folds]
        train = [items[i] for i in order if i not in set(test)]
        w, d = fit(train, k, floor, fit_extremize, fit_weights)
        losses[test] = item_losses([items[i] for i in test], w, d)
    return losses


def platt_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Logistic regression of the outcome on the aggregated log-odds: returns (a, b)."""
    def loss(v):
        z = np.clip(v[0] * x + v[1], -30, 30)
        p = 1 / (1 + np.exp(-z))
        return -np.mean(y * np.log(np.clip(p, EPS, 1)) + (1 - y) * np.log(np.clip(1 - p, EPS, 1)))
    # bounded, so a few lucky questions cannot produce an absurd stretch or shift
    res = minimize(loss, np.array([1.0, 0.0]), method="L-BFGS-B", bounds=[PLATT_A_BOUNDS, PLATT_B_BOUNDS])
    return float(res.x[0]), float(res.x[1])


def _binary_losses(x: np.ndarray, y: np.ndarray, a: float = 1.0, b: float = 0.0) -> np.ndarray:
    z = np.clip(a * x + b, -30, 30)
    p = 1 / (1 + np.exp(-z))
    return -(y * np.log(np.clip(p, EPS, 1)) + (1 - y) * np.log(np.clip(1 - p, EPS, 1)))


def platt_report(cfg: Config, seed: int = 0) -> list[str]:
    """Platt scaling on the final (aggregated, uncalibrated) binary forecasts, 5-fold CV."""
    import copy

    plain = Config(copy.deepcopy(dict(cfg)))
    plain.setdefault("calibration", {})["platt"] = False
    run = load_run(plain)
    views = {qv.key: qv for qv in load_questions(cfg)}
    xs, ys = [], []
    for key, rec in run.items():
        qv = views.get(key)
        if qv is None or qv.kind != "binary" or qv.outcome() is None:
            continue
        xs.append(float(_logit(np.array(rec["prediction"]["p"]))))
        ys.append(1.0 if qv.outcome()["yes"] else 0.0)
    n = len(xs)
    lines = ["", "## Platt scaling (binary questions)", ""]
    if n < 20:
        return lines + [f"Only {n} resolved binary questions; need at least 20 to even test it."]
    x, y = np.array(xs), np.array(ys)
    order = np.random.default_rng(seed).permutation(n)
    cal = np.zeros(n)
    for f in range(5):
        test = order[f::5]
        train = np.setdiff1d(order, test)
        a, b = platt_fit(x[train], y[train])
        cal[test] = _binary_losses(x[test], y[test], a, b)
    raw = _binary_losses(x, y)
    bs = paired_bootstrap(list(raw - cal), seed=seed)
    a, b = platt_fit(x, y)
    alpha = cfg.get_path("eval.significance", 0.05)
    use = n >= MIN_QUESTIONS_TO_FIT and bs["p"] < alpha and bs["mean"] > 0
    lines += [f"{n} questions. CV log loss: raw {raw.mean():.4f}, Platt {cal.mean():.4f}, "
              f"gain {bs['mean']:+.4f} [{bs['lo']:+.4f}, {bs['hi']:+.4f}], p={bs['p']:.3f}",
              f"Fitted on all: a={a:.3f}, b={b:.3f}  (a<1 = forecasts were overconfident, b>0 = too low)"]
    if use:
        lines += ["-> USE it:", "```yaml", yaml.safe_dump({"calibration": {"platt": True, "a": round(a, 3),
                                                                            "b": round(b, 3)}}).strip(), "```"]
    else:
        why = (f"fewer than {MIN_QUESTIONS_TO_FIT} questions" if n < MIN_QUESTIONS_TO_FIT
               else "no significant out-of-sample gain")
        lines.append(f"-> keep calibration.platt: false ({why}).")
    return lines


def ensemble_report(cfg: Config, seed: int = 0) -> str:
    floor = float(cfg.get_path("aggregation.min_weight", 0.05))
    members, items, continuous = build_matrix(cfg)
    k = len(members)
    if k < 2 or len(items) < 10:
        return (f"Need >= 2 members and >= 10 binary/multiple-choice questions with all members "
                f"(have {k} members, {len(items)} questions). Run more questions first."
                + "\n".join(platt_report(cfg, seed)))
    lines = [f"# Ensemble analysis — config '{cfg.name}'",
             f"{len(items)} binary/multiple-choice questions, members: {members}, weight floor {floor}", ""]

    # 1. out-of-sample comparison: equal vs fitted weights (no extremizing)
    cv = {"equal weights": cv_losses(items, k, floor, False, False, seed=seed),
          "fitted weights": cv_losses(items, k, floor, False, True, seed=seed)}
    base = cv["equal weights"]
    lines += ["## Cross-validated log loss (5-fold; lower is better)", "",
              "| Variant | CV log loss | Gain vs equal | 95% CI | p |", "|---|---|---|---|---|"]
    for name, l in cv.items():
        bs = paired_bootstrap(list(base - l), seed=seed)
        lines.append(f"| {name} | {l.mean():.4f} | {bs['mean']:+.4f} | [{bs['lo']:+.4f}, {bs['hi']:+.4f}] | {bs['p']:.3f} |")

    # 2. final fit on all data
    w, _ = fit(items, k, floor, False, True)
    lines += ["", "## Fitted on all questions", "",
              "| Member | Weight |", "|---|---|"] + [f"| {m} | {wi:.3f} |" for m, wi in zip(members, w)]

    # 3. correlations of member log-odds (binary)
    bin_x = np.array([x for kind, x, _ in items if kind == "binary"])
    if len(bin_x) >= 5:
        corr = np.corrcoef(bin_x.T)
        lines += ["", "## Correlation of members' log-odds (binary questions)", "",
                  "| | " + " | ".join(members) + " |", "|---" * (k + 1) + "|"]
        for i, m in enumerate(members):
            lines.append(f"| {m} | " + " | ".join(f"{corr[i, j]:.2f}" for j in range(k)) + " |")
        indiv = [item_losses([(kd, x, y) for kd, x, y in items], np.eye(k)[i], 1.0).mean() for i in range(k)]
        lines += ["", "Individual log loss: " + ", ".join(f"{m} {l:.4f}" for m, l in zip(members, indiv))]

    # 4. leave-one-out harm (equal weights)
    full = cv["equal weights"]
    lines += ["", "## Leave-one-out (CV log loss when the member is removed)", "",
              "| Removed | CV log loss | Harm of removing | Harm % | 95% CI | p |", "|---|---|---|---|---|---|"]
    for i, m in enumerate(members):
        sub = [(kd, np.delete(x, i, axis=0), y) for kd, x, y in items]
        l = cv_losses(sub, k - 1, floor, False, False, seed=seed)
        bs = paired_bootstrap(list(l - full), seed=seed)
        lines.append(f"| {m} | {l.mean():.4f} | {bs['mean']:+.4f} | {100 * bs['mean'] / full.mean():+.1f}% | "
                     f"[{bs['lo']:+.4f}, {bs['hi']:+.4f}] | {bs['p']:.3f} |")
    lines += ["", "Positive harm = the ensemble gets worse without this member (it adds real information)."]

    # 5. config snippet: fitted weights must earn their place out-of-sample, on enough questions
    alpha = cfg.get_path("eval.significance", 0.05)
    w_gain = paired_bootstrap(list(cv["equal weights"] - cv["fitted weights"]), seed=seed)
    enough = len(items) >= MIN_QUESTIONS_TO_FIT
    use_w = enough and w_gain["p"] < alpha and w_gain["mean"] > 0
    snippet = {"aggregation": {"weights": {m: round(float(wi), 3) for m, wi in zip(members, w)} if use_w else {},
                               "min_weight": floor}}
    reason = ("USE fitted weights" if use_w else
              f"keep EQUAL weights ({'fewer than ' + str(MIN_QUESTIONS_TO_FIT) + ' questions' if not enough else 'no significant gain'})")
    lines += ["", "## Suggested config", "",
              f"- Fitted weights vs equal: gain {w_gain['mean']:+.4f}, p={w_gain['p']:.3f} -> {reason}",
              "- Extremizing: not fitted; keep extremize: 1.0.",
              "", "```yaml", yaml.safe_dump(snippet, sort_keys=False).strip(), "```"]
    lines += platt_report(cfg, seed)
    if continuous:
        lines += ["", f"(Numeric/date questions: {len(continuous)}; the same member weights are applied to "
                      "weighted quantile averaging.)"]
    return "\n".join(lines)
