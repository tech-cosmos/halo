"""Scores of tornado predictions, as TorNet's test script reports them (ROC AUC and PR AUC of tornado against every
other sample), plus tornado against warned storms and against random storms, with intervals that resample whole
storm episodes: samples of one episode are near-copies of each other, so resampling them one by one would understate
the spread.

A prediction row is {"filename", "category", "label", "episode_id", "p_tornado"}.
"""

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

SUBSETS = {"all": ("TOR", "WRN", "NUL"), "vs_warned": ("TOR", "WRN"), "vs_random": ("TOR", "NUL")}
BOOTSTRAP = 1000
CONFIDENCE = 0.95


def _columns(rows: list[dict]):
    labels = np.array([r["label"] for r in rows])
    scores = np.array([r["p_tornado"] for r in rows], dtype=float)
    categories = np.array([r["category"] for r in rows])
    episodes = np.array([r["episode_id"] for r in rows])
    return labels, scores, categories, episodes


def _scores(labels, scores) -> dict[str, float]:
    if labels.min() == labels.max():
        return {"auc": float("nan"), "auc_pr": float("nan")}
    return {"auc": float(roc_auc_score(labels, scores)), "auc_pr": float(average_precision_score(labels, scores))}


def _episode_draws(episodes: np.ndarray, seed: int):
    """Index arrays of BOOTSTRAP resamples, each drawing whole episodes with replacement."""
    names, inverse = np.unique(episodes, return_inverse=True)
    members = [np.flatnonzero(inverse == k) for k in range(len(names))]
    rng = np.random.default_rng(seed)
    for _ in range(BOOTSTRAP):
        yield np.concatenate([members[k] for k in rng.integers(0, len(names), len(names))])


def _interval(values: list[float]) -> list[float]:
    tail = (1 - CONFIDENCE) / 2 * 100
    return [float(np.nanpercentile(values, tail)), float(np.nanpercentile(values, 100 - tail))]


def summarize(rows: list[dict], seed: int = 0) -> dict:
    """Counts per category and, per subset, AUC and PR AUC with episode-bootstrap intervals."""
    labels, scores, categories, episodes = _columns(rows)
    out: dict = {"n": len(rows), "counts": {c: int((categories == c).sum()) for c in ("TOR", "WRN", "NUL")}}
    for name, cats in SUBSETS.items():
        keep = np.isin(categories, cats)
        point = _scores(labels[keep], scores[keep])
        draws = [_scores(labels[keep][i], scores[keep][i]) for i in _episode_draws(episodes[keep], seed)]
        out[name] = {k: {"value": v, "interval": _interval([d[k] for d in draws])} for k, v in point.items()}
    return out


def compare(base: list[dict], tuned: list[dict], seed: int = 0) -> dict:
    """Paired difference tuned minus base on the samples both scored, per subset, with episode-bootstrap intervals."""
    by_name = {r["filename"]: r for r in base}
    pairs = [(by_name[r["filename"]], r) for r in tuned if r["filename"] in by_name]
    if not pairs:
        raise ValueError("the two prediction files share no sample")
    b_labels, b_scores, categories, episodes = _columns([b for b, _ in pairs])
    t_labels, t_scores, _, _ = _columns([t for _, t in pairs])
    if not np.array_equal(b_labels, t_labels):
        raise ValueError("the two prediction files disagree on labels")
    out: dict = {"n": len(pairs)}
    for name, cats in SUBSETS.items():
        keep = np.isin(categories, cats)
        lab, bs, ts = b_labels[keep], b_scores[keep], t_scores[keep]
        diff = {k: _scores(lab, ts)[k] - _scores(lab, bs)[k] for k in ("auc", "auc_pr")}
        draws = []
        for i in _episode_draws(episodes[keep], seed):
            b, t = _scores(lab[i], bs[i]), _scores(lab[i], ts[i])
            draws.append({k: t[k] - b[k] for k in diff})
        out[name] = {k: {"difference": v, "interval": _interval([d[k] for d in draws])} for k, v in diff.items()}
    return out
