"""CPU tests of the tornado entry's picture geometry and metrics (no model, no download)."""

import numpy as np
import pytest
from metrics import compare, summarize
from render import NO_ECHO, OUTSIDE, PANEL, REFL_COLOURS, TITLE_H, render


def _sector(az_lower=330.0, az_upper=30.0, rng_lower=40_000.0, rng_upper=100_000.0):
    dbz = np.full((120, 240), np.nan, dtype=np.float32)
    vel = np.full((120, 240), np.nan, dtype=np.float32)
    return dbz, vel, np.zeros((120, 240), dtype=bool), az_lower, az_upper, rng_lower, rng_upper


def _left_panel(img):
    return np.asarray(img)[TITLE_H : TITLE_H + PANEL, :PANEL]


def test_centre_gate_lands_at_panel_centre():
    dbz, vel, folded, *geo = _sector()
    dbz[59:61, 119:121] = 52.0  # the sector's middle gates, 50-55 dBZ
    panel = _left_panel(render(dbz, vel, folded, *geo))
    assert tuple(panel[PANEL // 2, PANEL // 2]) == tuple(REFL_COLOURS[9])


def test_north_up_east_right():
    """A sector straddling north: its first azimuths (330 deg, west of north) draw on the left, its last on the
    right; far range draws above near range. A flip of either axis fails."""
    dbz, vel, folded, *geo = _sector()
    dbz[:10, 100:140] = 22.0  # west edge, mid range
    dbz[-10:, 100:140] = 72.0  # east edge, mid range
    dbz[50:70, -10:] = 47.0  # far edge, middle azimuths
    panel = _left_panel(render(dbz, vel, folded, *geo))

    def columns_of(colour):
        return np.argwhere((panel == colour).all(axis=-1))

    west, east, far = columns_of(REFL_COLOURS[3]), columns_of(REFL_COLOURS[13]), columns_of(REFL_COLOURS[8])
    assert west[:, 1].mean() < PANEL / 2 < east[:, 1].mean()
    assert far.size > 0 and far[:, 0].mean() < PANEL / 2


def test_no_echo_and_outside_differ():
    dbz, vel, folded, *geo = _sector()
    panel = _left_panel(render(dbz, vel, folded, *geo))
    colours = {tuple(c) for c in panel.reshape(-1, 3)}
    assert NO_ECHO in colours and OUTSIDE in colours


def _rows(scores, labels, categories, episodes):
    return [
        {"filename": f"s{i}", "label": lab, "p_tornado": s, "category": c, "episode_id": e}
        for i, (s, lab, c, e) in enumerate(zip(scores, labels, categories, episodes, strict=True))
    ]


def test_summarize_perfect_and_reversed():
    labels = [1, 1, 0, 0, 0, 0]
    cats = ["TOR", "TOR", "WRN", "WRN", "NUL", "NUL"]
    eps = [1, 2, 3, 4, 5, 6]
    perfect = summarize(_rows([0.9, 0.8, 0.2, 0.3, 0.1, 0.0], labels, cats, eps))
    reversed_ = summarize(_rows([0.1, 0.0, 0.8, 0.9, 0.7, 0.6], labels, cats, eps))
    assert perfect["all"]["auc"]["value"] == 1.0 and reversed_["all"]["auc"]["value"] == 0.0
    assert perfect["counts"] == {"TOR": 2, "WRN": 2, "NUL": 2}


def test_compare_is_paired_and_signed():
    labels = [1, 1, 0, 0, 0, 0]
    cats = ["TOR", "TOR", "WRN", "WRN", "NUL", "NUL"]
    eps = [1, 2, 3, 4, 5, 6]
    base = _rows([0.1, 0.0, 0.8, 0.9, 0.7, 0.6], labels, cats, eps)
    tuned = _rows([0.9, 0.8, 0.2, 0.3, 0.1, 0.0], labels, cats, eps)
    out = compare(base, tuned)
    assert out["all"]["auc"]["difference"] == 1.0
    assert compare(base, base)["all"]["auc"]["difference"] == 0.0
    with pytest.raises(ValueError):
        compare(base, [dict(r, label=1 - r["label"]) for r in tuned])
