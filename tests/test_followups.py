import numpy as np
import pandas as pd

import cold_start as cs
import competitor as cp
import spillover as sp


def tiny_panel():
    """3 dates x 4 tickers with known har_* values; D is missing on the last date."""
    dates = pd.bdate_range("2020-01-01", periods=3)
    vals = {"A": 1.0, "B": 2.0, "C": 3.0, "D": 10.0}
    rows = [{"date": d, "ticker": t, "har_1": v + i, "har_5": v, "har_22": v}
            for i, d in enumerate(dates) for t, v in vals.items() if not (t == "D" and i == 2)]
    return pd.DataFrame(rows), dates


def test_peer_means_excludes_self_and_skips_missing():
    panel, dates = tiny_panel()
    groups = {"A": np.array(["A", "B", "D"]), "B": np.array(["A", "B"]),
              "C": np.array(["C"]), "D": np.array(["A", "D"])}
    m = cs.peer_means(panel, groups, "g")
    assert m.loc[(dates[0], "A"), "g_har_5"] == (2.0 + 10.0) / 2        # B and D, not A itself
    assert m.loc[(dates[2], "A"), "g_har_5"] == 2.0                      # D missing that day: only B
    assert m.loc[(dates[0], "B"), "g_har_1"] == 1.0                      # only A
    assert (dates[0], "C") not in m.index or np.isnan(m.loc[(dates[0], "C"), "g_har_5"])  # no peers


def test_group_mean_matches_peer_means():
    panel, _ = tiny_panel()
    tickers = sorted(panel["ticker"].unique())
    groups = {t: np.array(tickers) for t in tickers}
    a = cs.peer_means(panel, groups, "m").sort_index()
    b = sp.group_mean(panel, groups, cs.HAR, tickers).sort_index()
    np.testing.assert_allclose(a.to_numpy(), b.to_numpy())


def test_own_cols_grow_with_history():
    assert cs.own_cols(0) == []
    assert cs.own_cols(1) == ["lv"]
    assert cs.own_cols(5) == ["lv", "own_mean5"]
    assert cs.own_cols(22) == cs.HAR


def test_fit_predict_recovers_a_linear_rule_and_fits_on_mask_only():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=400)})
    df["y"] = -4 + 0.5 * df["x"]
    fit = np.arange(400) < 200
    df.loc[~fit, "y"] += 5                                               # rows outside the mask must not matter
    yhat, _ = cs.fit_predict(df, ["x"], fit)
    np.testing.assert_allclose(yhat[fit], df.loc[fit, "y"], atol=1e-9)


def test_ols_uses_only_fit_rows():
    df = pd.DataFrame({"x": np.arange(10.0), "y": 2 * np.arange(10.0) + 1})
    fit = np.arange(10) < 5
    df.loc[~fit, "y"] = 0.0
    np.testing.assert_allclose(sp.ols(df, ["x"], "y", fit), 2 * df["x"] + 1, atol=1e-9)


def test_company_base_drops_share_class_only():
    stocks = pd.DataFrame({"ticker": ["GOOG", "GOOGL", "FOX", "DIS"],
                           "company": ["Alphabet Inc. (Class C)", "Alphabet Inc. (Class A)",
                                       "Fox Corporation (Class B)", "Walt Disney Company (The)"]})
    b = cp.company_base(stocks)
    assert b["GOOG"] == b["GOOGL"] == "Alphabet Inc."
    assert b["FOX"] == "Fox Corporation"
    assert b["DIS"] == "Walt Disney Company"
