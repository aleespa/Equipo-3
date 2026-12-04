"""
Honest re-test of the "Producto" XGBoost trading model.

Data: DatosH.csv (adjusted closes, 503 S&P 500 stocks, 561 trading days,
2016-01-04 .. 2018-03-26). The file has no dates; they are rebuilt from the
NYSE calendar and checked against S&P500_2017.csv (row 252 = 2017-01-03).

A "book" is a portfolio that follows the model's daily recommendation for
every stock: each stock gets 1/N of capital; if the model says "up" the slot
is invested in the stock from today's close to tomorrow's close, otherwise
it sits in cash (0% return). Trading costs: COST_BPS per side on turnover.

Test 1 - same 60 days the team used, same features (windows up to 250 days):
  * leaky  : exact replica of "Producto (Real).ipynb" (features include the
             price of the day the signal trades on).
  * honest : same model, same features, same 249-day training window, but the
             decision for day d+1 only uses prices up to day d.
  * hold   : equal-weight book always invested.
Test 2 - about one year (windows up to 60 days, so more history is testable),
          honest only, retrained every 5 days:
  * price  : original target (next price level), long if forecast > today.
  * return : next-day return target with scale-free features, long if > 0.
  * hold   : equal-weight book always invested.
Every honest book is also compared against random books that are invested
the same fraction of the time (500 draws).

Run:  python Backtest/backtest.py   (from the repo root)
"""
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.preprocessing import MinMaxScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "Backtest", "results")
COST_BPS = 5.0
N_RANDOM = 500
FUNCS = ["mean", "std", "skew", "kurt"]
WIN_T1 = [2, 4, 7, 30, 60, 120, 250]   # as in the notebooks
WIN_T2 = [2, 4, 7, 30, 60]
TRAIN = 249                            # training rows, as in the notebooks
RETRAIN_T2 = 5


def nyse_dates():
    def days(start, end, holidays):
        d = pd.bdate_range(start, end)
        return d[~d.isin(pd.to_datetime(holidays))]
    d16 = days("2016-01-01", "2016-12-31",
               ["2016-01-01", "2016-01-18", "2016-02-15", "2016-03-25", "2016-05-30",
                "2016-07-04", "2016-09-05", "2016-11-24", "2016-12-26"])
    d17 = pd.read_csv(os.path.join(ROOT, "S&P500_2017.csv"), usecols=["Date"],
                      parse_dates=["Date"])["Date"]
    d18 = days("2018-01-01", "2018-03-26",
               ["2018-01-01", "2018-01-15", "2018-02-19"])
    dates = pd.DatetimeIndex(list(d16) + list(d17) + list(d18))
    assert len(d16) == 252 and len(d18) == 58
    return dates


def load_prices():
    px = pd.read_csv(os.path.join(ROOT, "DatosH.csv"))
    px.index = nyse_dates()
    assert len(px) == 561
    s17 = pd.read_csv(os.path.join(ROOT, "S&P500_2017.csv"), index_col="Date",
                      parse_dates=True)
    assert np.allclose(px.loc[s17.index, "AAPL"], s17["AAPL"], rtol=1e-3)
    return px.dropna(axis=1)           # keep stocks with full history


def features(p, windows):
    """Row t = statistics of prices p[t-w+1 .. t] (known at the close of t)."""
    s = pd.Series(p)
    cols = {}
    for f in FUNCS:
        for w in windows:
            if f in ("skew", "kurt") and w == 2:
                continue                 # the notebooks drop skew2/kurt2
            cols[f + str(w)] = getattr(s.rolling(w), f)()
    return pd.DataFrame(cols).fillna(0).values


def xgb():
    # xgboost defaults of 2018 (the version the team used)
    return XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.1,
                        n_jobs=1, verbosity=0)


def fit_predict_level(F, p, train_T, x_now):
    """Train on (F[T-1] -> p[T]) with MinMax scaling, as in the notebooks."""
    X, y = F[train_T - 1], p[train_T].reshape(-1, 1)
    mx, my = MinMaxScaler().fit(X), MinMaxScaler().fit(y)
    m = xgb().fit(mx.transform(X), my.transform(y).ravel())
    out = m.predict(mx.transform(np.atleast_2d(x_now)))
    return my.inverse_transform(out.reshape(-1, 1)).ravel()


def run_ticker(p):
    p = np.asarray(p, dtype=float)
    n = len(p)                           # 561
    res = {}

    # ---------- Test 1 ----------
    F1 = features(p, WIN_T1)
    # (a) leaky replica of "Producto (Real).ipynb", j = 0..59
    pred_leak = {}
    for j in range(60):
        s = n - 501 - j                  # start of the 500-row slice I
        T = np.arange(s + 251, s + 500)  # notebook training dates
        D = n - 2 - j                    # date the prediction is labelled with
        pred_leak[D] = fit_predict_level(F1, p, T, F1[D])[0]
    days1 = np.arange(n - 60, n - 1)     # days whose return is earned (59)
    # notebook rule: invested on day d if pred(d) > pred(d-1), earns r(d)
    res["t1_leaky"] = np.array([pred_leak[d] > pred_leak[d - 1] for d in days1])

    # (b) honest: decide at close d for day d+1 with data <= d
    sig = []
    for d1 in days1:
        d = d1 - 1
        T = np.arange(d - TRAIN + 1, d + 1)
        f = fit_predict_level(F1, p, T, F1[d])[0]
        sig.append(f > p[d])
    res["t1_honest"] = np.array(sig)

    # ---------- Test 2 ----------
    F2 = features(p, WIN_T2)
    first_d = 59 + TRAIN                 # first decision day with full training
    days2 = np.arange(first_d + 1, n)    # earned days (252)
    r = np.r_[np.nan, p[1:] / p[:-1] - 1]
    # scale-free version of the features for the return target
    names = [f + str(w) for f in FUNCS for w in WIN_T2
             if not (f in ("skew", "kurt") and w == 2)]
    F2n = F2.copy()
    for k, nm in enumerate(names):
        if nm.startswith(("mean", "std")):
            F2n[:, k] = F2[:, k] / p
    sig_p, sig_r = [], []
    m_level = m_ret = None
    for i, d1 in enumerate(days2):
        d = d1 - 1
        if i % RETRAIN_T2 == 0:
            T = np.arange(d - TRAIN + 1, d + 1)
            X, y = F2[T - 1], p[T].reshape(-1, 1)
            mx, my = MinMaxScaler().fit(X), MinMaxScaler().fit(y)
            m_level = (xgb().fit(mx.transform(X), my.transform(y).ravel()), mx, my)
            m_ret = xgb().fit(F2n[T - 1], r[T])
        m, mx, my = m_level
        f = my.inverse_transform(m.predict(mx.transform(F2[[d]])).reshape(-1, 1))[0, 0]
        sig_p.append(f > p[d])
        sig_r.append(m_ret.predict(F2n[[d]])[0] > 0)
    res["t2_price"] = np.array(sig_p)
    res["t2_return"] = np.array(sig_r)
    return res, days1, days2


def book(weights_long, rets, cost_bps=COST_BPS):
    """weights_long: bool (days x stocks); equal 1/N slots; cash earns 0."""
    w = weights_long.astype(float) / weights_long.shape[1]
    gross = (w * rets).sum(axis=1)
    turnover = np.abs(np.diff(np.vstack([np.zeros(w.shape[1]), w]), axis=0)).sum(axis=1)
    net = gross - turnover * cost_bps / 1e4
    return gross, net, turnover


def stats(daily, name):
    eq = np.cumprod(1 + daily)
    dd = (eq / np.maximum.accumulate(eq) - 1).min()
    sd = daily.std(ddof=1)
    return {"book": name,
            "total_return": eq[-1] - 1,
            "ann_return": eq[-1] ** (252 / len(daily)) - 1,
            "ann_vol": sd * np.sqrt(252),
            "sharpe": daily.mean() / sd * np.sqrt(252) if sd > 0 else np.nan,
            "max_drawdown": dd}


def random_control(sig, rets, rng):
    """Total gross return of random books invested as often as `sig`."""
    p = sig.mean()
    out = np.empty(N_RANDOM)
    for k in range(N_RANDOM):
        g, _, _ = book(rng.random(sig.shape) < p, rets, 0.0)
        out[k] = np.prod(1 + g) - 1
    return out


def analyse(label, days, books, rets, dates, rng, extra=None):
    rows, curves, notes = [], {}, []
    hold = np.ones_like(next(iter(books.values())))
    g, _, _ = book(hold, rets, 0.0)
    rows.append(stats(g, "Buy & hold (equal weight)") | {"exposure": 1.0,
                "daily_turnover": 0.0, "hit_rate": np.nan, "random_pctile": np.nan})
    curves["Buy & hold"] = g
    up = rets > 0
    for name, sig in books.items():
        g, nnet, to = book(sig, rets)
        rnd = random_control(sig, rets, rng)
        tot_g = np.prod(1 + g) - 1
        hit = (sig == up).mean()       # direction calls right (all stock-days)
        rows.append(stats(nnet, name + " (net)") | {
            "exposure": sig.mean(), "daily_turnover": to.mean(),
            "hit_rate": hit, "random_pctile": (rnd < tot_g).mean()})
        rows.append(stats(g, name + " (gross)") | {
            "exposure": sig.mean(), "daily_turnover": to.mean(),
            "hit_rate": hit, "random_pctile": (rnd < tot_g).mean()})
        curves[name + " (net)"] = nnet
        # mean daily return difference vs an exposure-matched hold, t-stat
        diff = nnet - sig.mean(axis=1) * rets.mean(axis=1)
        notes.append((name, diff.mean() / diff.std(ddof=1) * np.sqrt(len(diff))))
    df = pd.DataFrame(rows)
    df.insert(0, "test", label)
    eq = pd.DataFrame({k: np.cumprod(1 + v) for k, v in curves.items()},
                      index=dates[days])
    return df, eq, notes, up.mean()


def main():
    os.makedirs(OUT, exist_ok=True)
    px = load_prices()
    if len(sys.argv) > 1:              # quick run: python backtest.py 10
        px = px.iloc[:, :int(sys.argv[1])]
    tickers = list(px.columns)
    print(f"{len(tickers)} stocks, {px.index[0].date()} .. {px.index[-1].date()}")
    with Pool(os.cpu_count()) as pool:
        out = pool.map(run_ticker, [px[t].values for t in tickers], chunksize=4)
    days1, days2 = out[0][1], out[0][2]
    S = {k: np.column_stack([o[0][k] for o in out]) for k in out[0][0]}
    P = px.values
    R = np.vstack([np.full(P.shape[1], np.nan), P[1:] / P[:-1] - 1])
    rng = np.random.default_rng(0)

    t1, eq1, n1, up1 = analyse("Test 1: last 60 days, windows to 250", days1,
                               {"Original method (leaky)": S["t1_leaky"],
                                "Same model, honest": S["t1_honest"]},
                               R[days1], px.index, rng)
    t2, eq2, n2, up2 = analyse("Test 2: ~1 year, windows to 60", days2,
                               {"Honest, price target": S["t2_price"],
                                "Honest, return target": S["t2_return"]},
                               R[days2], px.index, rng)
    table = pd.concat([t1, t2], ignore_index=True)
    table.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    eq1.to_csv(os.path.join(OUT, "equity_test1.csv"))
    eq2.to_csv(os.path.join(OUT, "equity_test2.csv"))

    # signals for the two stocks used in the notebooks
    for t in ("AMZN", "F"):
        if t in tickers:
            k = tickers.index(t)
            pd.DataFrame({"leaky": S["t1_leaky"][:, k], "honest": S["t1_honest"][:, k],
                          "return": R[days1, k]}, index=px.index[days1]
                         ).to_csv(os.path.join(OUT, f"signals_test1_{t}.csv"))

    with open(os.path.join(OUT, "tstats.txt"), "w") as fh:
        fh.write(f"Share of up stock-days: test1 {up1:.3f}, test2 {up2:.3f}\n")
        for name, ts in n1 + n2:
            fh.write(f"{name}: t-stat of daily net return vs exposure-matched hold = {ts:.2f}\n")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(14, 5))
        for a, eq, title in ((ax[0], eq1, "Test 1: last 60 days (Dec 2017 - Mar 2018)"),
                             (ax[1], eq2, "Test 2: ~1 year honest (Mar 2017 - Mar 2018)")):
            for c in eq.columns:
                a.plot(eq.index, eq[c], label=c, lw=2 if "Buy" in c else 1.5)
            a.set_title(title); a.set_ylabel("Book value (start = 1)")
            a.grid(alpha=.3); a.legend(fontsize=9); a.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "books.png"), dpi=150)
    except ImportError:
        pass

    pd.set_option("display.width", 200)
    fmt = table.copy()
    for c in ["total_return", "ann_return", "ann_vol", "max_drawdown", "exposure",
              "daily_turnover", "hit_rate", "random_pctile"]:
        fmt[c] = fmt[c].map(lambda v: "" if pd.isna(v) else f"{v:.1%}")
    fmt["sharpe"] = fmt["sharpe"].map(lambda v: f"{v:.2f}")
    print(fmt.drop(columns="test").to_string(index=False))
    print(open(os.path.join(OUT, "tstats.txt")).read())


if __name__ == "__main__":
    main()
