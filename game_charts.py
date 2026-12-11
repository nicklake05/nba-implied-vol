"""
game_charts.py - real slide charts for ONE game, straight from ESPN and Kalshi.

Default: 2026 NBA Finals Game 4, Spurs at Knicks (June 10, 2026), the Knicks'
29-point comeback. Needs nba_vol.py in the same folder. No Kalshi account needed.

Usage
    python game_charts.py
    python game_charts.py --espn 401859966 --kalshi 26JUN10SASNYK     # any other game

Writes to slide_charts/:
    game_ladder.png    pregame Kalshi spread ladder + the fitted normal curve
    game_ingame.png    score, Kalshi price, ESPN win prob., Kalshi-implied vol
    game_stats.txt     the numbers quoted on the slide
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from scipy.optimize import least_squares
from scipy.stats import norm
from sportsdataverse.nba import espn_nba_pbp

from nba_vol import implied_sigma_ingame, win_prob

BASES = ["https://api.elections.kalshi.com/trade-api/v2", "https://external-api.kalshi.com/trade-api/v2"]
OUT = Path("slide_charts")
BLUE, ORANGE, AQUA, INK, INK2, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e", "#e4e3df"


def kget(path, params=None):
    for base in BASES:
        try:
            r = requests.get(base + path, params=params, timeout=30)
            if r.status_code == 200:
                return r.json()
        except requests.RequestException:
            pass
    return {}


def markets(event):
    for path in ("/historical/markets", "/markets"):
        m = kget(path, {"event_ticker": event, "limit": 200}).get("markets") or []
        if m:
            return m
    return []


def candles(series, ticker, start, end):
    p = {"start_ts": start, "end_ts": end, "period_interval": 1}
    for path in (f"/historical/markets/{ticker}/candlesticks", f"/series/{series}/markets/{ticker}/candlesticks"):
        c = kget(path, p).get("candlesticks") or []
        if c:
            return c
    return []


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def quote(c):
    bid, ask = f((c.get("yes_bid") or {}).get("close")), f((c.get("yes_ask") or {}).get("close"))
    last = f((c.get("price") or {}).get("close"))
    mid = (bid + ask) / 2 if (np.isfinite(bid) and np.isfinite(ask) and 0 < bid <= ask < 1) else \
        (last if np.isfinite(last) and 0 < last < 1 else np.nan)
    return {"ts": int(c.get("end_period_ts", 0)), "mid": mid}


def clock_s(v):
    if not v:
        return np.nan
    if ":" in str(v):
        m, s = str(v).split(":")
        return int(m) * 60 + float(s)
    return f(v)


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": GRID,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": GRID, "grid.linewidth": 0.8, "figure.facecolor": "white"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--espn", type=int, default=401859966)
    ap.add_argument("--kalshi", default="26JUN10SASNYK")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    style()

    # ---------- ESPN: plays, scores, wallclock, ESPN win probability ----------
    s = espn_nba_pbp(game_id=args.espn, raw=True)
    comp = (s.get("header", {}).get("competitions") or [{}])[0]
    teams = {c["homeAway"]: c["team"]["abbreviation"] for c in comp.get("competitors", [])}
    tip = datetime.fromisoformat(comp["date"].replace("Z", "+00:00")).astimezone(timezone.utc)
    t0 = int(tip.timestamp())
    wp = {str(w.get("playId")): w.get("homeWinPercentage") for w in s.get("winprobability") or []}
    rows = []
    for p in s.get("plays") or []:
        per = int((p.get("period") or {}).get("number") or 0)
        cs = clock_s((p.get("clock") or {}).get("displayValue"))
        if not 1 <= per <= 4 or not np.isfinite(cs):
            continue
        rows.append({"t": ((per - 1) * 720 + 720 - cs) / 2880,
                     "lead": f(p.get("homeScore")) - f(p.get("awayScore")),
                     "p_espn": f(wp.get(str(p.get("id")))), "wallclock": p.get("wallclock"),
                     "text": p.get("text"), "home": f(p.get("homeScore")), "away": f(p.get("awayScore"))})
    plays = pd.DataFrame(rows)
    print(f"ESPN: {teams.get('away')} at {teams.get('home')}, tip {tip:%Y-%m-%d %H:%M} UTC, {len(plays)} plays")

    # ---------- Kalshi: ladder + home winner minute prices ----------
    code, home_k = args.kalshi.upper(), args.kalshi.upper()[-3:]
    win = markets(f"KXNBAGAME-{code}")
    spr = markets(f"KXNBASPREAD-{code}")
    if not win:
        raise SystemExit(f"No Kalshi winner market for {code}. Check the code (date + away + home).")
    lad = []
    for series, kind, mlist in (("KXNBAGAME", "winner", win), ("KXNBASPREAD", "spread", spr)):
        for m in mlist:
            qs = [quote(c) for c in candles(series, m["ticker"], t0 - 1800, t0)]
            qs = [q for q in qs if np.isfinite(q["mid"])]
            if not qs:
                continue
            suffix = m["ticker"].rsplit("-", 1)[-1]
            team = suffix.rstrip("0123456789")
            lad.append({"side": 1.0 if team == home_k else -1.0,
                        "k": 0.0 if kind == "winner" else f(m.get("floor_strike")), "mid": qs[-1]["mid"]})
    lad = pd.DataFrame(lad)
    home_ticker = next(m["ticker"] for m in win if m["ticker"].endswith("-" + home_k))
    prices = pd.DataFrame([quote(c) for c in candles("KXNBAGAME", home_ticker, t0 - 3600, t0 + 4 * 3600)])
    prices = prices[np.isfinite(prices["mid"])].sort_values("ts")
    print(f"Kalshi: {len(win)} winner + {len(spr)} spread contracts, {len(prices)} one-minute prices")

    # ---------- fit mu, sigma to the pregame ladder ----------
    use = lad[lad["mid"].between(0.03, 0.97)]
    fit = least_squares(lambda th: norm.cdf((use.side * th[0] - use.k) / th[1]) - use["mid"],
                        x0=[0.0, 12.0], bounds=([-40, 3], [40, 40]))
    mu, sig = fit.x
    p_pre = lad.loc[(lad.k == 0) & (lad.side > 0), "mid"]
    p_pre = float(p_pre.iloc[0]) if len(p_pre) else norm.cdf(mu / sig)

    # ---------- line Kalshi prices up with plays ----------
    plays["ts"] = (pd.to_datetime(plays["wallclock"], utc=True, errors="coerce", format="ISO8601")
                   - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)
    ok = plays["ts"].notna()
    plays["p_kalshi"] = np.nan
    if ok.any() and len(prices):
        m = pd.merge_asof(plays.loc[ok, ["ts"]].astype("int64").reset_index().sort_values("ts"),
                          prices[["ts", "mid"]].astype({"ts": "int64"}), on="ts",
                          direction="backward", tolerance=180).set_index("index")
        plays.loc[m.index, "p_kalshi"] = m["mid"]
    plays["p_model"] = win_prob(plays["lead"], plays["t"], mu, sig)
    plays["sigma_k"] = implied_sigma_ingame(plays["lead"], plays["t"], mu, plays["p_kalshi"])
    plays["minute"] = plays["t"] * 48

    # ---------- chart 1: the ladder ----------
    xs = np.linspace(mu - 3.2 * sig, mu + 3.2 * sig, 300)
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.fill_between(xs, 0, 1 - norm.cdf((xs - mu) / sig), color=BLUE, alpha=0.08, linewidth=0)
    ax.plot(xs, 1 - norm.cdf((xs - mu) / sig), color=BLUE, lw=2,
            label=f"fitted normal: μ = {mu:+.1f}, σ = {sig:.1f}")
    ax.scatter(np.where(lad.side > 0, lad.k, -lad.k), np.where(lad.side > 0, lad["mid"], 1 - lad["mid"]),
               s=46, color=ORANGE, edgecolor="white", linewidth=1.5, zorder=3,
               label="Kalshi prices 1 min before tip")
    ax.axvline(mu, color=INK2, lw=1, ls="--")
    ax.set_xlabel(f"{teams.get('home')} margin threshold x (points)")
    ax.set_ylabel(f"P({teams.get('home')} margin > x)")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    fig.tight_layout(); fig.savefig(OUT / "game_ladder.png", dpi=220); plt.close(fig)

    # ---------- chart 2: in-game ----------
    g = plays.sort_values("t")
    g["sigma_s"] = g["sigma_k"].rolling(9, min_periods=3, center=True).median()
    fig, axes = plt.subplots(3, 1, figsize=(5.4, 4.6), sharex=True, gridspec_kw={"height_ratios": [1, 1.4, 1]})
    axes[0].fill_between(g.minute, 0, g.lead, step="post", color=BLUE, alpha=0.15, linewidth=0)
    axes[0].step(g.minute, g.lead, where="post", color=BLUE, lw=1.6)
    axes[0].axhline(0, color=INK2, lw=0.8)
    axes[0].set_ylabel(f"{teams.get('home')} lead")
    axes[1].plot(g.minute, g.p_kalshi, color=BLUE, lw=2, label="Kalshi price (market)")
    axes[1].plot(g.minute, g.p_espn, color=ORANGE, lw=1.4, label="ESPN win prob. (model)")
    axes[1].set_ylim(0, 1); axes[1].set_ylabel(f"P({teams.get('home')} wins)")
    axes[1].legend(frameon=False, fontsize=8.5, loc="upper left")
    keep = g.minute <= 42
    axes[2].plot(g.minute[keep], g.sigma_s[keep], color=AQUA, lw=2)
    axes[2].axhline(sig, color=INK2, lw=1, ls="--")
    axes[2].text(47.5, sig, "pregame\nimplied vol", fontsize=8.5, color=INK2, ha="right", va="center")
    axes[2].set_ylim(max(0, sig - 8), sig + 12)
    axes[2].set_ylabel("Implied vol"); axes[2].set_xlabel("Game minute"); axes[2].set_xlim(0, 48)
    fig.tight_layout(); fig.savefig(OUT / "game_ingame.png", dpi=220); plt.close(fig)

    # ---------- the numbers for the slide ----------
    low = g.loc[g["lead"].idxmin()]
    kmin = g.loc[g["p_kalshi"].idxmin()] if g["p_kalshi"].notna().any() else None
    lines = [
        f"Game: {teams.get('away')} at {teams.get('home')}, ESPN {args.espn}, Kalshi {code}",
        f"Pregame Kalshi P({teams.get('home')} wins): {p_pre:.2f}",
        f"Fitted pregame expected margin mu: {mu:+.1f} points; implied vol sigma: {sig:.1f} points",
        f"Biggest {teams.get('home')} deficit: {low['lead']:+.0f} at minute {low['minute']:.1f} "
        f"({teams.get('away')} {low['away']:.0f}, {teams.get('home')} {low['home']:.0f}); model P = {low['p_model']:.3f}, ESPN P = {low['p_espn']:.3f}, "
        f"Kalshi P = {low['p_kalshi']:.3f}",
    ]
    if kmin is not None:
        lines.append(f"Lowest Kalshi price for {teams.get('home')}: {kmin['p_kalshi']:.2f} at minute "
                     f"{kmin['minute']:.1f} (lead {kmin['lead']:+.0f})")
    lines.append(f"Plays matched to a Kalshi price: {g['p_kalshi'].notna().mean():.0%}")
    (OUT / "game_stats.txt").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"\nCharts saved in {OUT}/ : game_ladder.png, game_ingame.png")


if __name__ == "__main__":
    main()
