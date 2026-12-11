"""
04_build_kalshi.py - turn the Kalshi downloads into tables, and line Kalshi's
in-game prices up with ESPN's plays.

Run 02_build_tables.py first (it makes games.parquet and plays.parquet).

Writes to data/clean/:
    kalshi_ladder.parquet  one row per game x contract: the pregame bid / ask / mid
                           for every winner, spread and total contract
    games_k.parquet        ESPN games + Kalshi's pregame home-win price
    plays_k.parquet        ESPN plays + Kalshi's home-win price at that moment

Conventions (same as everywhere else):
    side "home" contracts pay if the home team wins (by more than `strike`)
    side "away" contracts pay if the away team wins (by more than `strike`)
    prices are probabilities between 0 and 1

Usage
    python 04_build_kalshi.py
    python 04_build_kalshi.py --selftest
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

KALSHI_DIR = Path("data/raw/kalshi")
CLEAN_DIR = Path("data/clean")


def f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def candle_quote(c: dict) -> dict:
    """Bid, ask, mid and last trade from one candlestick. The mid uses the
    bid/ask when there is a real two-sided quote, otherwise the last price."""
    bid = f((c.get("yes_bid") or {}).get("close"))
    ask = f((c.get("yes_ask") or {}).get("close"))
    last = f((c.get("price") or {}).get("close"))
    if np.isfinite(bid) and np.isfinite(ask) and 0 < bid <= ask < 1:
        mid = (bid + ask) / 2
    elif np.isfinite(last) and 0 < last < 1:
        mid = last
    else:
        mid = np.nan
    return {"ts": int(c.get("end_period_ts", 0)), "bid": bid, "ask": ask, "last": last,
            "mid": mid, "volume": f(c.get("volume"))}


def contract_side(ticker: str, kind: str, home_code: str) -> tuple[str | None, float]:
    """'home'/'away' and the strike implied by the ticker suffix (e.g. -NYK9 -> NYK, 9.5)."""
    suffix = ticker.rsplit("-", 1)[-1]
    if kind == "total":
        return None, np.nan
    team = re.sub(r"\d+$", "", suffix)
    return ("home" if team == home_code else "away"), np.nan


def parse_game(rec: dict) -> tuple[list[dict], dict, pd.DataFrame]:
    """Returns (ladder rows, one games row, in-game price frame)."""
    gid, h = rec["game_id"], rec["kalshi_home"]
    tip = int(datetime.fromisoformat(rec["tip_utc"]).timestamp())
    rows = []
    for kind in ("winner", "spread", "total"):
        for m in rec.get(f"{kind}_markets", []):
            side, _ = contract_side(m["ticker"], kind, h)
            strike = 0.0 if kind == "winner" else f(m.get("floor_strike"))
            quotes = [candle_quote(c) for c in rec.get("ladder_candles", {}).get(m["ticker"], [])]
            quotes = [q for q in quotes if q["ts"] <= tip and np.isfinite(q["mid"])]
            last = quotes[-1] if quotes else {"bid": np.nan, "ask": np.nan, "mid": np.nan, "last": np.nan}
            rows.append({"game_id": gid, "kind": kind, "ticker": m["ticker"], "side": side, "strike": strike,
                         "bid": last["bid"], "ask": last["ask"], "mid": last["mid"], "last": last["last"],
                         "volume_30m": sum(q["volume"] for q in quotes if np.isfinite(q["volume"])),
                         "result": m.get("result")})
    home_w = next((r for r in rows if r["kind"] == "winner" and r["side"] == "home"), {})
    away_w = next((r for r in rows if r["kind"] == "winner" and r["side"] == "away"), {})
    game = {"game_id": gid, "kalshi_code": rec["code"], "tip_ts": tip,
            "p_home_k": home_w.get("mid", np.nan), "home_bid": home_w.get("bid", np.nan),
            "home_ask": home_w.get("ask", np.nan), "away_bid": away_w.get("bid", np.nan),
            "away_ask": away_w.get("ask", np.nan),
            "n_spread": sum(r["kind"] == "spread" for r in rows),
            "n_total": sum(r["kind"] == "total" for r in rows)}
    prices = pd.DataFrame([candle_quote(c) for c in rec.get("winner_candles", [])])
    if not prices.empty:
        prices = prices[np.isfinite(prices["mid"])]
        prices.insert(0, "game_id", gid)
    return rows, game, prices


def to_epoch(series: pd.Series) -> pd.Series:
    t = pd.to_datetime(series, utc=True, errors="coerce", format="ISO8601")
    return (t - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)


def attach_prices(plays: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """For every play, Kalshi's home-win price in the most recent minute
    (at most 3 minutes old) before the play's wallclock time."""
    plays = plays.copy()
    plays["ts"] = to_epoch(plays["wallclock"]) if "wallclock" in plays else np.nan
    out = plays.assign(p_kalshi=np.nan, k_bid=np.nan, k_ask=np.nan)
    ok = plays["ts"].notna()
    if prices.empty or not ok.any():
        return out
    left = (plays.loc[ok, ["game_id", "ts"]].astype({"ts": "int64"})
            .rename_axis("_row").reset_index().sort_values("ts"))
    right = prices.rename(columns={"mid": "p_kalshi", "bid": "k_bid", "ask": "k_ask"})[
        ["game_id", "ts", "p_kalshi", "k_bid", "k_ask"]].astype({"ts": "int64"}).sort_values("ts")
    merged = pd.merge_asof(left, right, on="ts", by="game_id", direction="backward", tolerance=180)
    merged = merged.set_index("_row")
    out.loc[merged.index, ["p_kalshi", "k_bid", "k_ask"]] = merged[["p_kalshi", "k_bid", "k_ask"]].values
    return out


def build() -> None:
    files = sorted(KALSHI_DIR.glob("*.json"))
    if not files:
        raise SystemExit("no Kalshi files - run: python 03_pull_kalshi.py")
    ladder, kgames, prices, unmatched = [], [], [], 0
    for p in files:
        rec = json.loads(p.read_text())
        if not rec.get("matched"):
            unmatched += 1
            continue
        rows, game, pr = parse_game(rec)
        ladder += rows
        kgames.append(game)
        if not pr.empty:
            prices.append(pr)
    ladder = pd.DataFrame(ladder)
    kgames = pd.DataFrame(kgames)
    prices = pd.concat(prices, ignore_index=True) if prices else pd.DataFrame()
    ladder.to_parquet(CLEAN_DIR / "kalshi_ladder.parquet", index=False)

    games = pd.read_parquet(CLEAN_DIR / "games.parquet")
    games = games.drop(columns=[c for c in ("mu", "total", "home_ml", "away_ml", "p_raw_home", "p_raw_away",
                                             "p_home", "overround") if c in games])
    games_k = games.merge(kgames, on="game_id", how="inner")
    games_k["final_margin"] = games_k["home_score"] - games_k["away_score"]
    games_k.to_parquet(CLEAN_DIR / "games_k.parquet", index=False)

    plays = pd.read_parquet(CLEAN_DIR / "plays.parquet")
    plays = plays[plays["game_id"].isin(games_k["game_id"])].drop(columns=["mu", "total"], errors="ignore")
    plays_k = attach_prices(plays, prices)
    plays_k.to_parquet(CLEAN_DIR / "plays_k.parquet", index=False)

    # ---- sanity checks ----
    g = games_k.dropna(subset=["p_home_k"])
    spread_ba = (g["home_ask"] - g["home_bid"]).median()
    print(f"{len(files)} Kalshi files | {len(kgames)} matched | {unmatched} with no Kalshi market")
    print(f"{len(games_k)} games joined to ESPN | {len(g)} have a pregame home-win price")
    print(f"median contracts per game: {kgames['n_spread'].median():.0f} spread, {kgames['n_total'].median():.0f} total")
    print(f"median pregame bid-ask on the winner contract: {spread_ba:.3f}  (0.01-0.02 is typical)")
    print(f"mean Kalshi p_home {g['p_home_k'].mean():.3f} vs home win rate {g['home_won'].mean():.3f}")
    if "p_espn_pregame" in g:
        print(f"median |ESPN pregame p - Kalshi p|: {(g['p_espn_pregame'] - g['p_home_k']).abs().median():.3f}")
    print(f"{len(plays_k)} plays | {plays_k['ts'].notna().mean():.0%} have a wallclock time | "
          f"{plays_k['p_kalshi'].notna().mean():.0%} matched to a Kalshi price")
    if plays_k["ts"].notna().mean() < 0.5:
        print("WARNING: most plays have no wallclock time, so in-game Kalshi prices can't be lined up. "
              "Send this output to Claude.")


# ---------------------------------------------------------- self-test ----

def _selftest() -> None:
    tip = "2026-04-18T17:00:00+00:00"
    t0 = int(datetime.fromisoformat(tip).timestamp())

    def c(ts, bid, ask, last):
        return {"end_period_ts": ts, "price": {"close": str(last)}, "yes_bid": {"close": str(bid)},
                "yes_ask": {"close": str(ask)}, "volume": "10"}
    rec = {"game_id": 1, "matched": True, "tip_utc": tip, "code": "26APR18ATLNYK", "kalshi_home": "NYK",
           "winner_markets": [{"ticker": "KXNBAGAME-26APR18ATLNYK-NYK"}, {"ticker": "KXNBAGAME-26APR18ATLNYK-ATL"}],
           "spread_markets": [{"ticker": "KXNBASPREAD-26APR18ATLNYK-NYK3", "floor_strike": 3.5},
                              {"ticker": "KXNBASPREAD-26APR18ATLNYK-ATL3", "floor_strike": 3.5}],
           "total_markets": [{"ticker": "KXNBATOTAL-26APR18ATLNYK-213", "floor_strike": 213.5}],
           "ladder_candles": {"KXNBAGAME-26APR18ATLNYK-NYK": [c(t0 - 60, "0.68", "0.70", "0.69"),
                                                               c(t0 + 60, "0.9", "0.92", "0.91")],
                              "KXNBAGAME-26APR18ATLNYK-ATL": [c(t0 - 60, "0.30", "0.32", "0.31")],
                              "KXNBASPREAD-26APR18ATLNYK-NYK3": [c(t0 - 60, "0", "1", "0.55")],
                              "KXNBASPREAD-26APR18ATLNYK-ATL3": [],
                              "KXNBATOTAL-26APR18ATLNYK-213": [c(t0 - 60, "0.49", "0.51", "0.5")]},
           "winner_candles": [c(t0 + 60 * i, "0.68", "0.70", "0.69") for i in range(5)]}
    rows, game, prices = parse_game(rec)
    r = {x["ticker"].rsplit("-", 1)[-1]: x for x in rows}
    assert abs(game["p_home_k"] - 0.69) < 1e-9 and r["ATL"]["side"] == "away" and r["NYK3"]["side"] == "home"
    assert r["NYK3"]["strike"] == 3.5 and abs(r["NYK3"]["mid"] - 0.55) < 1e-9    # no real quote -> last
    assert np.isnan(r["ATL3"]["mid"]) and r["213"]["side"] is None and len(prices) == 5
    plays = pd.DataFrame({"game_id": [1, 1, 1],
                          "wallclock": ["2026-04-18T17:01:30Z", "2026-04-18T17:03:10Z", "2026-04-18T18:00:00Z"]})
    pk = attach_prices(plays, prices)
    assert pk["p_kalshi"].iloc[0] == 0.69 and pk["p_kalshi"].notna().sum() == 2   # last play too far from a price
    print("selftest passed:", {"p_home_k": round(game["p_home_k"], 3), "ladder_rows": len(rows),
                               "plays_matched": int(pk["p_kalshi"].notna().sum())})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    _selftest() if args.selftest else build()
