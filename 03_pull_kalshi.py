"""
03_pull_kalshi.py - download Kalshi prices for every NBA game in your schedule.

For each game it finds Kalshi's three markets (winner, spread ladder, total
ladder) and saves, to data/raw/kalshi/<espn game id>.json:
    * the market lists for all three
    * 1-minute prices for the home-team winner contract, from 2 hours before
      tip-off to 4 hours after (pregame + the whole game)
    * 1-minute prices for every winner, spread and total contract over the
      30 minutes before tip-off (the pregame "ladder")

Public market data: no Kalshi account or API key needed.
Needs the ESPN summaries first (01_pull_data.py --seasons 2026), because the
tip-off time and team codes come from them.

Usage
    python 03_pull_kalshi.py --test                 # first game in your schedule
    python 03_pull_kalshi.py --test 401810123       # a specific ESPN game id
    python 03_pull_kalshi.py --max-games 200        # a first batch (~10 min)
    python 03_pull_kalshi.py                        # everything (resumable)
    python 03_pull_kalshi.py --retry-unmatched      # look again for games not found
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

BASES = ["https://api.elections.kalshi.com/trade-api/v2",
         "https://external-api.kalshi.com/trade-api/v2"]
SERIES = {"winner": "KXNBAGAME", "spread": "KXNBASPREAD", "total": "KXNBATOTAL"}
SUMMARY_DIR = Path("data/raw/summary")
OUT_DIR = Path("data/raw/kalshi")
SCHEDULE = Path("data/clean/schedule.parquet")
MONTHS = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()

# ESPN abbreviation -> Kalshi codes to try, most likely first
ALIASES = {"GS": ["GSW", "GS"], "NO": ["NOP", "NO"], "NY": ["NYK", "NY"], "SA": ["SAS", "SA"],
           "UTAH": ["UTA", "UTAH"], "WSH": ["WAS", "WSH"], "BKN": ["BKN", "BRK"],
           "CHA": ["CHA", "CHO"], "PHX": ["PHX", "PHO"]}

_local = threading.local()
_throttle = threading.Lock()
_last_call = [0.0]
MIN_GAP = 0.06          # seconds between any two requests, across all threads


def _session() -> requests.Session:
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
    return _local.s


def get(path: str, params: dict | None = None, retries: int = 5):
    """GET with throttling and retries. Returns parsed JSON, {} for 'not found',
    or None if the request kept failing."""
    for attempt in range(retries):
        for base in BASES:
            with _throttle:
                wait = MIN_GAP - (time.time() - _last_call[0])
                if wait > 0:
                    time.sleep(wait)
                _last_call[0] = time.time()
            try:
                r = _session().get(base + path, params=params, timeout=20)
            except requests.RequestException:
                continue
            if r.status_code == 200:
                return r.json()
            if r.status_code in (400, 404):
                return {}
            if r.status_code == 429:          # rate limited: back off, then retry
                break
        time.sleep(2 ** attempt)
    return None


def parse_time(s) -> datetime | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(str(s).replace("Z", "+00:00")).astimezone(timezone.utc)
    except ValueError:
        return None


def game_info(game_id: int) -> dict | None:
    path = SUMMARY_DIR / f"{game_id}.json"
    if not path.exists():
        return None
    s = json.loads(path.read_text())
    comp = ((s.get("header") or {}).get("competitions") or [{}])[0]
    teams = {c.get("homeAway"): (c.get("team") or {}).get("abbreviation") for c in comp.get("competitors", [])}
    return {"tip": parse_time(comp.get("date")), "home": teams.get("home"), "away": teams.get("away")}


def markets_for(event_ticker: str) -> list:
    """Settled 2025-26 games live in the historical archive; newer ones in the live API."""
    for path in ("/historical/markets", "/markets"):
        body = get(path, {"event_ticker": event_ticker, "limit": 200})
        if body and body.get("markets"):
            return body["markets"]
    return []


def find_event(tip: datetime, home: str, away: str):
    """Try likely Kalshi codes (date in US Eastern time, then +/- a day)."""
    d0 = (tip - timedelta(hours=5)).date()
    tried = []
    for d in (d0, d0 + timedelta(days=1), d0 - timedelta(days=1)):
        for a in ALIASES.get(away, [away]):
            for h in ALIASES.get(home, [home]):
                code = f"{d:%y}{MONTHS[d.month - 1]}{d:%d}{a}{h}"
                tried.append(code)
                mk = markets_for(f"{SERIES['winner']}-{code}")
                if mk:
                    return code, h, a, mk, tried
    return None, None, None, [], tried


def candles(series: str, ticker: str, start: int, end: int) -> list:
    params = {"start_ts": start, "end_ts": end, "period_interval": 1}
    for path in (f"/historical/markets/{ticker}/candlesticks",
                 f"/series/{series}/markets/{ticker}/candlesticks"):
        body = get(path, params)
        if body and body.get("candlesticks"):
            return body["candlesticks"]
    return []


def pull_game(game_id: int, force: bool = False, retry_unmatched: bool = False) -> str:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{game_id}.json"
    if out.exists() and not force:
        if not retry_unmatched or json.loads(out.read_text()).get("matched"):
            return "cached"
    info = game_info(game_id)
    if not info or not info["tip"] or not info["home"]:
        return "no_summary"
    tip = info["tip"]
    code, h, a, winners, tried = find_event(tip, info["home"], info["away"])
    record = {"game_id": game_id, "tip_utc": tip.isoformat(), "espn_home": info["home"],
              "espn_away": info["away"], "matched": bool(code), "tried": tried}
    if not code:
        out.write_text(json.dumps(record))
        return "unmatched"

    spreads = markets_for(f"{SERIES['spread']}-{code}")
    totals = markets_for(f"{SERIES['total']}-{code}")
    home_ticker = next((m["ticker"] for m in winners if m["ticker"].endswith("-" + h)), winners[0]["ticker"])
    t0 = int(tip.timestamp())

    ladder_candles = {}
    for series, mlist in ((SERIES["winner"], winners), (SERIES["spread"], spreads), (SERIES["total"], totals)):
        for m in mlist:
            ladder_candles[m["ticker"]] = candles(series, m["ticker"], t0 - 30 * 60, t0)

    record.update({
        "code": code, "kalshi_home": h, "kalshi_away": a, "home_ticker": home_ticker,
        "winner_markets": winners, "spread_markets": spreads, "total_markets": totals,
        "winner_candles": candles(SERIES["winner"], home_ticker, t0 - 2 * 3600, t0 + 4 * 3600),
        "ladder_candles": ladder_candles,
    })
    out.write_text(json.dumps(record))
    return "ok"


def describe(game_id: int) -> None:
    status = pull_game(game_id, force=True)
    rec = json.loads((OUT_DIR / f"{game_id}.json").read_text()) if (OUT_DIR / f"{game_id}.json").exists() else {}
    print(f"ESPN game {game_id}: {rec.get('espn_away')} at {rec.get('espn_home')}, tip {rec.get('tip_utc')}")
    print(f"result: {status}")
    if status != "ok":
        print("Kalshi codes tried:", rec.get("tried"))
        print("Send this output to Claude.")
        return
    print(f"Kalshi event code: {rec['code']}  (home ticker {rec['home_ticker']})")
    print(f"markets: {len(rec['winner_markets'])} winner, {len(rec['spread_markets'])} spread, "
          f"{len(rec['total_markets'])} total")
    print(f"1-minute candles for the home winner contract: {len(rec['winner_candles'])}")
    print("pregame ladder (last candle before tip: bid / ask):")
    for t, cs in rec["ladder_candles"].items():
        if cs:
            c = cs[-1]
            print(f"  {t:<34} bid {c.get('yes_bid', {}).get('close')}  ask {c.get('yes_ask', {}).get('close')}")
        else:
            print(f"  {t:<34} (no candles)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", nargs="?", const="first", metavar="GAME_ID",
                    help="pull one game and describe it (default: first game in the schedule)")
    ap.add_argument("--max-games", type=int, help="only the first N games (by date)")
    ap.add_argument("--workers", type=int, default=3, help="parallel downloads (default 3)")
    ap.add_argument("--retry-unmatched", action="store_true", help="look again for games not found last time")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sched = pd.read_parquet(SCHEDULE).sort_values(["game_date", "game_id"])
    have = {int(p.stem) for p in SUMMARY_DIR.glob("*.json")}
    ids = [int(g) for g in sched["game_id"] if int(g) in have]
    if not ids:
        raise SystemExit("no ESPN summaries for the games in data/clean/schedule.parquet - "
                         "run: python 01_pull_data.py --seasons 2026")

    if args.test:
        describe(ids[0] if args.test == "first" else int(args.test))
        return
    if args.max_games:
        ids = ids[: args.max_games]

    print(f"pulling Kalshi data for {len(ids)} games with {args.workers} workers")
    status = {"ok": 0, "cached": 0, "unmatched": 0, "no_summary": 0}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(pull_game, g, False, args.retry_unmatched): g for g in ids}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                s = fut.result()
            except Exception as exc:  # keep going; the game is retried next run
                print(f"  {futures[fut]}: error {exc!s:.80}")
                s = "error"
            status[s] = status.get(s, 0) + 1
            if i % 50 == 0 or i == len(ids):
                print(f"  {i}/{len(ids)}  {status}")

    unmatched = []
    for g in ids:
        p = OUT_DIR / f"{g}.json"
        if p.exists():
            rec = json.loads(p.read_text())
            if not rec.get("matched"):
                unmatched.append(f"{g}\t{rec.get('espn_away')} at {rec.get('espn_home')}\t{rec.get('tip_utc')}\t"
                                 f"tried {','.join(rec.get('tried', [])[:4])}")
    if unmatched:
        Path("data/kalshi_unmatched.txt").write_text("\n".join(unmatched))
        print(f"{len(unmatched)} games had no Kalshi market; listed in data/kalshi_unmatched.txt")


if __name__ == "__main__":
    main()
