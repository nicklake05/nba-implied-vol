"""
01_pull_data.py - download raw ESPN game summaries with sportsdataverse-py.

Each game's summary JSON holds everything this project needs:
    pickcenter      pregame spread, total and moneylines (one entry per sportsbook)
    winprobability  ESPN's model win probability, one entry per play
    plays           every play: period, clock, score, text
    header          teams and home/away

The script only downloads and caches. Parsing happens in 02_build_tables.py,
so a parsing bug never forces a re-download.

Usage
    pip install sportsdataverse pandas pyarrow
    python 01_pull_data.py --test 401585183          # one game: see what comes back
    python 01_pull_data.py --seasons 2023 2024 2025  # full pull (resumable)

    # If the summaries carry no betting lines (02_build_tables.py --diagnose
    # says NOWHERE), pull them from ESPN's separate odds endpoint instead:
    python 01_pull_data.py --test-odds 401585183       # one game: see what comes back
    python 01_pull_data.py --odds --seasons 2025        # all games (resumable)

Seasons are labelled by the year they END: 2025 = the 2024-25 season.
A full season is ~1,230 games; at --sleep 1.0 that is ~20-25 minutes per season.
Re-running skips games already saved, so it is safe to stop and restart.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import requests
from sportsdataverse.nba import espn_nba_game_odds, espn_nba_pbp, load_nba_schedule

RAW_DIR = Path("data/raw/summary")
ODDS_DIR = Path("data/raw/odds")
CLEAN_DIR = Path("data/clean")


def load_games(seasons: list[int]) -> pd.DataFrame:
    """Completed regular-season games from the sportsdataverse schedule release."""
    sched = load_nba_schedule(seasons=seasons, return_as_pandas=True)
    done = sched[(sched["season_type"] == 2) & (sched["status_type_completed"] == True)]  # noqa: E712
    cols = ["game_id", "season", "game_date", "home_id", "home_abbreviation",
            "away_id", "away_abbreviation", "home_score", "away_score"]
    games = done[cols].drop_duplicates("game_id").copy()
    games["game_id"] = games["game_id"].astype(int)
    for c in ("home_score", "away_score"):
        games[c] = pd.to_numeric(games[c], errors="coerce")
    return games.sort_values(["game_date", "game_id"]).reset_index(drop=True)


def fetch_summary(game_id: int, sleep: float, retries: int = 3) -> str:
    """Download one game's raw summary to data/raw/summary/<id>.json.
    Returns 'cached', 'ok' or 'failed'."""
    path = RAW_DIR / f"{game_id}.json"
    if path.exists():
        return "cached"
    for attempt in range(retries):
        try:
            data = espn_nba_pbp(game_id=int(game_id), raw=True)
            path.write_text(json.dumps(data))
            time.sleep(sleep)
            return "ok"
        except Exception as exc:  # network hiccups, throttling, bad ids
            wait = sleep * 2 ** (attempt + 1)
            print(f"  {game_id}: attempt {attempt + 1} failed ({exc!s:.80}); waiting {wait:.0f}s")
            time.sleep(wait)
    return "failed"


def describe_one(game_id: int) -> None:
    """Pull one game and print the parts this project uses, so you can see
    the real field names before running the full pull."""
    data = espn_nba_pbp(game_id=int(game_id), raw=True)
    print("top-level keys:", sorted(data.keys()))

    pc = data.get("pickcenter") or []
    print(f"\npickcenter: {len(pc)} sportsbook entr{'y' if len(pc) == 1 else 'ies'}")
    for item in pc:
        h, a = item.get("homeTeamOdds", {}), item.get("awayTeamOdds", {})
        print(f"  {item.get('provider', {}).get('name')!r:>20}  details={item.get('details')!r}  "
              f"spread={item.get('spread')}  total={item.get('overUnder')}  "
              f"home ML={h.get('moneyLine')} fav={h.get('favorite')}  away ML={a.get('moneyLine')}")

    wp = data.get("winprobability") or []
    print(f"\nwinprobability: {len(wp)} rows; first: {wp[:1]}")

    plays = data.get("plays") or []
    print(f"plays: {len(plays)} rows; first play keys: {sorted(plays[0].keys()) if plays else None}")
    if plays:
        p = plays[0]
        print("  example:", {k: p.get(k) for k in ("id", "period", "clock", "homeScore", "awayScore", "text")})


# ------------------------------------------------------- odds endpoint ---

def _resolve_refs(raw: dict) -> dict:
    """ESPN's core API sometimes lists items as links ({"$ref": url}) instead of
    the data itself. Follow those links so the cached file holds real data."""
    items = []
    for it in raw.get("items", []) or []:
        if isinstance(it, dict) and set(it) <= {"$ref"} and it.get("$ref"):
            url = it["$ref"].replace("http://", "https://")
            it = requests.get(url, timeout=20).json()
        items.append(it)
    raw["items"] = items
    return raw


def fetch_odds(game_id: int, sleep: float, retries: int = 3) -> str:
    """Download one game's odds to data/raw/odds/<id>.json."""
    path = ODDS_DIR / f"{game_id}.json"
    if path.exists():
        return "cached"
    for attempt in range(retries):
        try:
            raw = espn_nba_game_odds(event_id=int(game_id), return_parsed=False)
            path.write_text(json.dumps(_resolve_refs(raw or {})))
            time.sleep(sleep)
            return "ok"
        except Exception as exc:
            wait = sleep * 2 ** (attempt + 1)
            print(f"  {game_id}: attempt {attempt + 1} failed ({exc!s:.80}); waiting {wait:.0f}s")
            time.sleep(wait)
    return "failed"


def describe_odds(game_id: int) -> None:
    """Pull one game's odds and show what the parser makes of them."""
    raw = _resolve_refs(espn_nba_game_odds(event_id=int(game_id), return_parsed=False) or {})
    items = raw.get("items", []) or []
    print(f"odds endpoint: {len(items)} sportsbook entr{'y' if len(items) == 1 else 'ies'}")
    if not items:
        print("No odds for this game here either. Send this output to Claude.")
        return
    print("first entry (truncated):")
    print(json.dumps(items[0], indent=1)[:2500])
    import importlib.util
    spec = importlib.util.spec_from_file_location("build", Path(__file__).with_name("02_build_tables.py"))
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    print("\nparsed as:")
    for r in build.parse_lines(int(game_id), {"core_odds": items}):
        print(f"  {r['provider_name']!r:>24}  spread={r['spread_raw']}  total={r['total']}  "
              f"home ML={r['home_ml']}  away ML={r['away_ml']}  mu={r['mu']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seasons", type=int, nargs="+", help="season end years, e.g. 2023 2024 2025")
    ap.add_argument("--test", type=int, metavar="GAME_ID", help="pull and describe a single game")
    ap.add_argument("--sleep", type=float, default=1.0, help="seconds between requests (default 1.0)")
    ap.add_argument("--test-odds", type=int, metavar="GAME_ID", help="pull and describe one game's odds")
    ap.add_argument("--odds", action="store_true", help="pull odds (not summaries) for --seasons")
    args = ap.parse_args()

    if args.test:
        describe_one(args.test)
        return
    if args.test_odds:
        describe_odds(args.test_odds)
        return
    if not args.seasons:
        ap.error("give --seasons or --test")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)

    games = load_games(args.seasons)
    games.to_parquet(CLEAN_DIR / "schedule.parquet", index=False)
    print(f"{len(games)} completed regular-season games in seasons {args.seasons}")

    ODDS_DIR.mkdir(parents=True, exist_ok=True)
    fetch = fetch_odds if args.odds else fetch_summary
    print("pulling", "ODDS" if args.odds else "game summaries")

    status = {"ok": 0, "cached": 0, "failed": 0}
    failed = []
    for i, gid in enumerate(games["game_id"], 1):
        s = fetch(gid, args.sleep)
        status[s] += 1
        if s == "failed":
            failed.append(gid)
        if i % 100 == 0 or i == len(games):
            print(f"  {i}/{len(games)}  {status}")

    if failed:
        name = "data/failed_odds_ids.txt" if args.odds else "data/failed_game_ids.txt"
        Path(name).write_text("\n".join(map(str, failed)))
        print(f"{len(failed)} games failed; ids saved to {name}. Re-run to retry.")


if __name__ == "__main__":
    main()
