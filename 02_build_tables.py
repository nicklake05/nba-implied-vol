"""
02_build_tables.py - parse the cached ESPN summaries into the two tables
every later step reads from.

    data/clean/lines.parquet   one row per game x sportsbook (all books kept)
    data/clean/games.parquet   one row per game, for ONE chosen sportsbook
    data/clean/plays.parquet   one row per play, with ESPN win probability

Conventions (identical to nba_vol.py):
    everything is from the HOME team's point of view
    mu    = expected home margin (> 0 means home favored)
    lead  = home score - away score
    t     = elapsed fraction of regulation (NaN in overtime)

Usage
    python 02_build_tables.py                      # most common sportsbook
    python 02_build_tables.py --provider "ESPN BET"
    python 02_build_tables.py --selftest           # check the parser on a fake game
    python 02_build_tables.py --diagnose           # where do the files keep betting lines?
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from nba_vol import american_to_prob, devig

RAW_DIR = Path("data/raw/summary")
ODDS_DIR = Path("data/raw/odds")      # optional: from 01_pull_data.py --odds
CLEAN_DIR = Path("data/clean")
QUARTER_SEC, REG_SEC = 720, 2880


# ------------------------------------------------------------ helpers ----

def _num(x):
    """Float or NaN. ESPN sends numbers as numbers or strings ('-150', '+130',
    'o220.5', 'EVEN')."""
    if x is None or isinstance(x, bool):
        return np.nan
    if isinstance(x, (int, float)):
        return float(x)
    if not isinstance(x, str):
        return np.nan            # a dict or list is not a number
    s = x.strip()
    if s.upper() in ("EVEN", "EV"):
        return 100.0  # even money
    if s.upper() == "PK":
        return 0.0    # pick'em spread
    m = re.search(r"[-+]?\d+(?:\.\d+)?", s)
    return float(m.group()) if m else np.nan


def _dig(d, *path):
    """Safe nested lookup: _dig(item, "moneyline", "home", "close", "odds")."""
    for p in path:
        if isinstance(d, list):
            d = d[p] if isinstance(p, int) and len(d) > p else None
        elif isinstance(d, dict):
            d = d.get(p)
        else:
            return None
    return d


def _first(*values):
    """First value that is present (not None / empty string)."""
    for v in values:
        if v is not None and v != "" and v != {}:
            return v
    return None


def line_items(summary: dict) -> tuple[str | None, list]:
    """ESPN keeps pregame lines in different places depending on the game and
    season. Return (where_found, items) from the first non-empty location."""
    for key in ("pickcenter", "odds"):
        items = summary.get(key) or []
        if isinstance(items, dict):
            items = [items]
        if items:
            return key, items
    items = _dig(summary, "header", "competitions", 0, "odds") or []
    if isinstance(items, dict):
        items = [items]
    if items:
        return "header.odds", items
    items = summary.get("core_odds") or []
    return ("core_odds", items) if items else (None, [])


def load_summary(path: Path) -> dict:
    """Read one cached summary and attach its odds-endpoint file, if pulled."""
    summary = json.loads(path.read_text())
    odds_path = ODDS_DIR / path.name
    if odds_path.exists():
        summary["core_odds"] = json.loads(odds_path.read_text()).get("items", []) or []
    return summary


def clock_to_seconds(display: str | None) -> float:
    """'11:34' -> 694.0 ; '45.2' -> 45.2 (ESPN shows tenths under a minute)."""
    if not display:
        return np.nan
    m = re.fullmatch(r"\s*(\d+):(\d+(?:\.\d+)?)\s*", str(display))
    if m:
        return int(m.group(1)) * 60 + float(m.group(2))
    try:
        return float(display)
    except ValueError:
        return np.nan


def elapsed_fraction(period: int, clock_s: float) -> float:
    """Elapsed fraction of regulation; NaN for overtime periods (5+)."""
    if period is None or np.isnan(clock_s) or period > 4:
        return np.nan
    return ((period - 1) * QUARTER_SEC + (QUARTER_SEC - clock_s)) / REG_SEC


def home_away_ids(summary: dict) -> tuple[str | None, str | None]:
    comps = (summary.get("header", {}).get("competitions") or [{}])[0].get("competitors", [])
    home = next((c.get("team", {}).get("id") for c in comps if c.get("homeAway") == "home"), None)
    away = next((c.get("team", {}).get("id") for c in comps if c.get("homeAway") == "away"), None)
    return home, away


# ------------------------------------------------------------ parsers ----

def parse_lines(game_id: int, summary: dict) -> list[dict]:
    """One row per sportsbook entry, with mu on the home-margin convention.
    Handles both ESPN layouts: the older one (homeTeamOdds.moneyLine, spread,
    overUnder) and the newer one (moneyline.home.close.odds, pointSpread...,
    total...)."""
    source, items = line_items(summary)
    rows = []
    for item in items:
        if not isinstance(item, dict):
            continue
        h, a = item.get("homeTeamOdds") or {}, item.get("awayTeamOdds") or {}

        def ml(side, team_odds):
            return _num(_first(team_odds.get("moneyLine") if not isinstance(team_odds.get("moneyLine"), dict) else None,
                               _dig(team_odds, "moneyLine", "american"),
                               _dig(team_odds, "close", "moneyLine", "american"),
                               _dig(team_odds, "current", "moneyLine", "american"),
                               _dig(team_odds, "open", "moneyLine", "american"),
                               _dig(item, "moneyline", side, "close", "odds"),
                               _dig(item, "moneyline", side, "current", "odds"),
                               _dig(item, "moneyline", side, "open", "odds")))

        home_ml, away_ml = ml("home", h), ml("away", a)
        spread = _num(_first(item.get("spread") if not isinstance(item.get("spread"), dict) else None,
                             _dig(h, "close", "pointSpread", "american"),
                             _dig(h, "current", "pointSpread", "american"),
                             _dig(item, "pointSpread", "home", "close", "line"),
                             _dig(item, "pointSpread", "home", "current", "line"),
                             _dig(item, "pointSpread", "home", "open", "line")))
        total = _num(_first(item.get("overUnder") if not isinstance(item.get("overUnder"), dict) else None,
                            _dig(item, "close", "total", "american"),
                            _dig(item, "total", "over", "close", "line"),
                            _dig(item, "total", "over", "current", "line"),
                            _dig(item, "total", "over", "open", "line")))
        home_fav = h.get("favorite")
        if home_fav is None and not (np.isnan(home_ml) or np.isnan(away_ml)):
            home_fav = bool(home_ml < away_ml)      # lower American odds = favorite
        # ESPN's `spread` sign is not reliably documented, so rebuild mu from
        # |spread| plus who is favored. CHECK a few games against `details`.
        mu = np.nan if (np.isnan(spread) or home_fav is None) else abs(spread) * (1 if home_fav else -1)
        rows.append({
            "game_id": game_id,
            "source": source,
            "provider_id": (item.get("provider") or {}).get("id"),
            "provider_name": (item.get("provider") or {}).get("name"),
            "provider_priority": (item.get("provider") or {}).get("priority"),
            "details": item.get("details"),
            "spread_raw": spread,
            "total": total,
            "home_ml": home_ml,
            "away_ml": away_ml,
            "home_favorite": home_fav,
            "mu": mu,
        })
    return rows


def parse_plays(game_id: int, summary: dict) -> pd.DataFrame:
    """Plays joined to ESPN win probability by play id."""
    plays = summary.get("plays") or []
    if not plays:
        return pd.DataFrame()
    df = pd.DataFrame({
        "game_id": game_id,
        "play_id": [str(p.get("id")) for p in plays],
        "sequence": [_num(p.get("sequenceNumber")) for p in plays],
        "period": [int((p.get("period") or {}).get("number") or 0) for p in plays],
        "clock": [(p.get("clock") or {}).get("displayValue") for p in plays],
        "home_score": [_num(p.get("homeScore")) for p in plays],
        "away_score": [_num(p.get("awayScore")) for p in plays],
        "type": [(p.get("type") or {}).get("text") for p in plays],
        "team_id": [str((p.get("team") or {}).get("id")) if p.get("team") else None for p in plays],
        "scoring_play": [bool(p.get("scoringPlay")) for p in plays],
        "text": [p.get("text") for p in plays],
        "wallclock": [p.get("wallclock") for p in plays],
    })
    df["clock_s"] = df["clock"].map(clock_to_seconds)
    df["t"] = [elapsed_fraction(p, c) for p, c in zip(df["period"], df["clock_s"])]
    df["lead"] = df["home_score"] - df["away_score"]
    df["is_ot"] = df["period"] > 4
    home_id, _ = home_away_ids(summary)
    # +1 if the play belongs to the home team, -1 if the away team, 0 if neither
    df["team_sign"] = np.where(df["team_id"].isna(), 0,
                               np.where(df["team_id"] == str(home_id), 1, -1))

    wp = pd.DataFrame(summary.get("winprobability") or [])
    if not wp.empty and "playId" in wp:
        wp = wp.rename(columns={"playId": "play_id", "homeWinPercentage": "p_espn",
                                "tiePercentage": "tie_pct"})
        wp["play_id"] = wp["play_id"].astype(str)
        df = df.merge(wp[[c for c in ("play_id", "p_espn", "tie_pct") if c in wp]],
                      on="play_id", how="left")
    else:
        df["p_espn"], df["tie_pct"] = np.nan, np.nan
    return df.sort_values(["sequence", "period"]).reset_index(drop=True)


def header_info(summary: dict) -> dict:
    """Scheduled tip-off (UTC) and team abbreviations from the summary header."""
    comp = (_dig(summary, "header", "competitions") or [{}])[0]
    teams = {c.get("homeAway"): (c.get("team") or {}).get("abbreviation") for c in comp.get("competitors", [])}
    return {"tip_utc": comp.get("date"), "home_abbr_espn": teams.get("home"), "away_abbr_espn": teams.get("away")}


def game_level_from_plays(plays: pd.DataFrame) -> dict:
    """Regulation margin, overtime flag and ESPN's first (pregame) probability."""
    if plays.empty:
        return {"reg_margin": np.nan, "went_ot": np.nan, "p_espn_pregame": np.nan}
    reg = plays[plays["period"].between(1, 4)]
    return {
        "reg_margin": reg["lead"].iloc[-1] if len(reg) else np.nan,
        "went_ot": bool(plays["is_ot"].any()),
        "p_espn_pregame": plays["p_espn"].dropna().iloc[0] if plays["p_espn"].notna().any() else np.nan,
    }


# ------------------------------------------------------------- build -----

def build(provider: str | None) -> None:
    sched = pd.read_parquet(CLEAN_DIR / "schedule.parquet")
    files = sorted(RAW_DIR.glob("*.json"))
    print(f"parsing {len(files)} cached games")

    line_rows, play_frames, game_rows = [], [], []
    for f in files:
        gid = int(f.stem)
        summary = load_summary(f)
        line_rows += parse_lines(gid, summary)
        plays = parse_plays(gid, summary)
        if not plays.empty:
            play_frames.append(plays)
        game_rows.append({"game_id": gid, **header_info(summary), **game_level_from_plays(plays)})

    lines = pd.DataFrame(line_rows)
    lines.to_parquet(CLEAN_DIR / "lines.parquet", index=False)
    book = pd.DataFrame(columns=["game_id"])
    chosen = None
    if lines.empty:
        print("no sportsbook lines in these files - fine for the Kalshi version; "
              "prices come from 04_build_kalshi.py")
    else:
        print("where lines were found:", lines.groupby("source")["game_id"].nunique().to_dict())
        lines["provider_name"] = lines["provider_name"].fillna("unknown provider")
        usable = lines.dropna(subset=["mu", "home_ml", "away_ml"])
        # "... - Live Odds" entries are in-game snapshots, not pregame prices: never use them
        live = usable["provider_name"].str.contains("live", case=False, na=False)
        usable = usable[~live]
        if not usable.empty:
            counts = usable.groupby("provider_name")["game_id"].nunique().sort_values(ascending=False)
            print("games with a usable sportsbook line, by sportsbook:\n" + counts.to_string())
            chosen = provider or counts.index[0]
            print(f"using sportsbook: {chosen!r}")
            book = usable[usable["provider_name"] == chosen].drop_duplicates("game_id")

    games = (sched.merge(pd.DataFrame(game_rows), on="game_id", how="inner")
                  .merge(book, on="game_id", how="left"))
    games["home_won"] = (games["home_score"] > games["away_score"]).astype(int)
    for col in ("mu", "total", "home_ml", "away_ml"):
        if col not in games:
            games[col] = np.nan
    games["p_raw_home"] = american_to_prob(games["home_ml"])
    games["p_raw_away"] = american_to_prob(games["away_ml"])
    games["p_home"], _, games["overround"] = devig(games["p_raw_home"], games["p_raw_away"])
    games.to_parquet(CLEAN_DIR / "games.parquet", index=False)

    plays = pd.concat(play_frames, ignore_index=True)
    plays = plays.merge(games[["game_id", "mu", "total"]], on="game_id", how="left")
    plays.to_parquet(CLEAN_DIR / "plays.parquet", index=False)

    # ---- sanity checks, printed every run ----
    print(f"\n{len(games)} games | {int(games['went_ot'].sum())} overtime games ({games['went_ot'].mean():.1%})")
    print(f"{len(plays)} plays; {plays['p_espn'].notna().mean():.0%} have ESPN win probability; "
          f"{plays['wallclock'].notna().mean():.0%} have a wallclock time")
    print(f"tip-off time known for {games['tip_utc'].notna().mean():.0%} of games")
    g = games.dropna(subset=["mu", "p_home"])
    if len(g):
        disagree = ((g["mu"] > 0) != (g["p_home"] > 0.5)) & (g["mu"].abs() > 0)
        print(f"[sportsbook] {chosen}: {len(g)} games with a line | favorite disagreements: {int(disagree.sum())} "
              f"| median overround {g['overround'].median():.3f}")


# ----------------------------------------------------------- diagnose ----

def diagnose(n_files: int = 50) -> None:
    """Report where (if anywhere) the cached files keep their betting lines."""
    files = sorted(RAW_DIR.glob("*.json"))
    if not files:
        raise SystemExit(f"no files in {RAW_DIR} - run 01_pull_data.py --seasons ... first")
    sample = files[:: max(1, len(files) // n_files)][:n_files]
    found, example, key_paths = {}, None, {}

    def walk(obj, path):
        if isinstance(obj, dict):
            for k, v in obj.items():
                p = f"{path}.{k}" if path else k
                if re.search(r"odds|spread|moneyline|overunder|pickcenter", k, re.I) and v not in (None, [], {}, ""):
                    key_paths[p] = key_paths.get(p, 0) + 1
                walk(v, p)
        elif isinstance(obj, list):
            for v in obj[:3]:
                walk(v, path + "[]")

    n_odds = len(list(ODDS_DIR.glob("*.json"))) if ODDS_DIR.exists() else 0
    print(f"odds-endpoint files found: {n_odds}")
    for f in sample:
        summary = load_summary(f)
        src, items = line_items(summary)
        found[src] = found.get(src, 0) + 1
        if items and example is None:
            example = (f.name, src, items[0])
        walk(summary, "")

    print(f"checked {len(sample)} of {len(files)} cached games")
    for src, n in sorted(found.items(), key=lambda kv: -kv[1]):
        print(f"  lines found in {src or 'NOWHERE'}: {n} games")
    print("\nfields that look like betting data (path: games containing it):")
    for p, n in sorted(key_paths.items(), key=lambda kv: -kv[1])[:20]:
        print(f"  {p}: {n}")
    if example:
        name, src, item = example
        print(f"\nexample entry from {name} ({src}):")
        print(json.dumps(item, indent=1)[:3000])
        rows = parse_lines(0, {src: [item]} if src != "header.odds"
                           else {"header": {"competitions": [{"odds": [item]}]}})
        if not rows:
            rows = [{k: None for k in ("spread_raw", "total", "home_ml", "away_ml", "home_favorite", "mu")}]
        print("\nparsed as:", {k: rows[0][k] for k in ("spread_raw", "total", "home_ml", "away_ml", "home_favorite", "mu")})
    else:
        print("\nNo betting lines in the sampled files. Next: python 01_pull_data.py --test-odds <a game id>")


# ---------------------------------------------------------- self-test ----

def _fake_summary() -> dict:
    """A tiny made-up game in ESPN's raw layout: home favored by 5.5."""
    plays, wp, seq = [], [], 0
    script = [(1, "12:00", 0, 0), (1, "6:00", 8, 4), (2, "0.0", 50, 46),
              (3, "3:10", 70, 72), (4, "45.2", 101, 99), (4, "0.0", 104, 104),
              (5, "2:00", 110, 106), (5, "0.0", 115, 110)]
    for period, clock, hs, as_ in script:
        seq += 1
        plays.append({"id": f"9{seq}", "sequenceNumber": str(seq), "period": {"number": period},
                      "clock": {"displayValue": clock}, "homeScore": hs, "awayScore": as_,
                      "type": {"text": "Jump Shot"}, "scoringPlay": True, "text": f"play {seq}",
                      "team": {"id": "2" if seq % 2 else "5"}})
        wp.append({"playId": f"9{seq}", "homeWinPercentage": 0.69, "tiePercentage": 0.0})
    return {
        "header": {"competitions": [{"competitors": [
            {"homeAway": "home", "team": {"id": "2"}}, {"homeAway": "away", "team": {"id": "5"}}]}]},
        "pickcenter": [{"provider": {"id": "58", "name": "ESPN BET", "priority": 1},
                        "details": "BOS -5.5", "spread": -5.5, "overUnder": 221.5,
                        "homeTeamOdds": {"favorite": True, "moneyLine": -230},
                        "awayTeamOdds": {"favorite": False, "moneyLine": 190}}],
        "winprobability": wp, "plays": plays,
    }


def _selftest() -> None:
    s = _fake_summary()
    lines = parse_lines(1, s)
    assert lines[0]["mu"] == 5.5, lines[0]
    assert clock_to_seconds("11:34") == 694 and clock_to_seconds("45.2") == 45.2
    assert elapsed_fraction(1, 720) == 0 and elapsed_fraction(4, 0) == 1
    assert abs(elapsed_fraction(3, 360) - 0.625) < 1e-12
    plays = parse_plays(1, s)
    g = game_level_from_plays(plays)
    assert g["reg_margin"] == 0 and g["went_ot"] is True, g     # tied after Q4, won in OT
    assert plays["t"].isna().sum() == 2                        # the two OT plays
    assert plays["p_espn"].notna().all()
    assert set(plays["team_sign"]) == {1, -1}
    # newer ESPN layout, stored under "odds" instead of "pickcenter"
    new = {"odds": [{"provider": {"id": "58", "name": "ESPN BET"}, "details": "BOS -5.5",
                     "homeTeamOdds": {"favorite": True}, "awayTeamOdds": {"favorite": False},
                     "moneyline": {"home": {"close": {"odds": "-230"}, "open": {"odds": "-210"}},
                                   "away": {"close": {"odds": "+190"}}},
                     "pointSpread": {"home": {"close": {"line": "-5.5"}}},
                     "total": {"over": {"close": {"line": "o221.5"}}}}]}
    r = parse_lines(2, new)[0]
    assert (r["source"], r["home_ml"], r["away_ml"], r["mu"], r["total"]) == ("odds", -230, 190, 5.5, 221.5), r
    # lines only in the header, no favorite flag (inferred from moneylines)
    hdr = {"header": {"competitions": [{"odds": [{"spread": 4.0, "overUnder": 230,
           "homeTeamOdds": {"moneyLine": 160}, "awayTeamOdds": {"moneyLine": -190}}]}]}}
    r = parse_lines(3, hdr)[0]
    assert r["source"] == "header.odds" and r["mu"] == -4.0, r
    # ESPN core-API odds layout (from 01_pull_data.py --odds)
    core = {"core_odds": [{"provider": {"id": "58", "name": "ESPN BET"}, "details": "BOS -5.5",
            "overUnder": 221.5, "spread": -5.5,
            "homeTeamOdds": {"favorite": True, "moneyLine": -230,
                             "close": {"moneyLine": {"american": "-230"}, "pointSpread": {"american": "-5.5"}}},
            "awayTeamOdds": {"favorite": False, "moneyLine": 190}}]}
    r = parse_lines(4, core)[0]
    assert (r["source"], r["home_ml"], r["away_ml"], r["mu"]) == ("core_odds", -230, 190, 5.5), r
    core2 = {"core_odds": [{"homeTeamOdds": {"close": {"moneyLine": {"american": "+120"},
                                                       "pointSpread": {"american": "+2.5"}}},
                            "awayTeamOdds": {"close": {"moneyLine": {"american": "-140"}}}}]}
    r = parse_lines(5, core2)[0]
    assert (r["home_ml"], r["away_ml"], r["mu"]) == (120, -140, -2.5), r
    assert _num({"american": "-110"}) != _num({"american": "-110"})   # dicts are NaN
    assert _num("EVEN") == 100 and _num("PK") == 0 and _num("+130") == 130
    ph, pa, over = devig(american_to_prob(-230), american_to_prob(190))
    print("selftest passed:", {"mu": lines[0]["mu"], "reg_margin": g["reg_margin"],
                               "p_home": round(float(ph), 3), "overround": round(float(over), 3)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provider", help="sportsbook name exactly as printed (default: most common)")
    ap.add_argument("--selftest", action="store_true", help="test the parser on a fake game and exit")
    ap.add_argument("--diagnose", action="store_true", help="show where the cached files keep betting lines")
    args = ap.parse_args()
    if args.selftest:
        _selftest()
    elif args.diagnose:
        diagnose()
    else:
        build(args.provider)
