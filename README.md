# Implied Volatility of NBA Games on Kalshi

Treating an NBA game like an option: I back out the **implied volatility** of the final score margin from Kalshi's prediction-market prices, then test whether the market prices that uncertainty correctly, both before and during games.

Based on Polson & Stern (2015), *The Implied Volatility of a Sports Game*. Data: the full 2025–26 NBA regular season (1,235 games), with ESPN play-by-play and 1-minute Kalshi prices.

## The idea

The home team's margin over the game is modelled as a Brownian motion with drift:

```
X(t) = μt + σB(t),   t = fraction of regulation elapsed
```

Kalshi lists many contracts on each game, such as "home wins", "home wins by 5.5+" and "home wins by 9.5+". Each one is a **digital option** on the final margin, so a game's contracts form a strip of digitals at different strikes. Fitting μ (the expected margin) and σ (the implied vol) to the whole strip is the same exercise as backing out implied vol from an options chain. Because a margin can be negative, the model is Bachelier (arithmetic Brownian motion), not Black-Scholes. σ is a normal vol, measured in points.

In-game, the same model gives a win probability for any lead and time remaining:

```
P(home wins) = Φ( (lead + μ(1−t)) / (σ√(1−t)) )
```

## Key findings

| Question | Result |
|---|---|
| What vol does the market price? | Median **13.0 points** (middle half 12.7 to 13.5). The fit matches Kalshi's prices to about 1¢ |
| Does it scale with pace? | Barely: slope of log σ on log expected total = **0.09** (95% CI 0.01 to 0.18), against 0.5 for a random walk |
| Is implied vol fair? | For typical games, yes (IQR-based z-scale **0.97**). The excess is in the **tails**: 3σ misses happen in 0.84% of games vs. 0.27% for a normal curve |
| Is the tail mispricing tradeable? | No. At the strikes Kalshi actually lists, prices match payout rates to within about 1¢. The fat tails sit beyond them |
| Are pregame win prices calibrated? | Yes. Every decile is within noise. Brier score: Kalshi **0.195**, ESPN 0.201, naive 0.247 |
| How does the market price in-game risk? | Implied vol rises through the game, from **12.6 at tip-off to 19.0 by minute 42** (competitive states only). ESPN levels off at about 16 to 17 |
| Is the score a random walk? | No: **leads mean-revert**. Slope of the rest-of-game margin on the current lead: −0.25 (end of Q1), −0.18 (halftime), −0.14 (end of Q3) |
| Consequence | When the random-walk model gave the trailing team under 1%, they won **4.7%** of the time (55 of 1,182 games). ESPN priced 5.0% |

## Strategy backtest: the in-game favourite-longshot bias

Buying the **trailing** team at the ask lost 2 to 3¢ per contract in every case I tested: Kalshi overprices comebacks. The mirror trade is to buy the leader late in games:

> When the model gives the trailing team under 0.5%, wait 2 game-minutes, then buy the leader at the ask (100-contract orders, Kalshi fees with per-order rounding) and hold to settlement.

| Bets | Avg price | Leader won | P&L per contract after fees | t-stat |
|---|---|---|---|---|
| 757 | 96.2¢ | 97.6% | **+1.2¢** | about 2.2 |

- **Robustness:** the result barely changes with the waiting time (1 to 5 minutes). It is positive only in near-decided states: weaker at a 1–2% trigger, negative at 5%.
- **Fragility:** 9 more losing bets out of 757 would erase the season's profit.
- **Status:** the trigger was chosen after seeing this season's data, so this is **in-sample**. The rule is frozen, and I'm testing it out of sample on the 2026–27 season.

## Data issues I found and fixed

- **Minute-bar lag.** In an event study, prices appeared to react to timeouts. The cause was timing: timeouts follow a score 57% of the time (vs. 26% for any play), and the next play comes 106s later (vs. 8s), long enough for the 1-minute price bar to catch up. Turnovers, which don't change the score, show no implied-vol spike: a natural placebo.
- **ESPN play ordering.** 0.55% of plays (in 1,052 games) carry sequence numbers out of time order, usually entries logged after reviews. I now sort by game clock instead.
- **Price limits.** Kalshi trades between 1¢ and 99¢, which inflates implied vol late in decided games. I filter to competitive states before drawing conclusions.
- **Thin early-season markets.** 30 game fits (2.4%) failed, almost all in Oct–Nov 2025. They are excluded by a rule set before looking at any results.

## Repository

| File | Purpose |
|---|---|
| `nba_vol.py` | Core model: win probability, pregame and in-game implied vol, Brier score |
| `01_pull_data.py` | Downloads the season schedule and ESPN game summaries (play-by-play, win probability) |
| `02_build_tables.py` | Parses the summaries into game and play tables |
| `03_pull_kalshi.py` | Finds each game's Kalshi markets and downloads 1-minute prices |
| `04_build_kalshi.py` | Builds the contract-ladder, game and in-game price tables |
| `05_analysis.ipynb` | All of the analysis and the backtest |
| `game_charts.py` | Single-game charts for presentations |

## Running it

```
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python 01_pull_data.py --seasons 2026
python 03_pull_kalshi.py
python 02_build_tables.py
python 04_build_kalshi.py
```

Then open `05_analysis.ipynb`. Data isn't included in the repository; the scripts download it from ESPN and Kalshi's public API (no key needed).

## Next steps

- Out-of-sample test of the frozen leader rule on 2026–27
- A mean-reverting in-game model (shrinking the lead by the fitted slopes), scored by log loss against ESPN and Kalshi
- Measure Kalshi's true reaction speed with trade-level data instead of minute bars
