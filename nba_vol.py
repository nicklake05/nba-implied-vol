"""
nba_vol.py - core math for the NBA implied-volatility project.

Model (Stern 1994; Polson & Stern 2015):
    X(t) = home score - away score, t in [0, 1] = fraction of regulation elapsed
    X(t) ~ mu * t + sigma * B(t)          (Brownian motion with drift)

    mu    = market-expected home margin over the full game  (= -home_spread)
    sigma = volatility of the final margin, in points

Sign conventions used everywhere in this file:
    * lead  > 0  means the HOME team is ahead
    * mu    > 0  means the HOME team is favored
    * p          = probability the HOME team wins
    * t          = elapsed fraction of regulation (0 = tip-off, 1 = end of Q4)

Run `python nba_vol.py` to execute the self-test on simulated games.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

REGULATION_SECONDS = 48 * 60  # 2880


# ---------------------------------------------------------------- odds ----

def american_to_prob(moneyline):
    """Raw (vig-included) implied probability from American odds.
    -150 -> 150/250 = 0.600 ; +130 -> 100/230 = 0.435
    """
    ml = np.asarray(moneyline, dtype=float)
    return np.where(ml < 0, -ml / (-ml + 100.0), 100.0 / (ml + 100.0))


def devig(p_home_raw, p_away_raw):
    """Remove the bookmaker margin by proportional normalization.
    Returns (p_home, p_away, overround). Overround > 1 is the vig.
    """
    p_home_raw = np.asarray(p_home_raw, dtype=float)
    p_away_raw = np.asarray(p_away_raw, dtype=float)
    total = p_home_raw + p_away_raw
    return p_home_raw / total, p_away_raw / total, total


# ------------------------------------------------------- the pricer ------

def win_prob(lead, t, mu, sigma):
    """P(home wins | current lead, elapsed fraction t), regulation only.
    Equivalent to the price of a digital option on the final margin.
    """
    lead, t = np.asarray(lead, float), np.asarray(t, float)
    tau = np.clip(1.0 - t, 1e-9, None)              # time remaining
    return norm.cdf((lead + mu * tau) / (sigma * np.sqrt(tau)))


def implied_sigma_pregame(mu, p_home, min_abs_mu=2.0, p_band=(0.02, 0.98)):
    """Invert p = Phi(mu / sigma)  ->  sigma = mu / Phi^{-1}(p).

    Near a pick'em (mu ~ 0, p ~ 0.5) this is 0/0 and explodes, so those
    games are returned as NaN. Also NaN when signs disagree (spread says
    home favored but moneyline says home underdog): the market quotes are
    inconsistent with the model, which is worth counting separately.
    """
    mu = np.asarray(mu, float)
    p = np.asarray(p_home, float)
    z = norm.ppf(np.clip(p, 1e-9, 1 - 1e-9))
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma = mu / z
    bad = (np.abs(mu) < min_abs_mu) | (p < p_band[0]) | (p > p_band[1]) | (sigma <= 0)
    return np.where(bad, np.nan, sigma)


def implied_sigma_ingame(lead, t, mu, p_home, min_abs_z=0.15, max_t=0.98):
    """Invert win_prob() for sigma given a quoted in-game probability.

        sigma = (lead + mu * tau) / (sqrt(tau) * Phi^{-1}(p))

    Unstable when p ~ 0.5 (z ~ 0) or very late in the game (tau ~ 0), so
    those points are NaN. Negative solutions (sign mismatch) are NaN too.
    """
    lead, t, p = (np.asarray(a, float) for a in (lead, t, p_home))
    tau = np.clip(1.0 - t, 1e-9, None)
    z = norm.ppf(np.clip(p, 1e-9, 1 - 1e-9))
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma = (lead + mu * tau) / (np.sqrt(tau) * z)
    bad = (np.abs(z) < min_abs_z) | (t > max_t) | (sigma <= 0)
    return np.where(bad, np.nan, sigma)


# ------------------------------------------------------ realized vol ----

def realized_sigma_from_path(t, margin):
    """Realized full-game vol from one game's score path.

    Under the model, Var(dX) = sigma^2 * dt, so
        sigma_hat^2 = sum (dX - mu_hat*dt)^2 / sum dt
    t must be sorted elapsed fractions, margin = home - away at each t.
    Drift is removed with the path's own average slope.
    """
    t, x = np.asarray(t, float), np.asarray(margin, float)
    dt, dx = np.diff(t), np.diff(x)
    keep = dt > 0
    dt, dx = dt[keep], dx[keep]
    mu_hat = dx.sum() / dt.sum()
    return np.sqrt(((dx - mu_hat * dt) ** 2).sum() / dt.sum())


def realized_sigma_cross_section(final_margin, mu):
    """Std of (final margin - market expected margin) across many games.
    This is the 'realized vol' to compare with the average implied vol.
    """
    resid = np.asarray(final_margin, float) - np.asarray(mu, float)
    return resid.std(ddof=1)


def brier_score(p, outcome):
    """Mean squared error of probability forecasts (lower is better)."""
    p, y = np.asarray(p, float), np.asarray(outcome, float)
    return np.mean((p - y) ** 2)


# ------------------------------------------------------------ self-test ---

def _self_test(seed=0, n_games=4000, true_sigma=12.0, n_steps=200):
    rng = np.random.default_rng(seed)
    mu = rng.normal(0, 6, n_games)              # home expected margins

    # 1) Pregame inversion recovers sigma exactly from model-consistent prices
    p = norm.cdf(mu / true_sigma)
    s = implied_sigma_pregame(mu, p)
    print(f"pregame implied sigma   median {np.nanmedian(s):6.2f}  (true {true_sigma})"
          f"   dropped near pick'em: {np.isnan(s).mean():.0%}")

    # 2) Simulate score paths; check realized estimators
    t = np.linspace(0, 1, n_steps + 1)
    dt = np.diff(t)
    shocks = rng.normal(0, 1, (n_games, n_steps)) * true_sigma * np.sqrt(dt)
    paths = np.concatenate([np.zeros((n_games, 1)),
                            np.cumsum(mu[:, None] * dt + shocks, axis=1)], axis=1)
    per_game = np.array([realized_sigma_from_path(t, x) for x in paths[:200]])
    print(f"path realized sigma     mean   {per_game.mean():6.2f}")
    print(f"cross-section realized  std    {realized_sigma_cross_section(paths[:, -1], mu):6.2f}")

    # 3) In-game: model-priced probabilities invert back to sigma
    i, k = 7, n_steps // 2                      # one game at halftime
    p_half = win_prob(paths[i, k], t[k], mu[i], true_sigma)
    s_half = implied_sigma_ingame(paths[i, k], t[k], mu[i], p_half)
    print(f"halftime: lead {paths[i, k]:+.1f}, p_home {p_half:.3f}, implied sigma {float(s_half):.2f}")

    # 4) Calibration: model win prob at halftime vs simulated outcomes
    p_all = win_prob(paths[:, k], t[k], mu, true_sigma)
    won = (paths[:, -1] > 0).astype(float)
    print(f"halftime Brier score    {brier_score(p_all, won):.4f}"
          f"  (avg p {p_all.mean():.3f} vs win rate {won.mean():.3f})")

    # 5) Odds helpers
    ph, pa, over = devig(american_to_prob(-150), american_to_prob(+130))
    print(f"devig -150/+130 -> p_home {float(ph):.3f}, p_away {float(pa):.3f}, overround {float(over):.3f}")


if __name__ == "__main__":
    _self_test()
