# g-learner-wealth-management

G-Learner for goal-based wealth management, and what it does against simple rules.

An implementation of G-Learner from Dixon & Halperin (2020), "G-Learner and GIRL: Goal Based
Wealth Management with Reinforcement Learning" (arXiv 2002.10990), the model taught in week 4 of
Igor Halperin's course "Reinforcement Learning in Finance" (transcripts in the parent folder).

The agent manages a savings plan: each quarter it decides how much new money to pay in and how
to spread it across cash and risky assets, trading off the money paid in, the distance to a
target path, and trading costs. G-learning (entropy-regularised Q-learning) with a quadratic
reward and a Gaussian prior policy gives an exact solution in one backward pass, with no neural
network: the policy is a Gaussian distribution over trades at every step.

## Files

    glearner.py          the model: reward, backward recursion, Gaussian policy, simulation
    test_glearner.py     6 tests: reward formulas, one-step optimum, noise term, value function
                         against Monte Carlo, policy beats doing nothing and random trades
    reproduce_paper.py   the paper's simulated example (99 stocks + bond, 30 quarters)
    download_universe.py ETF prices for the allocation and goal tests (Yahoo Finance)
    download_sectors.py  SPY and sector ETF prices for the tracking tests (Yahoo Finance)
    etf_goal_test.py     rolling 7.5-year plans on real ETF data, estimates from past data only
    goal_test.py         savings goal: contributions and risk only, against level plans
    tracking_test.py     index tracking with five sector ETFs, against calendar and band rules
    tracking_convex.py   index tracking with proportional costs: band to edge, convex optimisation

Where the paper's formulas are ambiguous (the trading-cost term counted twice, the cash formula,
a sign in the value function), `glearner.py` follows the derivation and says so at the top.

## Getting the data and running

The tests and the paper example need no data. The real-data tests need ETF prices from Yahoo
Finance and the US overnight rate from FRED:

    pip install -r requirements.txt
    python -m pytest -q                         # tests, no data needed
    python reproduce_paper.py                   # simulated, no data needed

    python download_universe.py                 # ETF prices from Yahoo -> data/adjclose.csv
    python download_sectors.py                  # SPY and sector ETFs -> data/sectors_adjclose.csv
    # US overnight rate: open https://fred.stlouisfed.org/series/DFF, choose Max,
    # Download -> CSV, save as data/DFF.csv (FRED blocks most scripted downloads)

    python etf_goal_test.py                     # allocation test
    python goal_test.py                         # savings goal test
    python tracking_test.py                     # index tracking
    python tracking_convex.py                   # index tracking, proportional costs

Downloaded data stays out of git (see `.gitignore`).

## Paper example

With the paper's settings, contributions start small and rise towards the end (about 74 in the
first quarter to about 1,840 near the end; the paper reports 73 to 1,416), and the Sharpe ratio
is higher than for an equal-weight portfolio (1.20 against 0.68), as the paper reports. The
advantage comes from the simulation telling the agent each stock's true expected return (alpha);
removing the agent's partial knowledge of the market's move does not change it (1.42 against 0.81).

## Real data

Six ETFs (SPY, FEZ, EWJ, IEF, TLT, GLD) and cash; 37 overlapping plans starting each quarter from
2010 to 2019; re-solved every quarter with expected returns and risk estimated from past data
only. Comparisons use exactly the money the G-Learner paid in, quarter by quarter.

| | Final value, % of goal | Value per dollar paid in | Sharpe, net of new money |
|---|---|---|---|
| G-Learner, "no view" estimates | 55.3 | 1.23 | 0.83 |
| G-Learner, historical estimates | 55.0 | 1.24 | 0.76 |
| 60/40 SPY/IEF, same money | 60.7 | 1.35 | 1.19 |
| equal weight of the six ETFs, same money | 56.4 | 1.26 | 0.83 |
| 60/40, same total paid in equal amounts | 65.1 | 1.45 | 1.19 |

The G-Learner beats 60/40 with the same money in 3 of 37 plans. Without known expected returns it
barely moves from its starting mix (close to equal weight with about 11% cash), so its result
matches the equal-weight portfolio. Its own decision is when to pay in, and it pays in late:
about 12% of the money in the first two years. Over 2010-2026, when markets rose, paying the same
total in equal amounts did better.

The paper's goal path (growing 50% a year) is not reachable; no plan reaches 90% of it.

A check made after these results, with discounting near the cash rate (0.995 a quarter instead
of 0.95) and a smaller trading penalty (0.01 instead of 0.15): the agent pays in more (about
30,700 instead of 19,100) and gets closer to the goal (84%), but still trails 60/40 with the same
money (91%) and the level plan (104%). See `outputs/sensitivity.json`.

## Conclusion

The method is sound and fast (seconds for 100 assets), and it is a good way to turn a goal,
costs and risk into a contribution and trading plan. Its allocation is only as good as the
expected returns it is given: with estimates from past data it does not beat simple mixes, and
the paper's strong result rests on the simulation handing it the true expected returns.

## Goal test: contributions and risk only (`goal_test.py`)

A second test, fixed before the run, gave the G-Learner only the decisions it is built for:
how much to pay in each quarter and how much to hold in cash instead of a fixed 60/40 fund. The
goal is realistic: the median outcome of a level plan paying $500 a quarter for 7.5 years
(20,210 from 16,000 paid in). The pass rule: at equal money paid in, reach the goal at least
2 percentage points more often than a level plan, for at least 3 of 5 settings of the goal
penalty, over 5,000 simulated scenarios.

| Goal penalty | Paid in | G-Learner reaches goal | Level plan, same money | Shortfall when missed, G-Learner / level |
|---|---|---|---|---|
| 0.0001 | 13,025 | 0.4% | 13.1% | 20.2% / 20.8% |
| 0.0003 | 14,876 | 3.2% | 34.3% | 10.7% / 15.0% |
| 0.001 | 16,152 | 14.9% | 52.0% | 5.3% / 12.1% |
| 0.003 | 16,949 | 34.3% | 62.4% | 2.8% / 10.9% |
| 0.01 | 17,674 | 62.7% | 71.3% | 1.4% / 9.8% |

It fails: at equal money the level plan reaches the goal 9 to 37 points more often. On the 37
historical plans the picture is the same (for example 16% against 81% at the middle setting).

The reason is in the reward. Its goal penalty is quadratic, so finishing above the goal costs as
much as finishing below it. The agent therefore steers towards the goal path and no further:
when it misses, it misses by little (5% against 12% at the middle setting), but it rarely ends
above the goal, and it holds back money that would have put it there. For a saver, ending above
the goal is not a problem, so this objective does not fit goal-based saving. A penalty on
shortfall only would fit, but it would no longer be quadratic, and the closed-form solution
that makes G-learning fast would be lost.

## Index tracking (`tracking_test.py`)

The last test needs no forecast. Track the S&P 500 (SPY) with five sector ETFs (XLK, XLF, XLV,
XLY, XLI) from 2000 to December 2026: each month new target weights (minimum tracking variance
over the past year); each day the G-Learner trades part of the way towards them, weighing
tracking risk against trading cost. Every method pays 3 bp per unit traded. Main measure:
tracking error against the target portfolio, the part that rebalancing controls. The pass rule
was fixed before the real data was seen (two adjustments were made on simulated data only: the
measure, and the range of cost settings): at equal cost, at least 5% lower tracking error than
the best simple rule for most cost settings inside the simple rules' range.

| | Tracking error vs target | Cost a year |
|---|---|---|
| band 0.5% | 0.056% | 3.22 bp |
| band 1% | 0.117% | 2.45 bp |
| G-Learner, omega 0.001 | 0.144% | 2.45 bp |
| band 2% | 0.229% | 1.76 bp |
| G-Learner, omega 0.01 | 0.278% | 1.58 bp |
| monthly | 0.299% | 1.92 bp |
| band 5% | 0.523% | 1.12 bp |
| G-Learner, omega 0.1 | 0.514% | 0.95 bp |
| quarterly | 0.703% | 1.15 bp |

It fails. At equal cost the G-Learner is 22% worse than the band rule at one setting and equal at
the other; its cheaper settings fall below the simple rules' cost range and cannot be compared.
It does beat calendar rebalancing (monthly and quarterly), but rebalancing only when a weight
drifts past a band does as well or better. That fits theory: with costs proportional to the
amount traded, a no-trade band is the right shape, while the G-Learner's quadratic cost makes it
trade a little every day. Against SPY every method is at about 4.7%, set by the four sectors the
basket leaves out.

## Tracking with costs as they are (`tracking_convex.py`)

ETF trading costs are mostly proportional to the amount traded (spread and commission), not
quadratic. Two methods that use that shape were added to the same tracking test, with rules
fixed before the real run (the range of the convex method's setting was moved once, on simulated
data):

  - band to edge: when a weight leaves its band, trade it back only to the edge of the band
  - convex optimisation: each day minimise tracking variance plus k x 3 bp x |trades|, with
    k a trading-aversion factor (as in Boyd et al., solved with cvxpy)

| | Tracking error vs target | Cost a year |
|---|---|---|
| band to edge 0.5% | 0.109% | 2.12 bp |
| band to edge 1% | 0.199% | 1.53 bp |
| band to edge 3% | 0.546% | 0.85 bp |
| convex, k 0.001 | 0.078% | 2.51 bp |
| convex, k 0.003 | 0.218% | 1.63 bp |
| convex, k 0.01 | 0.569% | 0.82 bp |
| band to target 1% (previous best) | 0.117% | 2.45 bp |
| G-Learner, omega 0.01 | 0.278% | 1.58 bp |

Trading only to the band edge is the clear gain: at equal cost its tracking error is 32-36%
below the band that trades back to target, and about 28% below the G-Learner. The convex method
fails its pass rule: against the best simple rule at equal cost it is 25% better at one setting,
10% worse at another and level at the third, and at the cheaper settings it tracks about as well
as the band to edge. As the theory for proportional costs says, a no-trade band that trades only
to its edge is already close to the best one can do; the optimiser finds roughly the same thing.

## Not tested: GIRL (inverse RL)

The same paper also describes GIRL, the inverse direction: instead of computing the best
decisions for given preferences, it estimates the preferences (risk aversion, goal, implied
return views) from a record of decisions someone actually took. It needs no market edge, which
makes it the one part of the method that the tests above do not rule out. It is not tested here
because it needs a real decision history, such as a model portfolio's or an advisor's
rebalancing record over several years; simulated decisions would only recover the parameters
they were made with. A natural use would be checking whether a portfolio's actual trades match
its stated risk profile.

## Overall

Four tests: allocation with estimated returns, a savings goal, index tracking, and index
tracking with proportional costs. The G-Learner is solved exactly and quickly, but its quadratic
reward does not match these problems: it penalises ending above a goal, and it treats trading
costs as quadratic when they are proportional. Simple rules that match those shapes do as well
or better: a level savings plan, and a rebalancing band that trades only to its edge.
