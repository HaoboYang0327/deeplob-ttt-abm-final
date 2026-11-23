# Four Test Datasets: Generation Mechanism, Stylized-Facts Criteria, and Shift-Strength Features

## Scope
- The four datasets in this run are `test_r0`, `test_r1`, `test_r2`, and `test_r3`.
- Each split contains 80 chained episodes, and `episode_(k+1).initial_mid = episode_k.final_valid_mid`.
- Each episode runs the same double-auction LOB simulator, saves every order-book event, and stores a 10-level snapshot after every event.

## Common Generation Logic
- The book is initialized with 100 unit limit orders around the current fundamental price, using `init_book_sigma = 4.0`.
- The exogenous fundamental path inside each episode is piecewise constant: first quarter `1.0 * initial_mid`, second quarter `0.7 * initial_mid`, third quarter `1.0 * initial_mid`, and last quarter `0.7 * initial_mid`.
- All agents act on exponential clocks, so larger rate parameters mean more frequent actions.

| Agent family | Parameter tuple | Mechanism |
| --- | --- | --- |
| `NoiseTrader` | `(limit_rate, market_rate, cancel_rate, sigma, size, size_sigma)` | Sends random limit orders, random market orders, and random cancellations. Limit prices are centered around a convex combination of the live mid and the exogenous fundamental. |
| `MarketMaker` | `(rate, K, q, size)` | Periodically cancels its old ladder and reposts `K+1` bid levels and `K+1` ask levels, spaced by `q`, around the current best quotes. |
| `MarketTaker` | `(rate, exit_time, time_sigma, size, chunk, chunk_sigma)` | Repeatedly launches a large meta-order, chooses a random side, and executes it as a sequence of smaller market-order chunks. |
| `Chartist` | `(limit_rate, market_rate, coeff, sigma, horizon, size, size_sigma)` | Uses the trend signal `current_mid - past_mid(horizon)`. Positive `coeff` is trend-following; negative `coeff` is contrarian. |
| `Fundamentalist` | `(limit_rate, market_rate, coeff, sigma, horizon, size, size_sigma)` | Uses the value signal `fundamental_price - current_mid`. Positive `coeff` pushes trading toward the exogenous fundamental. |

## Split-by-Split Generation Mechanism
| Split | Agent mix | Noise anchor | Main change relative to `test_r0` | Expected microstructure effect |
| --- | --- | ---: | --- | --- |
| `test_r0` | `NoiseTrader(1)` + `MarketTaker(1..3)` + `MarketMaker(1..3)` | `0.0` | Baseline for the four-test run. Noise limit orders are centered entirely on the current mid. | Mostly endogenous LOB dynamics driven by random liquidity provision, random liquidity taking, and market-making ladders. |
| `test_r1` | `test_r0` core + `Chartist(1..4)=60` each, no fundamentalists, market-makers reduced to 12 each | `0.2` | Adds both positive- and negative-coefficient chartists, changes market-maker ladder parameters, and pulls noise-trader limit prices 20% toward fundamentals. | A sparser book with stronger directional/trend pressure, but still no direct value-trading agents. |
| `test_r2` | `test_r0` core + strong chartists (`280,280,60,60`) + `Fundamentalist(1..4)=40` each | `0.05` | Strongest intervention: many chartists, added value traders, different noise profile, and different market-maker overrides. | Strong directional pressure, stronger queue imbalance, and the largest overall feature shift vs `test_r0`. |
| `test_r3` | `test_r0` core + `Chartist(1..4)=100` each + `Fundamentalist(1..4)=90` each | `0.2` | More balanced than `test_r2`: fewer chartists than `test_r2`, more fundamentalists, and stronger noise anchoring to fundamentals. | Mixed trend and value pressure, with less chartist dominance than `test_r2`. |

## Important Nuances
- In the actual four-test generator, `test_r0` uses 20 agents for each market-maker subtype. The smaller `r0_counts` in the code are for `Train_r0` and `Val_r0`, not for this four-split test run.
- `Chartist(1)` and `Chartist(2)` have positive coefficients, so they chase trends; `Chartist(3)` and `Chartist(4)` have negative coefficients, so they act as contrarian chartists.
- For chartists and fundamentalists, market orders are only sent when the predicted move is large enough to justify crossing the spread; otherwise they place a limit order near their expected price.
- Noise anchoring changes whether random limit orders reinforce the current book (`anchor = 0`) or partially pull liquidity toward the exogenous fundamental (`anchor > 0`).

## Stylized-Facts Test: What Is Measured
- Stylized facts are evaluated only on structurally valid LOB rows.
- The return series is event-time log returns from valid positive mids.
- Keep only finite `mid_price > 0`.
- Compute consecutive returns on that filtered series.
- Use `r_t = log(m_t) - log(m_{t-1})`.


| Metric | Code-level criterion | Principle | Why it is used |
| --- | --- | --- | --- |
| `n_returns` and `std_return` | `n_returns >= 100` and `std_return > 0` | Rejects trivial or degenerate series. | A stylized-facts test is not meaningful if the return series is too short or has zero volatility. |
| `mean_return / std_return` | `abs(mean_return) / std_return <= 0.1` | Checks that drift is small relative to noise. | High-frequency returns are expected to be close to zero mean. |
| `excess_kurtosis` | `excess_kurtosis > 0` | Measures tail heaviness relative to a Gaussian benchmark. | Financial returns are usually leptokurtic, so positive excess kurtosis is a basic heavy-tail check. |
| `raw_acf_maxabs_1_10` | `max_{lag=1..10} abs(ACF(r) <= 0.1)` | Tests that raw returns have weak linear autocorrelation. | A standard stylized fact is that short-horizon returns are nearly serially uncorrelated. |
| `abs_acf_lag1` and `abs_acf_mean_1_10` | `ACF(abs(r), 1) > 0` and `mean_{lag=1..10} ACF(abs(r)> 0.05` | Tests volatility clustering. | Even if raw returns are weakly correlated, return magnitudes should remain persistent. |

## Stylized-Facts Test: What Counts as Pass or Fail
- `stylized_facts_passed` is `true` only if all five gates above pass.
- `fail_raw_corr` only tracks the raw-return autocorrelation gate.
- `fail_abs_corr` only tracks the absolute-return autocorrelation gate.
- So an episode can fail `stylized_facts_passed` even when both diagnostic flags are `false`.

## What "Shift Strength vs test_r0" Actually Measures
- Shift strength is computed at the split level, not the episode level.
- All `lob.parquet` files in a split are concatenated first, then one pooled marginal distribution is built per feature.
- The six compared features are:

| Feature | Definition | What it captures |
| --- | --- | --- |
| `spread` | `best_ask - best_bid` | Instantaneous trading cost and quote tightness. |
| `top_depth` | `ask_1_size + bid_1_size` | Liquidity available at the best quotes. |
| `depth_10` | `sum_{l=1}^{10}(ask_l_size + bid_l_size)` | Total visible depth across 10 levels. |
| `imbalance_10` | `(sum bid sizes - sum ask sizes) / depth_10` | One-sided pressure and queue imbalance. |
| `abs_mid_return` | `abs(diff(log(valid mids)))` | Volatility magnitude. |
| `zero_return` | `1{diff(log(valid mids)) == 0}` | Price stickiness and how often the mid does not move. |

## Shift Metrics and Why Three Distances Are Used
- `KL` and `JS` are computed on shared histogram bins built from pooled quantiles of baseline and target samples.
- `KS` is computed directly on the raw samples.
- For binary features such as `zero_return`, the code uses fixed bins for `0` and `1`.

| Distance | How it is computed in code | Why it is useful |
| --- | --- | --- |
| `KL` | Histogram-based `KL(test_r0 || target)` with epsilon smoothing | Sensitive to relative probability-mass changes, especially when the target puts weight in regions that are rare in the baseline. |
| `JS` | Squared Jensen-Shannon distance on the same shared bins | Symmetric, bounded, and more stable than KL, so it is a good headline measure of overall shift strength. |
| `KS` | Two-sample Kolmogorov-Smirnov statistic on raw samples | Bin-free measure of the maximum CDF gap, useful as a nonparametric complement to KL and JS. |

## Exactly What the Reported Shift Numbers Mean
- `Mean KL`, `Mean JS`, and `Mean KS` are simple averages over the six feature-wise distances.
- `Strongest Feature by JS` is the single feature with the largest JS divergence against `test_r0`.
- In this implementation, `abs_mid_return` and `zero_return` are computed after concatenating all episodes in a split, so the return series is split-wide rather than episode-by-episode.
- Shift strength does not reapply the stylized-facts filter; it works directly on the stored split LOB data. In this run that is effectively fine because structural validation failures are zero.
