# Shifted Dataset Summary

Generated from the latest full run with:

```powershell
julia --project=. experiments\generate_shifted_dataset.jl --dataset tests --episodes 80
```

This run contains 4 splits and 80 chained episodes per split:

- `test_r0`
- `test_r1`
- `test_r2`
- `test_r3`

Each split stores `episode_000` to `episode_079`, with:

- `order_messages.parquet`
- `lob.parquet`
- `episode_meta.parquet`
- split-level `manifest.parquet`

Global reports are stored at:

- `results/validation_failure_report.parquet`
- `results/stylized_facts_report.parquet`

## Validation Summary

- Structural validation failures: `0`
- All 4 generated test splits passed row-level LOB structural checks for all 80 episodes.
- Episode chaining was preserved within each split: `episode_(k+1).initial_mid == episode_k.final_valid_mid`.

## Dataset Size

Row counts aggregated over all 80 episodes in each split:

| Split | Episodes | `order_messages` Rows | `lob` Rows | `episode_meta` Rows | `manifest` Rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| `test_r0` | 80 | 299,607 | 299,607 | 80 | 80 |
| `test_r1` | 80 | 276,167 | 276,167 | 80 | 80 |
| `test_r2` | 80 | 748,736 | 748,736 | 80 | 80 |
| `test_r3` | 80 | 573,451 | 573,451 | 80 | 80 |

Totals across all generated test splits:

- Total `order_messages` rows: `1,897,961`
- Total `lob` rows: `1,897,961`
- Total `episode_meta` rows: `320`
- Total `manifest` rows: `320`

## Stylized Facts Summary

Return-based stylized facts were evaluated on event-time log returns from valid snapshot mids.

| Split | Passed Episodes | Total Episodes | Mean `n_returns` | Mean `std_return` | Mean `raw_acf_maxabs_1_10` | Mean `abs_acf_mean_1_10`
| --- | ---: | ---: | ---: | ---: | ---: | ---: 
| `test_r0` | 80 | 80 | 3744.1 | 0.000286 | 0.098107 | 0.096169 
| `test_r1` | 80 | 80 | 3451.1 | 0.000734 | 0.084718 | 0.163503 
| `test_r2` | 80 | 80 | 3391.2 | 0.068150 | 0.062348 | 0.068891 
| `test_r3` | 80 | 80 | 7166.5 | 0.030408 | 0.088860 | 0.144743 




## Shift Strength vs `test_r0`

Shift strength was computed on pooled marginal distributions of six snapshot/return features: `spread`, `top_depth`, `depth_10`, `imbalance_10`, `abs_mid_return`, and `zero_return`.

- `KL` and `JS` use pooled quantile bins with shared edges.
- `KS` is the two-sample Kolmogorov-Smirnov statistic on raw samples.

| Split | Mean KL | Mean JS | Mean KS | Strongest Feature by JS | Strongest JS |
| --- | ---: | ---: | ---: | --- | ---: |
| `test_r1` | 2.851738 | 0.133814 | 0.258134 | `depth_10` | 0.323480 |
| `test_r2` | 1.311183 | 0.317523 | 0.379629 | `imbalance_10` | 0.688187 |
| `test_r3` | 0.805743 | 0.303214 | 0.402607 | `imbalance_10` | 0.574202 |

## Generation Mechanisms

### Shared `r0` base

Counts:

- `MarketMaker(1..3) = 20` each
- `MarketTaker(1) = 10`
- `MarketTaker(2) = 10`
- `MarketTaker(3) = 10`
- `NoiseTrader(1) = 1060`

Common tuned market taker parameters:

- `MarketTaker(1) = (8e5, 15000, 3e3, 12, 3, 0.6)`
- `MarketTaker(2) = (1.2e6, 12000, 2.5e3, 20, 4, 0.8)`
- `MarketTaker(3) = (6e5, 18000, 3.5e3, 8, 2, 0.5)`

Noise-trader limit pricing:

- `test_r0`: `1.0 * current_mid + 0.0 * fundamental_price`
- `test_r2`: `0.95 * current_mid + 0.05 * fundamental_price`
- `test_r3`: `0.9 * current_mid + 0.1 * fundamental_price`
- `test_r1`: `0.8 * current_mid + 0.2 * fundamental_price`
- Without a valid book mid: fall back to `fundamental_price`

### Split-specific noise / mechanism

- `test_r0`
  - Mechanism: former `test_r1` baseline
  - Noise profile: `(8e5, 1.8e6, 6e6, 0.7, 4, 1.0)`

- `test_r1`
  - Mechanism: sparse-book regime + boosted `MarketMaker` + `Chartist(1..4)`
  - Market-maker counts: `MarketMaker(1..3) = 12` each
  - Market-maker overrides:
    - `MarketMaker(1) = (4.0e5, 5, 0.6, 5)`
    - `MarketMaker(2) = (2.0e6, 8, 0.8, 5)`
    - `MarketMaker(3) = (1.3e6, 10, 0.7, 5)`
  - Counts added: `Chartist(1..4) = 60` each, `Fundamentalist(1..4) = 0` each
  - Tuned chartist parameters:
    - `Chartist(1) = (1.8e5, 3.0e5, 0.24, 0.05, 3200, 2, 0.7)`
    - `Chartist(2) = (2.4e5, 3.8e5, 0.14, 0.045, 5400, 2, 0.6)`
    - `Chartist(3) = (1.8e5, 3.0e5, -0.24, 0.05, 3200, 2, 0.7)`
    - `Chartist(4) = (2.4e5, 3.8e5, -0.14, 0.045, 5400, 2, 0.6)`

- `test_r2`
  - Mechanism: `test_r0 + Chartist(1..4) + Fundamentalist(1..4)`
  - Noise profile: `(1.1e6, 1.2e6, 6.5e6, 0.9, 4, 1.1)`
  - Market-maker overrides:
    - `MarketMaker(1) = (4e5, 3, 0.8, 3)`
    - `MarketMaker(2) = (2e6, 5, 1.2, 3)`
    - `MarketMaker(3) = (1.2e6, 7, 1.0, 3)`
  - Counts added: `Chartist(1) = 280`, `Chartist(2) = 280`, `Chartist(3) = 60`, `Chartist(4) = 60`, `Fundamentalist(1..4) = 40` each
  - Tuned chartist parameters:
    - `Chartist(1) = (7e4, 1.2e5, 0.95, 0.12, 900, 6, 1.4)`
    - `Chartist(2) = (1.0e5, 1.6e5, 0.55, 0.10, 1800, 5, 1.2)`
    - `Chartist(3) = (1.4e5, 2.0e5, -0.25, 0.08, 1200, 3, 1.0)`
    - `Chartist(4) = (1.8e5, 2.8e5, -0.15, 0.07, 2500, 2, 0.8)`
  - Tuned fundamentalist parameters:
    - `Fundamentalist(1) = (1.5e5, 2.5e5, 0.35, 0.06, 4000, 3, 0.9)`
    - `Fundamentalist(2) = (2.0e5, 3.2e5, 0.25, 0.05, 6500, 2, 0.8)`
    - `Fundamentalist(3) = (2.6e5, 4.2e5, 0.18, 0.04, 9000, 2, 0.7)`
    - `Fundamentalist(4) = (1.8e5, 3.0e5, 0.28, 0.05, 5000, 3, 0.8)`

- `test_r3`
  - Mechanism: `test_r0 + Chartist(1..4) + Fundamentalist(1..4)`
  - Noise profile: `(8.5e5, 1.7e6, 6.0e6, 0.85, 4, 1.0)`
  - Market-maker overrides:
    - `MarketMaker(1) = (4.0e5, 5, 0.6, 5)`
    - `MarketMaker(2) = (2.0e6, 8, 0.8, 5)`
    - `MarketMaker(3) = (1.3e6, 10, 0.7, 5)`
  - Counts added: `Chartist(1..4) = 100` each, `Fundamentalist(1..4) = 90` each
  - Tuned chartist parameters:
    - `Chartist(1) = (1.8e5, 3.0e5, 0.24, 0.05, 3200, 2, 0.7)`
    - `Chartist(2) = (2.4e5, 3.8e5, 0.14, 0.045, 5400, 2, 0.6)`
    - `Chartist(3) = (1.8e5, 3.0e5, -0.24, 0.05, 3200, 2, 0.7)`
    - `Chartist(4) = (2.4e5, 3.8e5, -0.14, 0.045, 5400, 2, 0.6)`
  - Tuned fundamentalist parameters:
    - `Fundamentalist(1) = (1.2e5, 1.8e5, 0.55, 0.08, 4500, 4, 1.0)`
    - `Fundamentalist(2) = (1.6e5, 2.3e5, 0.38, 0.07, 6500, 4, 0.9)`
    - `Fundamentalist(3) = (2.0e5, 2.9e5, 0.25, 0.06, 9000, 3, 0.8)`
    - `Fundamentalist(4) = (1.3e5, 2.0e5, 0.45, 0.08, 5000, 4, 1.0)`

## Sample Data

The following 10-row samples were drawn from each split's combined `order_messages.parquet` and `lob.parquet` rows using a fixed random seed.

For readability, the LOB samples show the top 2 levels per side together with the best bid/ask and mid price.

### Sample: `test_r0 / sampled order_messages rows (10)`

```text
 episode_id   time  type  order_id  size  price  direction  agent_id  cross_order  cross_agent
episode_010 170815     3      1101     5 101.16         -1        10           -1           -1
episode_015      1     1      1050     5 102.56          1        57           -1           -1
episode_021      1     1      1220     5 102.78          1        22           -1           -1
episode_024    745     0      1424     3    NaN         -1       913           -1           -1
episode_035 221270     4       789     2  99.60         -1        58         2079          596
episode_036      1     1      1407     5  98.29         -1        29           -1           -1
episode_038      1     1      1223     5  97.38         -1        22           -1           -1
episode_044  56625     1      1607     5 100.49          1        48           -1           -1
episode_053 102250     1      1776     5  99.42         -1         3           -1           -1
episode_061 271621     1      2284     3 100.14         -1        93           -1           -1
```

### Sample: `test_r0 / sampled lob rows (10, top-2 levels shown)`

```text
 episode_id  snapshot_index  snapshot_time  best_bid  best_ask  mid_price  ask_1_price  ask_1_size  bid_1_price  bid_1_size  ask_2_price  ask_2_size  bid_2_price  bid_2_size
episode_010            2355         170815    101.67    101.71    101.690       101.71         156       101.67           1       101.72           5       101.64           4
episode_015             949              1    101.76    101.81    101.785       101.81         211       101.76         211       101.95           1       101.74           1
episode_021            1119              1    100.26    100.78    100.520       100.78         256       100.26         256       100.80           1       100.16           1
episode_024            1327            745    100.48    100.59    100.535       100.59         298       100.48         297       100.65           1       100.47           1
episode_035            2629         221270     99.60     99.95     99.775        99.95           4        99.60          95       100.01           4        99.58           5
episode_036            1306              1     99.79     99.89     99.840        99.89         301        99.79         301       100.00           1        99.70           1
episode_038            1122              1     99.88     99.99     99.935        99.99         256        99.88         256       100.00           1        99.80           1
episode_044            1719          56625     99.69     99.99     99.840        99.99         171        99.69         173       100.02           5        99.65           4
episode_053            2041         102250     99.67     99.78     99.725        99.78           7        99.67         123        99.85          23        99.66           5
episode_061            3030         271621    100.00    100.09    100.045       100.09           2       100.00          82       100.86          58        99.97           4
```

### Sample: `test_r1 / sampled order_messages rows (10)`

```text
 episode_id   time  type  order_id  size  price  direction  agent_id  cross_order  cross_agent
episode_004 204684     1      1585     4 100.02          1      1183           -1           -1
episode_007  13201     3       488     5 104.70          1        11           -1           -1
episode_013 302713     1      1962     3 103.85          1       582           -1           -1
episode_014  68113     3       453     5  98.45         -1        28           -1           -1
episode_017 304983     4      1975     1 104.82         -1      1216         1997         1338
episode_017 321271     0      2047     3    NaN          1        96           -1           -1
episode_029 126165     0      1201     5    NaN          1      1353           -1           -1
episode_046      1     1       410     5 104.48          1         3           -1           -1
episode_056 335968     1      2182     5  99.89         -1       338           -1           -1
episode_070 334540     0      2005     5    NaN         -1       651           -1           -1
```

### Sample: `test_r1 / sampled lob rows (10, top-2 levels shown)`

```text
 episode_id  snapshot_index  snapshot_time  best_bid  best_ask  mid_price  ask_1_price  ask_1_size  bid_1_price  bid_1_size  ask_2_price  ask_2_size  bid_2_price  bid_2_size
episode_004            2283         204684    100.01    100.02    100.015       100.02           2       100.01           4       100.51           3        99.98           2
episode_007             714          13201    101.92    101.97    101.945       101.97           1       101.92         168       102.30         135       101.85           5
episode_013            2984         302713    103.81    103.85    103.830       103.85           3       103.81           1       103.99           5       103.42           5
episode_014            1184          68113    104.16    104.22    104.190       104.22          23       104.16           2       104.23           3       103.93           2
episode_017            3067         304983    104.82    105.06    104.940       105.06           5       104.82           3       105.26           6       104.80           7
episode_017            3166         321271    104.99    105.08    105.035       105.08           3       104.99           1       105.23           4       104.73           8
episode_029            1539         126165    104.55    104.71    104.630       104.71           3       104.55           1       105.06           3       104.52           4
episode_046             309              1    101.98    102.08    102.030       102.08          96       101.98          96       102.12           1       101.96           1
episode_056            3429         335968    100.63    100.81    100.720       100.81           5       100.63           3       100.87           4       100.52           2
episode_070            3088         334540    101.37    101.58    101.475       101.58           2       101.37           2       101.59          12       101.06           2
```


## Dataset Format

### `order_messages.parquet`

Columns:

- `time`: simulation clock time of the event
- `type`: event type
  - `0 = market order`
  - `1 = limit order`
  - `2 = modification`
  - `3 = cancellation`
  - `4 = execution`
- `order_id`: order identifier
- `size`: submitted event size before matching
- `price`: event price, `NaN` for market orders
- `direction`: `-1 = buy`, `1 = sell`
- `agent_id`: owner of the order
- `cross_order`: counterparty order id for executions, `-1` otherwise
- `cross_agent`: counterparty agent id for executions, `-1` otherwise

### `lob.parquet`

Columns:

- `snapshot_index`
- `snapshot_time`
- `best_bid`
- `best_ask`
- `mid_price`
- `ask_1_price`, `ask_1_size`, `bid_1_price`, `bid_1_size`
- ...
- `ask_10_price`, `ask_10_size`, `bid_10_price`, `bid_10_size`

The stored LOB contains 10 levels per side.

### `episode_meta.parquet`

Columns:

- `split`
- `episode_id`
- `seed`
- `initial_mid`
- `final_valid_mid`
- `mechanism_stack`
- `noise_profile`
- `validation_passed`
- `fail_raw_corr`
- `fail_abs_corr`
- `active_noise_messages`
- `active_market_maker_messages`
- `active_market_taker_messages`
- `active_fundamentalist_messages`
- `active_chartist_messages`
- `stylized_facts_passed`
