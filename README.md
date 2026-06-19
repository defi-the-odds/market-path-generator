# DefiTheOdds Path Engine SDK

Standalone Python SDK that generates probabilistic future price paths for **BTC-USD** and **ETH-USD** using a bootstrap-based similarity engine powered by [DefiTheOdds](https://defitheodds.xyz) API data.

## Pipeline

```
Feature Engineering → Similarity Search → Historical Path Retrieval → Path Sampling → Feature Extraction
```

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,plot]"
cp .env.example .env   # add your DEFITHEODDS_API_KEY
```

## Quick start

```bash
python main.py BTC-USD
```

Optional flags: `--paths 500 --horizon 24 --lookback 500`

```python
from path_engine import generate_paths

result = generate_paths("BTC-USD", num_paths=500, horizon=24, lookback=500)

print(result.features.as_dict())
print(result.paths.shape)  # (500, 24)
```

## Scripts

Interactive charts (when opened in a window, not saved with `-o`) include checkboxes to toggle **Simulated paths**, **Median**, **90% band**, and on validate charts **Actual**.

### Plot paths

Visualize recent price history with simulated forward paths, median, and 10–90% band.

```bash
python scripts/plot_paths.py BTC-USD -x 120
```

| Flag | Default | Description |
|---|---|---|
| `-x`, `--history` | 120 | Recent candles to show |
| `--paths` | 100 | Number of paths to draw |
| `--horizon` | 24 | Forward horizon in candles |
| `--lookback` | 500 | Similarity lookback window |
| `-o`, `--output` | — | Save chart to file instead of opening a window |

Examples:

```bash
python scripts/plot_paths.py ETH-USD -x 72 --horizon 24 -o paths.png
python scripts/plot_paths.py BTC-USD -x 200 --paths 200
```

### Validate paths

Step back in history, generate paths as-of that moment, and plot the **actual outcome** for visual backtesting. When `horizon` exceeds `step-back`, simulated paths extend further than the known actual data.

```bash
python scripts/validate_paths.py BTC-USD --step-back 48 --horizon 24
```

| Flag | Default | Description |
|---|---|---|
| `--step-back` | required | Candles to step back from now |
| `--horizon` | 24 | Forward horizon in candles |
| `--paths` | 100 | Number of simulated paths |
| `--lookback` | 500 | Similarity lookback window |
| `-x`, `--history` | 120 | History candles to show before anchor |
| `-o`, `--output` | — | Save chart to file instead of opening a window |

Examples:

```bash
python scripts/validate_paths.py BTC-USD --step-back 48 --horizon 24 --paths 100 -o validate.png
python scripts/validate_paths.py ETH-USD --step-back 72 --horizon 24 -x 120
```

From Python:

```python
from path_engine import validate

result = validate("BTC-USD", paths=100, step_back=48, horizon=24)
print(result.metrics.as_dict())
```

### Accuracy backtest

Randomly sample historical anchors, generate horizon paths, and score predictions against realizations. Useful for evaluating distributional quality — not point-forecast accuracy alone.

```bash
python scripts/accuracy.py BTC-USD --horizon 8 --cycles 1000 --seed 42
```

| Flag | Default | Description |
|---|---|---|
| `--horizon` | required | Forward horizon in candles |
| `--cycles` | required | Number of random backtest cycles |
| `--method` | median | Point prediction: `mean` or `median` |
| `--lookback` | 500 | Similarity lookback window |
| `--paths` | 100 | Paths generated per cycle |
| `--seed` | — | Random seed for reproducibility |

Examples:

```bash
python scripts/accuracy.py BTC-USD --horizon 24 --cycles 50
python scripts/accuracy.py ETH-USD --horizon 8 --cycles 1000 --method median --seed 42
```

Example output:

```json
{
  "ticker": "BTC-USD",
  "horizon": 8,
  "cycles": 1000,
  "method": "median",
  "r_squared": -0.18,
  "directional_accuracy": 0.528,
  "correlation": -0.002,
  "interval_coverage": 0.845,
  "coverage_error": 0.055,
  "bull_probability_calibration_error": 0.502,
  "mean_error": -0.0014,
  "mean_abs_error": 0.009
}
```

| Metric | Description |
|---|---|
| `r_squared` | Point forecast fit (median/mean vs realization) |
| `directional_accuracy` | % of cycles where predicted and actual return direction match |
| `correlation` | Pearson correlation of predicted vs realized returns |
| `interval_coverage` | % of cycles where realization falls in the 5–95% path interval |
| `coverage_error` | `abs(interval_coverage - 0.9)` — lower is better |
| `bull_probability_calibration_error` | Mean `abs(bull_probability - actual_bull)` per cycle |

From Python:

```python
from path_engine import run_accuracy

result = run_accuracy("BTC-USD", horizon=8, cycles=100, random_seed=42)
print(result.as_dict())
```

### Fit bull-probability calibration

Fit an isotonic calibrator on historical cycles and save it to `calibrators/{TICKER}_{HORIZON}h.json`. `generate_paths` auto-loads this file when present and adds `bull_probability_calibrated` to the output.

```bash
python scripts/fit_calibration.py BTC-USD --horizon 24 --cycles 500 --seed 42
```

Example output:

```json
{
  "ticker": "BTC-USD",
  "horizon": 24,
  "train_cycles": 400,
  "holdout_cycles": 100,
  "raw_holdout_calibration_error": 0.501,
  "calibrated_holdout_calibration_error": 0.412,
  "raw_holdout_brier_score": 0.255,
  "calibrated_holdout_brier_score": 0.231,
  "calibrator_path": "calibrators/BTC-USD_24h.json"
}
```

Then run as usual — calibrated bull probability is applied automatically:

```bash
python main.py BTC-USD --horizon 24
```

Disable with `generate_paths(..., auto_calibrate=False)` or use the raw `bull_probability` field.

## SDK functions

| Function | Description |
|---|---|
| `generate_paths(ticker, num_paths, horizon, lookback)` | Primary entry point — returns paths and derived features |
| `generate_features(ticker, ...)` | Derive probabilistic features from paths |
| `generate_raw_paths(ticker, ...)` | Return simulated return path array only |
| `validate(asset, paths, step_back, horizon, ...)` | Visual backtest with actual path overlay |
| `run_accuracy(ticker, horizon, cycles, ...)` | Random-anchor accuracy backtest |
| `evaluate_forecast(samples, observed)` | CRPS, coverage error, calibration score |

## Output features

- Bull / bear probability
- Expected and median return
- Tail risk (5th percentile)
- Volatility forecast
- Drawdown probability
- Breakout probability

## Design constraints

- Stateless, in-memory computation per request
- No database, background jobs, or persistence
- Pluggable engine interface (`BootstrapEngine` in V1; swap for Transformer/MDN/Diffusion later)

## Tests

```bash
pytest
```

Tests use synthetic candle data and do not require a live API key.
