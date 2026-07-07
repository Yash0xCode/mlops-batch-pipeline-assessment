# MLOps Batch Processing Pipeline

A minimal batch pipeline that loads price data, computes a rolling mean, generates a binary trading signal, and writes metrics to a JSON file.

---

## Project Structure

```
ML_TASK/
├── run.py           # Main pipeline script
├── config.yaml      # Configuration (seed, window, version)
├── data.csv         # Input dataset (must have a 'close' column)
├── requirements.txt # Python dependencies
├── Dockerfile       # Container definition
├── README.md        # This file
├── metrics.json     # Generated at runtime
└── run.log          # Generated at runtime
```

---

## Requirements

- Python 3.9+
- pip

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Local Run

```bash
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

---

## Docker Build

```bash
docker build -t mlops-task .
```

## Docker Run

```bash
docker run --rm mlops-task
```

The container runs the pipeline and prints `metrics.json` to stdout before exiting.

---

## Expected Output

### Console / run.log

```
2024-01-01 12:00:00 [INFO] Job started
2024-01-01 12:00:00 [INFO] Loading config from: config.yaml
2024-01-01 12:00:00 [INFO] Config loaded
2024-01-01 12:00:00 [INFO] Config validated — version=1.0.0, window=5, seed=42
2024-01-01 12:00:00 [INFO] Loading dataset from: data.csv
2024-01-01 12:00:00 [INFO] Dataset loaded — 20 rows
2024-01-01 12:00:00 [INFO] Computing rolling mean (window=5)
2024-01-01 12:00:00 [INFO] Rolling mean computed
2024-01-01 12:00:00 [INFO] Signal generation completed
2024-01-01 12:00:00 [INFO] Metrics — rows_processed=20, signal_rate=1.0000, latency_ms=...
2024-01-01 12:00:00 [INFO] Metrics written to metrics.json
2024-01-01 12:00:00 [INFO] Output saved to: metrics.json
2024-01-01 12:00:00 [INFO] Job finished successfully
```

### metrics.json (success)

```json
{
    "status": "success",
    "rows_processed": 20,
    "signal_rate": 1.0,
    "latency_ms": 12.34
}
```

### metrics.json (error)

```json
{
    "status": "error",
    "error": "Input file not found: missing.csv"
}
```

---

## Design Decisions

**Rolling mean with `min_periods=window`**

I used `min_periods=window` (the default for `rolling()`) so that the first `window - 1` rows produce `NaN` instead of a partial mean. A partial mean from only 2 or 3 data points would be noisy and could trigger false signals at the start. By requiring a full window, the signal only fires when there is enough history to be meaningful. These NaN rows are excluded when calculating `signal_rate`.

**metrics.json is always written**

Both the success path and every error handler write `metrics.json`. This makes it easy to check the outcome of any run without parsing logs.

**No hardcoded paths**

All paths come from CLI arguments so the script works unchanged in any directory or inside Docker.

**Seed for reproducibility**

`numpy.random.seed` is set from the config so any random operations produce the same result across runs.

**Latency measured with `time.perf_counter()`**

`perf_counter()` is the highest-resolution timer available in Python and is not affected by system clock adjustments, making it suitable for measuring short durations.
