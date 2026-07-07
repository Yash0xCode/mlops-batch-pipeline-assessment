"""
run.py — MLOps batch processing pipeline.

Usage:
    python run.py --input data.csv --config config.yaml \
                  --output metrics.json --log-file run.log
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
REQUIRED_CONFIG_KEYS = {"seed", "window", "version"}
REQUIRED_COLUMN = "close"


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
def setup_logging(log_file: Path) -> None:
    """Configure root logger to write to both file and stdout."""
    fmt = "%(asctime)s [%(levelname)s] %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    logging.basicConfig(
        level=logging.INFO,
        format=fmt,
        datefmt=datefmt,
        handlers=[
            logging.FileHandler(log_file, mode="w", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------
def write_success_metrics(
    output_path: Path,
    rows_processed: int,
    signal_rate: float,
    latency_ms: float,
) -> None:
    """Write the success metrics.json payload."""
    payload = {
        "status": "success",
        "rows_processed": rows_processed,
        "signal_rate": round(signal_rate, 4),
        "latency_ms": round(latency_ms, 2),
    }
    _write_json(output_path, payload)
    logging.info("Metrics written to %s", output_path)


def write_error_metrics(output_path: Path, error_message: str) -> None:
    """Write the error metrics.json payload."""
    payload = {
        "status": "error",
        "error": error_message,
    }
    _write_json(output_path, payload)
    logging.info("Error metrics written to %s", output_path)


def _write_json(path: Path, payload: dict) -> None:
    """Serialize payload to JSON with 4-space indentation."""
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=4)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def load_config(config_path: Path) -> dict:
    """Load and return YAML configuration."""
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as fh:
        try:
            config = yaml.safe_load(fh)
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid YAML in config file: {exc}") from exc

    if config is None:
        raise ValueError("Config file is empty.")

    return config


def validate_config(config: dict) -> None:
    """Check that all required keys are present and have valid types."""
    missing = REQUIRED_CONFIG_KEYS - set(config.keys())
    if missing:
        raise ValueError(f"Missing required config keys: {missing}")

    if not isinstance(config["seed"], int):
        raise TypeError(f"'seed' must be an integer, got {type(config['seed']).__name__}")

    if not isinstance(config["window"], int) or config["window"] < 1:
        raise ValueError(f"'window' must be a positive integer, got {config['window']!r}")

    if not isinstance(config["version"], str):
        raise TypeError(f"'version' must be a string, got {type(config['version']).__name__}")


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
def load_dataset(input_path: Path) -> pd.DataFrame:
    """Load and validate the CSV dataset."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    try:
        df = pd.read_csv(input_path)
    except pd.errors.ParserError as exc:
        raise pd.errors.ParserError(f"Failed to parse CSV file: {exc}") from exc
    except Exception as exc:
        raise IOError(f"Could not read input file: {exc}") from exc

    if df.empty:
        raise ValueError("Dataset is empty — no rows to process.")

    if REQUIRED_COLUMN not in df.columns:
        raise ValueError(
            f"Required column '{REQUIRED_COLUMN}' not found. "
            f"Available columns: {list(df.columns)}"
        )

    return df


# ---------------------------------------------------------------------------
# Processing
# ---------------------------------------------------------------------------
def compute_rolling_mean(series: pd.Series, window: int) -> pd.Series:
    """
    Compute rolling mean with min_periods=window.

    The first (window - 1) rows will be NaN because there are not enough
    preceding data points to fill the window. This is the standard
    'full-window' approach — it avoids partial means that could mislead
    the signal generator with noisy early estimates.
    """
    return series.rolling(window=window, min_periods=window).mean()


def generate_signal(close: pd.Series, rolling_mean: pd.Series) -> pd.Series:
    """
    Return 1 where close > rolling_mean, else 0.

    Rows where rolling_mean is NaN (the first window-1 rows) produce NaN
    signals and are excluded from the signal_rate calculation.
    """
    return (close > rolling_mean).astype(float).where(rolling_mean.notna())


def compute_signal_rate(signal: pd.Series) -> float:
    """Fraction of valid (non-NaN) rows where signal == 1."""
    valid = signal.dropna()
    if valid.empty:
        return 0.0
    return float(valid.mean())


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MLOps batch pipeline — rolling mean signal generator"
    )
    parser.add_argument("--input", required=True, type=Path, help="Path to input CSV")
    parser.add_argument("--config", required=True, type=Path, help="Path to YAML config")
    parser.add_argument("--output", required=True, type=Path, help="Path for metrics.json")
    parser.add_argument("--log-file", required=True, type=Path, help="Path for run.log")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def run_pipeline(args: argparse.Namespace) -> None:
    """Execute the full pipeline. Raises on any failure."""
    start_time = time.perf_counter()

    # -- Config --------------------------------------------------------------
    logging.info("Loading config from: %s", args.config)
    config = load_config(args.config)
    logging.info("Config loaded")

    validate_config(config)
    logging.info("Config validated — version=%s, window=%d, seed=%d",
                 config["version"], config["window"], config["seed"])

    np.random.seed(config["seed"])

    # -- Dataset -------------------------------------------------------------
    logging.info("Loading dataset from: %s", args.input)
    df = load_dataset(args.input)
    logging.info("Dataset loaded — %d rows", len(df))

    # -- Processing ----------------------------------------------------------
    logging.info("Computing rolling mean (window=%d)", config["window"])
    df["rolling_mean"] = compute_rolling_mean(df[REQUIRED_COLUMN], config["window"])
    logging.info("Rolling mean computed")

    df["signal"] = generate_signal(df[REQUIRED_COLUMN], df["rolling_mean"])
    logging.info("Signal generation completed")

    # -- Metrics -------------------------------------------------------------
    latency_ms = (time.perf_counter() - start_time) * 1000
    signal_rate = compute_signal_rate(df["signal"])
    rows_processed = len(df)

    logging.info(
        "Metrics — rows_processed=%d, signal_rate=%.4f, latency_ms=%.2f",
        rows_processed, signal_rate, latency_ms,
    )

    write_success_metrics(args.output, rows_processed, signal_rate, latency_ms)
    logging.info("Output saved to: %s", args.output)


def main() -> None:
    args = parse_args()

    setup_logging(args.log_file)

    logging.info("Job started")

    try:
        run_pipeline(args)
        logging.info("Job finished successfully")

    except (FileNotFoundError, ValueError, TypeError,
            pd.errors.ParserError, IOError) as exc:
        logging.error("Pipeline failed: %s", exc)
        write_error_metrics(args.output, str(exc))
        sys.exit(1)

    except Exception as exc:  # noqa: BLE001
        logging.exception("Unexpected error: %s", exc)
        write_error_metrics(args.output, f"Unexpected error: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
