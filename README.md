# Sentiment + Momentum | Research Backtest (FinBERT)

A research-oriented news headline sentiment and momentum portfolio backtest using the historical FinBERT/GARCH engine. The historic repository name is retained for existing links.

![Historical sentiment-backtest performance chart (reference snapshot; not independent validation).](portfolio_results.png)

*Historical sentiment-backtest performance chart (reference snapshot; not independent validation).*

## Quick start (GUI from terminal)

Requires **Python 3.11+** and access to any external data/model assets used by the engine.

```bash
python -m pip install -r requirements.txt -r requirements-gui.txt
python gui_app.py
```

> Run the install/GUI commands with the **virtual environment's interpreter**. On Windows PowerShell, use `.\.venv\Scripts\python.exe`; on macOS/Linux, use `.venv/bin/python`. Full instructions: [README_GUI.md](README_GUI.md).

The browser dashboard runs **locally at `http://127.0.0.1:7860`**, shows calculation logs, charts, available tables and report downloads. It does not publish an application or place trades. Stop with `Ctrl+C`.

## Engine — terminal-only

```bash
python safe_backtest.py
```

## Methodology

Historical headline text is scored by FinBERT, aligned to price observations, and combined with momentum/volatility sizing and a simulated portfolio. GUI entrypoint `safe_backtest.py` **requires backtest mode** and does not access broker-execution functions.

## Research pipeline and risk controls

The existing engine (`sentiment_arbitrage.py`) implements a multi-step research pipeline: data ingestion, FinBERT financial headline scoring, alignment with historical sessions, trend/momentum features, GARCH volatility when the optional `arch` package is present, exposure sizing and a portfolio simulation with estimated friction costs. The original source includes prototype paper/broker adapters; these are **not part of the GUI** and are not represented as production-ready. No trade-order method is called by `safe_backtest.py`.

The five-row `news_dataset.csv` is a deliberately small input schema example. This tiny set **cannot** support rigorous estimates of alpha, statistical significance, out-of-sample predictive accuracy or risk-adjusted live performance. A serious evaluation would require a timestamp-verifiable historical news archive, walk-forward tests, carefully controlled release times and a robust independent benchmark.

### Historical simulation != live capability

The original engine fixes `TRADING_MODE` in the Python source. Merely exporting a new environment variable cannot switch this version safely to paper/live trading; earlier README instructions suggesting that it could were inaccurate. Neither the original broker adapters nor risk kill-switch behaviour was audited with a broker service as part of this release.

## Generated outputs

`portfolio_results.png` and the engine console; the historical backtest script also writes `trading.log` locally.

## Quality improvements in this update

Added a strictly research-only GUI entrypoint, removed the documentation mismatch about modes and live execution, excluded runtime trading state from generated commits, and documented external dependency and model limitations.

## Validation

```bash
python -m unittest discover -s tests -v
python -m unittest discover -s gui_tests -v
```

`tests/` includes offline unit tests (where provided). These do not replace testing against a real market-data feed, real broker, or verifying full academic causal claims. See [release-quality notes](docs/release_quality.md).

## Limitations and data provenance

This repository does not ingest social media and is not a verified arbitrage engine. Five example headlines in the bundled 2023 CSV are too few to validate alpha. The original source fixes `TRADING_MODE` to backtest and ignores the README's former environment-variable claim. Paper/live adapters are **not** certified or exposed through the GUI. The backtest requires Yahoo Finance, FinBERT downloads, and potentially PyTorch/`arch`.

Project files from the original GitHub repository remain in place. Apply this update **as a merge**, not as a folder replacement. The output filenames may overwrite earlier chart snapshots after successful analysis.

## Public-repository safety

The historical repository already tracked `portfolio_state.json` and `trading.log`. `.gitignore` stops **new untracked** copies from being added, but it does not untrack files that were already committed. Before publishing, inspect them for secrets, account state or personal information and, if appropriate, untrack using `git rm --cached portfolio_state.json trading.log` (preserves local copies); older commits remain in history and require separate consideration. Never commit API keys, tokens or broker secrets.

## Automation

The quality CI runs deterministic offline tests. The scheduled scan, if installed, uses GitHub Actions **artifacts only** and does not commit broker state or logs back to public GitHub. Schedule times are not guaranteed market-close execution and upstream data availability can vary.

## Usage

Educational and reproducibility purposes only. This is not a recommendation to trade or a certified production system.
