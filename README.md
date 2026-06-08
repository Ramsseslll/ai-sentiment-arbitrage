# AI Sentiment-Driven Trading & Arbitrage System

A production-style quantitative trading system integrating NLP, volatility modeling, and portfolio risk controls.

A multi-source AI trading system that combines NLP sentiment analysis from news and social media with momentum strategies to detect market inefficiencies and generate portfolio signals.

![Portfolio Results](https://raw.githubusercontent.com/Ramsseslll/ai-sentiment-arbitrage/main/portfolio_results.png)

## What It Does

This project builds a leakage-safe quantitative workflow that:

1. Loads historical prices
2. Ingests timestamped news headlines
3. Scores them with FinBERT
4. Aligns news to the next trading session
5. Builds technical + sentiment features
6. Sizes positions using Kelly-style logic and volatility targeting
7. Simulates a multi-asset portfolio with costs and slippage
8. Reports Sharpe, Sortino, Calmar, and drawdown

## Why It Matters

Many simple technical strategies fail because they ignore sentiment and market context. This project tries to improve signal quality by combining:

- price trend
- momentum
- news sentiment
- risk-aware position sizing

## Key Signals

- Sentiment (FinBERT NLP on news)
- Momentum (short + medium-term trends)
- Volatility targeting (GARCH(1,1))
- Kelly-style position sizing
- Risk filters (drawdown + turnover caps)

## Modes

The script supports three modes:

- `backtest` — historical research
- `paper` — simulated live trading
- `live` — broker-connected execution scaffold

Set the mode with the `TRADING_MODE` environment variable (defaults to `backtest` in code).

## How to Run Locally

1. Clone the repository:

   ```bash
   git clone https://github.com/Ramsseslll/ai-sentiment-arbitrage.git
   cd ai-sentiment-arbitrage
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

   Optional: install `arch` for GARCH volatility forecasting (`pip install arch`). Without it, the system falls back to rolling standard deviation. For backtests only, `alpaca-py` and `requests` are optional; keep them for the live path.

3. Run a backtest:

   ```bash
   python sentiment_arbitrage.py
   ```

4. To use paper mode:

   ```bash
   # Windows
   set TRADING_MODE=paper
   python sentiment_arbitrage.py

   # macOS / Linux
   export TRADING_MODE=paper
   python sentiment_arbitrage.py
   ```

5. To use live mode, set your broker environment variables first and verify the broker adapter is configured correctly:

   ```bash
   set ALPACA_API_KEY=your_key
   set ALPACA_SECRET_KEY=your_secret
   set TRADING_MODE=live
   python sentiment_arbitrage.py
   ```

## Data Requirements

For backtests, create a `news_dataset.csv` file with at least:

- `timestamp`
- `ticker`
- `headline`

## Automation

A GitHub Actions workflow (`.github/workflows/daily_ai_scan.yml`) runs the backtest automatically on weekdays and uploads the latest chart as an artifact. The workflow uses **backtest mode** so it runs without broker credentials. Keep live trading on your own machine or server with secrets.

## Push to GitHub

```bash
pip install -r requirements.txt
python sentiment_arbitrage.py

git init
git add .
git commit -m "Initial commit: sentiment + momentum portfolio system"
git branch -M main
git remote add origin https://github.com/Ramsseslll/ai-sentiment-arbitrage.git
git push -u origin main
```

## Disclaimer

This is an educational and research project. It is not financial advice and should not be used with real capital until it has been thoroughly tested in paper trading.
