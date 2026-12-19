"""Explicitly run the research backtest, without a broker execution path.

This wrapper is intentionally separate from the historical production-style
script. The GUI cannot choose paper or live modes or submit orders.
"""
from __future__ import annotations


def main():
    import sentiment_arbitrage as engine
    # Fail closed if a future engine revision changes its trading-mode contract.
    if engine.TRADING_MODE != 'backtest':
        raise RuntimeError('GUI requires backtest mode; broker execution is disabled')
    engine.run_backtest()


if __name__ == '__main__':
    main()
