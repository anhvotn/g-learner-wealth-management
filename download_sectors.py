"""Download SPY and the Select Sector SPDR ETFs from Yahoo Finance for the index-tracking test.

    pip install yfinance
    python download_sectors.py          # -> data/sectors_adjclose.csv
"""
from __future__ import annotations

import os

import pandas as pd

TICKERS = ["SPY", "XLK", "XLF", "XLV", "XLY", "XLI", "XLP", "XLE", "XLU", "XLB"]


def main():
    import yfinance as yf
    os.makedirs("data", exist_ok=True)
    df = yf.download(TICKERS, start="1999-01-01", auto_adjust=False, progress=True, group_by="column")
    adj = df["Adj Close"].reindex(columns=TICKERS)
    for t in [t for t in TICKERS if adj[t].dropna().empty]:
        one = yf.download(t, start="1999-01-01", auto_adjust=False, progress=False)
        if len(one):
            adj[t] = one["Adj Close"].squeeze().reindex(adj.index)
    adj.rename_axis("date").to_csv("data/sectors_adjclose.csv")
    print(adj.apply(lambda s: (s.first_valid_index(), s.last_valid_index(), int(s.notna().sum()))).T.to_string())


if __name__ == "__main__":
    main()
