"""Download the ETF stand-ins for the 50 futures in Zhang, Zohren & Roberts (2020).

    pip install yfinance
    python download_universe.py                 # -> data/close.csv, data/adjclose.csv, data/universe.csv

The paper's 50 contracts are 25 commodities, 11 equity indices, 5 fixed income and 9 currencies.
Candidates below are listed per class in order of preference. Rule, fixed before any result:
an ETF enters if Yahoo has prices from before 2012 and through 2019 (so it can trade in the
paper's 2011-2019 test); per class, the first ones in the list are kept up to the paper's count.
"""
from __future__ import annotations

import os

import pandas as pd

QUOTA = {"commodities": 25, "equity": 11, "fixed_income": 5, "fx": 9}
CANDIDATES = {
    "commodities": [
        ("GLD", "gold"), ("SLV", "silver"), ("PPLT", "platinum"), ("PALL", "palladium"),
        ("CPER", "copper"), ("USO", "WTI crude oil"), ("BNO", "Brent crude oil"),
        ("UNG", "natural gas"), ("UGA", "gasoline"), ("UHN", "heating oil / diesel"),
        ("GSG", "S&P GSCI (paper: Goldman Sachs index)"), ("DBC", "commodity index"),
        ("DBA", "agriculture"), ("CORN", "corn"), ("WEAT", "wheat"), ("SOYB", "soybeans"),
        ("CANE", "sugar"), ("DBB", "base metals"), ("DBE", "energy"), ("DBO", "crude oil, optimum yield"),
        ("DBP", "precious metals"), ("DBS", "silver"), ("USL", "crude oil, 12 months"),
        ("UNL", "natural gas, 12 months"), ("USCI", "commodity index"), ("DJP", "Bloomberg commodity index"),
        ("GLTR", "precious metals basket"), ("JJC", "copper"), ("JO", "coffee"), ("NIB", "cocoa"),
        ("COW", "livestock"), ("SGG", "sugar"),
    ],
    "equity": [
        ("SPY", "S&P 500"), ("QQQ", "Nasdaq-100"), ("IWM", "Russell 2000"), ("MDY", "S&P 400"),
        ("DIA", "Dow Jones"), ("FEZ", "Euro Stoxx 50"), ("FEU", "Stoxx Europe 50"),
        ("EWU", "UK (paper: FTSE 100)"), ("EWQ", "France (paper: CAC 40)"), ("EWJ", "Japan (paper: Nikkei)"),
        ("EWG", "Germany"), ("IVV", "S&P 500"),
    ],
    "fixed_income": [
        ("IEF", "US 7-10 year (paper: 10-year note)"), ("IEI", "US 3-7 year (paper: 5-year note)"),
        ("TLT", "US 20+ year (paper: T-bond)"), ("BWX", "international government (paper: Bund, Bobl)"),
        ("SHY", "US 1-3 year"), ("TIP", "US inflation-linked"),
    ],
    "fx": [
        ("FXA", "Australian dollar"), ("FXB", "British pound"), ("FXC", "Canadian dollar"),
        ("UUP", "US dollar index"), ("FXE", "euro"), ("FXY", "Japanese yen"), ("FXM", "Mexican peso"),
        ("FXF", "Swiss franc"), ("UDN", "US dollar index, short"), ("FXS", "Swedish krona"), ("CYB", "Chinese yuan"),
    ],
}


def main():
    import yfinance as yf
    os.makedirs("data", exist_ok=True)
    tickers = [t for c in CANDIDATES.values() for t, _ in c]
    df = yf.download(tickers, start="2004-01-01", auto_adjust=False, progress=True, group_by="column")
    close, adj = df["Close"].reindex(columns=tickers), df["Adj Close"].reindex(columns=tickers)
    for t in [t for t in tickers if adj[t].dropna().empty]:          # Yahoo sometimes skips a ticker
        one = yf.download(t, start="2004-01-01", auto_adjust=False, progress=False)
        if len(one):
            close[t] = one["Close"].squeeze().reindex(close.index)
            adj[t] = one["Adj Close"].squeeze().reindex(adj.index)

    rows = []
    for cls, cands in CANDIDATES.items():
        kept = 0
        for t, name in cands:
            s = adj[t].dropna()
            ok = len(s) > 0 and s.index[0] < pd.Timestamp("2012-01-01") and s.index[-1] >= pd.Timestamp("2019-12-31")
            use = ok and kept < QUOTA[cls]
            kept += int(use)
            rows.append({"ticker": t, "class": cls, "market": name,
                         "first": s.index[0].date() if len(s) else None,
                         "last": s.index[-1].date() if len(s) else None,
                         "eligible": ok, "used": use})
    uni = pd.DataFrame(rows)
    uni.to_csv("data/universe.csv", index=False)
    used = uni.loc[uni["used"], "ticker"].tolist()
    close[used].rename_axis("date").to_csv("data/close.csv")
    adj[used].rename_axis("date").to_csv("data/adjclose.csv")
    print(uni.to_string(index=False))
    print("\nUsed per class:", uni[uni["used"]].groupby("class").size().to_dict(), "| total", len(used))


if __name__ == "__main__":
    main()
