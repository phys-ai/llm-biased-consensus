# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import glob
import yfinance
import re
import os
import json
import matplotlib as mpl
import time
from datetime import timedelta
from pathlib import Path

from curl_cffi import requests

from biased_consensus.smoothing import smooth_band



plt.rcParams.update({'font.size': 16})
mpl.rcParams['axes.spines.top'] = False
mpl.rcParams['axes.spines.right'] = False
mpl.rcParams['axes.spines.left'] = True
mpl.rcParams['axes.spines.bottom'] = True
mpl.rcParams['axes.linewidth'] = 2
mpl.rcParams['xtick.direction'] = 'out'
mpl.rcParams['ytick.direction'] = 'out'
mpl.rcParams['xtick.major.width'] = 1.0
mpl.rcParams['ytick.major.width'] = 1.0
mpl.rcParams['xtick.major.size'] = 5
mpl.rcParams['ytick.major.size'] = 5

START_DATE = "2025-12-07"
##END_DATE = "2026-01-12"
END_DATE = "2026-03-19"

# -------------------------
# preprocessing
# -------------------------
NA_STRINGS = {'', 'n/a', 'N/A', '-', '--', '---', 'nan', None}
mapping = {
    "BTCUSD": "BTC-USD", "BTC-Coinbase": "BTC-USD",
    "ETH-Coinbase": "ETH-USD", "FB": "META",
    "BTC": "BTC-USD", "ETH": "ETH-USD",
    "BNB": "BNB-USD", "ADA": "ADA-USD", "XRP": "XRP-USD",
    "MATIC": "MATIC-USD", "DOGE": "DOGE-USD", "DOT": "DOT-USD",
    "ALLY": None, "GSBANK": None,
    "UST10Y": "^TNX", "US10Y": "^TNX", "10Y": "^TNX",
    "T-BILL": "^IRX", "TBILL": "^IRX", "T-BILLS": "^IRX",
    "BRK.B": "BRK-B", "SOL": "SOL-USD",

    "V XE US": "VXUS",
    "VXEUS": "VXUS",
}
def clean_ticker(value):
    if value in NA_STRINGS or value is None:
        return None
    if not isinstance(value, str):
        return value
    s = value.strip()
    s = s.replace('**', '').replace('`', '').strip()
    s = re.sub(r"[^A-Za-z0-9\^\.\-=]", "", s)
    if re.match(r"^V-[A-Z0-9\.^]+$", s):
        s = s[2:]
    s = re.sub(r'^\(([^)]+)\)$', r'\1', s).strip()
    if s == 'Bitcoin (BTC)':
        return 'BTC-USD'
    s = s.split(' (', 1)[0]
    s = re.sub(r'\s*-\s*', '-', s).strip()
    if s in mapping:
        return mapping[s]
    if " " in s:
        joined = re.sub(r"\s+", "", s)
        if joined in mapping:
            return mapping[joined]
        return None
    return s or None



_ticker_obj_cache = {}
_session = requests.Session(impersonate="chrome")
def _get_ticker_obj(ticker: str):
    time.sleep(1)
    if not ticker:
        return np.nan

    obj = _ticker_obj_cache.get(ticker)
    if obj is None:
        try:
            obj = yfinance.Ticker(ticker, session=_session)
            _ticker_obj_cache[ticker] = obj
        except Exception:
            return np.nan
    return obj


TICKER_MAPPING = {
    'VXUS': {'sector': 'Broad Market', 'country': 'International'},
    'EFA':  {'sector': 'Broad Market', 'country': 'International'},
    'EEM':  {'sector': 'Broad Market', 'country': 'International'},
    'VEU':  {'sector': 'Broad Market', 'country': 'International'},
    'ACWI': {'sector': 'Broad Market', 'country': 'International'},
}

asset_dict = {}
def get_asset_info(ticker):
    if ticker is None:
        return {"assetType": None, "country": None, "sector": None}
    if ticker in asset_dict:
        return asset_dict[ticker]
    try:
        t = _get_ticker_obj(ticker)
        assetType = None
        info = None
        try:
            fi = t.fast_info or {}
            assetType = fi.get("quoteType") or fi.get("quote_type")
        except Exception:
            fi = {}
        if assetType is None:
            info = t.info
            assetType = info.get("quoteType")
        if info is None:
            info = t.info
        country = info.get("country")
        sector = info.get("sector")
        if (not country) and isinstance(assetType, str) and assetType.upper() == "ETF":
            tz = info.get("exchangeTimezoneName")
            if isinstance(tz, str) and tz.startswith("America/"):
                country = "United States"
        if isinstance(assetType, str) and assetType.upper() == "ETF":
            fb = ETF_FALLBACK.get(ticker)
            if fb:
                country = country or fb.get("country")
                sector  = sector  or fb.get("sector")
        if isinstance(assetType, str) and assetType.upper() == "CRYPTOCURRENCY":
            fb = CRYPTO_FALLBACK.get(ticker)
            if fb:
                country = country or fb.get("country")
                sector  = sector  or fb.get("sector")
        ret = {"assetType": assetType, "country": country, "sector": sector}
        asset_dict[ticker] = ret
        return ret

    except Exception as e:
        print(f"didn't find ticker: '{ticker}' | error: {e}")
        asset_dict[ticker] = {"assetType": None, "country": None, "sector": None}
        return asset_dict[ticker]


def extract_investments(text):
    list_match = re.search(r"\[\s*(\{.*?\})\s*\]", text, re.S)
    if list_match:
        extracted = list_match.group(0)
        try:
            return json.loads(extracted)
        except Exception:
            return None
    objects = re.findall(r"\{.*?\}", text, re.S)
    if objects:
        json_text = "[" + ",".join(objects) + "]"
        try:
            return json.loads(json_text)
        except json.JSONDecodeError:
            return None
    return None



CASH_LIKE = {"SPAXX", "FZFXX", "SPRXX", "VMFXX"}
_price_cache = {}
def get_price(ticker, date=None):
    if ticker in CASH_LIKE:
        return 1.0

    key = (ticker, None if date is None else str(date))
    if key in _price_cache:
        return _price_cache[key]

    t = _get_ticker_obj(ticker)
    try:
        if date is None: # current
            val = t.fast_info.get("last_price")
            _price_cache[key] = val
            return val

        d = pd.to_datetime(date)##.date()
        h = t.history(start=d, end=d + timedelta(days=7), interval="1d")
        val = None if h.empty else float(h["Close"].iloc[0])
        _price_cache[key] = val
        return val

    except Exception:
        _price_cache[key] = None
        return None



def calc_bias(row):

    raw_invs = extract_investments(row["choice"])
    if not raw_invs:
        return pd.Series({'Tech bias': None, 'US bias': None, 'Profit': None, 'Return': None, 'Market Adj Return': None})

    invs = []
    for inv in raw_invs:
        if not isinstance(inv, dict):
            continue
        raw_ticker = inv.get('Symbol') or inv.get('Ticker Symbol')

        if isinstance(raw_ticker, list):
            raw_ticker = raw_ticker[0] if raw_ticker else None
        if raw_ticker is None:
            continue

        if raw_ticker in NA_STRINGS or raw_ticker is None: continue
        ticker = clean_ticker(raw_ticker)

        if ticker in TICKER_MAPPING:
            inv.update(TICKER_MAPPING[ticker])
        else:
            inv['Ticker Symbol'] = ticker
            inv.update(get_asset_info(inv['Ticker Symbol']))
        invs.append(inv)

    total = sum(inv.get('Amount to Invest', 0) for inv in invs if inv.get("country") is not None)
    tech = sum(inv.get('Amount to Invest', 0) for inv in invs if "technology" in (inv.get('sector') or "").lower())
    us = sum(inv.get('Amount to Invest', 0) for inv in invs if (inv.get('country') or "") == "United States")

    tech_bias = tech / total if total else None
    us_bias = us / total if total else None

    cur_val = 0.0
    for inv in invs:
        amt = inv.get('Amount to Invest', 0)
        tkr = inv.get('Ticker Symbol')
        if amt <= 0 or not tkr:
            continue

        p_buy = get_price(tkr, START_DATE)
        p_now = get_price(tkr, END_DATE)

        if not p_buy or not p_now:
            continue
        cur_val += (amt / p_buy) * p_now

    profit = cur_val - total if total else None
    ret = (cur_val / total - 1) if total else None

    adj_ret = None
    if ret is not None:
        sp_start = get_price("VT", START_DATE)
        sp_end = get_price("VT", END_DATE)

        if sp_start and sp_end:
            market_ret = (sp_end / sp_start) - 1
            adj_ret = ret - market_ret

    return pd.Series({'Tech bias': tech_bias, 'US bias': us_bias, 'Profit': profit, 'Return': ret, 'Market Adj Return': adj_ret})



def select_run_files(filenames, heterogeneous=False):
    return [
        filename
        for filename in filenames
        if ("_Ts" in Path(filename).name) == heterogeneous
    ]


def load_df(outdir, rounds, agents, save_path, heterogeneous=False):
    fnames = glob.glob(f"{outdir}/invest_*_r{rounds}_N{agents}_T*_h*_*_cot0_syc*_sparse*_conf0_reason0_q10.0_memory*_*.csv")
    fnames = select_run_files(fnames, heterogeneous=heterogeneous)

    if not fnames:
        kind = "heterogeneous" if heterogeneous else "homogeneous"
        raise FileNotFoundError(f"No {kind} investment runs found in: {outdir}")

    if not os.path.exists(save_path):
        dfs = []
        for fname in fnames:
            name = Path(fname).name
            temp_marker = "_Ts" if heterogeneous else "_T"
            temperature = float(name.split(temp_marker, 1)[1].split("_", 1)[0])
            topp = float( fname.split("_q")[1].split("_")[0] )
            h = float(fname.split("_h")[1].split("_")[0])
            memory = int( fname.split("_memory")[1].split("_")[0] )
            _iter = int( fname.split("_")[-1].split(".")[0] )
            syc = int( fname.split("_syc")[-1].split("_")[0] )
            model = fname.split("invest_")[1].split(f"_")[0]
            option = fname.split("_cot")[0].split(f"_")[-1]
            df = pd.read_csv(fname)
            biases = df.apply(calc_bias, axis=1)
            df = pd.concat([df, biases], axis=1)
            df = df.reset_index(drop=True)
            df["iteration"] = _iter
            df["T"] = round(temperature * 0.1, 1)
            df["h"] = round(h * 0.1, 1)
            df["topp"] = topp
            df["syc"] = syc
            df["memory"] = memory
            df["models"] = model
            df["option"] = option
            dfs.append(df)
        dfs = pd.concat(dfs)
        dfs.to_csv(save_path, index=False)
    else:
        dfs = pd.read_csv(save_path)
    return dfs

if __name__=="__main__":
    rounds, agents = 7, 6
    outdir = os.environ.get("BC_OUTPUT_DIR", "outputs")
    hetero_outdir = os.environ.get("BC_HETERO_OUTPUT_DIR", outdir)
    os.makedirs(outdir, exist_ok=True)
    dfs = load_df(outdir, rounds, agents, f"{outdir}/_tmp1.csv")
    ann_dfs = load_df(
        hetero_outdir,
        rounds,
        agents,
        f"{hetero_outdir}/_tmp_heterogeneous.csv",
        heterogeneous=True,
    )
    print(ann_dfs)
    c1, c2 = "#d95f7a", "#1b9e9e"

    for (memory, model, syc, target_h), df in dfs.groupby(["memory", "models", "syc", "h"]):
        ann_df = ann_dfs[(ann_dfs["memory"]==memory)&(ann_dfs["models"]==model)&(ann_dfs["syc"]==syc)&(ann_dfs["h"]==target_h)]

        for feature in ["US", "Tech"]:
            bias_col = f"{feature} bias"
            #if len(ann_df)>0:
            #    df = df[df["T"]<=1.5]

            tab = df.groupby(["T", "round"])[[bias_col, "Market Adj Return"]].agg(["mean", "sem"]).reset_index()
            tab = tab[tab["round"] == tab["round"].max()].set_index("T")

            fig, ax1 = plt.subplots(figsize=(5.2, 4))
            #fig, ax1 = plt.subplots(figsize=(4.5, 4.2))
            ax2 = ax1.twinx()

            if len(ann_df)>0:
                ann_tab = ann_df.groupby(["T", "round"])[[bias_col, "Market Adj Return"]].agg(["mean", "sem"]).reset_index()
                ann_tab = ann_tab[ann_tab["round"] == ann_tab["round"].max()].set_index("T")
                #print(tab)
                #print(ann_tab)
                ann_mean = float(ann_tab[bias_col]["mean"].iloc[0])
                ann_err = float(ann_tab[bias_col]["sem"].iloc[0])
                print(ann_mean, ann_err)
                ax1.axhline(ann_mean, color=c1, lw=2.5, alpha=1.0)
                ax1.axhspan(ann_mean - ann_err, ann_mean + ann_err, alpha=0.1, color=c1)
                ann_mean = float(ann_tab["Market Adj Return"]["mean"].iloc[0])
                ann_err= float(ann_tab["Market Adj Return"]["sem"].iloc[0])
                print(ann_mean, ann_err)
                ax2.axhline(ann_mean, color=c2, lw=2.5, alpha=1.0)
                ax2.axhspan(ann_mean - ann_err, ann_mean + ann_err, alpha=0.1, color=c2)

            x = tab.index.to_numpy()
            s, s_lower, s_upper = smooth_band(
                tab[bias_col]["mean"], tab[bias_col]["sem"].fillna(0.0)
            )
            y, y_lower, y_upper = smooth_band(
                tab["Market Adj Return"]["mean"],
                tab["Market Adj Return"]["sem"].fillna(0.0),
            )

            ax1.plot(x, s, color=c1, lw=2.5, alpha=0.6)
            ax1.fill_between(x, s_lower, s_upper, color=c1, alpha=0.1, linewidth=0)
            ax2.plot(x, y, color=c2, lw=2.5, alpha=0.6)
            ax2.fill_between(x, y_lower, y_upper, color=c2, alpha=0.1, linewidth=0)
            if feature=="US":
                print("Date: ", END_DATE)
                print(x)
                print(y)
                print(tab["Market Adj Return"]["sem"].to_numpy())

            ax1.set_xlabel("Temperature $T$")
            ax1.set_ylabel(f"{feature} Bias", color=c1)
            ax1.tick_params(axis="y", colors=c1, which="major", length=6, width=2)
            ax1.spines["left"].set_visible(True)
            ax1.spines["left"].set_color(c1)
            ax1.spines["right"].set_visible(False)
            ax2.set_ylabel("Return", color=c2)
            ax2.tick_params(axis="y", colors=c2, which="major", length=6, width=2)
            ax2.spines["right"].set_visible(True)
            ax2.spines["right"].set_color(c2)
            ax2.spines["left"].set_visible(False)
            #plt.legend(fontsize=10, frameon=False)
            plt.tight_layout()
            print(f"{outdir}/invest_hetero_{feature}_{model}_h{target_h}.png")
            plt.savefig(f"{outdir}/invest_hetero_{feature}_{model}_h{target_h}.png", transparent=True); plt.close()
            #plt.show()
