"""Momentum Scanner NSE: Apps Script के नियमों का Python संस्करण (Holdings ब्राउज़र में रहती हैं).
रोज़ GitHub Actions चलाता है और docs/data.json लिखता है, जिसे docs/index.html दिखाता है."""
import csv, json, datetime as dt
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, yfinance as yf

CFG = dict(
    TOP_BUY=25, HOLD_UPTO=70, MAX_POSITIONS=20, DIP_PCT=75, CAL_DAYS=450, DAYS_3M=63, DAYS_6M=126, DAYS_12M=252, VOL_DAYS=252, MIN_ROWS=254, EMA_SPAN=100,
    W3=2, W6=4, W12=4, EMA2_SPAN=50, MIN_TURNOVER_CR=10, LIQ_DAYS=60,
    ST_ATR=9, ST_MULT=2, FLIP_FRESH_DAYS=3,
    DIP_EMA=400, DIP_FAST=6, DIP_SLOW=26, DIP_ARM_DAYS=90, DIP_FRESH_DAYS=7,
    INDEX="^CRSLDX",  # NIFTY 500 (Yahoo)
)
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
NOW = dt.datetime.now(IST)
TODAY = NOW.date()


def load_stocks():
    """stocks.csv: Stock,Sector,Market cap (पिछले दो कॉलम वैकल्पिक, हेडर भी वैकल्पिक)."""
    out = {}
    for row in csv.reader(open("stocks.csv", encoding="utf-8-sig")):
        row = [x.strip() for x in row] + ["", "", ""]
        s = row[0].upper().removesuffix(".NS")
        if not s or s.startswith("#") or s in ("STOCK", "STOCKS", "SYMBOL"):
            continue
        cap = next((c for c in ("Large", "Mid", "Small", "Micro") if c.lower() in row[2].lower()), "")
        out[s] = (row[1], cap)
    return out


def market_cap(s):
    try:
        return round(yf.Ticker(s + ".NS").fast_info["marketCap"] / 1e7)
    except Exception:
        return None


def fetch(symbols, period):
    out = {}
    for i in range(0, len(symbols), 50):
        part = symbols[i:i + 50]
        df = yf.download([s + ".NS" for s in part], period=period, auto_adjust=False,
                         group_by="ticker", progress=False, threads=True)
        for s in part:
            try:
                d = df[s + ".NS"].dropna(subset=["Open", "High", "Low", "Close"])
                if len(d):
                    d = d[d.index >= d.index[-1] - pd.Timedelta(days=CFG["CAL_DAYS"])]
                    out[s] = d
            except Exception:
                pass
    return out


def metrics(d):
    px = d["Close"].values.astype(float)
    n = len(px)
    if n < CFG["MIN_ROWS"]:
        return None
    rets = px[n - CFG["VOL_DAYS"]:] / px[n - CFG["VOL_DAYS"] - 1:-1] - 1
    vol = rets.std(ddof=1)
    if not vol:
        return None
    r3 = px[-1] / px[-1 - CFG["DAYS_3M"]] - 1
    r6 = px[-1] / px[-1 - CFG["DAYS_6M"]] - 1
    r12 = px[-1] / px[-1 - CFG["DAYS_12M"]] - 1
    ema = pd.Series(px).ewm(span=CFG["EMA_SPAN"], adjust=False).mean().iloc[-1]
    ema2 = pd.Series(px).ewm(span=CFG["EMA2_SPAN"], adjust=False).mean().iloc[-1]
    turnover = float((d["Close"] * d["Volume"].fillna(0)).tail(CFG["LIQ_DAYS"]).median() / 1e7)
    st = ha_supertrend(d, CFG["ST_ATR"], CFG["ST_MULT"])[1]
    return dict(r3=r3, ratio3=r3 / vol, aboveEma2=bool(px[-1] > ema2), turnover=turnover,
                stDaily="Positive" if st[-1] else "Negative",
                price=px[-1], r6=r6, r12=r12, vol=vol, chg1d=px[-1] / px[-2] - 1,
                ratio6=r6 / vol, ratio12=r12 / vol, aboveEma=bool(px[-1] > ema))


def z(a):
    a = np.array(a)
    sd = a.std()
    return (a - a.mean()) / sd if sd else a * 0


def nms(v):
    return 1 + v if v >= 0 else 1 / (1 - v)


def ha_supertrend(df, period, mult):
    """Heikin Ashi + Supertrend (Wilder ATR). लौटाता है (ha_close, bull सूची)."""
    o, h, l, c = (df[k].values.astype(float) for k in ("Open", "High", "Low", "Close"))
    n = len(c)
    hc = (o + h + l + c) / 4
    ho = np.empty(n)
    ho[0] = (o[0] + c[0]) / 2
    for i in range(1, n):
        ho[i] = (ho[i - 1] + hc[i - 1]) / 2
    hh, hl = np.maximum.reduce([h, ho, hc]), np.minimum.reduce([l, ho, hc])
    tr = hh - hl
    tr[1:] = np.maximum.reduce([tr[1:], abs(hh[1:] - hc[:-1]), abs(hl[1:] - hc[:-1])])
    bull, d, fu, fl, atr = [True] * n, 1, 0, 0, 0
    for i in range(period - 1, n):
        first = i == period - 1
        atr = tr[:period].mean() if first else (atr * (period - 1) + tr[i]) / period
        mid = (hh[i] + hl[i]) / 2
        bu, bl = mid + mult * atr, mid - mult * atr
        if first:
            fu, fl = bu, bl
        else:
            pc = hc[i - 1]
            fl = bl if (bl > fl or pc < fl) else fl
            fu = bu if (bu < fu or pc > fu) else fu
            if d == -1 and hc[i] > fu:
                d = 1
            elif d == 1 and hc[i] < fl:
                d = -1
        bull[i] = d == 1
    return hc, bull


def weekly_supertrend(idx):
    """NIFTY 500 साप्ताहिक, पिछली पूरी कैंडल से."""
    w = idx.resample("W-FRI").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    last = w.index[-1].date()
    if last > TODAY or (last == TODAY and NOW.hour < 16):
        w = w.iloc[:-1]
    bull = ha_supertrend(w, CFG["ST_ATR"], CFG["ST_MULT"])[1]
    flip = len(w) > 1 and bull[-1] and not bull[-2]
    info = dict(bull=bool(bull[-1]), bear=not bull[-1], flip=bool(flip),
                flipDays=(TODAY - w.index[-1].date()).days if flip else None,
                weekEnd=str(w.index[-1].date()))
    daily_bear = pd.Series([not x for x in bull], index=w.index).reindex(idx.index, method="ffill")
    return info, daily_bear.fillna(False).astype(bool).values


def dip_state(idx, bear):
    """Apps Script वाली Dip स्टेट-मशीन: NONE -> ARMED -> TRIGGERED."""
    c, dates = idx.Close, idx.index
    e400, fast, slow = (c.ewm(span=CFG[k], adjust=False).mean().values for k in ("DIP_EMA", "DIP_FAST", "DIP_SLOW"))
    low = idx.Low.values
    state, touch, sig = "NONE", None, None
    for i in range(min(CFG["DIP_EMA"], len(c) - 1), len(c)):
        if not bear[i]:
            state = "NONE"
        elif state != "TRIGGERED":
            if low[i] <= e400[i]:
                touch, state = i, "ARMED"
            if state == "ARMED":
                if (dates[i] - dates[touch]).days > CFG["DIP_ARM_DAYS"]:
                    state = "NONE"
                elif fast[i - 1] <= slow[i - 1] and fast[i] > slow[i]:
                    state, sig = "TRIGGERED", i
    out = dict(state=state, signalDate=None, daysSince=None, active=False, fresh=False)
    if state == "ARMED":
        out["touchDate"] = str(dates[touch].date())
    if state == "TRIGGERED":
        days = (TODAY - dates[sig].date()).days
        out.update(signalDate=str(dates[sig].date()), daysSince=days, active=True,
                   fresh=days <= CFG["DIP_FRESH_DAYS"])
    return out


def main():
    stocks = load_stocks()
    prices = fetch(list(stocks), "2y")
    rows, short, failed = [], [], [s for s in stocks if s not in prices]
    for s, px in prices.items():
        m = metrics(px)
        if m:
            m["stock"] = s
            rows.append(m)
        else:
            short.append(s)
    if not rows:
        raise SystemExit("कोई डेटा नहीं मिला")
    z3, z6, z12 = z([r["ratio3"] for r in rows]), z([r["ratio6"] for r in rows]), z([r["ratio12"] for r in rows])
    for i, r in enumerate(rows):
        r["wz"] = (CFG["W3"] * z3[i] + CFG["W6"] * z6[i] + CFG["W12"] * z12[i]) / (CFG["W3"] + CFG["W6"] + CFG["W12"])
        r["nms"] = nms(r["wz"])
    rows.sort(key=lambda r: -r["nms"])

    # इंडेक्स: साप्ताहिक Supertrend + Dip नियम
    idx = yf.download(CFG["INDEX"], period="5y", auto_adjust=False, progress=False)
    if isinstance(idx.columns, pd.MultiIndex):
        idx.columns = idx.columns.get_level_values(0)
    idx = idx.dropna()
    st, daily_bear = weekly_supertrend(idx)
    dip = dip_state(idx, daily_bear)
    data_date = idx.index[-1].date()                    # रन देर से हो तो भी सही ट्रेडिंग दिन
    rebalance = (data_date + dt.timedelta(days=7)).month != data_date.month
    flip_buy = bool(st["flip"] and st["flipDays"] is not None and st["flipDays"] <= CFG["FLIP_FRESH_DAYS"])
    st_bear = st["bear"] and not dip["active"]          # Dip-मोड में बेयर वाला नियम रुका रहता है
    buy_window = (not st_bear) and (rebalance or dip["fresh"] or flip_buy)

    with ThreadPoolExecutor(8) as ex:
        for r, m in zip(rows, ex.map(market_cap, [r["stock"] for r in rows])):
            r["mcap"] = m
    for i, r in enumerate(rows):
        r["rank"] = i + 1
        cand = r["rank"] <= CFG["TOP_BUY"] and r["aboveEma"]
        low_liq = r["turnover"] < CFG["MIN_TURNOVER_CR"]
        if st_bear:
            r["action"], r["note"] = "AVOID", "मार्केट फ़िल्टर बेयर: नई BUY बंद"
        elif cand and low_liq:
            r["action"], r["note"] = "OK", f"कम कारोबार ({CFG['MIN_TURNOVER_CR']} करोड़ से कम): नई BUY नहीं"
        elif cand and buy_window:
            r["action"], r["note"] = "BUY", "ख़ाली जगह हो तो खरीदें"
        elif cand:
            r["action"], r["note"] = "WATCH", f"रैंक 1-{CFG['TOP_BUY']} और EMA से ऊपर, BUY विंडो बंद"
        elif not r["aboveEma"]:
            r["action"], r["note"] = "EXIT", "100 EMA के नीचे: होल्ड हो तो उसी दिन SELL"
        elif r["rank"] > CFG["HOLD_UPTO"]:
            r["action"], r["note"] = "EXIT-RANK", f"रैंक {CFG['HOLD_UPTO']} से नीचे: होल्ड हो तो मंथली रिबैलेंस पर SELL"
        else:
            r["action"], r["note"] = "OK", f"रैंक {CFG['HOLD_UPTO']} तक: होल्ड हो तो HOLD"
    n_up = sum(1 for r in rows if r["aboveEma"])

    ma = [dict(n=n, pct=round(float(idx.Close.iloc[-1] / idx.Close.tail(n).mean() - 1) * 100, 2))
          for n in (20, 30, 50, 100, 200)]
    data = dict(
        cfg={k: CFG[k] for k in ("TOP_BUY", "HOLD_UPTO", "MAX_POSITIONS", "DIP_PCT", "MIN_TURNOVER_CR")},
        ma=ma,
        updated=NOW.strftime("%d-%m-%Y %H:%M IST"),
        market=dict(supertrend="BULL" if st["bull"] else "BEAR", weekEnd=st["weekEnd"], flip=st["flip"],
                    flipBuy=flip_buy, dip=dip, rebalance=rebalance, buyWindow=buy_window,
                    stBear=st_bear, indexClose=round(float(idx.Close.iloc[-1]), 2), pctAboveEma=round(100 * n_up / len(rows), 1)),
        counts=dict(total=len(stocks), scanned=len(rows), noData=failed, shortHistory=short),
        rows=[dict(rank=r["rank"], stock=r["stock"], sector=stocks[r["stock"]][0], cap=stocks[r["stock"]][1], mcap=r["mcap"], price=round(r["price"], 2), r3=round(r["r3"] * 100, 2), r6=round(r["r6"] * 100, 2),
                   aboveEma2=r["aboveEma2"], stDaily=r["stDaily"], turnover=round(r["turnover"], 1),
                   r12=round(r["r12"] * 100, 2), vol=round(r["vol"] * 100, 3), nms=round(r["nms"], 3),
                   aboveEma=r["aboveEma"], chg=round(r["chg1d"] * 100, 2), action=r["action"], note=r["note"])
              for r in rows],
    )
    json.dump(data, open("docs/data.json", "w"), ensure_ascii=False)
    print("OK", len(rows), "स्टॉक,", data["market"]["supertrend"], dip["state"])


if __name__ == "__main__":
    main()
