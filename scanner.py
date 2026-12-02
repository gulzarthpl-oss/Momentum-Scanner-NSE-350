"""Momentum Scanner NSE: Apps Script के नियमों का Python संस्करण (Holdings के बिना).
रोज़ GitHub Actions चलाता है और docs/data.json लिखता है, जिसे docs/index.html दिखाता है."""
import json, datetime as dt
import numpy as np, pandas as pd, yfinance as yf

CFG = dict(
    TOP_BUY=20, HOLD_UPTO=50, DAYS_6M=126, DAYS_12M=252, VOL_DAYS=252, MIN_ROWS=254, EMA_SPAN=100,
    ST_ATR=9, ST_MULT=2, FLIP_FRESH_DAYS=3,
    DIP_EMA=400, DIP_FAST=6, DIP_SLOW=26, DIP_ARM_DAYS=90, DIP_FRESH_DAYS=7,
    INDEX="^CRSLDX",  # NIFTY 500 (Yahoo)
)
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
NOW = dt.datetime.now(IST)
TODAY = NOW.date()


def load_stocks():
    return [s.strip() for s in open("stocks.csv").read().split("\n")[1:] if s.strip()]


def fetch(symbols, period):
    out = {}
    for i in range(0, len(symbols), 50):
        part = symbols[i:i + 50]
        df = yf.download([s + ".NS" for s in part], period=period, auto_adjust=True,
                         group_by="ticker", progress=False, threads=True)
        for s in part:
            try:
                c = df[s + ".NS"]["Close"].dropna()
                if len(c):
                    out[s] = c
            except Exception:
                pass
    return out


def metrics(px):
    px = px.values.astype(float)
    n = len(px)
    if n < CFG["MIN_ROWS"]:
        return None
    rets = px[n - CFG["VOL_DAYS"]:] / px[n - CFG["VOL_DAYS"] - 1:-1] - 1
    vol = rets.std(ddof=1)
    if not vol:
        return None
    r6 = px[-1] / px[-1 - CFG["DAYS_6M"]] - 1
    r12 = px[-1] / px[-1 - CFG["DAYS_12M"]] - 1
    ema = pd.Series(px).ewm(span=CFG["EMA_SPAN"], adjust=False).mean().iloc[-1]
    return dict(price=px[-1], r6=r6, r12=r12, vol=vol, chg1d=px[-1] / px[-2] - 1,
                ratio6=r6 / vol, ratio12=r12 / vol, aboveEma=bool(px[-1] > ema))


def z(a):
    a = np.array(a)
    sd = a.std()
    return (a - a.mean()) / sd if sd else a * 0


def nms(v):
    return 1 + v if v >= 0 else 1 / (1 - v)


def weekly_supertrend(idx):
    """NIFTY 500: साप्ताहिक Heikin Ashi + Supertrend (ATR 9, गुणक 2), पिछली पूरी कैंडल से."""
    w = idx.resample("W-FRI").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    last = w.index[-1].date()
    if last > TODAY or (last == TODAY and NOW.hour < 16):   # चालू हफ़्ते की कैंडल अधूरी
        w = w.iloc[:-1]
    ha_c = (w.Open + w.High + w.Low + w.Close) / 4
    ha_o = ha_c.copy()
    ha_o.iloc[0] = (w.Open.iloc[0] + w.Close.iloc[0]) / 2
    for i in range(1, len(w)):
        ha_o.iloc[i] = (ha_o.iloc[i - 1] + ha_c.iloc[i - 1]) / 2
    ha_h = pd.concat([w.High, ha_o, ha_c], axis=1).max(axis=1)
    ha_l = pd.concat([w.Low, ha_o, ha_c], axis=1).min(axis=1)
    pc = ha_c.shift()
    tr = pd.concat([ha_h - ha_l, (ha_h - pc).abs(), (ha_l - pc).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / CFG["ST_ATR"], adjust=False).mean()
    hl2 = (ha_h + ha_l) / 2
    ub, lb = hl2 + CFG["ST_MULT"] * atr, hl2 - CFG["ST_MULT"] * atr
    fu, fl, bull = ub.copy(), lb.copy(), [True] * len(w)
    for i in range(1, len(w)):
        fu.iloc[i] = ub.iloc[i] if (ub.iloc[i] < fu.iloc[i - 1] or ha_c.iloc[i - 1] > fu.iloc[i - 1]) else fu.iloc[i - 1]
        fl.iloc[i] = lb.iloc[i] if (lb.iloc[i] > fl.iloc[i - 1] or ha_c.iloc[i - 1] < fl.iloc[i - 1]) else fl.iloc[i - 1]
        if bull[i - 1]:
            bull[i] = not (ha_c.iloc[i] < fl.iloc[i])
        else:
            bull[i] = ha_c.iloc[i] > fu.iloc[i]
    flip = len(w) > 1 and bull[-1] and not bull[-2]
    flip_days = (TODAY - w.index[-1].date()).days if flip else None
    return dict(bull=bool(bull[-1]), bear=not bull[-1], flip=bool(flip), flipDays=flip_days,
                weekEnd=str(w.index[-1].date()))


def dip_state(idx, st_bear):
    c = idx.Close
    e400 = c.ewm(span=CFG["DIP_EMA"], adjust=False).mean()
    fast = c.ewm(span=CFG["DIP_FAST"], adjust=False).mean()
    slow = c.ewm(span=CFG["DIP_SLOW"], adjust=False).mean()
    touched = (idx.Low <= e400).values
    cross = ((fast > slow) & (fast.shift() <= slow.shift())).values
    dates = idx.index
    cutoff = pd.Timestamp(TODAY - dt.timedelta(days=CFG["DIP_ARM_DAYS"]))
    ti = [i for i in range(len(dates)) if touched[i] and dates[i].tz_localize(None) >= cutoff] if dates.tz is not None \
        else [i for i in range(len(dates)) if touched[i] and dates[i] >= cutoff]
    if not ti:
        return dict(state="NONE", signalDate=None, daysSince=None, active=False, fresh=False)
    t = ti[-1]
    sig = next((i for i in range(t, len(dates)) if cross[i]), None)
    if sig is None:
        return dict(state="ARMED", touchDate=str(dates[t].date()), signalDate=None, daysSince=None, active=False, fresh=False)
    days = (TODAY - dates[sig].date()).days
    return dict(state="TRIGGERED", touchDate=str(dates[t].date()), signalDate=str(dates[sig].date()),
                daysSince=days, active=bool(st_bear), fresh=bool(st_bear and days <= CFG["DIP_FRESH_DAYS"]))


def main():
    stocks = load_stocks()
    prices = fetch(stocks, "2y")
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
    z6, z12 = z([r["ratio6"] for r in rows]), z([r["ratio12"] for r in rows])
    for i, r in enumerate(rows):
        r["wz"] = 0.5 * z6[i] + 0.5 * z12[i]
        r["nms"] = nms(r["wz"])
    rows.sort(key=lambda r: -r["nms"])

    # इंडेक्स: साप्ताहिक Supertrend + Dip नियम
    idx = yf.download(CFG["INDEX"], period="6y", auto_adjust=True, progress=False)
    if isinstance(idx.columns, pd.MultiIndex):
        idx.columns = idx.columns.get_level_values(0)
    idx = idx.dropna()
    st = weekly_supertrend(idx)
    dip = dip_state(idx, st["bear"])
    nxt = TODAY + dt.timedelta(days=7)
    rebalance = nxt.month != TODAY.month
    flip_buy = bool(st["flip"] and st["flipDays"] is not None and st["flipDays"] <= CFG["FLIP_FRESH_DAYS"])
    st_bear = st["bear"] and not dip["active"]          # Dip-मोड में बेयर वाला नियम रुका रहता है
    buy_window = (not st_bear) and (rebalance or dip["fresh"] or flip_buy)

    for i, r in enumerate(rows):
        r["rank"] = i + 1
        cand = r["rank"] <= CFG["TOP_BUY"] and r["aboveEma"]
        if st_bear:
            r["action"], r["note"] = "AVOID", "मार्केट फ़िल्टर बेयर: नई BUY बंद"
        elif cand and buy_window:
            r["action"], r["note"] = "BUY", "ख़ाली जगह हो तो खरीदें"
        elif cand:
            r["action"], r["note"] = "WATCH", "रैंक 1-20 और EMA से ऊपर, BUY विंडो बंद"
        elif not r["aboveEma"]:
            r["action"], r["note"] = "EXIT", "100 EMA के नीचे: होल्ड हो तो उसी दिन SELL"
        elif r["rank"] > CFG["HOLD_UPTO"]:
            r["action"], r["note"] = "EXIT-RANK", "रैंक 50 से नीचे: होल्ड हो तो मंथली रिबैलेंस पर SELL"
        else:
            r["action"], r["note"] = "OK", "रैंक 21-50: होल्ड हो तो HOLD"
    n_up = sum(1 for r in rows if r["aboveEma"])

    data = dict(
        updated=NOW.strftime("%d-%m-%Y %H:%M IST"),
        market=dict(supertrend="BULL" if st["bull"] else "BEAR", weekEnd=st["weekEnd"], flip=st["flip"],
                    flipBuy=flip_buy, dip=dip, rebalance=rebalance, buyWindow=buy_window,
                    stBear=st_bear, indexClose=round(float(idx.Close.iloc[-1]), 2), pctAboveEma=round(100 * n_up / len(rows), 1)),
        counts=dict(total=len(stocks), scanned=len(rows), noData=failed, shortHistory=short),
        rows=[dict(rank=r["rank"], stock=r["stock"], price=round(r["price"], 2), r6=round(r["r6"] * 100, 2),
                   r12=round(r["r12"] * 100, 2), vol=round(r["vol"] * 100, 3), nms=round(r["nms"], 3),
                   aboveEma=r["aboveEma"], chg=round(r["chg1d"] * 100, 2), action=r["action"], note=r["note"])
              for r in rows],
    )
    json.dump(data, open("docs/data.json", "w"), ensure_ascii=False)
    print("OK", len(rows), "स्टॉक,", data["market"]["supertrend"], dip["state"])


if __name__ == "__main__":
    main()
