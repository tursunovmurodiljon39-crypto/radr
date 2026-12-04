"""Data-mining part: KPIs, aggregations, outliers, clustering, demo data."""
from __future__ import annotations

import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from validator import region_name

LETTERS = "ABCDEFHKLMNPRSTUVXY"


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Add parsed datetime + hour columns."""
    d = df.copy()
    d["dt"] = pd.to_datetime(d["datetime"], errors="coerce")
    d["hour"] = d["dt"].dt.hour
    return d


def kpis(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"total": 0, "unique": 0, "violations": 0, "avg_speed": 0.0}
    sp = df["speed"].dropna()
    return {"total": len(df), "unique": df["plate"].nunique(),
            "violations": int(df["violation"].sum()),
            "avg_speed": float(sp.mean()) if len(sp) else 0.0}


def top_plates(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    return (df.groupby("plate").size().sort_values(ascending=False).head(n)
            .rename("count").reset_index())


def repeat_offenders(df: pd.DataFrame) -> pd.DataFrame:
    v = df[df["violation"] == 1]
    g = v.groupby("plate").agg(violations=("id", "count"), max_speed=("speed", "max"),
                               avg_speed=("speed", "mean")).reset_index()
    return g[g["violations"] > 1].sort_values("violations", ascending=False)


def speed_outliers(df: pd.DataFrame, method: str = "iqr") -> pd.DataFrame:
    """Flag unusual speeds using IQR (default) or z-score."""
    d = df.dropna(subset=["speed"])
    if len(d) < 8:
        return d.iloc[0:0]
    s = d["speed"]
    if method == "zscore":
        z = (s - s.mean()) / (s.std() or 1)
        return d[z.abs() > 3]
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return d[(s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)]


def cluster_vehicles(df: pd.DataFrame, k: int = 3):
    """KMeans on (speed, hour). Returns (df_with_cluster, summary_df) or (None, None)."""
    d = prepare(df).dropna(subset=["speed", "hour"])
    if len(d) < max(k * 3, 10):
        return None, None
    X = StandardScaler().fit_transform(d[["speed", "hour"]])
    d = d.copy()
    d["cluster"] = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X)
    summary = (d.groupby("cluster").agg(vehicles=("id", "count"), avg_speed=("speed", "mean"),
                                        avg_hour=("hour", "mean"),
                                        violations=("violation", "sum")).round(1).reset_index())
    return d, summary


# ---------- demo data ----------
def _fake_plate(code: str) -> str:
    L = lambda: random.choice(LETTERS)
    if random.random() < 0.6:
        return f"{code}{L()}{random.randint(100, 999)}{L()}{L()}"
    return f"{code}{random.randint(100, 999)}{L()}{L()}{L()}"


def generate_demo(n: int = 200, seed: int | None = None) -> pd.DataFrame:
    """Create n realistic fake records (rush hours, some repeat speeders)."""
    rng = random.Random(seed)
    random.seed(seed)
    codes = ["01", "01", "01", "10", "30", "40", "50", "60", "70", "80", "90", "25"]
    plates = [_fake_plate(rng.choice(codes)) for _ in range(max(n // 3, 20))]
    speeders = rng.sample(plates, 6)
    places = ["Amir Temur ko'chasi", "Mustaqillik shoh ko'chasi", "Ring road (TKAD)",
              "Buxoro yo'li", "Samarqand yo'li"]
    hour_w = [1, 1, 1, 1, 1, 2, 4, 8, 10, 7, 5, 5, 6, 6, 5, 5, 7, 10, 9, 6, 4, 3, 2, 1]
    now, rows = datetime.now(), []
    for _ in range(n):
        plate = rng.choice(plates)
        hour = rng.choices(range(24), weights=hour_w)[0]
        day = now - timedelta(days=rng.randint(0, 13))
        dt = day.replace(hour=hour, minute=rng.randint(0, 59), second=rng.randint(0, 59))
        limit = rng.choice([60, 60, 70, 80, 90])
        speed = rng.gauss(limit - 5, 10)
        if plate in speeders and rng.random() < 0.7:
            speed = limit + rng.uniform(10, 40)
        speed = round(max(15, speed), 1)
        rows.append({"plate": plate, "region": region_name(plate),
                     "datetime": dt.strftime("%Y-%m-%d %H:%M:%S"),
                     "location": rng.choice(places), "speed": speed, "speed_limit": limit,
                     "violation": int(speed > limit),
                     "confidence": round(rng.uniform(0.7, 0.99), 2), "image_path": ""})
    return pd.DataFrame(rows)
