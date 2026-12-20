"""Hard-negative mining helpers: thin mined candidates, write review circles, read the verdicts.

Workflow (see docs/hard_negative_mining.md):
  1. gee/09_mine_candidates.js  -> Drive CSV of high-tea-probability points (outside labelled polygons)
  2. make-review                -> data/review/candidates.geojson (circles, verdict empty)
  3. YOU review each circle in imagery and fill 'verdict' (nontea / tea / unsure) in QGIS
  4. summarise-review           -> counts per zone and verdict; upload the reviewed GeoJSON as an asset
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

EARTH_R = 6371008.8


def _lonlat(geo):
    """'.geo' column holds a GeoJSON point string."""
    c = json.loads(geo)["coordinates"]
    return c[0], c[1]


def haversine_m(lon1, lat1, lon2, lat2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dl = p2 - p1, np.radians(lon2) - np.radians(lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_R * np.arcsin(np.sqrt(a))


def thin(df, per_zone=60, min_dist_m=500, p_min=0.6):
    """Keep the highest-probability points per zone, at least min_dist_m apart."""
    df = df.copy()
    if "lon" not in df:
        ll = df[".geo"].map(_lonlat)
        df["lon"], df["lat"] = ll.map(lambda t: t[0]), ll.map(lambda t: t[1])
    keep = []
    for zone, g in df[df.p >= p_min].sort_values("p", ascending=False).groupby("zone"):
        sel = []
        for _, r in g.iterrows():
            if len(sel) >= per_zone:
                break
            if all(haversine_m(r.lon, r.lat, s.lon, s.lat) >= min_dist_m for s in sel):
                sel.append(r)
        keep += sel
    out = pd.DataFrame(keep).reset_index(drop=True)
    out.insert(0, "cand_id", [f"c{i + 1:04d}" for i in range(len(out))])
    return out


def circle(lon, lat, radius_m=100, n=24):
    dlat = radius_m / 111320.0
    dlon = radius_m / (111320.0 * math.cos(math.radians(lat)))
    pts = [[lon + dlon * math.cos(2 * math.pi * k / n), lat + dlat * math.sin(2 * math.pi * k / n)]
           for k in range(n)]
    return [pts + [pts[0]]]


def to_geojson(cands, radius_m=100):
    feats = []
    for _, r in cands.iterrows():
        props = {"cand_id": r.cand_id, "zone": r.zone, "mode": r.get("mode", ""),
                 "p": round(float(r.p), 3), "lulc": int(r.lulc) if "lulc" in r and pd.notna(r.lulc) else None,
                 "verdict": ""}
        feats.append({"type": "Feature", "properties": props,
                      "geometry": {"type": "Polygon", "coordinates": circle(r.lon, r.lat, radius_m)}})
    return {"type": "FeatureCollection", "features": feats}


def summarise_review(geojson_path):
    gj = json.load(open(geojson_path))
    rows = [f["properties"] for f in gj["features"]]
    df = pd.DataFrame(rows)
    df["verdict"] = df["verdict"].fillna("").replace("", "unreviewed")
    return df.pivot_table(index=["zone", "mode"], columns="verdict", values="cand_id",
                          aggfunc="count", fill_value=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make-review")
    m.add_argument("csv", nargs="+", help="mining_points CSV(s) exported from Drive")
    m.add_argument("--per-zone", type=int, default=60)
    m.add_argument("--min-dist-m", type=float, default=500)
    m.add_argument("--p-min", type=float, default=0.6)
    m.add_argument("--radius-m", type=float, default=100)
    m.add_argument("--out", default="data/review")
    s = sub.add_parser("summarise-review"); s.add_argument("geojson")
    a = ap.parse_args()
    if a.cmd == "make-review":
        df = pd.concat([pd.read_csv(c) for c in a.csv], ignore_index=True)
        cands = thin(df, a.per_zone, a.min_dist_m, a.p_min)
        out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
        cands.to_csv(out / "candidates.csv", index=False)
        json.dump(to_geojson(cands, a.radius_m), open(out / "candidates.geojson", "w"))
        print(cands.groupby("zone").size().to_string())
        print("wrote", out / "candidates.geojson", "- fill 'verdict' with nontea / tea / unsure")
    else:
        print(summarise_review(a.geojson).to_string())


if __name__ == "__main__":
    main()
