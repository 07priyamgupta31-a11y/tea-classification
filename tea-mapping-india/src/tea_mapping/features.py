"""Feature names, feature groups and the selected 20 (names match the pool columns)."""

BASE = [
    "B2", "B3", "B4", "B5", "B8", "B11", "B12",
    "NDVI", "NDMI", "NDRE", "EVI",
    "NDVI_p10", "NDVI_p50", "NDVI_p90", "NDVI_stdDev", "NDVI_amp",
    "NDVI_m1", "NDVI_m3", "NDVI_m5", "NDVI_m7", "NDVI_m9", "NDVI_m11",
    "B8_contrast", "B8_ent", "B8_idm", "B8_var",
    "VV_med", "VH_med", "VV_std", "VH_std", "VH_VV",
    "canopy_h",
]
HARMONICS = [f"H_{b}_{t}" for b in ("NDVI", "VH", "VV")
             for t in ("c", "a1", "b1", "a2", "b2", "amp1", "rmse")]
ALL_53 = BASE + HARMONICS          # 32 + 21
ALL_52 = [f for f in ALL_53 if f != "NDVI_p50"]   # NDVI_p50 is identical to NDVI

SELECTED_20 = [
    "B8_var", "B2", "B5", "H_VV_c", "B12", "NDVI_m9", "B8_contrast", "canopy_h", "B11",
    "H_NDVI_b1", "NDVI_p90", "B3", "VV_med", "NDVI_m1", "B8", "NDVI_m11",
    "H_NDVI_a1", "H_VH_c", "H_NDVI_b2", "H_NDVI_amp1",
]

# columns in the pool that are NOT model inputs
NOT_FEATURES = ["system:index", "class", "region", "block", "year", "poly_id", "uid",
                "NDVI_nobs", "cell", "dset", "grp", ".geo"]

NDVI_PERCENTILES = ["NDVI_p10", "NDVI_p50", "NDVI_p90", "NDVI_stdDev", "NDVI_amp"]
NDVI_MONTHLY = ["NDVI_m1", "NDVI_m3", "NDVI_m5", "NDVI_m7", "NDVI_m9", "NDVI_m11"]
SENTINEL1 = ["VV_med", "VH_med", "VV_std", "VH_std", "VH_VV"] + \
            [f for f in HARMONICS if f.startswith(("H_VH", "H_VV"))]

GROUPS = {
    "canopy_height": ["canopy_h"],
    "harmonics": HARMONICS,
    "sentinel1": SENTINEL1,
    "ndvi_monthly_only": NDVI_PERCENTILES,      # drop percentiles, keep monthly
    "ndvi_percentiles_only": NDVI_MONTHLY,      # drop monthly, keep percentiles
}

assert len(ALL_53) == 53 and len(set(ALL_53)) == 53
assert len(SELECTED_20) == 20 and set(SELECTED_20) <= set(ALL_53)
