# Flipkart Gridlock Hackathon 2.0 — Traffic Demand Prediction

**Final Score: 89.84 / 100 (R² × 100)**  
**Platform:** HackerEarth  
**Problem:** Predict traffic demand for geohash locations across future timestamps

---

## Problem Statement

Given:
- **Day 48** — full-day demand data for all geohash-timestamp pairs
- **Day 49 anchor** — demand for timestamps 0:00–2:00 (early morning)

Predict demand for **Day 49** timestamps from **2:15 to 13:45** across all geohash locations.

Score = `max(0, 100 × R²)` on the held-out test set.

---

## Approach

### Core Insight
Day 49 demand closely mirrors Day 48 demand at the same (geohash, timestamp), scaled by each geohash's activity shift from Day 48 to Day 49.

```
demand_d49(g, t) ≈ demand_d48(g, t) × scale(g)
```

The `h0` feature (Day 48 demand at the same geohash and timestamp) is the dominant predictor.

---

### Feature Engineering

| Feature | Description |
|---|---|
| `h0` | Day 48 demand at same (geohash, timestamp) — primary signal |
| `geo_scale` | Ratio of Day 49 anchor mean to Day 48 anchor mean per geohash |
| `ols_pred` | Per-geohash OLS transfer: fit D49 = a×D48 + b from 9 anchor pairs |
| `temp_change_d48_to_d49` | Temperature change from Day 48 to Day 49 at same timestamp |
| `weather_changed_d48_to_d49` | Whether weather condition changed |
| `ts_weather_ratio` | Per-timestamp weather demand factor from Day 48 cross-section |
| `ts_temp_ratio` | Per-timestamp temperature elasticity |
| `ratio_model_pred` | Log-ratio model trained on anchor pairs with condition delta features |
| `rel_model_pred` | Relative demand model: ratio of Day 49 vs Day 48 conditions |
| Lag features | `hl8`, `hl16`, `hl20`, `hl24` — hour-lag demands from Day 48 |
| Slope/velocity | `d49_late_slope`, `d49_vel_extrap` — trend from anchor timestamps |

---

### Model Ensemble

| Model | Config |
|---|---|
| LightGBM | 7 seeds, `num_leaves=511`, trained on full features |
| LightGBM (sqrt target) | 3 seeds, target = sqrt(demand) for diversity |
| CatBoost | 5 seeds |
| ExtraTreesRegressor | 1 instance |
| RandomForestRegressor | 400 trees |
| **Stacking** | Ridge regression (positive=True, alpha=10) on val predictions |
| **Blend** | 100k random search over ensemble weights, best of Ridge vs random |

---

### Key Design Decisions

- **OLS per-geohash transfer** (2-parameter fit) outperforms simple ratio scaling
- **Condition delta features** (weather/temperature change Day 48 → Day 49) gave meaningful lift
- **Pure demand model** (no h0 signal) was tested (v10) but hurt performance — h0 dominance is real
- **Ridge stacking** with positive weights prevents negative ensemble contributions

---

## File Structure

```
flipkart hackathon final/
├── traffic_demand_final.py   # Main model script (best score: 89.84)
├── submission_final.csv      # Final submission file
└── README.md
```

> Dataset files (`train.csv`, `test.csv`) are excluded from this repo due to size.

---

## How to Run

```bash
# Install dependencies
pip install pandas numpy scikit-learn lightgbm catboost

# Place train.csv and test.csv in a dataset/ folder
# Run the model
python traffic_demand_final.py
```

Output: `submission_final.csv` with columns `[row_id, demand]`

---

## Results

| Version | Score |
|---|---|
| v4 (baseline) | 86.17 |
| v5 (Temperature + CatBoost) | 87.77 |
| v8 (Condition delta + Ratio model) | 89.56 |
| v9 (Cross-sectional + Relative model) | 89.76 |
| **final (7-seed LGB + RF + Ridge stack)** | **89.84** |

---

## Tech Stack

- Python 3.10+
- pandas, numpy
- scikit-learn (ExtraTrees, RandomForest, Ridge)
- LightGBM
- CatBoost
