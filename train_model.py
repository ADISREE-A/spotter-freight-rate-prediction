from pathlib import Path
import json
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
MODELS = ROOT / "models"
OUT.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

train = pd.read_csv(DATA / "train_test.csv")
validation = pd.read_csv(DATA / "validation.csv")
template = pd.read_csv(DATA / "validation_predictions_template.csv")
december = pd.read_csv(DATA / "december_chart_inputs.csv")

city_parts = []
for city_col, lat_col, lon_col in [("pickup","pickup_lat","pickup_lon"),("delivery","delivery_lat","delivery_lon")]:
    part = train[[city_col,lat_col,lon_col]].drop_duplicates().copy()
    part.columns = ["city","lat","lon"]
    city_parts.append(part)
city_coords = pd.concat(city_parts).groupby("city")[["lat","lon"]].mean()

def make_features(frame):
    x = frame.copy()
    x["date"] = pd.to_datetime(x["date"], errors="coerce")
    x["month"] = x["date"].dt.month
    x["dayofweek"] = x["date"].dt.dayofweek
    x["dayofyear"] = x["date"].dt.dayofyear
    x["weekofyear"] = x["date"].dt.isocalendar().week.astype(int)
    x["month_sin"] = np.sin(2*np.pi*x["month"]/12)
    x["month_cos"] = np.cos(2*np.pi*x["month"]/12)
    x["dow_sin"] = np.sin(2*np.pi*x["dayofweek"]/7)
    x["dow_cos"] = np.cos(2*np.pi*x["dayofweek"]/7)
    x["weight_missing"] = x["weight"].isna().astype(int)
    x["weight"] = pd.to_numeric(x["weight"], errors="coerce").abs()
    x["weight_abs"] = x["weight"]
    x["route"] = x["pickup"].astype(str) + "__" + x["delivery"].astype(str)
    for side in ["pickup","delivery"]:
        lat_col, lon_col = side+"_lat", side+"_lon"
        lat = x[side].map(city_coords["lat"])
        lon = x[side].map(city_coords["lon"])
        if lat_col in x.columns:
            lat = pd.to_numeric(x[lat_col], errors="coerce").fillna(lat)
        if lon_col in x.columns:
            lon = pd.to_numeric(x[lon_col], errors="coerce").fillna(lon)
        x[side+"_lat_city"], x[side+"_lon_city"] = lat, lon
    x["lat_delta"] = x["delivery_lat_city"] - x["pickup_lat_city"]
    x["lon_delta"] = x["delivery_lon_city"] - x["pickup_lon_city"]
    lat1, lat2 = np.radians(x["pickup_lat_city"]), np.radians(x["delivery_lat_city"])
    dlat, dlon = lat2-lat1, np.radians(x["lon_delta"])
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    x["haversine_km"] = 6371*2*np.arcsin(np.sqrt(np.clip(a,0,1)))
    x["date_ordinal"] = (x["date"]-pd.Timestamp("2025-01-01")).dt.days
    cols = ["pickup","delivery","equipment","route","distance","weight","weight_abs","weight_missing",
            "month","dayofweek","dayofyear","weekofyear","month_sin","month_cos","dow_sin","dow_cos",
            "pickup_lat_city","pickup_lon_city","delivery_lat_city","delivery_lon_city","lat_delta",
            "lon_delta","haversine_km","date_ordinal"]
    return x[cols]

train["date"] = pd.to_datetime(train["date"])
dev = train[train["date"] < "2025-10-01"].copy()
holdout = train[train["date"] >= "2025-10-01"].copy()
cat_cols = ["pickup","delivery","equipment","route"]
X_dev, X_hold = make_features(dev), make_features(holdout)

validator = CatBoostRegressor(iterations=1000, depth=8, learning_rate=0.05, loss_function="RMSE",
                              eval_metric="MAE", random_seed=42, l2_leaf_reg=5, verbose=False)
validator.fit(X_dev, dev["posted_rate"], cat_features=cat_cols,
              eval_set=(X_hold,holdout["posted_rate"]), early_stopping_rounds=100, verbose=False)
hold_pred = validator.predict(X_hold)
mae = mean_absolute_error(holdout["posted_rate"],hold_pred)
rmse = mean_squared_error(holdout["posted_rate"],hold_pred)**0.5
r2 = r2_score(holdout["posted_rate"],hold_pred)
iterations = max(1,validator.best_iteration_+1)

final_model = CatBoostRegressor(iterations=iterations, depth=8, learning_rate=0.05, loss_function="RMSE",
                                random_seed=42, l2_leaf_reg=5, verbose=False)
final_model.fit(make_features(train),train["posted_rate"],cat_features=cat_cols,verbose=False)
final_model.save_model(str(MODELS/"freight_rate_catboost.cbm"))

val_pred = final_model.predict(make_features(validation))
if list(template.columns) != ["load_id","predicted_rate"]:
    raise ValueError("Prediction template must have load_id,predicted_rate columns")
if len(template) != 12000 or template["load_id"].duplicated().any():
    raise ValueError("Unexpected validation template IDs")
pred_map = dict(zip(validation["load_id"].astype(str),val_pred))
result = template[["load_id"]].copy()
result["predicted_rate"] = result["load_id"].astype(str).map(pred_map)
if result["predicted_rate"].isna().any() or (result["predicted_rate"]<=0).any():
    raise ValueError("Missing or non-positive validation prediction")
result.to_csv(OUT/"validation_predictions.csv",index=False)

dec_result = december.copy()
dec_result["predicted_rate"] = final_model.predict(make_features(december))
dec_result = dec_result[["pickup","delivery","distance","equipment","weight","date","predicted_rate"]]
dec_result.to_csv(OUT/"december_chart_inputs_completed.csv",index=False)

metadata = {"model":"CatBoostRegressor","iterations":int(iterations),"depth":8,"learning_rate":0.05,
            "random_seed":42,"validation_split":"Train January-September; hold out October 2025",
            "holdout_mae":float(mae),"holdout_rmse":float(rmse),"holdout_r2":float(r2)}
(OUT/"metrics.json").write_text(json.dumps(metadata,indent=2))
print(json.dumps(metadata,indent=2))
print("Created outputs/validation_predictions.csv and outputs/december_chart_inputs_completed.csv")
