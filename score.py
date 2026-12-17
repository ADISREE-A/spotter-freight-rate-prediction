from __future__ import annotations
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EXPECTED_ROWS = 12_000
EXPECTED_IDS = {f"TE-{i:06d}" for i in range(1, EXPECTED_ROWS+1)}
DECEMBER_DATES = pd.date_range("2025-12-01","2025-12-31",freq="D")
FIXED_PICKUP, FIXED_DELIVERY = "Lexington","Fort Wayne"
FIXED_DISTANCE, FIXED_EQUIPMENT, FIXED_WEIGHT = 360.0,"Dry Van",32000.0

def fail(message):
    raise SystemExit(f"ERROR: {message}")

def read_csv(path,label):
    if not path.is_file(): fail(f"{label} file not found: {path}")
    try: return pd.read_csv(path)
    except Exception as exc: fail(f"could not read {label}: {exc}")

def numeric_series(frame,column,label):
    values=pd.to_numeric(frame[column],errors="coerce")
    if values.isna().any() or not np.isfinite(values).all(): fail(f"{label} contains invalid {column} values")
    return values.astype(float)

def validate_predictions(p):
    if list(p.columns)!=["load_id","predicted_rate"]: fail("predictions must contain exactly two columns in this order: load_id,predicted_rate")
    if len(p)!=EXPECTED_ROWS: fail(f"predictions must contain exactly {EXPECTED_ROWS:,} rows")
    if p["load_id"].isna().any() or p["load_id"].duplicated().any(): fail("predictions contains missing or duplicate load_id values")
    ids=set(p["load_id"].astype(str))
    if ids!=EXPECTED_IDS: fail(f"prediction IDs do not match validation set (missing={len(EXPECTED_IDS-ids)}, extra={len(ids-EXPECTED_IDS)})")
    rates=numeric_series(p,"predicted_rate","predictions")
    if (rates<=0).any(): fail("predictions contains non-positive predicted_rate values")

def validate_december(frame):
    columns=["pickup","delivery","distance","equipment","weight","date","predicted_rate"]
    if list(frame.columns)!=columns: fail("December predictions must keep original seven columns and order")
    result=frame.copy()
    result["date"]=pd.to_datetime(result["date"],errors="coerce")
    if result["date"].isna().any(): fail("December predictions contains invalid dates")
    result["distance"]=numeric_series(result,"distance","December predictions")
    result["weight"]=numeric_series(result,"weight","December predictions")
    result["predicted_rate"]=numeric_series(result,"predicted_rate","December predictions")
    if result["date"].duplicated().any(): fail("December predictions contains duplicate dates")
    if len(result)!=31 or set(result["date"])!=set(DECEMBER_DATES): fail("December predictions must contain one row for every day from 2025-12-01 to 2025-12-31")
    if not result["pickup"].eq(FIXED_PICKUP).all(): fail(f"December pickup must be {FIXED_PICKUP} for all rows")
    if not result["delivery"].eq(FIXED_DELIVERY).all(): fail(f"December delivery must be {FIXED_DELIVERY} for all rows")
    if not np.isclose(result["distance"],FIXED_DISTANCE).all(): fail(f"December distance must be {FIXED_DISTANCE:g} for all rows")
    if not result["equipment"].eq(FIXED_EQUIPMENT).all(): fail(f"December equipment must be {FIXED_EQUIPMENT} for all rows")
    if not np.isclose(result["weight"],FIXED_WEIGHT).all(): fail(f"December weight must be {FIXED_WEIGHT:g} for all rows")
    if (result["predicted_rate"]<=0).any(): fail("December predicted_rate values must be positive")
    return result.sort_values("date")

def save_chart(december,output):
    fig,ax=plt.subplots(figsize=(10.8,4.8),dpi=180)
    color="#064A56"
    ax.plot(december["date"],december["predicted_rate"],color=color,linewidth=2.6,marker="o",markersize=3.2)
    floor=float(december["predicted_rate"].min())
    ax.fill_between(december["date"],december["predicted_rate"],floor-max(10.0,floor*0.02),color=color,alpha=0.08)
    ax.set_title("Candidate: December 2025 Predicted Load Rate",loc="left",fontsize=15,fontweight="bold",pad=12)
    ax.set_ylabel("Predicted rate ($)")
    ax.grid(axis="y",color="#D9E2E4",linewidth=0.8)
    ax.spines[["top","right"]].set_visible(False)
    ax.spines[["left","bottom"]].set_color("#9DAFB3")
    ax.tick_params(axis="x",rotation=35)
    ax.text(0,-0.40,"Fixed inputs: Lexington to Fort Wayne | 360 miles | Dry Van | 32,000 lb | only date changes",
            transform=ax.transAxes,fontsize=9.5,color="#455A60")
    fig.tight_layout(rect=(0,0.12,1,1))
    fig.savefig(output,bbox_inches="tight")
    plt.close(fig)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--predictions",required=True)
    parser.add_argument("--december-predictions",required=True)
    parser.add_argument("--output-dir",default="scorer_results")
    args=parser.parse_args()
    validate_predictions(read_csv(Path(args.predictions),"predictions"))
    dec=validate_december(read_csv(Path(args.december_predictions),"December predictions"))
    out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
    chart=out/"candidate_december.png"; save_chart(dec,chart)
    print(f"Validated {EXPECTED_ROWS:,} final predictions.")
    print("Validated 31 fixed December predictions.")
    print(f"Created chart: {chart}")
    print("Final validation metrics are calculated by Spotter after submission.")
if __name__=="__main__": main()
