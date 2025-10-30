import os
import time
import json
import math
import statistics as stats
from typing import Dict, List, Tuple

import requests
import pandas as pd
import matplotlib.pyplot as plt  # seaborn NOT required

# --------- CONFIG ---------
API_BASE = os.getenv("API_BASE", "http://ece444-pra5.us-east-1.elasticbeanstalk.com")

# Endpoint paths
PREDICT_URL = f"{API_BASE}/predict"

# Four test inputs (2 fake, 2 real)
TEST_CASES: Dict[str, str] = {
    "fake_1": "Scientists confirm the Moon is made of cheese",
    "fake_2": "Government to ban water starting tomorrow, sources say",
    "real_1": "Trump says South Korea can build nuclear-powered submarines in US",
    "real_2": "US set to speed up approval for some generic drugs in blow to Big Pharma",
}

# Number of calls per test case
N_CALLS = 100

# Warmup calls per case (not logged)
WARMUP = 3

# Timeout for each request (seconds)
REQ_TIMEOUT = 5.0
# --------------------------


def call_predict(session: requests.Session, message: str) -> Tuple[float, float, float, int, str]:
    """
    Call POST /predict. Returns:
        (t_start, t_end, latency_ms, status_code, label_or_error)
    """
    t0 = time.perf_counter_ns()
    try:
        res = session.post(
            PREDICT_URL,
            json={"message": message},
            timeout=REQ_TIMEOUT,
            headers={"Content-Type": "application/json"},
        )
        t1 = time.perf_counter_ns()
        latency_ms = (t1 - t0) / 1_000_000.0
        if res.ok:
            data = res.json()
            label = str(data.get("label"))
            return (t0, t1, latency_ms, res.status_code, label)
        else:
            # Non-200 still gets a row (to keep exactly N per case)
            try:
                err = res.json().get("error", res.text)
            except Exception:
                err = res.text
            return (t0, t1, latency_ms, res.status_code, f"ERROR: {err}")
    except Exception as e:
        t1 = time.perf_counter_ns()
        latency_ms = (t1 - t0) / 1_000_000.0
        # Network/timeout/etc. still counts as a row
        return (t0, t1, latency_ms, -1, f"EXCEPTION: {e}")


def run_case(session: requests.Session, case_name: str, message: str) -> List[dict]:
    # Warmup (not recorded)
    for _ in range(WARMUP):
        try:
            session.post(PREDICT_URL, json={"message": message}, timeout=REQ_TIMEOUT)
        except Exception:
            pass

    rows: List[dict] = []
    for i in range(N_CALLS):
        t0, t1, latency_ms, status, label_or_err = call_predict(session, message)
        rows.append({
            "case": case_name,
            "iter": i + 1,
            "t_start_ns": t0,
            "t_end_ns": t1,
            "latency_ms": latency_ms,
            "status_code": status,
            "result": label_or_err,
        })
    return rows


def main():
    print(f"Target endpoint: {PREDICT_URL}")
    s = requests.Session()

    all_rows: List[dict] = []
    for case, text in TEST_CASES.items():
        print(f"Running case '{case}' with {N_CALLS} calls...")
        rows = run_case(s, case, text)
        all_rows.extend(rows)

    # DataFrame & CSV
    df = pd.DataFrame(all_rows)
    # Ensure exactly N_CALLS rows per case
    counts = df.groupby("case")["iter"].count().to_dict()
    print("Rows per case:", counts)

    csv_path = "latency_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"Wrote {csv_path} ({len(df)} rows)")

    # Averages (only successful responses 2xx)
    print("\nAverage latency per case (ms):")
    avgs = {}
    for case, group in df.groupby("case"):
        ok_lat = group.loc[(group["status_code"] >= 200) & (group["status_code"] < 300), "latency_ms"]
        if len(ok_lat) > 0:
            avg = float(ok_lat.mean())
        else:
            avg = math.nan
        avgs[case] = avg
        print(f"  {case}: {avg:.3f} ms" if not math.isnan(avg) else f"  {case}: NaN (no 2xx responses)")

    # Boxplot (successful responses only)
    plt.figure()
    data = []
    labels = []
    for case, group in df.groupby("case"):
        ok_lat = group.loc[(group["status_code"] >= 200) & (group["status_code"] < 300), "latency_ms"].tolist()
        if ok_lat:
            data.append(ok_lat)
            labels.append(case)
    if data:
        plt.boxplot(data, labels=labels, showmeans=True)
        plt.ylabel("Latency (ms)")
        plt.title("API Latency by Test Case (successful responses)")
        plt.tight_layout()
        plot_path = "latency_boxplot.png"
        plt.savefig(plot_path, dpi=150)
        print(f"Saved {plot_path}")
    else:
        print("No successful responses to plot; skipped boxplot.")

    # Also save the averages as JSON 
    with open("latency_averages.json", "w") as f:
        json.dump(avgs, f, indent=2)
        print("Saved latency_averages.json")


if __name__ == "__main__":
    main()
