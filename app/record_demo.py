"""Record real requests and responses against a RUNNING API (evidence for the deployment).

  1. python run.py serve                 (in one terminal)
  2. python -m app.record_demo           (in another) -> reports/api_demo.md and api_demo.json

Sends: GET /, GET /health, three valid POST /predict requests (held-out customers from the
dashboard sample file, Churn removed), one invalid POST /predict, and one POST /predict/batch.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
SAMPLE = ROOT / "web" / "public" / "data" / "sample_customers.csv"


def records(n: int = 3) -> list[dict]:
    rows = pd.read_csv(SAMPLE, dtype=str, keep_default_na=False).head(n).to_dict("records")
    for r in rows:
        r["SeniorCitizen"] = int(r["SeniorCitizen"])
        r["tenure"] = int(r["tenure"])
        r["MonthlyCharges"] = float(r["MonthlyCharges"])
        r["TotalCharges"] = float(r["TotalCharges"]) if r["TotalCharges"].strip() else None
    return rows


def main() -> None:
    valid = records(3)
    invalid = dict(valid[0], customerID="DEMO-INVALID", Contract="Weekly", tenure=-3,
                   InternetService="No")
    calls = [("GET", "/", None, "Service description"),
             ("GET", "/health", None, "Health check")]
    calls += [("POST", "/predict", r, f"Valid input {i}") for i, r in enumerate(valid, 1)]
    calls += [("POST", "/predict", invalid, "Invalid input (unknown contract, negative tenure, "
                                            "internet add-ons inconsistent with no internet)"),
              ("POST", "/predict/batch", {"customers": valid, "rank_by": "priority",
                                          "capacity": 2}, "Batch ranking (extension)")]
    log, md = [], [f"# API demonstration: recorded requests and responses\n",
                   f"Recorded {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC} against `{BASE}` "
                   f"(`python run.py serve`, then `python -m app.record_demo`). The service had "
                   f"loaded `models/churn_model.joblib` once at startup.\n"]
    with httpx.Client(base_url=BASE, timeout=30) as client:
        for method, path, body, title in calls:
            resp = client.request(method, path, json=body)
            log.append({"title": title, "method": method, "path": path, "request": body,
                        "status": resp.status_code, "response": resp.json()})
            md.append(f"## {title}\n\n`{method} {path}` -> **HTTP {resp.status_code}**\n")
            if body is not None:
                md.append("Request body:\n```json\n" + json.dumps(body, indent=1) + "\n```\n")
            md.append("Response:\n```json\n" + json.dumps(resp.json(), indent=1) + "\n```\n")
    (ROOT / "reports" / "api_demo.json").write_text(json.dumps(log, indent=1) + "\n",
                                                     encoding="utf-8")
    (ROOT / "reports" / "api_demo.md").write_text("\n".join(md), encoding="utf-8")
    for entry in log:
        print(f"{entry['status']}  {entry['method']:4} {entry['path']:15} {entry['title']}")


if __name__ == "__main__":
    main()
