"""Single entry point for training, inference, serving and tests (run from the project root).

  python run.py predict [--input FILE] [--output FILE] [--capacity N] [--rank-by risk|priority]
        Inference with the saved model: validate, score and rank customers from a CSV
        (default: data/raw sample of held-out customers used by the dashboard).
  python run.py serve [--port 8000]
        Start the FastAPI service (loads the saved model once).
  python run.py test
        Run the pytest suite.
  python run.py train
        Reproduce the analysis: data audit -> CV model comparison and selection (freezes the
        model, ~7-10 min) -> Markdown reports. Does NOT touch the test split.
  python run.py evaluate
        One-shot test-set evaluation of the frozen model. Refuses to run if the data, split or
        model differ from the recorded fingerprints. Run only after train, and only once.
  python run.py all
        train, then predict: one command that reproduces training and inference.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / "web" / "public" / "data" / "sample_customers.csv"


def _module(name: str) -> None:
    print(f"\n=== python -m {name} ===", flush=True)
    subprocess.run([sys.executable, "-m", name], cwd=ROOT, check=True)


def train() -> None:
    for name in ("src.audit", "src.train", "src.report"):
        _module(name)


def evaluate() -> None:
    for name in ("src.evaluate_test", "src.report"):
        _module(name)


def predict(input_path: Path, output_path: Path, capacity: int, rank_by: str) -> None:
    import pandas as pd

    from src.data import InputValidationError
    from src.inference import ChurnModel, select_for_outreach

    model = ChurnModel.load()  # loads the frozen pipeline; never trains
    records = pd.read_csv(input_path, dtype=str, keep_default_na=False)
    try:
        scored = model.score(records)
    except InputValidationError as err:
        print("Input rejected:", *err.issues[:20], sep="\n  ")
        raise SystemExit(1) from None
    top = select_for_outreach(scored, capacity=capacity, rank_by=rank_by)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    top.to_csv(output_path, index=False)
    print(f"Model {model.model_name} v{model.model_version}, threshold {model.threshold:.3f}")
    print(f"Scored {len(scored):,} customers; {int(scored['flagged'].sum()):,} flagged.")
    print(f"Top {len(top)} by {rank_by} written to {output_path}")
    print(top[["customerID", "churn_risk", "flagged", "risk_rank", "priority_rank"]]
          .head(10).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    p.add_argument("--output", type=Path, default=ROOT / "outputs" / "outreach_list.csv")
    p.add_argument("--capacity", type=int, default=100)
    p.add_argument("--rank-by", choices=("risk", "priority"), default="risk")
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=8000)
    for name in ("test", "train", "evaluate", "all"):
        sub.add_parser(name)
    args = parser.parse_args()

    if args.command == "predict":
        predict(args.input, args.output, args.capacity, args.rank_by)
    elif args.command == "serve":
        import uvicorn
        uvicorn.run("app.main:app", host="127.0.0.1", port=args.port)
    elif args.command == "test":
        raise SystemExit(subprocess.run([sys.executable, "-m", "pytest"], cwd=ROOT).returncode)
    elif args.command == "train":
        train()
    elif args.command == "evaluate":
        evaluate()
    elif args.command == "all":
        train()
        predict(DEFAULT_INPUT, ROOT / "outputs" / "outreach_list.csv", 100, "risk")


if __name__ == "__main__":
    main()
