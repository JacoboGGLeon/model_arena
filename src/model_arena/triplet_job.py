"""File-based entry points for SageMaker TrainingStep and ProcessingStep."""
import argparse
import os
from pathlib import Path

import pandas as pd
from .triplet_global import GlobalTripletGRU, GlobalTripletSpec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["fit", "predict"])
    parser.add_argument("--history", required=True, type=Path)
    parser.add_argument("--calendar", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--model-dir", type=Path, default=Path(os.environ.get("SM_MODEL_DIR", "model")))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--future-dates", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    history = pd.read_parquet(args.history)
    calendar = pd.read_parquet(args.calendar) if args.calendar else None
    if args.phase == "fit":
        if args.config is None:
            parser.error("fit requires --config")
        spec = GlobalTripletSpec.model_validate_json(args.config.read_text(encoding="utf-8"))
        model = GlobalTripletGRU(spec).fit(history, calendar=calendar, checkpoint=args.checkpoint)
        model.save(args.model_dir)
    else:
        if args.future_dates is None or args.output is None:
            parser.error("predict requires --future-dates and --output")
        model = GlobalTripletGRU.load(args.model_dir, device=args.device)
        dates = pd.read_parquet(args.future_dates)[model.spec.date_col]
        result = model.predict(history, future_dates=dates, calendar=calendar)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.to_parquet(args.output, index=False)


if __name__ == "__main__":
    main()
