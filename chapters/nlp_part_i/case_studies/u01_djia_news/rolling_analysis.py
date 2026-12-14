"""Secondary analysis for the DJIA application: extremes of the 60-day rolling accuracy of the
majority-class predictor, and how often each text model's decision differs from the majority class."""
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
d = pd.read_csv(HERE / "results/test_predictions.csv", parse_dates=["Date"])
maj = (d["Majority class"] >= 0.5).astype(int)
r = (maj == d.Label).astype(float).rolling(60).mean()
r.index = d.Date
out = {"rolling60_majority_min": float(r.min()), "rolling60_majority_min_end": str(r.idxmin().date()),
       "rolling60_majority_max": float(r.max()), "rolling60_majority_max_end": str(r.idxmax().date()),
       "share_days_differing_from_majority": {n: float(((d[n] >= 0.5).astype(int) != maj).mean()) for n in ("TF-IDF + LR", "CNN-LSTM")}}
(HERE / "results/rolling_analysis.json").write_text(json.dumps(out, indent=2))
print(out)
