"""Secondary analysis of the ASRS report texts used to interpret the UAV results: how often the
reports relevant to particular questions state the coded event in words, and how the NMAC
keyword rule and stated separation distances relate to the analyst's NMAC code."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(HERE.parent))
from common import DATA  # noqa: E402

a = pd.read_csv(DATA / "asrs_uas/data/asrs_uas_reports_clean.csv")
narr = a.report1__narrative.fillna("") + " " + a.report2__narrative.fillna("")
res = a.events__result.fillna("")
ev, atc = res.str.contains("Evasive"), res.str.contains("Requested ATC Assistance")
P = pd.read_csv(HERE / "results/nmac_loo_predictions.csv")
y, rule = P.nmac.values, P["Keyword rule"].values
dist = narr.str.contains(r"\d+\s*(?:ft|feet|foot)", case=False).values
out = {
    "evasive_reports": int(ev.sum()),
    "evasive_reports_with_maneuver_words": int(narr[ev].str.contains(r"evasive|evade|avoid|maneuver|manoeuv", case=False).sum()),
    "other_reports_with_evasive_words": int(narr[~ev].str.contains(r"evasive|evade", case=False).sum()),
    "atc_reports": int(atc.sum()),
    "atc_reports_mentioning_controller": int(narr[atc].str.contains(r"ATC|tower|approach|controller|center", case=False).sum()),
    "share_all_reports_mentioning_controller": float(narr.str.contains(r"ATC|tower|approach|controller|center", case=False).mean()),
    "keyword_rule_tpr": float(rule[y == 1].mean()), "keyword_rule_fpr": float(rule[y == 0].mean()),
    "nmac_with_stated_distance": float(dist[y == 1].mean()), "non_nmac_with_stated_distance": float(dist[y == 0].mean()),
}
(HERE / "results/text_analysis.json").write_text(json.dumps(out, indent=2))
print(out)
