"""Reproducible real Yeh concrete held-out scientific audit.

Reports original-data error by curing age and grouping-aware descriptive
uncertainty for the 229 held-out OBSERVED strengths (86 distinct mix recipes).
No generated proposal is treated as a physically tested specimen.

Usage:
 python audit_grouped_test_uncertainty.py --data Concrete_Data_Yeh.csv \
    --heldout heldout_test_predictions.csv --summary benchmark_summary.json \
    --out figures/heldout_grouped_science.json

Standard library only. Bootstrap is a fixed-split, mix-group resampling
diagnostic, NOT external-site performance uncertainty or physical validation.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

RECIPE = ("cement","slag","flyash","water","superplasticizer",
          "coarseaggregate","fineaggregate")
BANDS = ("age_le_7","age_8_to_28","age_29_to_90","age_gt_90")
BOOTSTRAP_SEED = 20261208
REPLICATES = 3000


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="",encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def measures(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("Cannot score empty observed source rows")
    errors = [float(r["strength_predicted"])-float(r["strength_measured"])
              for r in rows]
    if not all(math.isfinite(e) for e in errors):
        raise ValueError("Nonfinite original-data error")
    return {
        "n": len(rows),
        "rmse_mpa": math.sqrt(sum(e*e for e in errors)/len(errors)),
        "mae_mpa": sum(abs(e) for e in errors)/len(errors),
        "bias_predicted_minus_measured_mpa": sum(errors)/len(errors),
        "fraction_overpredicted": sum(e>0 for e in errors)/len(errors)
    }


def quantile_lower(values: list[float], p: float) -> float:
    ordered=sorted(values)
    return ordered[math.floor(p*(len(ordered)-1))]


def analyze(data: Path, heldout: Path, summary: Path) -> dict:
    # Preserve exact original observed file identities, not just a plausible
    # row count or independently rewritten subset of laboratory data.
    for file, expected in (
        (data, "93f829fc160bac648bc84d034574a18b3685a2ef"),
        (heldout, "3bd101919ec0a55f28afce6bfe1af8131bb99c67")
    ):
        raw=file.read_bytes()
        actual=hashlib.sha1(
            b"blob "+str(len(raw)).encode()+b"\x00"+raw
        ).hexdigest()
        if actual!=expected:
            raise ValueError("Original source file byte identity changed: "+file.name)
    originals=read_csv(data)
    observed=read_csv(heldout)
    meta=json.loads(summary.read_text(encoding="utf-8"))
    if len(originals)!=1030 or len(observed)!=229:
        raise ValueError("Expected 1030 genuine source rows and 229 test predictions")
    if meta["split_groups"]!={"train":277,"validation":64,"test":86}:
        raise ValueError("Original grouped split inventory changed")
    if meta["split_rows"]!={"train":645,"validation":156,"test":229}:
        raise ValueError("Original grouped sample split changed")
    groups:dict[tuple, list[dict]]={}
    aged={band:[] for band in BANDS}
    day28=[]
    eligible=[]
    source_ids=[]
    for row in observed:
        i=int(row["id"])-1
        if not 0<=i<len(originals):
            raise ValueError("Original heldout ID out of range")
        source_ids.append(i)
        src=originals[i]
        for col,raw in (("age",src["age"]),("cement",src["cement"]),
                        ("water",src["water"]),("strength_measured",src["csMPa"])):
            if not math.isclose(float(row[col]),float(raw),rel_tol=1e-12,abs_tol=1e-12):
                raise ValueError("Original row mismatch at ID "+row["id"]+"/"+col)
        binder=sum(float(src[c]) for c in ("cement","slag","flyash"))
        if not math.isclose(float(row["binder"]),binder,rel_tol=1e-12,abs_tol=1e-12):
            raise ValueError("Original binder mismatch at source ID "+row["id"])
        recipe=tuple(float(src[c]) for c in RECIPE)
        groups.setdefault(recipe,[]).append(row)
        age=float(row["age"])
        band=("age_le_7" if age<=7 else "age_8_to_28" if age<=28
              else "age_29_to_90" if age<=90 else "age_gt_90")
        aged[band].append(row)
        if age==28:
            day28.append(row)
            if (float(row["cement"])<=meta["day28"]["cement_median_train"]
                and float(row["water"])/float(row["binder"])<=.65):
                eligible.append(row)
    if len(set(source_ids))!=229 or len(groups)!=86:
        raise ValueError("Source-ID or original mixture clustering invalid")
    original_held_ids=set(source_ids)
    original_trainval={tuple(float(r[c]) for c in RECIPE)
                       for i,r in enumerate(originals) if i not in original_held_ids}
    if set(groups)&original_trainval:
        raise ValueError("Original formulation leakage from development to test")
    overall=measures(observed)
    for key, recorded in (("rmse_mpa",meta["test_knn"]["rmse"]),
                          ("mae_mpa",meta["test_knn"]["mae"])):
        if not math.isclose(overall[key],recorded,abs_tol=1e-10):
            raise ValueError("Saved held-out prediction benchmark disagrees with source")
    if (len(day28),len(eligible))!=(86,29):
        raise ValueError("Genuine 28-day subgroup sizes changed")
    if sum(float(r["strength_measured"])>=40 for r in eligible)!=0:
        raise ValueError("Exploratory low-cement negative measured outcome changed")

    # JS-independent bit-compatible 32-bit LCG; only original groups are sampled.
    # This is an uncertainty diagnostic conditional on the single frozen split.
    state=BOOTSTRAP_SEED
    group_list=list(groups.values())
    replica={"rmse_mpa":[],"mae_mpa":[],"bias_mpa":[]}
    for _ in range(REPLICATES):
        squared=absolute=biased=0.0
        count=0
        for _ in range(len(group_list)):
            state=(1664525*state+1013904223)&0xffffffff
            group=group_list[int((state/4294967296)*len(group_list))]
            for r in group:
                error=float(r["strength_predicted"])-float(r["strength_measured"])
                squared+=error*error
                absolute+=abs(error)
                biased+=error
                count+=1
        replica["rmse_mpa"].append(math.sqrt(squared/count))
        replica["mae_mpa"].append(absolute/count)
        replica["bias_mpa"].append(biased/count)
    intervals={key:[quantile_lower(scores,.025),quantile_lower(scores,.975)]
               for key,scores in replica.items()}
    return {
        "original_data":"Yeh/UCI concrete real observed laboratory strengths",
        "source_original_observations":1030,
        "heldout_original_observations":229,
        "independent_test_mix_formulation_groups":86,
        "group_members_min":min(map(len,group_list)),
        "group_members_max":max(map(len,group_list)),
        "overall":overall,
        "curing_age_error":{key:measures(rows) for key,rows in aged.items()},
        "original_28day":measures(day28),
        "original_low_cement_screen_28day":{
            **measures(eligible),
            "measured_strength_at_least_40mpa_hits":0
        },
        "group_bootstrap":{
            "seed":BOOTSTRAP_SEED,
            "replicates":REPLICATES,
            "unit_resampled":"Original distinct seven-ingredient mix formulation; all its held-out curing ages retained",
            "percentile95_intervals":intervals,
            "limitations":[
                "Fixed original train/validation/test split and fixed trained estimator; no model retraining",
                "Mix groups sampled with replacement, not 229 independent observations",
                "Represents observed original Yeh mix-test variation, not external factory or new-formula validity",
                "Age-bin subgroup comparisons are exploratory, not multiple-test corrected",
            ],
        },
        "independently_physically_tested_generated_mix_proposals":0,
        "scope":"RETROSPECTIVE_GROUPED_ORIGINAL_STRENGTH_PREDICTION_ONLY",
    }


def main() -> int:
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--heldout",type=Path,required=True)
    p.add_argument("--summary",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    result=analyze(args.data,args.heldout,args.summary)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"groups":result["independent_test_mix_formulation_groups"],
                      "original_test_rmse":result["overall"]["rmse_mpa"],
                      "group_bootstrap":result["group_bootstrap"]["percentile95_intervals"],
                      "physically_tested_new_mixes":0},indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
