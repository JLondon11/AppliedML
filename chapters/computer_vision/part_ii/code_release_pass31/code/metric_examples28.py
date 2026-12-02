"""Evaluate authentic archived counts; no model inference or synthetic experiment."""
import csv, json, math
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

def detection_scores(tp, fp, fn):
    if min(tp, fp, fn) < 0:
        raise ValueError('negative count')
    def ratio(a, b):
        return a / b if b else None
    return dict(precision=ratio(tp, tp+fp), recall=ratio(tp, tp+fn),
                f1=ratio(2*tp, 2*tp+fp+fn))

def pose_scores(correct, eligible, missing):
    if not 0 <= correct <= eligible-missing <= eligible or not eligible:
        raise ValueError('invalid landmark counts')
    return dict(pck=correct/eligible, coverage=(eligible-missing)/eligible,
                conditional_pck=correct/(eligible-missing) if eligible>missing else None)

def main():
    q = ROOT / 'qa'
    v = json.loads((q/'metrics_examples27.json').read_text())['visdrone']
    d = detection_scores(v['tp'], v['fp'], v['fn'])
    assert all(math.isclose(d[k],v[k]) for k in d)
    rows=[]
    with (q/'pck_from_errors.csv').open() as f:
        for r in csv.DictReader(f):
            if float(r['threshold']) == .1 and r['mode']=='detected_bbox':
                p=pose_scores(int(r['correct']),int(r['n']),int(r['missing']))
                assert math.isclose(p['pck'],float(r['pck']))
                rows.append(dict(species=r['species'],**p))
    assert len(rows)==2
    assert detection_scores(0,0,0)==dict(precision=None,recall=None,f1=None)
    return dict(detection=d,pose=rows,scope='Archived count recomputation; conditional PCK uses finite predictions only.')

if __name__=='__main__':
    print(json.dumps(main(),indent=2))
