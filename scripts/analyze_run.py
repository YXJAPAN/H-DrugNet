"""Low-cost postprocessing of fixed predictions; no test-based calibration."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import scipy.io
from scipy.stats import gaussian_kde
from scipy.optimize import brentq
from rdkit import Chem,DataStructs
from rdkit.Chem import rdFingerprintGenerator
from hdrugnet.evaluation.metrics import evaluate_predictions


def analyze(run):
    config=json.loads((run/'config.json').read_text())
    result=json.loads((run/'result.json').read_text())
    if result['result_type']!='EXPERIMENT':raise ValueError('Analysis requires a completed scientific run, not smoke/profile')
    artifact=np.load(run/'predictions.npz');pred=artifact['prediction'];labels=artifact['labels'];mask=artifact['evaluation_mask']
    split=np.load(run/'split_masks.npz')
    if not np.array_equal(mask,split['test']):raise ValueError('Incomplete test predictions')
    out=run/'analysis';out.mkdir(exist_ok=True)
    rng=np.random.default_rng(20261125)
    records=[]
    for ratio in [1,5]:
        for repetition in range(20):
            eligible=np.zeros_like(mask)
            for i in range(len(mask)):
                positive=np.flatnonzero(mask[i] & (labels[i]>0));unknown=np.flatnonzero(mask[i] & (labels[i]==0))
                if not len(positive):continue
                chosen=rng.choice(unknown,size=min(len(unknown),ratio*len(positive)),replace=False)
                eligible[i,positive]=True;eligible[i,chosen]=True
            records.append({'unobserved_per_positive':ratio,'resampling_index':repetition,**evaluate_predictions(pred,labels,eligible)})
    (out/'pu_sensitivity.json').write_text(json.dumps({'interpretation':'PU candidate resampling. Variation across resamples is not independent-fold uncertainty.',
                                                      'all_candidates':result['test'],'resamples':records},indent=2))
    validation=np.load(run/'validation_predictions.npz')
    vp,vy,vm=validation['prediction'],validation['labels'],validation['evaluation_mask']
    calibration={'source':'selected-checkpoint validation predictions only','kernel':'Gaussian','bandwidth':'Scott',
                 'rule':'Adjacent-class density intersections between class medians; choose intersection nearest median midpoint. No midpoint fallback. Nonmonotone or unavailable thresholds invalidate class-accuracy report.'}
    try:
        scores=[vp[vm & (vy==c)] for c in range(1,6)]
        if any(len(x)<2 or np.std(x)<1e-8 for x in scores):raise ValueError('Insufficient or constant validation class scores')
        medians=np.array([np.median(x) for x in scores])
        if not (np.diff(medians)>0).all():raise ValueError('Validation class medians are not strictly increasing')
        densities=[gaussian_kde(x,bw_method='scott') for x in scores];thresholds=[]
        for i in range(4):
            grid=np.linspace(medians[i],medians[i+1],257)
            values=densities[i](grid)-densities[i+1](grid)
            roots=[brentq(lambda z:float(densities[i](z)[0]-densities[i+1](z)[0]),a,b) for a,b,fa,fb in zip(grid[:-1],grid[1:],values[:-1],values[1:]) if fa*fb<0]
            if not roots:raise ValueError(f'No adjacent density crossing between class{i+1}and{i+2}medians')
            thresholds.append(min(roots,key=lambda z:abs(z-(medians[i]+medians[i+1])/2)))
        if not (np.diff(thresholds)>0).all():raise ValueError('Nonmonotone thresholds')
        calibration.update(status='CALIBRATED_ON_VALIDATION',thresholds=thresholds,class_counts=[len(x) for x in scores])
        predicted_class=np.digitize(pred,thresholds)+1
        calibration['heldout_class_accuracy']=[{'class':c,'n':int((mask & (labels==c)).sum()),
            'accuracy':float((predicted_class[mask & (labels==c)]==c).mean()) if (mask & (labels==c)).any() else None} for c in range(1,6)]
    except (ValueError,np.linalg.LinAlgError) as exc:
        calibration.update(status='UNAVAILABLE_NO_TEST_CALIBRATION',reason=str(exc))
    (out/'kde_calibration.json').write_text(json.dumps(calibration,indent=2))
    if config['scene']=='cold':
        legacy=Path(config['legacy']);rows=list(csv.reader((legacy/'data/drug_SMILES_750.csv').open()))
        gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
        fps=[gen.GetFingerprint(Chem.MolFromSmiles(row[1])) for row in rows]
        train_ids=np.flatnonzero(split['train'].any(1));test_ids=np.flatnonzero(mask.any(1))
        similarity=np.full(len(rows),np.nan)
        for i in test_ids:similarity[i]=max(DataStructs.BulkTanimotoSimilarity(fps[i],[fps[j] for j in train_ids]))
        bins=[]
        for lo,hi in [(0,.3),(.3,.5),(.5,.7),(.7,1.0000001)]:
            members=(similarity>=lo)&(similarity<hi);selected=mask & members[:,None]
            bins.append({'low':lo,'high':min(1.,hi),'drugs':int(members.sum()),**evaluate_predictions(pred,labels,selected)})
        (out/'chemical_strata.json').write_text(json.dumps({'reference':'actual training mask; inner validation drugs excluded',
                                                           'fingerprint':'Morgan radius2 2048bit Tanimoto', 'bins':bins,
                                                           'per_drug_max_similarity':[{ 'drug_id':int(i),'value':float(similarity[i])} for i in test_ids]},indent=2))
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True)
    print(analyze(parser.parse_args().run))
