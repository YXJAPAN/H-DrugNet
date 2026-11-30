"""Reviewer-allowed structure-aware analysis without scaffold retraining.

Compute all-fold covariates now; attach only verified out-of-fold predictions.
Morgan radius2/2048bits, Tanimoto similarity. No labels inform fingerprints.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import scipy.io
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--legacy',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    rows=list(csv.reader((args.legacy/'data/drug_SMILES_750.csv').open()))
    generator=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    molecules=[Chem.MolFromSmiles(r[1]) for r in rows]
    if any(m is None for m in molecules):raise ValueError('Unparseable SMILES; do not silently exclude drugs')
    fingerprints=[generator.GetFingerprint(m) for m in molecules]
    similarity=np.array([DataStructs.BulkTanimotoSimilarity(fp,fingerprints) for fp in fingerprints])
    masks=scipy.io.loadmat(args.legacy/'data/blind_mask_mat_750.mat')
    records=[]
    for fold in range(10):
        mask=masks[f'mask{fold}']
        train_ids=np.flatnonzero(mask[:,0]==1)
        test_ids=np.flatnonzero(mask[:,0]==0)
        for drug in test_ids:
            index=np.argmax(similarity[drug,train_ids]);nearest=int(train_ids[index])
            records.append({'fold':fold,'drug_id':int(drug),'drug_name':rows[drug][0],
                            'atom_count':molecules[drug].GetNumAtoms(), 'max_training_similarity':float(similarity[drug,nearest]),
                            'nearest_training_drug_id':nearest})
    with (args.output/'max_training_similarity.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=records[0].keys());writer.writeheader();writer.writerows(records)
    atoms=[m.GetNumAtoms() for m in molecules]
    summary={'fingerprint':'Morgan binary radius2 2048bits', 'similarity':'Tanimoto',
             'training_reference':'all outer training drugs; inner validation is excluded from model fitting in corrected runner',
             'performance_status':'PENDING verified predictions; no chemical-generalization performance claim',
             'drug_count':len(rows),'atom_count':{'min':min(atoms),'max':max(atoms),'mean':float(np.mean(atoms)),
                                               'quantiles_0_25_50_75_100':np.quantile(atoms,[0,.25,.5,.75,1]).tolist()},
             'similarity_bins':{f'{lo:g}–{hi:g}':sum(lo<=r['max_training_similarity']<hi for r in records)
                                for lo,hi in [(0,.3),(.3,.5),(.5,.7),(.7,1.00000001)]}}
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
