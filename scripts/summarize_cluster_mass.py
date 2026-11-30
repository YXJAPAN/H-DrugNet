"""Distinguish argmax occupancy from soft assignment concentration without retraining."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('experiments/revision_suite/main'))
    p.add_argument('--output',type=Path,default=Path('results/cluster_mass_audit'))
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    rows=[];folds=[];sources={}
    for path in sorted(args.root.glob('*/fold*/analysis/representations.json')):
        sources[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        local=[]
        for record in json.loads(path.read_text())['records']:
            if 'clusters' not in record:continue
            c=record['clusters'];mass=np.asarray(c['soft_mass'],dtype=float)
            if not np.isfinite(mass).all() or (mass<0).any() or mass.sum()<=0:raise ValueError('Invalid soft mass')
            probabilities=mass/mass.sum();positive=probabilities[probabilities>0]
            row={'scene':path.parents[2].name,'fold':path.parents[1].name,'drug_id':record['drug_id'],
                 'atoms':record['atom_count'],'hard_occupied':c['occupied_hard_clusters'],
                 'single_hard_cluster':int(c['occupied_hard_clusters']==1),
                 'effective_soft_cluster_mass':float(np.exp(-np.sum(positive*np.log(positive)))),
                 'maximum_soft_mass_fraction':float(probabilities.max()),'mean_row_entropy':c['mean_assignment_entropy']}
            for threshold in [.90,.95,.99]:row[f'mass_above_{threshold:g}']=int(probabilities.max()>threshold)
            local.append(row);rows.append(row)
        folds.append({'scene':path.parents[2].name,'fold':path.parents[1].name,'drugs':len(local),
                      **{key:float(np.mean([r[key] for r in local])) for key in
                         ['hard_occupied','single_hard_cluster','effective_soft_cluster_mass','maximum_soft_mass_fraction',
                          'mass_above_0.9','mass_above_0.95','mass_above_0.99']}})
    if not rows:raise ValueError('No cluster records')
    for name,data in [('drug_metrics.csv',rows),('fold_metrics.csv',folds)]:
        with (args.output/name).open('w',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    summary={scene:{key:float(np.mean([r[key] for r in folds if r['scene']==scene])) for key in
                   ['hard_occupied','single_hard_cluster','effective_soft_cluster_mass','mass_above_0.9','mass_above_0.95','mass_above_0.99']}
             for scene in sorted({r['scene'] for r in folds})}
    (args.output/'summary.json').write_text(json.dumps({'scene_fold_means':summary,'source_sha256':sources,
        'definition':'p_c = sum_i S_ic / number_of_atoms; effective_soft_cluster_mass = exp(-sum_c p_c log p_c).',
        'caveat':'Descriptive sensitivity thresholds .90/.95/.99, not validated collapse cutoffs. '
                 'Aggregate soft mass does not assess assignment rank, redundant columns, chemical validity or seed stability. '
                 'Uniform assignments can yield high effective mass without informative clustering. '
                 'Warm molecules recur across fold models; do not treat rows as independent drugs.'},indent=2))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
