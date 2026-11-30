"""Direct permutation-invariant cross-fold partition diagnostics; no retraining."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import adjusted_rand_score
from torch_geometric.data import Data,Batch
from torch_geometric.utils import to_dense_adj,to_dense_batch
from hdrugnet.data.legacy_features import smile_to_graph
from hdrugnet.models.hdrugnet import HDrugNet


def write_csv(path,rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def assignment_redundancy(assignments):
    rows=[]
    for key,values in assignments.items():
        s=values.astype(float);sv=np.linalg.svd(s,compute_uv=False);p=sv[sv>0]/sv.sum()
        rank=float(np.exp(-np.sum(p*np.log(p))))
        cols=s[:,s.mean(0)>1e-6];norm=np.linalg.norm(cols,axis=0)
        cosine=(cols.T@cols)/np.outer(norm,norm);pairs=cosine[np.triu_indices(cols.shape[1],1)]
        fold,drug=key.split('_')
        rows.append({'fold':int(fold[4:]),'drug_id':int(drug[4:]),'atoms':len(s),
                     'effective_assignment_rank':rank,'rank_fraction_of_min_dimension':rank/min(s.shape),
                     'included_columns_mass_gt_1e_minus6':cols.shape[1],'included_column_pairs':len(pairs),
                     'column_pairs_cosine_above_099':float(np.mean(pairs>.99)) if len(pairs) else None,
                     'column_pairs_cosine_above_0999':float(np.mean(pairs>.999)) if len(pairs) else None})
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('experiments/lr_confirmation_v100_merged/selected/main/warm'))
    p.add_argument('--output',type=Path,default=Path('results/partition_stability'))
    p.add_argument('--device',default='cuda:0')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    reference=Path('experiments/revision_suite/main/warm/fold0/analysis/representations.json')
    ids=json.loads(reference.read_text())['ids'];assert len(ids)==len(set(ids))
    config=json.loads((args.root/'fold0/config.json').read_text())
    molecules=list(csv.reader((Path(config['legacy'])/'data/drug_SMILES_750.csv').open()))
    case=next(i for i,row in enumerate(molecules) if row[0].lower()=='amphotericin.b')
    if case not in ids:ids.append(case)
    graphs={}
    for i in ids:
        _,features,edges,_=smile_to_graph(molecules[i][1])
        graphs[i]=Data(x=torch.tensor(np.asarray(features),dtype=torch.float32),
                       edge_index=torch.as_tensor(edges,dtype=torch.long).reshape(2,-1))
    assignments={};labels={};runs=[];sources={}
    for fold in range(10):
        run=args.root/f'fold{fold}';cfg=json.loads((run/'config.json').read_text())
        state=torch.load(run/'best.pt',map_location='cpu')
        model=HDrugNet(pooling=cfg['pooling'],depth=cfg['depth']).to(args.device).eval();model.load_state_dict(state['model'])
        sources[str(run/'best.pt')]=hashlib.sha256((run/'best.pt').read_bytes()).hexdigest()
        with torch.inference_mode():
            for i in ids:
                batch=Batch.from_data_list([graphs[i]]).to(args.device);x=batch.x
                x=model.relu(model.gcn1(model.norm_1(x),batch.edge_index))
                x=model.relu(model.gcn2(model.norm_2(x),batch.edge_index))
                x=model.relu(model.gcn5(model.norm_3(x),batch.edge_index))
                dense,mask=to_dense_batch(x,batch.batch)
                adj=to_dense_adj(batch.edge_index,batch.batch,max_num_nodes=dense.size(1))
                s=model.drug_diffpool.pool_gnn(dense,adj).softmax(-1)[0,mask[0]].cpu().numpy()
                hard=s.argmax(1);key=f'fold{fold}_drug{i}';assignments[key]=s;labels[(fold,i)]=hard
                runs.append({'fold':fold,'drug_id':i,'name':molecules[i][0],'atoms':len(hard),
                             'occupied_hard_clusters':len(np.unique(hard)),'selected_lr':cfg['lr']})
        del state,model
    pairs=[]
    for i in ids:
        for first,second in itertools.combinations(range(10),2):
            a=labels[(first,i)];b=labels[(second,i)]
            pairs.append({'drug_id':i,'first_fold':first,'second_fold':second,
                          'adjusted_rand_index':adjusted_rand_score(a,b),
                          'both_partitions_have_multiple_clusters':bool(len(set(a))>1 and len(set(b))>1),
                          'both_partitions_single_cluster':bool(len(set(a))==1 and len(set(b))==1)})
    per_drug=[]
    for i in ids:
        rows=[x for x in pairs if x['drug_id']==i];nontrivial=[x for x in rows if x['both_partitions_have_multiple_clusters']]
        per_drug.append({'drug_id':i,'name':molecules[i][0],'atom_count':graphs[i].num_nodes,
                         'mean_ARI_all_pairs':float(np.mean([x['adjusted_rand_index'] for x in rows])),
                         'nontrivial_pair_count':len(nontrivial),
                         'mean_ARI_both_multicluster':float(np.mean([x['adjusted_rand_index'] for x in nontrivial])) if nontrivial else None,
                         'trivial_single_cluster_pair_count':sum(x['both_partitions_single_cluster'] for x in rows)})
    write_csv(args.output/'fold_cluster_counts.csv',runs);write_csv(args.output/'pairwise_ARI.csv',pairs)
    write_csv(args.output/'per_drug_stability.csv',per_drug)
    np.savez_compressed(args.output/'soft_assignments.npz',**assignments)
    write_csv(args.output/'soft_assignment_redundancy.csv',assignment_redundancy(assignments))
    (args.output/'redundancy_definitions.json').write_text(json.dumps({
        'population':'same fixed32molecules ×10selected fold models, not750independent test drugs',
        'column_rule':'Columns with mean assignment mass >1e-6. Pairwise cosine>.99 and>.999 measure near-proportional columns, not chemical equivalence.',
        'rank_rule':'Uncentered entropy effective rank of assignment singular values, normalized by min(atom_count,32).',
        'interpretation':'Descriptive redundancy diagnostics. Thresholds are not validated collapse definitions; no chemical-validity or anti-collapse guarantee follows.'},indent=2))
    summary={'molecules':len(ids),'drug_ids':ids,'fold_models':10,
             'mean_per_drug_ARI_all_pairs':float(np.mean([x['mean_ARI_all_pairs'] for x in per_drug])),
             'amphotericin_B':next(x for x in per_drug if x['drug_id']==case),
             'subset_provenance':str(reference),'checkpoint_sha256':sources,
             'interpretation':'Post-hoc diagnostics of fixed selected models, not a selection criterion. ARI is invariant to cluster label permutations. '
                              'Both-single-cluster partitions have trivial ARI=1 and are flagged. Report all pairs plus the declared nontrivial subset. '
                              'Cross-fold models have overlapping training sets and sometimes different validation-selected LRs. '
                              'This is not controlled multi-seed stability or chemical-annotation validation.'}
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps({k:v for k,v in summary.items() if k!='checkpoint_sha256'},indent=2))


if __name__=='__main__':main()
