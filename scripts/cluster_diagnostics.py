"""Exploratory occupancy/rank diagnostics of historical weights, without CAM.

This characterizes the historical model. It does not establish that the
corrected/retrained model mitigates collapse or yields chemical explanations.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.utils import to_dense_adj,to_dense_batch
from hdrugnet.models.hdrugnet import HDrugNet
from hdrugnet.data.legacy_features import smile_to_graph
from hdrugnet.evaluation.diagnostics import cluster_metrics,representation_metrics


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--legacy',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cuda:0')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.warning')
    torch.set_num_threads(2);torch.manual_seed(20261125)
    model=HDrugNet().to(args.device).eval()
    model.load_state_dict(torch.load(args.checkpoint,map_location='cpu',weights_only=True))
    rows=list(csv.reader((args.legacy/'data/drug_SMILES_750.csv').open()));graphs=[]
    for i,row in enumerate(rows):
        _,features,edges,_=smile_to_graph(row[1])
        graphs.append(Data(x=torch.tensor(np.asarray(features),dtype=torch.float32),
                           edge_index=torch.as_tensor(edges,dtype=torch.long).reshape(2,-1),drug_id=torch.tensor([i])))
    records=[]
    with torch.inference_mode():
        for batch in DataLoader(graphs,batch_size=32,shuffle=False):
            batch=batch.to(args.device)
            # Exactly the historical GAM drug path. CAM and corrected pool losses
            # are not used; valid-node assignments match legacy computations.
            x=model.relu(model.gcn1(model.norm_1(batch.x),batch.edge_index))
            x=model.relu(model.gcn2(model.norm_2(x),batch.edge_index))
            x=model.relu(model.gcn5(model.norm_3(x),batch.edge_index))
            dense,mask=to_dense_batch(x,batch.batch)
            adj=to_dense_adj(batch.edge_index,batch.batch,max_num_nodes=dense.size(1))
            s=model.drug_diffpool.pool_gnn(dense,adj).softmax(-1)
            statistics=cluster_metrics(s,mask)
            for local,drug_id in enumerate(batch.drug_id.tolist()):
                item={'drug_id':drug_id,'drug_name':rows[drug_id][0],**statistics[local],
                      'prepool_gat3':representation_metrics(dense[local,mask[local]])}
                records.append(item)
    meta={'experiment_id':'D002','status':'HISTORICAL_EXPLORATORY_ONLY','checkpoint':str(args.checkpoint.resolve()),
          'checkpoint_sha256':hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
          'representation_location':'per-molecule valid atom embeddings after GAT3 ReLU, before DiffPool',
          'rank_definition':'exp entropy of normalized singular values of uncentered feature matrix',
          'empty_definition':'zero hard argmax membership; softmax soft mass is not exactly zero',
          'duplicate_clusters':'not assessed; empty hard columns are not evidence of identical soft assignments',
          'drug_count':len(records),'mean_occupied_hard_clusters':float(np.mean([r['occupied_hard_clusters'] for r in records])),
          'single_hard_cluster_drug_count':sum(r['occupied_hard_clusters']==1 for r in records),
          'mean_assignment_entropy':float(np.mean([r['mean_assignment_entropy'] for r in records]))}
    (args.output/'per_drug.json').write_text(json.dumps(records,indent=2))
    (args.output/'summary.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta,indent=2))


if __name__=='__main__':main()
