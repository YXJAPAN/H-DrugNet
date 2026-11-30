"""Fixed-checkpoint diagnostic subset and explicitly partial FLOP profiling."""
import argparse
import csv
import json
import time
from pathlib import Path
import numpy as np
import scipy.io
import torch
from torch_geometric.data import Data,Batch
from torch_geometric.utils import to_dense_adj,to_dense_batch
from hdrugnet.data.legacy_features import smile_to_graph
from hdrugnet.models.hdrugnet import HDrugNet
from hdrugnet.evaluation.diagnostics import representation_metrics,cluster_metrics


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True);parser.add_argument('--device',default='cuda:0')
    args=parser.parse_args();run=args.run;config=json.loads((run/'config.json').read_text());out=run/'analysis';out.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.warning')
    model=HDrugNet(pooling=config.get('pooling','diffpool'),depth=config.get('depth',3)).to(args.device).eval()
    state=torch.load(run/'best.pt',map_location='cpu');model.load_state_dict(state['model'])
    raw=scipy.io.loadmat(Path(config['legacy'])/'data/side_effect_label_750.mat')['node_label']
    adj=np.load(run/'side_effect_adjacency.npy')
    effects=Data(x=torch.tensor(raw,dtype=torch.float32),edge_index=torch.tensor(np.array(np.where(adj)),dtype=torch.long)).to(args.device)
    rows=list(csv.reader((Path(config['legacy'])/'data/drug_SMILES_750.csv').open()))
    test=np.load(run/'split_masks.npz')['test'];eligible=np.flatnonzero(test.any(1));graphs={}
    for i in eligible:
        _,features,edges,_=smile_to_graph(rows[i][1]);graphs[int(i)]=Data(x=torch.tensor(np.asarray(features),dtype=torch.float32),
                                                                      edge_index=torch.as_tensor(edges,dtype=torch.long).reshape(2,-1))
    # Deterministic molecule-size strata, at most8 per stratum, same IDs across variants.
    ids=[]
    for lo,hi in [(1,17),(17,33),(33,65),(65,10**9)]:
        group=[i for i in eligible if lo<=graphs[int(i)].num_nodes<hi];ids.extend(group[:8])
    records=[]
    with torch.inference_mode():
        for identifier in eligible:
            batch=Batch.from_data_list([graphs[int(identifier)]]).to(args.device);x=batch.x;stages=[]
            x=model.relu(model.gcn1(model.norm_1(x),batch.edge_index));stages.append(x)
            x=model.relu(model.gcn2(model.norm_2(x),batch.edge_index));stages.append(x)
            x=model.relu(model.gcn5(model.norm_3(x),batch.edge_index));stages.append(x)
            for norm,conv in zip(model.extra_norm,model.extra_gat):x=model.relu(conv(norm(x),batch.edge_index));stages.append(x)
            layers=[]
            for depth,z in enumerate(stages if identifier in ids else [],1):
                metrics=representation_metrics(z.cpu());metrics['effective_rank_fraction']=metrics['effective_rank_uncentered']/min(z.shape)
                layers.append({'layer':depth,**metrics})
            record={'drug_id':int(identifier),'atom_count':batch.num_nodes,'layers':layers}
            if model.pooling=='diffpool':
                dense,valid=to_dense_batch(x,batch.batch);a=to_dense_adj(batch.edge_index,batch.batch,max_num_nodes=dense.size(1))
                assignment=model.drug_diffpool.pool_gnn(dense,a).softmax(-1)
                record['clusters']=cluster_metrics(assignment,valid)[0]
            if layers or 'clusters' in record:records.append(record)
        # Warm-up and inference timings share exactly the same selected inputs across variants.
        profile_ids=[ids[i] for i in np.linspace(0,len(ids)-1,min(10,len(ids)),dtype=int)]
        batch=Batch.from_data_list([graphs[int(i)] for i in profile_ids]).to(args.device)
        for _ in range(2):model(batch,effects,not_FC=False,alpha=config.get('alpha',.15))
        if args.device.startswith('cuda'):torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        for _ in range(5):model(batch,effects,not_FC=False,alpha=config.get('alpha',.15))
        if args.device.startswith('cuda'):torch.cuda.synchronize()
        seconds=(time.perf_counter()-start)/5
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],with_flops=True) as prof:
            model(batch,effects,not_FC=False,alpha=config.get('alpha',.15))
        flops=sum(e.flops for e in prof.key_averages())
    (out/'representations.json').write_text(json.dumps({'subset_rule':'first8testIDs per atom-count stratum1–16,17–32,33–64,65+',
        'eligible_drugs':len(eligible),'analyzed_drugs':len(ids),'ids':list(map(int,ids)),
        'cluster_analyzed_drugs':sum('clusters' in r for r in records),
        'interpretation':'Layer snapshots differ in width; descriptive diagnostics, not proof of depth-causal collapse mitigation. Depth6 adds drug GAT capacity.',
        'records':records},indent=2))
    (out/'profile.json').write_text(json.dumps({'registered_parameters':sum(p.numel() for p in model.parameters()),
        'gradient_connected_parameters':state.get('active_parameter_count_gradient'),
        'gradient_count_caveat':'Counts tensors receiving gradients, including zero-weight branches; not a strict active-capacity match.',
        'supported_operator_flops':flops,'flop_scope':'torch.profiler supported matmul/addmm/bmm and supported ops only; scatter, softmax and fused attention may be omitted. Not complete architecture FLOPs.',
        'inference_seconds_per_batch':seconds,'profile_drug_ids':list(map(int,profile_ids)),
        'profile_selection':'10evenlyspacedIDs from the fixed size-stratified diagnostic subset',
        'profile_batch_size':len(profile_ids),'atom_counts':[graphs[int(i)].num_nodes for i in profile_ids],
        'effect_count':effects.num_nodes,'precision':'float32','device':args.device,'torch':torch.__version__,
        'inference_peak_allocated_bytes':torch.cuda.max_memory_allocated() if args.device.startswith('cuda') else None},indent=2))
    print(out)


if __name__=='__main__':main()
