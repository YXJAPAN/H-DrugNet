"""Evaluate only checkpoints selected in a frozen validation-only confirmation file."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import time
import numpy as np
import scipy.io
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from hdrugnet.data.legacy_features import smile_to_graph
from hdrugnet.models.hdrugnet import HDrugNet
from hdrugnet.evaluation.metrics import evaluate_predictions
from run_suite import source_hash


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--device',default='cuda:0')
    args=p.parse_args();torch.set_num_threads(2)
    if (args.root/'CONCURRENCY_REPAIR_REQUIRED.json').exists():
        raise RuntimeError('Concurrent-write artifacts detected. Stop old tasks and run recovery before evaluating candidates.')
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.warning')
    selection_file=args.root/'selections.json';selections=json.loads(selection_file.read_text())
    plan=json.loads((args.root/'plan.json').read_text())
    if plan['source_sha256']!=source_hash():raise ValueError('Source changed after candidate training')
    selection_hash=hashlib.sha256(selection_file.read_bytes()).hexdigest()
    for group, selection in selections.items():
        source=Path(selection['selected']['run']);out=args.root/'selected'/group
        checkpoint_hash=hashlib.sha256((source/'best.pt').read_bytes()).hexdigest()
        if checkpoint_hash!=selection['checkpoint_sha256']:raise ValueError('Selected checkpoint changed')
        if (out/'result.json').exists():
            previous=json.loads((out/'result.json').read_text())
            if previous.get('selection_sha256')!=selection_hash or previous.get('checkpoint_sha256')!=checkpoint_hash:
                raise ValueError('Existing evaluation does not match frozen selection')
            continue
        config=json.loads((source/'config.json').read_text());legacy=Path(config['legacy'])
        for name,expected in config['data_sha256'].items():
            if hashlib.sha256((legacy/'data'/name).read_bytes()).hexdigest()!=expected:raise ValueError('Data changed')
        state=torch.load(source/'best.pt',map_location='cpu')
        if state['epoch']!=selection['selected']['epoch'] or not np.isclose(state['best'],selection['selected']['rmse'],rtol=0,atol=1e-9):
            raise ValueError('Checkpoint does not match selected validation epoch/score')
        raw=scipy.io.loadmat(legacy/'data/raw_frequency_750.mat')['R']
        mask=np.load(source/'split_masks.npz')['test']
        effect_features=scipy.io.loadmat(legacy/'data/side_effect_label_750.mat')['node_label']
        adjacency=np.load(source/'side_effect_adjacency.npy')
        effects=Data(x=torch.tensor(effect_features,dtype=torch.float32),
                     edge_index=torch.tensor(np.array(np.where(adjacency)),dtype=torch.long)).to(args.device)
        molecules=list(csv.reader((legacy/'data/drug_SMILES_750.csv').open()));graphs=[]
        for i in np.flatnonzero(mask.any(1)):
            _,features,edges,_=smile_to_graph(molecules[i][1])
            graphs.append(Data(x=torch.tensor(np.asarray(features),dtype=torch.float32),
                               edge_index=torch.as_tensor(edges,dtype=torch.long).reshape(2,-1),drug_id=torch.tensor([i])))
        model=HDrugNet(pooling=config['pooling'],depth=config['depth']).to(args.device).eval()
        model.load_state_dict(state['model']);prediction=np.full(raw.shape,np.nan,dtype=np.float32)
        if args.device.startswith('cuda'):torch.cuda.synchronize()
        start=time.perf_counter()
        with torch.inference_mode():
            for batch in DataLoader(graphs,batch_size=config['batch_size'],shuffle=False):
                ids=batch.drug_id.numpy();values=model(batch.to(args.device),effects,not_FC=False,alpha=config['alpha'])[0]
                if not torch.isfinite(values).all():raise ValueError('Nonfinite predictions')
                prediction[ids]=values.cpu().numpy()
        if args.device.startswith('cuda'):torch.cuda.synchronize()
        seconds=time.perf_counter()-start
        if not np.isfinite(prediction[mask]).all():raise ValueError('Incomplete test predictions')
        out.mkdir(parents=True,exist_ok=True)
        for name in ['best.pt','split_masks.npz','side_effect_adjacency.npy','validation_predictions.npz','history.jsonl']:
            shutil.copy2(source/name,out/name)
        # Metadata describes the selected model; preserve the exact original configuration.
        (out/'source_config.json').write_text(json.dumps(config,indent=2))
        config.update(output=str(out),profile_only=False,result_type='SMOKE_ONLY' if plan['smoke'] else 'EXPERIMENT',
                      selection='per-outer-fold validation RMSE across the same three learning rates',selected_source=str(source),
                      validation_search_space=plan['rates'],confirmation_epoch_cap=plan['epochs'])
        (out/'config.json').write_text(json.dumps(config,indent=2))
        np.savez_compressed(out/'predictions.npz',prediction=prediction,labels=raw,evaluation_mask=mask)
        result={'result_type':config['result_type'],'selected_epoch':state['epoch'],'selected_lr':config['lr'],
                'test':evaluate_predictions(prediction,raw,mask),'test_inference_seconds':seconds,
                'parameter_count':sum(x.numel() for x in model.parameters()),
                'active_parameter_count_gradient':state.get('active_parameter_count_gradient'),
                'selection_sha256':selection_hash,'checkpoint_sha256':checkpoint_hash,
                'caveat':'Post-review optimization after fixed-configuration test summaries were inspected.'}
        temp=out/'result.tmp';temp.write_text(json.dumps(result,indent=2));temp.replace(out/'result.json')
        print(group,'evaluated',flush=True)


if __name__=='__main__':main()
