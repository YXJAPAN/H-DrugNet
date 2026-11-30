"""Separate Table5 trainer derived from train.py; historical entry is untouched."""
import argparse
import csv
import hashlib
import json
import random
import subprocess
import time
from pathlib import Path
import numpy as np
import scipy.io
import torch
from sklearn.neighbors import kneighbors_graph
from torch_geometric.data import Data, Batch
from torch_geometric.loader import DataLoader
from table5_models import make_model, prepare_atom_features, verify_pretraining_split
from hdrugnet.data.legacy_features import smile_to_graph
from hdrugnet.data.protocol import make_split, masked_frequency_loss
from hdrugnet.evaluation.metrics import evaluate_predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path)
    parser.add_argument('--variant', choices=['full','no_hslm','topology_only','frozen_encoder','finetune_encoder'], default='full')
    parser.add_argument('--clusters',type=int,choices=[16,32,64,128],default=32)
    parser.add_argument('--pretrained-root',type=Path,default=Path(__file__).resolve().parents[1]/'experiments/revision_suite/main/warm')
    parser.add_argument('--pooling', choices=['diffpool','mean','max','sag'], default='diffpool')
    parser.add_argument('--depth', type=int, choices=[3,6], default=3)
    parser.add_argument('--alpha', type=float, default=.15)
    parser.add_argument('--lambda-link', type=float, default=1.)
    parser.add_argument('--lambda-entropy', type=float, default=.1)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight-decay', type=float, default=.001)
    parser.add_argument('--legacy', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scene', choices=['warm', 'cold'], required=True)
    parser.add_argument('--fold', type=int, default=0, choices=range(10))
    parser.add_argument('--seed', type=int, default=20261125)
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--batch-size', type=int, default=10)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--smoke-batches', type=int, default=0)
    parser.add_argument('--profile-only', action='store_true', help='Skip test evaluation; measure training and validation only')
    parser.add_argument('--resume', action='store_true')
    known, _ = parser.parse_known_args()
    if known.config:
        supplied = json.loads(known.config.read_text())
        allowed = {a.dest for a in parser._actions} - {'help', 'config', 'legacy', 'output', 'resume'}
        unknown = set(supplied) - allowed
        if unknown: raise ValueError(f"Unknown config fields: {sorted(unknown)}")
        parser.set_defaults(**supplied)
    args = parser.parse_args()
    if args.pooling != 'diffpool' or args.depth != 3:
        raise ValueError('Table5 trainer uses the declared three-layer DiffPool backbone only')
    controls={'.writer.atomic','launcher.log','failed_startups'}
    if args.output.exists() and any(p.name not in controls for p in args.output.iterdir()) and not args.resume:
        raise ValueError('Output exists. Choose a new experiment directory or --resume.')
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.warning')
    config = {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    config.update(clusters=args.clusters,
                  gradient_clip_norm=1., lambda_unobserved=.03, pseudo_target=.5, selection='validation observed-only RMSE',
                  result_type='SMOKE_ONLY' if args.smoke_batches else ('PROFILING_ONLY' if args.profile_only else 'EXPERIMENT'), model_version='table5_v1')
    try: config['git_commit'] = subprocess.check_output(['git','rev-parse','HEAD'],cwd=Path(__file__).resolve().parents[1],stderr=subprocess.DEVNULL,text=True).strip()
    except subprocess.CalledProcessError: config['git_commit'] = 'UNCOMMITTED'
    source = Path(__file__).resolve().parents[1]/'src'
    h=hashlib.sha256()
    for f in sorted(source.rglob('*.py')):h.update(str(f.relative_to(source)).encode());h.update(f.read_bytes())
    config['source_sha256']=h.hexdigest()
    config['training_script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    config['data_sha256']={name:hashlib.sha256((args.legacy/'data'/name).read_bytes()).hexdigest() for name in
                          ['raw_frequency_750.mat','mask_mat_750.mat','blind_mask_mat_750.mat','drug_SMILES_750.csv','side_effect_label_750.mat']}
    config['ablation_model_sha256']=hashlib.sha256(Path(__file__).with_name('table5_models.py').read_bytes()).hexdigest()
    source_run=args.pretrained_root/f'fold{args.fold}'
    if args.variant in ('frozen_encoder','finetune_encoder'):
        if args.scene!='warm':raise ValueError('These pretrained controls are warm-only')
        config['pretraining_checkpoint_sha256']=hashlib.sha256((source_run/'best.pt').read_bytes()).hexdigest()
        config['pretraining_source_config']=json.loads((source_run/'config.json').read_text())
        if config['pretraining_source_config']['data_sha256']!=config['data_sha256']:raise ValueError('Pretraining data hash mismatch')
    previous = args.output/'config.json'
    if args.resume:
        old=json.loads(previous.read_text())
        for key in ('scene','fold','seed','batch_size','source_sha256','training_script_sha256','data_sha256','smoke_batches','profile_only','pooling','depth','alpha','lambda_link','lambda_entropy','lr','weight_decay','patience','variant','clusters','ablation_model_sha256','pretraining_checkpoint_sha256'):
            if old.get(key) != config.get(key): raise ValueError(f'Resume mismatch for {key}')
    if args.resume: config['initial_config'] = old.get('initial_config', old)
    previous.write_text(json.dumps(config,indent=2))
    raw = scipy.io.loadmat(args.legacy/'data/raw_frequency_750.mat')['R']
    mask_file = args.legacy/'data'/('mask_mat_750.mat' if args.scene=='warm' else 'blind_mask_mat_750.mat')
    historical = scipy.io.loadmat(mask_file)[f'mask{args.fold}']
    train_mask, val_mask, test_mask = make_split(raw,historical,args.scene,args.fold,args.seed)
    if args.variant in ('frozen_encoder','finetune_encoder'):
        verify_pretraining_split(source_run,train_mask,val_mask,test_mask)
    np.savez_compressed(args.output/'split_masks.npz',train=train_mask,validation=val_mask,test=test_mask)
    profiles = np.where(train_mask,raw,0).T
    if args.scene=='cold':profiles=profiles[:,train_mask.any(1)]
    a=kneighbors_graph(profiles,10,metric='cosine',include_self=False).toarray()
    a=(a+a.T)>0
    np.save(args.output/'side_effect_adjacency.npy',a)
    effects=Data(x=torch.tensor(scipy.io.loadmat(args.legacy/'data/side_effect_label_750.mat')['node_label'],dtype=torch.float32),
                 edge_index=torch.tensor(np.array(np.where(a)),dtype=torch.long)).to(args.device)
    molecules=list(csv.reader((args.legacy/'data/drug_SMILES_750.csv').open()))
    graphs=[]
    for i,row in enumerate(molecules):
        _,features,edges,_=smile_to_graph(row[1])
        graphs.append(Data(x=torch.tensor(prepare_atom_features(features,args.variant),dtype=torch.float32),
                           edge_index=torch.as_tensor(edges,dtype=torch.long).reshape(2,-1),drug_id=torch.tensor([i])))
    train_graphs=[g for i,g in enumerate(graphs) if train_mask[i].any()]
    generator=torch.Generator().manual_seed(args.seed)
    loader=DataLoader(train_graphs,batch_size=args.batch_size,shuffle=True,generator=generator)
    model=make_model(args.variant,args.clusters,source_run).to(args.device)
    optimizer=torch.optim.Adam((p for p in model.parameters() if p.requires_grad),lr=args.lr,weight_decay=args.weight_decay)
    labels=torch.tensor(raw,dtype=torch.float32,device=args.device)
    train_tensor=torch.tensor(train_mask,device=args.device)
    best=float('inf');start_epoch=0;stale=0
    if args.resume:
        state=torch.load(args.output/'last.pt',map_location=args.device)
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        best=state['best'];start_epoch=state['epoch'];stale=state['stale']
        resumed_active=state.get('active_parameter_count_gradient')
        torch.set_rng_state(state['torch_rng'].cpu());generator.set_state(state['loader_rng'].cpu())
        if torch.cuda.is_available():torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda_rng']])

    def predict(mask):
        prediction=np.full(raw.shape,np.nan,dtype=np.float32)
        subset=[g for i,g in enumerate(graphs) if mask[i].any()]
        if args.smoke_batches:
            subset=[g for g in subset if (mask[int(g.drug_id)] & (raw[int(g.drug_id)] > 0)).any()][:6]
        model.eval()
        with torch.inference_mode():
            for batch in DataLoader(subset,batch_size=args.batch_size,shuffle=False):
                ids=batch.drug_id.numpy()
                out=model(batch.to(args.device),effects,not_FC=False,alpha=args.alpha)[0]
                if not torch.isfinite(out).all():raise FloatingPointError('Nonfinite inference output')
                prediction[ids]=out.cpu().numpy()
        selected=mask & np.isfinite(prediction)
        return prediction,selected

    device=torch.device(args.device)
    def sync():
        if device.type=='cuda':torch.cuda.synchronize(device)
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
    total_start=time.perf_counter()
    trainable_used = resumed_active if args.resume else None
    def save_checkpoint(state, path):
        temporary=path.with_suffix('.pt.tmp')
        torch.save(state,temporary)
        temporary.replace(path)
    for epoch in range(start_epoch,args.epochs):
        if stale >= args.patience: break
        model.train();sync();tick=time.perf_counter();losses=[]
        for step,batch in enumerate(loader):
            if args.smoke_batches and step>=args.smoke_batches:break
            batch=batch.to(args.device);ids=batch.drug_id
            optimizer.zero_grad(set_to_none=True)
            pred,_,_,link,entropy=model(batch,effects,not_FC=False,alpha=args.alpha)
            loss=masked_frequency_loss(pred,labels[ids],train_tensor[ids])+args.lambda_link*link+args.lambda_entropy*entropy
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
            loss.backward()
            grad_norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
            if trainable_used is None: trainable_used=sum(p.numel() for p in model.parameters() if p.grad is not None)
            optimizer.step();losses.append(loss.item())
        sync();train_seconds=time.perf_counter()-tick
        tick=time.perf_counter();prediction,selected=predict(val_mask);sync()
        metrics=evaluate_predictions(prediction,raw,selected)
        score=metrics['rmse']
        improved=score<best
        best=min(best,score);stale=0 if improved else stale+1
        row={'epoch':epoch+1,'mean_batch_training_loss':float(np.mean(losses)), 'train_seconds':train_seconds,
             'validation_seconds':time.perf_counter()-tick,'train_batches':len(losses),'validation':metrics}
        with (args.output/'history.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        state={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'epoch':epoch+1,'best':best,'stale':stale,
               'torch_rng':torch.get_rng_state(),'active_parameter_count_gradient':trainable_used,'loader_rng':generator.get_state(),
               'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],'config':config}
        save_checkpoint(state,args.output/'last.pt')
        if improved:
            save_checkpoint(state,args.output/'best.pt')
            np.savez_compressed(args.output/'validation_predictions.npz',prediction=prediction,labels=raw,evaluation_mask=selected)
        print(json.dumps(row),flush=True)
        if stale>=args.patience:break
    if args.profile_only:
        result={'result_type':'PROFILING_ONLY','elapsed_training_and_validation_seconds':time.perf_counter()-total_start,
                'parameter_count':sum(p.numel() for p in model.parameters()),
            'active_parameter_count_gradient':trainable_used,
                'peak_allocated_gpu_bytes':torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None}
        (args.output/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
        return
    state=torch.load(args.output/'best.pt',map_location=device);model.load_state_dict(state['model'])
    tick=time.perf_counter();prediction,selected=predict(test_mask);sync()
    np.savez_compressed(args.output/'predictions.npz',prediction=prediction,labels=raw,evaluation_mask=selected)
    result={'result_type':config['result_type'],'selected_epoch':state['epoch'], 'test':evaluate_predictions(prediction,raw,selected),
            'test_inference_seconds':time.perf_counter()-tick,'elapsed_training_and_evaluation_seconds':time.perf_counter()-total_start,
            'parameter_count':sum(p.numel() for p in model.parameters()),
            'active_parameter_count_gradient':trainable_used,
            'peak_allocated_gpu_bytes':torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None}
    (args.output/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)


if __name__=='__main__':main()
