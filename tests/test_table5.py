import copy
import numpy as np
import pytest
import torch
from torch_geometric.data import Data, Batch
from hdrugnet.models.hdrugnet import HDrugNet
from table5_models import WithoutHSLM, prepare_atom_features, transfer_drug_encoder, verify_pretraining_split, DRUG_MODULES


def graph(n,d):
    edge=torch.tensor([[0,1,1,2],[1,0,2,1]])
    return Data(x=torch.randn(n,d),edge_index=edge)


def test_actual_structural_branch_removed_and_gradient():
    torch.set_num_threads(2);torch.manual_seed(7)
    model=WithoutHSLM().eval()
    assert all(not hasattr(model,k) for k in DRUG_MODULES)
    pred,drug,effect,link,entropy=model(Batch.from_data_list([graph(3,109)]),graph(3,243),not_FC=False)
    assert pred.shape==(1,3) and effect.shape==(1,3,200)
    assert link.item()==entropy.item()==0
    pred.square().mean().backward()
    assert model.fc_1.weight.grad.abs().sum()>0
    assert model.gcn3.lin.weight.grad.abs().sum()>0
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_topology_input_preserves_only_identical_atom_vectors():
    features=np.random.default_rng(2).normal(size=(8,109))
    constant=prepare_atom_features(features,'topology_only')
    np.testing.assert_array_equal(constant,np.tile(np.eye(109,dtype=np.float32)[0],(8,1)))
    np.testing.assert_array_equal(prepare_atom_features(features,'full'),features.astype(np.float32))


def test_freeze_control_same_initialization_and_frozen_update():
    torch.set_num_threads(2);torch.manual_seed(11)
    pretrained=HDrugNet();state={'model':pretrained.state_dict()}
    torch.manual_seed(13);frozen=HDrugNet();tunable=copy.deepcopy(frozen)
    keys=transfer_drug_encoder(frozen,state,True);transfer_drug_encoder(tunable,state,False)
    for key in frozen.state_dict():torch.testing.assert_close(frozen.state_dict()[key],tunable.state_dict()[key])
    assert all(not p.requires_grad for k in DRUG_MODULES for p in getattr(frozen,k).parameters())
    assert all(p.requires_grad for k in DRUG_MODULES for p in getattr(tunable,k).parameters())
    before={k:frozen.state_dict()[k].clone() for k in keys}
    batch=Batch.from_data_list([graph(3,109)]);effect=graph(3,243)
    frozen.eval();out=frozen(batch,effect,not_FC=False);loss=out[0].square().mean()+out[3]+.1*out[4]
    optimizer=torch.optim.Adam((p for p in frozen.parameters() if p.requires_grad),lr=.001)
    loss.backward();optimizer.step()
    for key in keys:torch.testing.assert_close(frozen.state_dict()[key],before[key],rtol=0,atol=0)


def test_cross_fold_pretraining_is_rejected(tmp_path):
    train=np.array([[True,False,False]]);val=np.array([[False,True,False]]);test=np.array([[False,False,True]])
    np.savez(tmp_path/'split_masks.npz',train=train,validation=val,test=test)
    verify_pretraining_split(tmp_path,train,val,test)
    with pytest.raises(ValueError,match='cross-fold'):
        verify_pretraining_split(tmp_path,val,train,test)


@pytest.mark.parametrize('clusters',[16,64,128])
def test_cluster_capacity_reaches_assignments(clusters):
    from hdrugnet.layers.diffpool import DiffPoolLayer
    layer=DiffPoolLayer(6,clusters)
    output=layer.dense_forward(torch.randn(1,3,6),torch.eye(3).unsqueeze(0),torch.ones(1,3,dtype=torch.bool))
    assert output[0].shape==(1,clusters,6) and output[3].shape==(1,3,clusters)
    assert all(torch.isfinite(x).all() for x in output)
