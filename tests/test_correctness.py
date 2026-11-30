import io
import numpy as np
import pytest
import torch
from torch_geometric.data import Data, Batch
from hdrugnet.layers.diffpool import DiffPoolLayer
from hdrugnet.models.hdrugnet import HDrugNet
from hdrugnet.data.protocol import masked_frequency_loss, validate_masks, make_split
from hdrugnet.evaluation.diagnostics import representation_metrics
from hdrugnet.evaluation.metrics import evaluate_predictions


def graph(n, features=109):
    index = torch.arange(n - 1)
    edges = torch.stack((index, index + 1))
    return Data(x=torch.randn(n, features), edge_index=torch.cat((edges, edges.flip(0)), 1))


@pytest.fixture(scope='module')
def fixture():
    torch.set_num_threads(2)
    torch.manual_seed(20261125)
    return HDrugNet().eval(), [graph(3), graph(8), graph(5)], graph(7, 243)


def test_batch_independence_and_permutation(fixture):
    model, drugs, effects = fixture
    with torch.no_grad():
        alone = model(Batch.from_data_list(drugs[:1]), effects)[0][0]
        for collection, target in [(drugs[:2], 0), (drugs, 0), ([drugs[1], drugs[0]], 1)]:
            batched = model(Batch.from_data_list(collection), effects)[0][target]
            torch.testing.assert_close(alone, batched, rtol=1e-5, atol=1e-5)


def test_forward_and_gradient(fixture):
    model, drugs, effects = fixture
    output, atom, effect, link, entropy = model(Batch.from_data_list(drugs[:2]), effects)
    assert output.shape == (2, 7) and atom.shape == (2, 200) and effect.shape == (2, 7, 200)
    loss = output.square().mean() + link + entropy
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    model.zero_grad(set_to_none=True)


def test_padding_invariance_and_graph_loss_average():
    torch.manual_seed(17)
    layer = DiffPoolLayer(6, 4).double()
    x = torch.randn(1, 3, 6, dtype=torch.double)
    adj = torch.tensor([[[0., 1, 0], [1, 0, 1], [0, 1, 0]]], dtype=torch.double)
    ref = layer.dense_forward(x, adj, torch.ones(1, 3, dtype=torch.bool))
    padded_x = torch.cat((x, torch.randn(1, 8, 6, dtype=torch.double)), 1)
    padded_adj = torch.nn.functional.pad(adj, (0, 8, 0, 8))
    mask = torch.arange(11).unsqueeze(0) < 3
    padded = layer.dense_forward(padded_x, padded_adj, mask)
    for i in range(3):
        torch.testing.assert_close(ref[i], padded[i], rtol=1e-12, atol=1e-12)
    s = ref[3][0]
    expected_link = torch.linalg.vector_norm(adj[0] - s @ s.T) / torch.linalg.vector_norm(adj[0])
    expected_entropy = -(s * s.log()).sum(-1).mean()
    torch.testing.assert_close(ref[1], expected_link)
    torch.testing.assert_close(ref[2], expected_entropy)
    assert (padded[3][:, 3:] == 0).all()


def test_edgeless_loss_finite():
    layer = DiffPoolLayer(6, 4)
    result = layer.dense_forward(torch.randn(1, 1, 6), torch.zeros(1, 1, 1), torch.ones(1, 1, dtype=torch.bool))
    assert all(torch.isfinite(v).all() for v in result)


def test_heldout_labels_have_no_training_gradient():
    pred = torch.tensor([[1., 2., 3., 4.]], requires_grad=True)
    labels = torch.tensor([[2., 5., 0., 0.]])
    mask = torch.tensor([[True, False, True, False]])
    loss = masked_frequency_loss(pred, labels, mask)
    torch.testing.assert_close(loss, torch.tensor(1 + .03 * 2.5**2))
    loss.backward()
    assert pred.grad[0, 1] == 0 and pred.grad[0, 3] == 0


def test_disjoint_split_validation():
    train = np.array([[True, False]])
    val = ~train
    test = np.zeros_like(train)
    validate_masks(train, val, test)
    with pytest.raises(ValueError):
        validate_masks(train, train, test)


def test_matlab_fortran_order_validation_masks():
    raw = np.asfortranarray(np.array([[1., 0., 2.], [0., 3., 0.], [4., 0., 5.]]))
    outer = np.ones_like(raw)
    outer[0, 0] = 0
    train, val, test = make_split(raw, outer, 'warm', 0, seed=1, validation_fraction=.4)
    assert (val & (raw > 0)).sum() == 1
    assert test[0, 0]
    assert (test & (raw == 0)).any()
    assert not (train & val).any() and not (train & test).any()


def test_checkpoint_roundtrip_and_determinism(fixture):
    model, drugs, effects = fixture
    stream = io.BytesIO()
    torch.save(model.state_dict(), stream)
    stream.seek(0)
    loaded = HDrugNet().eval()
    loaded.load_state_dict(torch.load(stream, map_location='cpu'))
    batch = Batch.from_data_list(drugs[:1])
    with torch.no_grad():
        torch.testing.assert_close(model(batch, effects)[0], loaded(batch, effects)[0], rtol=0, atol=0)


def test_rank_metric_reference():
    m = representation_metrics(torch.eye(4))
    assert m['effective_rank_uncentered'] == pytest.approx(4)
    assert m['mean_pairwise_cosine_nonzero'] == pytest.approx(0)
    assert representation_metrics(torch.zeros(3, 4))['effective_rank_uncentered'] == 0


def test_metrics_observed_only_and_known_pu_reference():
    labels = np.array([[2., 0., 4., 0.]])
    prediction = np.array([[2., -100., 5., -200.]])
    m = evaluate_predictions(prediction, labels, np.ones_like(labels, dtype=bool))
    assert m['rmse'] == pytest.approx(np.sqrt(.5))
    assert m['mae'] == pytest.approx(.5)
    assert m['pu_micro_auc'] == pytest.approx(1)
    assert m['pu_macro_map'] == pytest.approx(1)


def test_cold_inner_and_outer_drug_disjointness():
    raw = np.ones((30, 4), order='F')
    outer = np.ones_like(raw)
    outer[:3] = 0
    train, val, test = make_split(raw, outer, 'cold', 0)
    assert (val.any(1)).sum() == 2
    for mask in (train, val, test):
        assert (mask == mask[:, :1]).all()
    assert not (train.any(1) & val.any(1)).any()


def test_single_graph_legacy_migration_equivalence(fixture):
    import os
    import sys
    legacy = os.environ.get('HDRUGNET_LEGACY')
    if not legacy:
        pytest.skip('Set HDRUGNET_LEGACY to the preserved original source directory')
    sys.path.insert(0, legacy)
    from new_Net import A3Net_DiffPool
    model, drugs, effects = fixture
    original = A3Net_DiffPool().eval()
    original.load_state_dict(model.state_dict(), strict=True)
    batch = Batch.from_data_list(drugs[:1])
    with torch.inference_mode():
        reference = original(batch, effects, not_FC=False)
        migrated = model(batch, effects, not_FC=False)
        torch.testing.assert_close(reference[0], migrated[0], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(reference[3], migrated[3])
        torch.testing.assert_close(reference[4], migrated[4])


@pytest.mark.parametrize('pooling,depth',[('mean',3),('max',3),('sag',3),('diffpool',6),('max',6)])
def test_pooling_and_depth_forward_backward(pooling,depth):
    torch.manual_seed(42)
    torch.set_num_threads(2)
    model=HDrugNet(pooling=pooling,depth=depth).eval()
    drugs=Batch.from_data_list([graph(3),graph(7)])
    effects=graph(6,243)
    pred,_,_,link,entropy=model(drugs,effects,not_FC=False)
    assert pred.shape==(2,6)
    (pred.square().mean()+link+entropy).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    if pooling!='diffpool':assert link==0 and entropy==0
