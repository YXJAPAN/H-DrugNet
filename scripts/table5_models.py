"""Bounded Table5 controls. The historical src model remains unchanged."""
from pathlib import Path
import numpy as np
import torch
from torch_geometric.utils import to_dense_batch
from hdrugnet.models.hdrugnet import HDrugNet

DRUG_MODULES = ('gcn1', 'gcn2', 'gcn5', 'norm_1', 'norm_2', 'norm_3', 'drug_diffpool')


class WithoutHSLM(HDrugNet):
    """Remove the drug structural branch; keep CAM and side-effect GAM.

    The remaining CAM drug representation is used at weight1, rather than
    shrinking its norm by0.15. Side-effect fusion keeps the original alpha.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for name in (*DRUG_MODULES, 'extra_gat', 'extra_norm'):
            delattr(self, name)

    def forward(self, data, data_e, DF=False, not_FC=True, alpha=0.15):
        atom = self.relu(self.fc_1(self.norm1(data.x)))
        effects = self.relu(self.fc_2(self.norm2(data_e.x)))
        atoms, valid = to_dense_batch(atom, data.batch)
        b, n, _ = atoms.shape
        tokens = torch.cat((atoms, effects.unsqueeze(0).expand(b, -1, -1)), dim=1)
        padding = torch.cat((~valid, torch.zeros(b, len(effects), dtype=torch.bool, device=atom.device)), dim=1)
        contextual = self.relu(self.Att(tokens.transpose(0, 1), src_key_padding_mask=padding)).transpose(0, 1)
        drug = contextual[:, :n].masked_fill(~valid.unsqueeze(-1), -torch.inf).max(1).values
        effect_context = contextual[:, n:]
        graph = self.relu(self.gcn3(self.norm_e_1(data_e.x), data_e.edge_index))
        graph = self.relu(self.gcn4(self.norm_e_2(graph), data_e.edge_index))
        graph = self.relu(self.gcn6(self.norm_e_3(graph), data_e.edge_index))
        side = (1-alpha) * graph.unsqueeze(0) + alpha * effect_context
        if not not_FC:
            drug = self.fc_g2(self.relu(self.fc_g1(self.norm3(drug))))
            side = self.fc_g4(self.relu(self.fc_g3(self.norm4(side))))
        transformed = self.diag(drug) if DF else drug
        prediction = torch.einsum('bd,bsd->bs', transformed, side)
        zero = prediction.sum() * 0
        return prediction, drug, side, zero, zero


def prepare_atom_features(features, variant):
    features = np.asarray(features, dtype=np.float32)
    if variant == 'topology_only':
        # Identical nonconstant109D vector for every atom; connectivity retained.
        features = np.zeros_like(features)
        features[:, 0] = 1.0
    return features


def transfer_drug_encoder(model, state, freeze):
    source = state['model']
    keys = [k for k in model.state_dict() if k.split('.')[0] in DRUG_MODULES]
    if any(k not in source or source[k].shape != model.state_dict()[k].shape for k in keys):
        raise ValueError('Incompatible pretrained drug encoder')
    model.load_state_dict({k:source[k] for k in keys}, strict=False)
    for name in DRUG_MODULES:
        for parameter in getattr(model, name).parameters():
            parameter.requires_grad_(not freeze)
    return keys


def verify_pretraining_split(source_run, train, validation, test):
    with np.load(Path(source_run)/'split_masks.npz') as saved:
        if not all(np.array_equal(saved[k], v) for k,v in
                   [('train',train),('validation',validation),('test',test)]):
            raise ValueError('Pretraining masks differ: cross-fold transfer is forbidden')


def make_model(variant, clusters, source_run=None):
    cls = WithoutHSLM if variant == 'no_hslm' else HDrugNet
    model = cls(pooling='diffpool', depth=3, num_drug_clusters=clusters)
    if variant in ('frozen_encoder','finetune_encoder'):
        if clusters != 32 or source_run is None:
            raise ValueError('Pretrained controls require same-fold C32 source')
        state = torch.load(Path(source_run)/'best.pt', map_location='cpu')
        transfer_drug_encoder(model, state, freeze=variant=='frozen_encoder')
    return model
