"""Historical A3Net_DiffPool with isolated per-drug CAM and corrected DiffPool.

Not a new attention mechanism. Checkpoint keys are preserved, but old weights
are diagnostic-only until retraining. Returned side-effect embeddings have
shape [drug_batch, side_effects, dimension], because CAM context is per drug.
Fixed alpha defaults to 0.15. Historical three-layer GAT widths are preserved.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_max_pool, global_mean_pool, SAGPooling

from hdrugnet.layers.diffpool import DiffPoolLayer
from torch_geometric.utils import to_dense_batch


class DiagLayer(torch.nn.Module):
    def __init__(self, in_dim, num_et=1):
        super(DiagLayer, self).__init__()
        self.num_et = num_et
        self.in_dim = in_dim
        self.weight = nn.Parameter(torch.Tensor(num_et, in_dim))
        self.reset_parameters()

    def forward(self, x):
        value = x * self.weight
        return value

    def reset_parameters(self):
        self.weight.data.normal_(std=1 / (self.in_dim ** 0.5))


class HDrugNet(nn.Module):
    def __init__(self, input_dim=109, input_dim_e=243, output_dim=200, dropout=0.2, heads=10, num_drug_clusters=32, pooling="diffpool", depth=3):
        super().__init__()

        if pooling not in {"diffpool", "mean", "max", "sag"} or depth not in {3, 6}:
            raise ValueError("Unsupported pooling or drug GNN depth")
        self.pooling = pooling
        self.depth = depth
        self.extra_gat = nn.ModuleList([GATConv(output_dim, output_dim) for _ in range(depth - 3)])
        self.extra_norm = nn.ModuleList([nn.LayerNorm(output_dim) for _ in range(depth - 3)])
        if pooling == "sag":
            self.sag_pool = SAGPooling(output_dim, ratio=0.5)
        self.fc_1 = nn.Linear(input_dim, output_dim)
        self.fc_2 = nn.Linear(input_dim_e, output_dim)
        self.att = nn.TransformerEncoderLayer(d_model=output_dim, nhead=8)
        self.Att = nn.TransformerEncoder(self.att, num_layers=6)

        self.gcn1 = GATConv(input_dim, 128, heads=heads)
        self.gcn2 = GATConv(128 * heads, output_dim, heads=heads)
        self.gcn5 = GATConv(output_dim * heads, output_dim)

        self.drug_diffpool = DiffPoolLayer(input_dim=output_dim, num_clusters=num_drug_clusters)
        

        self.gcn3 = GATConv(input_dim_e, 128, heads=heads)
        self.gcn4 = GATConv(128 * heads, output_dim, heads=heads)
        self.gcn6 = GATConv(output_dim * heads, output_dim)

        self.fc_g1 = nn.Linear(output_dim, output_dim)
        self.fc_g2 = nn.Linear(output_dim, output_dim)
        self.fc_g3 = nn.Linear(output_dim, output_dim)
        self.fc_g4 = nn.Linear(output_dim, output_dim)
        self.relu = nn.ReLU()
        self.norm1 = nn.LayerNorm([input_dim])
        self.norm2 = nn.LayerNorm([input_dim_e])
        self.norm3 = nn.LayerNorm([output_dim])
        self.norm4 = nn.LayerNorm([output_dim])
        self.norm_1 = nn.LayerNorm([input_dim])
        self.norm_2 = nn.LayerNorm([1280])
        self.norm_3 = nn.LayerNorm([2000])
        self.norm_e_1 = nn.LayerNorm([input_dim_e])
        self.norm_e_2 = nn.LayerNorm([1280])
        self.norm_e_3 = nn.LayerNorm([2000])
        self.diag = DiagLayer(in_dim=output_dim)

    def forward(self, data, data_e, DF=False, not_FC=True, alpha=0.15):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x_e, edge_index_e = data_e.x, data_e.edge_index

        x_norm = self.norm1(x)
        x_fc = self.relu(self.fc_1(x_norm))
        x_e_norm = self.norm2(x_e)
        x_e_fc = self.relu(self.fc_2(x_e_norm))
        atom_tokens, node_mask = to_dense_batch(x_fc, batch)
        graph_count, max_atoms, _ = atom_tokens.shape
        effect_tokens = x_e_fc.unsqueeze(0).expand(graph_count, -1, -1)
        tokens = torch.cat((atom_tokens, effect_tokens), dim=1)
        padding_mask = torch.cat((~node_mask, torch.zeros(
            graph_count, x_e.size(0), dtype=torch.bool, device=x.device)), dim=1)
        contextual = self.relu(self.Att(tokens.transpose(0, 1),
                                       src_key_padding_mask=padding_mask)).transpose(0, 1)
        atom_context = contextual[:, :max_atoms].masked_fill(~node_mask.unsqueeze(-1), -torch.inf)
        drug_emb0_pooled = atom_context.max(dim=1).values
        si_eff_emb0 = contextual[:, max_atoms:]

        x_gam = self.norm_1(x)
        x_gam = self.relu(self.gcn1(x_gam, edge_index))
        x_gam = self.norm_2(x_gam)
        x_gam = self.relu(self.gcn2(x_gam, edge_index))
        x_gam = self.norm_3(x_gam)
        x_gam = self.relu(self.gcn5(x_gam, edge_index)) # 这是最终的节点嵌入 [num_nodes, output_dim]

        for norm, conv in zip(self.extra_norm, self.extra_gat):
            x_gam = self.relu(conv(norm(x_gam), edge_index))
        link_loss = x_gam.sum() * 0
        entropy_loss = x_gam.sum() * 0
        if self.pooling == "diffpool":
            x_gam_pooled, link_loss, entropy_loss = self.drug_diffpool(x_gam, edge_index, batch)
        
            num_graphs = batch.max().item() + 1
            num_clusters = self.drug_diffpool.num_clusters
            new_batch = torch.arange(num_graphs, device=x.device).repeat_interleave(num_clusters)
            drug_emb_gam = global_max_pool(x_gam_pooled, new_batch)
        elif self.pooling == "mean":
            drug_emb_gam = global_mean_pool(x_gam, batch)
        elif self.pooling == "max":
            drug_emb_gam = global_max_pool(x_gam, batch)
        else:
            pooled, _, _, pooled_batch, _, _ = self.sag_pool(x_gam, edge_index, batch=batch)
            drug_emb_gam = global_max_pool(pooled, pooled_batch)

        x_e_gam = self.norm_e_1(x_e)
        x_e_gam = self.relu(self.gcn3(x_e_gam, edge_index_e))
        x_e_gam = self.norm_e_2(x_e_gam)
        x_e_gam = self.relu(self.gcn4(x_e_gam, edge_index_e))
        x_e_gam = self.norm_e_3(x_e_gam)
        si_eff_emb_gam = self.relu(self.gcn6(x_e_gam, edge_index_e))

        final_drug_emb = (1 - alpha) * drug_emb_gam + alpha * drug_emb0_pooled
        final_side_effect_emb = (1 - alpha) * si_eff_emb_gam.unsqueeze(0) + alpha * si_eff_emb0

        if not not_FC:
            final_drug_emb = self.norm3(final_drug_emb)
            final_drug_emb = self.relu(self.fc_g1(final_drug_emb))
            final_drug_emb = self.fc_g2(final_drug_emb)
            final_side_effect_emb = self.norm4(final_side_effect_emb)
            final_side_effect_emb = self.relu(self.fc_g3(final_side_effect_emb))
            final_side_effect_emb = self.fc_g4(final_side_effect_emb)

        x_ = self.diag(final_drug_emb) if DF else final_drug_emb
        xc = torch.einsum("bd,bsd->bs", x_, final_side_effect_emb)

        return xc, final_drug_emb, final_side_effect_emb, link_loss, entropy_loss
