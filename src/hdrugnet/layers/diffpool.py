"""Mask-corrected historical DiffPool; no additional regularizer."""
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import DenseGCNConv
from torch_geometric.utils import to_dense_adj, to_dense_batch


class DiffPoolLayer(nn.Module):
    def __init__(self, input_dim, num_clusters):
        super().__init__()
        self.input_dim = input_dim
        self.num_clusters = num_clusters
        self.pool_gnn = DenseGCNConv(input_dim, num_clusters)
        self.embed_gnn = DenseGCNConv(input_dim, input_dim)

    def dense_forward(self, dense_x, adj, mask):
        """Average graph-wise losses; padding never contributes to either loss.

        Link loss retains the historical relative Frobenius definition for graphs
        with edges. For edgeless graphs the denominator is clamped to one.
        Entropy encourages locally sharp assignments, not balanced occupancy.
        """
        if mask.dtype != torch.bool or not mask.any(dim=1).all():
            raise ValueError('Each graph must have at least one valid node')
        valid = mask.unsqueeze(-1).to(dense_x.dtype)
        pair_mask = mask.unsqueeze(1) & mask.unsqueeze(2)
        dense_x = dense_x * valid
        adj = adj * pair_mask
        logits = self.pool_gnn(dense_x, adj, mask=mask)
        assignments = F.softmax(logits, dim=-1) * valid
        pooled_x = assignments.transpose(1, 2) @ dense_x
        pooled_adj = assignments.transpose(1, 2) @ adj @ assignments
        residual = (adj - assignments @ assignments.transpose(1, 2)) * pair_mask
        link_per_graph = torch.linalg.vector_norm(residual, dim=(1, 2)) / torch.linalg.vector_norm(adj, dim=(1, 2)).clamp_min(1.0)
        entropy = -(assignments * assignments.clamp_min(1e-15).log()).sum(-1)
        entropy_per_graph = entropy.sum(-1) / mask.sum(-1)
        output = self.embed_gnn(pooled_x, pooled_adj)
        return output, link_per_graph.mean(), entropy_per_graph.mean(), assignments

    def forward(self, x, edge_index, batch):
        dense_x, mask = to_dense_batch(x, batch)
        adj = to_dense_adj(edge_index, batch, max_num_nodes=dense_x.size(1))
        pooled, link, entropy, _ = self.dense_forward(dense_x, adj, mask)
        return pooled.reshape(-1, self.input_dim), link, entropy
