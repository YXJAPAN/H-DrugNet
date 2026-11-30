"""Descriptive diagnostics; these quantities are not causal evidence."""
import torch


def representation_metrics(embeddings):
    x = embeddings.detach().double()
    singular = torch.linalg.svdvals(x)
    total = singular.sum()
    if total == 0:
        rank = 0.0
    else:
        p = singular / total
        rank = (-(p * p.clamp_min(1e-30).log()).sum()).exp().item()
    norms = x.norm(dim=-1)
    valid = norms > 0
    normalized = x[valid] / norms[valid, None]
    n = len(normalized)
    cosine = ((normalized.sum(0).square().sum() - n) / (n * (n - 1))).item() if n > 1 else None
    return {'effective_rank_uncentered': rank, 'mean_pairwise_cosine_nonzero': cosine,
            'zero_vector_count': int((~valid).sum()), 'mean_feature_variance': x.var(0, unbiased=False).mean().item(),
            'num_vectors': len(x), 'dimension': x.size(1)}


def cluster_metrics(assignments, mask):
    rows = []
    for s, valid in zip(assignments.detach().double(), mask):
        s = s[valid]
        hard_counts = torch.bincount(s.argmax(-1), minlength=s.size(1))
        rows.append({'num_atoms': len(s), 'clusters': s.size(1),
                     'occupied_hard_clusters': int((hard_counts > 0).sum()),
                     'empty_hard_fraction': (hard_counts == 0).double().mean().item(),
                     'largest_hard_fraction': hard_counts.max().item() / len(s),
                     'mean_assignment_entropy': (-(s * s.clamp_min(1e-30).log()).sum(-1)).mean().item(),
                     'soft_mass': s.sum(0).tolist(), 'hard_counts': hard_counts.tolist()})
    return rows
