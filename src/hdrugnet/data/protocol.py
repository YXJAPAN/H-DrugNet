"""Explicit supervision masks keep held-out entries out of training loss."""
import numpy as np
import torch


def validate_masks(train, validation, test):
    if not (train.shape == validation.shape == test.shape):
        raise ValueError('Mask shapes differ')
    if any(x.dtype != np.bool_ for x in (train, validation, test)):
        raise ValueError('Masks must be boolean')
    if np.any(train & validation) or np.any(train & test) or np.any(validation & test):
        raise ValueError('Train, validation and test masks overlap')


def masked_frequency_loss(prediction, labels, supervision_mask, unobserved_weight=0.03, unobserved_target=0.5):
    if prediction.shape != labels.shape or labels.shape != supervision_mask.shape:
        raise ValueError('Prediction, label and mask shapes differ')
    if supervision_mask.dtype != torch.bool:
        raise ValueError('Supervision mask must be boolean')
    observed = supervision_mask & (labels > 0)
    unobserved = supervision_mask & (labels == 0)
    return ((prediction[observed] - labels[observed]) ** 2).sum() + unobserved_weight * ((prediction[unobserved] - unobserved_target) ** 2).sum()


def make_split(raw, historical_mask, scene, fold, seed=20261125, validation_fraction=0.1):
    """Keep historical positive test folds; isolate warm unobserved evaluation.

    Cold inner validation holds out whole drugs. Warm inner validation holds
    out observed pairs and a deterministic portion of unobserved candidates.
    No held-out pair is trained toward the pseudo-target.
    """
    rng = np.random.default_rng(seed)
    # scipy.io.loadmat commonly returns Fortran-contiguous arrays. Flat index
    # assignment must address a C-contiguous view rather than a ravel copy.
    test = np.array(historical_mask == 0, dtype=bool, order='C', copy=True)
    validation = np.zeros(test.shape, dtype=bool, order='C')
    if scene == 'cold':
        if not (test == test[:, :1]).all():
            raise ValueError('Cold masks must hold out complete drug rows')
        candidates = np.where(~test[:, 0])[0]
        selected = rng.permutation(candidates)[:max(1, int(len(candidates)*validation_fraction))]
        validation[selected] = True
    elif scene == 'warm':
        # Same unknown partition across folds. This changes the historical PU
        # candidate protocol and must also be applied to comparative baselines.
        unknown = np.flatnonzero(raw.ravel() == 0)
        order = rng.permutation(unknown)
        unknown_fold = np.arange(len(order)) % 10
        test.ravel()[order[unknown_fold == fold]] = True
        candidates = np.flatnonzero(((raw > 0) & ~test).ravel())
        selected = rng.permutation(candidates)[:max(1, int(len(candidates)*validation_fraction))]
        validation.ravel()[selected] = True
        candidates = order[unknown_fold != fold]
        selected = rng.permutation(candidates)[:int(len(candidates)*validation_fraction)]
        validation.ravel()[selected] = True
    else:
        raise ValueError('Scene must be warm or cold')
    train = ~(validation | test)
    validate_masks(train, validation, test)
    return train, validation, test
