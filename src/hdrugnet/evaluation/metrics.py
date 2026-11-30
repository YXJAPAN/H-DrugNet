"""Observed-only ordinal regression and positive-unlabeled ranking metrics."""
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score, ndcg_score


def evaluate_predictions(prediction, labels, mask):
    observed = mask & (labels > 0)
    y, p = labels[observed], prediction[observed]
    result = {'observed_pairs': int(observed.sum()), 'unobserved_candidates': int((mask & (labels == 0)).sum())}
    if len(y):
        result.update(rmse=float(np.sqrt(np.mean((y-p)**2))), mae=float(np.mean(np.abs(y-p))),
                      spearman=float(spearmanr(y, p).statistic) if len(y)>1 else None)
    binary = labels[mask] > 0
    if len(np.unique(binary)) == 2:
        result['pu_micro_auc'] = float(roc_auc_score(binary, prediction[mask]))
        result['pu_micro_average_precision'] = float(average_precision_score(binary, prediction[mask]))
    drug_ap, drug_ndcg, precision, recall = [], [], [], []
    for pred_row, label_row, eligible in zip(prediction, labels, mask):
        yb, pr = (label_row[eligible] > 0).astype(int), pred_row[eligible]
        if not yb.sum(): continue
        drug_ap.append(average_precision_score(yb, pr))
        if len(yb)>1: drug_ndcg.append(ndcg_score(yb[None], pr[None], k=10))
        top = np.argsort(-pr, kind='stable')[:15]
        precision.append(yb[top].sum()/min(15, len(top)))
        recall.append(yb[top].sum()/yb.sum())
    result.update(pu_macro_map=float(np.mean(drug_ap)) if drug_ap else None,
                  pu_macro_ndcg10=float(np.mean(drug_ndcg)) if drug_ndcg else None,
                  pu_macro_precision15=float(np.mean(precision)) if precision else None,
                  pu_macro_recall15=float(np.mean(recall)) if recall else None,
                  ranking_drug_count=len(drug_ap))
    return result
