"""Equations 15–18. Rates in %, IoU in [0,1]."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def percent(a,b):
    return 100*a/b if b else None


def prf(tp,fp,fn):
    return dict(precision=percent(tp,tp+fp),recall=percent(tp,tp+fn),
                f1=percent(2*tp,2*tp+fp+fn))


def detection(pred,truth,tolerance=3):
    """Match points one-to-one. Pass only one class to evaluate class-specific PRF."""
    d = cdist(np.asarray(pred).reshape(-1,2),np.asarray(truth).reshape(-1,2))
    ok = d<=tolerance
    i,j = linear_sum_assignment(np.where(ok,d,(tolerance+1)*(min(d.shape)+1)))
    tp = int(ok[i,j].sum())
    return prf(tp,len(pred)-tp,len(truth)-tp)


def iou(pred,truth):
    union = np.logical_or(pred,truth).sum()
    return float(np.logical_and(pred,truth).sum()/union) if union else None


def evaluate(trials,local=(),grasps=()):
    """trials = iterable of (correct_selection, predicted_mask, target_mask).
    local includes undetermined as False. grasps contains binary outcomes."""
    trials,local,grasps = list(trials),list(local),list(grasps)
    overlaps = [iou(p,t) for _,p,t in trials]
    return dict(LSR=percent(sum(local),len(local)),LGS=percent(sum(grasps),len(grasps)),
                LTS=percent(sum(bool(t[0]) for t in trials),len(trials)),IoU=overlaps,
                LES=percent(sum(bool(t[0]) and (v or 0)>=.75 for t,v in zip(trials,overlaps)),len(trials)))
