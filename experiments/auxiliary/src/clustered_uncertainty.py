"""Paired patient-cluster bootstrap for precomputed per-record scalar scores.

This module does not choose or validate a clinical endpoint. Callers must specify
its scoring function, eligibility denominator, and score direction separately.
"""
import numpy as np


def paired_cluster_bootstrap(scores_a,scores_b,patient_ids,draws=10000,seed=20260926):
    """Difference A-B, conditional on the supplied seed/checkpoints.

    Inputs are paired per-record scores (e.g. ROUGE-L or an eligible binary
    endpoint), with identical case order and denominator. Resample patients with
    replacement, keeping every record of each selected patient. Aggregate over
    records within each bootstrap sample. This is a record-weighted endpoint,
    with patient-clustered uncertainty, NOT an equal-patient-weighted endpoint.
    Do not use this for corpus BLEU: recompute corpus BLEU on resampled records.
    """
    a=np.asarray(scores_a,dtype=float);b=np.asarray(scores_b,dtype=float)
    ids=np.asarray(patient_ids,dtype=str)
    if a.ndim!=1 or b.shape!=a.shape or ids.shape!=a.shape or not len(a):
        raise ValueError('Nonempty paired one-dimensional arrays required')
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Explicitly resolve eligibility/missing scores before bootstrap')
    if int(draws)!=draws or draws<2:raise ValueError('At least two bootstrap draws required')
    unique,inverse=np.unique(ids,return_inverse=True)
    if len(unique)<2:raise ValueError('At least two independent patients required')
    counts=np.bincount(inverse)
    sums=np.bincount(inverse,weights=a-b)
    rng=np.random.default_rng(seed);estimates=np.empty(draws)
    # Bounded memory even for many patients/draws.
    for start in range(0,draws,256):
        sample=rng.integers(0,len(unique),size=(min(256,draws-start),len(unique)))
        estimates[start:start+len(sample)]=sums[sample].sum(axis=1)/counts[sample].sum(axis=1)
    low,high=np.quantile(estimates,[.025,.975])
    return {'difference_A_minus_B':float(np.mean(a-b)),'ci95_percentile':[float(low),float(high)],
            'records':len(a),'patients':len(unique),'draws':draws,'resampling_seed':seed,
            'unit':'patient cluster; paired across conditions',
            'aggregation':'record-weighted mean within resampled patient clusters',
            'seed_scope':'conditional on supplied model seed/checkpoints; excludes training-seed uncertainty'}


def factorial_interaction(ft,mod,contour,contour_mod,patient_ids,**kwargs):
    """(Contour-Mod - Contour-NoHint) - (Mod - FT), for an additive endpoint."""
    arrays=[np.asarray(x,dtype=float) for x in [ft,mod,contour,contour_mod]]
    if any(a.shape!=arrays[0].shape for a in arrays):raise ValueError('Unpaired interaction arrays')
    f,m,c,cm=arrays
    result=paired_cluster_bootstrap(cm-c,m-f,patient_ids,**kwargs)
    result['contrast']='(Contour-Mod - Contour-NoHint) - (Mod - FT)'
    result['interpretation']='Sign depends on endpoint direction; does not by itself establish clinical synergy.'
    return result
