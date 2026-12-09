"""Static, multiobjective FRET placement for source-mapped cross-component sites.

Inputs use nm and degrees. Native coordinates and modeled paths are independent
arrays with the same site order. Geometric clearance values are caller-supplied
proxies. No molecular dye or linker distribution is inferred.
"""
from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class Site:
    key: str
    component: str
    source_mapped: bool
    preserves_mechanics: bool


@dataclass(frozen=True)
class Fluorophores:
    forster_range_nm: tuple[float, float]
    per_dye_offsets_nm: tuple[float, ...] = (0.,)


@dataclass(frozen=True)
class Objectives:
    starting_angles_deg: tuple[float, ...]
    closure_deg: float = 10.
    contraction_target_nm: float = .75
    fret_target: float = .15
    minimum_clearance_nm: float = 0.
    minimum_pair_gap_nm: float = 0.
    # Primary objective is a conservative sensitivity scenario, with point
    # probes, native consistency, contraction and clearance as tie breakers.
    rank_offset_nm: float = 0.


@dataclass
class Result:
    pairs: np.ndarray
    native_distances_nm: np.ndarray
    path_distances_nm: np.ndarray
    native_consistency: np.ndarray
    modeled_monotone: np.ndarray
    worst_contraction_nm: np.ndarray
    worst_fret: dict[float, np.ndarray]
    minimum_gap_nm: np.ndarray
    clearance_nm: np.ndarray
    meets_targets: np.ndarray
    rank: np.ndarray
    pareto: np.ndarray


def fret(distance_nm, r0_nm):
    return 1/(1+(np.asarray(distance_nm)/r0_nm)**6)


def worst_fret_change(before, after, forster_range_nm, per_dye_offset_nm=0.):
    """Lower bound over a shared R0 and independent bounded dye positions.

    Each dye may move at most epsilon from its anchor in each state, so
    triangle inequality permits subtracting 2 epsilon from the OFF distance
    and adding it to the ON distance. This adversarial bound is not a linker
    ensemble. For fixed distances, the only possible interior extremum occurs
    at R0 = sqrt(OFF * ON), and it matters for reversed distance contrast.
    """
    lo, hi = forster_range_nm
    perturbation = 2*per_dye_offset_nm
    off = np.maximum(0.,np.asarray(before)-perturbation)
    on = np.asarray(after)+perturbation
    middle = np.clip(np.sqrt(off*on),lo,hi)
    return np.minimum.reduce([fret(on,r)-fret(off,r) for r in (lo,hi,middle)])


def pareto_front(values):
    """Return all nondominated rows for maximization, retaining exact ties."""
    # A later row cannot dominate an earlier row under this lexicographic sort.
    order = np.lexsort(tuple(-c for c in values.T[::-1]))
    front = []
    for idx in order:
        other = values[front]
        if not np.any(np.all(other>=values[idx],axis=1)&np.any(other>values[idx],axis=1)):
            front.append(idx)
    return np.asarray(front,dtype=int)


def evaluate(sites: Sequence[Site], native_xyz, native_angles_deg, motion_xyz,
             motion_angles_deg, clearance_nm, fluorophores: Fluorophores,
             objectives: Objectives) -> Result:
    """Score each unordered eligible pair across poses and modeled paths.

    native_xyz has shape (pose,site,3), motion_xyz (pose,angle,site,3) and
    clearance_nm (pose,site). Rigid-motion assumptions are supplied by the
    caller. Modeled monotonicity here applies to the supplied grid. Native
    consistency is the fraction of unequal-angle pose comparisons with
    increasing distance as opening angle increases (ties score one half).
    """
    n = len(sites)
    native = np.asarray(native_xyz,dtype=float)
    motion = np.asarray(motion_xyz,dtype=float)
    angles = np.asarray(motion_angles_deg,dtype=float)
    observed = np.asarray(native_angles_deg,dtype=float)
    access = np.asarray(clearance_nm,dtype=float)
    starts = np.asarray(objectives.starting_angles_deg,dtype=float)
    if native.ndim!=3 or native.shape[1:]!=(n,3):
        raise ValueError("Expected native coordinates with shape (pose,site,3)")
    poses = native.shape[0]
    if (angles.ndim!=1 or starts.ndim!=1 or not len(starts) or len(angles)<2 or poses<2
            or motion.shape!=(poses,len(angles),n,3)
            or observed.shape!=(poses,) or access.shape!=(poses,n)
            or not all(np.isfinite(a).all() for a in (native,motion,observed,angles,access,starts))
            or not np.all(np.diff(angles)>0) or np.any(access<0)
            or len({site.key for site in sites})!=n):
        raise ValueError("Incompatible or nonfinite site, coordinate, or angle inputs")
    lo,hi = fluorophores.forster_range_nm
    offsets = fluorophores.per_dye_offsets_nm
    parameters = (*offsets,lo,hi,objectives.closure_deg,objectives.contraction_target_nm,
                  objectives.fret_target,objectives.minimum_clearance_nm,objectives.minimum_pair_gap_nm)
    if (not np.isfinite(parameters).all() or not 0<lo<=hi or not offsets
            or any(o<0 for o in offsets) or len(set(offsets))!=len(offsets)
            or 0. not in offsets or objectives.rank_offset_nm not in offsets
            or objectives.closure_deg<=0 or objectives.minimum_clearance_nm<0
            or objectives.minimum_pair_gap_nm<0):
        raise ValueError("Invalid fluorophore range or objectives")
    def indices(targets):
        diff = abs(angles[:,None]-targets)
        best = diff.argmin(axis=0)
        if np.any(diff[best,np.arange(len(targets))]>1e-8):
            raise ValueError("Motion grid must include requested start and end angles")
        return best
    start, end = indices(starts),indices(starts-objectives.closure_deg)
    used = (angles >= (starts-objectives.closure_deg).min()-1e-8)&(angles<=starts.max()+1e-8)
    eligible = [i for i,site in enumerate(sites) if site.source_mapped and site.preserves_mechanics
                and np.min(access[:,i])>=objectives.minimum_clearance_nm]
    pairs = np.asarray([(i,j) for i in eligible for j in eligible if j>i
                       and sites[i].component!=sites[j].component],dtype=int).reshape(-1,2)
    if not len(pairs):
        raise ValueError("No eligible cross-component pairs")
    first,second = pairs.T
    distance = np.linalg.norm(native[:,first]-native[:,second],axis=-1)
    paths = np.linalg.norm(motion[:,:,first]-motion[:,:,second],axis=-1)
    da = observed[:,None]-observed
    mask = np.triu(abs(da)>1e-9,1)
    if not mask.any():
        raise ValueError("Native poses need distinct angles for consistency")
    delta = (distance[:,None]-distance[None,:])*da[:,:,None]
    signed = delta[mask]
    native_consistency = np.mean(np.where(abs(signed)<=1e-9,.5,signed>0),axis=0)
    monotone = np.all(np.diff(paths[:,used],axis=1)>=-1e-9,axis=(0,1))
    off,on = paths[:,start],paths[:,end]
    contraction = np.min(off-on,axis=(0,1))
    responses = {o:np.min(worst_fret_change(off,on,(lo,hi),o),axis=(0,1)) for o in offsets}
    clearance = np.minimum(access[:,first],access[:,second]).min(axis=0)
    gap = np.minimum(distance.min(axis=0),paths[:,used].min(axis=(0,1)))
    safe = gap>=objectives.minimum_pair_gap_nm
    meets = safe & monotone & (contraction>=objectives.contraction_target_nm) & (
        responses[objectives.rank_offset_nm]>=objectives.fret_target)
    # Hard gap eligibility is retained in the dataset but those rows cannot
    # enter the Pareto set. Same-order score ties break by input indices.
    metrics = np.column_stack((responses[objectives.rank_offset_nm],monotone,native_consistency,
                               contraction,clearance,responses[0.]))
    rank = np.lexsort((second,first,*tuple(-col for col in metrics.T[::-1]),~safe))
    valid = np.flatnonzero(safe)
    front = valid[pareto_front(metrics[valid])]
    return Result(pairs,distance,paths,native_consistency,monotone,contraction,
                  responses,gap,clearance,meets,rank,front)
