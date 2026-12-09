"""Screen source-mapped static FRET modules before scoring candidate designs."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import re

import numpy as np

from fret_reporter_optimization import fret, worst_fret_change


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def pinned(root, entry):
    path = root/entry["path"]
    if digest(path) != entry["sha256"]:
        raise ValueError(f"Evidence hash mismatch: {path}")
    return path


def validate_request(request):
    numbers = [request["minimum_delta_e"], request["uncertainty"]["minimum_delta_e"],
               request["uncertainty"]["per_dye_offset_nm"],
               request["uncertainty"]["radius_half_width_nm"]]
    if (request["version"] != 1 or request["function"] != "fret_motion_reporter"
            or request["output"] not in ("increase", "decrease")
            or not all(type(n) in (int, float) and np.isfinite(n) for n in numbers)
            or not 0 < numbers[0] <= 1 or not 0 <= numbers[1] <= numbers[0]
            or any(n < 0 for n in numbers[2:])
            or request["permitted_modification"] != "terminal_dye_conjugates"
            or request["preserve"] != ["sequence", "backbone", "mechanical_connections"]):
        raise ValueError("Unsupported or invalid FRET request")
    for key in ("state_changes", "permitted_chemistries"):
        values = request[key]
        if not isinstance(values, list) or not values or not all(
                isinstance(v, str) and v.strip() for v in values) or len(set(values)) != len(values):
            raise ValueError(f"Invalid {key}")


def upper_bounds(off, on, nominal, radius, width, offset):
    """Upper bounds on the all-case floors for each column at fixed chemistry.

    Keep at most eight sampled rows, plus two per-pair geometric extremes in
    each scope. Dropping constraints can only raise a minimum. For the robust
    floor, an allowed radius endpoint and the adversarial position extremes
    give a valid upper bound on the exact common-radius minimum.
    """
    def probes(a, b, mask):
        indices = np.flatnonzero(mask)
        common = indices[np.linspace(0, len(indices)-1, min(8, len(indices)), dtype=int)]
        columns = np.arange(a.shape[1])
        extra = (indices[np.argmax(b[indices], axis=0)],
                 indices[np.argmin((a-b)[indices], axis=0)])
        return tuple(np.vstack((x[common], *(x[i, columns] for i in extra))) for x in (a, b))

    a, b = probes(off, on, nominal)
    nominal_upper = (fret(b, radius)-fret(a, radius)).min(axis=0)
    a, b = probes(off, on, np.ones(len(off), dtype=bool))
    a, b = np.maximum(0., a-2*offset), b+2*offset
    robust_upper = np.minimum(*(fret(b, r)-fret(a, r) for r in (radius-width, radius+width))).min(axis=0)
    return nominal_upper, robust_upper


def fixed_scores(off, on, nominal, radius, width, offset):
    point = (fret(on[nominal], radius)-fret(off[nominal], radius)).min(axis=0)
    robust = worst_fret_change(off, on, (radius-width, radius+width), offset).min(axis=0)
    return point, robust


def load_geometry(root, module):
    with np.load(pinned(root, module["geometry"]), allow_pickle=False) as data:
        off, on, nominal = data["off_nm"], data["on_nm"], data["nominal_mask"]
    pairs = read(pinned(root, module["pairs"]))
    if (off.ndim != 2 or off.shape != on.shape or not all(off.shape)
            or off.shape[1] != len(pairs) or nominal.shape != (len(off),)
            or nominal.dtype != bool or not nominal.any()
            or not all(np.isfinite(a).all() and np.all(a > 0) for a in (off, on))):
        raise ValueError(f"Invalid distance evidence for {module['id']}")
    keys = set()
    for pair in pairs:
        key = pair["id"]
        if key in keys:
            raise ValueError("Duplicate reporter pair")
        keys.add(key)
        for role, terminus in (("donor", "3prime"), ("acceptor", "5prime")):
            site = pair[role]
            if (site["terminus"] != terminus or not re.fullmatch("[ACGT]+", site["sequence"])
                    or not site["address"] or not site["staple"]):
                raise ValueError(f"Invalid molecular attachment in {key}")
    return off, on, nominal, pairs


def screen(request, catalog, root):
    validate_request(request)
    dyes = catalog["chemistries"]
    unknown = set(request["permitted_chemistries"])-set(dyes)
    if unknown:
        raise ValueError(f"Unknown chemistry IDs: {sorted(unknown)}")
    threshold, uncertainty = request["minimum_delta_e"], request["uncertainty"]
    floor, width, offset = (uncertainty[k] for k in (
        "minimum_delta_e", "radius_half_width_nm", "per_dye_offset_nm"))
    ranked, promising = [], []
    for module in catalog["modules"]:
        entry = {k: module[k] for k in ("id", "name", "state_change", "evidence")}
        ranked.append(entry)
        if not set(module["state_change"]) & set(request["state_changes"]):
            entry["status"] = "STATE_CHANGE_NOT_REQUESTED"
            continue
        if "geometry" not in module or module.get("preserves") != request["preserve"]:
            entry["status"] = "BLOCKED_EVIDENCE"
            continue
        chemistry = [key for key in request["permitted_chemistries"]
                     if key in module["chemistries"] and dyes[key]["radius_nm"] > width]
        if not chemistry:
            entry["status"] = "NO_SUPPORTED_CHEMISTRY"
            continue
        off, on, nominal, pairs = load_geometry(root, module)
        anchored_before, anchored_after = off, on
        if request["output"] == "decrease":
            off, on = on, off
        entry.update(pair_count=len(pairs), scenario_count=len(off), nominal_case_count=int(nominal.sum()),
                     anchor_distance_ranges_nm={label: [float(a.min()), float(a.max())]
                                                for label, a in (("before", anchored_before), ("after", anchored_after))})
        viable, receipts = [], {}
        for key in chemistry:
            radius = dyes[key]["radius_nm"]
            point, robust = upper_bounds(off, on, nominal, radius, width, offset)
            survivors = (point >= threshold-1e-12) & (robust >= floor-1e-12)
            receipts[key] = {"nominal_upper": float(point.max()), "robust_upper": float(robust.max()),
                             "unexcluded_pairs": int(survivors.sum())}
            viable.append((key, survivors))
        entry["bounds_by_chemistry"] = receipts
        entry["nominal_upper"] = max(row["nominal_upper"] for row in receipts.values())
        entry["robust_upper"] = max(row["robust_upper"] for row in receipts.values())
        entry["status"] = "SCREEN_REJECTED"
        if "frozen_witness" in module:
            witness = module["frozen_witness"]
            key = witness["chemistry"]
            if key in chemistry:
                column = next(i for i, pair in enumerate(pairs) if pair["id"] == witness["pair"])
                a, b = fixed_scores(off[:, column:column+1], on[:, column:column+1], nominal,
                                    dyes[key]["radius_nm"], width, offset)
                entry["frozen_witness"] = dict(pair=witness["pair"], chemistry=key,
                                               nominal_delta=float(a[0]), robust_delta=float(b[0]),
                                               anchor_distance_ranges_nm={
                                                   label: [float(dist[:, column].min()),
                                                           float(dist[:, column].max())]
                                                   for label, dist in (("before", anchored_before),
                                                                       ("after", anchored_after))})
                if a[0] >= threshold and b[0] >= floor:
                    entry["status"] = "SUPPORTED_FROZEN_REFERENCE"
            if entry["status"] == "SCREEN_REJECTED" and any(mask.any() for _, mask in viable):
                entry["status"] = "UNRESOLVED_FROZEN_REFERENCE"
        elif any(mask.any() for _, mask in viable):
            entry["status"] = "PROMISING"
            promising.append((entry, off, on, nominal, pairs, viable))
    # Only genuinely new, unexcluded modules enter full frozen-kernel scoring.
    selected = None
    evaluated = []
    for entry, off, on, nominal, pairs, viable in sorted(
            promising, key=lambda row: (-row[0]["nominal_upper"], -row[0]["robust_upper"], row[0]["id"])):
        best = None
        orderable = [(key, mask) for key, mask in viable if mask.any()
                     and dyes[key].get("donor_suffix") and dyes[key].get("acceptor_prefix")]
        if not orderable:
            entry["status"] = "BLOCKED_ORDERING_CHEMISTRY"
            continue
        evaluated.append(entry["id"])
        for key, mask in orderable:
            candidates = np.flatnonzero(mask)
            chemistry = dyes[key]
            point, robust = fixed_scores(off[:, candidates], on[:, candidates], nominal,
                                         chemistry["radius_nm"], width, offset)
            for i in np.flatnonzero((point >= threshold) & (robust >= floor)):
                score = (float(robust[i]), float(point[i]))
                if best is None or score > best[0]:
                    best = score, key, int(candidates[i])
        if best is None:
            entry["status"] = "NO_QUALIFYING_NEW_DESIGN"
            continue
        (robust, point), key, column = best
        pair = pairs[column]
        before, after = (off, on) if request["output"] == "increase" else (on, off)
        selected = dict(module=entry["id"], pair=pair["id"], chemistry=key,
                        nominal_radius_nm=dyes[key]["radius_nm"], nominal_delta=point,
                        robust_delta=robust, uncertainty=uncertainty,
                        anchor_distance_ranges_nm={label: [float(a[:, column].min()),
                                                          float(a[:, column].max())]
                                                   for label, a in (("before", before), ("after", after))},
                        donor=dict(pair["donor"], order_string=pair["donor"]["sequence"]+dyes[key]["donor_suffix"]),
                        acceptor=dict(pair["acceptor"], order_string=dyes[key]["acceptor_prefix"]+pair["acceptor"]["sequence"]))
        entry["status"] = "NEW_DESIGN_SELECTED"
        break
    precedence = ("NEW_DESIGN_SELECTED", "SUPPORTED_FROZEN_REFERENCE", "PROMISING",
                  "UNRESOLVED_FROZEN_REFERENCE", "NO_QUALIFYING_NEW_DESIGN", "SCREEN_REJECTED",
                  "BLOCKED_EVIDENCE", "BLOCKED_ORDERING_CHEMISTRY", "NO_SUPPORTED_CHEMISTRY",
                  "STATE_CHANGE_NOT_REQUESTED")
    ranked.sort(key=lambda row: (precedence.index(row["status"]), -row.get("nominal_upper", 0),
                                -row.get("robust_upper", 0), row["id"]))
    return dict(request=request, ranked_modules=ranked, detailed_optimization_modules=evaluated,
                selected_new_design=selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = screen(read(args.request), read(args.catalog), args.catalog.resolve().parent)
    payload = json.dumps(result, indent=2, allow_nan=False)+"\n"
    if args.output:
        args.output.write_text(payload)
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
