# DNA Structural Device Studio (DSDS) — FRET design core

## Version 3.0.0 — initial limited release

Archived release DOI: [10.5281/zenodo.25020452](https://doi.org/10.5281/zenodo.25020452).

DSDS is a computational research framework for function-driven molecular device design. This initial distribution provides the independently testable static FRET design core, not the complete private research Studio.

Included: static reporter scoring, bounded dye-position uncertainty, multiobjective placement, Pareto analysis, and evidence-gated inverse design using caller-supplied geometry and chemistry. No native simulation, experimental validation, or molecular ordering qualification is claimed.

## Install and run

Python 3.12:

    python -m venv .venv
    . .venv/bin/activate
    python -m pip install -r requirements.txt
    python -m unittest discover -s tests -v
    python examples/synthetic_fret.py
    python functional_inverse_design.py --help

The synthetic example is not a published molecular device. For the inverse design CLI, provide a request JSON and catalog JSON with SHA-256-pinned geometry NPZ and pair JSON files. Use only trusted local inputs; do not treat the CLI as a sandbox for untrusted catalogs.

## Scope and reproducibility

The two numerical kernels are unchanged from the validated master. The initial distribution passed seven independent standalone tests, including synthetic placement, inverse design, missing evidence and corrupted evidence controls. The broader research system was separately regression-tested; those results do not imply that this distribution contains all research components.

Excluded from the initial release: full functional Studio interface, historical molecular registry, polycube assembly, hinge analysis, DNA/RNA native dynamics, Mango conversion, Colab notebooks, and archived research assets. These remain preserved in the private master, pending independent portability and rights qualification. No third-party scientific assets are bundled.

Original software: MIT. Original documentation: CC BY 4.0. See LICENSE, DOCUMENTATION_LICENSE.md, THIRD_PARTY_NOTICES.md and CITATION.cff.

Author: Thomas J. Heiman. This release is authorized under the licenses above.
