"""Illustrate the existing static FRET kernel using synthetic distances."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fret_reporter_optimization import fret, worst_fret_change

if __name__ == "__main__":
    print("Synthetic OFF efficiency:", float(fret(8.0, 6.0)))
    print("Synthetic ON efficiency:", float(fret(5.0, 6.0)))
    print("Conservative modeled contrast:", float(worst_fret_change(8., 5., (5.5, 6.5), .15)))
