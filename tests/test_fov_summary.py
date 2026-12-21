"""summarise_fov: per-sample _fov.csv files -> combined per-timepoint and summary CSVs."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import PROJECT_ROOT  # noqa: E402

import tempfile

import pandas as pd

from main_functions.crop_sample import summarise_fov

failures = []


def check(label, cond, detail=""):
    if not cond:
        failures.append(f"{label}: {detail}")
    print(f"  [{'PASS' if cond else 'FAIL'}] {label} {detail if not cond else ''}",
          flush=True)


def write_fov(folder, xy, z, interval=0.5):
    os.makedirs(folder)
    pd.DataFrame({
        "timepoint": range(len(xy)),
        "time_h": [t * interval for t in range(len(xy))],
        "touches_xy_edge": xy,
        "touches_z_edge": z,
        "out_of_fov": [a or b for a, b in zip(xy, z)],
    }).to_csv(os.path.join(folder, f"{os.path.basename(folder)}_fov.csv"), index=False)


with tempfile.TemporaryDirectory() as root:
    inside, leaves, missing = (os.path.join(root, n) for n in ("inside", "leaves", "missing"))
    write_fov(inside, [False] * 8, [False] * 8)
    write_fov(leaves, [False] * 3 + [True] * 5, [False] * 5 + [True, False, True])
    os.makedirs(missing)

    path = summarise_fov([inside, leaves, missing], root)
    check("summary written", path is not None and os.path.exists(path))
    check("per-timepoint written", os.path.exists(os.path.join(root, "fov_per_timepoint.csv")))

    summary = pd.read_csv(path).set_index("sample")
    check("sample without _fov.csv left out", list(summary.index) == ["inside", "leaves"],
          f"{list(summary.index)}")
    a, b = summary.loc["inside"], summary.loc["leaves"]
    check("inside: in FOV whole movie", bool(a["in_fov_whole_movie"]))
    check("inside: no first-out timepoint", pd.isna(a["first_out_timepoint"]))
    check("leaves: not in FOV whole movie", not bool(b["in_fov_whole_movie"]))
    check("leaves: first out at t=3", b["first_out_timepoint"] == 3, f"{b['first_out_timepoint']}")
    check("leaves: first out time 1.5 h", b["first_out_time_h"] == 1.5, f"{b['first_out_time_h']}")
    check("leaves: first XY out t=3", b["first_xy_out_timepoint"] == 3)
    check("leaves: first Z out t=5 (2.5 h)",
          b["first_z_out_timepoint"] == 5 and b["first_z_out_time_h"] == 2.5)
    check("leaves: 5 timepoints out", b["n_timepoints_out_of_fov"] == 5)
    check("interval recovered", b["time_interval_h"] == 0.5)

    combined = pd.read_csv(os.path.join(root, "fov_per_timepoint.csv"))
    check("per-timepoint has all rows with sample column",
          len(combined) == 16 and set(combined["sample"]) == {"inside", "leaves"})

print("\n" + ("ALL PASS" if not failures else f"{len(failures)} FAILURES:"), flush=True)
for f in failures:
    print("  -", f)
sys.exit(1 if failures else 0)
