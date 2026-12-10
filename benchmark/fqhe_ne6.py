"""Recompute and check the six-electron square-torus Coulomb spectrum."""

import json
import os
from pathlib import Path
import runpy
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")


def main():
    from matplotlib import pyplot as plt

    benchmark = Path(__file__).resolve().parent
    inputs = benchmark / "fqhe_ne6"
    params = json.loads((inputs / "parameters.json").read_text(encoding="utf-8"))
    solver = benchmark.parent / "QHE_Torus" / "ED_QHE_torus.py"
    keys = ("Nphi", "p", "q", "aspect_ratio", "numiteration", "algo")
    output = Path("benchmark-results/fqhe_ne6").resolve()
    output.mkdir(parents=True, exist_ok=True)
    cwd, argv = Path.cwd(), sys.argv
    try:
        os.chdir(output)
        sys.argv = [str(solver), *(str(params[key]) for key in keys)]
        result = runpy.run_path(str(solver), run_name="__main__")
    finally:
        os.chdir(cwd)
        sys.argv = argv

    k, energies = result["knorm_list"], result["en_lanczos"]
    with np.load(inputs / "reference.npz") as reference:
        np.testing.assert_allclose(k, reference["k"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(energies, reference["energies"], rtol=0, atol=1e-9)
        error = np.max(np.abs(energies - reference["energies"]))

    fig = result["fig"]
    result["ax"].set_title(r"Square torus, $\nu=1/3$, $N_e=6$, $N_\phi=18$")
    fig.tight_layout()
    fig.savefig(output / "spectrum.png", dpi=240)
    plt.close(fig)
    np.savez(output / "spectrum.npz", k=k, energies=energies)
    print(f"Checked {energies.size} energies. Maximum absolute error: {error:.3g}")


if __name__ == "__main__":
    main()
