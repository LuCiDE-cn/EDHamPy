"""Plot the saved N=6 spectrum and compare it with the original Figure 1."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REFERENCE = Path(__file__).resolve().with_name("prx2011_ne6") / "figure1_original.png"


def draw_spectrum(ax, coords, energies, legend_y=-0.24):
    nx, ny = coords.max(axis=0) + 1
    ground = np.unravel_index(np.argsort(energies, axis=None)[:3], energies.shape)
    emin = energies.min()
    momenta = coords[:, 0] + nx * coords[:, 1]
    points = dict(marker="x", linestyle="none", color="#d71c1c",
                  markersize=3.3, markeredgewidth=0.9)
    ax.plot(momenta, energies[:, 0] - emin, **points,
            label=rf"$N_e=6,\ N_x={nx},\ N_y={ny}$")
    # Each sector minimum is already present. Add the other ground states.
    extra = ground[1] != 0
    ax.plot(momenta[ground[0][extra]], energies[ground][extra] - emin, **points)
    # The published figure also shows a red cross near 0.138 at x=9.
    # Plot the first excitation in the (0,3) sector, above its three ground states.
    ground_sector = np.flatnonzero(momenta == 9).item()
    ax.plot(9, energies[ground_sector, 3] - emin, **points)
    ax.set(xlabel=r"$K_x+N_xK_y$", ylabel=r"$(E-E_1)/t_1$",
           xlim=(-0.5, 17.5), ylim=(-0.005, 0.143), xticks=[0, 3, 6, 9, 12, 15, 17],
           yticks=np.arange(0, 0.141, 0.02))
    ax.legend(loc="upper left", bbox_to_anchor=(0, legend_y), borderaxespad=0,
              frameon=True, fancybox=False, framealpha=1, facecolor="white",
              edgecolor="0.45", fontsize=10)


def save_figures(coords, energies, output):
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    fig.subplots_adjust(left=0.15, right=0.97, top=0.96, bottom=0.27)
    draw_spectrum(ax, coords, energies)
    fig.savefig(output / "figure1_ne6.png", dpi=240)
    plt.close(fig)

    fig = plt.figure(figsize=(12, 5.1))
    left = fig.add_axes([0.035, 0.16, 0.455, 0.72])
    left.imshow(plt.imread(REFERENCE))
    left.set_axis_off()
    right = fig.add_axes([0.583, 0.336, 0.385, 0.476])
    draw_spectrum(right, coords, energies, legend_y=-0.48)
    right.tick_params(labelsize=12)
    right.xaxis.label.set_size(13)
    right.yaxis.label.set_size(13)
    fig.text(0.035, 0.925, "(a)  Regnault and Bernevig (2011), Fig. 1",
             fontsize=12, weight="semibold")
    fig.text(0.583, 0.925, r"(b)  EDHamPy, $N_e=6$",
             fontsize=12, weight="semibold")
    fig.text(0.035, 0.09, "Red crosses: N = 6 in the original figure", fontsize=10)
    fig.text(0.035, 0.045, "Phys. Rev. X 1, 021014 (2011) · CC BY 3.0",
             fontsize=9, color="0.32")
    fig.savefig(output / "Compare_spectra_PRX2011_Ne6.png", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    output = Path("benchmark-results/prx2011_ne6")
    with np.load(output / "spectrum.npz") as data:
        save_figures(data["coords"], data["energies"], output)
