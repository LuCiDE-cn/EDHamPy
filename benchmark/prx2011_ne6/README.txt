FCI benchmark for the six-electron series in Figure 1
=====================================================

From the project root, run:

    python benchmark/prx2011_ne6.py

The program reads Ne6_matrix_element.npz and Ne6_one_body_term.npz and runs
the lattice solver on one MPI rank. The inputs encode the checkerboard model
in Eqs. (1)-(3) projected into the flat lower band with zero kinetic energy:
Nx=3, Ny=6, Ne=6, phi=pi/4, M=0, t1=U=1 and t2=(2-sqrt(2))/2.
The Fourier normalization is 1/(Nx*Ny).

The physical coefficient W_abcd multiplies creation(a) creation(b)
annihilation(d) annihilation(c). The solver uses annihilation(c)
annihilation(d) and applies a factor of 1/2 when loading the file. The input
therefore stores Vc=-2W. It includes all ordered momentum-conserving tuples.

To run the lattice CLI from this input directory:

    python ../../Lattice_Torus/ED_LanczosAlgo.py 3 6 6 150 -1

The CLI plot uses the sector index Kx*Ny+Ky and scales shifted energies by
1000 for the meV axis. The benchmark driver uses the paper's Kx+Nx*Ky
ordering and units of t1. It writes all outputs to
benchmark-results/prx2011_ne6/ under the working directory. To redraw the
plots from that directory's spectrum.npz, run from the project root:

    python benchmark/plot_prx2011_ne6.py

The comparison shows the minimum of each momentum sector, the other two
lowest states in (0,3), and that sector's first excitation near 0.13834 t1
above the global minimum. The energy spread of the lowest three states is
0.01689 t1. The gap from the third to the fourth state over all sectors is
0.07055 t1. The publication comparison is visual. The included spectrum.csv
and validation.json record EDHamPy energies and numerical checks.

Figure attribution
------------------

figure1_original.png is a crop of Figure 1 from N. Regnault and B. A.
Bernevig, "Fractional Chern Insulator," Phys. Rev. X 1, 021014 (2011),
published by the American Physical Society.
https://doi.org/10.1103/PhysRevX.1.021014

The original figure is available under CC BY 3.0
(https://creativecommons.org/licenses/by/3.0/). The left panel in
Compare_spectra_PRX2011_Ne6.png reuses that crop.
