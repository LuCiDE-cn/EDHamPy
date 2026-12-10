<p align="center">
  <img src="logo/EDHamPy_light_transparent.png" width="300" alt="EDHamPy logo">
</p>
<h1 align="center">🔧 EDHamPy v0.1.1</h1>

<p align="center">
  <strong>Python-based, highly parallelized Exact Diagonalization package for many-body quantum physics</strong>
</p>


EDHamPy (“Eat Ham Pie”, or *manger de la quiche* in French) is a Python-based exact-diagonalization package for finite interacting fermion systems. It is developed for numerical studies of **fractional Chern insulator / fractional quantum anomalous Hall (FCI/FQAH)** states on periodic lattices and **fractional quantum Hall (FQH)** states on a torus.

This release, **v0.1.1**, is an updated edition of the original **v0.1.0** code. It improves numerical robustness and MPI error handling while retaining the existing program structure and command-line workflow.

## 📌 Project overview

EDHamPy constructs many-body Fock bases at fixed particle number and exploits translation symmetry to divide the Hamiltonian into momentum sectors. The implementation uses bit-string configurations and MPI-distributed basis states and Hamiltonian rows. Numba-compiled kernels accelerate computationally intensive operations.

The package focuses on obtaining low-energy many-body spectra and eigenstates. The resulting eigenvectors can be used as inputs to further analyses, including entanglement spectra, correlation functions, occupation observables and many-body topological properties.

The current v0.1.1 distribution contains two related calculation workflows:

- **Lattice systems:** exact diagonalization of interacting fermion models on a periodic momentum mesh, with crystal-momentum conservation.
- **FQH systems on a torus:** exact diagonalization in the Landau-gauge orbital basis, with magnetic translation symmetry and momentum-sector resolution.

## ✨ Features

- **Many-body translation symmetry:** block diagonalization into momentum sectors for periodic lattice and torus geometries.
- **Bit-string Fock basis:** compact integer encoding of occupation configurations.
- **MPI parallelization:** distributed basis construction and Hamiltonian-row evaluation.
- **Numba acceleration:** compiled kernels for configuration operations and Hamiltonian construction.
- **Lanczos-type eigensolvers:** standard Lanczos, conditional full reorthogonalization, and two variants with Cauchy convergence or Ritz residual monitoring.
- **Alternative solver paths:** Arnoldi and full-matrix diagonalization are available for comparison and small test problems.
- **Reproducible FQHE and FCI benchmarks:** six-electron spectra at one-third filling on a square torus and a checkerboard lattice.

## 🚀 Coming soon: EDHamPy v1.0.0

We are preparing **EDHamPy v1.0.0**, a major redesign with a new software architecture. The upcoming version will feature an object-oriented design, Numba-accelerated computational kernels and GPU acceleration. It will also provide a graphical user interface (GUI) designed to connect the workflow from continuum-model input and band selection to fractional Chern insulator (FCI) calculations.

Version 1.0.0 is under development; these capabilities are a preview of the planned release and are not part of the present v0.1.1 code distribution.

## 👥 Contributors

| Team member | Role |
|---|---|
| Xin Lu (吕昕) | Co-founder, project management and technical lead. Research Assistant Professor, ShanghaiTech University. |
| Jianpeng Liu (刘健鹏) | Co-founder and project management. Associate Professor, ShanghaiTech University. |
| Yifei Guan (关毅飞) | Project management and technical lead. Research Assistant Professor, ShanghaiTech University. |
| Min Li (李敏), Lichen Yu (俞黎晨), Yanran Shi (石嫣然), Zhongqing Guo (郭忠青) | Code development, maintenance and testing. |

### Special thanks

Xin Lu is grateful to **Guillaume Roux** for introducing him to exact diagonalization during the ICFP Numerical Physics course in France, and to **Guixin Liu (刘贵欣)** for technical discussions on GPU acceleration. Xin Lu also sincerely thank **Nicolas Regnault** and **Mark-Oliver Goerbig** for introducing and guiding him into the fields of fractional quantum Hall physics and fractional Chern insulators, and for the many fruitful discussions over the years. In particular, Nicolas Regnault, the creator of [**DiagHam**](https://www.nick-ux.org/diagham/index.php/Main_Page), generously shared valuable advice with Xin Lu on the design and development of exact-diagonalization software.

## 🛠️ Installation and dependencies

EDHamPy requires Python 3.9 or newer together with the following scientific-computing packages:

- NumPy
- SciPy
- Matplotlib
- Numba
- mpi4py

The corresponding minimum versions are listed in [`requirements.txt`](requirements.txt). Install the dependencies into a dedicated environment:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

An MPI implementation compatible with `mpi4py` is required. Run the scripts with the corresponding MPI launcher (for example, `mpiexec` or the launch command provided by your HPC system). The exact MPI installation procedure depends on the implementation and cluster environment. Where no prebuilt `mpi4py` wheel matches the local MPI, build it from source after loading the MPI module:

```bash
python -m pip install --no-build-isolation mpi4py
```

Make sure that `mpi4py` is built against the MPI library used by the launcher. The reference runs behind the bundled benchmarks were produced with Python 3.14, NumPy 2.5, SciPy 1.18, Matplotlib 3.11 and Numba 0.68 on a single MPI rank.

## 📊 Running the programs and benchmark

The scripts are command-line programs and use MPI. Run them from the extracted project directory.

### Lattice systems

The two lattice Lanczos scripts share the same command-line interface:

```bash
mpiexec -n <number_of_ranks> python Lattice_Torus/ED_LanczosAlgo.py \
  <K0> <K1> <Ne> <numiteration> <algo>
```

The memory-saving implementation can be run with:

```bash
mpiexec -n <number_of_ranks> python Lattice_Torus/ED_LanczosAlgo_SaveMem.py \
  <K0> <K1> <Ne> <numiteration> <algo>
```

Here, `K0` and `K1` specify the momentum mesh, `Ne` is the particle number, and `numiteration` is the Lanczos iteration budget. The `algo` selector is:

| `algo` | Method |
|---:|---|
| `0` | Standard (three-term) Lanczos |
| `1` | Conditional full reorthogonalization |
| `2` | Conditional full reorthogonalization with Cauchy convergence criterion |
| `3` | Conditional full reorthogonalization with Ritz residual monitoring |
| `-1` | Arnoldi |
| `-2` | Full-matrix diagonalization |

For `algo=1–3`, EDHamPy computes overlaps explicitly. The lattice solvers sweep the full stored basis and subtract individual projections above tolerance, with a second sweep when the first made a correction. The torus solver always orthogonalizes against the full stored basis and performs a second full-basis projection when the largest remaining normalized overlap exceeds tolerance. 

The scripts request the five lowest energies by default. The lattice implementation uses an integer configuration representation and currently validates that the number of orbitals does not exceed 63.

### FQH systems on a torus

The torus script accepts the following arguments:

```bash
mpiexec -n <number_of_ranks> python QHE_Torus/ED_QHE_torus.py \
  <Nphi> <p> <q> <aspect_ratio> <numiteration> <algo>
```

`Nphi` is the number of flux quanta (and orbitals), `p/q` specifies the filling fraction used to set the particle number, `aspect_ratio` is the torus side-length ratio \(a/b\), and `numiteration` and `algo` have the meanings listed above.

For the torus solver, use one MPI rank for `algo=-1` or `-2`. The spectrum shows the available energies when a sector or iteration budget yields fewer than five values.

### Reproduce the FQHE spectrum

From the project root directory, run the benchmark on one MPI rank.

```bash
python benchmark/fqhe_ne6.py
```

The [input parameters](benchmark/fqhe_ne6/parameters.json) specify a square torus and six electrons in 18 orbitals at filling $\nu=1/3$. EDHamPy constructs the lowest-Landau-level Coulomb matrix elements from these parameters. The benchmark invokes the same solver as the following command.

```bash
python QHE_Torus/ED_QHE_torus.py 18 1 3 1.0 150 -1
```

The benchmark checks all 180 energies across 36 momentum sectors against the bundled [EDHamPy reference data](benchmark/fqhe_ne6/reference.npz), with an absolute tolerance of $10^{-9}$ in Coulomb units. It writes the solver PDF, `spectrum.png` and `spectrum.npz` to `benchmark-results/fqhe_ne6/`. The plot shows the five lowest energies from each sector, shifted by the global minimum. The horizontal axis is $k\ell_B$ and the energy unit is $e^2/(\epsilon\ell_B)$. The torus momentum conventions follow the benchmark associated with Haldane's work. [Phys. Rev. Lett. **55**, 2095 (1985)](https://doi.org/10.1103/PhysRevLett.55.2095)

![Haldane reference spectrum and EDHamPy square-torus FQHE spectrum](benchmark/fqhe_ne6/Compare_spectra_FQHE_filling1-3_torus.png)

### Reproduce the FCI spectrum

From the project root directory, run the benchmark on one MPI rank.

```bash
python benchmark/prx2011_ne6.py
```

It reads the [interaction](benchmark/prx2011_ne6/Ne6_matrix_element.npz) and [one-body](benchmark/prx2011_ne6/Ne6_one_body_term.npz) inputs for six electrons in the flat lower band of a $3\times 6$ checkerboard lattice. It computes the five lowest energies in each of the 18 momentum sectors, checks Hermiticity and eigensolver residuals, and compares against dense diagonalization in sector $(0,3)$. The three lowest states are in $(0,3)$, with an energy spread of $0.01689\,t_1$ and a gap of $0.07055\,t_1$ to the next state.

Results go to `benchmark-results/prx2011_ne6/`, including the spectrum in CSV and NPZ, the PNG plots and `validation.json`. The comparison uses $K_x+N_x K_y$ and $(E-E_1)/t_1$ for the axes of the paper's $N=6$ series. [Input conventions and figure attribution](benchmark/prx2011_ne6/README.txt) · [Checked spectrum](benchmark/prx2011_ne6/spectrum.csv) · [Numerical validation](benchmark/prx2011_ne6/validation.json)

![Published and recomputed six-electron checkerboard spectra](benchmark/prx2011_ne6/Compare_spectra_PRX2011_Ne6.png)

To obtain the lattice solver's native PDF directly from the same inputs, start in the project root and run the command from the input directory. The PDF uses the lattice CLI's momentum ordering and meV scaling.

```bash
cd benchmark/prx2011_ne6
python ../../Lattice_Torus/ED_LanczosAlgo.py 3 6 6 150 -1
cd ../..
```

## 🗂️ Project structure

```text
EDHamPy/
├── Lattice_Torus/
│   ├── ED_LanczosAlgo.py
│   └── ED_LanczosAlgo_SaveMem.py
├── QHE_Torus/
│   └── ED_QHE_torus.py
├── benchmark/
│   ├── fqhe_ne6.py
│   ├── fqhe_ne6/          # Run parameters, reference energies and spectrum image
│   ├── prx2011_ne6.py
│   ├── plot_prx2011_ne6.py
│   └── prx2011_ne6/       # Hamiltonian inputs, spectrum images and validation
├── logo/
├── LICENSE
├── LICENSES/
├── requirements.txt
└── README.md
```

## ⚖️ License

EDHamPy's Python code is distributed under the **GNU General Public License, version 3 only** (`GPL-3.0-only`). See [LICENSE](LICENSE) for the complete terms. The earlier [MIT](LICENSES/MIT.txt) notice is included for the corresponding legacy sources.

The reproduced FCI comparison includes a crop of the published Figure 1. That crop is available under CC BY 3.0 with the [benchmark attribution](benchmark/prx2011_ne6/README.txt).

## 🤝 Contribution and contact

We welcome bug reports, questions, scientific feedback and contributions. Please use the project's GitHub repository to open an issue or submit a pull request.

For scientific questions and collaboration inquiries, please contact:

- **Xin Lu (吕昕):** [lvxin@shanghaitech.edu.cn](mailto:lvxin@shanghaitech.edu.cn)
- **Jianpeng Liu (刘健鹏)**: liujp@shanghaitech.edu.cn
- **Yifei Guan (关毅飞)**: guanyf@shanghaitech.edu.cn

## 📝 Changes in v0.1.1

Version **v0.1.1** is based on the earlier **v0.1.0** distribution. The following changes distinguish v0.1.1 from v0.1.0:

- Replaced floating-point binomial evaluation with `math.comb` for exact integer Hilbert-space dimensions.
- Strengthened command-line validation, including checks on mesh dimensions, particle number, iteration count and algorithm selection.
- Made MPI basis gathering robust against empty ranks and unintended conversion of large integer configurations to floating-point arrays; retained explicit `int64` configuration data.
- Added handling for empty transition lists in the Numba-based Hamiltonian construction path.
- Corrected distributed full-matrix and Arnoldi workflows to assemble the row-distributed Hamiltonian before solving, and made solver errors propagate consistently across MPI ranks.
- Added edge-case handling for zero Hamiltonians and small Hilbert spaces in the sparse eigensolver path.
- Improved Lanczos tridiagonal construction and reorthogonalization/Ritz convergence handling, including explicit true-residual checks in the residual-monitoring path.
- Replaced `QHE_Torus/ED_torus.py` with `QHE_Torus/ED_QHE_torus.py`, incorporating the updated torus implementation and more robust MPI exception handling.
- Removed the standalone `Lattice_Torus/ED_LargeHilbert.py` script from the distribution.
- Added three project logo variants and updated the README, project overview, contributors and acknowledgements.
- Fixed torus spectrum output for sectors returning fewer than five energies, including a dense fallback for Arnoldi in small sectors.
- Added FQHE and FCI benchmark inputs and reproduction instructions.
- Adopted the GNU General Public License version 3 for the software.
