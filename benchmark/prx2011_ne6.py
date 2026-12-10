"""Reproduce the six-electron series in PRX 1, 021014, Fig. 1."""
import os
os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys
import importlib.util
from pathlib import Path
import json
import numpy as np
import scipy.sparse as sparse
from scipy.sparse.linalg import eigsh
from numba import types
from numba.typed import Dict
from plot_prx2011_ne6 import save_figures

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / 'benchmark' / 'prx2011_ne6'
OUT = Path('benchmark-results/prx2011_ne6')
OUT.mkdir(parents=True, exist_ok=True)
sys.argv = [str(ROOT / 'Lattice_Torus/ED_LanczosAlgo.py'), '3', '6', '6', '150', '-1']
spec = importlib.util.spec_from_file_location('edhampy_lattice', sys.argv[0])
ed = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ed)
assert ed.size == 1, 'Run this validation driver with one MPI rank.'
nx, ny, ne, nk = 3, 6, 6, 18
with np.load(INPUTS / 'Ne6_one_body_term.npz') as data:
    coords = data['klist']
    ek = np.empty(nk)
    ek[coords[:, 0] * ny + coords[:, 1]] = data['Ek']

# Match the lattice CLI's momentum indexing and interaction normalization.
with np.load(INPUTS / 'Ne6_matrix_element.npz') as data:
    klist = data['klist']
    indices = klist[:, 0::2] * ny + klist[:, 1::2]
    interaction = np.zeros((nk,) * 4, dtype=complex)
    interaction[tuple(indices.T)] = 0.5 * data['Vc']

ed.Coulomb_mat, ed.Ek = interaction, ek
energies, checks = [], []
for sector in range(nk):
    basis = np.ascontiguousarray(ed.create_Hilbert(sector), dtype=np.int64)
    ed.basis_size = len(basis)
    inv = Dict.empty(key_type=types.int64, value_type=types.int64)
    for i, conf in enumerate(basis):
        inv[conf] = i
    subset = np.arange(len(basis), dtype=np.int64)
    e = ed.arnoldi(subset, basis, inv, 5)
    row,col,data = ed.Vc_mat_part(subset,basis,inv,nx,ny,interaction)
    H = sparse.csr_matrix((data,(row,col)),shape=(len(basis),len(basis)))
    diff = H-H.getH()
    herm = float(np.max(np.abs(diff.data))) if diff.nnz else 0.
    ev, vec = eigsh(H,k=5,which='SA',tol=1e-12,v0=np.ones(len(basis)))
    residual = float(np.max(np.linalg.norm(H@vec-vec*ev,axis=0)))
    assert herm < 1e-12 and residual < 1e-10
    assert np.max(np.abs(e-np.sort(ev))) < 1e-10
    dense_error = None
    if sector == 3:
        dense_error = float(np.max(np.abs(np.linalg.eigvalsh(H.toarray())[:5]-e)))
        assert dense_error < 1e-10
    energies.append(e)
    checks.append(dict(sector=sector,dimension=len(basis),hermiticity=herm,residual=residual,dense_error=dense_error))
    print('RESULT', sector, e, flush=True)
energies = np.array(energies)
emin = energies.min()
rows = [(int(x),int(y),int(x+nx*y),j,float(energies[x*ny+y,j]),float(energies[x*ny+y,j]-emin)) for x,y in coords for j in range(5)]
np.savetxt(OUT/'spectrum.csv',rows,delimiter=',',header='Kx,Ky,Kx_plus_NxKy,level,E,E_minus_E1',comments='')
np.savez(OUT/'spectrum.npz',energies=energies,coords=coords)
lowest = sorted(rows,key=lambda r:r[4])
inversion = max(np.max(np.abs(energies[x*ny+y]-energies[((-x)%nx)*ny+(-y)%ny])) for x,y in coords)
assert inversion < 1e-10
assert all(tuple(r[:2]) == (0,3) for r in lowest[:3])
summary = dict(parameters=dict(Nx=nx,Ny=ny,Ne=ne,U=1,t1=1,t2=(2-np.sqrt(2))/2,phi=float(np.pi/4),M=0),lowest_states=lowest[:6],spread=lowest[2][4]-emin,gap=lowest[3][4]-lowest[2][4],inversion_error=float(inversion),checks=checks)
(OUT/'validation.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
save_figures(coords, energies, OUT)
print(json.dumps({key:summary[key] for key in ['lowest_states','spread','gap','inversion_error']},indent=2))
