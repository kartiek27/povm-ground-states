"""DMRG reference and cost benchmark (Fig. 6 and Table II of the manuscript).

PERIODIC Heisenberg chain H = 0.3 sum_i sigma_i . sigma_{i+1} = 1.2 sum_i S_i . S_{i+1} (sites L-1 and 0 coupled), TeNPy
finite DMRG with a periodic MPO (bc_MPS="finite", bc_x="periodic"), Neel start.  For one (L, chi_max, conserve) it records
wall time, peak RSS, energy per site, the bond energies of every bond including the wrap-around bond (L-1, 0) as a check
that the boundary really is periodic, and the correlators in the convention of the paper's figures,

    C^a(j) = < sigma^a_0 sigma^a*_j >,   sigma^a*_j = sigma^a_j (j != 0),  sigma^a*_0 = identity,

so C^a(0) = <sigma^a_0> is the local magnetisation.  With --conserve Sz the state has exact U(1) symmetry, so
<sigma^x_0> = <sigma^y_0> = 0 by construction; --conserve None imposes no symmetry, so a nonzero magnetisation is free to
appear (the setting used for the j=0 comparison in Fig. 6).  If a reference file for (L, J, h) exists in
--reference-dir, errors are measured against it.  Writes one JSON line per run.
"""
import argparse, json, os, resource, sys, time
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--L", type=int, required=True)
ap.add_argument("--chi", type=int, required=True)
ap.add_argument("--conserve", choices=["Sz", "None"], default="Sz")
ap.add_argument("--max-sweeps", type=int, default=40)
ap.add_argument("--reference-dir", default="references")
ap.add_argument("--out", required=True)
a = ap.parse_args()

from tenpy.models.spins import SpinModel
from tenpy.networks.mps import MPS
from tenpy.algorithms import dmrg

L = a.L
conserve = None if a.conserve == "None" else "Sz"
M = SpinModel(dict(lattice="Chain", L=L, S=0.5, Jx=1.2, Jy=1.2, Jz=1.2, bc_MPS="finite", bc_x="periodic", conserve=conserve))
assert not M.lat.bc[0], "lattice is not periodic"                                      # bc False <=> periodic in TeNPy
assert M.H_MPO.max_range is not None and M.H_MPO.max_range >= L - 1, "MPO lacks the (L-1, 0) bond"
psi = MPS.from_product_state(M.lat.mps_sites(), ["up", "down"] * (L // 2), bc="finite")
params = {"mixer": True, "max_E_err": 1e-10, "max_S_err": 1e-6, "max_sweeps": a.max_sweeps,
          "trunc_params": {"chi_max": a.chi, "svd_min": 1e-10},
          "chi_list": {0: min(16, a.chi), 4: min(32, a.chi), 8: min(64, a.chi), 12: min(128, a.chi), 16: a.chi}}
t0 = time.time()
info = dmrg.run(psi, M, params)
t_dmrg = time.time() - t0

# ---- correlators sigma^a_i sigma^a_j (full L x L) -------------------------------------------------------------------
t1 = time.time()
sites = list(range(L))
if conserve is None:
    S = {c: 2 * np.real(psi.expectation_value(f"S{c}")) for c in "xyz"}
    CC = {c: 4 * np.real(psi.correlation_function(f"S{c}", f"S{c}", sites, sites)) for c in "xyz"}
else:   # S^+S^+ terms vanish in a fixed-S^z state, so sigma^x sigma^x = sigma^y sigma^y = S^+S^- + S^-S^+
    pm = np.real(psi.correlation_function("Sp", "Sm", sites, sites) + psi.correlation_function("Sm", "Sp", sites, sites))
    CC = {"x": pm, "y": pm, "z": 4 * np.real(psi.correlation_function("Sz", "Sz", sites, sites))}
    S = {"x": np.zeros(L), "y": np.zeros(L), "z": 2 * np.real(psi.expectation_value("Sz"))}
t_meas = time.time() - t1

def star_row(C, m, i=0):              # <sigma_i sigma*_{i+j}>, j=0 -> <sigma_i>
    r = np.roll(C[i], -i).copy(); r[0] = m[i]; return r

def star_avg(C, m):                   # site-averaged over i, j=0 entry the site-averaged |<sigma_i>|
    r = np.mean([np.roll(C[i], -i) for i in range(L)], 0); r[0] = np.mean(np.abs(m)); return r

bonds = 0.3 * sum(np.array([CC[c][i, (i + 1) % L] for i in range(L)]) for c in "xyz")     # includes bond (L-1, 0)
E = info["E"] / L
rec = {"L": L, "chi": a.chi, "conserve": a.conserve, "bc": "periodic", "t_s": t_dmrg, "t_meas_s": t_meas,
       "peak_rss_GB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6),
       "E_per_site": E, "sweeps": len(info["sweep_statistics"]["sweep"]), "chi_final": int(max(psi.chi)),
       "max_trunc_err": float(max(info["sweep_statistics"]["max_trunc_err"])),
       "bond_E_wrap": float(bonds[-1]), "bond_E_mean": float(bonds.mean()), "bond_E_spread": float(np.ptp(bonds)),
       "mag0": {c: float(S[c][0]) for c in "xyz"}, "mag_abs_max": {c: float(np.max(np.abs(S[c]))) for c in "xyz"},
       "E_bethe_inf": 1.2 * (0.25 - np.log(2))}
rows = {c: star_row(CC[c], S[c]) for c in "xyz"}
avg = {c: star_avg(CC[c], S[c]) for c in "xyz"}
rec["rows"] = {c: rows[c].tolist() for c in "xyz"}
rec["rows_avg"] = {c: avg[c].tolist() for c in "xyz"}
ref = os.path.join(a.reference_dir, f"(Jx,Jy,Jz,hx,hy,hz)=(0.30,0.30,0.30,0.00,0.00,0.00)_L={L}.npz")
if os.path.isfile(ref):
    f = np.load(ref)
    rec.update(E_ref=float(f["ener_exact"]) / L, dE_vs_ref=E - float(f["ener_exact"]) / L)
    for c in "xyz":
        R = f[f"{c}{c}_exact"]
        rref = star_row(R, np.diag(R))                               # reference file keeps <sigma_i> on its diagonal
        aref = np.mean([np.roll(R[i], -i) for i in range(L)], 0)
        rec[f"ref_mag0_{c}"] = float(R[0, 0])
        rec[f"{c}{c}_err_mean"] = float(np.mean(np.abs(avg[c][1:] - aref[1:])))
        rec[f"{c}{c}_err_max"] = float(np.max(np.abs(avg[c][1:] - aref[1:])))
        rec[f"{c}{c}_row0_vs_ref_max"] = float(np.max(np.abs(rows[c][1:] - rref[1:])))
open(a.out, "a").write(json.dumps(rec) + "\n")
print(json.dumps({k: v for k, v in rec.items() if k not in ("rows", "rows_avg")}), flush=True)
