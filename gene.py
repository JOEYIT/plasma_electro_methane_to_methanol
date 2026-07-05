import numpy as np
import random
import csv
import warnings
from pathlib import Path
from ase import Atoms
from ase.io import read, write
from ase.build import fcc111

warnings.filterwarnings("ignore")

N_LAYERS  = 4
VACUUM    = 10.0
SUPERCELL = (3, 3)

CIF_DIR = Path(".")
OUT_DIR = Path("./structures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

C_METAL_BOND = 2.05
O_METAL_BOND = 2.10
C_H_BOND     = 1.09
O_H_BOND     = 0.97

HOST_PROB = 0.64

BASE_COUNTS = {
    "Ag": 85,
    "Au":  21,
    "Pd": 15,
    "Pt":  7,
    "Cu":  15,
    "Ir":  12,
    "Co":  11,
    "Fe":  5,
}
ALL_ELEMENTS = list(BASE_COUNTS.keys())

def pbc_delta2d(pa, pb, a1, a2):
    d = pb - pa
    mat = np.column_stack([a1, a2])
    s = np.linalg.solve(mat, d)
    s -= np.round(s)
    return s[0] * a1 + s[1] * a2

def wrap2d(v, a1, a2):
    mat = np.column_stack([a1, a2])
    s = np.linalg.solve(mat, v)
    s -= np.floor(s)
    return s[0] * a1 + s[1] * a2

def find_hollows_sorted(top_pos, ch3_xy, a1, a2, nn_dist):
    hollows = []
    for ci in range(len(top_pos)):
        p0 = top_pos[ci]
        nns = []
        for cj in range(len(top_pos)):
            if ci == cj: continue
            d = pbc_delta2d(p0, top_pos[cj], a1, a2)
            if abs(np.linalg.norm(d) - nn_dist) < 0.15:
                nns.append(d)
        angles = [np.arctan2(n[1], n[0]) for n in nns]
        nns = [nns[i] for i in np.argsort(angles)]
        for k in range(len(nns)):
            d1 = nns[k]
            d2 = nns[(k + 1) % len(nns)]
            if abs(np.linalg.norm(d1 - d2) - nn_dist) < 0.15:
                center = wrap2d(p0 + (d1 + d2) / 3.0, a1, a2)
                hollows.append(np.round(center, 5))

    unique = []
    for h in hollows:
        dup = False
        for u in unique:
            if np.linalg.norm(pbc_delta2d(h, u, a1, a2)) < 0.1:
                dup = True; break
        if not dup:
            unique.append(h)

    unique.sort(key=lambda h: np.linalg.norm(pbc_delta2d(ch3_xy, h, a1, a2)))
    return unique

print("=" * 62)
print("Reading CIF files ...")
print("=" * 62)

lattice = {}
for elem in ALL_ELEMENTS:
    cif_path = CIF_DIR / f"{elem}.cif"
    if not cif_path.exists():
        raise FileNotFoundError(f"Missing: {cif_path.resolve()}")
    bulk = read(str(cif_path))
    a = float(bulk.get_cell()[0, 0])
    lattice[elem] = a
    print(f"  {elem:2s}  a = {a:.4f} Å  →  {BASE_COUNTS[elem]} structures")

def build_template(host_elem, a):

    slab = fcc111(host_elem,
                  size=(SUPERCELL[0], SUPERCELL[1], N_LAYERS),
                  a=a, vacuum=VACUUM,
                  orthogonal=False, periodic=True)

    pos = slab.get_positions()
    slab.translate([0, 0, -pos[:, 2].min()])
    pos = slab.get_positions()

    z_max  = float(pos[:, 2].max())
    cell   = slab.cell
    a1     = cell[0, :2].copy()
    a2     = cell[1, :2].copy()
    n_metal = len(slab)

    z_tol   = 0.3
    top_idx = [i for i, p in enumerate(pos) if abs(p[2] - z_max) < z_tol]
    top_pos = pos[top_idx, :2].copy()

    nn_dist = a / np.sqrt(2)

    cell_center = 0.5 * a1 + 0.5 * a2
    dists = [np.linalg.norm(pbc_delta2d(cell_center, top_pos[i], a1, a2))
             for i in range(len(top_idx))]
    ch3_local = int(np.argmin(dists))
    ch3_idx   = top_idx[ch3_local]
    ch3_xy    = top_pos[ch3_local].copy()

    target_xy = 0.5 * a1 + 0.5 * a2
    shift = pbc_delta2d(ch3_xy, target_xy, a1, a2)
    pos[:, 0] += shift[0]
    pos[:, 1] += shift[1]

    mat = np.column_stack([a1, a2])
    for i in range(len(pos)):
        s = np.linalg.solve(mat, pos[i, :2])
        s -= np.floor(s)
        pos[i, :2] = s[0] * a1 + s[1] * a2
    slab.set_positions(pos)
    pos = slab.get_positions()
    top_pos = pos[top_idx, :2].copy()
    ch3_xy  = top_pos[ch3_local].copy()

    hollows = find_hollows_sorted(top_pos, ch3_xy, a1, a2, nn_dist)

    oh_xy = hollows[6]

    C_pos = np.array([ch3_xy[0], ch3_xy[1], z_max + C_METAL_BOND])
    polar = np.pi - np.arccos(-1.0 / 3.0)
    H_CH3 = [
        C_pos + np.array([C_H_BOND * np.sin(polar) * np.cos(phi),
                          C_H_BOND * np.sin(polar) * np.sin(phi),
                          C_H_BOND * np.cos(polar)])
        for phi in [0.0, 2 * np.pi / 3, 4 * np.pi / 3]
    ]

    O_pos    = np.array([oh_xy[0], oh_xy[1], z_max + O_METAL_BOND])
    H_OH_pos = np.array([oh_xy[0], oh_xy[1], z_max + O_METAL_BOND + O_H_BOND])

    ads = Atoms(
        symbols=["C", "H", "H", "H", "O", "H"],
        positions=[C_pos] + H_CH3 + [O_pos, H_OH_pos],
        cell=slab.cell, pbc=slab.pbc,
    )

    ch3_oh_dist = np.linalg.norm(
        pbc_delta2d(ch3_xy, oh_xy, a1, a2)
    )

    meta = dict(
        z_max=z_max, a1=a1, a2=a2, n_metal=n_metal,
        top_idx=top_idx, ch3_idx=ch3_idx,
        ch3_xy=ch3_xy, oh_xy=oh_xy,
        C_pos=C_pos, O_pos=O_pos,
        nn_dist=nn_dist, ch3_oh_dist=ch3_oh_dist,
        hollows=hollows,
    )
    return slab, ads, meta

def composition_name(counts):
    parts = sorted([(cnt, e) for e, cnt in counts.items() if cnt > 0], reverse=True)
    return "".join(f"{e}{cnt}" for cnt, e in parts)

tasks = []
for host, n_structs in BASE_COUNTS.items():
    for k in range(n_structs):
        tasks.append((host, len(tasks) * 137 + 1))

total = len(tasks)
print(f"\n{'='*62}")
print(f"Generating {total} structures (hexagonal rhombic cell) ...")
print(f"{'='*62}\n")

summary_rows = []
name_counter  = {}
template_cache = {}

for struct_id, (host, seed) in enumerate(tasks):
    if host not in template_cache:
        print(f"  Building {host} template (a={lattice[host]:.4f} Å) ...")
        tmpl = build_template(host, lattice[host])
        template_cache[host] = tmpl
        meta = tmpl[2]
        print(f"    cell: {tmpl[0].cell[0,0]:.3f} x {tmpl[0].cell[1,1]:.3f} Å  "
              f"| {meta['n_metal']} metal atoms")
        print(f"    CH3 top-site:  ({meta['ch3_xy'][0]:.3f}, {meta['ch3_xy'][1]:.3f})")
        print(f"    OH  hollow:    ({meta['oh_xy'][0]:.3f}, {meta['oh_xy'][1]:.3f})")
        print(f"    CH3–OH dist:   {meta['ch3_oh_dist']:.3f} Å  "
              f"(nn={meta['nn_dist']:.3f} Å, ≈{meta['ch3_oh_dist']/meta['nn_dist']:.1f}×nn)")

    template, ads, meta = template_cache[host]
    n_metal = meta["n_metal"]

    dopants     = [e for e in ALL_ELEMENTS if e != host]
    dopant_prob = (1 - HOST_PROB) / len(dopants)
    elements    = [host] + dopants
    probs       = [HOST_PROB] + [dopant_prob] * len(dopants)

    rng     = random.Random(seed)
    symbols = rng.choices(elements, weights=probs, k=n_metal)

    slab = template.copy()
    slab.set_chemical_symbols(symbols)
    final = slab + ads

    counts = {e: symbols.count(e) for e in ALL_ELEMENTS}

    base_name = composition_name(counts)
    name_counter[base_name] = name_counter.get(base_name, 0) + 1
    occ  = name_counter[base_name]
    name = base_name if occ == 1 else f"{base_name}_{occ}"

    write(str(OUT_DIR / f"{name}.vasp"), final, format="vasp", direct=False, sort=True)
    write(str(OUT_DIR / f"{name}.cif"),  final, format="cif")

    summary_rows.append({
        "id": name, "base": host, "n_metal": n_metal,
        **{e: counts[e] for e in ALL_ELEMENTS},
        "host_frac": f"{counts[host]/n_metal:.3f}",
        "CH3_OH_dist_Ang": f"{meta['ch3_oh_dist']:.3f}",
    })

    minor_str = "  ".join(
        f"{e}={counts[e]}" for e in ALL_ELEMENTS if e != host and counts[e] > 0
    )
    print(f"  [{struct_id+1:3d}/{total}]  base={host}  {name:<45s}  {minor_str}")

csv_path = Path("./batch_summary.csv")
with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
    writer.writeheader()
    writer.writerows(summary_rows)

print(f"\n{'='*62}")
print(f"Done!  {total} structures → ./structures/")
print(f"Summary → ./batch_summary.csv")
print(f"\nBase distribution:")
for host, n in BASE_COUNTS.items():
    print(f"  {host:2s}  {n:2d} structures  {'█'*n}")
print(f"\nCell type  : hexagonal rhombic (orthogonal=False)")
print(f"Supercell  : {SUPERCELL[0]}×{SUPERCELL[1]}, {N_LAYERS} layers")
print(f"Vacuum     : ~{VACUUM*2:.0f} Å")
print(f"CH3        : top-site, C at cell center, 3H tetrahedral upward")
print(f"OH         : 2nd-nearest fcc-hollow (skips one hollow), OH ⊥ slab")
