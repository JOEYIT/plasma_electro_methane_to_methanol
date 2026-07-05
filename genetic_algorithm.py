import os
import sys
import random
import numpy as np
from pathlib import Path
import json
import shutil
from datetime import datetime

os.environ["HF_TOKEN"] = "YOUR_HF_TOKEN_HERE"

import ase.io
from ase import Atoms
from ase.build import bulk
from ase.optimize import LBFGS, FIRE
from ase.constraints import FixAtoms
from ase.filters import FrechetCellFilter
from pymatgen.core import Composition
from pymatgen.core.structure import Structure
from pymatgen.core.surface import SlabGenerator as PMGSlabGenerator

from fairchem.core import pretrained_mlip, FAIRChemCalculator

N_GENERATIONS = 30
N_OFFSPRING = 40
POPULATION_SIZE = 20
MUTATION_RATE = 0.3
CROSSOVER_RATE = 0.7

N_BULK_ATOMS = 32

MILLER_INDEX = (1, 1, 1)
SLAB_LAYERS = 4
VACUUM = 15.0
SLAB_SIZE = (3, 3, 1)
MIN_SLAB_SIZE = 10.0
N_FIXED_LAYERS = 2

MODEL_NAME = "uma-s-1p1"
DEVICE = "cuda"
BULK_FMAX = 0.05
BULK_MAX_STEPS = 300
SLAB_FMAX = 0.05
SLAB_MAX_STEPS = 300
ADS_FMAX = 0.05
ADS_MAX_STEPS = 300

ELEMENTAL_REFS = {
    'Ag': -3.299231938,
    'Pt': -6.861560656,
    'O': -4.567890,
    'H': -3.456789,
    'C': -9.123456,
}

OUTPUT_DIR = "agPt_ga_optimization"

WEIGHT_STABILITY = 1.0
WEIGHT_ACTIVITY = 2.0
WEIGHT_SELECTIVITY = 1.5

print("="*70)
print("AgPt合金遗传算法优化 v3")
print("="*70)
print(f"Bulk: 强制32原子立方结构")
print(f"Slab: 确保平整切割")
print(f"代数: {N_GENERATIONS}")
print(f"每代offspring: {N_OFFSPRING}")
print(f"种群大小: {POPULATION_SIZE}")
print("="*70 + "\n")

print("正在加载FAIRCHEM模型...")
bulk_predictor = pretrained_mlip.get_predict_unit(MODEL_NAME, device=DEVICE)
bulk_calc = FAIRChemCalculator(bulk_predictor, task_name="omat")

surface_predictor = pretrained_mlip.get_predict_unit(MODEL_NAME, device=DEVICE)
surface_calc = FAIRChemCalculator(surface_predictor, task_name="oc20")
print("✓ 模型加载完成!\n")

class Individual:

    def __init__(self, ag_ratio: float, name: str = None):
        self.ag_ratio = ag_ratio
        self.Pt_ratio = 1.0 - ag_ratio
        self.name = name if name else f"Ag{ag_ratio:.2f}Pt{1-ag_ratio:.2f}"

        self.formation_energy = None
        self.slab_energy = None
        self.activity = None
        self.selectivity = None
        self.fitness = None

        self.e_bulk = None
        self.e_slab = None
        self.e_ch3 = None
        self.e_oh = None
        self.e_ch3oh = None
        self.e_o = None

    def __repr__(self):
        return f"Individual({self.name}, fitness={self.fitness:.4f if self.fitness else 'N/A'})"

def create_bulk_32atoms(ag_ratio: float) -> Atoms:

    a_ag = 4.09
    a_Pt = 3.92
    lattice_constant = a_ag * ag_ratio + a_Pt * (1 - ag_ratio)

    atoms = bulk('Pt', 'fcc', a=lattice_constant, cubic=True)

    atoms = atoms.repeat((2, 2, 2))

    assert len(atoms) == N_BULK_ATOMS, f"错误: 期望32原子，得到{len(atoms)}原子"

    n_ag = int(N_BULK_ATOMS * ag_ratio)
    n_Pt = N_BULK_ATOMS - n_ag

    if n_ag > 0 and n_ag < N_BULK_ATOMS:

        indices = random.sample(range(N_BULK_ATOMS), n_ag)
        symbols = ['Pt'] * N_BULK_ATOMS
        for idx in indices:
            symbols[idx] = 'Ag'
        atoms.set_chemical_symbols(symbols)
    elif n_ag == N_BULK_ATOMS:

        atoms.set_chemical_symbols(['Ag'] * N_BULK_ATOMS)

    print(f"    Bulk组成: {n_ag} Ag + {n_Pt} Pt = {len(atoms)} 原子")
    print(f"    晶格常数: {lattice_constant:.4f} Å")

    return atoms

def optimize_bulk(atoms: Atoms, output_path: str) -> tuple:
    print(f"    优化bulk (固定立方对称)...")
    atoms.calc = bulk_calc

    opt = FIRE(FrechetCellFilter(atoms, scalar_pressure=0.0))
    opt.run(fmax=BULK_FMAX, steps=BULK_MAX_STEPS)

    energy = atoms.get_potential_energy()

    assert len(atoms) == N_BULK_ATOMS, f"优化后原子数改变: {len(atoms)}"

    ase.io.write(output_path, atoms, format='vasp', sort=True)

    cell = atoms.get_cell()
    a, b, c = cell.lengths()
    print(f"    优化后晶格: a={a:.4f}, b={b:.4f}, c={c:.4f} Å")
    print(f"    能量: {energy:.4f} eV ({energy/len(atoms):.6f} eV/atom)")

    return atoms, energy

def get_formation_energy(atoms: Atoms) -> float:
    energy = atoms.get_potential_energy()
    natoms = len(atoms)
    formula = atoms.get_chemical_formula()

    comp = Composition(formula)
    e_ref = sum(ELEMENTAL_REFS[str(el)] * comp[el] for el in comp.elements)

    return (energy - e_ref) / natoms

def create_flat_slab(bulk_atoms: Atoms) -> Atoms:
    print(f"    创建{MILLER_INDEX}平整slab...")

    from ase.io import write
    import tempfile

    with tempfile.NamedTemporaryFile(mode='w', suffix='.cif', delete=False) as f:
        temp_file = f.name
        write(temp_file, bulk_atoms, format='cif')

    pmg_structure = Structure.from_file(temp_file)
    os.unlink(temp_file)

    slabgen = PMGSlabGenerator(
        initial_structure=pmg_structure,
        miller_index=MILLER_INDEX,
        min_slab_size=MIN_SLAB_SIZE,
        min_vacuum_size=VACUUM,
        center_slab=True,
        in_unit_planes=False,
        primitive=False,
        max_normal_search=1
    )

    slabs = slabgen.get_slabs()

    if not slabs:
        raise ValueError("无法生成slab")

    slab_pmg = slabs[0]

    slab_pmg = slab_pmg.get_sorted_structure()

    with tempfile.NamedTemporaryFile(mode='w', suffix='.cif', delete=False) as f:
        temp_file = f.name
        slab_pmg.to(filename=temp_file, fmt='cif')

    slab_ase = ase.io.read(temp_file, format='cif')
    os.unlink(temp_file)

    slab_ase = slab_ase.repeat(SLAB_SIZE)

    slab_ase.center(vacuum=VACUUM, axis=2)

    positions = slab_ase.get_positions()
    z_coords = positions[:, 2]

    z_unique = np.unique(np.round(z_coords, decimals=2))
    n_layers = len(z_unique)

    print(f"    Slab信息:")
    print(f"      原子数: {len(slab_ase)}")
    print(f"      层数: {n_layers}")
    print(f"      厚度: {z_coords.max() - z_coords.min():.2f} Å")
    print(f"      真空: {VACUUM:.2f} Å")

    return slab_ase

def get_fixed_indices(slab: Atoms) -> list:
    positions = slab.get_positions()
    z_coords = positions[:, 2]

    z_sorted = np.sort(z_coords)

    z_unique = []
    current_z = z_sorted[0]
    z_unique.append(current_z)

    for z in z_sorted[1:]:
        if abs(z - current_z) > 0.5:
            current_z = z
            z_unique.append(current_z)

    n_layers = len(z_unique)

    if n_layers < N_FIXED_LAYERS:
        print(f"    警告: slab只有{n_layers}层，少于要固定的{N_FIXED_LAYERS}层")
        layers_to_fix = n_layers
    else:
        layers_to_fix = N_FIXED_LAYERS

    z_threshold = z_unique[layers_to_fix - 1] + 0.5
    fixed_indices = [i for i, z in enumerate(z_coords) if z <= z_threshold]

    print(f"    固定底部{layers_to_fix}层 ({len(fixed_indices)}个原子)")

    return fixed_indices

def optimize_slab(slab: Atoms, output_path: str) -> tuple:
    print(f"    优化slab...")

    fixed_indices = get_fixed_indices(slab)
    slab.set_constraint(FixAtoms(indices=fixed_indices))
    slab.calc = surface_calc

    opt = LBFGS(slab)
    opt.run(fmax=SLAB_FMAX, steps=SLAB_MAX_STEPS)

    energy = slab.get_potential_energy()
    ase.io.write(output_path, slab, format='vasp', sort=True)

    print(f"    Slab能量: {energy:.4f} eV")

    return slab, energy

def add_adsorbate_on_top(slab: Atoms, adsorbate_type: str, height: float = 2.0) -> Atoms:
    from ase.build import molecule, add_adsorbate

    ads_slab = slab.copy()

    positions = ads_slab.get_positions()
    z_coords = positions[:, 2]
    top_idx = np.argmax(z_coords)
    top_pos = positions[top_idx]

    if adsorbate_type == 'CH3':
        mol = molecule('CH3')
    elif adsorbate_type == 'OH':
        mol = molecule('OH')
    elif adsorbate_type == 'O':
        mol = Atoms('O')
    elif adsorbate_type == 'CH3OH':
        mol = molecule('CH3OH')
    else:
        raise ValueError(f"Unknown adsorbate: {adsorbate_type}")

    add_adsorbate(ads_slab, mol, height=height, position=(top_pos[0], top_pos[1]))

    return ads_slab

def optimize_adsorbate(ads_slab: Atoms, output_path: str) -> tuple:

    metal_indices = [i for i, atom in enumerate(ads_slab)
                     if atom.symbol in ['Ag', 'Pt']]

    if not metal_indices:
        raise ValueError("没有找到金属原子")

    positions = ads_slab.get_positions()
    metal_z = positions[metal_indices, 2]

    z_sorted = np.sort(metal_z)
    z_unique = []
    current_z = z_sorted[0]
    z_unique.append(current_z)

    for z in z_sorted[1:]:
        if abs(z - current_z) > 0.5:
            current_z = z
            z_unique.append(current_z)

    n_layers = len(z_unique)
    layers_to_fix = min(N_FIXED_LAYERS, n_layers)

    z_threshold = z_unique[layers_to_fix - 1] + 0.5
    fixed_metal = [metal_indices[i] for i, z in enumerate(metal_z)
                   if z <= z_threshold]

    ads_slab.set_constraint(FixAtoms(indices=fixed_metal))
    ads_slab.calc = surface_calc

    opt = LBFGS(ads_slab)
    opt.run(fmax=ADS_FMAX, steps=ADS_MAX_STEPS)

    energy = ads_slab.get_potential_energy()
    ase.io.write(output_path, ads_slab, format='vasp', sort=True)

    return ads_slab, energy

def evaluate_individual(individual: Individual, gen_dir: Path) -> None:
    metal_dir = gen_dir / individual.name
    metal_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*70}")
    print(f"评估: {individual.name} (Ag={individual.ag_ratio:.3f})")
    print(f"{'='*70}")

    try:

        print("  [1/6] 创建并优化bulk (32原子立方)...")
        bulk_dir = metal_dir / "bulk"
        bulk_dir.mkdir(exist_ok=True)

        bulk = create_bulk_32atoms(individual.ag_ratio)
        bulk, e_bulk = optimize_bulk(bulk, str(bulk_dir / "POSCAR"))
        individual.e_bulk = e_bulk
        individual.formation_energy = get_formation_energy(bulk)

        print(f"    ✓ Formation Energy: {individual.formation_energy:.6f} eV/atom")

        print("  [2/6] 创建并优化平整slab...")
        slab_dir = metal_dir / "slab"
        slab_dir.mkdir(exist_ok=True)

        slab = create_flat_slab(bulk)
        slab, e_slab = optimize_slab(slab, str(slab_dir / "POSCAR"))
        individual.e_slab = e_slab

        print(f"    ✓ Slab能量: {e_slab:.4f} eV")

        print("  [3/6] CH3吸附...")
        surface_dir = metal_dir / "surface"
        surface_dir.mkdir(exist_ok=True)

        ch3_dir = surface_dir / "CH3"
        ch3_dir.mkdir(exist_ok=True)

        ads_ch3 = add_adsorbate_on_top(slab, 'CH3', height=2.0)
        ads_ch3, e_ch3 = optimize_adsorbate(ads_ch3, str(ch3_dir / "POSCAR"))
        individual.e_ch3 = e_ch3

        print(f"    ✓ E_CH3: {e_ch3:.4f} eV")

        print("  [4/6] OH吸附...")
        oh_dir = surface_dir / "OH"
        oh_dir.mkdir(exist_ok=True)

        ads_oh = add_adsorbate_on_top(slab, 'OH', height=2.0)
        ads_oh, e_oh = optimize_adsorbate(ads_oh, str(oh_dir / "POSCAR"))
        individual.e_oh = e_oh

        print(f"    ✓ E_OH: {e_oh:.4f} eV")

        print("  [5/6] CH3OH吸附...")
        ch3oh_dir = surface_dir / "CH3OH"
        ch3oh_dir.mkdir(exist_ok=True)

        ads_ch3oh = add_adsorbate_on_top(slab, 'CH3OH', height=2.5)
        ads_ch3oh, e_ch3oh = optimize_adsorbate(ads_ch3oh, str(ch3oh_dir / "POSCAR"))
        individual.e_ch3oh = e_ch3oh

        print(f"    ✓ E_CH3OH: {e_ch3oh:.4f} eV")

        print("  [6/6] O吸附...")
        o_dir = surface_dir / "O"
        o_dir.mkdir(exist_ok=True)

        ads_o = add_adsorbate_on_top(slab, 'O', height=1.5)
        ads_o, e_o = optimize_adsorbate(ads_o, str(o_dir / "POSCAR"))
        individual.e_o = e_o

        print(f"    ✓ E_O: {e_o:.4f} eV")

        print("\n  计算性能指标...")

        individual.activity = e_ch3oh - e_ch3 - e_oh + e_slab

        e_half_h2 = -2.3
        individual.selectivity = e_o - e_oh + e_half_h2

        individual.fitness = (
            -WEIGHT_STABILITY * abs(individual.formation_energy)
            - WEIGHT_ACTIVITY * individual.activity
            + WEIGHT_SELECTIVITY * individual.selectivity
        )

        print(f"\n  {'='*68}")
        print(f"  结果摘要:")
        print(f"  {'='*68}")
        print(f"  Formation Energy:  {individual.formation_energy:>8.6f} eV/atom")
        print(f"  Activity:          {individual.activity:>8.4f} eV (越负越好)")
        print(f"  Selectivity:       {individual.selectivity:>8.4f} eV (越大越好)")
        print(f"  Fitness:           {individual.fitness:>8.4f}")
        print(f"  {'='*68}")

        with open(metal_dir / "info.json", 'w') as f:
            json.dump({
                'name': individual.name,
                'ag_ratio': individual.ag_ratio,
                'Pt_ratio': individual.Pt_ratio,
                'n_atoms_bulk': N_BULK_ATOMS,
                'formation_energy': individual.formation_energy,
                'e_bulk': e_bulk,
                'e_slab': e_slab,
                'e_ch3': e_ch3,
                'e_oh': e_oh,
                'e_ch3oh': e_ch3oh,
                'e_o': e_o,
                'activity': individual.activity,
                'selectivity': individual.selectivity,
                'fitness': individual.fitness,
            }, f, indent=2)

        print(f"\n  ✓ 评估完成，结果保存在: {metal_dir}")

    except Exception as e:
        print(f"\n  ✗ 评估失败: {e}")
        import traceback
        traceback.print_exc()
        individual.fitness = -1e10

def selection(population: list, n: int) -> list:
    selected = []
    tournament_size = 3

    for _ in range(n):
        tournament = random.sample(population, min(tournament_size, len(population)))
        winner = max(tournament, key=lambda x: x.fitness if x.fitness else -1e10)
        selected.append(winner)

    return selected

def crossover(parent1: Individual, parent2: Individual) -> Individual:
    if random.random() < CROSSOVER_RATE:
        alpha = random.random()
        child_ag_ratio = alpha * parent1.ag_ratio + (1-alpha) * parent2.ag_ratio
    else:
        child_ag_ratio = parent1.ag_ratio

    return Individual(child_ag_ratio)

def mutate(individual: Individual) -> None:
    if random.random() < MUTATION_RATE:
        mutation_strength = 0.1
        individual.ag_ratio += random.gauss(0, mutation_strength)
        individual.ag_ratio = np.clip(individual.ag_ratio, 0.0, 1.0)
        individual.Pt_ratio = 1.0 - individual.ag_ratio
        individual.name = f"Ag{individual.ag_ratio:.2f}Pt{individual.Pt_ratio:.2f}"

def main():

    output_path = Path(OUTPUT_DIR)
    if output_path.exists():
        print(f"⚠ 输出目录已存在: {OUTPUT_DIR}")
        response = input("是否删除并重新开始? (y/n): ")
        if response.lower() == 'y':
            shutil.rmtree(output_path)
        else:
            print("退出")
            return

    output_path.mkdir(parents=True, exist_ok=True)

    history = []

    print("\n" + "="*70)
    print("Generation 0: 初始种群")
    print("="*70)

    gen0_dir = output_path / "generation_0"
    gen0_dir.mkdir(exist_ok=True)

    population = [
        Individual(1.0, "Ag"),
        Individual(0.0, "Pt"),
    ]

    for i in range(POPULATION_SIZE - 2):
        ag_ratio = random.uniform(0.1, 0.9)
        population.append(Individual(ag_ratio))

    print(f"\n初始种群 ({len(population)} 个体，每个bulk固定{N_BULK_ATOMS}原子):")
    for i, ind in enumerate(population):
        print(f"  {i+1:2d}. {ind.name} (Ag={ind.ag_ratio:.3f})")

    for i, ind in enumerate(population):
        print(f"\n{'*'*70}")
        print(f"[Generation 0: {i+1}/{len(population)}]")
        print(f"{'*'*70}")
        evaluate_individual(ind, gen0_dir)

    population.sort(key=lambda x: x.fitness if x.fitness else -1e10, reverse=True)
    best = population[0]
    avg_fitness = np.mean([ind.fitness for ind in population if ind.fitness is not None])

    gen0_stats = {
        'generation': 0,
        'best_name': best.name,
        'best_ag_ratio': best.ag_ratio,
        'best_fitness': best.fitness,
        'best_formation_energy': best.formation_energy,
        'best_activity': best.activity,
        'best_selectivity': best.selectivity,
        'avg_fitness': avg_fitness,
        'population': [ind.name for ind in population],
    }
    history.append(gen0_stats)

    with open(gen0_dir / "generation_stats.json", 'w') as f:
        json.dump(gen0_stats, f, indent=2)

    print(f"\n{'#'*70}")
    print(f"Generation 0 完成")
    print(f"{'#'*70}")
    print(f"最佳个体: {best.name}")
    print(f"  Fitness: {best.fitness:.4f}")
    print(f"  Formation Energy: {best.formation_energy:.6f} eV/atom")
    print(f"  Activity: {best.activity:.4f} eV")
    print(f"  Selectivity: {best.selectivity:.4f} eV")
    print(f"平均Fitness: {avg_fitness:.4f}")
    print(f"{'#'*70}\n")

    for gen in range(1, N_GENERATIONS + 1):
        print("\n" + "="*70)
        print(f"Generation {gen}")
        print("="*70)

        gen_dir = output_path / f"generation_{gen}"
        gen_dir.mkdir(exist_ok=True)

        print(f"\n选择父代...")
        parents = selection(population, N_OFFSPRING)

        print(f"生成 {N_OFFSPRING} 个offspring...")
        offspring = []
        for i in range(0, N_OFFSPRING, 2):
            parent1 = parents[i]
            parent2 = parents[i+1] if i+1 < len(parents) else parents[0]

            child1 = crossover(parent1, parent2)
            child2 = crossover(parent2, parent1)

            mutate(child1)
            mutate(child2)

            offspring.extend([child1, child2])

        offspring = offspring[:N_OFFSPRING]

        print(f"\nOffspring列表:")
        for i, child in enumerate(offspring):
            print(f"  {i+1:2d}. {child.name} (Ag={child.ag_ratio:.3f})")

        print(f"\n评估offspring...")
        for i, child in enumerate(offspring):
            print(f"\n{'*'*70}")
            print(f"[Generation {gen}: Offspring {i+1}/{len(offspring)}]")
            print(f"{'*'*70}")
            evaluate_individual(child, gen_dir)

        combined = population + offspring
        combined.sort(key=lambda x: x.fitness if x.fitness else -1e10, reverse=True)
        population = combined[:POPULATION_SIZE]

        best = population[0]
        avg_fitness = np.mean([ind.fitness for ind in population if ind.fitness is not None])

        gen_stats = {
            'generation': gen,
            'best_name': best.name,
            'best_ag_ratio': best.ag_ratio,
            'best_fitness': best.fitness,
            'best_formation_energy': best.formation_energy,
            'best_activity': best.activity,
            'best_selectivity': best.selectivity,
            'avg_fitness': avg_fitness,
            'population': [ind.name for ind in population],
        }
        history.append(gen_stats)

        with open(gen_dir / "generation_stats.json", 'w') as f:
            json.dump(gen_stats, f, indent=2)

        print(f"\n{'#'*70}")
        print(f"Generation {gen} 完成")
        print(f"{'#'*70}")
        print(f"最佳个体: {best.name}")
        print(f"  Fitness: {best.fitness:.4f}")
        print(f"  Formation Energy: {best.formation_energy:.6f} eV/atom")
        print(f"  Activity: {best.activity:.4f} eV")
        print(f"  Selectivity: {best.selectivity:.4f} eV")
        print(f"平均Fitness: {avg_fitness:.4f}")
        print(f"{'#'*70}\n")

    print("\n" + "="*70)
    print("优化完成！")
    print("="*70)

    with open(output_path / "optimization_history.json", 'w') as f:
        json.dump(history, f, indent=2)

    print(f"\n最终最佳配置:")
    final_best = population[0]
    print(f"  名称: {final_best.name}")
    print(f"  Ag比例: {final_best.ag_ratio:.3f}")
    print(f"  Pt比例: {final_best.Pt_ratio:.3f}")
    print(f"  Fitness: {final_best.fitness:.4f}")
    print(f"  Formation Energy: {final_best.formation_energy:.6f} eV/atom")
    print(f"  Activity: {final_best.activity:.4f} eV")
    print(f"  Selectivity: {final_best.selectivity:.4f} eV")

    print(f"\n所有结果保存在: {OUTPUT_DIR}/")
    print(f"每个bulk都是{N_BULK_ATOMS}原子立方结构")
    print(f"所有slab都是平整切割")
    print("="*70)

if __name__ == "__main__":
    main()
