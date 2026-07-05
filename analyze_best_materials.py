import json
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple, Optional

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

OUTPUT_DIR = "agPt_ga_optimization"

INVALID_FITNESS_THRESHOLD = -1e9

class MaterialData:

    def __init__(self, gen: int, name: str, info: dict):
        self.generation = gen
        self.name = name

        self.ag_ratio = info.get('ag_ratio') or info.get('Ag_ratio')
        self.pt_ratio = info.get('pt_ratio') or info.get('Pt_ratio')
        self.formation_energy = info.get('formation_energy')
        self.activity = info.get('activity')
        self.selectivity = info.get('selectivity')
        self.fitness = info.get('fitness')

    def __repr__(self):
        return f"{self.name} (Gen {self.generation})"

def load_all_materials(output_dir: str) -> List[MaterialData]:
    output_path = Path(output_dir)
    all_materials = []

    required_field_groups = {
        'ag_ratio': ['ag_ratio', 'Ag_ratio'],
        'pt_ratio': ['pt_ratio', 'Pt_ratio'],
        'formation_energy': ['formation_energy'],
        'activity': ['activity'],
        'selectivity': ['selectivity'],
        'fitness': ['fitness']
    }

    gen_dirs = sorted([d for d in output_path.iterdir()
                      if d.is_dir() and d.name.startswith("generation_")])

    for gen_dir in gen_dirs:
        try:
            gen_num = int(gen_dir.name.split("_")[1])
        except (IndexError, ValueError):
            print(f"⚠ 警告: 跳过无效的目录名 {gen_dir.name}")
            continue

        metal_dirs = [d for d in gen_dir.iterdir()
                     if d.is_dir() and (d / "info.json").exists()]

        for metal_dir in metal_dirs:
            info_file = metal_dir / "info.json"

            try:
                with open(info_file, 'r', encoding='utf-8') as f:
                    info = json.load(f)

                missing_fields = []
                for field_key, possible_names in required_field_groups.items():
                    if not any(name in info for name in possible_names):
                        missing_fields.append(field_key)

                if missing_fields:
                    print(f"⚠ 警告: {metal_dir.name} 缺少字段 {missing_fields}")
                    continue

                if info.get('fitness') is None or info['fitness'] <= INVALID_FITNESS_THRESHOLD:
                    continue

                material = MaterialData(gen_num, metal_dir.name, info)

                if material.ag_ratio is None or material.pt_ratio is None:
                    print(f"⚠ 警告: {metal_dir.name} 数据不完整")
                    continue

                all_materials.append(material)

            except json.JSONDecodeError:
                print(f"⚠ 警告: 无法解析 {info_file}")
            except KeyError as e:
                print(f"⚠ 警告: {metal_dir.name} 数据格式错误: {e}")
            except Exception as e:
                print(f"⚠ 警告: 加载 {metal_dir.name} 时出错: {e}")

    return all_materials

def find_best_materials(materials: List[MaterialData]) -> Dict[str, MaterialData]:

    best_stability = min(materials, key=lambda m: m.formation_energy)

    best_activity = min(materials, key=lambda m: m.activity)

    best_selectivity = max(materials, key=lambda m: m.selectivity)

    best_overall = max(materials, key=lambda m: m.fitness)

    return {
        'stability': best_stability,
        'activity': best_activity,
        'selectivity': best_selectivity,
        'overall': best_overall,
    }

def print_material_details(material: MaterialData, category: str):
    print(f"\n{'='*70}")
    print(f"🏆 {category}")
    print(f"{'='*70}")
    print(f"材料名称:         {material.name}")
    print(f"来源代数:         Generation {material.generation}")
    print(f"组成:")
    print(f"  Ag比例:         {material.ag_ratio:.3f} ({material.ag_ratio*100:.1f}%)")
    print(f"  Pt比例:         {material.pt_ratio:.3f} ({material.pt_ratio*100:.1f}%)")
    print(f"\n性能指标:")
    print(f"  Formation Energy:  {material.formation_energy:>8.6f} eV/atom (越负越稳定)")
    print(f"  Activity:          {material.activity:>8.4f} eV (越负越好)")
    print(f"  Selectivity:       {material.selectivity:>8.4f} eV (越大越好)")
    print(f"  Overall Fitness:   {material.fitness:>8.4f}")
    print(f"{'='*70}")

def plot_top_materials_comparison(materials: List[MaterialData],
                                  best: Dict[str, MaterialData],
                                  output_dir: str):

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    all_ag_ratios = [m.ag_ratio for m in materials]
    all_formation = [m.formation_energy for m in materials]
    all_activity = [m.activity for m in materials]
    all_selectivity = [m.selectivity for m in materials]
    all_fitness = [m.fitness for m in materials]

    ax = axes[0, 0]
    ax.scatter(all_ag_ratios, all_formation, alpha=0.3, s=30, c='gray', label='All materials')

    best_stab = best['stability']
    ax.scatter(best_stab.ag_ratio, best_stab.formation_energy,
              s=200, c='red', marker='*', edgecolors='black', linewidth=2,
              label=f'Best: {best_stab.name}', zorder=5)

    ax.set_xlabel('Ag Ratio', fontsize=11)
    ax.set_ylabel('Formation Energy (eV/atom)', fontsize=11)
    ax.set_title('Stability (Formation Energy)', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='k', linestyle='--', linewidth=1, alpha=0.5)

    ax = axes[0, 1]
    ax.scatter(all_ag_ratios, all_activity, alpha=0.3, s=30, c='gray', label='All materials')

    best_act = best['activity']
    ax.scatter(best_act.ag_ratio, best_act.activity,
              s=200, c='blue', marker='*', edgecolors='black', linewidth=2,
              label=f'Best: {best_act.name}', zorder=5)

    ax.set_xlabel('Ag Ratio', fontsize=11)
    ax.set_ylabel('Activity (eV)', fontsize=11)
    ax.set_title('Activity (CH3+OH→CH3OH) - Lower is Better', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='k', linestyle='--', linewidth=1, alpha=0.5)

    ax = axes[1, 0]
    ax.scatter(all_ag_ratios, all_selectivity, alpha=0.3, s=30, c='gray', label='All materials')

    best_sel = best['selectivity']
    ax.scatter(best_sel.ag_ratio, best_sel.selectivity,
              s=200, c='green', marker='*', edgecolors='black', linewidth=2,
              label=f'Best: {best_sel.name}', zorder=5)

    ax.set_xlabel('Ag Ratio', fontsize=11)
    ax.set_ylabel('Selectivity (eV)', fontsize=11)
    ax.set_title('Selectivity (OH Oxidation) - Higher is Better', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    scatter = ax.scatter(all_activity, all_selectivity,
                        c=all_fitness, cmap='viridis',
                        alpha=0.6, s=50, edgecolors='black', linewidth=0.5)

    ax.scatter(best_act.activity, best_act.selectivity,
              s=200, c='blue', marker='*', edgecolors='black', linewidth=2,
              label=f'Best Activity: {best_act.name}', zorder=5)

    ax.scatter(best_sel.activity, best_sel.selectivity,
              s=200, c='green', marker='*', edgecolors='black', linewidth=2,
              label=f'Best Selectivity: {best_sel.name}', zorder=5)

    best_over = best['overall']
    ax.scatter(best_over.activity, best_over.selectivity,
              s=200, c='gold', marker='*', edgecolors='black', linewidth=2,
              label=f'Best Overall: {best_over.name}', zorder=5)

    ax.set_xlabel('Activity (eV) - Lower is Better', fontsize=11)
    ax.set_ylabel('Selectivity (eV) - Higher is Better', fontsize=11)
    ax.set_title('Activity vs Selectivity Trade-off', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9, loc='best')
    ax.grid(True, alpha=0.3)

    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Overall Fitness', fontsize=10)

    plt.tight_layout()

    plot_file = Path(output_dir) / "best_materials_comparison.png"
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    print(f"\n✓ 对比图已保存: {plot_file}")
    plt.close()

def create_top_n_table(materials: List[MaterialData], n: int = 10):

    print(f"\n{'='*70}")
    print(f"📊 各指标 Top {n} 材料")
    print(f"{'='*70}")

    print(f"\n🥇 Top {n} 稳定性 (Formation Energy最负)")
    print(f"{'-'*70}")
    print(f"{'排名':<6} {'材料':<20} {'Ag比例':<12} {'Formation E':<15}")
    print(f"{'-'*70}")

    sorted_stability = sorted(materials, key=lambda m: m.formation_energy)[:n]
    for i, m in enumerate(sorted_stability, 1):
        print(f"{i:<6} {m.name:<20} {m.ag_ratio:>6.3f} ({m.ag_ratio*100:>5.1f}%)  {m.formation_energy:>10.6f} eV/atom")

    print(f"\n🥇 Top {n} 活性 (Activity最负)")
    print(f"{'-'*70}")
    print(f"{'排名':<6} {'材料':<20} {'Ag比例':<12} {'Activity':<15}")
    print(f"{'-'*70}")

    sorted_activity = sorted(materials, key=lambda m: m.activity)[:n]
    for i, m in enumerate(sorted_activity, 1):
        print(f"{i:<6} {m.name:<20} {m.ag_ratio:>6.3f} ({m.ag_ratio*100:>5.1f}%)  {m.activity:>10.4f} eV")

    print(f"\n🥇 Top {n} 选择性 (Selectivity最大)")
    print(f"{'-'*70}")
    print(f"{'排名':<6} {'材料':<20} {'Ag比例':<12} {'Selectivity':<15}")
    print(f"{'-'*70}")

    sorted_selectivity = sorted(materials, key=lambda m: m.selectivity, reverse=True)[:n]
    for i, m in enumerate(sorted_selectivity, 1):
        print(f"{i:<6} {m.name:<20} {m.ag_ratio:>6.3f} ({m.ag_ratio*100:>5.1f}%)  {m.selectivity:>10.4f} eV")

    print(f"\n🥇 Top {n} 综合性能 (Overall Fitness)")
    print(f"{'-'*70}")
    print(f"{'排名':<6} {'材料':<20} {'Ag比例':<12} {'Fitness':<15}")
    print(f"{'-'*70}")

    sorted_overall = sorted(materials, key=lambda m: m.fitness, reverse=True)[:n]
    for i, m in enumerate(sorted_overall, 1):
        print(f"{i:<6} {m.name:<20} {m.ag_ratio:>6.3f} ({m.ag_ratio*100:>5.1f}%)  {m.fitness:>10.4f}")

def save_best_materials_report(best: Dict[str, MaterialData], output_dir: str):

    def material_to_dict(m: MaterialData) -> dict:
        return {
            'name': m.name,
            'generation': m.generation,
            'ag_ratio': m.ag_ratio,
            'pt_ratio': m.pt_ratio,
            'formation_energy': m.formation_energy,
            'activity': m.activity,
            'selectivity': m.selectivity,
            'fitness': m.fitness,
        }

    report = {
        'best_stability': material_to_dict(best['stability']),
        'best_activity': material_to_dict(best['activity']),
        'best_selectivity': material_to_dict(best['selectivity']),
        'best_overall': material_to_dict(best['overall']),
    }

    report_file = Path(output_dir) / "best_materials_report.json"
    with open(report_file, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\n✓ 最佳材料报告已保存: {report_file}")

def print_statistics(materials: List[MaterialData], best: Dict[str, MaterialData]):
    print(f"\n{'='*70}")
    print("📈 统计分析")
    print(f"{'='*70}")

    ag_ratios = [m.ag_ratio for m in materials]
    print(f"\nAg比例统计:")
    print(f"  范围:           {min(ag_ratios):.3f} - {max(ag_ratios):.3f}")
    print(f"  平均值:         {np.mean(ag_ratios):.3f}")
    print(f"  标准差:         {np.std(ag_ratios):.3f}")

    formations = [m.formation_energy for m in materials]
    print(f"\nFormation Energy统计:")
    print(f"  范围:           {min(formations):.6f} - {max(formations):.6f} eV/atom")
    print(f"  平均值:         {np.mean(formations):.6f} eV/atom")

    activities = [m.activity for m in materials]
    print(f"\nActivity统计:")
    print(f"  范围:           {min(activities):.4f} - {max(activities):.4f} eV")
    print(f"  平均值:         {np.mean(activities):.4f} eV")

    selectivities = [m.selectivity for m in materials]
    print(f"\nSelectivity统计:")
    print(f"  范围:           {min(selectivities):.4f} - {max(selectivities):.4f} eV")
    print(f"  平均值:         {np.mean(selectivities):.4f} eV")

    print(f"\n最佳材料Ag比例:")
    print(f"  最佳稳定性:     {best['stability'].ag_ratio:.3f} ({best['stability'].ag_ratio*100:.1f}%)")
    print(f"  最佳活性:       {best['activity'].ag_ratio:.3f} ({best['activity'].ag_ratio*100:.1f}%)")
    print(f"  最佳选择性:     {best['selectivity'].ag_ratio:.3f} ({best['selectivity'].ag_ratio*100:.1f}%)")
    print(f"  最佳综合:       {best['overall'].ag_ratio:.3f} ({best['overall'].ag_ratio*100:.1f}%)")

def main():
    print("="*70)
    print("AgPt合金材料性能分析")
    print("="*70)
    print("")

    if not Path(OUTPUT_DIR).exists():
        print(f"❌ 错误: 未找到输出目录 '{OUTPUT_DIR}'")
        print("请先运行优化程序生成数据")
        return

    print("正在加载所有材料数据...")
    materials = load_all_materials(OUTPUT_DIR)
    print(f"✓ 共加载 {len(materials)} 个有效材料\n")

    if not materials:
        print("❌ 错误: 没有找到有效的材料数据")
        print("请检查数据文件格式是否正确")
        return

    print("正在分析各项性能指标...")
    best = find_best_materials(materials)

    print_material_details(best['stability'], "最佳稳定性材料 (Formation Energy最负)")
    print_material_details(best['activity'], "最佳活性材料 (Activity最负)")
    print_material_details(best['selectivity'], "最佳选择性材料 (Selectivity最大)")
    print_material_details(best['overall'], "最佳综合性能材料 (Overall Fitness最高)")

    print("\n正在生成对比图...")
    plot_top_materials_comparison(materials, best, OUTPUT_DIR)

    create_top_n_table(materials, n=10)

    save_best_materials_report(best, OUTPUT_DIR)

    print_statistics(materials, best)

    print(f"\n{'='*70}")
    print("✅ 分析完成!")
    print(f"{'='*70}")
    print(f"\n输出文件:")
    print(f"  📄 报告:  {OUTPUT_DIR}/best_materials_report.json")
    print(f"  📊 图表:  {OUTPUT_DIR}/best_materials_comparison.png")
    print(f"{'='*70}\n")

if __name__ == "__main__":
    main()
