import os, re, json, csv, math
from collections import defaultdict, Counter
from itertools import combinations
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

GENERATION_PREFIX = "generation"
GENERATION_SUFFIX = "_opt"
START_GEN = 1
END_GEN = 25
SURFACE_SUBDIR = "surface"
STABILITY_CSV_TEMPLATE = "stability{}.csv"

INTERMEDIATES = ["CH3", "CH3OH", "O", "OH"]
POSCAR_PREFIX = "POSCAR"

COEFFS = {
    "OH":    (0.81, 0.16),
    "O":     (0.82, 0.17),
    "CH3":   (0.87, 0.37),
    "CH3OH": (1.69, 2.18),
}

SIGMA_SHARE = 0.2
STAB_DIST_WEIGHT = 3.0
STAB_POWER = 2.0

OUTPUT_DIR = "escape_analysis"
os.makedirs(OUTPUT_DIR, exist_ok=True)

_pat = re.compile(r"([A-Z][a-z]?)(\d*)")
_float_pat = re.compile(r"([-+]?\d+(?:\.\d+)?)")

def parse_counts(formula: str):
    d = {}
    for e, n in _pat.findall(formula):
        n = int(n) if n else 1
        d[e] = d.get(e, 0) + n
    return d

def gcd_list(vs):
    g = 0
    for v in vs:
        g = math.gcd(g, v)
    return max(g, 1)

def reduce_formula(formula: str) -> str:
    d = parse_counts(formula)
    g = gcd_list(list(d.values()))
    red = {e: n//g for e, n in d.items()}
    ordered = []
    seen = set()
    for e, _ in _pat.findall(formula):
        if e in red and e not in seen:
            ordered.append((e, red[e]))
            seen.add(e)
    return "".join(f"{e}{(n if n>1 else '')}" for e,n in ordered)

def load_stability_map(stability_csv_path: str):
    stab = {}
    if not os.path.exists(stability_csv_path):
        return stab
    with open(stability_csv_path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        per_atom_key = None
        for k in (r.fieldnames or []):
            if k and "decomposition_energy_per_atom" in k:
                per_atom_key = k
                break
        if per_atom_key is None:
            return stab
        for row in r:
            rf = row.get("reduced_formula") or row.get("input_formula")
            if not rf:
                continue
            try:
                decomp_pa = float(row[per_atom_key])
                stab[rf] = -decomp_pa
            except Exception:
                continue
    return stab

def extract_formationenergy_from_name(name: str):
    nums = _float_pat.findall(name)
    if not nums:
        return None
    return float(nums[-1])

def extract_site_from_filename(filename):
    pattern = r"POSCAR[_-](\d+)"
    match = re.search(pattern, filename)
    if match:
        return int(match.group(1))
    return None

def scan_intermediate_folder_with_sites(path: str):
    if not os.path.isdir(path):
        return None, None
    site_energies = []
    for fn in os.listdir(path):
        if not fn.startswith(POSCAR_PREFIX):
            continue
        fe = extract_formationenergy_from_name(fn)
        site = extract_site_from_filename(fn)
        if fe is not None and site is not None:
            site_energies.append({'site': site, 'formationenergy': fe, 'filename': fn})
    if not site_energies:
        return None, None
    min_entry = min(site_energies, key=lambda x: x['formationenergy'])
    return min_entry['formationenergy'], min_entry['site']

def compute_metrics_for_metal(metal, metal_dir, stability_map):
    fe_map = {}
    site_map = {}
    missing = False
    for sp in INTERMEDIATES:
        min_fe, best_site = scan_intermediate_folder_with_sites(os.path.join(metal_dir, sp))
        fe_map[sp] = min_fe
        site_map[sp] = best_site
        if min_fe is None:
            missing = True
    if missing:
        return None

    Eads = {}
    for sp in INTERMEDIATES:
        a, b = COEFFS[sp]
        Eads[sp] = a * fe_map[sp] + b

    activity = -(Eads["CH3"] + Eads["OH"] - Eads["CH3OH"])
    selectivity = min(Eads["O"] - Eads["OH"], -Eads["OH"])

    rf = reduce_formula(metal)
    stability = stability_map.get(rf)
    if stability is None:
        stability = stability_map.get(metal)

    return {
        'activity': activity,
        'selectivity': selectivity,
        'stability': stability,
        'sites': site_map,
    }

def dominates_stability_first(y, x, keys=("stability","activity","selectivity")):
    if y["stability"] < x["stability"]:
        return False
    ge_all = all(y[k] >= x[k] for k in keys)
    gt_any = any(y[k] >  x[k] for k in keys)
    return ge_all and gt_any

def norm_list(xs):
    xmin, xmax = min(xs), max(xs)
    if xmax == xmin:
        return [0.5]*len(xs)
    return [(x - xmin)/(xmax - xmin) for x in xs]

def compute_fitness(metrics_dict):
    names = list(metrics_dict.keys())
    N = len(names)
    if N == 0:
        return {}

    Zs1 = [metrics_dict[n]["stability"] for n in names]
    Za = [metrics_dict[n]["activity"] for n in names]
    Zs2 = [metrics_dict[n]["selectivity"] for n in names]

    dom_by = {i: set() for i in range(N)}
    for i, j in combinations(range(N), 2):
        yi = {"stability": Zs1[i], "activity": Za[i], "selectivity": Zs2[i]}
        yj = {"stability": Zs1[j], "activity": Za[j], "selectivity": Zs2[j]}
        if dominates_stability_first(yi, yj):
            dom_by[j].add(i)
        elif dominates_stability_first(yj, yi):
            dom_by[i].add(j)

    rank = [None]*N
    remaining = set(range(N))
    changed = True
    while changed and remaining:
        changed = False
        for i in list(remaining):
            if not dom_by[i]:
                rank[i] = 1
                remaining.remove(i)
                changed = True
        if changed:
            continue
        for i in list(remaining):
            if all(rank[j] is not None for j in dom_by[i]):
                rank[i] = 1 + sum(rank[j] for j in dom_by[i])
                remaining.remove(i)
                changed = True
    for i in list(remaining):
        rank[i] = 1

    counts = Counter(rank)
    by_rank = defaultdict(list)
    for i, r in enumerate(rank):
        by_rank[r].append(i)

    max_r = max(rank)
    prefix = {k: sum(counts[j] for j in range(1, k)) for k in range(1, max_r+1)}
    f_init = [N - prefix[r] - 0.5*(counts[r] - 1) for r in rank]

    s1n = norm_list(Zs1)
    an = norm_list(Za)
    s2n = norm_list(Zs2)

    wz = STAB_DIST_WEIGHT
    def crowding_per_rank(idxs):
        nc = {i: 0.0 for i in idxs}
        for i in idxs:
            acc = 0.0
            for j in idxs:
                if i == j:
                    continue
                dZ = wz*(s1n[i]-s1n[j])
                dA = (an[i]-an[j])
                dS = (s2n[i]-s2n[j])
                dz = math.sqrt(dZ*dZ + dA*dA + dS*dS)
                acc += max((SIGMA_SHARE - dz)/SIGMA_SHARE, 0.0)
            nc[i] = 1.0 + acc
        return nc

    nc = [1.0]*N
    for r, idxs in by_rank.items():
        sub_nc = crowding_per_rank(idxs)
        for i in idxs:
            nc[i] = sub_nc[i]

    f_norm = [f_init[i]/nc[i] for i in range(N)]
    f_adj = [0.0]*N
    for r, idxs in by_rank.items():
        denom = sum(f_norm[i] for i in idxs) or 1.0
        nr = counts[r]
        for i in idxs:
            f_adj[i] = (f_norm[i] * nr * f_init[i]) / denom

    crowd_in_rank = [0.0]*N
    for r, idxs in by_rank.items():
        vals = [f_adj[i] for i in idxs]
        vmin, vmax = min(vals), max(vals)
        for i in idxs:
            crowd_in_rank[i] = 1.0 if vmax == vmin else (f_adj[i] - vmin)/(vmax - vmin)

    Rmax = max_r
    EPS = 0.999
    fitness = [0.0]*N
    for i in range(N):
        r = rank[i]
        base = (Rmax - r) / Rmax
        fine = (EPS / Rmax) * crowd_in_rank[i]
        fitness[i] = base + fine

    if STAB_POWER and STAB_POWER != 0.0:
        p = float(STAB_POWER)
        for i in range(N):
            fitness[i] *= (s1n[i] ** p)

    fmin, fmax = min(fitness), max(fitness)
    if fmax > fmin:
        fitness_01 = [(f - fmin)/(fmax - fmin) for f in fitness]
    else:
        fitness_01 = [1.0]*N

    result = {}
    for i, name in enumerate(names):
        result[name] = {
            'rank': int(rank[i]),
            'fitness': float(fitness[i]),
            'fitness_01': float(fitness_01[i]),
        }
    return result

def collect_data():
    print("="*80)
    print("Collecting data from generation folders...")
    print("="*80)

    all_data = []

    for gen in range(START_GEN, END_GEN + 1):
        print(f"Processing Generation {gen}...", end=" ")

        gen_dir = f"{GENERATION_PREFIX}{gen}{GENERATION_SUFFIX}"
        surface_dir = os.path.join(gen_dir, SURFACE_SUBDIR)
        stability_csv = STABILITY_CSV_TEMPLATE.format(gen)

        if not os.path.isdir(surface_dir):
            print("SKIP (not found)")
            continue

        stability_map = load_stability_map(stability_csv)
        metrics_dict = {}

        for metal in sorted(os.listdir(surface_dir)):
            metal_dir = os.path.join(surface_dir, metal)
            if not os.path.isdir(metal_dir):
                continue
            metrics = compute_metrics_for_metal(metal, metal_dir, stability_map)
            if metrics is not None and metrics['stability'] is not None:
                metrics_dict[metal] = metrics

        if not metrics_dict:
            print("SKIP (no valid metals)")
            continue

        fitness_dict = compute_fitness(metrics_dict)

        for metal, metrics in metrics_dict.items():
            fitness_info = fitness_dict.get(metal, {})
            record = {
                'generation': gen,
                'metal': metal,
                'stability': metrics['stability'],
                'activity': metrics['activity'],
                'selectivity': metrics['selectivity'],
                'fitness_01': fitness_info.get('fitness_01', None),
                'rank': fitness_info.get('rank', None),
                'CH3_site': metrics['sites']['CH3'],
                'O_site': metrics['sites']['O'],
                'OH_site': metrics['sites']['OH'],
                'CH3OH_site': metrics['sites']['CH3OH'],
            }
            all_data.append(record)

        print(f"OK ({len(metrics_dict)} metals)")

    df = pd.DataFrame(all_data)
    df.to_csv(os.path.join(OUTPUT_DIR, 'collected_data.csv'), index=False)
    print(f"\n✓ Collected {len(df)} records")
    return df

def analyze_fitness_trajectory(df):
    print("\n=== Analysis 1: Fitness Trajectory ===")

    df_valid = df[df['fitness_01'].notna()].copy()
    gen_stats = df_valid.groupby('generation').agg({
        'fitness_01': ['mean', 'max', 'std', 'min']
    }).reset_index()
    gen_stats.columns = ['generation', 'mean_fitness', 'max_fitness', 'std_fitness', 'min_fitness']

    plateau_threshold = 0.01
    min_plateau_length = 3
    escape_events = []
    in_plateau = False
    plateau_start = None
    plateau_max = None

    for i in range(1, len(gen_stats)):
        current_max = gen_stats.loc[i, 'max_fitness']
        prev_max = gen_stats.loc[i-1, 'max_fitness']
        change = current_max - prev_max

        if abs(change) < plateau_threshold:
            if not in_plateau:
                in_plateau = True
                plateau_start = gen_stats.loc[i-1, 'generation']
                plateau_max = prev_max
        else:
            if in_plateau and (gen_stats.loc[i, 'generation'] - plateau_start >= min_plateau_length):
                if change > 0:
                    escape_events.append({
                        'plateau_start': plateau_start,
                        'plateau_end': gen_stats.loc[i-1, 'generation'],
                        'escape_gen': gen_stats.loc[i, 'generation'],
                        'improvement': current_max - plateau_max
                    })
            in_plateau = False

    escape_df = pd.DataFrame(escape_events)
    if len(escape_df) > 0:
        escape_df.to_csv(os.path.join(OUTPUT_DIR, 'escape_events.csv'), index=False)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(gen_stats['generation'], gen_stats['max_fitness'],
            marker='o', linewidth=2, label='Max Fitness', color='red')
    ax.plot(gen_stats['generation'], gen_stats['mean_fitness'],
            marker='s', linewidth=2, label='Mean Fitness', color='blue', alpha=0.7)

    if len(escape_df) > 0:
        for _, event in escape_df.iterrows():
            ax.axvspan(event['plateau_start'], event['plateau_end'],
                      alpha=0.2, color='yellow')
            ax.annotate('Escape', xy=(event['escape_gen'], gen_stats[gen_stats['generation']==event['escape_gen']]['max_fitness'].values[0]),
                       xytext=(event['escape_gen'], gen_stats['max_fitness'].max()*0.95),
                       arrowprops=dict(arrowstyle='->', color='green', lw=2),
                       fontsize=10, color='green', fontweight='bold')

    ax.set_xlabel('Generation', fontsize=12)
    ax.set_ylabel('Fitness', fontsize=12)
    ax.set_title('Fitness Evolution with Escape Events', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'fitness_trajectory.png'), dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Found {len(escape_df)} escape events")
    return gen_stats, escape_df

def analyze_diversity(df):
    print("\n=== Analysis 2: Diversity Evolution ===")

    df_valid = df[df['fitness_01'].notna()].copy()
    diversity_metrics = []

    for gen in sorted(df_valid['generation'].unique()):
        gen_data = df_valid[df_valid['generation'] == gen]
        combo_diversity = gen_data.groupby(['CH3_site', 'O_site', 'OH_site', 'CH3OH_site']).size()
        probs = combo_diversity / combo_diversity.sum()
        shannon_entropy = -np.sum(probs * np.log(probs + 1e-10))

        diversity_metrics.append({
            'generation': gen,
            'n_unique_combos': len(combo_diversity),
            'shannon_entropy': shannon_entropy,
        })

    diversity_df = pd.DataFrame(diversity_metrics)
    diversity_df.to_csv(os.path.join(OUTPUT_DIR, 'diversity_evolution.csv'), index=False)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(diversity_df['generation'], diversity_df['shannon_entropy'],
            marker='o', linewidth=2, color='purple')
    ax.set_xlabel('Generation', fontsize=12)
    ax.set_ylabel('Shannon Entropy', fontsize=12)
    ax.set_title('Diversity Evolution', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'diversity_evolution.png'), dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Diversity maintained: {diversity_df.iloc[-1]['shannon_entropy']/diversity_df['shannon_entropy'].max()*100:.1f}%")
    return diversity_df

def analyze_best_replacement(df):
    print("\n=== Analysis 3: Best Solution Replacement ===")

    df_valid = df[df['fitness_01'].notna()].copy()
    best_trajectory = []
    cumulative_best = -np.inf
    replacement_count = 0

    for gen in sorted(df_valid['generation'].unique()):
        gen_data = df_valid[df_valid['generation'] == gen]
        gen_best = gen_data['fitness_01'].max()

        is_new_best = gen_best > cumulative_best
        if is_new_best:
            cumulative_best = gen_best
            replacement_count += 1

        best_trajectory.append({
            'generation': gen,
            'gen_best': gen_best,
            'cumulative_best': cumulative_best,
            'is_new_record': is_new_best
        })

    best_df = pd.DataFrame(best_trajectory)
    best_df.to_csv(os.path.join(OUTPUT_DIR, 'best_trajectory.csv'), index=False)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(best_df['generation'], best_df['gen_best'],
            marker='o', linewidth=1.5, label='Generation Best', color='lightblue', alpha=0.7)
    ax.plot(best_df['generation'], best_df['cumulative_best'],
            marker='s', linewidth=2.5, label='Cumulative Best', color='darkblue')

    for _, row in best_df[best_df['is_new_record']].iterrows():
        ax.scatter(row['generation'], row['cumulative_best'],
                  s=200, color='red', marker='*', zorder=10)

    ax.set_xlabel('Generation', fontsize=12)
    ax.set_ylabel('Fitness', fontsize=12)
    ax.set_title(f'Best Solution Evolution ({replacement_count} Improvements)', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'best_replacement.png'), dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Best solution improved {replacement_count} times")
    return best_df, replacement_count

def generate_report(gen_stats, escape_df, diversity_df, best_df, replacement_count):
    report = []
    report.append("="*80)
    report.append("Evidence for Escape from Local Minima")
    report.append("="*80)

    report.append("\n1. PLATEAU-ESCAPE EVENTS")
    if len(escape_df) > 0:
        report.append(f"   Detected {len(escape_df)} plateau-escape events")
        for i, event in escape_df.iterrows():
            report.append(f"   - Gen {event['plateau_start']}-{event['plateau_end']} → Escape at Gen {event['escape_gen']} (+{event['improvement']:.4f})")
    else:
        report.append("   Continuous improvement without stagnation")

    report.append("\n2. DIVERSITY MAINTENANCE")
    final_entropy = diversity_df.iloc[-1]['shannon_entropy']
    max_entropy = diversity_df['shannon_entropy'].max()
    report.append(f"   Shannon entropy retained: {final_entropy/max_entropy*100:.1f}%")

    report.append("\n3. CONTINUOUS IMPROVEMENT")
    initial_best = best_df.iloc[0]['cumulative_best']
    final_best = best_df.iloc[-1]['cumulative_best']
    report.append(f"   Best solution improved {replacement_count} times")
    report.append(f"   Total improvement: {(final_best-initial_best)/initial_best*100:+.1f}%")

    with open(os.path.join(OUTPUT_DIR, 'escape_evidence.txt'), 'w') as f:
        f.write('\n'.join(report))

    print("\n" + "\n".join(report))

def main():
    df = collect_data()
    gen_stats, escape_df = analyze_fitness_trajectory(df)
    diversity_df = analyze_diversity(df)
    best_df, replacement_count = analyze_best_replacement(df)
    generate_report(gen_stats, escape_df, diversity_df, best_df, replacement_count)

    print("\n" + "="*80)
    print(f"Analysis complete! Results in {OUTPUT_DIR}/")
    print("="*80)

if __name__ == "__main__":
    main()
