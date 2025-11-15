#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Porównanie: czyste NN vs NN + lokalne doszlifowanie (LS: swap/insert/2opt)

Co robi:
- Wariant A: czyste NN (bez local search)
- Wariant B: NN + Local Search (first/best; swap/insert/2opt; max_no_improve)
- Wspólne parametry: k_starts, tie_break, start_mode ('fixed'|'random'), REPEATS
- Eksport: pełne trasy, agregacje, arkusze *_best_tours
- Wykresy porównawcze NN vs NN+LS dla każdej instancji

Autor: (uzupełnij)
"""

import itertools
import random
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any

import numpy as np
import pandas as pd

# Wykresy
import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt

# Pasek postępu
try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


# ---------------------------- I/O i walidacja ---------------------------- #

def load_distance_matrix(xlsx_path: Path, sheet_name: Optional[str] = None) -> Tuple[np.ndarray, List[int]]:
    if sheet_name is None or sheet_name == "":
        sheets = pd.read_excel(xlsx_path, sheet_name=None, header=0, index_col=0)
        if not sheets:
            raise ValueError(f"Plik {xlsx_path} nie zawiera arkuszy.")
        first_sheet = next(iter(sheets.keys()))
        df = sheets[first_sheet]
    else:
        df = pd.read_excel(xlsx_path, sheet_name=sheet_name, header=0, index_col=0)

    df = df.dropna(how="all", axis=0).dropna(how="all", axis=1)

    row_labels = [int(str(x).strip()) for x in df.index]
    col_labels = [int(str(x).strip()) for x in df.columns]
    if row_labels != col_labels:
        raise ValueError("Etykiety wierszy i kolumn muszą być identyczne i w tej samej kolejności.")

    mat = df.to_numpy(dtype=float)
    n = mat.shape[0]
    if n != mat.shape[1]:
        raise ValueError("Macierz nie jest kwadratowa.")

    for i in range(n):
        if np.isnan(mat[i, i]):
            mat[i, i] = 0.0
    if np.isnan(mat).any():
        raise ValueError("Macierz zawiera NaN poza przekątną.")

    return mat, row_labels


def route_length(dist: np.ndarray, tour: List[int]) -> float:
    n = len(tour)
    return float(sum(dist[tour[i], tour[(i + 1) % n]] for i in range(n)))


# ----------------------- Ruchy sąsiedztwa + NN ---------------------------- #

def move_swap(tour: List[int], i: int, j: int) -> List[int]:
    if i == j:
        return tour
    t = tour[:]
    t[i], t[j] = t[j], t[i]
    return t

def move_insert(tour: List[int], i: int, j: int) -> List[int]:
    if i == j:
        return tour
    t = tour[:]
    city = t.pop(i)
    t.insert(j, city)
    return t

def move_2opt(tour: List[int], i: int, j: int) -> List[int]:
    if i > j:
        i, j = j, i
    return tour[:i] + list(reversed(tour[i:j + 1])) + tour[j + 1:]

NEIGHBOR_GENERATORS = {
    "swap": move_swap,
    "insert": move_insert,
    "2opt": move_2opt,
}

def nearest_neighbor_order(dist: np.ndarray, start_idx: int, tie_break: str = "first") -> List[int]:
    n = dist.shape[0]
    unvisited = set(range(n))
    current = start_idx
    tour = [current]
    unvisited.remove(current)

    while unvisited:
        dists = [(j, dist[current, j]) for j in unvisited]
        min_val = min(v for _, v in dists)
        cand = [j for j, v in dists if abs(v - min_val) < 1e-12]
        current = random.choice(cand) if (tie_break == "random" and len(cand) > 1) else cand[0]
        tour.append(current)
        unvisited.remove(current)
    return tour


# ----------------------- Local Search (usprawnienie) ---------------------- #

def local_search(dist: np.ndarray,
                 tour: List[int],
                 neighborhood: str,
                 improvement_policy: str = "first",
                 max_no_improve: int = 50) -> Tuple[List[int], float, int]:
    assert neighborhood in NEIGHBOR_GENERATORS
    gen = NEIGHBOR_GENERATORS[neighborhood]

    best = tour[:]
    best_len = route_length(dist, best)
    n = len(tour)
    no_improve = 0
    iters = 0

    while no_improve <= max_no_improve:
        improved = False
        best_candidate = None
        best_candidate_len = float("inf")

        for i in range(n):
            for j in range(i + 1, n):
                cand = gen(best, i, j)
                cand_len = route_length(dist, cand)
                if cand_len + 1e-12 < best_len:
                    if improvement_policy == "first":
                        best = cand
                        best_len = cand_len
                        improved = True
                        break
                    else:
                        if cand_len < best_candidate_len:
                            best_candidate = cand
                            best_candidate_len = cand_len
            if improvement_policy == "first" and improved:
                break

        if not improved and improvement_policy == "best" and best_candidate is not None:
            best = best_candidate
            best_len = best_candidate_len
            improved = True

        iters += 1
        if improved:
            no_improve = 0
        else:
            no_improve += 1

    return best, best_len, iters


# ----------------------- Rekordy i siatki parametrów ---------------------- #

@dataclass
class RunRecord:
    instance: str
    algo: str                  # "NN" lub "NN+LS"
    repeat_id: int
    k_starts: int
    tie_break: str
    start_mode: str            # 'fixed' | 'random'
    # pola tylko dla LS:
    neighborhood: Optional[str]
    improvement_policy: Optional[str]
    max_no_improve: Optional[int]
    # wyniki:
    start_label: int
    length: float
    time_sec: float
    n_ls_iters: int
    best_tour_labels: List[int]

# Wspólne parametry dla obu wariantów
PARAM_GRID_COMMON: Dict[str, List[Any]] = {
    "k_starts": [1, 4, 8, 16],
    "tie_break": ["first", "random"],
    "start_mode": ["fixed", "random"],
}
# Dodatkowe parametry tylko dla LS
PARAM_GRID_LS: Dict[str, List[Any]] = {
    "neighborhood": ["swap", "insert", "2opt"],
    "improvement_policy": ["first", "best"],
    "max_no_improve": [0, 10, 50, 100],
}

REPEATS = 5


# ----------------------- Pomocnicze -------------------------------------- #

def _choose_fixed_starts(labels: List[int], max_fixed: int = 4) -> List[int]:
    n = len(labels)
    if n <= max_fixed:
        return labels[:]
    idxs = np.linspace(0, n - 1, num=max_fixed, dtype=int)
    return [labels[i] for i in idxs]


# ----------------------- Uruchomienia: NN i NN+LS ------------------------ #

def run_sweep_nn(dist: np.ndarray, labels: List[int], instance_name: str, pbar=None) -> List[RunRecord]:
    records: List[RunRecord] = []
    label_to_idx = {lab: i for i, lab in enumerate(labels)}

    keys = list(PARAM_GRID_COMMON.keys())
    combos = list(itertools.product(*[PARAM_GRID_COMMON[k] for k in keys]))

    fixed_starts = _choose_fixed_starts(labels, max_fixed=4)

    for ci, combo in enumerate(combos):
        params = dict(zip(keys, combo))
        for rep in range(REPEATS):
            random.seed(10000 * ci + rep + 777)

            if params["start_mode"] == "fixed":
                starts = fixed_starts
            else:
                k = min(params["k_starts"], len(labels))
                starts = random.sample(labels, k) if k > 1 else [labels[0]]

            best_len = float("inf")
            best_start_label = starts[0]
            best_tour_idx: List[int] = []

            t0 = time.perf_counter()
            for s_lab in starts:
                s_idx = label_to_idx[s_lab]
                nn_tour = nearest_neighbor_order(dist, s_idx, tie_break=params["tie_break"])
                nn_len = route_length(dist, nn_tour)
                if nn_len < best_len:
                    best_len = nn_len
                    best_start_label = s_lab
                    best_tour_idx = nn_tour
            elapsed = time.perf_counter() - t0

            tour_labels = [labels[i] for i in best_tour_idx]

            records.append(RunRecord(
                instance=instance_name,
                algo="NN",
                repeat_id=rep,
                k_starts=params["k_starts"],
                tie_break=params["tie_break"],
                start_mode=params["start_mode"],
                neighborhood=None,
                improvement_policy=None,
                max_no_improve=None,
                start_label=int(best_start_label),
                length=float(best_len),
                time_sec=float(elapsed),
                n_ls_iters=0,
                best_tour_labels=list(map(int, tour_labels)),
            ))

            if pbar is not None:
                pbar.update(1)

    return records


def run_sweep_nnls(dist: np.ndarray, labels: List[int], instance_name: str, pbar=None) -> List[RunRecord]:
    records: List[RunRecord] = []
    label_to_idx = {lab: i for i, lab in enumerate(labels)}

    keys_common = list(PARAM_GRID_COMMON.keys())
    keys_ls = list(PARAM_GRID_LS.keys())
    combos = list(itertools.product(
        *[PARAM_GRID_COMMON[k] for k in keys_common],
        *[PARAM_GRID_LS[k] for k in keys_ls]
    ))

    fixed_starts = _choose_fixed_starts(labels, max_fixed=4)

    for ci, combo in enumerate(combos):
        params_common = dict(zip(keys_common, combo[:len(keys_common)]))
        params_ls = dict(zip(keys_ls, combo[len(keys_common):]))

        for rep in range(REPEATS):
            random.seed(90000 * ci + rep + 123)

            if params_common["start_mode"] == "fixed":
                starts = fixed_starts
            else:
                k = min(params_common["k_starts"], len(labels))
                starts = random.sample(labels, k) if k > 1 else [labels[0]]

            best_len = float("inf")
            best_start_label = starts[0]
            best_iters = 0
            best_tour_idx: List[int] = []

            t0 = time.perf_counter()
            for s_lab in starts:
                s_idx = label_to_idx[s_lab]
                nn_tour = nearest_neighbor_order(dist, s_idx, tie_break=params_common["tie_break"])
                loc_tour, loc_len, n_iters = local_search(
                    dist=dist,
                    tour=nn_tour,
                    neighborhood=params_ls["neighborhood"],
                    improvement_policy=params_ls["improvement_policy"],
                    max_no_improve=params_ls["max_no_improve"]
                )
                if loc_len < best_len:
                    best_len = loc_len
                    best_start_label = s_lab
                    best_iters = n_iters
                    best_tour_idx = loc_tour
            elapsed = time.perf_counter() - t0

            tour_labels = [labels[i] for i in best_tour_idx]

            records.append(RunRecord(
                instance=instance_name,
                algo="NN+LS",
                repeat_id=rep,
                k_starts=params_common["k_starts"],
                tie_break=params_common["tie_break"],
                start_mode=params_common["start_mode"],
                neighborhood=params_ls["neighborhood"],
                improvement_policy=params_ls["improvement_policy"],
                max_no_improve=params_ls["max_no_improve"],
                start_label=int(best_start_label),
                length=float(best_len),
                time_sec=float(elapsed),
                n_ls_iters=int(best_iters),
                best_tour_labels=list(map(int, tour_labels)),
            ))

            if pbar is not None:
                pbar.update(1)

    return records


# ----------------------- Agregacja, zapis, wykresy ------------------------ #

def build_df(records: List[RunRecord]) -> pd.DataFrame:
    return pd.DataFrame([{
        **asdict(r),
        "tour_str": "-".join(map(str, r.best_tour_labels + [r.best_tour_labels[0]])) if r.best_tour_labels else ""
    } for r in records])

def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    gcols = ["instance", "algo", "k_starts", "tie_break", "start_mode",
             "neighborhood", "improvement_policy", "max_no_improve"]
    agg = (
        df.groupby(gcols, dropna=False)
          .agg(min_length=("length", "min"),
               mean_length=("length", "mean"),
               min_time=("time_sec", "min"),
               mean_time=("time_sec", "mean"),
               runs=("length", "count"))
          .reset_index()
          .sort_values(["instance", "algo", "mean_length", "min_length"])
    )
    return agg

def _best_runs_per_param_combo(all_runs_df: pd.DataFrame, instance_name: str, algo: str) -> pd.DataFrame:
    cols_param = ["instance", "algo", "k_starts", "tie_break", "start_mode",
                  "neighborhood", "improvement_policy", "max_no_improve"]
    inst = all_runs_df[(all_runs_df["instance"] == instance_name) & (all_runs_df["algo"] == algo)].copy()
    inst["_rank"] = inst.groupby(cols_param, dropna=False)["length"].rank(method="first")
    best = inst[inst["_rank"] == 1.0].drop(columns=["_rank"]).copy()
    best = best.sort_values("length").reset_index(drop=True)
    return best

def write_instance_excel(all_df: pd.DataFrame, sum_df: pd.DataFrame, out_path: Path, instance_name: str) -> None:
    nn_all = all_df[(all_df["instance"] == instance_name) & (all_df["algo"] == "NN")]
    nnls_all = all_df[(all_df["instance"] == instance_name) & (all_df["algo"] == "NN+LS")]
    nn_sum = sum_df[(sum_df["instance"] == instance_name) & (sum_df["algo"] == "NN")]
    nnls_sum = sum_df[(sum_df["instance"] == instance_name) & (sum_df["algo"] == "NN+LS")]
    nn_best = _best_runs_per_param_combo(all_df, instance_name, "NN")
    nnls_best = _best_runs_per_param_combo(all_df, instance_name, "NN+LS")

    mode = "a" if out_path.exists() else "w"
    with pd.ExcelWriter(out_path, engine="openpyxl", mode=mode) as writer:
        nn_all.to_excel(writer, sheet_name=f"{instance_name}_NN_all_runs", index=False)
        nn_sum.to_excel(writer, sheet_name=f"{instance_name}_NN_summary", index=False)
        nn_best.to_excel(writer, sheet_name=f"{instance_name}_NN_best_tours", index=False)

        nnls_all.to_excel(writer, sheet_name=f"{instance_name}_NNLS_all_runs", index=False)
        nnls_sum.to_excel(writer, sheet_name=f"{instance_name}_NNLS_summary", index=False)
        nnls_best.to_excel(writer, sheet_name=f"{instance_name}_NNLS_best_tours", index=False)

def _safe_savefig(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()

def plot_compare_nn_vs_nnls(sum_df: pd.DataFrame, out_dir: Path, instance_name: str):
    """
    Wykres porównawczy NN vs NN+LS:
    - słupki mean_length dla obu algorytmów (uśrednione po parametrach)
    - dodatkowo słupki mean_time dla obu algorytmów
    """
    inst = sum_df[sum_df["instance"] == instance_name]

    # 1) Średnia długość – porównanie algorytmów
    plt.figure()
    comp_len = inst.groupby("algo")["mean_length"].mean().reindex(["NN", "NN+LS"])
    comp_len.plot(kind="bar")
    plt.title(f"{instance_name}: porównanie mean_length — NN vs NN+LS")
    plt.xlabel("Algorytm")
    plt.ylabel("Średnia długość trasy")
    _safe_savefig(out_dir / f"{instance_name}_compare_mean_length_NN_vs_NNLS.png")

    # 2) Średni czas – porównanie algorytmów
    plt.figure()
    comp_time = inst.groupby("algo")["mean_time"].mean().reindex(["NN", "NN+LS"])
    comp_time.plot(kind="bar")
    plt.title(f"{instance_name}: porównanie mean_time — NN vs NN+LS")
    plt.xlabel("Algorytm")
    plt.ylabel("Średni czas [s]")
    _safe_savefig(out_dir / f"{instance_name}_compare_mean_time_NN_vs_NNLS.png")


def print_console_overview(all_df: pd.DataFrame, sum_df: pd.DataFrame, instance_name: str):
    # TOP 3 najlepsze trasy dla NN i NN+LS
    for algo in ["NN", "NN+LS"]:
        best_runs = all_df[(all_df["instance"] == instance_name) & (all_df["algo"] == algo)].nsmallest(3, "length")
        print(f"\n===== Najlepsze TRASY — {instance_name} — {algo} (Top 3) =====")
        for i, row in best_runs.reset_index(drop=True).iterrows():
            print(f"[{i+1}] len={row['length']:.3f} | time={row['time_sec']:.3f}s | "
                  f"params: k_starts={row['k_starts']}, tie={row['tie_break']}, start_mode={row['start_mode']}, "
                  f"neigh={row.get('neighborhood', None)}, policy={row.get('improvement_policy', None)}, "
                  f"no_impr={row.get('max_no_improve', None)}, start={row['start_label']}")
            print(f"     tour: {row['tour_str']}")

    # Krótka agregacja porównawcza
    inst = sum_df[sum_df["instance"] == instance_name]
    comp = inst.groupby("algo")[["mean_length", "mean_time"]].mean().reindex(["NN", "NN+LS"])
    print(f"\n===== Porównanie średnich — {instance_name} =====")
    print(comp.to_string(float_format=lambda x: f"{x:.4f}"))


# ------------------------------- main ------------------------------------- #

def main():
    # Ścieżki
    desktop = Path(r"C:\Users\dwacl\OneDrive\Pulpit")
    files = [
        desktop / "Dane_TSP_48.xlsx",
        desktop / "Dane_TSP_76.xlsx",
        desktop / "Dane_TSP_127.xlsx",
    ]
    out_xlsx = desktop / "NN_vs_NNLS_results.xlsx"
    plots_dir = desktop / "NN_vs_NNLS_plots"

    if out_xlsx.exists():
        out_xlsx.unlink()

    all_records: List[RunRecord] = []

    for f in files:
        if not f.exists():
            print(f"[BŁĄD] Nie znaleziono pliku: {f}")
            continue

        dist, labels = load_distance_matrix(f, sheet_name=None)

        # Oszacowanie całkowitej liczby "runów" dla paska postępu (per plik)
        n_combo_nn = len(list(itertools.product(*PARAM_GRID_COMMON.values())))
        n_combo_nnls = len(list(itertools.product(*PARAM_GRID_COMMON.values()))) * \
                       len(list(itertools.product(*PARAM_GRID_LS.values())))
        total_runs = REPEATS * (n_combo_nn + n_combo_nnls)

        pbar = tqdm(total=total_runs, desc=f"{f.stem} — postęp", unit="run") if tqdm else None

        # 1) Czyste NN
        rec_nn = run_sweep_nn(dist, labels, f.stem, pbar=pbar)
        # 2) NN + Local Search (usprawnienie)
        rec_nnls = run_sweep_nnls(dist, labels, f.stem, pbar=pbar)

        if pbar is not None:
            pbar.close()

        records = rec_nn + rec_nnls
        all_records.extend(records)

        # Agregacje + zapis i wykresy dla tej instancji
        inst_df = build_df(records)
        inst_sum = build_summary(inst_df)

        write_instance_excel(inst_df, inst_sum, out_xlsx, f.stem)
        plot_compare_nn_vs_nnls(inst_sum, plots_dir, f.stem)
        print_console_overview(inst_df, inst_sum, f.stem)

    # Zbiorczo (jeśli cokolwiek się policzyło)
    if all_records:
        all_df = build_df(all_records)
        sum_df = build_summary(all_df)
        with pd.ExcelWriter(out_xlsx, engine="openpyxl", mode="a") as writer:
            all_df.to_excel(writer, sheet_name="ALL_all_runs", index=False)
            sum_df.to_excel(writer, sheet_name="ALL_summary", index=False)

        # Zbiorczy wykres porównawczy (średnie po instancjach)
        plots_dir.mkdir(parents=True, exist_ok=True)
        plt.figure()
        overall = sum_df.groupby(["instance", "algo"])["mean_length"].mean().unstack("algo").reindex(columns=["NN","NN+LS"])
        overall.plot(kind="bar")
        plt.title("Porównanie mean_length — NN vs NN+LS (per instancja)")
        plt.xlabel("Instancja")
        plt.ylabel("Średnia długość trasy")
        _safe_savefig(plots_dir / "ALL_compare_mean_length_NN_vs_NNLS.png")

        plt.figure()
        overall_t = sum_df.groupby(["instance", "algo"])["mean_time"].mean().unstack("algo").reindex(columns=["NN","NN+LS"])
        overall_t.plot(kind="bar")
        plt.title("Porównanie mean_time — NN vs NN+LS (per instancja)")
        plt.xlabel("Instancja")
        plt.ylabel("Średni czas [s]")
        _safe_savefig(plots_dir / "ALL_compare_mean_time_NN_vs_NNLS.png")

    print(f"\n[ZAPISANO] Wyniki zapisane do: {out_xlsx}")
    print(f"[ZAPISANO] Wykresy zapisane w folderze: {plots_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
