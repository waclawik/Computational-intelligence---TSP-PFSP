import random
import time
import os
from typing import List, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dataclasses import dataclass


random.seed(42)

def read_processing_times_xlsx(path: str, sheet_name: str = 0) -> list[list[float]]:

    df = pd.read_excel(path, sheet_name=sheet_name, header=None)
    df = df.iloc[1:, :]
    matrix = df.apply(pd.to_numeric, errors='coerce').fillna(0).values.tolist()
    matrix = [row[1:] for row in matrix]
    return matrix


def makespan(order: List[int], P: List[List[float]]) -> float:

    n = len(order)
    m = len(P[0])
    C = np.zeros((n, m))
    for i, job in enumerate(order):
        for j in range(m):
            if i == 0 and j == 0:
                C[i, j] = P[job][j]
            elif i == 0:
                C[i, j] = C[i, j - 1] + P[job][j]
            elif j == 0:
                C[i, j] = C[i - 1, j] + P[job][j]
            else:
                C[i, j] = max(C[i - 1, j], C[i, j - 1]) + P[job][j]
    return C[-1, -1]



@dataclass
class ACOParams:
    iterations: int = 250
    num_ants: int = 50
    alpha: float = 0.6
    beta: float = 3.0
    evaporation: float = 0.5
    pheromone_strategy: str = "iteration-best"
    rng_seed: int = 42


def construct_solution(P: List[List[float]], pheromone: np.ndarray, params: ACOParams, rng: random.Random) -> List[int]:

    n = len(P)
    order = []
    unvisited = set(range(n))
    current = rng.randrange(n)
    order.append(current)
    unvisited.remove(current)

    # heurystyka — odwrotność sumy czasów danego zadania na wszystkich maszynach
    task_times = [1.0 / (sum(P[i]) + 1e-6) for i in range(n)]

    while unvisited:
        denom = sum((pheromone[current][j] ** params.alpha) * (task_times[j] ** params.beta) for j in unvisited)
        probabilities = []
        for j in unvisited:
            prob = ((pheromone[current][j] ** params.alpha) * (task_times[j] ** params.beta)) / denom
            probabilities.append((j, prob))

        r = rng.random()
        cumulative = 0.0
        for job, p in probabilities:
            cumulative += p
            if r <= cumulative:
                next_job = job
                break
        else:
            next_job = list(unvisited)[-1]

        order.append(next_job)
        unvisited.remove(next_job)
        current = next_job

    return order


def update_pheromone(pheromone: np.ndarray, P: List[List[float]],
                     all_orders: List[List[int]], all_costs: List[float],
                     params: ACOParams):
    n = len(P)
    pheromone *= (1 - params.evaporation)

    if params.pheromone_strategy == "global-best":
        idx = np.argmin(all_costs)
        best_order = all_orders[idx]
        cost = all_costs[idx]
        for i in range(n):
            a, b = best_order[i], best_order[(i + 1) % n]
            pheromone[a][b] += 1.0 / cost

    elif params.pheromone_strategy == "iteration-best":
        for order, cost in zip(all_orders, all_costs):
            for i in range(n):
                a, b = order[i], order[(i + 1) % n]
                pheromone[a][b] += 1.0 / cost

    elif params.pheromone_strategy == "rank-based":
        k = max(1, len(all_orders) // 10)
        ranked = sorted(zip(all_orders, all_costs), key=lambda x: x[1])[:k]
        for rank, (order, cost) in enumerate(ranked):
            weight = (k - rank) / k
            for i in range(n):
                a, b = order[i], order[(i + 1) % n]
                pheromone[a][b] += weight / cost

    elif params.pheromone_strategy == "uniform":
        for order in all_orders:
            for i in range(n):
                a, b = order[i], order[(i + 1) % n]
                pheromone[a][b] += 1.0

    np.clip(pheromone, 1e-6, None, out=pheromone)


def ant_colony_pfsp(P: List[List[float]], params: ACOParams) -> Tuple[List[int], float]:

    n = len(P)
    rng = random.Random(params.rng_seed)
    pheromone = np.ones((n, n)) * 0.1

    best_order = None
    best_cost = float("inf")

    for _ in range(params.iterations):
        all_orders = []
        all_costs = []

        for _ in range(params.num_ants):
            order = construct_solution(P, pheromone, params, rng)
            cost = makespan(order, P)
            all_orders.append(order)
            all_costs.append(cost)
            if cost < best_cost:
                best_cost = cost
                best_order = order

        update_pheromone(pheromone, P, all_orders, all_costs, params)

    return best_order, best_cost



# Analiza parametrów z powtórzeniami

def analyze_parameter_effect(P, param_name, values, data_file_name, repeats: int = 15):
    base_params = ACOParams()
    results_data = []
    print(f"\n=== Analiza wpływu parametru: {param_name} ===")

    for val in values:
        best_costs, times = [], []

        for rep in range(repeats):
            params = ACOParams(
                iterations=base_params.iterations,
                num_ants=base_params.num_ants,
                alpha=base_params.alpha,
                beta=base_params.beta,
                evaporation=base_params.evaporation,
                pheromone_strategy=base_params.pheromone_strategy,
                rng_seed=rep
            )

            if param_name == "iterations": params.iterations = val
            elif param_name == "num_ants": params.num_ants = val
            elif param_name == "alpha": params.alpha = val
            elif param_name == "beta": params.beta = val
            elif param_name == "evaporation": params.evaporation = val
            elif param_name == "pheromone_strategy": params.pheromone_strategy = val

            start = time.time()
            _, best_cost = ant_colony_pfsp(P, params)
            elapsed = time.time() - start
            best_costs.append(best_cost)
            times.append(elapsed)

        avg_cost = sum(best_costs) / len(best_costs)
        best_cost_val = min(best_costs)
        avg_time = sum(times) / len(times)

        results_data.append((val, avg_cost, best_cost_val, avg_time))
        print(f"{param_name}={val} | Śr. Cmax={avg_cost:.2f} | Najlepszy={best_cost_val:.2f} | Śr. czas={avg_time:.2f}s")

    # Wykres
    x_vals = [str(v) for v, *_ in results_data]
    avg_costs = [a for _, a, _, _ in results_data]
    best_costs = [b for _, _, b, _ in results_data]
    avg_times = [t for _, _, _, t in results_data]

    plt.figure(figsize=(12, 5))

    plt.plot(x_vals, avg_costs, 'o-', color='royalblue', label="Średni Cmax")
    plt.plot(x_vals, best_costs, 's--', color='darkorange', label="Najlepszy Cmax")
    plt.title(f"Wpływ '{param_name}' na wynik")
    plt.xlabel(param_name)
    plt.ylabel("Cmax")
    plt.legend()
    plt.grid(True)


    plt.tight_layout()
    base_name = os.path.splitext(os.path.basename(data_file_name))[0]
    file_name = f"{base_name}_{param_name}_pfsp.png"
    plt.savefig(file_name, dpi=200)
    plt.close()
    print(f"Wykres zapisano do pliku: {file_name}")

    return results_data


if __name__ == "__main__":
    print("Podaj nazwę pliku z macierzą czasów (np. 'czasy.xlsx'):")
    file_name = input(">>> ").strip()

    if not os.path.exists(file_name):
        print(f"\nPlik '{file_name}' nie istnieje.")
        exit(1)

    print(f"\nWczytywanie pliku: {file_name}")
    P = read_processing_times_xlsx(file_name)

    print("\nWybierz tryb działania:")
    print("[1] Jedno uruchomienie algorytmu (z własnymi parametrami)")
    print("[2] Analiza wpływu parametrów (z wieloma powtórzeniami)")
    mode = input("Podaj numer trybu: ").strip()

    if mode == "1":
        iterations = int(input("\nPodaj liczbę iteracji (np. 250): ").strip() or 250)
        num_ants = int(input("Podaj liczbę mrówek (np. 50): ").strip() or 50)
        alpha = float(input("Podaj wpływ feromonu α (np. 0.6): ").strip() or 0.6)
        beta = float(input("Podaj wpływ heurystyki β (np. 3): ").strip() or 3)
        evaporation = float(input("Podaj współczynnik parowania ρ (np. 0.5): ").strip() or 0.5)

        print("\nWybierz strategię aktualizacji feromonów:")
        print("[1] global-best")
        print("[2] iteration-best")
        print("[3] rank-based")
        print("[4] uniform")
        strat_choice = input(">>> ").strip()
        strat_map = {"1": "global-best", "2": "iteration-best", "3": "rank-based", "4": "uniform"}

        params = ACOParams(
            iterations=iterations,
            num_ants=num_ants,
            alpha=alpha,
            beta=beta,
            evaporation=evaporation,
            pheromone_strategy=strat_map.get(strat_choice, "iteration-best")
        )

        print("\nUruchamiam algorytm mrówkowy...")
        start_time = time.time()
        best_order, best_cost = ant_colony_pfsp(P, params)
        elapsed = time.time() - start_time

        print(f"\nNajlepsza kolejność zadań: {[x + 1 for x in best_order]}")
        print(f"Cmax (makespan): {best_cost:.2f}")
        print(f"Czas wykonania: {elapsed:.2f} sekund")

    elif mode == "2":
        print("\nRozpoczynam analizę wpływu parametrów (15 powtórzeń)...")
        analyze_parameter_effect(P, "iterations", [50, 100, 250, 500], file_name)
        analyze_parameter_effect(P, "num_ants", [10, 25, 50, 100], file_name)
        analyze_parameter_effect(P, "alpha", [0.2, 0.4, 0.6, 0.8], file_name)
        analyze_parameter_effect(P, "beta", [1, 3, 5, 7], file_name)
        analyze_parameter_effect(P, "evaporation", [0.3, 0.5, 0.7, 0.9], file_name)
        analyze_parameter_effect(P, "pheromone_strategy", ["global-best", "iteration-best", "rank-based", "uniform"], file_name)
    else:
        print("Niepoprawny wybór trybu.")
