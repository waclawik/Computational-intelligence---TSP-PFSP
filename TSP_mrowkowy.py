import random
import time
import os
from typing import List, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dataclasses import dataclass




random.seed(42)
def read_distance_matrix_xlsx(path: str, sheet_name: str = 0) -> list[list[float]]:
    df = pd.read_excel(path, sheet_name=sheet_name, header=None)

    df = df.iloc[:, 1:]
    df = df.iloc[1:, :]

    matrix = df.fillna(0).astype(float).values.tolist()
    n = len(matrix)
    if any(len(row) != n for row in matrix):
        raise ValueError("Macierz w Excelu nie jest kwadratowa")
    return matrix



# Pomocnicze funkcje

def tour_cost(tour: List[int], D: List[List[float]]) -> float:
    return sum(D[tour[i]][tour[(i + 1) % len(tour)]] for i in range(len(tour)))


# Algorytm Mrówkowy (ACO)
@dataclass
class ACOParams:
    iterations: int = 250
    num_ants: int = 50
    alpha: float = 0.6
    beta: float = 3.0
    evaporation: float = 0.5
    pheromone_strategy: str = "iteration-best"
    rng_seed: int = 42


def construct_solution(D: List[List[float]], pheromone: np.ndarray, params: ACOParams, rng: random.Random) -> List[int]:
    n = len(D)
    tour = []
    unvisited = set(range(n))
    current = rng.randrange(n)
    tour.append(current)
    unvisited.remove(current)

    while unvisited:
        probabilities = []
        denom = 0.0
        for j in unvisited:
            tau = pheromone[current][j] ** params.alpha
            eta = (1.0 / D[current][j]) ** params.beta if D[current][j] != 0 else 1e6
            denom += tau * eta
        for j in unvisited:
            tau = pheromone[current][j] ** params.alpha
            eta = (1.0 / D[current][j]) ** params.beta if D[current][j] != 0 else 1e6
            prob = (tau * eta) / denom
            probabilities.append((j, prob))

        r = rng.random()
        cumulative = 0.0
        for city, p in probabilities:
            cumulative += p
            if r <= cumulative:
                next_city = city
                break
        else:
            next_city = list(unvisited)[-1]  # awaryjnie

        tour.append(next_city)
        unvisited.remove(next_city)
        current = next_city

    return tour


def update_pheromone(
    pheromone: np.ndarray,
    D: List[List[float]],
    all_tours: List[List[int]],
    all_costs: List[float],
    params: ACOParams
):
    n = len(D)
    pheromone *= (1 - params.evaporation)

    if params.pheromone_strategy == "global-best":
        idx = np.argmin(all_costs)
        best_tour = all_tours[idx]
        cost = all_costs[idx]
        for i in range(n):
            a, b = best_tour[i], best_tour[(i + 1) % n]
            pheromone[a][b] += 1.0 / cost
            pheromone[b][a] += 1.0 / cost

    elif params.pheromone_strategy == "iteration-best":
        for t, cost in zip(all_tours, all_costs):
            for i in range(n):
                a, b = t[i], t[(i + 1) % n]
                pheromone[a][b] += 1.0 / cost
                pheromone[b][a] += 1.0 / cost

    elif params.pheromone_strategy == "rank-based":
        k = max(1, len(all_tours) // 10)
        ranked = sorted(zip(all_tours, all_costs), key=lambda x: x[1])[:k]
        for rank, (t, cost) in enumerate(ranked):
            weight = (k - rank) / k
            for i in range(n):
                a, b = t[i], t[(i + 1) % n]
                pheromone[a][b] += weight / cost
                pheromone[b][a] += weight / cost

    elif params.pheromone_strategy == "uniform":
        for t in all_tours:
            for i in range(n):
                a, b = t[i], t[(i + 1) % n]
                pheromone[a][b] += 1.0

    np.clip(pheromone, 1e-6, None, out=pheromone)


def ant_colony_tsp(D: List[List[float]], params: ACOParams) -> Tuple[List[int], float]:
    n = len(D)
    rng = random.Random(params.rng_seed)
    pheromone = np.ones((n, n)) * 0.1

    best_tour = None
    best_cost = float("inf")

    for _ in range(params.iterations):
        all_tours = []
        all_costs = []

        for _ in range(params.num_ants):
            t = construct_solution(D, pheromone, params, rng)
            c = tour_cost(t, D)
            all_tours.append(t)
            all_costs.append(c)
            if c < best_cost:
                best_cost = c
                best_tour = t

        update_pheromone(pheromone, D, all_tours, all_costs, params)

    return best_tour, best_cost

# Analiza wpływu parametrów

def analyze_parameter_effect(D, param_name, values, data_file_name, repeats: int = 15):
    base_params = ACOParams(
        iterations=250,
        num_ants=50,
        alpha=0.6,
        beta=3.0,
        evaporation=0.5,
        pheromone_strategy="iteration-best",
        rng_seed=42
    )

    results_data = []
    print(f"\n=== Analiza wpływu parametru: {param_name} ===")

    for val in values:
        best_costs, avg_costs, times = [], [], []
        best_times = []

        for rep in range(repeats):
            params = ACOParams(
                iterations=base_params.iterations,
                num_ants=base_params.num_ants,
                alpha=base_params.alpha,
                beta=base_params.beta,
                evaporation=base_params.evaporation,
                pheromone_strategy=base_params.pheromone_strategy,
                rng_seed=rep  # zmieniamy seed, żeby mieć różne starty
            )

            if param_name == "iterations":
                params.iterations = val
            elif param_name == "num_ants":
                params.num_ants = val
            elif param_name == "alpha":
                params.alpha = val
            elif param_name == "beta":
                params.beta = val
            elif param_name == "evaporation":
                params.evaporation = val
            elif param_name == "pheromone_strategy":
                params.pheromone_strategy = val
            else:
                raise ValueError("Nieznany parametr do analizy.")

            start_time = time.time()
            best_tour, best_cost = ant_colony_tsp(D, params)
            elapsed = time.time() - start_time

            best_costs.append(best_cost)
            times.append(elapsed)
            best_times.append((best_cost, elapsed))

        avg_cost = sum(best_costs) / len(best_costs)
        best_cost_val = min(best_costs)
        avg_time = sum(times) / len(times)
        best_time_val = min(best_times, key=lambda x: x[0])[1]

        results_data.append((val, avg_cost, best_cost_val, avg_time, best_time_val))

        print(f"{param_name}={val} | średnia trasa={avg_cost:.2f} | najlepsza={best_cost_val:.2f} | "
              f"średni czas={avg_time:.2f}s | czas najlepszej={best_time_val:.2f}s")

    x_vals = [str(v) for v, *_ in results_data]
    avg_lengths = [a for _, a, _, _, _ in results_data]
    best_lengths = [b for _, _, b, _, _ in results_data]
    avg_times = [t for _, _, _, t, _ in results_data]
    best_times = [bt for _, _, _, _, bt in results_data]

    plt.figure(figsize=(12, 5))

    plt.plot(x_vals, avg_lengths, 'o-', color='royalblue', linewidth=2, label="Średnia długość trasy")
    plt.plot(x_vals, best_lengths, 's--', color='darkorange', linewidth=2, label="Najlepsza długość trasy")
    plt.title(f"Wpływ '{param_name}' na długość trasy")
    plt.xlabel(param_name)
    plt.ylabel("Długość trasy")
    plt.legend()
    plt.grid(True)


    plt.tight_layout()
    base_name = os.path.splitext(os.path.basename(data_file_name))[0]
    file_name = f"{base_name}_{param_name}_aco_avg_best.png"
    plt.savefig(file_name, dpi=200)
    plt.close()
    print(f"Wykres zapisano do pliku: {file_name}")

    return results_data


if __name__ == "__main__":
    print("Podaj nazwę pliku z macierzą odległości (np. 'macierz.xlsx'):")
    file_name = input(">>> ").strip()

    if not os.path.exists(file_name):
        print(f"\nPlik '{file_name}' nie istnieje.")
        exit(1)

    print(f"\nWczytywanie pliku: {file_name}")
    D = read_distance_matrix_xlsx(file_name)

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
        strat_map = {
            "1": "global-best",
            "2": "iteration-best",
            "3": "rank-based",
            "4": "uniform"
        }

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
        best_tour, best_cost = ant_colony_tsp(D, params)
        elapsed = time.time() - start_time


        print(f"\nNajlepsza znaleziona trasa: {best_tour + [best_tour[0]]}")
        print(f"Długość trasy: {best_cost:.2f}")
        print(f"Czas wykonania: {elapsed:.2f} sekund")

    elif mode == "2":
        print("\nRozpoczynam analizę parametrów (15 powtórzeń dla każdego)...")
        #analyze_parameter_effect(D, "iterations", [50, 100, 250, 500], file_name)
        #analyze_parameter_effect(D, "num_ants", [10, 25, 50, 100], file_name)
        analyze_parameter_effect(D, "alpha", [0.2, 0.4, 0.6, 0.8], file_name)
        analyze_parameter_effect(D, "beta", [1, 3, 5, 7], file_name)
        analyze_parameter_effect(D, "evaporation", [0.3, 0.5, 0.7, 0.9], file_name)
        analyze_parameter_effect(D, "pheromone_strategy", ["global-best", "iteration-best", "rank-based", "uniform"], file_name)

    else:
        print("Niepoprawny wybór trybu.")
