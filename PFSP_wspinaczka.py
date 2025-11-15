from __future__ import annotations
import random
from typing import List, Tuple, Iterable, Optional, Dict
from dataclasses import dataclass

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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
    C = [[0] * m for _ in range(n)]

    for i in range(n):
        for j in range(m):
            if i == 0 and j == 0:
                C[i][j] = P[order[i]][j]
            elif i == 0:
                C[i][j] = C[i][j - 1] + P[order[i]][j]
            elif j == 0:
                C[i][j] = C[i - 1][j] + P[order[i]][j]
            else:
                C[i][j] = max(C[i - 1][j], C[i][j - 1]) + P[order[i]][j]
    return C[-1][-1]

def compute_C(order, P):
    n = len(order)
    m = len(P[0])
    C = [[0]*m for _ in range(n)]

    for i in range(n):
        for j in range(m):
            if i == 0 and j == 0:
                C[i][j] = P[order[i]][j]
            elif i == 0:
                C[i][j] = C[i][j-1] + P[order[i]][j]
            elif j == 0:
                C[i][j] = C[i-1][j] + P[order[i]][j]
            else:
                C[i][j] = max(C[i-1][j], C[i][j-1]) + P[order[i]][j]

    return C, C[-1][-1]

def recompute_from(order, P, C, start_i):

    n = len(order)
    m = len(P[0])

    for i in range(start_i, n):
        for j in range(m):
            if i == 0 and j == 0:
                C[i][j] = P[order[i]][j]
            elif i == 0:
                C[i][j] = C[i][j-1] + P[order[i]][j]
            elif j == 0:
                C[i][j] = C[i-1][j] + P[order[i]][j]
            else:
                C[i][j] = max(C[i-1][j], C[i][j-1]) + P[order[i]][j]

    return C[-1][-1]  # nowy makespan

def delta_swap_fs(order, C, cost, P, i, j):

    new_order = order[:]
    new_order[i], new_order[j] = new_order[j], new_order[i]

    start = min(i, j)

    new_C = [row[:] for row in C]
    new_cost = recompute_from(new_order, P, new_C, start)

    return new_order, new_C, new_cost, new_cost - cost

def delta_oropt_fs(order, C, cost, P, i, L, j):

    block = order[i:i+L]
    rest = order[:i] + order[i+L:]

    # korekta insert_pos po usunięciu bloku
    insert_pos = j
    if insert_pos > i:
        insert_pos -= L

    new_order = rest[:insert_pos] + block + rest[insert_pos:]

    start = min(i, insert_pos)

    new_C = [row[:] for row in C]
    new_cost = recompute_from(new_order, P, new_C, start)

    return new_order, new_C, new_cost, new_cost - cost

def delta_2opt_fs(order, C, cost, P, i, k):

    new_order = order[:i+1] + list(reversed(order[i+1:k+1])) + order[k+1:]

    start = i + 1

    new_C = [row[:] for row in C]
    new_cost = recompute_from(new_order, P, new_C, start)

    return new_order, new_C, new_cost, new_cost - cost



def random_order(n: int, rng: random.Random) -> List[int]:
    order = list(range(n))
    rng.shuffle(order)
    return order


def apply_2opt(order: List[int], i: int, k: int) -> List[int]:

    n = len(order)
    if i < 0 or k <= i or k >= n:
        return order
    return order[:i+1] + list(reversed(order[i+1:k+1])) + order[k+1:]


def swap_jobs(order: List[int], i: int, j: int) -> List[int]:
    new_order = order[:]
    new_order[i], new_order[j] = new_order[j], new_order[i]
    return new_order


def apply_or_opt(order: List[int], i: int, insert_pos: int, L: int = 1) -> List[int]:

    n = len(order)
    if L <= 0 or L > n:
        return order[:]
    if i < 0 or i + L > n:
        return order[:]
    # zakres bloku: [i, i+L)
    if insert_pos < 0 or insert_pos > n - L:
        return order[:]
    # nie wolno "wstawiać w środek" wycinanego bloku
    if insert_pos >= i and insert_pos < i + L:
        return order[:]

    new_order = order[:]
    block = new_order[i:i+L]
    # wytnij blok
    del new_order[i:i+L]

    # po wycięciu indeksy za blokiem się cofają
    if insert_pos > i:
        insert_pos -= L

    # wstaw blok w nowe miejsce
    new_order[insert_pos:insert_pos] = block
    return new_order

def double_bridge_move(order: List[int], rng: random.Random, cuts: Optional[Tuple[int,int,int,int]] = None) -> List[int]:

    n = len(order)
    if n < 8:
        return order[:]
    idx = sorted(rng.sample(range(n), 4)) if cuts is None else sorted(cuts)
    a, b, c, d = idx
    s1 = order[0:a]
    s2 = order[a:b]
    s3 = order[b:c]
    s4 = order[c:d]
    s5 = order[d:n]
    return s1 + s3 + s2 + s4 + s5


def init_random(n: int, rng: random.Random) -> List[int]:
    order = list(range(n))
    rng.shuffle(order)
    return order


def init_greedy(P: List[List[float]], rng: random.Random) -> List[int]:

    n = len(P)
    job_sums = [(i, sum(P[i])) for i in range(n)]
    job_sums.sort(key=lambda x: x[1])
    order = [job for job, _ in job_sums]
    return order


def init_random_2opt(P: List[List[float]], rng: random.Random) -> List[int]:

    n = len(P)
    # losowy start
    order = list(range(n))
    rng.shuffle(order)
    # inicjalne C i koszt
    C, cost = compute_C(order, P)
    improved = True
    while improved:
        improved = False
        # przejście po wszystkich sąsiadach 2-opt
        for i, k in all_2opt_moves(order):
            new_order, new_C, new_cost, dc = delta_2opt_fs(order, C, cost, P, i, k)
            if dc < 0:       # poprawa
                order = new_order
                C = new_C
                cost = new_cost
                improved = True
                break        # first improving
    return order


def init_random_insertion(P: List[List[float]], rng: random.Random) -> List[int]:

    n = len(P)
    jobs = list(range(n))
    rng.shuffle(jobs)

    order = [jobs[0]]  # start z jednego zadania

    # dla pozostałych zadań wstawiamy w najlepszą pozycję
    for job in jobs[1:]:
        best_pos = 0
        best_cost = float("inf")

        # wszystkie możliwe pozycje od 0 do len(order)
        for pos in range(len(order) + 1):
            new_order = order[:pos] + [job] + order[pos:]
            cost = makespan(new_order, P)
            if cost < best_cost:
                best_cost = cost
                best_pos = pos

        order.insert(best_pos, job)

    return order



class MoveType:
    SWAP = "swap"
    OR_OPT = "or_opt"
    TWO_OPT = "2opt"
    DOUBLE_BRIDGE = "double_bridge"


class NeighborStrategy:
    RANDOM = "random"
    BEST = "best"
    FIRST_IMPROVING = "first"
    PROBABILISTIC = "prob"


@dataclass
class StopCriteria:
    type: str = "max_iters"
    max_iters: int = 1000
    min_improvement: float = 1e-9
    patience: int = 200


class InitType:
    RANDOM = "random"
    GREEDY = "greedy"
    RANDOM_2OPT = "random_2opt"
    RANDOM_INSERTION = "random_insertion"


@dataclass
class HCParams:
    move: str = MoveType.TWO_OPT
    neighbor_strategy: str = NeighborStrategy.BEST
    init_type: str = InitType.RANDOM
    db_random_samples: int = 256
    rng_seed: Optional[int] = 42


def all_swap_moves(order: List[int]) -> Iterable[Tuple[int, int]]:
    n = len(order)
    for i in range(n - 1):
        for j in range(i + 1, n):
            yield i, j


def all_2opt_moves(order: List[int]) -> Iterable[Tuple[int, int]]:
    n = len(order)
    for i in range(n - 1):
        for k in range(i + 1, n - (0 if i > 0 else 1)):
            yield i, k


def all_or_opt_moves(order: List[int], max_block_len: int = 3) -> Iterable[Tuple[int, int, int]]:

    n = len(order)
    maxL = min(max_block_len, n)
    for L in range(1, maxL + 1):
        for i in range(0, n - L + 1):
            # insert_pos może być w [0 .. n-L], ale nie wewnątrz [i .. i+L-1]
            for insert_pos in range(0, n - L + 1):
                if insert_pos < i or insert_pos >= i + L:
                    yield i, L, insert_pos


def select_neighbor(
    order: List[int],
    C: List[List[float]],
    cost: float,
    P: List[List[float]],
    params: HCParams,
    rng: random.Random
) -> Tuple[Optional[List[int]], Optional[List[List[float]]], float]:

    n = len(order)

    # HELPER dla PROBABILISTIC: wybór z listy (order, C, dc)
    def probabilistic_choice(candidates):
        # candidates: lista (new_order, new_C, dc)
        improving = [x for x in candidates if x[2] < 0]
        if not improving:
            return None, None, 0.0

        gains = [(-dc) for (_, _, dc) in improving]  # im większa poprawa, tym większa szansa
        total = sum(gains)
        pick = rng.uniform(0, total)

        acc = 0.0
        for (no, nc, dc), g in zip(improving, gains):
            acc += g
            if acc >= pick:
                return no, nc, dc

        # w rzadkim przypadku zaokrąglenia
        return improving[-1]

    if params.move == MoveType.SWAP:
        if params.neighbor_strategy == NeighborStrategy.RANDOM:
            i, j = rng.sample(range(n), 2)
            new_order, new_C, new_cost, dc = delta_swap_fs(order, C, cost, P, i, j)
            return new_order, new_C, dc

        candidates = []
        best_dc = 0
        best_order = None
        best_C = None
        for i, j in all_swap_moves(order):
            new_order, new_C, new_cost, dc = delta_swap_fs(order, C, cost, P, i, j)
            if params.neighbor_strategy == NeighborStrategy.FIRST_IMPROVING and dc < 0:
                return new_order, new_C, dc
            candidates.append((new_order, new_C, dc))
            if dc < best_dc:
                best_dc = dc
                best_order = new_order
                best_C = new_C
        if params.neighbor_strategy == NeighborStrategy.PROBABILISTIC:
            return probabilistic_choice(candidates)
        return best_order, best_C, best_dc
    if params.move == MoveType.TWO_OPT:

        if params.neighbor_strategy == NeighborStrategy.RANDOM:
            i, k = sorted(rng.sample(range(n), 2))
            new_order, new_C, new_cost, dc = delta_2opt_fs(order, C, cost, P, i, k)
            return new_order, new_C, dc

        candidates = []
        best_dc = 0
        best_order = None
        best_C = None

        for i, k in all_2opt_moves(order):
            new_order, new_C, new_cost, dc = delta_2opt_fs(order, C, cost, P, i, k)

            if params.neighbor_strategy == NeighborStrategy.FIRST_IMPROVING and dc < 0:
                return new_order, new_C, dc

            candidates.append((new_order, new_C, dc))

            if dc < best_dc:
                best_dc = dc
                best_order = new_order
                best_C = new_C

        if params.neighbor_strategy == NeighborStrategy.PROBABILISTIC:
            return probabilistic_choice(candidates)

        return best_order, best_C, best_dc

    if params.move == MoveType.OR_OPT:

        max_L = 3

        # RANDOM
        if params.neighbor_strategy == NeighborStrategy.RANDOM:
            L = rng.randint(1, max_L)
            i = rng.randint(0, n - L)
            possible_positions = [p for p in range(n) if not (i <= p <= i + L - 1)]
            j = rng.choice(possible_positions)

            new_order, new_C, new_cost, dc = delta_oropt_fs(order, C, cost, P, i, L, j)
            return new_order, new_C, dc

        candidates = []
        best_dc = 0
        best_order = None
        best_C = None

        for i, L, j in all_or_opt_moves(order, max_L):
            new_order, new_C, new_cost, dc = delta_oropt_fs(order, C, cost, P, i, L, j)

            if params.neighbor_strategy == NeighborStrategy.FIRST_IMPROVING and dc < 0:
                return new_order, new_C, dc

            candidates.append((new_order, new_C, dc))

            if dc < best_dc:
                best_dc = dc
                best_order = new_order
                best_C = new_C

        if params.neighbor_strategy == NeighborStrategy.PROBABILISTIC:
            return probabilistic_choice(candidates)

        return best_order, best_C, best_dc

    if params.move == MoveType.DOUBLE_BRIDGE:
        new_order = double_bridge_move(order, rng)
        new_C, new_cost = compute_C(new_order, P)
        dc = new_cost - cost
        return new_order, new_C, dc

    return None, None, 0.0





# Pętla wspinaczki + multistart

@dataclass
class Result:
    best_order: List[int]
    best_cost: float
    restarts: int
    iterations: int


def hill_climb_single_start(
    P: List[List[float]],
    init_order: List[int],
    params: HCParams,
    stop: StopCriteria,
    rng: random.Random
) -> Tuple[List[int], float, int]:


    # compute_C zwraca: (C, cost)
    C, cost = compute_C(init_order, P)

    order = init_order[:]
    best_cost = cost
    iters = 0
    no_improve_streak = 0

    while True:

        if stop.type == "max_iters" and iters >= stop.max_iters:
            break
        if stop.type == "no_improve_N" and no_improve_streak >= stop.patience:
            break
        if stop.type == "no_improve_once" and no_improve_streak > 0:
            break

        new_order, new_C, dc = select_neighbor(order, C, cost, P, params, rng)
        iters += 1

        if new_order is None or dc >= 0:
            no_improve_streak += 1
            continue

        # akceptujemy ruch
        order = new_order
        C = new_C
        cost = cost + dc

        if cost < best_cost:
            best_cost = cost
            no_improve_streak = 0

    return order, best_cost, iters


def multistart_hill_climb(
    P: List[List[float]],
    restart_counts: List[int],
    params: HCParams,
    stop: StopCriteria,
) -> Dict[int, Result]:

    rng = random.Random(params.rng_seed)
    n = len(P)
    results: Dict[int, Result] = {}
    for restarts in restart_counts:
        best_order = None
        best_cost = float("inf")
        total_iters = 0
        for r in range(restarts):
            if params.init_type == InitType.RANDOM:
                init = init_random(n, rng)
            elif params.init_type == InitType.GREEDY:
                init = init_greedy(P, rng)
            elif params.init_type == InitType.RANDOM_2OPT:
                init = init_random_2opt(P, rng)
            elif params.init_type == InitType.RANDOM_INSERTION:
                init = init_random_insertion(P, rng)
            else:
                raise ValueError("Nieznany typ inicjalizacji.")
            order, cost, iters = hill_climb_single_start(P, init, params, stop, rng)
            total_iters += iters
            if cost < best_cost:
                best_cost = cost
                best_order = order
        results[restarts] = Result(best_order=best_order, best_cost=best_cost, restarts=restarts, iterations=total_iters)
    return results


def analyze_parameter_effect(D, param_name, values, data_file_name):

    base_params = HCParams(
        move=MoveType.SWAP,
        neighbor_strategy=NeighborStrategy.FIRST_IMPROVING,
        init_type=InitType.RANDOM,
    )
    base_stop = StopCriteria(type="max_iters", max_iters=1000, patience=50)

    print(f"\n=== Analiza wpływu parametru: {param_name} ===")

    results_data = []

    for val in values:
        params = HCParams(
            move=base_params.move,
            neighbor_strategy=base_params.neighbor_strategy,
            init_type=base_params.init_type,
        )
        stop = StopCriteria(
            type=base_stop.type,
            max_iters=base_stop.max_iters,
            patience=base_stop.patience
        )

        # ustaw badany parametr
        if param_name == "move":
            params.move = val
            restart_counts = [5]
        elif param_name == "neighbor_strategy":
            params.neighbor_strategy = val
            restart_counts = [5]
        elif param_name == "init_type":
            params.init_type = val
            restart_counts = [5]
        elif param_name == "restart_count":
            restart_counts = [val]
        else:
            raise ValueError("Nieznany parametr do analizy.")

        print(f"\nUruchamiam algorytm ({param_name} = {val})...")
        rng = random.Random()
        n = len(D)

        all_costs = []
        all_times = []

        # wykonaj tyle restartów, ile przewidziano w konfiguracji
        for r in range(restart_counts[0]):
            start_run = time.time()

            # inicjalizacja zgodna z parametrem
            if params.init_type == InitType.RANDOM:
                init = init_random(n, rng)
            elif params.init_type == InitType.GREEDY:
                init = init_greedy(D, rng)
            elif params.init_type == InitType.RANDOM_2OPT:
                init = init_random_2opt(D, rng)
            elif params.init_type == InitType.RANDOM_INSERTION:
                init = init_random_insertion(D, rng)
            else:
                init = init_random(n, rng)

            tour, cost, _ = hill_climb_single_start(D, init, params, stop, rng)
            elapsed = time.time() - start_run

            all_costs.append(cost)
            all_times.append(elapsed)

        # statystyki dla tej wartości parametru
        mean_cost = np.mean(all_costs)
        best_cost = np.min(all_costs)

        mean_time = np.mean(all_times)
        # czas restartu, w którym uzyskano najlepszą trasę
        time_best_tour = all_times[int(np.argmin(all_costs))]

        results_data.append((val, mean_cost, best_cost, mean_time, time_best_tour))

        print(f"{param_name}={val} | średnia długość={mean_cost:.2f}, najlepsza={best_cost:.2f} | "
              f"średni czas={mean_time:.2f}s, czas najlepszej trasy={time_best_tour:.2f}s")

    # przygotowanie danych do wykresów
    x_vals = [str(v) for v, *_ in results_data]
    mean_lengths = [m for _, m, _, _, _ in results_data]
    best_lengths = [b for _, _, b, _, _ in results_data]
    mean_times = [mt for _, _, _, mt, _ in results_data]
    times_best_tour = [tt for _, _, _, _, tt in results_data]

    #  wykres
    plt.figure(figsize=(10, 4))

    # Długości tras
    plt.plot(x_vals, mean_lengths, 'o-', color='royalblue', linewidth=2, label="Średnia kolejność")
    plt.plot(x_vals, best_lengths, 's--', color='green', linewidth=2, label="Najlepsza kolejność")
    plt.title(f"Wpływ '{param_name}' na długość trasy")
    plt.xlabel(param_name)
    plt.ylabel("Długość trasy")
    plt.grid(True)
    plt.legend()

    plt.tight_layout()

    # Zapis
    base_name = os.path.splitext(os.path.basename(data_file_name))[0]
    file_name = f"{base_name}_{param_name}_wspinaczka.png"
    plt.savefig(file_name, dpi=200)
    plt.close()

    print(f"Wykres zapisano do pliku: {file_name}")
    return results_data


import os
import time

if __name__ == "__main__":
    print("Podaj nazwę pliku z macierzą (w formacie nazwa.xlsx):")
    file_name = input(">>> ").strip()

    if not os.path.exists(file_name):
        print(f"\nPlik '{file_name}' nie istnieje.")
        exit(1)

    print(f"\nWczytywanie pliku: {file_name}")
    P = read_processing_times_xlsx(file_name)

    print("\nWybierz tryb działania:")
    print("[1] Jedno uruchomienie algorytmu (z własnymi parametrami)")
    print("[2] Analiza wpływu parametrów (z wykresami)")
    mode = input("Podaj numer trybu: ").strip()

    if mode == "1":
        restart_input = input("\nPodaj liczbę restartów (Enter = domyślnie 15): ").strip()
        if restart_input == "":
            restart_counts = [10]
        else:
            try:
                restart_val = int(restart_input)
                restart_counts = [restart_val]
            except ValueError:
                print("Nieprawidłowa liczba — przyjmuję wartość domyślną 15.")
                restart_counts = [15]

        print("\nWybierz sposób inicjalizacji kolejności: [1] losowa, [2] zachłanna, [3] losowa + 2opt, [4] random insertion")

        init_choice = input("Podaj numer: ").strip()
        init_map = {
            "1": InitType.RANDOM,
            "2": InitType.GREEDY,
            "3": InitType.RANDOM_2OPT,
            "4": InitType.RANDOM_INSERTION
        }

        print("\nWybierz rodzaj ruchu: [1] swap, [2] 2-opt, [3] Or-opt, [4] double-bridge")
        move_choice = input("Podaj numer: ").strip()
        move_map = {
            "1": MoveType.SWAP,
            "2": MoveType.TWO_OPT,
            "3": MoveType.OR_OPT,
            "4": MoveType.DOUBLE_BRIDGE
        }

        print("\nWybierz strategię doboru sąsiada: [1] losowy, [2] najlepszy, [3] pierwszy lepszy, [4] probabilistyczny")
        neighbor_choice = input("Podaj numer: ").strip()
        neighbor_map = {
            "1": NeighborStrategy.RANDOM,
            "2": NeighborStrategy.BEST,
            "3": NeighborStrategy.FIRST_IMPROVING,
            "4": NeighborStrategy.PROBABILISTIC
        }

        print("\nWybierz warunek zakończenia: [1] max_iters, [2] small_improvement, [3] no_improve_N, [4] no_improve_once")
        stop_choice = input("Podaj numer: ").strip()
        stop_map = {
            "1": "max_iters",
            "2": "small_improvement",
            "3": "no_improve_N",
            "4": "no_improve_once"
        }

        params = HCParams(
            move=move_map.get(move_choice, MoveType.TWO_OPT),
            neighbor_strategy=neighbor_map.get(neighbor_choice, NeighborStrategy.BEST),
            init_type=init_map.get(init_choice, InitType.RANDOM)
        )
        stop = StopCriteria(type=stop_map.get(stop_choice, "max_iters"), max_iters=1000, patience=50)

        print("\nUruchamiam algorytm...")
        start_time = time.time()

        results = multistart_hill_climb(P, restart_counts, params, stop)

        end_time = time.time()
        elapsed = end_time - start_time

        print("\nWyniki:")
        for restarts, res in results.items():
            print(f"Restarty={restarts:3d} | Najkrótszy czas wykonywania zadań= {res.best_cost:.2f}")
        print(f"\nCałkowity czas obliczeń: {elapsed:.2f} sekund")

        best_result = max(results.values(), key=lambda r: r.restarts)

        if best_result.best_order is not None:
            print("\nNajlepsza kolejność zadań:")
            print("Najlepsza kolejność:", [x + 1 for x in best_result.best_order])
            print(f"\nCzas wykonywania zadań: {best_result.best_cost:.2f}")
        else:
            print("Brak kolejności do wyświetlenia.")

    elif mode == "2":
        print("\nRozpoczynam analizę wpływu parametrów...")
        analyze_parameter_effect(P, "restart_count", [2,5, 10, 25], file_name)
        #analyze_parameter_effect(P, "move", [MoveType.SWAP, MoveType.OR_OPT, MoveType.TWO_OPT, MoveType.DOUBLE_BRIDGE], file_name)
        #analyze_parameter_effect(P, "neighbor_strategy", [NeighborStrategy.RANDOM, NeighborStrategy.BEST,NeighborStrategy.FIRST_IMPROVING, NeighborStrategy.PROBABILISTIC], file_name)
        #analyze_parameter_effect(P, "init_type", [InitType.RANDOM, InitType.GREEDY, InitType.RANDOM_2OPT, InitType.RANDOM_INSERTION], file_name)
    else:
        print("\nNiepoprawny wybór trybu. Uruchom program ponownie.")