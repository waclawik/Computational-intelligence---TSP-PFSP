from __future__ import annotations
import random
from typing import List, Tuple, Iterable, Optional, Dict
from dataclasses import dataclass
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


def read_distance_matrix_xlsx(path: str, sheet_name: str = 0) -> list[list[float]]:

    df = pd.read_excel(path, sheet_name=sheet_name, header=None)

    df = df.iloc[:, 1:]  # usuń kolumnę z indeksami
    df = df.iloc[1:, :]  # usuń wiersz z indeksami

    # Konwersja do macierzy floatów
    matrix = df.fillna(0).astype(float).values.tolist()

    n = len(matrix)
    if any(len(row) != n for row in matrix):
        raise ValueError("Macierz w Excelu nie jest kwadratowa!")

    return matrix

def tour_cost(tour: List[int], D: List[List[float]]) -> float:

    c = 0.0
    n = len(tour)
    for i in range(n):
        a = tour[i]
        b = tour[(i + 1) % n]
        c += D[a][b]
    return c


def apply_2opt(tour: List[int], i: int, k: int) -> List[int]:

    n = len(tour)
    if i < 0 or k <= i or k >= n:
        return tour
    return tour[:i+1] + list(reversed(tour[i+1:k+1])) + tour[k+1:]


def delta_2opt(tour: List[int], D: List[List[float]], i: int, k: int) -> float:

    n = len(tour)
    a, b = tour[i], tour[(i+1) % n]
    c, d = tour[k], tour[(k+1) % n]
    old = D[a][b] + D[c][d]
    new = D[a][c] + D[b][d]
    return new - old


def swap_cities(tour: List[int], i: int, j: int) -> List[int]:
    new_tour = tour[:]
    new_tour[i], new_tour[j] = new_tour[j], new_tour[i]
    return new_tour


def delta_swap(tour: List[int], D: List[List[float]], i: int, j: int) -> float:

    if i == j:
        return 0.0
    n = len(tour)
    if j < i:
        i, j = j, i
    a, b = tour[i], tour[j]
    im1, ip1 = tour[(i - 1) % n], tour[(i + 1) % n]
    jm1, jp1 = tour[(j - 1) % n], tour[(j + 1) % n]

    delta = 0.0
    if (i + 1) % n == j:  # sąsiadujące
        # krawędzie: im1-a, a-b, b-jp1 -> im1-b, b-a, a-jp1
        if im1 != b:
            delta += D[im1][b] - D[im1][a]
        delta += D[b][a] - D[a][b]
        if jp1 != a:
            delta += D[a][jp1] - D[b][jp1]
    else:
        # Zdejmij krawędzie wokół i i j (uważaj na nakładanie)
        if im1 != a and im1 != b:
            delta += D[im1][b] - D[im1][a]
        if ip1 != a and ip1 != b:
            delta += D[b][ip1] - D[a][ip1]
        if jm1 != a and jm1 != b:
            delta += D[jm1][a] - D[jm1][b]
        if jp1 != a and jp1 != b:
            delta += D[a][jp1] - D[b][jp1]
    return delta


def apply_or_opt(tour: List[int], i: int, L: int, j: int) -> List[int]:

    n = len(tour)
    assert 1 <= L <= 3 and i >= 0 and i + L - 1 < n
    seg = tour[i:i+L]
    rest = tour[:i] + tour[i+L:]
    # po usunięciu segmentu, indeks j może się zmienić
    if j < i:
        insert_pos = j + 1
    else:
        insert_pos = j - L + 1
    return rest[:insert_pos] + seg + rest[insert_pos:]


def delta_or_opt(tour: List[int], D: List[List[float]], i: int, L: int, j: int) -> float:

    n = len(tour)
    k = i + L - 1
    # warunki brzegowe: brak sensu, gdy j w segmencie lub wstawiamy w to samo miejsce
    if not (0 <= i < n and 1 <= L <= 3 and k < n):
        return 0.0
    if j >= i and j <= k:
        return 0.0
    if (j == (i - 1) % n) or (j == k):  # brak zmiany
        return 0.0

    a = tour[i]          # początek segmentu
    b = tour[k]          # koniec segmentu
    im1 = tour[(i - 1) % n]
    kp1 = tour[(k + 1) % n]
    x  = tour[j]         # węzeł, ZA którym wstawiamy segment
    xp1 = tour[(j + 1) % n]

    # krawędzie znikające: im1->a, b->kp1, x->xp1
    # krawędzie powstające: im1->kp1, x->a, b->xp1
    # (wewnętrzne krawędzie segmentu zostają bez zmian)
    old_cost = D[im1][a] + D[b][kp1] + D[x][xp1]
    new_cost = D[im1][kp1] + D[x][a] + D[b][xp1]
    return new_cost - old_cost


def double_bridge_move(tour: List[int], rng: random.Random, cuts: Optional[Tuple[int,int,int,int]] = None) -> List[int]:

    n = len(tour)
    if n < 8:
        return tour[:]
    idx = sorted(rng.sample(range(n), 4)) if cuts is None else sorted(cuts)
    a, b, c, d = idx
    # Segmenty: [0..a) [a..b) [b..c) [c..d) [d..n)
    s1 = tour[0:a]
    s2 = tour[a:b]
    s3 = tour[b:c]
    s4 = tour[c:d]
    s5 = tour[d:n]
    # Standardowa rekonstrukcja: s1 + s3 + s2 + s4 + s5
    return s1 + s3 + s2 + s4 + s5

def init_random(n: int, rng: random.Random) -> List[int]:
    tour = list(range(n))
    rng.shuffle(tour)
    return tour


def init_greedy(D: List[List[float]], rng: random.Random) -> List[int]:
    n = len(D)
    start = rng.randrange(n)
    unvisited = set(range(n))
    tour = [start]
    unvisited.remove(start)
    current = start
    while unvisited:
        next_city = min(unvisited, key=lambda c: D[current][c])
        tour.append(next_city)
        unvisited.remove(next_city)
        current = next_city
    return tour


def init_random_2opt(D: List[List[float]], rng: random.Random) -> List[int]:
    tour = init_random(len(D), rng)
    # jeden szybki krok poprawy 2-opt
    for i in range(len(tour)-1):
        for k in range(i+1, len(tour)):
            if delta_2opt(tour, D, i, k) < 0:
                tour = apply_2opt(tour, i, k)
                break
    return tour


def init_random_insertion(D: List[List[float]], rng: random.Random) -> List[int]:
    n = len(D)
    remaining = set(range(n))
    tour = rng.sample(range(n), 3)
    for city in tour:
        remaining.remove(city)

    # iteracyjne wstawianie kolejnych miast w najlepsze miejsce
    while remaining:
        c = remaining.pop()
        best_pos = None
        best_delta = float("inf")
        for i in range(len(tour)):
            a, b = tour[i], tour[(i + 1) % len(tour)]
            delta = D[a][c] + D[c][b] - D[a][b]
            if delta < best_delta:
                best_delta = delta
                best_pos = i + 1
        tour.insert(best_pos, c)
    return tour

# Sąsiedztwo i wybór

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
    type: str = "max_iters"  # "max_iters", "small_improvement", "no_improve_N", "no_improve_once"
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

def all_swap_moves(tour: List[int]) -> Iterable[Tuple[int, int]]:
    n = len(tour)
    for i in range(n - 1):
        for j in range(i + 1, n):
            yield i, j


def all_2opt_moves(tour: List[int]) -> Iterable[Tuple[int, int]]:
    n = len(tour)
    for i in range(n - 1):
        for k in range(i + 1, n - (0 if i > 0 else 1)):  # unikamy k == n-1, i==0 tworzącej to samo łącze
            yield i, k

def all_or_opt_moves(tour: List[int], max_L: int = 3) -> Iterable[Tuple[int, int, int]]:

    n = len(tour)
    max_L = min(max_L, n - 1)
    for L in range(1, max_L + 1):
        for i in range(0, n - L):  # bez owijania
            k = i + L - 1
            for j in range(n):
                if j < i - 1 or j > k:   # j nie w [i..k] i j != i-1
                    yield i, L, j


def select_neighbor(
    tour: List[int],
    D: List[List[float]],
    params: HCParams,
    rng: random.Random
) -> Tuple[Optional[List[int]], float]:

    current_cost = tour_cost(tour, D)
    candidates: List[Tuple[List[int], float]] = []

    def consider(candidate_tour: List[int]) -> None:
        dc = tour_cost(candidate_tour, D) - current_cost
        candidates.append((candidate_tour, dc))

    if params.move == MoveType.SWAP:
        if params.neighbor_strategy == NeighborStrategy.RANDOM:
            i, j = rng.sample(range(len(tour)), 2)
            new = swap_cities(tour, i, j)
            consider(new)
        else:
            for i, j in all_swap_moves(tour):
                if params.neighbor_strategy in (NeighborStrategy.FIRST_IMPROVING, NeighborStrategy.BEST, NeighborStrategy.PROBABILISTIC):
                    dc = delta_swap(tour, D, i, j)
                    if params.neighbor_strategy == NeighborStrategy.FIRST_IMPROVING and dc < 0:
                        return swap_cities(tour, i, j), dc
                    elif params.neighbor_strategy == NeighborStrategy.BEST or params.neighbor_strategy == NeighborStrategy.PROBABILISTIC:
                        candidates.append((swap_cities(tour, i, j), dc))
    elif params.move == MoveType.TWO_OPT:
        if params.neighbor_strategy == NeighborStrategy.RANDOM:
            i, k = rng.randrange(len(tour) - 1), rng.randrange(1, len(tour))
            if i >= k:
                i, k = k - 1, i
                i = max(i, 0)
            new = apply_2opt(tour, i, k)
            dc = tour_cost(new, D) - current_cost
            return new, dc
        else:
            for i, k in all_2opt_moves(tour):
                dc = delta_2opt(tour, D, i, k)
                if params.neighbor_strategy == NeighborStrategy.FIRST_IMPROVING and dc < 0:
                    return apply_2opt(tour, i, k), dc
                candidates.append((apply_2opt(tour, i, k), dc))


    elif params.move == MoveType.OR_OPT:

        max_L = 3  # klasyczne Or-opt: 1-, 2- lub 3-relokacja

        if params.neighbor_strategy == NeighborStrategy.RANDOM:
            n = len(tour)
            # losuj długość segmentu i pozycję początkową bez owijania
            L = rng.randint(1, min(max_L, n - 1))
            i = rng.randrange(0, n - L)
            # wylosuj j spoza segmentu oraz różny od i-1
            candidates_js = [jj for jj in range(n) if not (i <= jj <= i + L - 1) and jj != i - 1 and jj != i + L - 1]
            if not candidates_js:
                return None, 0.0
            j = rng.choice(candidates_js)
            new = apply_or_opt(tour, i, L, j)
            dc = delta_or_opt(tour, D, i, L, j)
            return new, dc
        else:
            for i, L, j in all_or_opt_moves(tour, max_L=3):
                dc = delta_or_opt(tour, D, i, L, j)
                if params.neighbor_strategy == NeighborStrategy.FIRST_IMPROVING and dc < 0:
                    return apply_or_opt(tour, i, L, j), dc
                candidates.append((apply_or_opt(tour, i, L, j), dc))

    elif params.move == MoveType.DOUBLE_BRIDGE:
        samples = params.db_random_samples if params.neighbor_strategy != NeighborStrategy.RANDOM else 1
        for _ in range(samples):
            new = double_bridge_move(tour, rng)
            dc = tour_cost(new, D) - current_cost
            if params.neighbor_strategy == NeighborStrategy.FIRST_IMPROVING and dc < 0:
                return new, dc
            candidates.append((new, dc))
    else:
        raise ValueError("Nieznany typ ruchu.")

    if not candidates:
        return None, 0.0

    # Filtrowanie do poprawiających
    improving = [(t, dc) for (t, dc) in candidates if dc < 0]

    if params.neighbor_strategy == NeighborStrategy.RANDOM:
        # losowo pośród wszystkich możliwych ruchów – jeśli żaden nie poprawia, brak ruchu
        if not improving:
            return None, 0.0
        t, dc = random.choice(improving)
        return t, dc

    if params.neighbor_strategy == NeighborStrategy.BEST:
        if not improving:
            return None, 0.0
        t, dc = min(improving, key=lambda x: x[1])
        return t, dc

    if params.neighbor_strategy == NeighborStrategy.PROBABILISTIC:
        if not improving:
            return None, 0.0
        # Prawdopodobieństwo proporcjonalne do wielkości poprawy
        gains = [(-dc) for _, dc in improving]  # im większa poprawa, tym większa szansa
        total = sum(gains)
        pick = random.uniform(0, total)
        acc = 0
        for (t, dc), g in zip(improving, gains):
            acc += g
            if acc >= pick:
                return t, dc
        return improving[-1]

    # FIRST_IMPROVING był obsłużony wcześniej w pętli – jeśli tu dotarliśmy, brak poprawy
    return None, 0.0


# Pętla wspinaczki + multistart

@dataclass
class Result:
    best_tour: List[int]
    best_cost: float
    restarts: int
    iterations: int


def hill_climb_single_start(
    D: List[List[float]],
    init_tour: List[int],
    params: HCParams,
    stop: StopCriteria
) -> Tuple[List[int], float, int]:

    rng = random.Random()
    tour = init_tour[:]
    cost = tour_cost(tour, D)
    best_cost = cost
    no_improve_streak = 0
    iters = 0

    while True:
        if stop.type == "max_iters" and iters >= stop.max_iters:
            break
        if stop.type == "no_improve_N" and no_improve_streak >= stop.patience:
            break
        if stop.type == "no_improve_once" and no_improve_streak > 0:
            break

        neighbor, dc = select_neighbor(tour, D, params, rng)
        iters += 1

        if neighbor is None or dc >= 0:
            no_improve_streak += 1
            continue

        # przyjmujemy poprawę
        tour = neighbor
        cost += dc
        if cost < best_cost:
            best_cost = cost
            no_improve_streak = 0

    return tour, best_cost, iters


def multistart_hill_climb(
    D: List[List[float]],
    restart_counts: List[int],
    params: HCParams,
    stop: StopCriteria,
) -> Dict[int, Result]:

    rng = random.Random(params.rng_seed)
    n = len(D)
    results: Dict[int, Result] = {}
    for restarts in restart_counts:
        best_tour = None
        best_cost = float("inf")
        total_iters = 0
        for r in range(restarts):
            if params.init_type == InitType.RANDOM:
                init = init_random(n, rng)
            elif params.init_type == InitType.GREEDY:
                init = init_greedy(D, rng)
            elif params.init_type == InitType.RANDOM_2OPT:
                init = init_random_2opt(D, rng)
            elif params.init_type == InitType.RANDOM_INSERTION:
                init = init_random_insertion(D, rng)
            else:
                raise ValueError("Nieznany typ inicjalizacji.")
            tour, cost, iters = hill_climb_single_start(D, init, params, stop)
            total_iters += iters
            if cost < best_cost:
                best_cost = cost
                best_tour = tour
        results[restarts] = Result(best_tour=best_tour, best_cost=best_cost, restarts=restarts, iterations=total_iters)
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
            restart_counts = [10]
        elif param_name == "neighbor_strategy":
            params.neighbor_strategy = val
            restart_counts = [10]
        elif param_name == "init_type":
            params.init_type = val
            restart_counts = [10]
        elif param_name == "restart_count":
            restart_counts = [val]
        else:
            raise ValueError("Nieznany parametr do analizy.")

        print(f"\nUruchamiam algorytm ({param_name} = {val})...")
        rng = random.Random(42)
        n = len(D)

        all_costs = []
        all_times = []

        for r in range(restart_counts[0]):
            start_run = time.time()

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

            tour, cost, _ = hill_climb_single_start(D, init, params, stop)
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

    # wykresy
    plt.figure(figsize=(10, 4))

    plt.plot(x_vals, mean_lengths, 'o-', color='royalblue', linewidth=2, label="Średnia długość")
    plt.plot(x_vals, best_lengths, 's--', color='green', linewidth=2, label="Najlepsza długość")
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



if __name__ == "__main__":
    import os
    import time

    print("Podaj nazwę pliku z macierzą (w formacie nazwa.xlsx):")
    file_name = input(">>> ").strip()

    #Sprawdzenie ścieżki
    if not os.path.exists(file_name):
        print(f"\nPlik '{file_name}' nie istnieje.")
        exit(1)

    print(f"\nWczytywanie pliku: {file_name}")
    D = read_distance_matrix_xlsx(file_name)

    print("\nWybierz tryb działania:")
    print("[1] Jedno uruchomienie algorytmu (z własnymi parametrami)")
    print("[2] Analiza wpływu parametrów (pełna analiza z wykresami)")
    mode = input("Podaj numer trybu: ").strip()

    if mode == "1":
        restart_input = input("\nPodaj liczbę restartów (Enter = domyślnie 5): ").strip()
        if restart_input == "":
            restart_counts = [5]
        else:
            try:
                restart_val = int(restart_input)
                restart_counts = [restart_val]
            except ValueError:
                print("Nieprawidłowa liczba — przyjmuję wartość domyślną 5.")
                restart_counts = [5]

        print("\nWybierz sposób inicjalizacji trasy: [1] losowa, [2] zachłanna, [3] losowa + 2opt, [4] random insertion")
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

        #konfiguracja parametrów
        params = HCParams(
            move=move_map.get(move_choice, MoveType.OR_OPT),
            neighbor_strategy=neighbor_map.get(neighbor_choice, NeighborStrategy.BEST),
            init_type=init_map.get(init_choice, InitType.RANDOM)
        )
        stop = StopCriteria(type=stop_map.get(stop_choice, "max_iters"), max_iters=1000, patience=50)

        print("\nUruchamiam algorytm...")
        start_time = time.time()

        results = multistart_hill_climb(D, restart_counts, params, stop)

        end_time = time.time()
        elapsed = end_time - start_time

        # wyniki
        print("\nWyniki:")
        for restarts, res in results.items():
            print(f"Restarty={restarts:3d} | Najkrótsza trasa = {res.best_cost:.2f} | Iteracje = {res.iterations}")
        print(f"\nCałkowity czas obliczeń: {elapsed:.2f} sekund")

        best_result = max(results.values(), key=lambda r: r.restarts)

        if best_result.best_tour is not None:
            print("\nNajlepsza znaleziona trasa:")
            print(" → ".join(str(city) for city in best_result.best_tour + [best_result.best_tour[0]]))
            print(f"\nDługość trasy: {best_result.best_cost:.2f}")
        else:
            print("Brak trasy do wyświetlenia.")

    # tryb 2: analiza wszystkich parametrów
    elif mode == "2":
        print("\nRozpoczynam analizę wpływu parametrów...")
        #analyze_parameter_effect(D, "restart_count", [2, 5, 10, 25], file_name)
        analyze_parameter_effect(D, "move", [MoveType.SWAP, MoveType.OR_OPT, MoveType.TWO_OPT, MoveType.DOUBLE_BRIDGE], file_name)
        analyze_parameter_effect(D, "neighbor_strategy", [NeighborStrategy.RANDOM, NeighborStrategy.BEST, NeighborStrategy.FIRST_IMPROVING, NeighborStrategy.PROBABILISTIC], file_name)
        analyze_parameter_effect(D, "init_type", [InitType.RANDOM, InitType.GREEDY, InitType.RANDOM_2OPT, InitType.RANDOM_INSERTION], file_name)
        analyze_parameter_effect(D, "stop_type", ["max_iters", "small_improvement", "no_improve_N", "no_improve_once"], file_name)
    else:
        print("\nNiepoprawny wybór trybu. Uruchom program ponownie.")