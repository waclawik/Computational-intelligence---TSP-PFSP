class LCG:
    def __init__(self, seed=123456789):
        self.m = 2147483647
        self.a = 48271
        self.c = 0
        self.state = seed % self.m
    def rand(self):
        self.state = (self.a * self.state + self.c) % self.m
        return self.state
    def randint(self, a, b):
        r = self.rand()
        return a + (r % (b - a + 1))
    def shuffle(self, arr):
        n = len(arr)
        for i in range(n - 1, 0, -1):
            j = self.randint(0, i)
            arr[i], arr[j] = arr[j], arr[i]


def load_matrix(filename, delimiter=";"):
    matrix = []
    with open(filename, "r", encoding="utf-8") as f:
        lines = f.readlines()

    for line in lines[1:]:
        line = line.strip()
        if not line:
            continue

        parts = [x.strip() for x in line.split(delimiter)]
        if not parts:
            continue

        parts = parts[1:]

        row = []
        for x in parts:
            if "," in x and "." not in x:
                x = x.replace(",", ".")
            row.append(float(x))
        matrix.append(row)

    n = len(matrix)
    for r in matrix:
        if len(r) != n:
            raise ValueError(f"Macierz nie jest kwadratowa: {n} wierszy, ale wiersz ma {len(r)} kolumn.")

    return matrix

# --------- Pomocnicze ----------
def total_distance(route, dist):
    s = 0.0
    n = len(route)
    for i in range(n):
        s += dist[route[i]][route[(i + 1) % n]]
    return s

def copy_list(a):
    return [x for x in a]

# --------- Ruchy ----------
def move_swap(route, i, j):
    r = copy_list(route)
    r[i], r[j] = r[j], r[i]
    return r

def move_invert(route, i, j):
    r = copy_list(route)
    if i < j: r[i:j+1] = r[i:j+1][::-1]
    else:     r[j:i+1] = r[j:i+1][::-1]
    return r

def move_insert(route, i, j):
    r = copy_list(route)
    city = r.pop(i)
    r.insert(j, city)
    return r

# --------- Startowa trasa ----------
def init_route(n, rng):
    r = list(range(n))
    rng.shuffle(r)
    return r

# --------- Generowanie ruchów ----------
def generate_moves(n, move_type):
    moves = []
    if move_type in ("swap", "invert"):
        for i in range(n - 1):
            for j in range(i + 1, n):
                moves.append((i, j))
    else:  # insert
        for i in range(n):
            for j in range(n):
                if i != j:
                    moves.append((i, j))
    return moves

def sample_moves(moves, candidate_frac, rng):
    if candidate_frac >= 1.0:
        return moves
    m = len(moves)
    k = max(1, int(candidate_frac * m))
    idxs = list(range(m))
    rng.shuffle(idxs)
    idxs = idxs[:k]
    return [moves[i] for i in idxs]

def normalize_move(move_type, i, j):
    if move_type in ("swap", "invert"):
        a, b = (i, j) if i < j else (j, i)
        return (a, b)  
    else:
        return (i, j)  

def tabu_search(
    dist,
    iterations=1000,
    max_no_improve=200,
    tabu_base=7,             
    move_type="invert",      
    candidate_frac=1.0,
    seed=123456789
):
    rng = LCG(seed)
    n = len(dist)
    current = init_route(n, rng)
    current_d = total_distance(current, dist)
    best = copy_list(current)
    best_d = current_d

    tabu = {}         
    stagnation = 0
    moves_all = generate_moves(n, move_type)

    for _ in range(iterations):
        tabu_tenure = max(1, int(tabu_base))
        moves = sample_moves(moves_all, candidate_frac, rng)

        best_cand = None
        best_cand_real = None
        best_cand_key = None

        for (i, j) in moves:
            if move_type == "swap":       cand = move_swap(current, i, j)
            elif move_type == "invert":   cand = move_invert(current, i, j)
            else:                         cand = move_insert(current, i, j)

            mv_key = normalize_move(move_type, i, j)
            if mv_key in tabu and tabu[mv_key] > 0:
                continue

            real_d = total_distance(cand, dist)

            # wybieramy kandydata o najmniejszym realnym dystansie
            if (best_cand is None) or (real_d < best_cand_real):
                best_cand = cand
                best_cand_real = real_d
                best_cand_key = mv_key

        if best_cand is None:
            to_del = []
            for mv in list(tabu.keys()):
                tabu[mv] -= 1
                if tabu[mv] <= 0:
                    to_del.append(mv)
            for mv in to_del:
                del tabu[mv]

            stagnation += 1
            if stagnation >= max_no_improve:
                break
            continue

        # wykonaj najlepszy ruch
        current = best_cand
        current_d = best_cand_real

        # aktualizacja best
        if current_d < best_d:
            best = copy_list(current)
            best_d = current_d
            stagnation = 0
        else:
            stagnation += 1

        # dodaj ruch do tabu i postarzej inne
        tabu[best_cand_key] = tabu_tenure
        to_del = []
        for mv in list(tabu.keys()):
            if mv == best_cand_key:
                continue
            tabu[mv] -= 1
            if tabu[mv] <= 0:
                to_del.append(mv)
        for mv in to_del:
            del tabu[mv]

        if stagnation >= max_no_improve:
            break

    return best, best_d

def run_experiments_all():
    files = {
        "48":  "Dane_TSP_48.csv",
        "76":  "Dane_TSP_76.csv",
        "127": "Dane_TSP_127.csv",
    }

    # 5 parametrów w siatce:
    iterations_list  = [400, 600, 800, 1000]       # 1 (4 wartości)
    no_improve_list  = [25, 50, 75, 100]           # 2 (4 wartości)
    tabu_bases       = [5, 10, 15, 20]             # 3 (4 wartości)
    seeds            = [111, 222, 333, 444]        # 4 (4 wartości)
    move_types       = ["swap", "invert", "insert"]  # 5 (3 wartości)

    runs  = 3
    candidate_fracs = 1.0  # pełne sąsiedztwo (stała)

    out_all = open("wyniki_tabu.csv", "w", encoding="utf-8")
    out_all.write("Zestaw;Iterations;NoImprove;TabuBase;Seed;MoveType;Runs;BestDistance;AvgDistance;BestRoute\n")

    out_best = open("najlepsze_trasy_tabu.csv", "w", encoding="utf-8")
    out_best.write("Zestaw;Iterations;NoImprove;TabuBase;Seed;MoveType;Runs;BestDistance;AvgDistance;BestRoute\n")

    for name, filename in files.items():
        dist = load_matrix(filename)
        print("\n===== Zestaw danych:", name, "miast =====")

        ds_best_dist   = float("inf") 
        ds_best_avg    = None
        ds_best_route  = None
        ds_best_params = None  # (iters, noimp, tb, sd, mt)

        for iters in iterations_list:
            for noimp in no_improve_list:
                for tb in tabu_bases:
                    for mt in move_types:
                        for sd in seeds:
                            best_overall = None
                            best_dist_overall = float("inf")
                            sum_dist = 0.0

                            for r in range(runs):
                                seed_run = sd + (r + 1) * 1000003
                                route, dist_val = tabu_search(
                                    dist=dist,
                                    iterations=iters,
                                    max_no_improve=noimp,
                                    tabu_base=tb,
                                    move_type=mt,
                                    candidate_frac=candidate_fracs,  
                                    seed=seed_run
                                )
                                sum_dist += dist_val
                                if dist_val < best_dist_overall:
                                    best_dist_overall = dist_val
                                    best_overall = route

                            avg_dist = sum_dist / runs
                            route_str = ",".join(str(x + 1) for x in best_overall)
                            out_all.write(
                                f"{name};{iters};{noimp};{tb};{sd};{mt};{runs};"
                                f"{best_dist_overall};{avg_dist};{route_str}\n"
                            )
                            print(f"[{name}] it={iters} noimp={noimp} tabu={tb} seed={sd} mt={mt}  "
                                  f"best={best_dist_overall:.2f} avg={avg_dist:.2f}")

                            if best_dist_overall < ds_best_dist:
                                ds_best_dist   = best_dist_overall
                                ds_best_avg    = avg_dist
                                ds_best_route  = best_overall
                                ds_best_params = (iters, noimp, tb, sd, mt)

        iters, noimp, tb, sd, mt = ds_best_params
        best_route_str = ",".join(str(x + 1) for x in ds_best_route)
        out_best.write(
            f"{name};{iters};{noimp};{tb};{sd};{mt};{runs};{ds_best_dist};{ds_best_avg};{best_route_str}\n"
        )
        print(f"==> Najlepsze dla {name}: dist={ds_best_dist:.2f}, avg={ds_best_avg:.2f}, "
              f"iters={iters}, noimp={noimp}, tabu={tb}, seed={sd}, move={mt}")

    out_all.close()
    out_best.close()
    print("\nWyniki zapisano do plików: wyniki_tabu.csv oraz najlepsze_trasy_tabu.csv")

if __name__ == "__main__":
    run_experiments_all()
