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

def load_ptimes(filename, delimiter=";"):
    pt = []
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
        pt.append(row)
    return pt

# ---------- Pomocnicze ----------
def copy_list(a):
    return [x for x in a]

def makespan(order, pt):
    n = len(order)
    m = len(pt[0])
    C_prev = [0.0] * m
    for idx in range(n):
        job = order[idx]
        for k in range(m):
            if k == 0:
                C_prev[k] = C_prev[k] + pt[job][0]
            else:
                if C_prev[k-1] > C_prev[k]:
                    C_prev[k] = C_prev[k-1] + pt[job][k]
                else:
                    C_prev[k] = C_prev[k] + pt[job][k]
    return C_prev[m-1]

# ---------- Ruchy ----------
def move_swap(order, i, j):
    r = copy_list(order)
    r[i], r[j] = r[j], r[i]
    return r

def move_invert(order, i, j):
    r = copy_list(order)
    if i < j: r[i:j+1] = r[i:j+1][::-1]
    else:     r[j:i+1] = r[j:i+1][::-1]
    return r

def move_insert(order, i, j):
    r = copy_list(order)
    x = r.pop(i)
    r.insert(j, x)
    return r

# ---------- Startowa permutacja ----------
def init_perm(n, rng):
    p = list(range(n))
    rng.shuffle(p)
    return p

# ---------- Generowanie ruchów ----------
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


def tabu_search_pfsp(
    pt,
    iterations=100,
    max_no_improve=50,
    tabu_base=3,
    move_type="invert",   # "swap" | "invert" | "insert"
    candidate_frac=1.0,   # pełne sąsiedztwo
    seed=123456789
):
    rng = LCG(seed)
    n = len(pt)
    current = init_perm(n, rng)
    current_cost = makespan(current, pt)
    best = copy_list(current)
    best_cost = current_cost

    tabu = {}      
    stagnation = 0
    moves_all = generate_moves(n, move_type)

    for _ in range(iterations):
        tenure = max(1, int(tabu_base))
        moves = sample_moves(moves_all, candidate_frac, rng)

        best_cand = None
        best_cand_cost = None
        best_cand_key = None

        for (i, j) in moves:
            if move_type == "swap":       cand = move_swap(current, i, j)
            elif move_type == "invert":   cand = move_invert(current, i, j)
            else:                         cand = move_insert(current, i, j)

            mv_key = normalize_move(move_type, i, j)
            if mv_key in tabu and tabu[mv_key] > 0:
                continue  

            cost = makespan(cand, pt)
            if (best_cand is None) or (cost < best_cand_cost):
                best_cand = cand
                best_cand_cost = cost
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
        current_cost = best_cand_cost

        # aktualizacja best
        if current_cost < best_cost:
            best = copy_list(current)
            best_cost = current_cost
            stagnation = 0
        else:
            stagnation += 1

        # wpis do tabu i postarzenie pozostałych
        tabu[best_cand_key] = tenure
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

    return best, best_cost


def run_experiments_pfsp():
    files = {
        "200x10": "Dane_PFSP_200_10.csv",
    }


    iterations_list  = [50, 75, 100, 200]
    no_improve_list  = [5, 10, 15, 20]
    tabu_bases       = [5, 10, 15, 20]
    seeds            = [20, 30, 40, 50]
    move_types       = ["swap", "invert", "insert"]

    runs            = 2
    candidate_frac  = 1.0  # pełne sąsiedztwo (stała)

    out_all  = open("wyniki_pfsp_tabu.csv", "w", encoding="utf-8")
    out_all.write("Zestaw;Iterations;NoImprove;TabuBase;Seed;MoveType;Runs;BestMakespan;AvgMakespan;BestPermutation\n")

    out_best = open("najlepsze_pfsp_tabu.csv", "w", encoding="utf-8")
    out_best.write("Zestaw;Iterations;NoImprove;TabuBase;Seed;MoveType;Runs;BestMakespan;AvgMakespan;BestPermutation\n")

    for name, filename in files.items():
        pt = load_ptimes(filename)
        print("\n===== Zestaw:", name, f"({len(pt)} zadań x {len(pt[0])} maszyn) =====")

        ds_best_cost   = float("inf")
        ds_best_avg    = None
        ds_best_perm   = None
        ds_best_params = None  # (iters, noimp, tb, sd, mt)

        for iters in iterations_list:
            for noimp in no_improve_list:
                for tb in tabu_bases:
                    for mt in move_types:
                        for sd in seeds:
                            best_overall = None
                            best_cost_overall = float("inf")
                            sum_cost = 0.0

                            for r in range(runs):
                                seed_run = sd + (r + 1) * 1000003
                                perm, cost = tabu_search_pfsp(
                                    pt=pt,
                                    iterations=iters,
                                    max_no_improve=noimp,
                                    tabu_base=tb,
                                    move_type=mt,
                                    candidate_frac=candidate_frac,
                                    seed=seed_run
                                )
                                sum_cost += cost
                                if cost < best_cost_overall:
                                    best_cost_overall = cost
                                    best_overall = perm

                            avg_cost = sum_cost / runs
                            perm_str = ",".join(str(x + 1) for x in best_overall)  
                            out_all.write(
                                f"{name};{iters};{noimp};{tb};{sd};{mt};{runs};"
                                f"{best_cost_overall};{avg_cost};{perm_str}\n"
                            )
                            print(f"[{name}] it={iters} noimp={noimp} tabu={tb} seed={sd} mt={mt}  "
                                  f"best={best_cost_overall:.0f} avg={avg_cost:.1f}")

                            
                            if best_cost_overall < ds_best_cost:
                                ds_best_cost   = best_cost_overall
                                ds_best_avg    = avg_cost
                                ds_best_perm   = best_overall
                                ds_best_params = (iters, noimp, tb, sd, mt)

    
        iters, noimp, tb, sd, mt = ds_best_params
        best_perm_str = ",".join(str(x + 1) for x in ds_best_perm)
        out_best.write(
            f"{name};{iters};{noimp};{tb};{sd};{mt};{runs};{ds_best_cost};{ds_best_avg};{best_perm_str}\n"
        )
        print(f"==> Najlepsze dla {name}: Cmax={ds_best_cost:.0f}, avg={ds_best_avg:.1f}, "
              f"iters={iters}, noimp={noimp}, tabu={tb}, seed={sd}, move={mt}")

    out_all.close()
    out_best.close()
    print("\nWyniki zapisano do: wyniki_pfsp_tabu.csv oraz najlepsze_pfsp_tabu.csv")

if __name__ == "__main__":
    run_experiments_pfsp()