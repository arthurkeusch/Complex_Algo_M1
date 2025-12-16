import matplotlib.pyplot as plt
import networkx as nx
import itertools
import math
import time

from generate_graph import generate_random_connected_graph


def compute_distance_matrix(G):
    n = G.number_of_nodes()
    distance = [[0] * n for _ in range(n)]
    for i in range(n):
        lengths = nx.single_source_dijkstra_path_length(G, i, weight="weight")
        for j in range(n):
            distance[i][j] = lengths[j]
    return distance


def tsp_nearest_neighbor(distance, start=0):
    n = len(distance)
    visited = [False] * n
    visited[start] = True
    current = start
    total_length = 0

    for _ in range(n - 1):
        next_city = None
        min_dist = float("inf")
        for j in range(n):
            if not visited[j] and distance[current][j] < min_dist:
                min_dist = distance[current][j]
                next_city = j
        visited[next_city] = True
        total_length += min_dist
        current = next_city

    total_length += distance[current][start]
    return None, total_length


def tsp_bruteforce(distance):
    n = len(distance)
    best_cost = math.inf
    best_tour = None

    for perm in itertools.permutations(range(1, n)):
        cost = 0
        prev = 0
        for city in perm:
            cost += distance[prev][city]
            prev = city
        cost += distance[prev][0]

        if cost < best_cost:
            best_cost = cost
            best_tour = (0,) + perm + (0,)

    return best_tour, best_cost


def tsp_held_karp(distance):
    n = len(distance)
    dp = {}

    for i in range(1, n):
        dp[(1 << i, i)] = distance[0][i]

    for size in range(2, n):
        for subset in itertools.combinations(range(1, n), size):
            mask = 0
            for i in subset:
                mask |= 1 << i
            for i in subset:
                prev_mask = mask ^ (1 << i)
                best = math.inf
                for j in subset:
                    if j != i:
                        cost = dp[(prev_mask, j)] + distance[j][i]
                        if cost < best:
                            best = cost
                dp[(mask, i)] = best

    full_mask = 0
    for i in range(1, n):
        full_mask |= 1 << i

    best_cost = math.inf
    for i in range(1, n):
        cost = dp[(full_mask, i)] + distance[i][0]
        if cost < best_cost:
            best_cost = cost

    return None, best_cost


if __name__ == "__main__":
    sizes = range(5, 21)

    times_nn = []
    times_hk = []

    lengths_nn = []
    lengths_hk = []

    bf_x = []
    bf_times_y = []
    bf_lengths_y = []

    for n in sizes:
        G = generate_random_connected_graph(
            n_nodes=n,
            edge_probability=0.10,
            weighted=True
        )

        distance = compute_distance_matrix(G)

        t0 = time.perf_counter()
        _, d_nn = tsp_nearest_neighbor(distance)
        t1 = time.perf_counter()
        times_nn.append(t1 - t0)
        lengths_nn.append(d_nn)

        if n <= 12:
            t2 = time.perf_counter()
            _, d_bf = tsp_bruteforce(distance)
            t3 = time.perf_counter()

            bf_x.append(n)
            bf_times_y.append(t3 - t2)
            bf_lengths_y.append(d_bf)

            bf_time_str = f"{bf_times_y[-1]:.6f}s"
            bf_len_str = f"{d_bf:.0f}"
        else:
            bf_time_str = "SKIPPED"
            bf_len_str = "N/A"

        t4 = time.perf_counter()
        _, d_hk = tsp_held_karp(distance)
        t5 = time.perf_counter()
        times_hk.append(t5 - t4)
        lengths_hk.append(d_hk)

        print(
            f"{n} villes | "
            f"NN: {times_nn[-1]:.6f}s (L={d_nn:.0f}) | "
            f"BF: {bf_time_str} (L={bf_len_str}) | "
            f"HK: {times_hk[-1]:.6f}s (L={d_hk:.0f})"
        )

    plt.figure(figsize=(10, 6))
    plt.plot(list(sizes), times_nn, marker='o', label="Nearest Neighbor")
    if bf_x:
        plt.plot(bf_x, bf_times_y, marker='o', label="Brute Force")
    plt.plot(list(sizes), times_hk, marker='o', label="Held-Karp")
    plt.xlabel("Nombre de villes")
    plt.ylabel("Temps d'exécution (secondes)")
    plt.title("Temps d'exécution des algorithmes TSP")
    plt.legend()
    plt.grid(True)

    plt.figure(figsize=(10, 6))
    plt.plot(list(sizes), lengths_nn, marker='o', label="Nearest Neighbor")
    if bf_x:
        plt.plot(bf_x, bf_lengths_y, marker='o', label="Brute Force")
    plt.plot(list(sizes), lengths_hk, marker='o', label="Held-Karp")
    plt.xlabel("Nombre de villes")
    plt.ylabel("Longueur totale du tour")
    plt.title("Longueur des tournées trouvées par les algorithmes TSP")
    plt.legend()
    plt.grid(True)

    plt.show()
