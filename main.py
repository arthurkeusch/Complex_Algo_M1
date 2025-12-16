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

    tour = [start]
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
        tour.append(next_city)
        total_length += min_dist
        current = next_city

    total_length += distance[current][start]
    tour.append(start)

    return tour, total_length


def tsp_bruteforce(distance):
    n = len(distance)
    best_cost = math.inf
    best_tour = None

    for perm in itertools.permutations(range(1, n)):
        cost = 0
        prev = 0
        tour = [0]

        for city in perm:
            cost += distance[prev][city]
            prev = city
            tour.append(city)

        cost += distance[prev][0]
        tour.append(0)

        if cost < best_cost:
            best_cost = cost
            best_tour = tour

    return best_tour, best_cost


def tsp_held_karp(distance):
    n = len(distance)
    dp = {}
    parent = {}

    for i in range(1, n):
        mask = 1 << i
        dp[(mask, i)] = distance[0][i]
        parent[(mask, i)] = 0

    for size in range(2, n):
        for subset in itertools.combinations(range(1, n), size):
            mask = 0
            for i in subset:
                mask |= 1 << i

            for i in subset:
                prev_mask = mask ^ (1 << i)
                best_cost = math.inf
                best_prev = None

                for j in subset:
                    if j != i:
                        cost = dp[(prev_mask, j)] + distance[j][i]
                        if cost < best_cost:
                            best_cost = cost
                            best_prev = j

                dp[(mask, i)] = best_cost
                parent[(mask, i)] = best_prev

    full_mask = 0
    for i in range(1, n):
        full_mask |= 1 << i

    best_cost = math.inf
    last_city = None
    for i in range(1, n):
        cost = dp[(full_mask, i)] + distance[i][0]
        if cost < best_cost:
            best_cost = cost
            last_city = i

    tour = [0]
    mask = full_mask
    city = last_city

    while city != 0:
        tour.append(city)
        prev = parent[(mask, city)]
        mask ^= 1 << city
        city = prev

    tour.append(0)
    tour.reverse()

    return tour, best_cost


if __name__ == "__main__":
    sizes = range(5, 21)

    times_nn = []
    times_bf = []
    times_hk = []

    lengths_nn = []
    lengths_bf = []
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

            times_bf.append(t3 - t2)
            lengths_bf.append(d_bf)
        else:
            times_bf.append(None)
            lengths_bf.append(None)

        t4 = time.perf_counter()
        _, d_hk = tsp_held_karp(distance)
        t5 = time.perf_counter()
        times_hk.append(t5 - t4)
        lengths_hk.append(d_hk)

        print(
            f"{n} villes | "
            f"NN: {times_nn[-1]:.6f}s (L={d_nn:.0f}) | "
            f"BF: {'SKIPPED' if n > 12 else f'{times_bf[-1]:.6f}s'} | "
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
