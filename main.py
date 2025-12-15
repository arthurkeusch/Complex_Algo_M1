import matplotlib.pyplot as plt
import networkx as nx
import itertools
import math
import time

from generate_graph import generate_random_connected_graph


def is_connected(G):
    visited = set()

    def dfs(u):
        visited.add(u)
        for v in G.neighbors(u):
            if v not in visited:
                dfs(v)

    start = list(G.nodes())[0]
    dfs(start)

    return len(visited) == G.number_of_nodes()


def compute_distance_matrix(G):
    n = G.number_of_nodes()
    distance = [[0] * n for _ in range(n)]

    for i in range(n):
        lengths = nx.single_source_dijkstra_path_length(G, i, weight="weight")
        for j in range(n):
            distance[i][j] = lengths[j]

    return distance


def print_distance_matrix(distance):
    n = len(distance)

    header = "     " + "".join(f"{j:6}" for j in range(n))
    print(header)
    print("     " + "-" * (6 * n))

    for i in range(n):
        row = "".join(f"{distance[i][j]:6}" for j in range(n))
        print(f"{i:3} |{row}")


def tsp_nearest_neighbor(distance, start=0):
    n = len(distance)
    visited = [False] * n
    tour = [start]
    visited[start] = True
    total_length = 0
    current = start

    for _ in range(n - 1):
        next_city = None
        min_dist = float("inf")

        for j in range(n):
            if not visited[j] and distance[current][j] < min_dist:
                min_dist = distance[current][j]
                next_city = j

        tour.append(next_city)
        visited[next_city] = True
        total_length += min_dist
        current = next_city

    total_length += distance[current][start]
    tour.append(start)

    return tour, total_length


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


if __name__ == '__main__':
    sizes = range(10, 21)
    times_nn = []
    times_hk = []

    for n in sizes:
        G = generate_random_connected_graph(
            n_nodes=n,
            edge_probability=0.10,
            weighted=True
        )

        distance = compute_distance_matrix(G)

        start = time.perf_counter()
        tsp_nearest_neighbor(distance, start=0)
        end = time.perf_counter()
        times_nn.append(end - start)

        start = time.perf_counter()
        tsp_held_karp(distance)
        end = time.perf_counter()
        times_hk.append(end - start)

        print(f"{n} villes | NN: {times_nn[-1]:.6f}s | Held-Karp: {times_hk[-1]:.6f}s")

    plt.figure(figsize=(10, 6))
    plt.plot(sizes, times_nn, marker='o', label="Nearest Neighbor")
    plt.plot(sizes, times_hk, marker='o', label="Held–Karp")

    plt.xlabel("Nombre de villes")
    plt.ylabel("Temps d'exécution (secondes)")
    plt.title("Comparaison du temps d'exécution des algorithmes TSP")
    plt.legend()
    plt.grid(True)

    plt.show()