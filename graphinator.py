import random
import networkx as nx
import matplotlib.pyplot as plt

def generate_random_connected_graph(
    n_nodes: int,
    edge_probability: float = 0.3,
    weighted: bool = False,
    weight_range=(1, 100),
    seed=None
):
    """
    Generate a random connected undirected graph.

    Parameters:
    - n_nodes: number of nodes
    - edge_probability: probability of adding extra edges (0 < p <= 1)
    - weighted: whether to add weights (useful for TSP)
    - weight_range: (min, max) edge weights
    - seed: random seed for reproducibility
    """

    if seed is not None:
        random.seed(seed)

    G = nx.Graph()
    G.add_nodes_from(range(n_nodes))

    nodes = list(G.nodes())
    random.shuffle(nodes)

    for i in range(1, n_nodes):
        u = nodes[i]
        v = random.choice(nodes[:i])
        weight = random.randint(*weight_range) if weighted else 1
        G.add_edge(u, v, weight=weight)

    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            if not G.has_edge(i, j) and random.random() < edge_probability:
                weight = random.randint(*weight_range) if weighted else 1
                G.add_edge(i, j, weight=weight)

    return G
