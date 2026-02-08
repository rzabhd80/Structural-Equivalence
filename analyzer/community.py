import numpy as np




def compute_modularity(adj_matrix: np.ndarray, communities: np.ndarray) -> float:

    m = np.sum(adj_matrix) / 2  # Total edges
    k = np.sum(adj_matrix, axis=1)  # Degree of each node

    modularity = 0
    unique_communities = np.unique(communities)

    for c in unique_communities:
        nodes_in_c = np.where(communities == c)[0]
        for i in nodes_in_c:
            for j in nodes_in_c:
                modularity += adj_matrix[i, j] - (k[i] * k[j]) / (2 * m)

    return modularity / (2 * m)


def greedy_modularity_communities(adj_matrix: np.ndarray, max_iter: int = 100) -> np.ndarray:

    n = len(adj_matrix)
    communities = np.arange(n)  # Initially each node is its own community

    improved = True
    iteration = 0

    while improved and iteration < max_iter:
        improved = False
        iteration += 1

        for node in range(n):
            current_comm = communities[node]
            best_comm = current_comm
            best_mod = compute_modularity(adj_matrix, communities)

            # Get neighboring communities
            neighbors = np.where(adj_matrix[node] > 0)[0]
            neighbor_comms = set(communities[neighbors])

            for comm in neighbor_comms:
                if comm == current_comm:
                    continue

                # Try moving node to this community
                test_communities = communities.copy()
                test_communities[node] = comm
                test_mod = compute_modularity(adj_matrix, test_communities)

                if test_mod > best_mod:
                    best_mod = test_mod
                    best_comm = comm
                    improved = True

            if best_comm != current_comm:
                communities[node] = best_comm

    # Relabel communities to be consecutive
    unique_comms = np.unique(communities)
    comm_map = {old: new for new, old in enumerate(unique_comms)}
    communities = np.array([comm_map[c] for c in communities])

    return communities