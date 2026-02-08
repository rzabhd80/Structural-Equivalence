import numpy as np
from scipy.cluster.hierarchy import  linkage, fcluster
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import silhouette_score
from typing import List, Tuple






def compute_structural_distance_matrix(adj_matrix: np.ndarray) -> np.ndarray:
    """
    Compute Euclidean distance matrix for structural equivalence.
    Two nodes are structurally equivalent if they have identical connection patterns.
    """
    # Use adjacency matrix rows as feature vectors
    distance_matrix = squareform(pdist(adj_matrix, metric='euclidean'))
    return distance_matrix


def hierarchical_clustering(distance_matrix: np.ndarray, method='ward'):
    """Perform hierarchical clustering"""
    # Convert distance matrix to condensed form for linkage
    condensed_dist = squareform(distance_matrix)
    linkage_matrix = linkage(condensed_dist, method=method)
    return linkage_matrix


def find_optimal_clusters(distance_matrix: np.ndarray, linkage_matrix: np.ndarray,
                          max_k: int = 10) -> Tuple[int, List[float]]:
    """Find optimal number of clusters using silhouette score"""
    silhouette_scores = []
    k_range = range(2, min(max_k, len(distance_matrix)))

    for k in k_range:
        labels = fcluster(linkage_matrix, k, criterion='maxclust')
        score = silhouette_score(distance_matrix, labels, metric='precomputed')
        silhouette_scores.append(score)

    optimal_k = k_range[np.argmax(silhouette_scores)]

    return optimal_k, silhouette_scores


def create_block_matrix(adj_matrix: np.ndarray, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Permute nodes to create block matrix structure.
    Nodes are reordered so that nodes in the same cluster are adjacent.
    """
    # Sort nodes by cluster labels
    sorted_indices = np.argsort(labels)

    # Permute adjacency matrix
    block_matrix = adj_matrix[sorted_indices][:, sorted_indices]

    return block_matrix, sorted_indices