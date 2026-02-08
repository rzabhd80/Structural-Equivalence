import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import silhouette_score, normalized_mutual_info_score
from typing import List, Tuple, Set
import requests


def plot_dendrogram(linkage_matrix: np.ndarray, save_path: str = None):
    """Plot hierarchical clustering dendrogram"""
    plt.figure(figsize=(12, 6))
    dendrogram(linkage_matrix)
    plt.title('Hierarchical Clustering Dendrogram (Structural Equivalence)')
    plt.xlabel('Node Index')
    plt.ylabel('Distance')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_silhouette_scores(silhouette_scores: List[float], optimal_k: int, save_path: str = None):
    """Plot silhouette scores for different k values"""
    plt.figure(figsize=(10, 6))
    k_range = range(2, len(silhouette_scores) + 2)
    plt.plot(k_range, silhouette_scores, 'bo-', linewidth=2, markersize=8)
    plt.axvline(x=optimal_k, color='r', linestyle='--', linewidth=2, label=f'Optimal k={optimal_k}')
    plt.xlabel('Number of Clusters (k)', fontsize=12)
    plt.ylabel('Silhouette Score', fontsize=12)
    plt.title('Silhouette Analysis for Optimal Cluster Number', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_block_matrix(block_matrix: np.ndarray, labels: np.ndarray,
                      sorted_indices: np.ndarray, vertex_list: List[int], save_path: str = None):
    """Visualize block matrix with cluster boundaries"""
    plt.figure(figsize=(12, 10))

    # Map sorted indices back to actual vertex IDs
    sorted_node_ids = [vertex_list[i] for i in sorted_indices]

    # Plot the permuted adjacency matrix
    sns.heatmap(block_matrix, cmap='Blues', cbar=True, square=True,
                xticklabels=sorted_node_ids, yticklabels=sorted_node_ids)

    # Draw cluster boundaries
    unique_labels = np.unique(labels[sorted_indices])
    boundaries = []
    for label in unique_labels:
        idx = np.where(labels[sorted_indices] == label)[0]
        if len(idx) > 0:
            boundaries.append(idx[-1] + 0.5)

    for boundary in boundaries[:-1]:
        plt.axhline(y=boundary, color='red', linewidth=2)
        plt.axvline(x=boundary, color='red', linewidth=2)

    plt.title('Block Matrix (Node Permutation by Structural Equivalence)', fontsize=14)
    plt.xlabel('Node ID', fontsize=12)
    plt.ylabel('Node ID', fontsize=12)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def interpret_structural_positions(adj_matrix: np.ndarray, labels: np.ndarray,
                                   vertex_list: List[int]):
    """Interpret structural positions/roles"""
    print("\n" + "=" * 80)
    print("STRUCTURAL EQUIVALENCE INTERPRETATION")
    print("=" * 80)

    unique_labels = np.unique(labels)

    for label in unique_labels:
        nodes_in_cluster = np.where(labels == label)[0]
        actual_node_ids = [vertex_list[i] for i in nodes_in_cluster]

        print(f"\n Structural Position {label + 1}:")
        print(f"   Nodes: {actual_node_ids}")

        # Analyze connection patterns
        degrees = [np.sum(adj_matrix[i]) for i in nodes_in_cluster]
        avg_degree = np.mean(degrees)

        # Check within-cluster connections
        within_connections = 0
        for i in nodes_in_cluster:
            for j in nodes_in_cluster:
                if i < j:
                    within_connections += adj_matrix[i, j]

        print(f"   Average Degree: {avg_degree:.2f}")
        print(f"   Within-Cluster Edges: {within_connections}")

        # Role interpretation
        if avg_degree > np.mean(np.sum(adj_matrix, axis=1)):
            print(f"   Role:  Hub/Central nodes")
        elif len(nodes_in_cluster) > 1 and within_connections > 0:
            print(f"   Role:  Cohesive group")
        else:
            print(f"   Role:  Peripheral/Bridge nodes")


def interpret_communities(adj_matrix: np.ndarray, communities: np.ndarray,
                          vertex_list: List[int]):
    """Interpret community structure"""
    print("\n" + "=" * 80)
    print("COMMUNITY DETECTION INTERPRETATION")
    print("=" * 80)

    unique_communities = np.unique(communities)

    for comm in unique_communities:
        nodes_in_comm = np.where(communities == comm)[0]
        actual_node_ids = [vertex_list[i] for i in nodes_in_comm]

        print(f"\n Community {comm + 1}:")
        print(f"   Nodes: {actual_node_ids}")
        print(f"   Size: {len(nodes_in_comm)} nodes")

        # Internal edges
        internal_edges = 0
        for i in nodes_in_comm:
            for j in nodes_in_comm:
                if i < j:
                    internal_edges += adj_matrix[i, j]

        # External edges
        external_edges = 0
        for i in nodes_in_comm:
            for j in range(len(adj_matrix)):
                if j not in nodes_in_comm:
                    external_edges += adj_matrix[i, j]

        print(f"   Internal Edges: {internal_edges}")
        print(f"   External Edges: {external_edges}")

        if internal_edges > 0:
            density = (2 * internal_edges) / (len(nodes_in_comm) * (len(nodes_in_comm) - 1))
            print(f"   Internal Density: {density:.3f}")


def compare_methods(structural_labels: np.ndarray, community_labels: np.ndarray):
    """Compare structural equivalence with community detection using NMI"""
    nmi = normalized_mutual_info_score(structural_labels, community_labels)

    print("\n" + "=" * 80)
    print("COMPARISON: STRUCTURAL EQUIVALENCE vs COMMUNITY DETECTION")
    print("=" * 80)
    print(f"\n📊 Normalized Mutual Information (NMI): {nmi:.4f}")

    if nmi > 0.7:
        interpretation = "Very high overlap - methods identify similar groupings"
    elif nmi > 0.5:
        interpretation = "Moderate overlap - methods capture related but distinct patterns"
    elif nmi > 0.3:
        interpretation = "Low overlap - methods identify different aspects of network structure"
    else:
        interpretation = "Very low overlap - methods reveal fundamentally different structures"

    print(f"   Interpretation: {interpretation}")

    print("\n Key Differences:")
    print("   • Structural Equivalence: Groups nodes with SIMILAR connection patterns")
    print("     (nodes don't need to be connected to each other)")
    print("   • Community Detection: Groups nodes that are DENSELY CONNECTED")
    print("     (focuses on actual edge density within groups)")

    return nmi
