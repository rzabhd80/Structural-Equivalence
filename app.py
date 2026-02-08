import numpy as np
from scipy.cluster.hierarchy import fcluster

from analyzer.community import greedy_modularity_communities, compute_modularity
from analyzer.structural import compute_structural_distance_matrix, hierarchical_clustering, find_optimal_clusters, \
    create_block_matrix
from dataset.dataset import load_karate_graph
from metrics.visualization import plot_dendrogram, plot_silhouette_scores, plot_block_matrix, \
    interpret_structural_positions, interpret_communities, compare_methods


def main():
    print("Zachary Karate Club - Structural Equivalence Analysis")
    print("=" * 80)

    print("\n Loading dataset...")
    adj_matrix, vertex_list = load_karate_graph()
    n_edges = np.sum(adj_matrix) // 2
    print(f"   Loaded {len(vertex_list)} nodes, {n_edges} edges")

    print("\n Computing structural distance matrix...")
    distance_matrix = compute_structural_distance_matrix(adj_matrix)
    print(f"   Distance matrix shape: {distance_matrix.shape}")

    print("\nPerforming hierarchical clustering...")
    linkage_matrix = hierarchical_clustering(distance_matrix)
    plot_dendrogram(linkage_matrix, save_path='dendrogram.png')

    print("\n Finding optimal number of clusters...")
    optimal_k, silhouette_scores = find_optimal_clusters(distance_matrix, linkage_matrix)
    print(f"   Optimal k: {optimal_k}")
    plot_silhouette_scores(silhouette_scores, optimal_k, save_path='silhouette.png')

    structural_labels = fcluster(linkage_matrix, optimal_k, criterion='maxclust') - 1

    print("\n Creating block matrix with node permutation...")
    block_matrix, sorted_indices = create_block_matrix(adj_matrix, structural_labels)
    plot_block_matrix(block_matrix, structural_labels, sorted_indices, vertex_list, save_path='block_matrix.png')

    print("\n Interpreting structural positions...")
    interpret_structural_positions(adj_matrix, structural_labels, vertex_list)

    print("\n Running community detection...")
    community_labels = greedy_modularity_communities(adj_matrix)
    modularity = compute_modularity(adj_matrix, community_labels)
    print(f"   Found {len(np.unique(community_labels))} communities")
    print(f"   Modularity: {modularity:.4f}")
    interpret_communities(adj_matrix, community_labels, vertex_list)

    print("\nComparing structural equivalence with community detection...")
    nmi = compare_methods(structural_labels, community_labels)

    print("\n" + "=" * 80)
    print("✅ Analysis Complete!")
    print("=" * 80)

    return {
        'adj_matrix': adj_matrix,
        'vertex_list': vertex_list,
        'structural_labels': structural_labels,
        'community_labels': community_labels,
        'optimal_k': optimal_k,
        'nmi': nmi,
        'modularity': modularity
    }


if __name__ == "__main__":
    results = main()
