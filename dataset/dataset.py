from typing import List, Tuple, Set

import igraph as ig
import numpy as np
import requests


def load_dataset(file_path: str) -> List[str]:
    """Load dataset from file"""
    with open(file_path) as file_dec:
        fetched_data = file_dec.readlines()
    return fetched_data


def fetch_karate_dataset() -> list[str] | None:
    """Fetch Zachary Karate Club dataset from online source"""
    url = "https://networkrepository.com/soc-karate.php"
    try:
        response = requests.get(url)
        lines = response.text.strip().split('\n')
        # Filter out comment lines
        return [line for line in lines if not line.startswith('%')]
    except:
        return None


def data_sanitize_get_vertices_arc(read_lines: List[str]) -> Tuple[List[Tuple], Set]:
    """Parse edges and extract vertices"""
    arcs = [list(i.split(" ")) for i in read_lines]
    arcs_parsed = []

    for i in arcs:
        tuple_arc = tuple([int(j.strip()) for j in i if j.strip()])
        if len(tuple_arc) == 2:
            arcs_parsed.append(tuple_arc)

    vertices = set([int(j) for i in arcs for j in i if j.strip()])
    return arcs_parsed, vertices


def build_adjacency_matrix(arcs: List[Tuple], vertices: Set) -> np.ndarray:
    """Build adjacency matrix from edges"""
    n = len(vertices)
    vertex_list = sorted(list(vertices))
    vertex_to_idx = {v: i for i, v in enumerate(vertex_list)}

    adj_matrix = np.zeros((n, n), dtype=int)

    for u, v in arcs:
        i, j = vertex_to_idx[u], vertex_to_idx[v]
        adj_matrix[i, j] = 1
        adj_matrix[j, i] = 1  # Undirected graph

    return adj_matrix, vertex_list


def load_karate_graph():
    """Load Zachary Karate Club: try file → online → igraph fallback"""

    # Try local file first
    try:
        print("   Trying local file...")
        fetched_lines = load_dataset('karate.edges')
        arcs, vertices = data_sanitize_get_vertices_arc(fetched_lines)
        adj_matrix, vertex_list = build_adjacency_matrix(arcs, vertices)
        print("   ✓ Loaded from local file")
        return adj_matrix, vertex_list
    except:
        pass

    # Try online fetch
    try:
        print("   Trying online source...")
        fetched_lines = fetch_karate_dataset()
        if fetched_lines:
            arcs, vertices = data_sanitize_get_vertices_arc(fetched_lines)
            adj_matrix, vertex_list = build_adjacency_matrix(arcs, vertices)
            print("   ✓ Loaded from online source")
            return adj_matrix, vertex_list
    except:
        pass

        # Fallback to igraph Famous dataset
    try:
        print("   Using igraph fallback...")
        karate = ig.Graph.Famous("Zachary")
        adj_matrix = np.array(karate.get_adjacency().data)
        vertex_list = list(range(karate.vcount()))
        print("   ✓ Loaded using igraph.Graph.Famous('Zachary')")
        return adj_matrix, vertex_list
    except:
        pass

    raise Exception("Could not load Zachary Karate Club dataset from any source!")
