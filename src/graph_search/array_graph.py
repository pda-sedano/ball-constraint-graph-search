"""Graphs as arrays, for sizes where NetworkX's dictionaries cost too much.

An ``ArrayGraph`` is a node count and an (m, 2) array of edges between nodes
0..n-1: about 16 bytes per edge, against roughly 750 for a NetworkX graph. It
is what a graph file holds, so a million-node sample can go from file to
layout to image without becoming Python objects::

    from graph_search.graph_io import load_graph
    from graph_search.viz.draw import render

    graph_file, _ = load_graph("big.safetensors")
    render(graph_file.to_arrays(), "big.png", method="spectral",
           open_nodes=graph_file.open_nodes)

The helpers here are vectorized with numpy (no scipy needed): connected
components and multi-source BFS distances. Everything in ``viz`` accepts an
``ArrayGraph`` wherever it accepts a NetworkX graph; node i is labelled i.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import networkx as nx
import numpy as np


@dataclass(frozen=True, eq=False)
class ArrayGraph:
    """An undirected graph on nodes 0..num_nodes-1, stored as an edge array.

    ``edges`` is a read-only int64 array of shape (m, 2), one row per edge in
    either orientation. Nothing here rejects self-loops or repeated edges;
    ``graph_io.save_graph`` does, and the layouts ignore self-loops.
    """

    num_nodes: int
    edges: np.ndarray

    def __post_init__(self) -> None:
        n = int(self.num_nodes)
        if n < 0:
            raise ValueError(f"num_nodes must be non-negative, got {n}")
        edges = np.asarray(self.edges)
        if edges.size == 0:
            edges = np.zeros((0, 2), dtype=np.int64)
        if edges.ndim != 2 or edges.shape[1] != 2:
            raise ValueError(f"edges must have shape (m, 2), got {edges.shape}")
        if not np.issubdtype(edges.dtype, np.integer):
            raise ValueError(f"edges must be integers, got dtype {edges.dtype}")
        edges = edges.astype(np.int64, copy=True)
        if edges.size and (edges.min() < 0 or edges.max() >= n):
            raise ValueError(f"edges must join nodes 0..{n - 1}")
        edges.setflags(write=False)
        object.__setattr__(self, "num_nodes", n)
        object.__setattr__(self, "edges", edges)

    @property
    def num_edges(self) -> int:
        return int(self.edges.shape[0])

    def __len__(self) -> int:
        return self.num_nodes

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ArrayGraph):
            return NotImplemented
        return self.num_nodes == other.num_nodes and np.array_equal(self.edges, other.edges)

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return f"ArrayGraph(num_nodes={self.num_nodes}, num_edges={self.num_edges})"

    @classmethod
    def from_networkx(cls, graph: nx.Graph) -> ArrayGraph:
        """Number the nodes 0..n-1 in the graph's own order (node i is
        ``list(graph)[i]``); labels are not kept."""
        index = {v: i for i, v in enumerate(graph)}
        edges = np.fromiter(
            (index[x] for edge in graph.edges() for x in edge),
            dtype=np.int64,
            count=2 * graph.number_of_edges(),
        )
        return cls(len(index), edges.reshape(-1, 2))

    def to_networkx(self) -> nx.Graph:
        graph = nx.Graph()
        graph.add_nodes_from(range(self.num_nodes))
        graph.add_edges_from(self.edges.tolist())
        return graph

    def degrees(self) -> np.ndarray:
        """Each node's degree; a self-loop counts twice, as in NetworkX."""
        return np.bincount(self.edges.ravel(), minlength=self.num_nodes)

    def components(self) -> tuple[np.ndarray, np.ndarray]:
        """``(labels, sizes)``: ``labels[v]`` numbers v's connected component,
        0..c-1 in order of each component's lowest node, and ``sizes[k]`` is
        component k's node count."""
        return connected_components(self.num_nodes, self.edges)

    def distances(self, sources: Iterable[int]) -> np.ndarray:
        """Distance from each node to the nearest source, -1 where none is reachable."""
        return bfs_distances(self.num_nodes, self.edges, sources)


def connected_components(n: int, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Connected components of the graph on 0..n-1, as in ``ArrayGraph.components``.

    Pointer jumping: every node points at a parent with a lower number; each
    round hooks the larger root of each edge onto the smaller and compresses
    the trees fully, so roots are always the lowest node of their tree. About
    log n rounds of a few numpy passes each.
    """
    parent = np.arange(n, dtype=np.int64)
    if n == 0:
        return parent, np.zeros(0, dtype=np.int64)
    u, v = np.asarray(edges, dtype=np.int64).T if len(edges) else (parent[:0], parent[:0])
    while True:
        pu, pv = parent[u], parent[v]
        differ = pu != pv
        if not differ.any():
            break
        low, high = np.minimum(pu[differ], pv[differ]), np.maximum(pu[differ], pv[differ])
        np.minimum.at(parent, high, low)
        while True:
            grand = parent[parent]
            if np.array_equal(grand, parent):
                break
            parent = grand
    roots, labels, sizes = np.unique(parent, return_inverse=True, return_counts=True)
    del roots
    return labels.astype(np.int64), sizes.astype(np.int64)


def adjacency(n: int, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compressed adjacency ``(indptr, neighbors)``: the neighbors of v are
    ``neighbors[indptr[v]:indptr[v + 1]]``, in increasing order."""
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    keep = edges[:, 0] != edges[:, 1]
    tails = np.concatenate([edges[keep, 0], edges[keep, 1]])
    heads = np.concatenate([edges[keep, 1], edges[keep, 0]])
    order = np.lexsort((heads, tails))
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(tails, minlength=n), out=indptr[1:])
    return indptr, heads[order]


def bfs_distances(n: int, edges: np.ndarray, sources: Iterable[int]) -> np.ndarray:
    """Distance from each node to the nearest of ``sources``, -1 where none is
    reachable. One vectorized pass per distance layer."""
    distance = np.full(n, -1, dtype=np.int64)
    frontier = np.unique(np.fromiter(sources, dtype=np.int64))
    if frontier.size == 0:
        return distance
    if frontier.min() < 0 or frontier.max() >= n:
        raise ValueError(f"sources must be nodes 0..{n - 1}")
    indptr, neighbors = adjacency(n, edges)
    distance[frontier] = 0
    layer = 0
    while frontier.size:
        layer += 1
        starts, counts = indptr[frontier], indptr[frontier + 1] - indptr[frontier]
        total = int(counts.sum())
        if total == 0:
            break
        # Positions starts[i] .. starts[i] + counts[i] - 1 for every frontier node, flattened.
        offsets = np.repeat(starts - np.cumsum(counts) + counts, counts) + np.arange(total)
        reached = np.unique(neighbors[offsets])
        frontier = reached[distance[reached] < 0]
        distance[frontier] = layer
    return distance
