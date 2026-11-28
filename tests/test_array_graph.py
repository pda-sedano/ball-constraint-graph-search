"""ArrayGraph and its vectorized helpers, checked against NetworkX."""

import networkx as nx
import numpy as np
import pytest

from graph_search.array_graph import (
    ArrayGraph,
    adjacency,
    connected_components,
)


def random_graphs():
    rng = np.random.default_rng(7)
    graphs = [nx.empty_graph(0), nx.empty_graph(5), nx.path_graph(1), nx.petersen_graph()]
    for n, p in [(30, 0.03), (60, 0.05), (100, 0.02), (40, 0.2)]:
        graphs.append(nx.gnp_random_graph(n, p, seed=int(rng.integers(1000))))
    graphs.append(nx.disjoint_union_all([nx.cycle_graph(7), nx.empty_graph(3), nx.star_graph(4)]))
    return graphs


def test_construction_and_validation():
    graph = ArrayGraph(4, [[0, 1], [3, 2]])
    assert graph.num_nodes == 4 and graph.num_edges == 2 and len(graph) == 4
    assert graph.edges.dtype == np.int64 and not graph.edges.flags.writeable
    assert repr(graph) == "ArrayGraph(num_nodes=4, num_edges=2)"
    assert graph == ArrayGraph(4, np.array([[0, 1], [3, 2]], dtype=np.uint32))
    assert graph != ArrayGraph(4, [[0, 1]])
    assert ArrayGraph(3, []).edges.shape == (0, 2)
    with pytest.raises(ValueError, match="shape"):
        ArrayGraph(3, [[0, 1, 2]])
    with pytest.raises(ValueError, match="integers"):
        ArrayGraph(3, [[0.0, 1.0]])
    with pytest.raises(ValueError, match="join nodes 0..2"):
        ArrayGraph(3, [[0, 3]])
    with pytest.raises(ValueError, match="non-negative"):
        ArrayGraph(-1, [])
    source = np.array([[0, 1]])
    copied = ArrayGraph(2, source)
    source[0, 0] = 1
    assert copied.edges.tolist() == [[0, 1]]  # the graph keeps its own copy


def test_networkx_round_trip_and_degrees():
    graph = nx.relabel_nodes(nx.petersen_graph(), {i: f"v{i}" for i in range(10)})
    arrays = ArrayGraph.from_networkx(graph)
    assert arrays.num_nodes == 10 and arrays.num_edges == 15
    back = arrays.to_networkx()
    assert list(back) == list(range(10))
    assert nx.is_isomorphic(back, graph)
    assert arrays.degrees().tolist() == [3] * 10
    assert ArrayGraph(3, [[0, 0], [0, 1]]).degrees().tolist() == [3, 1, 0]


@pytest.mark.parametrize("graph", random_graphs())
def test_components_match_networkx(graph):
    arrays = ArrayGraph.from_networkx(graph)
    labels, sizes = arrays.components()
    expected = sorted(nx.connected_components(graph), key=min)
    assert len(sizes) == len(expected)
    for k, component in enumerate(expected):
        assert set(np.flatnonzero(labels == k).tolist()) == component
        assert sizes[k] == len(component)


def test_components_of_a_long_path_and_repeated_edges():
    n = 100_000
    path = np.column_stack([np.arange(n - 1), np.arange(1, n)])[::-1]  # worst order for hooking
    labels, sizes = connected_components(n, path)
    assert sizes.tolist() == [n] and labels.max() == 0
    labels, sizes = connected_components(4, np.array([[2, 3], [3, 2], [1, 1]]))
    assert labels.tolist() == [0, 1, 2, 2] and sizes.tolist() == [1, 1, 2]


@pytest.mark.parametrize("graph", random_graphs())
def test_distances_match_networkx(graph):
    arrays = ArrayGraph.from_networkx(graph)
    sources = list(range(0, len(graph), 7))
    got = arrays.distances(sources)
    expected = nx.multi_source_dijkstra_path_length(graph, set(sources)) if sources else {}
    assert got.tolist() == [expected.get(v, -1) for v in range(len(graph))]


def test_distances_edge_cases():
    graph = ArrayGraph(5, [[0, 1], [1, 2], [3, 4], [2, 2]])
    assert graph.distances([]).tolist() == [-1] * 5
    assert graph.distances([2, 2]).tolist() == [2, 1, 0, -1, -1]
    with pytest.raises(ValueError, match="sources"):
        graph.distances([5])


def test_adjacency():
    indptr, neighbors = adjacency(4, np.array([[2, 0], [0, 1], [3, 3], [1, 2]]))
    assert [neighbors[indptr[v] : indptr[v + 1]].tolist() for v in range(4)] == [
        [1, 2],
        [0, 2],
        [0, 1],
        [],
    ]
