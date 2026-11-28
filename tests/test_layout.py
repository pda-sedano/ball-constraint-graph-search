"""Layouts: every method places every node, repeatably, at a sensible scale, and
the general-purpose methods recover the shape of graphs whose shape we know."""

import importlib.util
import math
import shutil
from contextlib import nullcontext

import networkx as nx
import numpy as np
import pytest

from graph_search.viz import layout as layout_module
from graph_search.viz.layout import (
    Layout,
    LayoutFallbackWarning,
    as_layout,
    edge_crossings,
    find_graphviz,
    layout,
    tutte_layout,
)

HAS_NEATO = shutil.which("neato") is not None
needs_neato = pytest.mark.skipif(not HAS_NEATO, reason="Graphviz (neato) not found")
HAS_SCIPY = importlib.util.find_spec("scipy") is not None
needs_scipy = pytest.mark.skipif(not HAS_SCIPY, reason="scipy not installed")

GRAPHS = {
    "grid": nx.grid_2d_graph(5, 4),
    "cycle": nx.cycle_graph(9),
    "petersen": nx.petersen_graph(),
    "tree": nx.balanced_tree(2, 3),
    "two parts": nx.disjoint_union_all([nx.cycle_graph(5), nx.path_graph(3), nx.empty_graph(1)]),
}
each_graph = pytest.mark.parametrize("graph", GRAPHS.values(), ids=GRAPHS.keys())


def available_methods():
    if not HAS_SCIPY:
        return ["auto", "stress", "sfdp"] if HAS_NEATO else []
    return ["auto", "stress", "sfdp", "spectral"]


def distance_correlation(graph, placed):
    """Pearson correlation between graph distance and distance in the layout."""
    lengths = dict(nx.all_pairs_shortest_path_length(graph))
    nodes = list(graph)
    graph_d, page_d = [], []
    for i, u in enumerate(nodes):
        for v in nodes[i + 1 :]:
            graph_d.append(lengths[u][v])
            page_d.append(math.dist(placed[u], placed[v]))
    return float(np.corrcoef(graph_d, page_d)[0, 1])


@each_graph
@pytest.mark.parametrize("method", available_methods())
def test_every_node_is_placed_repeatably(graph, method):
    with (
        pytest.warns(LayoutFallbackWarning)
        if not HAS_NEATO and method != "spectral"
        else nullcontext()
    ):
        first = layout(graph, method, seed=3)
    second = layout(graph, method, seed=3)
    assert first.nodes == tuple(graph.nodes)
    assert first.coords.shape == (len(graph), 2)
    assert np.isfinite(first.coords).all()
    assert np.allclose(first.coords, second.coords)
    assert len({tuple(np.round(p, 6)) for p in first.coords}) == len(graph) or method == "spectral"


@needs_neato
@each_graph
def test_edges_have_median_length_one(graph):
    placed = layout(graph, "stress")
    lengths = [math.dist(placed[u], placed[v]) for u, v in graph.edges()]
    assert np.median(lengths) == pytest.approx(1.0)


@needs_neato
def test_stress_recovers_a_grid_and_a_cycle():
    grid = nx.grid_2d_graph(8, 6)
    assert distance_correlation(grid, layout(grid, "stress")) > 0.95
    cycle = nx.cycle_graph(20)
    placed = layout(cycle, "stress")
    radii = np.linalg.norm(placed.coords, axis=1)
    assert radii.std() / radii.mean() < 0.02  # a round circle around the origin
    assert edge_crossings(cycle, placed) == 0


@needs_scipy
def test_spectral_recovers_a_grid_and_a_cycle():
    grid = nx.grid_2d_graph(10, 7)
    assert distance_correlation(grid, layout(grid, "spectral")) > 0.9
    placed = layout(nx.cycle_graph(30), "spectral")
    radii = np.linalg.norm(placed.coords, axis=1)
    assert radii.std() / radii.mean() < 1e-6


@needs_scipy
def test_spectral_uses_the_sparse_solver_for_big_graphs(monkeypatch):
    monkeypatch.setattr(layout_module, "DENSE_SPECTRAL_MAX_NODES", 10)
    grid = nx.grid_2d_graph(12, 9)
    assert distance_correlation(grid, layout(grid, "spectral")) > 0.9


@needs_neato
def test_three_dimensions():
    torus = nx.grid_2d_graph(8, 8, periodic=True)
    placed = layout(torus, "stress", dim=3)
    assert placed.dim == 3 and placed.coords.shape == (64, 3)
    spread = np.ptp(placed.coords, axis=0)
    assert spread[2] > 0.2 * spread[0]  # really uses the third axis
    with pytest.raises(ValueError, match="2D only"):
        layout(torus, "planar", dim=3)


def test_widest_direction_is_along_x():
    pytest.importorskip("scipy")
    long_grid = nx.grid_2d_graph(12, 3)
    for method in ["spectral", *(["stress"] if HAS_NEATO else [])]:
        spread = np.ptp(layout(long_grid, method).coords, axis=0)
        assert spread[0] > spread[1]


@needs_neato
def test_components_are_packed_without_overlap():
    graph = GRAPHS["two parts"]
    placed = layout(graph)
    boxes = []
    for component in nx.connected_components(graph):
        points = np.array([placed[v] for v in component])
        boxes.append((points.min(axis=0), points.max(axis=0)))
    for i, (lo_a, hi_a) in enumerate(boxes):
        for lo_b, hi_b in boxes[i + 1 :]:
            apart = (hi_a < lo_b).any() or (hi_b < lo_a).any()
            assert apart


def test_trivial_graphs():
    assert len(layout(nx.Graph())) == 0
    single = layout(nx.empty_graph(1))
    assert single.coords.tolist() == [[0.0, 0.0]]
    pair = layout(nx.path_graph(2), dim=3)
    assert pair.coords.shape == (2, 3)
    assert math.dist(pair[0], pair[1]) == pytest.approx(1.0)


@needs_neato
def test_auto_switches_to_sfdp_for_big_graphs(monkeypatch):
    graph = nx.grid_2d_graph(4, 4)
    assert layout(graph).method == "neato"
    monkeypatch.setattr(layout_module, "STRESS_MAX_NODES", 10)
    assert "sfdp" in layout(graph).method


def test_stress_falls_back_to_kamada_kawai_without_graphviz(monkeypatch):
    pytest.importorskip("scipy")
    monkeypatch.setenv("NEATO", "/nonexistent/neato")
    grid = nx.grid_2d_graph(5, 5)
    with pytest.warns(LayoutFallbackWarning, match="Kamada-Kawai"):
        placed = layout(grid, "stress")
    assert placed.method == "kamada-kawai"
    assert distance_correlation(grid, placed) > 0.95


def test_sfdp_falls_back_without_graph_tool_or_graphviz(monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "graph_tool.all", None)
    monkeypatch.setenv("SFDP", "/nonexistent/sfdp")
    with pytest.warns(LayoutFallbackWarning, match="spring"):
        placed = layout(nx.cycle_graph(10), "sfdp")
    assert placed.method == "spring"


def test_graph_tool_sfdp_is_used_when_installed():
    pytest.importorskip("graph_tool.all")
    grid = nx.grid_2d_graph(6, 6)
    first, second = layout(grid, "sfdp", seed=2), layout(grid, "sfdp", seed=2)
    assert first.method == "graph-tool sfdp"
    assert np.allclose(first.coords, second.coords)
    assert distance_correlation(grid, first) > 0.9


def test_find_graphviz(monkeypatch, tmp_path):
    from graph_search.viz.layout import GraphvizNotFound

    monkeypatch.setenv("NEATO", str(tmp_path / "missing"))
    with pytest.raises(GraphvizNotFound, match="NEATO="):
        find_graphviz("neato")
    monkeypatch.delenv("NEATO")
    monkeypatch.setenv("PATH", "")
    with pytest.raises(GraphvizNotFound, match="brew install graphviz"):
        find_graphviz("neato")


def test_bad_arguments():
    with pytest.raises(ValueError, match="unknown layout method"):
        layout(nx.path_graph(3), "circle")
    with pytest.raises(ValueError, match="dim"):
        layout(nx.path_graph(3), dim=4)


def test_as_layout_and_the_layout_object():
    square = nx.cycle_graph(4)
    placed = as_layout(square, {0: (0, 0), 1: (1, 0), 2: (1, 1), 3: (0, 1)})
    assert isinstance(placed, Layout) and placed.dim == 2 and len(placed) == 4
    assert placed[2] == (1.0, 1.0) and 3 in placed and 7 not in placed
    assert placed.as_dict()[1] == (1.0, 0.0)
    assert as_layout(square, placed) is placed
    with pytest.raises(ValueError, match="no position"):
        as_layout(square, {0: (0, 0)})
    with pytest.raises(ValueError, match="2D or all be 3D"):
        as_layout(nx.path_graph(2), {0: (0, 0), 1: (0, 0, 0)})


# --- Planar and fewest-crossings layouts ------------------------------------------


def test_edge_crossings():
    square = {0: (0, 0), 1: (1, 0), 2: (1, 1), 3: (0, 1)}
    assert edge_crossings(nx.cycle_graph(4), square) == 0
    assert edge_crossings(nx.complete_graph(4), square) == 1  # the two diagonals
    bowtie = {0: (0, 0), 1: (1, 1), 2: (1, 0), 3: (0, 1)}  # 0-1 crosses 2-3
    assert edge_crossings(nx.cycle_graph(4), bowtie) == 1
    assert edge_crossings(nx.path_graph(3), {0: (0, 0), 1: (1, 0), 2: (0, 0.5)}) == 0  # shared node


def test_tutte_layout_applies_only_to_3_connected_planar_graphs():
    cube = nx.convert_node_labels_to_integers(nx.hypercube_graph(3))
    positions = tutte_layout(cube)
    assert positions is not None and set(positions) == set(cube)
    assert edge_crossings(cube, positions) == 0
    distinct = {(round(x, 6), round(y, 6)) for x, y in positions.values()}
    assert len(distinct) == 8  # no two nodes coincide
    assert tutte_layout(nx.cycle_graph(6)) is None  # 2-connected
    assert tutte_layout(nx.petersen_graph()) is None  # not planar
    assert tutte_layout(nx.complete_graph(3)) is None  # too small
    assert layout(cube, "planar").method == "tutte"
    with pytest.raises(ValueError, match="3-connected planar"):
        layout(nx.cycle_graph(6), "planar")


@pytest.mark.parametrize("n", [5, 6, 9, 12])
def test_crossings_layout_draws_planar_graphs_without_crossings(n):
    """A single spring run drew the hexagon as a figure eight; picking by crossings fixes that."""
    for graph in (nx.cycle_graph(n), nx.circular_ladder_graph(n), nx.hypercube_graph(3)):
        placed = layout(graph, "crossings")
        assert edge_crossings(graph, placed) == 0
        assert placed.method.startswith("crossings")


def test_crossings_layout_refuses_big_graphs(monkeypatch):
    monkeypatch.setattr(layout_module, "CROSSINGS_MAX_NODES", 5)
    with pytest.raises(ValueError, match="at most 5 nodes"):
        layout(nx.cycle_graph(6), "crossings")


# --- Array graphs ------------------------------------------------------------------


def as_arrays(graph):
    from graph_search.array_graph import ArrayGraph

    return ArrayGraph.from_networkx(graph)


ARRAY_CASES = {
    "grid": nx.convert_node_labels_to_integers(nx.grid_2d_graph(5, 4)),
    "two parts": GRAPHS["two parts"],
    "cube": nx.convert_node_labels_to_integers(nx.hypercube_graph(3)),
}


@pytest.mark.parametrize("graph", ARRAY_CASES.values(), ids=ARRAY_CASES.keys())
def test_array_graphs_get_the_same_layout(graph):
    methods = (
        ["crossings"] + (["stress"] if HAS_NEATO else []) + (["spectral"] if HAS_SCIPY else [])
    )
    for method in methods:
        from_networkx = layout(graph, method, seed=1)
        from_arrays = layout(as_arrays(graph), method, seed=1)
        assert from_arrays.nodes == range(len(graph))
        assert from_arrays.method == from_networkx.method
        assert np.allclose(from_arrays.coords, from_networkx.coords), method
        assert edge_crossings(as_arrays(graph), from_arrays) == edge_crossings(graph, from_networkx)


def test_layout_of_an_array_graph_is_indexed_by_number():
    placed = as_layout(as_arrays(nx.path_graph(3)), np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 1.0]]))
    assert placed.nodes == range(3)
    assert placed[2] == (2.0, 1.0) and 2 in placed and 3 not in placed and "a" not in placed
    assert placed.as_dict() == {0: (0.0, 0.0), 1: (1.0, 0.0), 2: (2.0, 1.0)}
    with pytest.raises(KeyError):
        placed[5]
    with pytest.raises(ValueError, match=r"shape \(3, 2\) or \(3, 3\)"):
        as_layout(as_arrays(nx.path_graph(3)), np.zeros((2, 2)))
    networkx_positions = as_layout(nx.path_graph(3), np.zeros((3, 3)))
    assert networkx_positions.dim == 3


@needs_scipy
def test_big_array_graph_spectral_layout(monkeypatch):
    """The whole array path at a size where the sparse eigensolver runs."""
    from graph_search.array_graph import ArrayGraph

    side = 120
    index = np.arange(side * side).reshape(side, side)
    edges = np.vstack(
        [
            np.column_stack([index[:, :-1].ravel(), index[:, 1:].ravel()]),
            np.column_stack([index[:-1, :].ravel(), index[1:, :].ravel()]),
        ]
    )
    graph = ArrayGraph(side * side, edges)
    placed = layout(graph, "spectral")
    assert placed.coords.shape == (side * side, 2) and placed.nodes == range(side * side)
    corners = placed.coords[[index[0, 0], index[0, -1], index[-1, 0], index[-1, -1]]]
    middle = placed.coords[index[side // 2, side // 2]]
    assert np.linalg.norm(middle) < 0.1 * np.abs(corners).max()  # the sheet is centered
