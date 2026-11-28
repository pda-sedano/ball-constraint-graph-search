import csv
import xml.etree.ElementTree as ET

import networkx as nx
import pytest

from graph_search.viz.export import node_attributes, to_csv, to_gexf, to_graphml

PATCH = nx.grid_2d_graph(3, 3)  # tuple labels, so numbering matters
OPEN = [(0, 0), (0, 1)]
POSITIONS = {v: (float(v[0]), float(v[1])) for v in PATCH}


def test_node_attributes():
    rows = node_attributes(PATCH, OPEN, r=2, positions=POSITIONS)
    assert [row["id"] for row in rows] == list(range(9))
    by_label = {row["label"]: row for row in rows}
    assert by_label["(0, 0)"] == {
        "id": 0,
        "label": "(0, 0)",
        "class": "open",
        "open": True,
        "distance_to_open": 0,
        "x": 0.0,
        "y": 0.0,
    }
    assert by_label["(1, 0)"]["class"] == "shadow"
    assert by_label["(2, 2)"]["class"] == "core" and by_label["(2, 2)"]["distance_to_open"] == 3
    closed = node_attributes(nx.path_graph(3))
    assert {row["class"] for row in closed} == {"node"}
    assert {row["distance_to_open"] for row in closed} == {-1}
    assert "x" not in closed[0]


def test_graphml_round_trip(tmp_path):
    path = to_graphml(PATCH, tmp_path / "patch.graphml", open_nodes=OPEN, r=2, positions=POSITIONS)
    back = nx.read_graphml(path, node_type=int)
    assert back.number_of_nodes() == 9 and back.number_of_edges() == PATCH.number_of_edges()
    assert back.nodes[0]["label"] == "(0, 0)" and back.nodes[0]["open"] is True
    assert back.nodes[8]["class"] == "core" and back.nodes[8]["x"] == 2.0
    relabelled = nx.relabel_nodes(back, {i: eval(back.nodes[i]["label"]) for i in back})
    assert nx.utils.edges_equal(relabelled.edges(), PATCH.edges())


def test_gexf_has_gephi_positions_and_colors(tmp_path):
    path = to_gexf(PATCH, tmp_path / "patch.gexf", open_nodes=OPEN, r=2, positions=POSITIONS)
    text = path.read_text()
    assert "viz:position" in text and "viz:color" in text
    root = ET.parse(path).getroot()
    namespace = {"g": root.tag.split("}")[0].strip("{")}
    nodes = root.findall(".//g:node", namespace)
    assert len(nodes) == 9
    back = nx.read_gexf(path)
    assert back.number_of_edges() == PATCH.number_of_edges()


def test_gexf_without_positions(tmp_path):
    path = to_gexf(nx.cycle_graph(4), tmp_path / "c.gexf")
    assert "viz:position" not in path.read_text()


def test_csv_files(tmp_path):
    nodes_path, edges_path = to_csv(PATCH, tmp_path / "out", open_nodes=OPEN, r=2, prefix="patch-")
    assert nodes_path.name == "patch-nodes.csv" and edges_path.name == "patch-edges.csv"
    with nodes_path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 9 and rows[0]["class"] == "open" and rows[0]["label"] == "(0, 0)"
    with edges_path.open() as f:
        edges = list(csv.reader(f))
    assert edges[0] == ["source", "target"] and len(edges) == 1 + PATCH.number_of_edges()
    ids = {int(c) for row in edges[1:] for c in row}
    assert ids == set(range(9))


def test_unknown_open_nodes_are_refused(tmp_path):
    with pytest.raises(ValueError, match="not in the graph"):
        to_csv(PATCH, tmp_path, open_nodes=[(9, 9)])


def test_array_graphs_export_the_same_files(tmp_path):
    from graph_search.array_graph import ArrayGraph

    graph = nx.convert_node_labels_to_integers(PATCH)
    arrays = ArrayGraph.from_networkx(graph)
    positions = {i: POSITIONS[v] for i, v in enumerate(PATCH)}
    for name, g in [("nx", graph), ("arrays", arrays)]:
        to_csv(g, tmp_path / name, open_nodes=[0, 1], r=2, positions=positions)
        to_graphml(g, tmp_path / f"{name}.graphml", open_nodes=[0, 1], r=2)
    for file in ["nodes.csv", "edges.csv"]:
        assert (tmp_path / "nx" / file).read_text() == (tmp_path / "arrays" / file).read_text()
    assert (tmp_path / "nx.graphml").read_text() == (tmp_path / "arrays.graphml").read_text()
    assert node_attributes(arrays, [0], r=2) == node_attributes(graph, [0], r=2)
