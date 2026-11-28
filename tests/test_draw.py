import networkx as nx
import pytest

from graph_search.balltype import BallType
from graph_search.ruleset import Ruleset
from graph_search.viz.draw import (
    PADDING,
    layered_positions,
    layout_components,
    panel_notes,
)

BALLS = {
    "single": [],
    "edge": [[0, 1]],
    "star": [[0, 1], [1, 2], [1, 3]],
    "path-ball": [[0, 1], [0, 2], [1, 3], [2, 4]],
    "uneven": [[0, 1], [0, 2], [0, 3], [1, 4], [4, 5], [4, 6]],
    "disconnected": [[0, 1], [0, 2], [2, 3], [4, 5], [5, 6], [6, 4]],
    "rootless": [[1, 2], [2, 3], [2, 4]],
    "three-components": [[0, 1], [2, 3], [5, 6], [6, 7]],
}

each_ball = pytest.mark.parametrize("edges", BALLS.values(), ids=BALLS.keys())


def placed_components(edges):
    """For each component, ``rows[d]`` is the (x, y) of each node at distance d from its anchor."""
    ball = BallType.from_edges(edges)
    pos = layered_positions(ball)
    return [[[pos[v] for v in row] for row in layers] for layers in layout_components(ball)]


# --- layout_components ------------------------------------------------------------


@pytest.mark.parametrize(
    "name, expected",
    [
        ("single", [[[0]]]),
        ("star", [[[0], [1], [2, 3]]]),
        ("disconnected", [[[0], [1, 2], [3]], [[4], [5, 6]]]),
        ("rootless", [[[1], [2], [3, 4]]]),
        ("three-components", [[[0], [1]], [[2], [3]], [[5], [6], [7]]]),
    ],
)
def test_layout_components(name, expected):
    assert layout_components(BallType.from_edges(BALLS[name])) == expected


def test_rootless_has_no_invented_root():
    """No node 0 is drawn when the edge list has none."""
    ball = BallType.from_edges(BALLS["rootless"])
    assert 0 not in layered_positions(ball)


# --- layered_positions ------------------------------------------------------------


@each_ball
def test_every_node_gets_its_own_position(edges):
    ball = BallType.from_edges(edges)
    pos = layered_positions(ball)
    nodes = set(ball.to_networkx())
    assert set(pos) == nodes
    assert len(set(pos.values())) == len(nodes)


@each_ball
def test_layer_d_is_at_height_minus_d(edges):
    """Every component's layers are rows, and all anchors share the top row."""
    for rows in placed_components(edges):
        for depth, row in enumerate(rows):
            assert {y for _, y in row} == {-depth}


@each_ball
def test_rows_are_unit_spaced(edges):
    for rows in placed_components(edges):
        for row in rows:
            xs = sorted(x for x, _ in row)
            assert [b - a for a, b in zip(xs, xs[1:])] == pytest.approx([1.0] * (len(xs) - 1))


@each_ball
def test_rows_are_centered_on_their_anchor(edges):
    for rows in placed_components(edges):
        anchor_x = rows[0][0][0]
        for row in rows:
            assert sum(x for x, _ in row) / len(row) == pytest.approx(anchor_x)


@each_ball
def test_components_sit_side_by_side_without_overlap(edges):
    """Each component lies wholly to the right of the one before, at least two spacings away."""
    spans = [
        (min(x for row in rows for x, _ in row), max(x for row in rows for x, _ in row))
        for rows in placed_components(edges)
    ]
    for (_, right), (left, _) in zip(spans, spans[1:]):
        assert left - right >= 2.0


# --- panel_notes ------------------------------------------------------------------


@pytest.mark.parametrize(
    "name, r, expected",
    [
        ("star", 2, []),
        ("edge", 2, ["depth 1, r = 2"]),
        ("uneven", 2, ["depth 3, r = 2"]),
        ("single", 1, ["depth 0, r = 1"]),
        ("disconnected", 2, ["unreached: [4, 5, 6]"]),
        ("three-components", 2, ["depth 1, r = 2", "unreached: [2, 3, 5, 6, 7]"]),
        ("rootless", 2, ["no root (node 0)"]),
    ],
)
def test_panel_notes(name, r, expected):
    """Every applicable note is listed, so shallow and disconnected show together."""
    assert panel_notes(BallType.from_edges(BALLS[name]), r) == expected


# --- Drawing (needs matplotlib) ----------------------------------------------------


@pytest.fixture
def plt():
    pyplot = pytest.importorskip("matplotlib.pyplot")
    pyplot.switch_backend("Agg")
    yield pyplot
    pyplot.close("all")


@each_ball
def test_draw_ball_keeps_every_node_inside_the_axes(plt, edges):
    """Limits leave PADDING around every node center, and aspect is equal."""
    from graph_search.viz.draw import draw_ball

    ball = BallType.from_edges(edges)
    ax = draw_ball(ball)
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    for x, y in layered_positions(ball).values():
        assert x0 + PADDING <= x + 1e-9 and x <= x1 - PADDING + 1e-9
        assert y0 + PADDING <= y + 1e-9 and y <= y1 - PADDING + 1e-9
    assert ax.get_aspect() == 1.0


def test_draw_ruleset_panels_share_one_scale(plt):
    """Every panel spans the same data width and height, so spacing is comparable."""
    from graph_search.viz.draw import draw_ruleset

    types = tuple(BallType.from_edges(edges, label=name) for name, edges in BALLS.items())
    fig = draw_ruleset(Ruleset(name="all", r=2, types=types))
    panels = [ax for ax in fig.axes if ax.has_data()]
    assert len(panels) == len(types)
    spans = {
        (
            round(ax.get_xlim()[1] - ax.get_xlim()[0], 9),
            round(ax.get_ylim()[1] - ax.get_ylim()[0], 9),
        )
        for ax in panels
    }
    assert len(spans) == 1


def test_draw_ruleset_titles_carry_notes(plt):
    from graph_search.viz.draw import draw_ruleset

    types = (BallType.from_edges(BALLS["star"], label="ok"), BallType.from_edges(BALLS["rootless"]))
    fig = draw_ruleset(Ruleset(name="x", r=2, types=types))
    titles = [ax.get_title() for ax in fig.axes if ax.has_data()]
    assert titles == ["0: ok", "type 1\nno root (node 0)"]


# --- Node classes ------------------------------------------------------------------


def test_node_classes_follow_distance_to_the_open_set():
    from graph_search.viz.draw import node_classes

    path = nx.path_graph(6)  # 0 - 1 - 2 - 3 - 4 - 5
    assert node_classes(path, [0], r=3) == {
        0: "open",
        1: "shadow",
        2: "shadow",
        3: "core",
        4: "core",
        5: "core",
    }
    assert node_classes(path, [0, 5], r=2) == {
        0: "open",
        1: "shadow",
        2: "core",
        3: "core",
        4: "shadow",
        5: "open",
    }
    assert set(node_classes(path, r=2).values()) == {"core"}
    assert node_classes(path, [2]) == {v: "open" if v == 2 else "node" for v in path}
    two_parts = nx.disjoint_union(nx.path_graph(2), nx.path_graph(2))
    assert node_classes(two_parts, [0], r=2) == {0: "open", 1: "shadow", 2: "core", 3: "core"}
    with pytest.raises(ValueError, match="not in the graph"):
        node_classes(path, [9])
    with pytest.raises(ValueError, match="r must be"):
        node_classes(path, [0], r=0)


# --- Whole graphs -------------------------------------------------------------------


def g6(graph):
    return nx.to_graph6_bytes(graph, header=False).decode().strip()


def small_baseline():
    """A hand-made baseline: two graphs at n = 6, one at n = 8, none at n = 7."""
    from graph_search.enumeration import Baseline, Level, ValidGraph

    def level(n, graphs):
        return Level(n, 10, tuple(ValidGraph(g6(g), aut) for g, aut in graphs))

    return Baseline(
        r=2,
        degree_range=(2, 3),
        levels={
            6: level(6, [(nx.cycle_graph(6), 12), (nx.circular_ladder_graph(3), 12)]),
            7: level(7, []),
            8: level(8, [(nx.hypercube_graph(3), 48)]),
        },
    )


def test_draw_graph_keeps_every_node_inside_the_axes(plt):
    from graph_search.viz.draw import draw_graph
    from graph_search.viz.layout import layout

    graph = nx.hypercube_graph(3)
    placed = layout(graph)
    ax = draw_graph(graph, placed)
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    for x, y in placed.coords:
        assert x0 < x < x1 and y0 < y < y1
    assert ax.get_aspect() == 1.0


def test_draw_graph_styles_open_nodes_and_highlights(plt):
    from matplotlib.collections import LineCollection, PathCollection
    from matplotlib.colors import to_hex

    from graph_search.viz.draw import CLASS_FILL, HIGHLIGHT_COLOR, draw_graph

    graph = nx.cycle_graph(8)
    ax = draw_graph(graph, open_nodes=[0, 1], r=2, highlight_edges=[(3, 4), (5, 4)])
    (nodes,) = [c for c in ax.collections if isinstance(c, PathCollection)]
    fills = [to_hex(c) for c in nodes.get_facecolors()]
    expected = {
        "open": CLASS_FILL["open"],
        "shadow": CLASS_FILL["shadow"],
        "core": CLASS_FILL["core"],
    }
    assert fills[0] == fills[1] == expected["open"]
    assert fills[2] == fills[7] == expected["shadow"]
    assert fills[4] == expected["core"]
    lines = [c for c in ax.collections if isinstance(c, LineCollection)]
    assert [len(c.get_segments()) for c in lines] == [6, 2]
    assert to_hex(lines[1].get_colors()[0]) == HIGHLIGHT_COLOR
    with pytest.raises(ValueError, match="not edges"):
        draw_graph(graph, highlight_edges=[(0, 4)])


def test_draw_graph_takes_positions_in_either_form(plt):
    from graph_search.viz.draw import draw_graph

    square = nx.cycle_graph(4)
    positions = {0: (0, 0), 1: (1, 0), 2: (1, 1), 3: (0, 1)}
    ax = draw_graph(square, positions, with_labels=True)
    assert sorted(t.get_text() for t in ax.texts) == ["0", "1", "2", "3"]
    with pytest.raises(ValueError, match="no position"):
        draw_graph(square, {0: (0, 0)})


def test_draw_graph_in_3d(plt):
    from graph_search.viz.draw import draw_graph

    ax = draw_graph(nx.grid_2d_graph(3, 3), dim=3, method="spectral")
    assert hasattr(ax, "get_zlim")
    _, flat = plt.subplots()
    with pytest.raises(ValueError, match="3D axes"):
        draw_graph(nx.path_graph(4), ax=flat, dim=3)


def test_render_writes_an_image(plt, tmp_path):
    from graph_search.viz.draw import render

    path = render(nx.grid_2d_graph(6, 6), tmp_path / "grid.png", backend="matplotlib", dpi=50)
    assert path.exists() and path.read_bytes()[:4] == b"\x89PNG"


def test_graph_tool_backend(plt, tmp_path):
    pytest.importorskip("graph_tool.all")
    from graph_search.viz.draw import draw_graph, render

    graph = nx.grid_2d_graph(5, 5)
    ax = draw_graph(graph, backend="graph-tool", open_nodes=[(0, 0)], r=2)
    assert ax.get_aspect() == 1.0
    path = render(graph, tmp_path / "grid.png", backend="graph-tool", dpi=50)
    assert path.read_bytes()[:4] == b"\x89PNG"


def test_backend_errors(plt, monkeypatch):
    from graph_search.viz import draw

    with pytest.raises(ValueError, match="backend must be"):
        draw.draw_graph(nx.path_graph(3), backend="svg")
    monkeypatch.setattr(draw, "_graph_tool_available", lambda: False)
    with pytest.raises(ImportError, match="graph-tool"):
        draw.draw_graph(nx.path_graph(3), backend="graph-tool")
    with pytest.raises(ValueError, match="2D"):
        draw.draw_graph(nx.path_graph(4), dim=3, backend="graph-tool")


def test_draw_baseline_panels_in_order_with_aut(plt):
    from graph_search.viz.draw import draw_baseline

    fig = draw_baseline(small_baseline(), title="toy")
    titles = [ax.get_title() for ax in fig.axes if ax.has_data()]
    assert titles == ["n = 6, |Aut| = 12", "n = 6, |Aut| = 12", "n = 8, |Aut| = 48"]
    assert fig._suptitle.get_text() == "toy (r = 2)"


def test_draw_baseline_limit_and_sizes(plt):
    from graph_search.viz.draw import draw_baseline

    fig = draw_baseline(small_baseline(), limit=2)
    assert len([ax for ax in fig.axes if ax.has_data()]) == 2
    assert fig._suptitle.get_text() == "Valid closed graphs (r = 2)\nfirst 2 of 3"

    fig = draw_baseline(small_baseline(), sizes=[8])
    assert [ax.get_title() for ax in fig.axes if ax.has_data()] == ["n = 8, |Aut| = 48"]


def test_draw_baseline_with_nothing_to_show(plt):
    from graph_search.viz.draw import draw_baseline

    fig = draw_baseline(small_baseline(), sizes=[7])
    assert not [ax for ax in fig.axes if ax.has_data()]
    assert fig._suptitle.get_text() == "Valid closed graphs (r = 2)\nnone for n = 7"
    assert "no graphs" in [t.get_text() for t in fig.axes[0].texts]

    fig = draw_baseline(small_baseline(), sizes=[7, 9])
    assert fig._suptitle.get_text().endswith("none for n = 7")


def test_draw_graphs_checks_its_arguments(plt):
    from graph_search.viz.draw import draw_graphs

    with pytest.raises(ValueError, match="ncols"):
        draw_graphs([nx.path_graph(3)], ncols=0)
    with pytest.raises(ValueError, match="titles"):
        draw_graphs([nx.path_graph(3)], titles=["a", "b"])
    with pytest.raises(ValueError, match="open_nodes"):
        draw_graphs([nx.path_graph(3)], open_nodes=[[0], [1]])


def test_draw_graphs_in_3d(plt):
    from graph_search.viz.draw import draw_graphs

    fig = draw_graphs([nx.cycle_graph(5), nx.path_graph(4)], dim=3, method="spectral")
    assert all(hasattr(ax, "get_zlim") for ax in fig.axes)


# --- Snapshots ----------------------------------------------------------------------


def fake_run(snapshots, num_nodes=6):
    """Just what draw_snapshots reads from a Run."""
    from types import SimpleNamespace

    return SimpleNamespace(num_nodes=num_nodes, snapshots=snapshots)


def snapshot(step, edges, aut=1, open_nodes=()):
    from graph_search.sampler import Snapshot

    return Snapshot(step, tuple(edges), aut, tuple(open_nodes))


CYCLE6 = [(i, (i + 1) % 6) for i in range(6)]
PATH6 = [(i, i + 1) for i in range(5)]


def test_draw_snapshots_from_a_run(plt):
    from graph_search.viz.draw import draw_snapshots

    run = fake_run(
        [
            snapshot(100, CYCLE6, 12),
            snapshot(200, PATH6, 2, open_nodes=[0, 5]),
            snapshot(300, CYCLE6, 12),  # the same state as step 100
        ]
    )
    fig = draw_snapshots(run, pick=None, distinct=False)
    titles = [ax.get_title() for ax in fig.axes if ax.has_data()]
    assert titles == ["step 100 · |Aut| = 12", "step 200 · |Aut| = 2", "step 300 · |Aut| = 12"]
    assert fig._suptitle.get_text() == "3 of 3 snapshots"
    fig = draw_snapshots(run, pick=1, distinct=False)
    assert [ax.get_title() for ax in fig.axes if ax.has_data()] == ["step 100 · |Aut| = 12"]
    fig = draw_snapshots(run, pick=[-1], distinct=False)
    assert [ax.get_title() for ax in fig.axes if ax.has_data()] == ["step 300 · |Aut| = 12"]
    with pytest.raises(ValueError, match="out of range"):
        draw_snapshots(run, pick=[5])
    with pytest.raises(ValueError, match="at least 1"):
        draw_snapshots(run, pick=0)


def test_draw_snapshots_drops_repeats(plt):
    from graph_search.viz.draw import draw_snapshots

    swap = {0: 1, 1: 0}
    relabelled = [(swap.get(u, u), swap.get(v, v)) for u, v in CYCLE6]  # isomorphic, other edges
    run = fake_run([snapshot(1, CYCLE6, 12), snapshot(2, relabelled, 12), snapshot(3, PATH6, 2)])
    try:
        import graph_search_rs
    except ImportError:
        expected = 3  # without nauty only identical edge sets count as repeats
    else:
        expected = 2
    fig = draw_snapshots(run, pick=None)
    assert len([ax for ax in fig.axes if ax.has_data()]) == expected
    assert fig._suptitle.get_text() == f"{expected} of {expected} distinct snapshots (3 in all)"


def test_draw_snapshots_from_files(plt, tmp_path):
    from graph_search.graph_io import save_graph
    from graph_search.viz.draw import draw_snapshots

    folder = tmp_path / "snapshots"
    folder.mkdir()
    save_graph(folder / "b.safetensors", nx.cycle_graph(5), [0], {"step": 20, "automorphisms": 2})
    save_graph(folder / "a.safetensors", nx.path_graph(5), [], {"step": 10, "automorphisms": 2})
    fig = draw_snapshots(folder, distinct=False, r=2)
    titles = [ax.get_title() for ax in fig.axes if ax.has_data()]
    assert titles == ["step 10 · |Aut| = 2", "step 20 · |Aut| = 2"]
    fig = draw_snapshots(folder / "b.safetensors", distinct=False)
    assert [ax.get_title() for ax in fig.axes if ax.has_data()] == ["step 20 · |Aut| = 2"]
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError):
        draw_snapshots(empty)


def test_draw_snapshots_from_a_saved_run(plt, rulesets_dir, tmp_path):
    pytest.importorskip("graph_search_rs")
    from graph_search.compiled import load_and_compile
    from graph_search.sampler import sample, save_run, temper
    from graph_search.viz.draw import draw_snapshots

    compiled, _ = load_and_compile(rulesets_dir / "path-ball-r2.json")
    run = sample(compiled, 8, 4_000, seed=1, snapshot_every=500)
    folder = save_run(run, tmp_path / "run")
    from_folder = draw_snapshots(folder, pick=3)
    from_run = draw_snapshots(run, pick=3)
    assert [a.get_title() for a in from_folder.axes] == [a.get_title() for a in from_run.axes]
    tempered = temper(compiled, 8, 2_000, betas=(1.0, 2.0), seed=1, snapshot_every=500)
    fig = draw_snapshots(tempered, pick=None, distinct=False)
    assert len([ax for ax in fig.axes if ax.has_data()]) == len(tempered.combined().snapshots)


# --- Array graphs -------------------------------------------------------------------


def test_class_codes_and_node_classes_of_an_array_graph():
    from graph_search.array_graph import ArrayGraph
    from graph_search.viz.draw import CLASS_NAMES, class_codes, node_classes

    path = nx.path_graph(6)
    arrays = ArrayGraph.from_networkx(path)
    for open_nodes, r in [([0], 3), ([0, 5], 2), ([], 2), ([2], None)]:
        codes = class_codes(arrays, open_nodes, r)
        assert codes.dtype == "int8"
        expected = node_classes(path, open_nodes, r)
        assert [CLASS_NAMES[c] for c in codes] == [expected[v] for v in path]
        assert node_classes(arrays, open_nodes, r) == expected
    with pytest.raises(ValueError, match="not in the graph"):
        class_codes(arrays, [6])


def test_draw_and_render_an_array_graph(plt, tmp_path):
    from matplotlib.collections import LineCollection

    from graph_search.array_graph import ArrayGraph
    from graph_search.viz.draw import draw_graph, render

    arrays = ArrayGraph.from_networkx(nx.cycle_graph(8))
    ax = draw_graph(arrays, open_nodes=[0], r=2, highlight_edges=[(4, 3)], with_labels=True)
    lines = [c for c in ax.collections if isinstance(c, LineCollection)]
    assert [len(c.get_segments()) for c in lines] == [7, 1]
    assert sorted(t.get_text() for t in ax.texts) == sorted(str(i) for i in range(8))
    with pytest.raises(ValueError, match="not edges"):
        draw_graph(arrays, highlight_edges=[(0, 4)])
    with pytest.raises(ValueError, match="not edges"):
        draw_graph(arrays, highlight_edges=[(0, 9)])
    path = render(arrays, tmp_path / "c.png", backend="matplotlib", dpi=40)
    assert path.read_bytes()[:4] == b"\x89PNG"


def test_draw_an_array_graph_from_a_file(plt, tmp_path):
    from graph_search.graph_io import load_graph, save_graph
    from graph_search.viz.draw import draw_graph

    save_graph(tmp_path / "g.safetensors", nx.grid_2d_graph(4, 4), open_nodes=[(0, 0)])
    graph_file, _ = load_graph(tmp_path / "g.safetensors")
    ax = draw_graph(graph_file.to_arrays(), open_nodes=graph_file.open_nodes, r=2)
    assert ax.get_aspect() == 1.0
