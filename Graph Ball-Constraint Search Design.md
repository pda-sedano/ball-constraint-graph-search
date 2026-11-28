# Graph Ball-Constraint Search: Design

Oct 8, 2026 · @Perrin Alaine-Sedano

## Purpose and scope

The search finds finite graphs in which every node's radius-r neighborhood is one of an allowed list of shapes, then samples them as uniformly as possible.

- Graphs are simple, undirected, unlabelled and connected.
- Rulesets that only an infinite graph can satisfy are kept. For those, the result is a finite patch with a marked boundary.
- No construction order is built in. The target is a declarative ensemble, sampled by a Markov chain.
- Version 1 is a Python front end on a Rust core. Python handles files, reports and drawing, and Rust does all graph work. Further speed-ups still need a stated reason.

## Architecture

Python is the front end and Rust is the core. They meet at one call that compiles a ruleset from r and its edge lists, and every check lives in exactly one of the two.

| Layer | Language | Owns |
| --- | --- | --- |
| Ruleset files | Python | JSON format, reading and writing, the issue report |
| Compiled ruleset | Rust | Every check on the ball graphs, canonical keys, duplicate merging, pruning |
| Search | Rust | Graph state, ball extraction, embedding check, validity checker, sampler |
| Analysis and drawing | Python | Results files, statistics, drawings of ball types and small graphs |
| Test oracle | Python | A slow NetworkX checker for n up to about 10, run only in tests against Rust |

**Boundary rule.** Python checks only what it takes to hand the data to Rust: required keys, value types, and that every edge is a pair of integers from 0 to 2^32 − 1, the range of Rust's node type. Rust checks everything about the graphs themselves.

**One report.** Compiling returns every issue, not just the first, using the same issue codes as Python's `IssueCode`. Python adds them to the load report. A test asserts that the two sets of codes match.

**Packaging.** A Cargo workspace holds a core crate in plain Rust and a thin bindings crate built with PyO3 and maturin. The bindings are their own Python package, built by maturin and imported as `graph_search_rs`, separate from the pure-Python package `graph_search` under `src/graph_search/`. A command-line crate can be added later for long unattended runs.

**Why Rust now.** Per-node work in a recheck was timed in each option: take the radius-2 ball, then fingerprint it. The graph was random 3-regular with 4,000 nodes, and all four gave identical output.

| Implementation | µs per node |
| --- | --- |
| NetworkX (pure Python) | 13.2 |
| igraph (C core) | 16.6 |
| rustworkx (Rust core, called from Python) | 13.7 |
| Plain Rust, flat adjacency arrays | 0.105 |

Libraries with compiled cores do not help, because each call handles about 10 nodes, so crossing into compiled code costs more than the work. Moves in the chain depend on each other, so they cannot be batched.

## Definitions

A node's ball is the induced subgraph on every node within distance r of it, with that node as root.

- **Induced** means absence counts. Two ball nodes that are not adjacent in the type must not be adjacent in the graph.
- **Ball type:** a rooted ball up to root-preserving isomorphism.
- **Ruleset L:** a radius r plus a set of allowed ball types. Allowed means a type may go unused.
- **Open set:** the nodes permitted to have unseen neighbors outside the patch. The search chooses it.

Every node falls into one of three classes, fixed by its distance to the nearest open node.

| Class | Distance to nearest open node | What is known | Constraint |
| --- | --- | --- | --- |
| Open | 0 | May be missing neighbors | Visible ball embeds into some type in L |
| Shadow | 1 to r − 1 | Own edges all present, ball may be incomplete | Visible ball embeds into some type in L |
| Core | r or more | Ball in the patch is the true ball | Ball is isomorphic to a type in L |

A **valid result** is a connected simple graph on n nodes plus an open set of at most m nodes, with every node meeting its class constraint.

With m = 0 every node is core. This is closed mode, and a valid result proves the ruleset is realizable by a finite graph.

## Inputs and outputs

The search takes four inputs and returns a graph with its open set, or a report that none was found.

| Input | Meaning |
| --- | --- |
| r | Ball radius |
| L | Allowed rooted ball types, each of depth exactly r |
| n | Number of nodes |
| m | Cap on open nodes. 0 means closed mode |

Outputs:

- The graph and its open set, or "none found".
- Each node's class, and its type ID or set of compatible types.
- Core fraction: the share of nodes that are core.
- Core depth: the largest distance-to-nearest-open-node, minus r. A deeper core means more trust in the result.
- Across a sweep: the smallest workable m for each n.

**How to use m.** The boundary a ruleset needs depends on its geometry. Lattice-like structure needs a boundary that grows like n^((d−1)/d). Tree-like structure needs a constant fraction of n. So m is a cap to sweep, not a fixed fraction, and how the smallest workable m scales with n is a dimension estimate.

Opening a node only ever relaxes constraints. With spare budget the sampler scatters open flags through the interior as defects. Sampling runs use exactly m flags at the smallest workable m.

## Ruleset file format

A ruleset is a JSON file that stores the ball graphs themselves, with the root always at node 0.

```json
{
  "format": 1,
  "name": "star-only",
  "r": 2,
  "types": [
    {"label": "leaf-view", "edges": [[0,1],[1,2],[1,3]]}
  ]
}
```

Conventions:

- Nodes are integers. The root is node 0.
- Non-edges are implied. Any pair not listed must not be adjacent.
- Labels are optional and only for reading.
- A type's identity is its canonical form, not its label or position. This makes rulesets comparable and lets them be combined by union, intersection and difference.
- Canonical keys are recomputed on load and never saved. They may not be stable across library versions.

Checks on load, each in one place:

- **Python, reading the file:** required keys are present and no others, `format` is 1, values have the right JSON types, and every edge is a pair of integers from 0 to 2^32 − 1.
- **Rust, compiling:** each type has no self-loops or repeated edges, nodes numbered 0 to k − 1 with no gaps, is connected, and has every node within distance r of the root.
- **Rust, compiling:** depth is exactly r. Shallower types get a warning, since they only apply when n equals their size.
- **Rust, compiling:** exact and isomorphic duplicates are merged, with a warning.
- **Rust, compiling:** the sub-ball pruning runs and reports which types it removed and why. Both the list as written and the pruned list are kept.

Three ways to produce a ruleset, all writing this same format:

1. **By hand.** Fine for small cases. A function that draws each type by layer helps confirm the file says what was meant.
2. **From a reference graph.** Collect every ball that occurs, with its count. The counts are saved as metadata for comparing samples against later.
3. **By enumeration, later.** Generate every ball up to a degree bound and remove forbidden ones. A search over rulesets needs this. It is realistic only for small r and small degree.

## Graph file format

Graphs are saved as safetensors files: two raw arrays plus a small metadata map, read and written efficiently from both Rust and Python. There is one format for every graph the project saves, from checker inputs to million-node samples.

| Part | Name | Contents |
| --- | --- | --- |
| Tensor | `edges` | Shape (m, 2), `uint32`. One row per edge, normalized `(min, max)` |
| Tensor | `open` | Shape (k,), `uint32`. The open set, sorted. Empty for closed graphs and reference graphs |
| Metadata | `format` | Format version, `"1"` |
| Metadata | `num_nodes` | Node count. Explicit, since a graph can have isolated nodes |
| Metadata | `metadata` | A JSON string: the ruleset name, the source, and for samples |

As with rulesets, Python checks the format (tensor names, dtypes and shapes, metadata keys, node ids below `num_nodes`) and Rust checks the graph (self-loops, repeated edges, the degree cap). Zero-length arrays are valid, so an empty open set or an edgeless graph needs no special case.

**Why safetensors.** Measured on a graph with 1,000,000 nodes and 1.5 million edges, read and written from Python:

| Format | File size | Write | Read | Peak memory reading |
| --- | --- | --- | --- | --- |
| JSON | 23.7 MB | 1.7 s | 3.6 s | 252 MB |
| NumPy `.npz`, uncompressed | 12.0 MB | 0.01 s | 0.01 s | 13 MB |
| safetensors | 12.0 MB | 0.004 s | 0.003 s | 12 MB |

The file is an 8-byte length, a JSON header giving each array's dtype, shape and byte offsets, then the raw little-endian bytes. The reference implementation is the Rust `safetensors` crate (Apache-2.0, depends only on serde), and the Python package loads straight into NumPy. Rust read the same million-node file in 21 ms, and files round-trip between the two languages.

Alternatives ruled out:

- **JSON:** about 300 times slower to read and 20 times the memory, since every integer becomes a Python object.
- **NumPy `.npz`:** as fast, but defined by NumPy, with Python-literal headers inside a zip archive; Rust support is through community crates.
- **Apache Arrow:** heavy dependencies on both sides, and arrays of different lengths do not fit one table.
- **HDF5:** fits the data well, but the Rust crate needs the C HDF5 library.
- **A second, JSON encoding for small hand-made graphs:** dropped. Writing a graph in Python is just as short and is checked at once, and the checker's hand cases read best as literals beside their assertions.

**Limits.** No built-in compression: about 12 MB per million-node sample, roughly halved by zstd if runs need archiving. Each file is written whole, so samples are one file each; if a run produces thousands, revisit one file per run. Python's `safetensors` package needs NumPy, which becomes a required dependency.

## Pre-checks before searching

These are cheap filters that can prove a ruleset impossible early. Passing all of them does not prove a graph exists.

1. **Visible sub-ball pruning.** Inside a type B, a node at distance d from the root has its radius-(r − d) ball fully contained in B. Some type in L must truncate to that sub-ball. If none does, delete B and repeat until nothing changes. An empty L means the ruleset is unrealizable.
2. **Shallow types.** In a connected graph, a ball of depth less than r is the whole graph. Drop such types unless n equals their size.
3. **Counting, closed mode only.** Let x\_T be the number of nodes of type T. The counts sum to n, the degree sum is even, and adjacencies between types balance in both directions. This makes realizability depend on n.
4. **Size threshold.** Tree-like balls force high girth, so the smallest valid n grows quickly with r.

Worked example for check 1, with r = 2 and the single type root → a → (b, c): node a shows a degree-3 radius-1 ball, but the only type truncates to degree 1. The type is deleted and L is empty.

Worked example for check 3, with r = 1: if the only type is a root with one neighbor, the degree sum equals n, so odd n is impossible.

**Why there is no complete test.** For unrestricted neighborhoods the realization problem is recursively unsolvable, following Bulitko (1973), as stated in [Esselstein and Winkler, Building Graphs from Colored Trees](https://www.combinatorics.org/ojs/index.php/eljc/article/view/v17i1r161). That result is for vertex-colored graphs. For a fixed n the problem is finite, so the search itself is the decider.

## Canonical form for rooted balls

A canonical form turns matching a ball against L into a dictionary lookup. The interface is one function: ball in, type ID out.

The root gives every node a distance label from 0 to r that any isomorphism must preserve. The standard method builds on that:

1. Color each node by its distance from the root.
2. Refine: a node's new color is its old color plus the sorted multiset of its neighbors' colors. Repeat until no class splits.
3. If every node has a unique color, sorting by color gives the canonical order.
4. If ties remain, single out each node of the first tied class in turn, refine again and recurse. Keep the branch with the lexicographically smallest edge list.
5. Output the layer sizes plus the sorted edge list under that numbering, as a hashable tuple.

Step 4 is what makes the result exact. Ties come either from real symmetry, where any choice gives the same output, or from structure that refinement cannot distinguish, where the choice matters.

Implementations:

- **Main path: nauty.** densenauty, called from Rust through the nauty-Traces-sys bindings, with one color per distance layer. A hand-written version of steps 1 to 5 was built first and measured 3 to 10 times slower, so it was removed. The key must also include the layer sizes, since a certificate alone does not record which colors were used. Whole graphs (|Aut| and the sampler's graph keys) use nauty's sparse mode instead, whose memory grows with the edges: the dense mode stores an n-by-n matrix, about 125 GB at a million nodes.
- **Cross-check: Python oracle, NetworkX only.** `weisfeiler_lehman_graph_hash` covers steps 1 to 3 without tie-breaking, so non-isomorphic balls can collide. Use it as a bucket key, then confirm with a VF2 isomorphism test that matches nodes on distance.
- **Trees.** For a ball with no cycles, AHU encoding is exact: each node's code is the sorted tuple of its children's codes. Not implemented: nauty handles trees. If very large symmetric balls ever dominate profiling, nauty's Traces is the faster switch.

The two implementations share no code. Agreement on thousands of random balls is the test.

## Embedding check

An open or shadow node passes if its visible ball fits inside some type in L as a rooted induced subgraph, subject to two extra rules. Without those rules the check accepts almost anything.

**Why embedding is the right relation.** Unseen paths can only shorten distances, so every visible node lies in the true ball. The patch is an induced piece of the larger graph, so edges and non-edges among visible nodes are final.

**Notation.** v is the node being checked. u is a visible node, mapped to a node of type T. O is the open set. All distances are measured in the patch, and d(x, O) is the distance from x to the nearest open node.

**Rule 1: distance window.** A shortcut through unseen territory must leave and re-enter through open nodes. The depth of u's image in T must satisfy:

```latex
\min\bigl(d(v,u),\; d(v,O) + 2 + d(u,O)\bigr) \;\le\; \operatorname{depth}_T(\text{image of } u) \;\le\; d(v,u)
```

The root maps to the root, since its window is 0 to 0.

**Rule 2: closed degree.** If u is not open and d(v, u) < r, all of u's neighbors are visible. Its image must have exactly the same degree. If u is open, the image's degree must be at least as large.

A consequence: a shadow node's own degree is final, so it only matches types with that exact root degree.

**Output.** The check returns the set of compatible type IDs. An empty set is a violation. The set's size tells the search which nodes are most constrained.

**How to run it.**

- Both rules are pairwise tests between one visible node and one type node. In Rust they are the node test inside a small backtracking matcher, since balls are tiny. The Python oracle passes the same test to NetworkX's VF2 induced-subgraph matcher as a custom node-match function.
- Prefilter types by root degree and layer sizes before matching.
- No memo for now. Measured, a memo keyed by canonical form cost 2 to 6 µs per check, more than most matches, and only broke even on random-regular rulesets. Revisit if profiling the checker says so.

**Matcher, as measured.** Four designs were timed on cut-test patches from lattices, an open grid and random graphs: the hand-written matcher and the `vf2` crate, each with and without the memo. The hand-written matcher won every time, by 3 to 5 times. Both had exponential worst cases on bushy, tree-like balls, from trying arrangements of interchangeable leaves one by one. The built version therefore:

- searches visible nodes in BFS order and gives twins increasing images. Twins are nodes with the same neighbors and the same rule inputs; openness counts only below depth r, where the degree rule reads it.
- falls back after 10,000 steps to constraint propagation, after LAD and the Glasgow subgraph solver: bitset candidate sets, a neighborhood matching filter, a global all-different check, and shallow nodes decided first.
- also requires each image to have at least u's degree within the ball. That holds by definition, so it only filters.

| Workload | Plain backtracking | With twins |
| --- | --- | --- |
| Random 4-regular, r = 2 | 20.5 µs | 4.8 µs |
| Random 3-regular, r = 3 | 13.9 µs | 6.6 µs |
| Lattices and open grid | 0.4 to 10.6 µs | About the same |

**Known limit.** On a stress ruleset of 988 types from a random graph with degrees up to 11, the median node takes about 3 ms, but rare nodes take seconds. If a real ruleset hits this, the next step is stronger propagation, such as the Glasgow solver's counts of common neighbors at distance 2.

**One checker for all three classes.** For a core node every window collapses to an exact depth and every degree is exact, which forces a full isomorphism. Core checking is the special case, with canonical lookup as its fast path.

**Limits.** The check is necessary, not sufficient, and errs toward accepting.

- Patch nodes at visible distance greater than r might be in the true ball. They are ignored.
- Each node is judged alone, so two neighbors can each pass using choices that disagree.

**Optional later pass: pairwise agreement.** Treat each node's choices as (type, placement) pairs. A choice at u fixes what neighbor w looks like out to radius r − 1. Delete any choice with no agreeing partner at some neighbor, and repeat until stable. This adds no nodes and catches conflicts between pairs only.

The exact fix is not in scope. Requiring all boundary nodes to agree jointly means building the nodes outside the patch, which moves the same question one layer out. A larger patch read from its deep core does the same job.

## Validity checker

The checker takes a graph, an open set, r, the compiled L and m, and returns a report instead of a bare true or false. Every search strategy depends on it, so it is built and tested first.

Steps:

1. **Global checks.** The graph is simple and connected, and the open set has at most m nodes.
2. **Classify nodes.** One multi-source BFS from the open set gives each node's distance to the nearest open node. 0 is open, 1 to r − 1 is shadow, r or more is core. With an empty open set every node is core.
3. **Extract each visible ball.** BFS to depth r, take the induced subgraph, keep the distances.
4. **Core nodes.** Canonical form, then lookup in L. Absent means fail, and so does a type that pruning removed: no graph contains it, so another node must fail as well, but naming this one makes the report sharper.
5. **Open and shadow nodes.** Embedding check. An empty compatible set means fail.
6. **Report.** Verdict, failing nodes with reasons, each node's class and type ID or compatible set, core fraction, core depth.

Design choices:

- **A per-node function at the center.** The full check is that function over all nodes. After an edge change, only nodes within distance r of either endpoint need rechecking, before and after the change. The incremental version reuses the same function on that subset.
- **Full check first.** The incremental check is added later and tested against the full one.
- **Compiled L as its own object,** built once: canonical keys, per-node depth and degree for each type, and truncations for pruning.
- **The failing-node count doubles as the sampler's energy.**

## Sampler

The sampler is a Markov chain with soft constraints. In equilibrium it visits every valid state equally often, and it has no construction order.

**Setup.**

- State: a graph on n nodes plus an open set.
- Energy U: the number of failing nodes, plus (number of components − 1). Valid states are exactly those with U = 0.
- Hard cap: reject any edge addition that pushes a node above the largest root degree in L. Valid graphs never exceed it, so uniformity is unaffected.
- Sampling: the state after every step counts, including steps whose move was rejected, since the chain's time at a state is its weight. Samples kept for analysis are taken at fixed step numbers and kept if U = 0 there; taking the first valid state after each gap would favour valid graphs that are easy to walk into.

**Moves.** With probability 1/2 remove a uniformly random existing edge. Otherwise add a uniformly random non-edge. If the chosen kind has no candidates, the step is a rejection.

This proposal is not symmetric, so acceptance includes a correction. Let E be the current edge count, N = n(n − 1)/2 the number of node pairs, and ΔU the energy change.

```latex
P_{\text{remove}} = \min\!\left(1,\; e^{-\beta\,\Delta U}\,\frac{E}{N - E + 1}\right)
\qquad
P_{\text{add}} = \min\!\left(1,\; e^{-\beta\,\Delta U}\,\frac{N - E}{E + 1}\right)
```

In open mode, a third move swaps the flags of one random open node and one random non-open node. That move is symmetric and needs no correction.

**Why it is uniform.** The chain settles into a distribution where each state has weight e^(−βU). Every valid state has U = 0, so all valid states have equal weight at any β.

**Why there is no temporal bias.** Moves land at random places. The equilibrium distribution does not depend on the starting graph or the order of moves.

**Free choice.** Any energy that is zero exactly on valid states gives the same uniform result. The energy can be tuned for speed without affecting correctness.

**Counting convention.** The chain is uniform over numbered graphs. An unlabelled graph with symmetry group size |Aut| has n!/|Aut| numberings, so the chain weights it by 1/|Aut|.

- Primary statistic (built, the default): each unlabelled graph counted once, since the numbering is arbitrary. Every sample is weighted by its |Aut|: `Run.shares`, `Run.average` and `compare_with_baseline` take `count="unlabelled"` by default.
- Comparison statistic: the chain's native weighting, `count="numbered"`. It is the tighter test of the chain, since it needs no weights.
- Store |Aut| with every sample, from nauty's sparse mode on the whole graph. With open sets, count only symmetries that preserve which nodes are open.
- Reweighting is exact but costs noise when |Aut| varies: rare, very symmetric graphs carry large weights. `Run.effective_samples` reports how many equally weighted snapshots the weighted ones are worth. On the cubic graphs at n = 8, where |Aut| runs from 4 to 48, the worst of 10 seeds was 0.060 total variation counted once against 0.038 numbered. At large n nearly every graph has |Aut| = 1 and the two counts agree. If the noise ever matters, the alternative is to build |Aut| into the chain's target, at the cost of a nauty call per proposal.

**Caveats.**

- Uniformity holds only after the chain has equilibrated, which cannot be proven in general. The checks are agreement between independent runs and exhaustive enumeration at small n.
- Steadily raising β finds valid graphs but not uniformly. It answers "does one exist", not statistical questions.

**Version 1 (built).** One chain at a fixed β, the add and remove moves above, and a full recheck after every move. The degree cap is the largest root degree among kept types. The energy is a pluggable trait, so tests can run the chain with energy 0 or arbitrary energies apart from the checker. The chain starts from random edges, about n times the kept types' mean root degree halved, or from a given graph, and a seed reproduces a run exactly. A run returns the time spent on each valid state up to isomorphism, keyed by canonical graph6 and canonical open nodes; snapshots at fixed steps as edge lists and open sets with |Aut|, which Python saves as graph files; and diagnostics: acceptance, time valid and an energy trace. Counting states is on by default up to 32 nodes and refused above: a graph6 key takes about n²/12 bytes, and at large n nearly every valid state is new, so the table would grow with the run while telling nothing. Measured: 7 to 40 µs per step at n = 8 to 24. It reproduces n!/|Aut| on the cubic test ruleset and finds the cube for showcase at n = 8, but at n = 10 it never reached the Petersen graph in a million steps at any β tried. That is the parallel-tempering symptom in the table below.

**Open mode (built).** With m > 0 the open set always has exactly m nodes, starting from a random or given set. A step proposes the flag swap with probability 0.2 (adjustable) and an edge change otherwise; swaps are never drawn in closed mode, so closed runs are unchanged. The energy classifies nodes as open, shadow or core from the open set and checks each with its class's rule. Canonical keys and |Aut| put open nodes in their own nauty cell, so |Aut| counts only symmetries that map open nodes to open nodes. Ground truth is the enumeration with every m-subset of each candidate graph as its open set, with candidate degrees from 1 to the largest kept root degree. The sweep for the smallest workable m at each n is not built yet.

**Parallel tempering (built).** K replicas of the chain run on a strictly increasing ladder of βs, geometric from 0.25 to 4 with 12 rungs by default. Every 50 steps (adjustable), neighbouring rungs propose to trade replicas, accepted with probability min(1, exp((β_k − β_{k+1})(U_k − U_{k+1}))), alternating even and odd pairs. A trade swaps β labels, not graphs, and each rung keeps its own recorder. Replicas step in parallel between trades with seeds derived from the run's seed, so results do not depend on the thread count. Every rung samples exp(−β_k U), so valid states are uniform on every rung and the valid samples of all rungs can be pooled into one run. Diagnostics: per-rung validity and acceptance, the swap rate between each pair of neighbours (near 0 marks a bottleneck that needs more rungs), and how often replicas cross the whole ladder. First results: on cornerless patches at n = 16 with 12 open nodes, where a single chain found nothing, the cold rungs were 67 to 98% valid with thousands of distinct states, with the bottleneck between β ≈ 1.1 and 1.5. On showcase at n = 10, tempering alone still never got below energy 3, so the Petersen graph needs moves that preserve validity (degree-preserving swaps, edge flips) as well; those come next.

**Visualization (built).** The `graph_search.viz` package keeps positions, drawing and export apart. The default layout is general-purpose, since the structure of a new graph is not known in advance: stress majorization (Graphviz's `neato`) up to 3,000 nodes, which matches distance on the page to graph distance, and sfdp above that (graph-tool when installed, else Graphviz). Spectral, Tutte and fewest-crossings layouts are available by name, in 2D or 3D for the general ones. Each component is laid out alone, normalized to median edge length 1 and packed. Drawings color nodes by the checker's classes (open hollow, shadow and core apart when r is given), render with matplotlib or, for big 2D graphs, graph-tool, and include grids of a run's snapshots with repeats dropped. Exports write GEXF (with positions and colors, for Gephi), GraphML and CSV (for Cosmograph). Every backend is optional and falls back with a warning. Everything also takes an ArrayGraph, a node count and an edge array (about 16 bytes per edge, against roughly 750 in NetworkX), which is what a loaded graph file now holds: a million-node file goes from disk to layout to image without NetworkX, with components and BFS distances vectorized in numpy. Fitting a graph to a known lattice was left out until it is less ad hoc.

## Tests

Each piece has a test that does not depend on the pieces built after it.

Hand cases for the checker:

- The star example, r = 2, closed mode: node a fails, since its ball is no type. The other three fail too: their balls are the star type, which pruning removes.
- A cycle with L holding only the path ball: valid in closed mode once n ≥ 2r + 2.
- With the same L, a path with both endpoints open: valid at m = 2, invalid at m = 0.

Property tests:

- Renumbering nodes at random never changes a verdict.
- The Rust canonical form and the Python NetworkX hash-plus-VF2 path agree on random balls.
- On core nodes, the embedding check and the canonical lookup agree.
- A ruleset extracted from a reference graph accepts that graph, and survives a save and reload unchanged.
- **Cut test.** Take a known valid closed graph, cut out a random connected piece, and mark every node that lost a neighbor as open. The checker must accept. A rejection means the embedding rules are too strict, the most likely bug in the design.
- On random small graphs and open sets, the Rust checker and the Python oracle checker give the same verdicts.
- Rust's issue codes and Python's `IssueCode` are the same set, and every broken-file fixture produces its code through the full load and compile.
- Once it exists, the incremental check agrees with the full check after every move.

Sampler ground truth:

- At small n, list every valid graph with the enumeration baseline (step 8). NetworkX's graph atlas cross-checks it up to 7 nodes.
- Compare with the time the chain spends on each, matched by canonical graph6. Shares should be proportional to n!/|Aut|. A test ruleset allowing every cubic graph (r = 1) gives distinct shares: at n = 8 its five graphs have |Aut| 48, 16, 16, 12 and 4, and a 300,000-step chain lands within 0.06 total variation.
- Below the checker: on 4 nodes the transition rule satisfies detailed balance exactly for arbitrary energies, with 0, 1 and 2 open nodes, and the real chain matches exp(−βU) under the degree cap with energy 0 and with random energies, in closed and open mode. A replayed open-mode chain checks that every step at U = 0 is counted. Dropping the proposal correction, redrawing capped additions, counting only after accepted moves, keeping a rejected swap, or reversing the swap's energy difference each fails these tests. In open mode, the path ball and the cubic test ruleset on 6 nodes with 2 open nodes match the enumeration within 0.02 total variation, over 4 and 13 classes. Rerun all of them after every later addition to the sampler.

## Build order

Each step is testable before the next one exists, and steps 1 to 3 are already useful on their own.

1. **Ruleset files, Python (built).** JSON loader and saver, format checks only, issue report, round trip. Structural checks move out to step 2.
2. **Workspace and compiled ruleset, Rust (built).** Cargo workspace with core and PyO3 bindings crates, built by maturin. Compiling runs every graph check, returns all issues with Python's codes, and stores layers and degrees.
3. **Canonical form, Rust (built).** nauty's densenauty through the nauty-Traces-sys bindings, colored by distance from the root. Compiling now merges isomorphic duplicates. Python oracle: NetworkX hash-plus-VF2.
4. **Graph and ball extraction, Rust (built).** Flat adjacency rows sized by the largest root degree in L (a reference graph uses its own), with add, remove and has-edge. Visible r-ball of a node with distances, plus "all balls in a reference graph" as a census with counts. Python gets ruleset\_from\_graph for NetworkX graphs and a single-ball extractor; the mutable graph stays in Rust until the sampler.
5. **Pruning, Rust (built).** Visible sub-ball check on L in synchronous rounds, run by every compile. Pruned types stay in the compiled ruleset beside the list of survivors. Each removal is a warning naming the node whose sub-ball had no match and the removed types that used to supply it, and an empty result is reported as unrealizable. Python oracle: the same rule written directly with NetworkX, plus a check that a real graph's balls are never pruned.
6. **Embedding check, Rust (built).** Backtracking over visible nodes in BFS order with twin symmetry breaking, falling back to constraint propagation after a step budget. No memo, by measurement. Matches only the kept types. Python oracle: the same rules as a node-match function for NetworkX's VF2 matcher.
7. **Validity checker, Rust, plus the Python oracle checker (built).** Classification, per-node check, report with failing nodes, energy, core fraction and core depth. The oracle is a slow NetworkX version, used only in tests. Introduces the graph file format, read and written from Python; a Rust writer waits for the command-line crate. The hand cases are literals in the tests, not files.
8. **Enumeration baseline (built).** All valid closed graphs at small n, for ground truth: nauty's geng (connected with -c) lists every graph with degrees between the smallest and largest kept root degree, and Rust checks each from its graph6 output, returning the valid ones with |Aut|. Both levels are cached under `.cache/`: geng's lists by n and degree range, shared by every ruleset, and each ruleset's valid graphs by n, keyed by a hash of its types. Checking costs about 5 µs per graph in a release build; geng itself is faster. Candidates grow quickly with n and the degree range, for example 1.5 million at n = 10 with degrees 3 to 6. The baseline is cross-checked against NetworkX's graph atlas up to 7 nodes.
9. **Sampler, version 1, Rust (built).** One chain with a full recheck, as described under Sampler, in closed mode or with exactly m open nodes. Python's `sampler.sample` runs it and returns the run; `compare_with_baseline` checks its time on each state against step 8 (closed) or `enumeration.open_level` (open); `save_snapshots` writes snapshots as graph files with their open sets and |Aut|, β, seed and the chain step in their metadata. `save_run` keeps a whole run in one folder (`run.json` for the statistics, visit counts and trace, a graph file for the final state, and the snapshot files), and `load_run` reads it back unchanged. |Aut| and graph keys use nauty's sparse mode.
10. **Parallel tempering (built).** Replicas of the chain on a β ladder that trade states, as described under Sampler. `sampler.temper` returns a `TemperedRun` with one run per rung and swap statistics; `combined()` pools the rungs' valid samples into one run.
11. **Visualization and array graphs (built).** The `graph_search.viz` package (layouts, drawings, exports for Gephi and Cosmograph) and `ArrayGraph` for graphs of millions of nodes, as described under Sampler. The Python code also moved into the package `src/graph_search/`.
12. **Review and clean up (planned).** Check the code for consistency and debt before building more: split `sampler.py` (about 1,100 lines covering runs, tempering and saving), check every user of `GraphFile` after its switch to arrays, and clear old lint warnings.
13. **Interestingness metrics, first draft (planned).** Settle what gets measured for each ruleset before building the search, since the metrics decide what the sampler must report, what the harness stores and what generators optimize. Two families, which can both be tracked: physics-like (effective dimension from ball growth, spectral dimension, defect density such as cycles not made of squares, homogeneity) and computational (which n admit valid graphs, the smallest valid graph, periodicity, valid sizes that are sparse or unpredictable as candidates for undecidability). Open question: which family leads. That choice sets the archive's descriptors in step 16.
14. **Composite moves (planned).** Moves that keep a graph valid more often, such as degree-preserving double-edge swaps and edge flips, used together with tempering. Each gets an exact detailed-balance test like the existing moves.
15. **Automatic m sweep (planned).** For each n, find the smallest number of open nodes m at which tempered runs reach valid states with a reasonable fraction of core nodes, not merely valid states. With too many open nodes nothing is core, every node passes the looser embedding check, and validity means little: cornerless patches at n = 16 with 10 open nodes never had a core node. On the r = 3 grid, one core node needs about 25 nodes with up to 12 open.
16. **Search harness with simple generators (planned).** A generator interface that proposes rulesets. Evaluation in stages, cheapest first (compile and prune, enumerate small n when feasible, then sample), stopping at the first failure. Ruleset identity is r plus the sorted canonical keys of the kept types, so isomorphic rulesets count once. A results store (SQLite) that generators and people can read, with a gallery page per ruleset, and budgets and seeds on everything so findings reproduce. Results go into a quality-diversity archive, MAP-Elites style (the best ruleset in each bin of a few descriptors such as dimension and entropy), rather than a ranking by one score, which would reward degenerate rulesets. First generators: random rulesets as a baseline, and census rulesets (the ball census of a seed graph, satisfiable by construction, then perturbed by removing or changing types).
17. **AI agents as generators (planned).** Agents propose rulesets, or better seed graphs and edits to census rulesets, guided by the metrics, the archive and their own judgement. They are compared against the step 16 generators: if they do not beat census plus mutation, that is worth knowing early.
18. **End-to-end search procedure (planned).** Run the whole loop unattended within a budget, and report the archive and the most interesting rulesets for review.

**Roadmap.** Steps 12 to 18 are the plan agreed on 2026-11-28. Exhaustive enumeration of rulesets becomes intractable quickly, so the aim is for AI agents to mine for interesting rulesets using objective metrics together with their own judgement. Metrics come before the search machinery because they decide what everything after them must produce.

After step 4 a ruleset can be extracted from any graph and round-tripped through a file.

## When to add complexity

Each addition waits for an observable symptom.

| Symptom | Add |
| --- | --- |
| The full recheck dominates runtime, expected past n of about 30 | Incremental energy: recheck only nodes within distance r of a changed edge |
| Profiling shows canonical forms dominating the recheck | Cheap fingerprint first: reject on layer sizes and per-layer degrees, canonicalize only on a match |
| Rechecks are still the bottleneck after fingerprints | Incremental neighborhood hashes: reject a node from its level-r hash with no ball extraction |
| Nearly every proposed move is rejected | Degree-preserving edge swaps alongside add and remove |
| Independent runs disagree, or the chain never reaches energy 0 on a ruleset known to be realizable | Parallel tempering: several copies at different β with swaps |
| A ruleset has no closed solutions at reachable sizes | Open nodes: m above 0, the flag-swap move, and the m sweep |
| Open-mode samples keep showing boundaries that cannot be extended | The pairwise agreement pass |
| n beyond roughly 1,000 is needed | Validity-preserving local moves mined from L |

**Fast rejection, in detail.** Most proposed moves produce invalid balls, so most checks should fail before any canonical form is computed. Neither method below changes correctness.

- **Fingerprint.** Compute the layer sizes plus the sorted degree sequence of each layer, and precompute the same for every type in L. A ball whose fingerprint is absent fails immediately.
- **Incremental neighborhood hashes.** Every node keeps hashes for levels 0 to r. Level 0 is a constant. Each higher level hashes the node's own level-below hash with the sorted level-below hashes of its neighbors.
- A node's level-r hash is determined by its ball, so the allowed level-r values are precomputed from L. A node whose hash is not among them is invalid.
- An edge change alters level-k hashes only within distance k of its endpoints, so the hashes are maintained by a small local update per move.
- The hash is a filter, not a full test. It misses edges between two nodes both at distance r, and different balls can share a hash. Nodes that pass still get the exact check.
- Both filters apply to core nodes only. Open and shadow nodes see incomplete balls, so their fingerprints and hashes need not match any type.

## Scaling expectations and known limits

A Python version would reach n of about 50 to 200 for sampling that can be trusted. The Rust core is about 125 times faster per node checked, measured, which should multiply reachable n by roughly 10 to 100, depending on how the spacing between independent samples grows with n. Apart from that measurement these figures are estimates, and the ruleset matters more than the language.

Cost model at max degree 3 and r = 2:

- A ball is about 10 nodes, so one edge change means about 20 rechecks.
- A sweep is one attempted move per edge, about 1.5n moves.
- Tempering multiplies the work by the number of copies, typically 10 to 30.
- The number of sweeps between independent samples is unknown and depends entirely on the ruleset.

| Regime | What limits n | Expected reach |
| --- | --- | --- |
| Loose ruleset: many solutions, easy to move between | Compute | About 1,000 in Python for a few samples. The Rust core measured about 125 times faster per node checked |
| Rigid ruleset: few solutions, far apart | Mixing, which can grow exponentially with n | Possibly a few dozen nodes in any language |
| Unrealizable at this n and m | Nothing to find | Indistinguishable from "too slow" without enumeration at small n |

**Finding the wall.** For each ruleset, measure time to first valid state and the spacing between independent samples at n = 20, 40, 80 and 160. Polynomial growth can be extrapolated. Exponential growth says where to stop.

**How large is useful.** Expanding, tree-like graphs have a diameter near 10 at n = 1,000. Lattice-like graphs have side length n^(1/d): 1,000 nodes is about 30 per side in 2D and under 6 in 4D.

**Reaching millions of nodes.** Raw speed is not the obstacle. Exact energy 0 and tempering both break at that size. Two changes make it feasible for some rulesets:

- Validity-preserving moves: local rewrites that swap one valid configuration for another with identical surroundings, mined from L. The chain never leaves the valid set.
- Tolerating sparse defects: run slightly warm and treat the rare violated node like an open node.

Such moves may not exist or may not connect all valid states, so the fast sampler is validated against this design's sampler at small n.

**Limits that do not go away.**

- Realizability is undecidable in general. The pre-checks and the search give evidence, not proof, unless a closed solution is found.
- A valid patch can be a dead end that extends no further. A deeper core means more trust, never certainty.
- Uniform sampling is guaranteed only in equilibrium, and equilibrium cannot be certified.
