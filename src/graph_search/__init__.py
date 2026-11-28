"""Search over connected graphs satisfying radius-r ball constraints.

Modules:

- ``balltype``, ``ruleset``, ``ruleset_io``: ball types and ruleset files.
- ``compiled``: compiling a ruleset with the Rust core (``graph_search_rs``).
- ``report``: issue codes and load reports.
- ``extract``, ``graph_io``, ``check``, ``embed``: single graphs: ball
  extraction, graph files, the validity checker, the embedding check.
- ``array_graph``: ``ArrayGraph``, a graph as an edge array, with vectorized
  components and distances, for graphs too big for NetworkX.
- ``enumeration``: the exhaustive baseline (needs geng from nauty).
- ``sampler``: the Metropolis-Hastings sampler and parallel tempering.
- ``viz``: layouts, drawings (needs matplotlib) and exports for Gephi or
  Cosmograph.

Import what you need from its module, e.g.
``from graph_search.sampler import temper``. Importing the package itself
loads nothing else.
"""
