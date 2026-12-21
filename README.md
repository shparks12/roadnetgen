# roadnetgen

Generate synthetic road networks with controlled circuity and travel-time inefficiency.

`roadnetgen` implements the Circuity-Control Algorithm (CCA) and Inefficiency-Control Algorithm (ICA) described in **[Roads Before Routes: Algorithmic Design of Networks with Target Travel Impedance](PAPER_URL)** (*Transportation Science*).

> **Paper link:** Replace `PAPER_URL` with the article URL or DOI when available.

The package provides stylized, directed road networks for routing experiments, scenario analysis, and studying how network structure affects transportation outcomes. Networks are constructed on a regular grid within rectangular or convex-polygon boundaries. CCA selects a planar, strongly connected set of arcs; ICA assigns roadway speed classes to approach a target inefficiency.

## What the package controls

- **Circuity:** shortest routing distance divided by straight-line distance, averaged over all ordered pairs of distinct vertices. A value of 1 represents direct travel.

![circuity_visualization.png](Graphics/circuity_visualization.png)
  
- **Inefficiency:** travel time along a least-time path divided by the time needed to traverse that same path at the maximum available roadway-class speed, averaged over all ordered pairs of distinct vertices. A value of 1 means travel at the maximum available speed along each least-time path.

![inefficiency_visualization.png](Graphics/inefficiency_visualization.png)

These are separate controls: CCA changes network connectivity, while ICA changes arc speeds without changing the resulting topology. The algorithms are heuristics, so requested targets are approximate rather than guaranteed.

## Installation

Install the current GitHub version in a virtual environment:

```bash
python -m pip install "git+https://github.com/shparks12/roadnetgen.git@main"
```

Git must be installed for this command. The code uses Python 3.10+ syntax and depends on NumPy, python-igraph (imported as `igraph`), Shapely, and Matplotlib.

For local development:

```bash
git clone https://github.com/shparks12/roadnetgen.git
cd roadnetgen
python -m pip install -e .
```

The editable installation uses the local source files, so changes are available on the next run without reinstalling. Restart a running Python console to clear previously imported code.

## Quick start

Generate a 10-by-10 grid of vertices with 0.1-mile spacing, then assign roadway classes with speeds in miles per hour:

```python
import matplotlib.pyplot as plt
import roadnetgen as rng

road_types = [
    rng.RoadType("tertiary", speed=25, plot_color="lightgray", plot_thickness=1),
    rng.RoadType("secondary", speed=35, plot_color="#142C50", plot_thickness=2),
    rng.RoadType("primary", speed=60, plot_color="darkgray", plot_thickness=3),
]

graph, circuity, inefficiency = rng.generate_network(
    circuity_desired=1.5,
    inefficiency_desired=1.3,
    delta_a=0.1,
    delta_b=0.1,
    road_types=road_types,
    width_a=0.9,
    width_b=0.9,
    verbose=True,
)

print(f"Vertices: {graph.vcount()}, arcs: {graph.ecount()}")
print(f"Circuity: {circuity:.4f}")
print(f"Inefficiency: {inefficiency:.4f}")

ax = rng.plot_graph(graph, plot_arrows=False)
ax.set_xlabel("a (miles)")
ax.set_ylabel("b (miles)")
plt.show()
```

`generate_network` returns three values: an `igraph.Graph`, its reported circuity, and its reported inefficiency. Both endpoints are included when a grid step lands exactly on the requested boundary: a width of 0.9 with spacing 0.1 gives 10 vertices per axis; a width of 1.0 gives 11.

## Roadway classes and units

Define the available classes as a list of `RoadType` objects. Names and speeds must be unique within a generation run; speeds and plotting line widths must be positive and finite. ICA sorts the classes by increasing speed, so the input list need not be sorted. Use at least two classes when requesting inefficiency greater than 1.

Keep coordinate distances and speeds consistent:

| Coordinate and arc-length units | Speed units | Resulting travel-time units |
| --- | --- | --- |
| Miles | Miles per hour | Hours |
| Kilometers | Kilometers per hour | Hours |
| Meters | Meters per second | Seconds |

Coordinates are Cartesian. Project longitude/latitude coordinates before using them as planar distances or polygon boundaries.

For the supplied speed classes, the theoretical inefficiency range is from 1 to `max_speed / min_speed`. A target within that range is necessary, but the heuristic may still return a nearby value. Likewise, attainable circuity depends on the grid geometry and boundary.

## Polygon boundaries

Use a valid, positive-area convex Shapely polygon instead of rectangular widths. This example uses the same mile-based units and `road_types` as above:

```python
from shapely.geometry import Polygon

boundary = Polygon([(0, 0), (1, 0), (0.8, 0.6), (0, 0.6)])

graph, circuity, inefficiency = rng.generate_network(
    circuity_desired=1.5,
    inefficiency_desired=1.3,
    delta_a=0.1,
    delta_b=0.1,
    road_types=road_types,
    bounds_polygon=boundary,
    use_polygon=True,
)
```

Grid vertices are retained inside or on the polygon boundary. Start with boundaries and grid spacings that leave enough connected grid vertices for network generation.

## Main options

| Parameter | Purpose | Default |
| --- | --- | --- |
| `circuity_desired` | Target graph circuity | Required |
| `inefficiency_desired` | Target graph inefficiency | Required |
| `delta_a`, `delta_b` | Grid spacing along the two coordinate axes | Required |
| `road_types` | Local list of available roadway speed classes | Required; keyword-only |
| `width_a`, `width_b` | Rectangular boundary widths | Supply for rectangle mode |
| `bounds_polygon`, `use_polygon` | Polygon boundary and switch enabling polygon mode | Polygon mode off |
| `d_euc_max`, `d_route_max` | Distance bounds for CCA candidate path selection | `np.inf` |
| `num_iter_before_tabu` | ICA candidate age before tabu exclusion | 50 |
| `min_number_candidates` | Threshold used when restoring tabu candidates | 50 |
| `sample_size` | Number of ordered vertex pairs sampled for ICA upgrade scoring, capped at the number available | 350 |
| `verbose` | Print intermediate progress messages | `False` |

The CCA distance bounds limit which paths are considered for upgrades; they do not redefine the graph-wide circuity metric. Tight bounds can leave no eligible paths.

## Working with the output

The returned graph stores:

| Location | Attribute | Meaning |
| --- | --- | --- |
| Vertex | `a`, `b` | Cartesian coordinates |
| Arc | `length` | Segment length in coordinate units |
| Arc | `class` | Assigned `RoadType` object |
| Arc | `travel_time` | Segment length divided by the assigned class speed |

Recalculate metrics from the returned graph:

```python
circuity_check = rng.calc_circuity(graph)
inefficiency_check = rng.calc_inefficiency(
    graph, max_speed=max(road.speed for road in road_types)
)
```

Plot on existing axes or save a figure:

```python
fig, ax = plt.subplots(figsize=(12, 6))
rng.plot_graph(graph, ax=ax, plot_arrows=False)
fig.savefig("network.png", dpi=300, bbox_inches="tight")
```

Plotting uses roadway-class colors and line widths. Equal axes scaling preserves the network's spatial proportions. Set `plot_arrows=True` to show directions; larger `arrow_scaling_factor` values produce smaller arrows.

## Scope and performance

- This implementation builds stylized grid-based networks; it does not reconstruct an existing city's street map.
- The manuscript describes additional extensions. Only use an extension when it is explicitly exposed and documented in this package; the examples above use the base CCA/ICA workflow.
- The algorithms use dense vertex-pair arrays, requiring memory proportional to the square of the number of vertices. Start with small networks before increasing the dimensions.
- Generation includes randomized choices. Both Python's `random` module and NumPy's global random state are used. Seed both when comparing runs in the same environment; identical results across environments are not guaranteed.

```python
import random
import numpy as np

random.seed(42)
np.random.seed(42)
# Set seeds before calling generate_network.
```

## Paper and citation

If you use `roadnetgen` in research, please cite:

**Roads Before Routes: Algorithmic Design of Networks with Target Travel Impedance.** *Transportation Science*. **[Paper / DOI link](PAPER_URL)**.

Bibliographic details and a BibTeX entry will be added when the article's publication metadata is available.

## License

See [LICENSE](LICENSE) for licensing terms.

## Questions and issues

Please report bugs and feature requests through [GitHub Issues](https://github.com/shparks12/roadnetgen/issues). Include your Python and dependency versions, input parameters, and a minimal example that reproduces the issue.
