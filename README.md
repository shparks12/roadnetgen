# roadnetgen

This package generates synthetic road networks with user-controlled properties for transportation research and development.





The package  implements the Circuity-Control Algorithm (CCA) and Inefficiency-Control Algorithm (ICA) described in **Roads Before Routes: Algorithmic Design of Networks with Target Travel Impedance by Steven Parks, Selene Silvestri, and Matthias Winkenbach** (*Transportation Science*).

The package provides stylized, directed road networks for routing experiments, scenario analysis, and studying how network structure affects transportation outcomes. Networks are constructed on a regular grid within rectangular or convex-polygon boundaries. CCA selects a planar, strongly connected set of arcs; ICA assigns roadway speed classes to approach a target inefficiency.

## Controlled network properties

The package generates networks with user-desired average distance connectivity (circuity) and time connectivity (inefficiency).

- **Circuity:** The ratio of shortest routing distance to straight-line distance between origins and destionations. Values of 1 represent direct, lowest-circuity travel. The package controls the mean circuity among all network vertex pairs.

![circuity_visualization.png](Graphics/circuity_visualization.png)

- **Inefficiency:** The travel time along a least-time path divided by the time needed to traverse that path at maximum speed. Value of 1 represent lowest possible inefficiency. The package controls the mean inefficiency among all network vertex pairs.

![inefficiency_visualization.png](Graphics/inefficiency_visualization.png)

Circuity and inefficiency are defined as mathematically independent. The network generation process is thus divided across two steps. Given a set of intersections (vertices) uniformly distributed across a user-specified envelope, the Circuity-Control Algorithm (CCA) identifies which road segments (arcs) should connect them to approach user-desired circuity. The Inefficiency-Control Algorithm (ICA) determines the free-flow travel speed of each arc from a set of options to approach user-desired inefficiency.

## Installation

Install the current GitHub version in a virtual environment:

```bash
python -m pip install "git+https://github.com/shparks12/roadnetgen.git@main"
```

Git must be installed for this command. The code uses Python 3.10+ syntax and depends on NumPy, igraph, Shapely, and Matplotlib.

For local development:

```bash
git clone https://github.com/shparks12/roadnetgen.git
cd roadnetgen
python -m pip install -e .
```

The editable installation uses the local source files, so changes are available on the next run without reinstalling. Restart a running Python console to clear previously imported code.

## Quick start

The following generates a 10-by-10 grid of vertices with 0.1-mile spacing, with `circuity_desired` = 1.5 and `inefficiency_desired` = 1.3. Additional sample prompts are provided in [examples.py](https://github.com/shparks12/roadnetgen/blob/main/src/roadnetgen/examples.py). 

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
    verbose=True)

print(f"Vertices: {graph.vcount()}, arcs: {graph.ecount()}")
print(f"Circuity: {circuity:.4f}")
print(f"Inefficiency: {inefficiency:.4f}")

ax = rng.plot_graph(graph, plot_arrows=False)
plt.show()
```

`generate_network` returns three values: an `igraph.Graph`, its reported circuity, and its reported inefficiency.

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
| Vertex | `a`, `b` | Major and minor-axis Cartesian coordinates|
| Arc | `length` | Segment length in coordinate units|
| Arc | `class` | Assigned `RoadType` object|
| Arc | `travel_time` | Segment length divided by assigned class speed|

Recalculate metrics from the returned graph:

```python
circuity_check = rng.calc_circuity(graph)
inefficiency_check = rng.calc_inefficiency(
    graph, max_speed=max(road.speed for road in road_types))
```

Plot on existing axes or save a figure:

```python
fig, ax = plt.subplots(figsize=(12, 6))
rng.plot_graph(graph, ax=ax, plot_arrows=False)
fig.savefig("network.png", dpi=300, bbox_inches="tight")
```

Plotting uses roadway-class colors and line widths. Equal axes scaling preserves the network's spatial proportions. Set `plot_arrows=True` to illustrate directions; larger `arrow_scaling_factor` values produce smaller arrows.

## Algorithmic extensions

Stay tuned for the release of algorithmic extensions. These include functionality to generate networks with non-convex boundaries, which improves high-level user-control over network properties.

## Citation

If you use `roadnetgen` in research, please cite the *Transportation Science* paper as follows:

Parks S, Silvestri S, Winkenbach M, 2027. Roads Before Routes: Algorithmic Design of Networks with Target Travel Impedance. *Transportation Science*, URL [DOI TBD].

A BibTex citation will be provided once a DOI is made available. 

## License

See [LICENSE](https://github.com/shparks12/roadnetgen/blob/main/LICENSE) for licensing terms.

## Questions and issues

The publicly available codebase is in early stages. Please report bugs and feature requests through [GitHub Issues](https://github.com/shparks12/roadnetgen/issues). Include your Python and dependency versions, input parameters, and a minimal example reproducing the issue.
