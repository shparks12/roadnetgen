import numpy as np
import igraph as ig
import shapely
from .helper_funcs import list_of_floats


def get_d_euc(graph: ig.Graph) -> np.ndarray:
    """
    Creates array with the Euclidean distance between every pair of vertices on an igraph.

    Parameters
    ----------
    graph : ig.Graph
        Directed graph with numeric vertex coordinate attributes ``a`` and ``b``.

    Returns
    -------
    np.ndarray
        Array of shape (|V|, |V|). 
        Entry [i, j] is the Euclidean distance between vertices i and j in the same units as vertex coordinates.
        Rows and column order follow igraph vertex indices.
    """

    # Extract a and b coordinates as arrays
    a_coords = np.array(graph.vs['a'])
    b_coords = np.array(graph.vs['b'])

    # Compute pairwise Euclidean distances
    a_diff = a_coords[:, np.newaxis] - a_coords[np.newaxis, :]
    b_diff = b_coords[:, np.newaxis] - b_coords[np.newaxis, :]
    d_euc = np.hypot(a_diff, b_diff)

    return d_euc


def create_graph_tot(delta_a: float | int,
                     delta_b: float | int,
                     *,
                     width_a: float | int | None = None,
                     width_b: float | int | None = None,
                     polygon: shapely.geometry.polygon.Polygon | None = None) -> tuple[ig.Graph, np.ndarray]:

    """
    Creates King's graph G_tot (see paper). Major and minor-axis distances ``delta_a`` and ``delta_b`` must be provided.

    Two construction options are possible:
    1) Input major and minor-axis graph widths ``width_a`` and ``width_b`` to create a rectangular grid.
    2) Input a convex polygon, which will be filled with vertices according to ``delta_a`` and ``delta_b``.

    Parameters
    ----------
    delta_a : float | int
        Major-axis distance between adjacent vertices.

    delta_b : float | int
        Minor-axis distance between adjacent vertices.

    width_a : float | int
        Major-axis width of rectangular graph.

    width_b : float | int
        Minor-axis width of rectangular graph.

    polygon : shapely.geometry.polygon.Polygon
        Convex polygon denoting graph boundaries.

    Returns
    -------
    ig.graph
        King's graph G_tot with all major-axis, minor-axis, and diagonal nearest-neighbor arcs.

    np.ndarray
        Array giving Euclidean distance between every pair of vertices.
        Rows and column order follow igraph vertex indices.
    """

    # Confirm step size validity
    if delta_a <= 0 or delta_b <= 0:
        raise ValueError('delta_a and delta_b must be positive.')

    # Check whether graph should be a rectangle or a different convex polygon according to input parameters
    if polygon is None:
        if width_a is None or width_b is None:
            raise ValueError('Provide both width_a and width_b, or provide polygon.')
        if width_a <= 0 or width_b <= 0:
            raise ValueError('width_a and width_b must be positive.')
        graph_type = 'rectangle'
    else:
        if width_a is not None or width_b is not None:
            raise ValueError('Desired graph dimensions are ambiguous. Provide polygon or rectangular widths, not both.')
        graph_type = 'polygon'

    graph_tot = ig.Graph(directed=True)

    # If input type is rectangle
    if graph_type == 'rectangle':
        coordinates = [(a, b) for a in list_of_floats(0, width_a, delta_a)
                       for b in list_of_floats(0, width_b, delta_b)]

        # Add vertices and their coordinates to graph
        graph_tot.add_vertices(len(coordinates))
        graph_tot.vs['a'] = [coord[0] for coord in coordinates]
        graph_tot.vs['b'] = [coord[1] for coord in coordinates]

    # If input type is polygon
    elif graph_type == 'polygon':

        # Check that the polygon is valid
        if not polygon.is_valid:
            raise ValueError('Input polygon has invalid shape.')

        # Check that polygon has positive area
        if polygon.area == 0:
            raise ValueError('Input polygon has zero area.')

        # Check that polygon is convex, accepting numerical error in area calculations of 0.01 units.
        if not np.round(polygon.convex_hull.area, 2) == np.round(polygon.area, 2):
            raise ValueError('Input polygon is not convex.')

        # Collect a and b bounds of polygon
        # The first vertex will be placed at (a_min, b_min),
        # with vertices spaced at increasing major and minor coordinates
        a_min, b_min, a_max, b_max = polygon.bounds
        coordinates = [(a, b) for a in list_of_floats(a_min, a_max, delta_a)
                       for b in list_of_floats(b_min, b_max, delta_b)
                       if polygon.contains(shapely.Point(a, b))
                       or polygon.exterior.contains(shapely.Point(a, b))]

        # Add vertices and their coordinates to graph
        graph_tot.add_vertices(len(coordinates))
        graph_tot.vs['a'] = [coord[0] for coord in coordinates]
        graph_tot.vs['b'] = [coord[1] for coord in coordinates]

    # Create Euclidean distance array
    d_euc = get_d_euc(graph_tot)

    # Add graph arcs, utilizing the Euclidean distances between each vertex
    diag_dist = np.sqrt(delta_a ** 2 + delta_b ** 2)  # Diagonal distance between nearest neighbor vertices
    tol = min([delta_a, delta_b]) / 10  # Specify a small distance tolerance

    a_coords = np.array(graph_tot.vs['a'])  # Array of a coordinates
    b_coords = np.array(graph_tot.vs['b'])  # Array of b coordinates

    a_diff = np.abs(a_coords[:, None] - a_coords)  # Compute pairwise absolute x differences. Shape (N, N)
    b_diff = np.abs(b_coords[:, None] - b_coords)  # Compute pairwise absolute y differences. Shape (N, N)

    valid_arcs = ((a_diff < delta_a + tol)  # Valid arcs are identified by a, b, and diagonal distances
                  & (b_diff < delta_b + tol)  # Shape (N, N). All values True or False.
                  & (d_euc < diag_dist + tol))
    np.fill_diagonal(valid_arcs, False)  # Mark all arcs that are self-loops as False

    from_vertices, to_vertices = np.where(valid_arcs)  # Collect row and column indices of valid arcs

    # Add all arcs to the graph with corresponding ``length`` attribute
    arcs_with_length = [(from_vertex, to_vertex, d_euc[from_vertex, to_vertex])
                        for from_vertex, to_vertex in zip(from_vertices, to_vertices)]
    graph_tot.add_edges([(from_vertex, to_vertex) for from_vertex, to_vertex, _ in arcs_with_length])
    graph_tot.es['length'] = [length for _, _, length in arcs_with_length]

    return graph_tot, d_euc


class MSCCellConfigs:
    """
    Represents a minimally strongly connected (MSC) configuration for a four-vertex cell.

    Configurations specify which directed arcs are retained within the cell.

    Parameters
    ----------
    name : str
        Configuration name.
    arc_inclusion_list : list[bool]
        Twelve flags indicating whether each arc is included, ordered as:
        SW → SE, SE → NE, NE → NW, NW → SW,
        SE → SW, SW → NW, NW → NE, NE → SE,
        SW → NE, NE → SW, SE → NW, NW → SE.

    Attributes
    ----------
    name : str
        Configuration name.
    arc_inclusion_list : list[bool]
        Flags indicating which arcs are included.
    all : list[MSCCellConfigs]
        Class-level registry of instances, in creation order.
    """

    all = []

    def __init__(self, name: str, arc_inclusion_list: list):

        self.name = name
        self.arc_inclusion_list = arc_inclusion_list
        MSCCellConfigs.all.append(self)


def calc_circuity(graph: ig.Graph,
                  d_euc: np.ndarray = None) -> float:
    """
    Calculates the circuity of ``graph`` according to arc attribute ``length``.

    Given a directed, strongly connected igraph in which all arcs have attribute ``length`` and a Euclidean distance array
    that gives the Euclidean distance between all vertices in the igraph (must be same units as 'length'),
    calculates the circuity of the graph.

    Parameters
    ----------
    graph : ig.Graph
        Directed, strongly connected graph in which all arcs have attribute ``length``.

    d_euc : np.array
        (|V|, |V|) array specifying the Euclidean distances between all vertex pairs.

    Returns
    -------
    float
        Circuity of ``graph``.
    """

    # Collect supporting data
    num_v = graph.vcount()
    num_v_pairs = num_v * (num_v-1)

    # Return error if graph is empty
    if num_v < 1:
        raise ValueError("Circuity calculation requires non-empty graph.")

    # Return circuity of 1 if graph has one vertex
    if num_v == 1:
        return 1

    # Return error if graph is not strongly connected
    if not graph.is_connected(mode='strong'):
        raise ValueError("Circuity calculation requires strongly connected graph.")

    # Check that all arcs have ``length`` attribute
    if not all(edge['length'] is not None for edge in graph.es):
        raise ValueError("At least some graph arcs are missing attribute ``length``.")

    # If ``d_euc`` was not provided, calculate it
    if not d_euc:
        d_euc = get_d_euc(graph)

    # Calculate shortest-length path costs according to weight 'length'
    d_route = np.array(graph.distances(weights='length'))

    # Collect the circuity of each vertex pair
    circuities = np.divide(d_route, d_euc, out=np.full(d_route.shape, np.nan, dtype=float), where=(d_euc != 0))

    # Sum values for vertex pairs that are not self-loops to find graph circuity
    circuity = 1 / num_v_pairs * np.nansum(circuities)

    return circuity


def calc_inefficiency(graph: ig.Graph,
                      max_speed: float | int) -> float:
    """
    Calculates the inefficiency of directed, strongly connected igraph ``graph``
    according to arc attributes ``length`` and ``travel_time`` and normalizing maximum speed ``max_speed``.

    Parameters
    ----------
    graph : ig.Graph
        Directed, strongly connected graph in which all arcs have attributes ``length`` and ``travel_time``.

    max_speed : float | int
        Maximum possible speed by which shortest path travel times are normalized, e.g., 30 mph or 50 kph.
        Speed units must be consistent with distance units across CCA and ICA inputs.

    Returns
    -------
    float
        Inefficiency of ``graph``.
    """

    # Collect supporting data
    num_v = graph.vcount()
    num_v_pairs = num_v * (num_v-1)

    # Return error if graph is empty
    if num_v < 1:
        raise ValueError("Inefficiency calculation requires non-empty graph.")

    # Return inefficiency of 1 if graph has one vertex
    if num_v == 1:
        return 1

    # Return error if graph is not strongly connected
    if not graph.is_connected(mode='strong'):
        raise ValueError("Inefficiency calculation requires strongly connected graph.")

    # Check that all arcs have ``length`` and ``travel_time`` attributes
    if (not all(edge['length'] is not None for edge in graph.es)
            or not all(edge['travel_time'] is not None for edge in graph.es)):
        raise ValueError("At least some graph arcs are missing attribute ``length`` or ``travel_time``.")

    # Calculate the paths corresponding to the least-time paths. Output paths as lists of arcs.
    route_shortest_time_path_dict = {}
    for k in range(num_v):
        route_shortest_time_path_dict[k] = graph.get_shortest_paths(v=k, weights='travel_time', output='epath')

    # Collect the associated travel time of each path
    t_route_dict = {
        k: [sum(graph.es[arc]['travel_time'] for arc in route_shortest_time_path_dict[k][l]) for l in
            range(num_v)]
        for k in range(num_v)}

    # Collect the lengths of the shortest time paths
    d_route_dict = {
        k: [sum(graph.es[arc]['length'] for arc in route_shortest_time_path_dict[k][l]) for l in range(num_v)]
        for k in range(num_v)}

    # Collect the travel times of the shortest time paths if all arcs along them are upgraded to the max speed class
    route_min_time_dict = {}
    for k in range(num_v):
        route_min_time_dict[k] = []
        for l in range(num_v):
            route_min_time_dict[k].append(d_route_dict[k][l] / max_speed)

    # Sum the division of route_min_time_dict over route_time_dict for all pairs that are not self-loops
    pairwise_inefficiency = np.sum([t_route_dict[k][l] / route_min_time_dict[k][l]
                                    for k in range(num_v)
                                    for l in range(num_v) if l != k])

    # Divide by the number of vertex pairs
    inefficiency = pairwise_inefficiency / num_v_pairs

    return inefficiency





