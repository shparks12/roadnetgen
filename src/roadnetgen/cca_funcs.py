import numpy as np
import igraph as ig
import random
from collections import defaultdict
from .network_analysis_funcs import *
from .helper_funcs import list_of_floats


def identify_crossing_arcs(graph: ig.Graph, coordinates_to_vertex_id_dict: dict,
                           delta_a: float | int, delta_b: float | int) -> dict:
    """
    Generates a dictionary reporting whether each pair of arcs in ``graph`` cross.
    Pairs of crossing arcs render the graph non-planar.

    Parameters
    ----------
    graph : ig.graph
        Directed graph with numeric vertex coordinate attributes ``a`` and ``b``.

    coordinates_to_vertex_id_dict : dict
        Locates the corresponding igraph vertex id of (a, b) coordinates.

    delta_a : float | int
        Major-axis distance between adjacent vertices in ``graph``.

    delta_b : float | int
        Minor-axis distance between adjacent vertices in ``graph``.

    Returns
    -------
    dict
        Nested dictionary with outer key (i_1, j_1) and inner key (i_2, j_2).
        The value is 1 if the arcs cross and 0, otherwise.
        Outer key - inner key pairs (i_1, j_1), (i_2, j_2) and (i_2, j_2), (i_1, j_1) are both included.
    """

    # Initialize crossing arc dictionary with defaultdict
    crossing_arc_dict = defaultdict(lambda: defaultdict(int))

    # Find minimum and maximum ``a`` and ``b`` vertex coordinates
    a_min, a_max = min(graph.vs['a']), max(graph.vs['a'])
    b_min, b_max = min(graph.vs['b']), max(graph.vs['b'])

    # Precompute unique grid cell boundaries
    a_coords = list_of_floats(a_min, a_max, delta_a)
    b_coords = list_of_floats(b_min, b_max, delta_b)

    # Loop through grid cells
    # For each cell, collect the indices of the vertices that form it, if they exist
    for m in range(len(a_coords)-1):
        for n in range(len(b_coords)-1):

            # Collect ``a`` and ``b`` coordinates of each vertex in the cell
            cell_coords = [
                (a_coords[m], b_coords[n]),  # SW
                (a_coords[m+1], b_coords[n]),  # SE
                (a_coords[m], b_coords[n+1]),  # NW
                (a_coords[m+1], b_coords[n+1])]  # NE

            # Collect the indices of the vertices, if they exist, with these coordinates
            cell_vertex_ids = [coordinates_to_vertex_id_dict.get(coord, None) for coord in cell_coords]

            # If all four vertices exist in the complete graph, update crossing arcs
            # If not all four vertices exist, no arcs in the cell cross
            if None not in cell_vertex_ids:

                # Define diagonal arcs, the indices of each arc being (i, j)
                arc_SW_NE = (cell_vertex_ids[0], cell_vertex_ids[3])
                arc_NE_SW = (cell_vertex_ids[3], cell_vertex_ids[0])
                arc_SE_NW = (cell_vertex_ids[1], cell_vertex_ids[2])
                arc_NW_SE = (cell_vertex_ids[2], cell_vertex_ids[1])

                # Update crossing arcs
                for arc_1 in [arc_SW_NE, arc_NE_SW]:
                    for arc_2 in [arc_SE_NW, arc_NW_SE]:
                        crossing_arc_dict[arc_1][arc_2] = 1
                        crossing_arc_dict[arc_2][arc_1] = 1

    return dict(crossing_arc_dict)


def report_conflicting_arcs(arc: tuple, crossing_arc_dict: dict) -> set[tuple]:
    """
    Returns a set of arcs that cross input ``arc``.
    All arcs are given as (i, j) tuples.

    Parameters
    ----------
    arc : tuple
        Arc in form (i, j) for which crossing arcs will be identified.

    crossing_arc_dict : dict
        Nested dictionary with outer key (i_1, j_1) and inner key (i_2, j_2)
        with value equal to 1 if arcs cross and 0, otherwise.

    Returns
    -------
    set
        Set of arcs in form (i, j) that cross input ``arc``.
    """

    # Determine the locations of conflicting arcs in 'crossing_arc_dict'
    conflicting_arcs = {arc_2 for arc_2, is_conflicting in crossing_arc_dict.get(arc, {}).items()
                        if is_conflicting}

    return conflicting_arcs


def remove_crossing_arcs(graph: ig.Graph, crossing_arc_dict: dict, arcs_to_check: set) -> ig.Graph:
    """
    Remove arcs from input ``graph`` that cross arcs in set ``arcs_to_check``.

    Parameters
    ----------
    graph : ig.graph
        Directed igraph

    crossing_arc_dict : dict
        Nested dictionary with outer key (i_1, j_1) and inner key (i_2, j_2)
        with value equal to 1 if arcs in ``graph`` cross and 0, otherwise.
        Crossing arcs identified in this dictionary may not exist in ``graph.``

    arcs_to_check : set
        Set of (i, j) arc tuples for which crossing arcs in ``graph`` may exist.
        Function assumes that arcs in this set exist in ``graph.``

    Returns
    -------
    ig.graph
        Input ``graph`` with arcs that cross arcs in ``arcs_to_check`` removed
    """

    # Collect set of graph arcs
    graph_arcs = {(e.source, e.target) for e in graph.es}

    # Identify conflicting arcs according to ``crossing_arc_dict``
    conflicting_arcs = set().union(*(report_conflicting_arcs(arc, crossing_arc_dict) for arc in arcs_to_check))

    # Filter out conflicting arcs that do not exist in ``graph``
    conflicting_arcs = conflicting_arcs & graph_arcs

    # Collect igraph IDs of conflicting arcs
    arcs_to_remove = graph.get_eids(conflicting_arcs, error=False)

    # Remove conflicting arcs
    graph.delete_edges(arcs_to_remove)

    return graph


def collect_max_circuity_path(circuities: np.ndarray,
                              d_route: np.ndarray,
                              d_euc: np.ndarray,
                              valid_k_l: np.ndarray,
                              d_euc_max: float | int,
                              d_route_max: float | int,
                              circuity_graph_cur: float | int) -> tuple:
    """
    Returns the k, l vertex pair with maximum current path circuity.

    Parameters
    ----------
    circuities : np.ndarray
        Array providing the current circuity of each vertex pair.

    d_route : float | int
        Array providing the current shortest routing distances between all vertex pairs on ``graph_cur``.

    d_euc : float | int
        Array providing the Euclidean distances between all vertex pairs.

    valid_k_l : np.ndarray
        Boolean array detailing whether each vertex pair is valid, i.e., not de-listed.

    d_euc_max : float | int
        Maximum allowable Euclidean distance between returned set of vertices.

    d_route_max : float | int
        Maximum allowable shortest routing distance between returned set of vertices.

    circuity_graph_cur : float
        Current graph circuity.

    Returns
    -------
    tuple
        k, l vertex pair with highest circuity meeting conditions.
    """

    # Mask paths with routing distances that exceed ``d_route_max``
    valid_route_distance_mask = d_route < d_route_max

    # Mask paths with Euclidean distances that exceed ``d_euc_max``
    valid_euc_distance_mask = d_euc < d_euc_max

    # Mask the diagonal of ``circuities`` as these entries reflect self-loops
    n = circuities.shape[0]
    diagonal_mask = ~np.eye(n, dtype=bool)

    # Combine all masks
    valid_mask = valid_route_distance_mask & valid_euc_distance_mask & diagonal_mask & valid_k_l

    # Apply the mask to circuities to invalidate masked values with -inf
    valid_circuity_values = np.where(valid_mask, circuities, -np.inf)

    # Identify the (k, l) vertex pair with maximum circuity value and return it.
    # If the current graph circuity is less than 1.2, there are likely to be ties in the lowest-circuity path.
    # Python automatically chooses the lowest index k, l pair in these cases, which creates visual graph patterns.
    # We instead randomly select a k, l pair in these instances.
    if circuity_graph_cur > 1.2:
        max_path_circuity_index = np.unravel_index(np.argmax(valid_circuity_values), circuities.shape)
    else:
        max_circuity_val = np.max(valid_circuity_values)
        max_path_circuity_indices = np.argwhere(valid_circuity_values == max_circuity_val)
        max_path_circuity_index = tuple(max_path_circuity_indices[np.random.randint(
            len(max_path_circuity_indices))])

    return max_path_circuity_index


def find_non_dominated_vertex_pairs(k: int, l: int,
                                    vertex_pairs_to_test: list[tuple[int, int]],
                                    d_route_LB: np.ndarray,
                                    d_route: np.ndarray,
                                    path_dist_lower_bound_cutoff: float) -> list[tuple[int, int]]:
    """
    Filters candidate vertex pairs using lower bounds on upgraded path lengths.

    Retains pairs whose calculated lower bound on the resulting shortest-path
    length from ``k`` to ``l`` is strictly below ``path_dist_lower_bound_cutoff``.

    Parameters
    ----------
    k : int
        Origin vertex index.

    l : int
        Destination vertex index.

    vertex_pairs_to_test : list[tuple[int, int]]
        Nonempty list of candidate k', l' vertex pairs defining potential sub-path upgrades.

    d_route_LB : np.ndarray
        Array providing lower bounds on routing distances between all vertex pairs.

    d_route : np.ndarray
        Array providing current shortest routing distances between all vertex pairs.

    path_dist_lower_bound_cutoff : float
        Routing-distance threshold. Candidate pairs with lower bounds equal to or above this value are discarded.

    Returns
    -------
    list[tuple[int, int]]
        Retained candidate vertex pairs, preserving their input order.
        Returns an empty list if no pairs meet the cutoff.
    """

    # Collect all k', l' pairs into two (|k',l'|x1) arrays where row i corresponds to the ith k',l' pair
    k_primes_array, l_primes_array = np.array(vertex_pairs_to_test).T

    # Collect the distance from every k' to every vertex m in the graph (|k',l'| x V)
    k_primes_to_ms_dist_array = d_route_LB[k_primes_array, :]  # (N x V)

    # Collect the distance from every vertex m in the graph to every l' (|k',l'| x V)
    ms_to_l_primes_dist_array = d_route_LB[:, l_primes_array].T

    # Sum the arrays to get the total distance k' -> m -> l' for every k',l' and vertex m (|k',l'| x V)
    k_primes_l_primes_dist_through_ms_array = k_primes_to_ms_dist_array + ms_to_l_primes_dist_array

    # Compare to the direct distance k' -> l' on the current graph
    direct_kprimes_lprimes_dists_array = d_route[k_primes_array, l_primes_array]  # (|k',l'| x 1)
    m_valid_array = np.where(k_primes_l_primes_dist_through_ms_array < direct_kprimes_lprimes_dists_array[:, None],
                             0, np.inf)  # (|k',l'| x V)

    # Collect distances k -> m and m -> l on ``graph_cur`` (|k',l'| x V)
    dist_k_to_ms_array = d_route_LB[k, :]  # (V x 1)
    dist_ms_to_l_array = d_route_LB[:, l].T  # (V x 1)
    dist_k_to_l_array_through_ms_array = dist_k_to_ms_array + dist_ms_to_l_array + m_valid_array  # (|k',l'| x V)

    # For each k',l' pair, find the lowest possible k -> m -> l distance among all vertices m (|k',l'| x l)
    LB_lengths_array = np.min(dist_k_to_l_array_through_ms_array, axis=1)  # (N, 1)

    # Return a list of adjusted k', l' pairs whose lower bound lengths are longer than 'path_dist_lower_bound_cutoff'
    vertex_pairs_to_test_adj = list(zip(map(int, k_primes_array[np.where(
        LB_lengths_array < path_dist_lower_bound_cutoff)[0]]), map(int, l_primes_array[np.where(
        LB_lengths_array < path_dist_lower_bound_cutoff)[0]])))

    return vertex_pairs_to_test_adj


def compute_shortest_sub_paths(vertex_pairs_to_test_adj: list[tuple[int, int]],
                               graph_pos: ig.Graph) -> dict[tuple[int, int], list[int]]:
    """
    Computes a shortest path for each candidate vertex pair on ``graph_pos``.

    Groups vertex pairs by origin such that paths to all destinations associated with an origin
    are requested in a single shortest-path call.

    Parameters
    ----------
    vertex_pairs_to_test_adj : list[tuple[int, int]]
        Candidate k', l' vertex pairs for which shortest paths are required.

    graph_pos : ig.Graph
        Possible graph with arc attribute ``length``, used as the shortest-path weight.
        Vertex indices must correspond to those in ``vertex_pairs_to_test_adj``.

    Returns
    -------
    dict[tuple[int, int], list[int]]
        Dictionary mapping each candidate vertex pair to the ordered list.
    """

    grouped = defaultdict(list)
    for k_prime, l_prime in vertex_pairs_to_test_adj:
        grouped[k_prime].append(l_prime)

    # Compute once per k' vertex and stash into a dictionary
    shortest_subpaths_optimal_dict = {}
    get_paths = graph_pos.get_shortest_paths

    # For every k' and all its associated l' vertices
    for k_prime, l_list in grouped.items():

        # Execute one Dijkstra run for each k_prime with all associated l_primes
        # ``vpaths`` contains a list of vertices on the shortest path for each l' value visited by k'
        vpaths = get_paths(k_prime, to=l_list, weights='length', output='vpath')

        # Store paths for each (k', l') pair in the dictionary
        for l_prime, path in zip(l_list, vpaths):
            shortest_subpaths_optimal_dict[(k_prime, l_prime)] = path

    return shortest_subpaths_optimal_dict


def check_sub_path(k_prime: int, l_prime: int,
                   k: int, l: int,
                   graph_cur: ig.Graph, graph_cur_arcs: set,
                   d_route: np.ndarray, d_euc: np.ndarray,
                   d_route_LB: np.ndarray,
                   tol: float, subpath_optimal_vertices: list):
    """
    Evaluates a sub-path upgrade and its effect on the path circuity from ``k`` to ``l``.

    Checks whether the supplied shortest sub-path from ``k_prime`` to ``l_prime`` improves
    on the current routing distance beyond ``tol``. If so, temporarily adds its missing arcs to ``graph_cur``
    and calculates the resulting shortest-path circuity from ``k`` to ``l``.

    Parameters
    ----------
    k_prime : int
        Origin vertex index of the candidate sub-path.

    l_prime : int
        Destination vertex index of the candidate sub-path.

    k : int
        Origin vertex index of the full path being evaluated.

    l : int
        Destination vertex index of the full path being evaluated.

    graph_cur : ig.Graph
        Current directed graph with arc attribute ``length``.

    graph_cur_arcs : set[tuple[int, int]]
        Set of directed arcs currently present in ``graph_cur`` represented as source-target vertex-index pairs.

    d_route : np.ndarray
        Array providing current shortest routing distances between all vertex pairs on ``graph_cur``.

    d_euc : np.ndarray
        Array providing Euclidean distances between all vertex pairs.

    d_route_LB : np.ndarray
        Array providing lower bounds on routing distances between all vertex pairs.

    tol : float
        Routing-distance improvement tolerance. Sub-paths whose potential
        improvement is no greater than this value are rejected.

    subpath_optimal_vertices : list[int]
        Ordered vertex indices along a shortest path from ``k_prime`` to
        ``l_prime`` on the possible graph, including both endpoints.
        Must contain at least two vertices.

    Returns
    -------
    subpath_optimal_added_arcs : set[tuple[int, int]] or None
        Directed arcs required for the candidate sub-path that are absent
        from ``graph_cur``. Returns ``None`` if the candidate is
        rejected by either improvement check.

    path_upgraded_optimal_circuity : float or None
        Shortest-path circuity from ``k`` to ``l`` after adding the candidate
        arcs. Returns ``None`` if the candidate is rejected.
    """



    """
    Checks a given sub-path from k' to l' to determine if it can be shortened by adding arcs
    from the possible graph to the current graph, and if so,
    what the circuity of the resulting full path from k to l would be.
    """

    # Before computing optimal sub-path, check if conditions are met.
    # I.e., do we need to calculate the optimal sub-path?
    subpath_current_length = d_route[k_prime, l_prime]

    # CASE 3a:The sub-path is already minimal length on the initial possible graph
    if subpath_current_length - d_route_LB[k_prime, l_prime] <= tol:
        return None, None

    # Collect the arcs on the optimal sub-path (already calculated) and its length on the current possible graph
    subpath_optimal_arcs = list(zip(subpath_optimal_vertices, subpath_optimal_vertices[1:]))
    i_indices, j_indices = zip(*subpath_optimal_arcs)
    subpath_optimal_length = np.sum(d_euc[i_indices, j_indices])

    # CASE 3b: Sub-path is already minimal length on the current possible graph
    if subpath_current_length - subpath_optimal_length <= tol:
        return None, None

    # CASE 3c: Sub-path on current graph can be shortened to match the length of the optimal path on the possible graph

    # Determine which arcs in the optimal sub-path would need to be added to the current graph
    subpath_optimal_added_arcs = set(subpath_optimal_arcs) - graph_cur_arcs

    # Determine the circuity of the subsequent shortest path from k to l on a partially upgraded graph
    # Start by adding the arcs required of the optimal sub-path on the possible graph not in the current graph
    i_optimal_added_arcs, j_optimal_added_arcs = zip(*subpath_optimal_added_arcs)  # Separate (i, j) indices
    subpath_optimal_added_arcs_lengths = d_euc[i_optimal_added_arcs, j_optimal_added_arcs]  # Collect lengths
    graph_cur.add_edges(subpath_optimal_added_arcs)  # Add arcs to current graph
    graph_cur.es[-len(subpath_optimal_added_arcs):]['length'] = subpath_optimal_added_arcs_lengths  # Add their lengths

    # Calculate the resulting upgraded optimal path length and its circuity
    path_upgraded_optimal_length = graph_cur.distances(source=k, target=l, weights='length')[0][0]

    # Calculate the circuity of the upgraded optimal path
    path_upgraded_optimal_circuity = path_upgraded_optimal_length / d_euc[k, l]

    # Delete arcs from the current graph that we added to test upgraded optimal path lengths
    graph_cur.delete_edges(graph_cur.es[-len(subpath_optimal_added_arcs):])

    return subpath_optimal_added_arcs, path_upgraded_optimal_circuity


def explore_possible_upgrades(k: int, l: int,
                              graph_cur: ig.Graph,
                              graph_pos: ig.Graph,
                              d_route: np.ndarray,
                              d_euc: np.ndarray,
                              d_route_LB: np.ndarray,
                              delta_a: float | int, delta_b: float | int,
                              circuity_desired: float | int):
    """
    Identifies candidate arc additions to reduce the circuity from ``k`` to ``l``.

    Candidates add missing arcs from shortest paths on ``graph_pos`` between
    vertex pairs on the current shortest path.

    Parameters
    ----------
    k : int
        Origin vertex index.

    l : int
        Destination vertex index.

    graph_cur : ig.Graph
        Current directed graph with arc attribute ``length``.

    graph_pos : ig.Graph
        Directed graph containing the allowable arcs for upgrades, with arc
        attribute ``length``. Vertex indices must correspond to those in ``graph_cur``.

    d_route : np.ndarray
        Array providing current shortest routing distances between all vertex pairs on ``graph_cur``.

    d_euc : np.ndarray
        Array providing Euclidean distances between all vertex pairs on ``graph_cur``.

    d_route_LB : np.ndarray
        Array providing lower bounds on routing distances between all vertex pairs.

    delta_a : float | int
        Major-axis distance between adjacent vertices in input graphs.

    delta_b : float | int
        Minor-axis distance between adjacent vertices in input graphs.

    circuity_desired : float | int
        Target path circuity used to evaluate candidate upgrades.

    Returns
    -------
    dict
        Dictionary keyed by candidate vertex pairs k', l'.
        Each value is a dictionary containing:

            - ``subpath_optimal_added_arcs``: Set of directed arcs, represented
              as vertex-index pairs, to add to ``graph_cur``.
            - ``circuity_path_upgraded_optimal``: Shortest-path circuity from
              ``k`` to ``l`` after adding the candidate arcs.

            For the full-path upgrade returned when the shortest possible path
            has circuity at or above the target, the value also contains
            ``circuity_LB`` and ``circuity_UB``, both set to ``np.nan``.

            Returns an empty dictionary if the current path cannot be improved
            beyond the tolerance or no candidate upgrades are retained.
        """

    # Collect all vertices i and arcs (i, j) on the shortest path from k to l on ``graph_cur``
    path_current_vertices = graph_cur.get_shortest_paths(
        k, to=l, weights='length', output='vpath')[0]

    # Collect the length of the path
    path_current_length = d_route[k, l]

    # Calculate a small tolerance value
    tol = min([delta_a, delta_b]) / 10

    # CASE 1a: The path is already optimal on ``graph_pos``
    if path_current_length - d_route_LB[k, l] <= tol:  # within tolerance
        return {}

    else:
        # CASE 1b: The path is already optimal on ``graph_cur``
        path_possible_length = graph_pos.distances(source=k, target=l, weights='length')[0][0]
        if path_current_length - path_possible_length <= tol:
            return {}

        # CASE 2: The path on ``graph_pos`` has equal to or higher circuity than the desired circuity.
        # At best, we upgrade the full path on ``graph_pos``.
        # Upgrading sub-paths can only result in equal or higher circuity.
        if path_possible_length / d_euc[k, l] >= circuity_desired:
            subpath_optimal_vertices = graph_pos.get_shortest_paths(
                k, to=l, weights='length', output='vpath')[0]
            subpath_optimal_arcs = list(zip(subpath_optimal_vertices, subpath_optimal_vertices[1:]))
            graph_cur_arcs = {(e.source, e.target) for e in graph_cur.es}
            subpath_optimal_added_arcs = set(subpath_optimal_arcs) - graph_cur_arcs
            return {(k, l): {'subpath_optimal_added_arcs': subpath_optimal_added_arcs,
                             'circuity_path_upgraded_optimal': path_possible_length / d_euc[k, l],
                             'circuity_LB': np.nan,
                             'circuity_UB': np.nan}}

        # CASE 3: The path can be shortened to below the desired circuity.
        # Determine if we can attain closer to the desired circuity by adding arcs to the current graph from ``graph_pos``
        # that connect two vertices on the current shortest path.

        # Exclude intermediate vertex pairs separated by degree-0 or degree-1
        vertex_pairs_to_test = [(k_prime, l_prime)
                                for i, k_prime in enumerate(path_current_vertices)
                                for j, l_prime in enumerate(path_current_vertices[i + 2:], start=i+2)]

        # Determine the route distance above which any path from k to l on a partially upgraded graph would be further
        # in circuity from that desired than the path where k' = k and l' = l
        route_dist_of_circuity_desired = circuity_desired * d_euc[k, l]
        path_dist_lower_bound_cutoff = ((route_dist_of_circuity_desired - path_possible_length)
                                        + route_dist_of_circuity_desired)

        # Discard k', l' vertex pairs whose lower bound routing distance would result in a path
        # with circuity further from ``circuity_desired`` than that of the full upgrade from k to l
        vertex_pairs_to_test_adjusted = find_non_dominated_vertex_pairs(
            k, l, vertex_pairs_to_test, d_route_LB,
            d_route, path_dist_lower_bound_cutoff)

        # Collect a set of arcs on ``graph_cur`` given as (i, j) to avoid repeated look-up for each sub-path
        graph_cur_arcs = {(e.source, e.target) for e in graph_cur.es}

        # Precompute the shortest sub-paths as lists of vertices between each k',l' pair
        # on ``graph_pos`` and save to dictionary
        shortest_subpaths_optimal_dict = compute_shortest_sub_paths(vertex_pairs_to_test_adjusted, graph_pos)

        # Process all identified sub-paths to determine which arc upgrades will result in a subsequent
        # shortest path with circuity closest to the desired circuity
        possible_upgrades_dict = {}
        for k_prime_l_prime_pair in vertex_pairs_to_test_adjusted:
            (k_prime, l_prime) = k_prime_l_prime_pair
            subpath_optimal_added_arcs, path_upgraded_optimal_circuity = check_sub_path(
                k_prime, l_prime, k, l, graph_cur, graph_cur_arcs,
                d_route, d_euc, d_route_LB, tol,
                shortest_subpaths_optimal_dict[(k_prime, l_prime)])

            # If function ``check_sub_path`` returned a solution, add it to ``possible_upgrades_dict``
            if subpath_optimal_added_arcs:
                possible_upgrades_dict[(k_prime, l_prime)] = {
                    'subpath_optimal_added_arcs': subpath_optimal_added_arcs,
                    'circuity_path_upgraded_optimal': path_upgraded_optimal_circuity}

        return possible_upgrades_dict


def find_closest_circuity_subpath(possible_upgrades_dict: dict, circuity_desired: float | int):
    """
    Selects the candidate sub-path upgrade with circuity closest to the target.

    Minimizes the absolute difference between candidate path circuity and ``circuity_desired``.
    Ties are resolved by selecting the candidate requiring the fewest added arcs.

    Parameters
    ----------
    possible_upgrades_dict : dict
        Dictionary keyed by candidate vertex pairs ``(k_prime, l_prime)``.
        Each value is a dictionary containing:
            - ``circuity_path_upgraded_optimal``: Shortest-path circuity after
              applying the candidate upgrade.
            - ``subpath_optimal_added_arcs``: Collection of arcs required for
              the upgrade. If absent, the number of added arcs defaults to zero.

    circuity_desired : float
        Target path circuity.

    Returns
    -------
    closest_vertex_pair : tuple[int, int] or None
        Vertex pair identifying the selected candidate upgrade. Returns ``None`` if no entries contain a candidate circuity.

    closest_circuity_value : float or None
        Path circuity associated with the selected candidate upgrade.
        Returns ``None`` if no entries contain a candidate circuity.
        """


    """
    Within two-level nested dictionary 'possible_upgrades_dict', finds the value
    of dictionary key 'circuity_path_upgraded_optimal' among all second-level keys with that name
    closest to 'circuity_desired'.
    If multiple possible sets of upgraded arcs are possible that result in the same optimal circuity value,
    that set with the smallest cardinality is chosen.
    """

    return min(
        ((vertex_pair, sub_dict['circuity_path_upgraded_optimal'],
          len(sub_dict.get('subpath_optimal_added_arcs', set())))
         for vertex_pair, sub_dict in possible_upgrades_dict.items()
         if 'circuity_path_upgraded_optimal' in sub_dict),
        key=lambda x: (abs(x[1] - circuity_desired), x[2]),  # Sort by closest value, then fewest arcs
        default=(None, None)  # Handle case where no valid entries exist
    )[:2]  # Returns (closest_vertex_pair, closest_circuity_value)


def collect_graph_from_last_iterations(graph_cur: ig.Graph,
                                       added_arcs: set,
                                       circuity_each_iter: list,
                                       circuity_desired: float | int):
    """
    Selects the graph from the final and penultimate iterations closest to the target circuity.

    Parameters
    ----------
    graph_cur : ig.Graph
        Current directed graph representing the final iteration.

    added_arcs : set[tuple[int, int]]
        Directed arcs added during the final iteration, represented as source-target vertex-index pairs.

    circuity_each_iter : list[float]
        Graph circuities recorded across iterations.

    circuity_desired : float
        Target graph circuity.

    Returns
    -------
    graph_c : ig.Graph
        Copy of the selected graph.

    final_circuity : float
        Recorded circuity of the selected graph.

    final_circuity_diff : float
        Absolute difference between the selected graph's recorded circuity
        and ``circuity_desired``.
    """

    diff_circuity = [abs(circuity_each_iter[-2] - circuity_desired),  # penultimate iteration
                     abs(circuity_desired - circuity_each_iter[-1])]  # final iteration

    # If the circuity of the penultimate iteration was closer in value to ``circuity_desired'',
    # remove the arcs added at the final iteration
    if diff_circuity[0] < diff_circuity[1]:
        arc_ids_to_delete = [graph_cur.get_eid(i, j) for i, j in added_arcs]
        graph_cur.delete_edges(arc_ids_to_delete)
        final_circuity = circuity_each_iter[-2]

    # Otherwise the final iteration has closer circuity.
    else:
        final_circuity = circuity_each_iter[-1]

    # Set the circuity-controlled graph as the determined final version of ``graph_cur``
    graph_c = graph_cur.copy()

    return graph_c, final_circuity, np.min(diff_circuity)


def cca_1(graph_tot: ig.Graph,
          d_euc: np.ndarray,
          coordinates_to_vertex_id_dict: dict,
          delta_a: float | int, delta_b: float | int) -> ig.Graph:
    """
    Executes the CCA-1, returning a sub-graph of ``graph_tot`` that is planar and minimally strongly-connected (MSC).

    Parameters
    ----------
    graph_tot : float | int
        Complete King's graph representation G_tot.

    d_euc : float | int
        Array providing the Euclidean distances between all vertex pairs.

    coordinates_to_vertex_id_dict : dict
        Locates the corresponding igraph vertex id given (a, b) coordinates.

    delta_a : float | int
        Major-axis distance between adjacent vertices in ``graph_tot``.

    delta_b : float | int
        Minor-axis distance between adjacent vertices in ``graph_tot``.

    Returns
    -------
    ig.graph
        MSC sub-graph of G_tot.
    """

    graph_msc = graph_tot.copy()

    # Define MSC cell configurations, where arcs are given in order specified in class ``MSCCellConfigs``
    # This is not an exhaustive list of all possible configurations
    MSCCellConfigs('loop1',
                   [True, True, True, True,
                    False, False, False, False,
                    False, False, False, False])
    MSCCellConfigs('loop2',
                   [False, False, False, False,
                    True, True, True, True,
                    False, False, False, False])
    MSCCellConfigs('triangle1',
                   [False, True, False, False,
                    False, True, True, True,
                    False, True, False, False])
    MSCCellConfigs('triangle2',
                   [True, False, True, True,
                    True, False, False, False,
                    True, False, False, False])
    MSCCellConfigs('triangle3',
                   [False, True, True, True,
                    False, True, False, False,
                    False, False, False, True])
    MSCCellConfigs('triangle4',
                   [True, False, False, False,
                    True, False, True, True,
                    False, False, True, False])
    MSCCellConfigs('c1',
                   [True, False, True, True,
                    True, True, True, False,
                    False, False, False, False])
    MSCCellConfigs('c2',
                   [True, True, True, False,
                    True, False, True, True,
                    False, False, False, False])

    # Find minimum and maximum a and b vertex coordinates among ``graph_tot`` vertices
    a_min, a_max = min(graph_tot.vs['a']), max(graph_tot.vs['a'])
    b_min, b_max = min(graph_tot.vs['b']), max(graph_tot.vs['b'])

    # Precompute unique grid cell vertices
    a_coords = list_of_floats(a_min, a_max, delta_a)
    b_coords = list_of_floats(b_min, b_max, delta_b)

    # Loop through grid cells vertices
    # For each cell, collect the indices of the vertices that form it, if they exist
    for m in range(len(a_coords)-1):
        for n in range(len(b_coords)-1):

            # Calculate a and b coordinates of each vertex in the cell
            cell_coords = [
                (a_coords[m], b_coords[n]),  # SW
                (a_coords[m+1], b_coords[n]),  # SE
                (a_coords[m], b_coords[n+1]),  # NW
                (a_coords[m+1], b_coords[n+1])]  # NE

            # Collect the indices of the vertices, if they exist, that have these coordinates
            cell_vertex_ids = [coordinates_to_vertex_id_dict.get(coord, None) for coord in cell_coords]

            # Execute Phase 1 of the CCA-1
            if None not in cell_vertex_ids:  # If all four vertices exist in the complete graph

                # Define an ordering of all 12 arcs that exist in a full four-vertex cell
                # The indices of each arc are given as (i, j)
                cell_arcs = [
                    (cell_vertex_ids[0], cell_vertex_ids[1]),  # SW -> SE
                    (cell_vertex_ids[1], cell_vertex_ids[3]),  # SE -> NE
                    (cell_vertex_ids[3], cell_vertex_ids[2]),  # NE -> NW
                    (cell_vertex_ids[2], cell_vertex_ids[0]),  # NW -> SW
                    (cell_vertex_ids[1], cell_vertex_ids[0]),  # SE -> SW
                    (cell_vertex_ids[0], cell_vertex_ids[2]),  # SW -> NW
                    (cell_vertex_ids[2], cell_vertex_ids[3]),  # NW -> NE
                    (cell_vertex_ids[3], cell_vertex_ids[1]),  # NE -> SE
                    (cell_vertex_ids[0], cell_vertex_ids[3]),  # SW -> NE
                    (cell_vertex_ids[3], cell_vertex_ids[0]),  # NE -> SW
                    (cell_vertex_ids[1], cell_vertex_ids[2]),  # SE -> NW
                    (cell_vertex_ids[2], cell_vertex_ids[1])]  # NW -> SE

                # If the cell is vertex-full and falls on a 'black' checkerboard space
                if (m + n) % 2 == 0:

                    # Randomly select an MSC arc configuration for the current cell
                    chosen_cell_config = random.choice(MSCCellConfigs.all)

                    # Determine which arcs to remove based on the chosen MSC cell configuration
                    # Arc IDs are given by (i, j)
                    arcs_to_remove = [cell_arcs[k] for k in range(len(cell_arcs))
                                      if not chosen_cell_config.arc_inclusion_list[k]]

                    # Remove arcs from cell
                    arc_ids_to_remove = [graph_msc.get_eid(i, j, error=False) for i, j in arcs_to_remove]
                    graph_msc.delete_edges([arc for arc in arc_ids_to_remove if arc > -1])

                # If the cell falls on a 'white' checkerboard space, remove diagonal arcs
                else:
                    diagonal_arcs = cell_arcs[8:]
                    diagonal_arcs_ids = [graph_msc.get_eid(i, j, error=False) for i, j in diagonal_arcs]
                    graph_msc.delete_edges([arc for arc in diagonal_arcs_ids if arc > -1])

    # Collect a list of all remaining arcs given by their (i, j) coordinates
    graph_msc_arcs = graph_msc.get_edgelist()

    # Shuffle the list of arcs, so patterns in the choices of removed arcs are avoided
    random.shuffle(graph_msc_arcs)

    # Execute Phase 2 of the CCA-1
    for (i, j) in graph_msc_arcs:
        graph_msc.delete_edges(graph_msc.get_eid(i, j))
        if not graph_msc.is_connected(mode='strong'):
            graph_msc.add_edges([(i, j)])  # Re-add if graph became disconnected
            graph_msc.es[-1]['length'] = d_euc[i, j]  # Re-add its corresponding length attribute

    return graph_msc


# TODO - create an inputs object to store things like width, step-size, desired circuity and inefficiency, and parameters such as d_route_max and d_euc_max

def cca_2(circuity_desired: float | int, graph_msc: ig.Graph, graph_tot: ig.Graph,
          delta_a: float | int, delta_b: float | int,
          d_euc: np.ndarray, coordinates_to_vertex_id_dict: dict,
          d_euc_max: float | int, d_route_max: float | int, verbose: bool = False):
    """
    Executes the CCA-2, which re-adds arcs to ``graph_msc`` from ``graph_tot`` such that
    the circuity of the returned graph approaches ``circuity_desired``.

    Parameters
    ----------
    circuity_desired : float | int
        Target graph circuity.

    graph_msc : ig.Graph
        Starting minimally strongly connected directed graph with arc
        attribute ``length``.

    graph_tot : ig.Graph
        Complete King's graph representation G_tot.

    delta_a : float | int
        Major-axis distance between adjacent vertices in ``graph_tot``.

    delta_b : float | int
        Minor-axis distance between adjacent vertices in ``graph_tot``.

    d_euc : float | int
        Array providing the Euclidean distances between all vertex pairs.

    coordinates_to_vertex_id_dict : dict
        Dictionary locating the corresponding igraph vertex id given (a, b) coordinates.

    d_euc_max : float | int
        Maximum allowable Euclidean distance between returned set of vertices.

    d_route_max : float | int
        Maximum allowable shortest routing distance between returned set of vertices.

    verbose : bool, optional
        Whether to print the iteration number and current graph circuity every 100 iterations. Defaults to ``False``.

    Returns
    -------
    best_graph_c : ig.Graph
        Selected graph formed by adding allowable, noncrossing arcs to ``graph_msc``.

    best_final_circuity : float
        Graph circuity associated with the selected solution.
    """

    # Calculate the number of vertices in ``graph_tot``
    num_v = graph_tot.vcount()

    # Calculate the number of k, l vertex pairs in ``graph_tot``
    num_v_pairs = num_v * (num_v-1)

    # Calculate initial shortest-length path costs on ``graph_msc``
    d_route = np.array(graph_msc.distances(weights='length'))

    # Create array that reports whether a given k, l pair has been delisted from consideration
    # as the highest-circuity path. A pair is delisted if circuity-reduction has already been attempted
    # but did not result in a path of lower circuity.
    valid_k_l = np.ones((num_v, num_v), dtype=bool)

    # Calculate dictionary of crossing arcs on ``graph_tot``
    crossing_arc_dict = identify_crossing_arcs(graph_tot, coordinates_to_vertex_id_dict, delta_a, delta_b)

    # Define initial version of ``graph_pos``, which contains all arcs in ``graph_tot``
    # that do not cross arcs in ``graph_starting``
    graph_pos = remove_crossing_arcs(graph_tot.copy(), crossing_arc_dict,
                                     {(arc.source, arc.target) for arc in graph_msc.es})

    # Calculate lower bound on path distances according to the initial version of ``graph_pos``
    d_route_LB = np.array(graph_pos.distances(weights='length'))

    # Create an array giving the circuity of each vertex pair.
    # All circuity values from vertices to themselves (i.e., with Euclidean distance of 0) should be 'np.nan'
    circuities = np.divide(d_route, d_euc, out=np.full(d_route.shape, np.nan, dtype=float), where=(d_euc != 0))
    np.fill_diagonal(circuities, np.nan)

    # Initialize iteration number
    iter_num = 1

    # Calculate the initial circuity of the graph, skipping values from vertices to themselves
    circuity_graph_cur = 1 / num_v_pairs * np.nansum(circuities)

    # Create list to track the graph circuity at each iteration
    circuity_each_iter = [circuity_graph_cur]

    # Current graph begins as ``graph_msc``
    graph_cur = graph_msc.copy()

    # Define how many times the final few iterations should be run and from which the best graph will be selected
    num_final_iterations_repeats = 20

    # Save a preliminary copy of all graphs, arrays, and other values that evolve during the CCA-2
    # as the first milestone. Other milestones may be saved as the heuristic progresses.
    graph_cur_milestone = graph_cur.copy()
    graph_pos_milestone = graph_pos.copy()
    d_route_milestone = d_route.copy()
    circuity_graph_cur_milestone = circuity_graph_cur
    circuity_each_iter_milestone = circuity_each_iter
    iter_num_rerun = iter_num

    # While the circuity of ``graph_cur`` is larger than ``ciruity_desired`` and there exist possible arcs to add
    while circuity_graph_cur > circuity_desired and graph_cur.ecount() < graph_pos.ecount():

        # Create Boolean to track whether a valid, k, l pair to reduce the circuity of has been found this iteration
        valid_k_l_found_this_iter = False

        # Repeat until a valid k, l pair has been identified
        while not valid_k_l_found_this_iter:

            # If the current iteration is divisible by the graph vertex set size
            if iter_num % num_v == 0:

                # Recalculate ``d_route_LB`` according to ``graph_pos``
                d_route_LB = np.array(graph_pos.distances(weights='length'))

                # Collect the vertices k and l that form the highest-circuity path,
                # relaxing the maximum routing distance constraint
                k, l = collect_max_circuity_path(circuities, d_route, d_euc, valid_k_l,
                                                 d_euc_max, np.inf, circuity_graph_cur)

            else:
                # Collect the vertices k and l that form the highest-circuity path.
                k, l = collect_max_circuity_path(circuities, d_route, d_euc, valid_k_l,
                                                 d_euc_max, d_route_max, circuity_graph_cur)

            # Create a dictionary of optimal sub-paths on possible graph connecting two vertices k' to l'
            # that appear on path_current_vertices
            possible_upgrades_dict = explore_possible_upgrades(
                k, l, graph_cur, graph_pos, d_route, d_euc, d_route_LB,
                delta_a, delta_b, circuity_desired)

            # If no path with lower circuity can be identified, delist the k, l pair
            if not possible_upgrades_dict:
                valid_k_l[k, l] = False

            # If the k, l pair is valid
            else:
                valid_k_l_found_this_iter = True

        # Find the partial upgrade that gives the new shortest path with circuity closest to desired circuity
        closest_vertex_pair, closest_circuity_value = find_closest_circuity_subpath(
            possible_upgrades_dict, circuity_desired)

        # Collect added arcs associated with selected k', l' pair
        added_arcs = possible_upgrades_dict[closest_vertex_pair]['subpath_optimal_added_arcs']

        # Add to ``graph_cur`` the upgraded arcs in that path
        i_added_arcs, j_added_arcs = zip(*added_arcs)  # Separate (i, j) indices
        added_arcs_lengths = d_euc[i_added_arcs, j_added_arcs]  # Collect lengths
        graph_cur.add_edges(added_arcs)  # Add arcs to current graph
        graph_cur.es[-len(added_arcs):]['length'] = added_arcs_lengths  # Add their lengths

        # Update ``graph_pos`` to remove any arcs that are now infeasible because they would cross with arcs
        # just added to ``graph_cur``
        graph_pos = remove_crossing_arcs(graph_pos, crossing_arc_dict, added_arcs)

        # Calculate updated shortest path lengths and new graph circuity
        # by iteratively updating routing distance array after adding each arc in ``added_arcs``
        # Each arc must be introduced one-by-one for updates to be correct
        for i, j in added_arcs:

            # Collect ``d_route`` rows and columns that correspond to i and j, respectively
            d_route_column_i = d_route[:, i][:, np.newaxis]  # (|V| x 1)
            d_route_column_j = d_route[j, :]  # (1 x |V|)

            # Calculate routing distance for each vertex pair if (i, j) is traveled
            d_route_forced = d_route_column_i + d_euc[i, j] + d_route_column_j  # (|V| x |V|)

            # Updated routing distances will either be current shortest path distance
            # or path distances if (i, j) is traveled
            np.minimum(d_route, d_route_forced, out=d_route)

        # Recollect the circuity of each vertex pair, avoiding self-loops
        circuities = np.divide(d_route, d_euc, out=np.full(d_route.shape, np.nan, dtype=float), where=(d_euc != 0))
        np.fill_diagonal(circuities, np.nan)

        # Calculate the circuity of the full graph, skipping values from vertices to themselves,
        # i.e., where 'circuities' is 'np.nan'
        circuity_graph_cur = 1 / num_v_pairs * np.nansum(circuities)
        circuity_each_iter.append(circuity_graph_cur)

        # If the iteration number is divisible by 10 with a circuity gap of 0.1 or less,
        # resave all data required to restart the heuristic from that iteration.
        if iter_num % 10 == 0 and 0 < circuity_graph_cur - circuity_desired < 0.1:
            graph_cur_milestone = graph_cur.copy()
            graph_pos_milestone = graph_pos.copy()
            d_route_milestone = d_route.copy()
            circuity_graph_cur_milestone = circuity_graph_cur
            circuity_each_iter_milestone = circuity_each_iter
            iter_num_rerun = iter_num

        # Print iteration number if ``verbose``
        if iter_num % 100 == 0 and verbose:
            print(f'Iteration {iter_num}. Current graph circuity: {circuity_graph_cur}')

        # Increment the iteration number
        iter_num += 1

    # Now that the desired circuity has been surpassed, determine which is closer to the desired circuity:
    # the circuity at the final or the penultimate iteration
    if iter_num > 1:  # We can only distinguish between two graphs if two or more iterations have been completed
        best_graph_c, best_final_circuity, best_final_circuity_diff = collect_graph_from_last_iterations(
            graph_cur, added_arcs, circuity_each_iter, circuity_desired)
    else:  # Otherwise, we select the only graph from which we can choose
        best_graph_c = graph_cur.copy()
        best_final_circuity = circuity_each_iter[-1]
        best_final_circuity_diff = np.abs(best_final_circuity - circuity_desired)

    # We now have a graph solution that is the best found so far. Repeat the heuristic from the last-saved milestone
    # iteration ``num_final_iterations_repeats``-1 times, each time saving the solution if it's closer
    # in circuity to ``circuity_desired`` than ``best_final_circuity``.
    for num_repeat in range(num_final_iterations_repeats-1):

        # Create copies of all variables at the milestone iteration
        graph_cur_rerun = graph_cur_milestone.copy()
        graph_pos_rerun = graph_pos_milestone.copy()
        d_route_rerun = d_route_milestone.copy()
        circuity_graph_cur_rerun = circuity_graph_cur_milestone
        circuity_each_iter_rerun = circuity_each_iter_milestone

        # While the circuity of the rerun graph is larger than ``circuity_desired`` and there exist possible arcs to add
        while (circuity_graph_cur_rerun > circuity_desired
               and graph_cur_rerun.ecount() < graph_pos_rerun.ecount()):

            # Randomly select an arc pair from ``graph_pos_rerun`` to add to ``graph_cur_rerun``
            added_arcs = {random.choice(list(set((e.source, e.target) for e in graph_pos_rerun.es)
                                             - set((e.source, e.target) for e in graph_cur_rerun.es)))}

            # Upgrade ``graph_cur_rerun`` with the upgraded arc pair
            i_added_arcs, j_added_arcs = zip(*added_arcs)
            added_arcs_lengths = d_euc[i_added_arcs, j_added_arcs]
            graph_cur_rerun.add_edges(added_arcs)
            graph_cur_rerun.es[-len(added_arcs):]['length'] = added_arcs_lengths

            # Update ``graph_pos_rerun`` to remove any arcs that are now infeasible because they would cross with arcs
            # just added to ``graph_cur_rerun``
            graph_pos_rerun = remove_crossing_arcs(graph_pos_rerun, crossing_arc_dict, added_arcs)

            # Calculate updated shortest path lengths and new graph circuity (same way as all other iterations)
            for i, j in added_arcs:
                arc_dist = d_euc[i, j]
                d_route_column_i = d_route_rerun[:, i][:, np.newaxis]
                d_route_column_j = d_route_rerun[j, :]
                forced_update_distance = d_route_column_i + arc_dist + d_route_column_j
                np.minimum(d_route_rerun, forced_update_distance, out=d_route_rerun)

            # Recollect the circuity of each vertex pair
            circuities_rerun = np.divide(d_route_rerun, d_euc, out=np.full(d_route_rerun.shape, np.nan, dtype=float), where=(d_euc != 0))

            np.fill_diagonal(circuities_rerun, np.nan)

            # Calculate the circuity of the full graph
            circuity_graph_cur_rerun = 1 / num_v_pairs * np.nansum(circuities_rerun)
            circuity_each_iter_rerun.append(circuity_graph_cur_rerun)

        # Determine which is closer to the desired circuity:
        # the circuity at the final or the penultimate iteration of this rerun
        if iter_num_rerun > 1:  # We can only distinguish between two graphs if two or more iterations have been completed
            graph_c_rerun, final_circuity_rerun, final_circuity_diff_rerun = collect_graph_from_last_iterations(
                graph_cur_rerun, added_arcs, circuity_each_iter_rerun, circuity_desired)
        else:  # Otherwise, we select the only graph from which we can choose
            graph_c_rerun = graph_cur_rerun.copy()
            final_circuity_rerun = circuity_each_iter[-1]
            final_circuity_diff_rerun = np.abs(final_circuity_rerun - circuity_desired)

        # If this rerun resulted in a circuity value closer to that desired than any previous run,
        # save the circuity-controlled graph as the 'best' version
        if final_circuity_diff_rerun < best_final_circuity_diff:
            best_graph_c = graph_c_rerun.copy()
            best_final_circuity = final_circuity_rerun
            best_final_circuity_diff = final_circuity_diff_rerun
            # print(f'New best circuity: {best_final_circuity}')

    return best_graph_c, best_final_circuity


def cca(circuity_desired: float | int, graph_tot: ig.Graph, delta_a: float | int, delta_b: float | int,
        d_euc_max: float | int, d_route_max: float | int, verbose: bool = False):
    """
    Executes the Circuity-Control Algorithm (CCA) to find a strongly-connected sub-graph of ``graph_tot``
    with circuity approaching ``circuity_desired``.

    Parameters
    ----------
    circuity_desired : float | int
        Target graph circuity.

    graph_tot : ig.Graph
        Complete King's graph representation G_tot.

    delta_a : float | int
        Major-axis distance between adjacent vertices in ``graph_tot``.

    delta_b : float | int
        Minor-axis distance between adjacent vertices in ``graph_tot``.

    d_euc_max : float | int
        Maximum allowable Euclidean distance between returned set of vertices.

    d_route_max : float | int
        Maximum allowable shortest routing distance between returned set of vertices.

    verbose : bool, optional
        Whether to print the iteration number and current graph circuity every 100 iterations. Defaults to ``False``.

    Returns
    -------
    graph_c : ig.Graph
        Strongly connected sub-graph of ``graph_tot`` with circuity near ``circuity_desired``.

    circuity : float
        Graph circuity associated with ``graph_c``.
    """

    # Create array of Euclidean distances between all vertex pairs
    d_euc = get_d_euc(graph_tot)

    # Create a dictionary of vertex-coordinate-to-igraph-vertex-index mappings
    coordinates_to_vertex_id_dict = {(v['a'], v['b']): v.index for v in graph_tot.vs}

    # Execute the CCA-1 to find a minimally strongly connected (MSC) sub-graph of ``graph_tot``
    graph_msc = cca_1(graph_tot, d_euc, coordinates_to_vertex_id_dict, delta_a, delta_b)

    # If ``graph_msc`` has a small number of vertices, that ``graph_msc`` has circuity less than ``circuity_desired``
    # is more probable than for larger graphs. Calculate the circuity of ``graph_msc``.
    if graph_tot.vcount() < 50:
        starting_graph_circuity = calc_circuity(graph_msc, d_euc)

        # If the circuity of ``graph_msc`` is lower than ``circuity_desired`` and the graph is small,
        # find a new starting graph. Repeat this process 10 times or until a starting graph
        # with circuity higher than ``circuity_desired`` is found.
        num_attempts_remaining = 10
        while starting_graph_circuity < circuity_desired and num_attempts_remaining > 0:
            graph_msc = cca_1(graph_tot, d_euc, coordinates_to_vertex_id_dict, delta_a, delta_b)
            starting_graph_circuity = calc_circuity(graph_msc, d_euc)
            num_attempts_remaining -= 1

    # Execute the CCA-2, iteratively re-adding arcs from ``graph_tot``
    # such that the circuity of the returned appproaches ``circuity_desired``
    graph_c, circuity = cca_2(circuity_desired, graph_msc, graph_tot,
                              delta_a, delta_b, d_euc, coordinates_to_vertex_id_dict,
                              d_euc_max, d_route_max, verbose)

    if verbose:
        print(f'CCA completed. Final graph circuity: {circuity}')

    return graph_c, circuity
