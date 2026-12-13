# For basic functionality
import numpy as np
import itertools
import gc
from collections import OrderedDict, defaultdict
import random

# For network analysis
from .network_analysis_funcs import *
import igraph as ig

# For parallelization
from concurrent.futures import ThreadPoolExecutor


class RoadType:
    """Represents roadway speed classes r in R that synthetic network road segments can assume."""

    def __init__(
        self,
        name: str,
        speed: float,
        plot_color: str = "gray",
            plot_thickness: float = 1) -> None:
        """
        Initializes a roadway speed class.

        Parameters
        ----------
        name : str
            Unique roadway class identifier, e.g., ``"arterial"`` or ``"tertiary"``.

        speed : float | int
            Free-flow travel speed associated with roadway class, e.g., 30 mph or 50 kph.
            Distance units must be consistent across CCA and ICA inputs.

        plot_color : str, optional
            Color with which road segments of the roadway class will be plotted,
            e.g., ``"lightgray"`` or ``"#FF006C"``.
            Defaults to ``"gray"``

        plot_thickness : float | int
            Line thickness with which road segments of the roadway class will be plotted.
            Defaults to 1.

        Raises
        ------
        ValueError
            If speed or plotting line width is nonpositive or nonfinite.
        """
        if not np.isfinite(speed) or speed <= 0:
            raise ValueError("speed must be positive and finite.")
        if not np.isfinite(plot_thickness) or plot_thickness <= 0:
            raise ValueError("plot_thickness must be positive and finite.")

        self.name = name
        self.speed = speed
        self.plot_color = plot_color
        self.plot_thickness = plot_thickness

    def __str__(self) -> str:
        return self.name


def sample_k_l_pairs(n: int,
                     num_v: int,
                     num_v_pairs: int):
    """
    Samples ``n`` directed k, l vertex pairs without replacement to estimate arc upgrade marginal benefits.

    Parameters
    ----------
    n : int
        Number of directed vertex pairs to sample.

    num_v : int
        Number of graph vertices, indexed from 0 to ``num_vertices`` - 1.

    num_v_pairs : int
        Number of ordered, distinct vertex pairs.

    Returns
    -------
    np.ndarray
        Integer array of shape (n, 2). Each row contains an origin vertex index k and destination vertex index l.
    """

    # Create an array of all possible directed k, l vertex pairs, excluding vertices to themselves
    k_vals, l_vals = np.where(~np.eye(num_v, dtype=bool))
    all_pairs_array = np.column_stack((k_vals, l_vals))

    # Sample n k, l pairs without replacement
    sampled_idx = np.random.choice(num_v_pairs, size=n, replace=False)

    return all_pairs_array[sampled_idx]


def create_adjacency_dict(graph: ig.Graph):
    """
    Creates an arc adjacency dictionary, which provides for each arc (i1, j1) a list of arcs (i2, j2)
    # that share a vertex with arc (i1, j1).

    Parameters
    ----------
    graph : ig.Graph
        Directed graph.

    Returns
    -------
    dict[tuple[int, int], list[tuple[int, int]]]
        Dictionary keyed by arcs represented as (i, j) pairs.
        Each value lists the other arcs sharing at least one endpoint with that arc.
        Returns an empty dictionary if the graph has zero arcs.
    """

    # Create list of arcs as vertex tuples (i, j)
    arcs = [(e.source, e.target) for e in graph.es]

    # Create a mapping of each vertex to its set of outgoing and incoming arcs
    vertex_to_arcs = defaultdict(set)
    for (i, j) in arcs:
        vertex_to_arcs[i].add((i, j))
        vertex_to_arcs[j].add((i, j))

    # For each arc, find adjacent arcs by shared vertex
    adjacency_dict = {
        arc: list((vertex_to_arcs[arc[0]] | vertex_to_arcs[arc[1]]) - {arc})  # Ensure the arc to itself is removed
        for arc in arcs}

    return adjacency_dict


def collect_max_closeness_centrality_arc(arcs: list[tuple[int, int]],
                                         d_route: np.ndarray):
    """
    Selects the arc with highest closeness centrality. The cardinality of the arc set, a normalization term,
    is omitted from the numerator.

    Parameters
    ----------
    arcs : list[tuple[int, int]]
        List of graph arcs represented as (i, j) pairs.

    d_route : np.ndarray
        Array providing shortest routing distances between each k, l vertex pair.

    Returns
    -------
    max_closeness_centrality_arc : tuple[int, int]
        Arc (i, j) with highest closeness centrality.

    placeholder : float
        ``np.nan``, returned as a placeholder second value.
    """

    indices_i = np.array([a[0] for a in arcs])
    indices_j = np.array([a[1] for a in arcs])
    total_dists = np.sum(d_route[:, indices_i] + d_route[:, indices_j], axis=0)

    # Calculate closeness centrality, excluding arc set cardinality from numerator
    centralities = 1 / total_dists
    return arcs[np.argmax(centralities)], np.nan


def get_eligible_arc_pairs(adjacency_dict: dict,
                           arc_class_array: np.ndarray,
                           arcs: list[tuple[int, int]],
                           max_road_class_index: int):
    """
    Collects all arcs that are:
    a) within degree-1 of an arc that has been upgraded,
    b) not already maximally upgraded, and
    c) upgrading would not result in arcs sharing a vertex that have differences in class greater than or equal to 2.

    Parameters
    ----------
    adjacency_dict : dict
        Dictionary mapping each directed arc (i, j) to a collection of arcs within degree-1.

    arc_class_array : np.ndarray
        Array providing the current integer roadway class indices of all arcs.
        Arcs that do not exist have class -1.

    arcs : list[tuple[int, int]]
        List of graph arcs represented as (i, j) pairs.

    max_road_class_index : int
        Index associated with the highest-class roadway, which cannot be further upgraded.

    Returns
    -------
    set[tuple[tuple[int, int], int]]
        Eligible upgrades represented as ((i, j), upgrade_class).
        Each proposed class is one greater than the arc's current class.
    """

    # Collect upgraded arcs and their associated vertices
    i_vals, j_vals = np.where(arc_class_array > 0)
    upgraded_arcs = [(i, j) for i, j in zip(i_vals, j_vals)]
    vertices_of_upgraded_arcs = set(itertools.chain(*upgraded_arcs))

    # If arcs have been upgraded, we extend the upgrade tree
    if vertices_of_upgraded_arcs:

        # Collect all arcs connected to upgraded vertices (degree-1 neighbors)
        candidate_arcs_for_upgrade_tree = [
            arc for arc in arcs if arc[0] in vertices_of_upgraded_arcs or arc[1] in vertices_of_upgraded_arcs]

        # Create dictionary giving the class index for each arc in the upgrade tree given its class isn't maximal
        arc_classes = {
            (i, j): arc_class_array[(i, j)]
            for (i, j) in candidate_arcs_for_upgrade_tree
            if arc_class_array[(i, j)] < max_road_class_index}

        # Initialize the candidate arc upgrade list
        candidate_arc_upgrades = []

        # Iterate through arcs in the tree of upgraded arcs
        for arc, arc_class_index in arc_classes.items():
            # Filter adjacent arcs that are in the candidate arcs tree
            adjacent_tree_arcs = [
                adj_arc for adj_arc in adjacency_dict[arc]
                if adj_arc in arc_classes]

            # Check if the arc has class <= that of all adjacent arcs
            if all(arc_class_index <= arc_classes[arc_2] for arc_2 in adjacent_tree_arcs):
                candidate_arc_upgrades.append((arc, arc_class_index + 1))

    # If no upgrades have been made, any arc is eligible for upgrade to class 1
    else:
        candidate_arc_upgrades = {(arc, np.int64(1)) for arc in arcs}

    return set(candidate_arc_upgrades)


def calc_candidate_arc_travel_time_improvement(t_route: np.ndarray,
                                               t_route_col: np.ndarray,
                                               t_route_row: np.ndarray,
                                               arc_upgrade_travel_time: float | int,
                                               sampled_k_l_pairs_array: np.ndarray):

    """
    Estimates the total travel time improvement across sampled graph vertex pairs
    if the arc is upgraded one roadway class.

    Parameters
    ----------
    t_route : np.ndarray
        Array providing current shortest travel times between all vertex pairs.

    t_route_col : np.ndarray
        Array providing current shortest travel times from every vertex to the candidate arc's source i.

    t_route_row : np.ndarray
        Array providing current shortest travel times from the candidate arc's target j to every vertex.

    arc_upgrade_travel_time : float | int
        Travel time along arc (i, j) after the proposed upgrade.

    sampled_k_l_pairs_array : np.ndarray
        Integer array containing sampled ordered origin-destination vertex pairs.
        Each row gives an origin index k and destination index l.

    Returns
    -------
    float
        Estimated upgrade marginal benefit calculated across sampled vertex pairs.
    """

    # Collect all k and l indices in separate arrays
    k_indices = sampled_k_l_pairs_array[:, 0]
    l_indices = sampled_k_l_pairs_array[:, 1]

    # Calculate current time and forced time through i, j
    forced_times = t_route_col[k_indices, 0] + arc_upgrade_travel_time + t_route_row[l_indices]
    current_times = t_route[k_indices, l_indices]

    improvement = current_times - forced_times
    return np.sum(improvement[improvement > 0])


def calc_all_candidate_arc_improvements(t_route: np.ndarray,
                                        candidate_arcs: list[tuple[int, int]],
                                        upgraded_arc_time_array: np.ndarray,
                                        sampled_k_l_pairs_array: np.ndarray):
    """
    Calculates the total travel time savings across all graph vertex pairs for all arcs in 'candidate_arcs'.

    Evaluates each upgrade independently using sampled origin-destination
    vertex pairs. Candidate evaluations run concurrently using a thread pool.

    Parameters
    ----------
    t_route : np.ndarray
        Current shortest travel time between all vertex pairs.

    candidate_arcs : list[tuple[int, int]]
        Arcs to evaluate for upgrade, represented as source-target vertex-index pairs.

    upgraded_arc_time_array : np.ndarray
        Array providing proposed upgraded arc travel times. Entry [i, j] must contain the upgraded travel time
        for each arc in ``candidate_arcs``.

    sampled_k_l_pairs_array : np.ndarray
        Array identifying the sampled k, l vertex pairs used to estimate the marginal benefit of each upgrade.

    Returns
    -------
    dict[tuple[int, int], float]
        Dictionary mapping each candidate arc to the estimated marginal benefit
        returned by ``calc_candidate_arc_travel_time_improvement``.
        Returns an empty dictionary if no candidate arcs are supplied.
    """

    # Pre-compute all required rows and columns of t_route because many candidate arcs share the same vertices
    unique_i = set(i for i, _ in candidate_arcs)
    unique_j = set(j for _, j in candidate_arcs)
    t_route_columns = {i: t_route[:, i][:, np.newaxis] for i in unique_i}
    t_route_rows = {j: t_route[j, :] for j in unique_j}

    def process_arc(arc):
        i, j = arc
        return arc, calc_candidate_arc_travel_time_improvement(
            t_route,
            t_route_columns[i],
            t_route_rows[j],
            upgraded_arc_time_array[i, j],
            sampled_k_l_pairs_array)

    with ThreadPoolExecutor() as executor:
        results = list(executor.map(process_arc, candidate_arcs))

    return dict(results)


def collect_graph_from_last_iterations(arc_class_array: np.ndarray,
                                       upgrade_arcs: set[tuple[int, int]],
                                       inefficiency_each_iter: list[float | int],
                                       inefficiency_desired: float | int):
    """
    Selects the graph from the final and penultimate iterations closest to the target inefficiency.

    Parameters
    ----------
    arc_class_array : np.ndarray
        Array providing the current integer roadway class indices of all arcs.
        Arcs that do not exist have class -1.

    upgrade_arcs : set[tuple[int, int]]
        Directed arcs upgraded during the final iteration, represented as source-target vertex-index pairs.

    inefficiency_each_iter : list[float]
        Graph inefficiencies recorded across iterations.

    inefficiency_desired : float
        Target graph inefficiency.

    Returns
    -------
    graph_c : ig.Graph
        Copy of the selected graph.

    final_inefficiency : float
        Recorded circuity of the selected graph.

    final_inefficiency_diff : float
        Absolute difference between the selected graph's recorded circuity
        and ``inefficiency_desired``.
    """

    diff_inefficiency = [abs(inefficiency_each_iter[-2] - inefficiency_desired),  # penultimate iteration
                         abs(inefficiency_desired - inefficiency_each_iter[-1])]  # final iteration

    # If the inefficiency of the penultimate iteration was closer in value to ``inefficiency_desired``,
    # de-upgrade the classes of all arcs upgraded during the final iteration
    if diff_inefficiency[0] < diff_inefficiency[1]:
        for upgrade_arc in upgrade_arcs:
            i, j = upgrade_arc
            arc_class_array[i, j] -= 1
        final_inefficiency = inefficiency_each_iter[-2]
    else:
        final_inefficiency = inefficiency_each_iter[-1]

    return arc_class_array, final_inefficiency, np.min(diff_inefficiency)


def ica(inefficiency_desired: float | int,
        graph_c: ig.Graph,
        road_types: list[RoadType],
        num_iter_before_tabu: int = 50,
        min_number_candidates: int = 50,
        sample_size: int = 350,
        verbose: bool = False):
    """
    Executes the Inefficiency-Control Algorithm (ICA) to increase the speeds of arcs in ``graph_c``
    to approach ``inefficiency_desired``.

    inefficiency_desired : float | int
        Target graph inefficiency.

    graph_c : ig.Graph
        Strongly connected graph for which road segment speeds are determined.

    road_types : list[RoadTypes]
        List of RoadType objects that specify the possible travel speeds of roadway segments.

    num_iter_before_tabu : int
        The number of iterations an arc pair has been a candidate for upgrade before it is delisted.

    min_number_candidates : int
        If the number of non-tabu candidate arc pairs falls below this value, candidates aspire until
        this value is reached. 

    sample_size : int
        The number of arc pairs to randomly sample in arc pair upgrade marginal benefit estimations.

    verbose : bool, optional
        Whether to print the iteration number and current graph inefficiency every 10 iterations. Defaults to ``False``.

    Returns
    -------
    graph_c_i : ig.Graph
        Strongly connected sub-graph of ``graph_tot`` with circuity near target circuity
         and inefficiency near ``inefficiency_desired``.

    inefficiency : float
        Graph inefficiency associated with ``graph_c_i``.
    """

    if verbose:
        print(f'Starting ICA.')

    # Set the circuity-controlled graph as ``graph_cur``
    graph_cur = graph_c.copy()

    # Calculate the numbers of vertices and the number of k, l vertex pairs in ``graph_cur``
    num_v = graph_cur.vcount()
    num_v_pairs = num_v * (num_v - 1)

    # Sample n vertex pairs, where a sample size of ``num_v_pairs`` provides +/-10% accuracy
    # in marginal benefit calculations in 90% of cases on average regardless of graph size (see paper).
    n = min([num_v_pairs, sample_size])  # Sample size that
    sampled_k_l_pairs_array = sample_k_l_pairs(n, num_v, num_v_pairs)

    # Create a list of arcs, each given as (i, j)
    arcs = [(e.source, e.target) for e in graph_cur.es]

    # Check ``road_types`` objects
    if not road_types:
        raise ValueError("At least one roadway class must be provided.")

    if len({road.name for road in road_types}) != len(road_types):
        raise ValueError('Roadway class names must be unique.')

    if len({road.speed for road in road_types}) != len(road_types):
        raise ValueError('Roadway class speeds must be unique.')

    # Collect minimum and maximum roadway speeds
    road_types = sorted(road_types, key=lambda road: road.speed)
    min_speed = road_types[0].speed
    max_speed = road_types[-1].speed

    # Create an array of roadway class speeds, ordered by index from lowest to highest
    speeds_array = np.array([road.speed for road in road_types])

    # Collect the index of the maximum speed road class
    max_road_class_index = len(road_types) - 1

    # Create a (VxV) array of route distances.
    # Note that this could be inherited from the circuity-control heuristic, but undoing changes in an array
    # if a penultimate rather than final iteration is chosen is challenging.
    d_route = np.array(graph_cur.distances(weights='length'))

    # Calculate the initial (VxV) route time array as each element in the route distance array
    # divided by the speed of the lowest-speed road class
    t_route = d_route / min_speed

    # Create a (VxV) array into which all (i, j) arc lengths are stored.
    # Values where an arc from (i, j) does not exist will be ``np.nan``.
    arc_length_array = np.full((num_v, num_v), np.nan, dtype=float)  # Fill with NaN as default
    arc_length_array[[e.source for e in graph_cur.es], [e.target for e in graph_cur.es]] = [e['length'] for e in
                                                                                                    graph_cur.es]
    # Create an array into which all integer (i, j) arc class indices are stored
    # For arcs that don't exist, the class will be -1. All other arcs will have class index 0.
    arc_class_array = np.full((num_v, num_v), -1, dtype=int)  # Set all values to -1
    arc_class_array[arc_length_array > 0] = 0  # If arc length > 0 (i.e., the arc exists), set value to 0

    # Initialize an empty array into which upgraded arc travel times will be stored
    # This array will be upgraded each iteration, and only single values will be used at a time
    upgraded_arc_time_array = np.full((num_v, num_v), np.nan)  # Fill with NaN as default

    # Create an arc adjacency dictionary, which provides for each arc (i1, j2) a list of all arcs (i2, j2)
    # that share a vertex with arc (i1, j1)
    adjacency_dict = create_adjacency_dict(graph_cur)

    # Create an ordered dictionary to track each tabu arc upgrade (key). All values are None.
    # That the dictionary is ordered allows candidates to easily be added / taken from the end.
    tabu_candidate_dict = OrderedDict()

    # Create a dictionary to track, for each iteration, a list of all arc-upgrades seen for the first time
    candidate_first_seen_dict = {}

    # Create a set that includes all candidates seen before the current iteration
    candidates_seen_before = set()

    # Create a set that includes all enacted upgrades of any iteration to present
    candidates_prev_upgraded = set()

    # Define how many times the final few iterations should be run and from which the best graph will be selected
    num_final_iter_repeats = 20

    # Initialize non-empty set of canidate arc upgrades
    candidate_arc_upgrades = {np.nan}

    # Set initial iteration number
    iter_num = 1

    # The initial graph inefficiency will be the quotient of the maximum to the minimum class speeds
    graph_cur_inefficiency = max_speed / min_speed
    inefficiency_each_iter = [graph_cur_inefficiency]

    # Resampling vertex pairs when graph inefficiency changes by 0.05 or more.
    # Therefore, the inefficiency at the iteration a new sample was last taken is tracked.
    inefficiency_at_last_sample = graph_cur_inefficiency

    # Save a preliminary copy of all arrays, dictionaries, and other values that evolve during the heuristic
    # as the first milestone. Other milestones will be saved as/if the heuristic progresses.
    d_route_milestone = d_route.copy()
    t_route_milestone = t_route.copy()
    arc_class_array_milestone = arc_class_array.copy()
    upgraded_arc_time_array_milestone = upgraded_arc_time_array.copy()
    graph_cur_inefficiency_milestone = graph_cur_inefficiency
    inefficiency_each_iter_milestone = inefficiency_each_iter
    iter_num_rerun = iter_num
    candidate_arc_upgrades_milestone = candidate_arc_upgrades.copy()

    # While the inefficiency value is higher than that desired and candidates can still be identified
    while graph_cur_inefficiency > inefficiency_desired and candidate_arc_upgrades:

        # If the current iteration is 1
        if iter_num == 1:

            # Select the arc with highest closeness centrality, where the returned arc is given as (i, j)
            max_closeness_centrality_arc, get_candidate_arcs_time = collect_max_closeness_centrality_arc(arcs, d_route)

            # If the reverse arc also exists, include that arc as a candidate arc
            # so that its potential improvement is also calculated. Both arcs will be upgraded.
            reverse_arc = (max_closeness_centrality_arc[1], max_closeness_centrality_arc[0])
            if reverse_arc in arcs:
                candidate_arcs = [max_closeness_centrality_arc, reverse_arc]
            else:
                candidate_arcs = [max_closeness_centrality_arc]

            # Create candidate arc upgrades set, which includes class 1 for every arc
            candidate_arc_upgrades = set([(arc, np.int64(1)) for arc in candidate_arcs])

        else:
            # Collect all arcs eligible for upgrade
            candidate_arc_upgrades = get_eligible_arc_pairs(
                adjacency_dict, arc_class_array, arcs, max_road_class_index)

        # Determine which candidates are seen for the first time this iteration
        new_arc_upgrade_candidates = candidate_arc_upgrades - candidates_seen_before
        candidate_first_seen_dict[iter_num] = new_arc_upgrade_candidates

        # Update the set of candidates seen before to include those in this iteration
        candidates_seen_before.update(new_arc_upgrade_candidates)

        # Calculate the upgraded arc times for all (i, j) in candidate_arc_upgrades
        for ((i, j), upgrade_class) in candidate_arc_upgrades:
            upgraded_arc_time_array[i, j] = arc_length_array[i, j] / speeds_array[upgrade_class]

        # Add to the tabu dictionary all candidates that were first seen ``num_iter_before_tabu`` iterations ago
        if iter_num > num_iter_before_tabu:
            candidates_to_add_tabu = candidate_first_seen_dict[iter_num - num_iter_before_tabu]
            candidates_to_add_tabu = candidates_to_add_tabu - candidates_prev_upgraded  # Remove upgraded candidates
            tabu_candidate_dict.update({arc_upgrade_pair: None for arc_upgrade_pair in candidates_to_add_tabu})

        # Create a new set ``candidate_arc_upgrades_not_tabu`` that includes all candidates
        # for which marginal benefit should be calculated
        candidate_arc_upgrades_not_tabu = candidate_arc_upgrades - set(tabu_candidate_dict.keys())

        # If the number of non-tabu candidates is below ``min_number_candidates``,
        # aspire tabu candidates (arc pairs, not arcs)
        # until this threshold is met or there are no more tabu candidates to aspire
        while len(candidate_arc_upgrades_not_tabu) < min_number_candidates and len(tabu_candidate_dict) > 0:
            (i, j), upgrade_class = tabu_candidate_dict.popitem(last=False)  # Remove candidate from tabu list
            candidate_arc_upgrades_not_tabu.add((i, j))  # Add to set of non-tabu candidates

            # Do the same for the reverse arc. Note that arcs and their reverses will always have the same upgrade class
            if ((j, i), upgrade_class) in tabu_candidate_dict:
                tabu_candidate_dict.pop((j, i), upgrade_class)
                candidate_arc_upgrades_not_tabu.add((j, i))

        # Collect a list of the non-tabu candidate arcs that excludes their upgrade class
        candidate_arcs_not_tabu = [arc for (arc, upgrade_class) in candidate_arc_upgrades_not_tabu]

        # Calculate the total travel time savings across all k, l vertex pairs for each candidate arc
        sum_improvement_time_by_candidate_arc_dict = calc_all_candidate_arc_improvements(
            t_route, candidate_arcs_not_tabu, upgraded_arc_time_array, sampled_k_l_pairs_array)

        # Augment ``sum_improvement_time_by_arc_dict`` such that it sums the travel time savings for arcs
        # (i, j) and (j, i) if they both exist.
        # First, collect all {i, j} pairs
        arc_vertex_pairs = [(i, j) if (i, j) in sum_improvement_time_by_candidate_arc_dict
                            else (j, i) for (i, j) in {tuple(fset)
                                                       for fset in {frozenset(arc_pair)
                                                                    for arc_pair in sum_improvement_time_by_candidate_arc_dict}}]

        # Create new ``sum_improvement_time_by_candidate_arc_pair_dict`` that gives the total travel time improvement
        # for each arc vertex pair (i, j) and (j, i) if (j, i) exists, otherwise just for (i, j)
        sum_improvement_time_by_candidate_arc_pair_dict = {(i, j): 0 for (i, j) in arc_vertex_pairs}
        for (i, j) in arc_vertex_pairs:
            if (j, i) in sum_improvement_time_by_candidate_arc_dict:
                sum_improvement_time_by_candidate_arc_pair_dict[(i, j)] = (sum_improvement_time_by_candidate_arc_dict[(i, j)]
                                                                           + sum_improvement_time_by_candidate_arc_dict[(j, i)])
            else:
                sum_improvement_time_by_candidate_arc_pair_dict[(i, j)] = sum_improvement_time_by_candidate_arc_dict[(i, j)]

        # Collect the maximum value arc pair
        upgrade_arc_pairs = [max(sum_improvement_time_by_candidate_arc_pair_dict,
                                 key=sum_improvement_time_by_candidate_arc_pair_dict.get)]

        # Given ``upgrade_arc_pairs``, find all arcs that should be upgraded
        upgrade_arcs = set()

        for (i, j) in upgrade_arc_pairs:
            upgrade_arcs.add((i, j))
            if (j, i) in sum_improvement_time_by_candidate_arc_dict:  # If reverse exists
                # Add reverse arc
                upgrade_arcs.add((j, i))

        # Collect a set of (arc, upgrade) tuples corresponding to every upgraded arc
        upgraded_candidate_arc_pairs_this_iter = {(arc, upgrade) for (arc, upgrade)
                                                  in candidate_arc_upgrades_not_tabu
                                                  if arc in upgrade_arcs}

        # Update the set of enacted upgrades
        candidates_prev_upgraded.update(upgraded_candidate_arc_pairs_this_iter)

        # Upgrade each identified arc, one-by-one, calculating all (k, l) travel times
        for (i, j) in upgrade_arcs:

            # Precompute relavant arrays
            upgraded_time = upgraded_arc_time_array[i, j]
            travel_time_to_i = t_route[:, i][:, np.newaxis]
            travel_time_from_j = t_route[j, :]

            # Compute forced travel time array for this arc
            forced_upgrade_travel_time_array = travel_time_to_i + upgraded_time + travel_time_from_j

            # Improvement mask: 1 if forced travel time improves, 0 otherwise
            improvement_by_arc_array = forced_upgrade_travel_time_array < t_route

            # Update route time array using the improvement mask
            np.minimum(t_route, forced_upgrade_travel_time_array, out=t_route)

            # Compute distance updates for k, l pairs where the routing distance changed
            forced_upgrade_dist = d_route[:, i][:, np.newaxis] + arc_length_array[i, j] + d_route[j, :]
            d_route = np.where(improvement_by_arc_array, forced_upgrade_dist, d_route)

            # Update array ``arc_class_array`` with the upgraded arc's current class
            arc_class_array[i, j] += 1

        # Calculate the inefficiency across the whole graph.
        # Exclude diagonal array elements in the calculation as these represent trips from some vertex k to k.
        # To avoid division-by-zero runtime warnings, temporarily replace all 0s in ``new_dist_array`` with -1.
        # The mask ensures these values are not included in the inefficiency calculation.
        mask = ~np.eye(t_route.shape[0], dtype=bool)
        graph_cur_inefficiency = 1 / num_v_pairs * np.sum((t_route / (np.where(d_route == 0, -1, d_route)
                                                                      / max_speed))[mask])

        inefficiency_each_iter.append(graph_cur_inefficiency)

        # Increment the iteration number
        iter_num += 1
        if iter_num % 10 == 0:
            if verbose:
                print(f'Iteration {iter_num}')
                print(f'Calculated graph inefficiency: {np.round(graph_cur_inefficiency, 4)}')

            # If the iteration numnber is divisible by 10 with an inefficiency gap of 0.1 or less,
            # resave all data required to restart the heuristic from that iteration as a new milestone.
            if 0 < graph_cur_inefficiency - inefficiency_desired < 0.1:
                d_route_milestone = d_route.copy()
                t_route_milestone = t_route.copy()
                arc_class_array_milestone = arc_class_array.copy()
                upgraded_arc_time_array_milestone = upgraded_arc_time_array.copy()
                graph_cur_inefficiency_milestone = graph_cur_inefficiency
                inefficiency_each_iter_milestone = inefficiency_each_iter
                iter_num_rerun = iter_num
                candidate_arc_upgrades_milestone = candidate_arc_upgrades.copy()

        # Check if a new k, l vertex pair sample must be taken
        if inefficiency_at_last_sample - graph_cur_inefficiency > 0.05:
            sampled_k_l_pairs_array = sample_k_l_pairs(n, num_v, num_v_pairs)
            inefficiency_at_last_sample = graph_cur_inefficiency

        # Garbage collect to reduce memory usage
        if iter_num % 50 == 0:
            del improvement_by_arc_array
            del forced_upgrade_travel_time_array
            del sum_improvement_time_by_candidate_arc_dict
            del sum_improvement_time_by_candidate_arc_pair_dict
            gc.collect()

    # Determine which is closer to the desired inefficiency:
    # the inefficiency at the final or the penultimate iteration
    if iter_num > 1:
        best_final_arc_class_array, best_final_inefficiency, best_final_inefficiency_diff = (
            collect_graph_from_last_iterations(
                arc_class_array, upgrade_arcs, inefficiency_each_iter, inefficiency_desired))
    else:
        best_final_arc_class_array = arc_class_array.copy()
        best_final_inefficiency = inefficiency_each_iter[-1]
        best_final_inefficiency_diff = np.abs(best_final_inefficiency - inefficiency_desired)

    # Execute ICA Phase 3, repeating the arc upgrade process from the last-saved milestone iteration
    # ``num_final_iter_repeats``-1 times, each time saving the solution if its inefficiency is closer to
    # ``inefficiency_desired`` than ``best_final_inefficiency``.
    for num_repeat in range(num_final_iter_repeats-1):

        # Create copies of all variables at the milestone iteration to instance unique to this final iterations run
        d_route_rerun = d_route_milestone.copy()
        t_route_rerun = t_route_milestone.copy()
        arc_class_array_rerun = arc_class_array_milestone.copy()
        upgraded_arc_time_array_rerun = upgraded_arc_time_array_milestone.copy()
        graph_cur_inefficiency_rerun = graph_cur_inefficiency_milestone
        inefficiency_each_iter_rerun = inefficiency_each_iter_milestone
        candidate_arc_upgrades_rerun = candidate_arc_upgrades_milestone.copy()

        # Run the last few iterations for this rerun number
        while graph_cur_inefficiency_rerun > inefficiency_desired and candidate_arc_upgrades_rerun:

            # Collect all arcs eligible for upgrade
            candidate_arc_upgrades_rerun = get_eligible_arc_pairs(
                adjacency_dict, arc_class_array_rerun, arcs, max_road_class_index)

            # Calculate the upgraded arc times for all (i, j) in candidate_arc_upgrades
            for ((i, j), upgrade_class) in candidate_arc_upgrades_rerun:
                upgraded_arc_time_array_rerun[i, j] = arc_length_array[i, j] / speeds_array[upgrade_class]

            # Randomly select an arc pair to upgrade from ``candidate_arc_upgrades``
            upgrade_arcs = set()
            (i, j), upgrade_class = random.choice(list(candidate_arc_upgrades_rerun))
            upgrade_arcs.add((i, j))
            if (j, i) in [arc for (arc, upgrade) in list(candidate_arc_upgrades_rerun)]:
                upgrade_arcs.add((j, i))

            # Upgrade arcs in the randomly-selected pair, one-by-one, calculating all (k, l) travel times
            for (i, j) in upgrade_arcs:
                upgraded_time = upgraded_arc_time_array_rerun[i, j]
                travel_time_to_i = t_route_rerun[:, i][:, np.newaxis]  # Broadcast across rows
                travel_time_from_j = t_route_rerun[j, :]  # Slice the column
                forced_upgrade_travel_time_array = travel_time_to_i + upgraded_time + travel_time_from_j
                improvement_by_arc_array = forced_upgrade_travel_time_array < t_route_rerun
                np.minimum(t_route_rerun, forced_upgrade_travel_time_array, out=t_route_rerun)
                forced_upgrade_dist = (d_route_rerun[:, i][:, np.newaxis]
                                       + arc_length_array[i, j] + d_route_rerun[j, :])
                d_route_rerun = np.where(improvement_by_arc_array, forced_upgrade_dist, d_route_rerun)
                arc_class_array_rerun[i, j] += 1

            # Calculate the inefficiency across the whole graph
            mask = ~np.eye(t_route_rerun.shape[0], dtype=bool)
            graph_cur_inefficiency_rerun = 1 / num_v_pairs * np.sum((t_route_rerun
                                                                     / (np.where(d_route_rerun == 0, -1, d_route_rerun)
                                                                        / max_speed))[mask])
            inefficiency_each_iter_rerun.append(graph_cur_inefficiency_rerun)

        # Determine which is closer to the desired inefficiency:
        # the inefficinecy at the final or the penultimate iteration of this rerun
        if iter_num_rerun > 1:  # We can only distinguish between two graphs if two or more iterations have completed
            final_arc_class_array_rerun, final_inefficiency_rerun, final_inefficiency_diff_rerun = collect_graph_from_last_iterations(
                arc_class_array_rerun, upgrade_arcs, inefficiency_each_iter_rerun, inefficiency_desired)
        else:
            final_arc_class_array_rerun = arc_class_array_rerun.copy()
            final_inefficiency_rerun = inefficiency_each_iter_rerun[-1]
            final_inefficiency_diff_rerun = np.abs(final_inefficiency_rerun - inefficiency_desired)

        # If this rerun resulted in an inefficiency value closer to that desired than any previous run,
        # save the inefficency-controlled graph as the ``best_...`` version
        if final_inefficiency_diff_rerun < best_final_inefficiency_diff:
            best_final_arc_class_array = final_arc_class_array_rerun.copy()
            best_final_inefficiency = final_inefficiency_rerun
            best_final_inefficiency_diff = final_inefficiency_diff_rerun

    # Given the final arc class array, generate the final inefficiency-controlled graph
    graph_c_i = graph_cur.copy()

    arc_lookup = {(e.source, e.target): e.index for e in graph_c_i.es}
    rows, cols = np.where(best_final_arc_class_array != -1)
    for i, j in zip(rows, cols):
        class_index = best_final_arc_class_array[i, j]
        arc_id = arc_lookup.get((i, j))
        graph_c_i.es[arc_id]['class'] = road_types[class_index]
        graph_c_i.es[arc_id]['travel_time'] = (arc_length_array[i, j] / speeds_array[class_index])

    inefficiency = best_final_inefficiency

    if verbose:
        print(f'ICA completed. Final graph inefficiency: {np.round(inefficiency, 4)}')

    return graph_c_i, inefficiency

