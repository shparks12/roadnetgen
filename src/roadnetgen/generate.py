from logging import warning

import numpy as np
import shapely
import warnings
from .network_analysis_funcs import create_graph_tot
from .cca_funcs import cca
from .ica_funcs import ica, RoadType


def generate_network(circuity_desired: float,
                     inefficiency_desired: float,
                     delta_a: float | int,
                     delta_b: float | int, *,
                     road_types: list[RoadType],
                     width_a: float = np.nan,
                     width_b: float = np.nan,
                     bounds_polygon: shapely.geometry.polygon.Polygon = shapely.Polygon(),
                     use_polygon: bool = False,
                     d_euc_max: float | int = np.inf,
                     d_route_max: float | int = np.inf,
                     num_iter_before_tabu: int = 50,
                     min_number_candidates: int = 50,
                     sample_size: int = 350,
                     verbose: bool = False):
    """"
    Executes the graph-generation algorithms.

    The Circuity-Control Algorithm (CCA) finds a strongly-connected sub-graph of ``graph_tot``
    with circuity approaching ``circuity_desired.`` The Inefficiency-Control Algorithm (ICA)
    then increases the speeds of arcs to approach ``inefficiency_desired``.

    Parameters
    ----------
    circuity_desired : float | int
        Target graph circuity.

    inefficiency_desired : float | int
        Target graph inefficiency.

    delta_a : float | int
        Major-axis distance between adjacent vertices.

    delta_b : float | int
        Minor-axis distance between adjacent vertices.

    road_types : list[RoadTypes]
        List of RoadType objects that specify the possible travel speeds of roadway segments.

    width_a : float | int
        Major-axis width of rectangular graph.

    width_b : float | int
        Minor-axis width of rectangular graph.

    bounds_polygon : shapely.geometry.polygon.Polygon
        Optional convex polygon denoting graph boundaries.

    use_polygon : bool
        Boolean that specifies if input ``polygon`` should be used to determine graph boundaries.
        If False, ``width_a`` and ``width_b`` are used to draw rectangular boundaries.

    d_euc_max : float | int
        Maximum allowable Euclidean distance between returned set of vertices.

    d_route_max : float | int
        Maximum allowable shortest routing distance between returned set of vertices.

    num_iter_before_tabu : int
        The number of iterations an arc pair has been a candidate for upgrade before it is delisted.

    min_number_candidates : int
        If the number of non-tabu candidate arc pairs falls below this value, candidates aspire until
        this value is reached.

    sample_size : int
        The number of arc pairs to randomly sample in arc pair upgrade marginal benefit estimations.

    verbose : bool
        If True, prints intermediate algorithm status updates.

    Returns
    -------
    graph_c_i : ig.Graph
        Strongly connected sub-graph of ``graph_tot`` with circuity near target circuity
         and inefficiency near ``inefficiency_desired``.

    circuity : float
        Graph circuity associated with ``graph_c_i``.

    inefficiency : float
        Graph inefficiency associated with ``graph_c_i``.
    """

    # Define complete King's graph ``graph_tot``
    if not use_polygon and not np.isnan(width_a) and not np.isnan(width_b):
        # Create ``graph_tot`` and accompanying Euclidean distance array from ``width_a`` and ``width_b``
        graph_tot, euc_dist_array = create_graph_tot(delta_a, delta_b, width_a=width_a, width_b=width_b)

    elif use_polygon:
        # Create ``graph_tot`` and accompanying Euclidean distance array from ``bounds_polygon``
        graph_tot, euc_dist_array = create_graph_tot(delta_a, delta_b, polygon=bounds_polygon)

    else:
        raise ValueError('Unable to create graph from provided inputs')

    # Run checks on the size of ``graph_tot``
    if 3000 <= graph_tot.vcount() <= 5000:
        warnings.warn(f'The specified graph contains {graph_tot.vcount()} vertices. Performance will be degraded.')
    if graph_tot.vcount() > 5000:
        warnings.warn(f'The specified graph contains {graph_tot.vcount()} vertices. Performance will be severely degraded.')

    # Run Circuity-Control Algorithm (CCA)
    graph_c, circuity = cca(circuity_desired, graph_tot, delta_a, delta_b, d_euc_max, d_route_max, verbose)

    # Run Inefficiency-Control Algorithm (ICA)
    graph_c_i, inefficiency = ica(inefficiency_desired, graph_c, road_types, num_iter_before_tabu, min_number_candidates, sample_size, verbose)

    return graph_c_i, circuity, inefficiency
