import igraph as ig
import matplotlib.pyplot as plt
from matplotlib.axes import Axes


def plot_graph_vertices(graph: ig.Graph,
                        ax: Axes,
                        vertex_size: float | int = 1,
                        vertex_color: str = 'k') -> Axes:
    """
    Plots graph vertices on existing axes.

    Parameters
    ----------
    graph : ig.Graph
        Graph whose vertices have numeric coordinate attributes ``a`` and ``b``.

    ax : matplotlib.axes.Axes
        Axes on which vertices are drawn.

    vertex_size : float | int, optional
        Vertex marker size in points squared. Defaults to 1.

    vertex_color : str, optional
        Matplotlib-compatible vertex color. Defaults to ``"k"`` (black).

    Returns
    -------
    matplotlib.axes.Axes
        The supplied axes with vertex markers added.
    """

    a_coords = [v['a'] for v in graph.vs]
    b_coords = [v['b'] for v in graph.vs]
    ax.scatter(a_coords, b_coords, s=vertex_size, c=vertex_color, zorder=1)

    return ax


def plot_graph_arcs_by_class(graph: ig.Graph,
                             ax: Axes) -> Axes:
    """
    Plots graph arcs on existing axes colored and sized according to their roadway classes.

    Parameters
    ----------
    graph : ig.Graph
        Graph whose vertices have numeric coordinate attributes ``a`` and
        ``b``. Each arc must have a ``class`` attribute containing an object
        with ``plot_color`` and ``plot_thickness`` attributes.

    ax : matplotlib.axes.Axes
        Axes on which arcs are drawn as straight line segments.

    Returns
    -------
    matplotlib.axes.Axes
        The supplied axes with arc line segments added.
    """

    for arc in graph.es:
        i, j = arc.source, arc.target
        ax.plot([graph.vs[i]['a'], graph.vs[j]['a']],
                [graph.vs[i]['b'], graph.vs[j]['b']],
                linewidth=arc['class'].plot_thickness,
                color=arc['class'].plot_color, zorder=2)

    return ax


def plot_arc_direction_arrows(graph: ig.Graph,
                              ax: Axes,
                              arrow_color: str = '#FF006C',
                              arrow_scaling_factor: int | float = 10) -> Axes:
    """
    Plots arrows denoting the directions of graph arcs on existing axes.
    The size of the arrow is determined by an inputted ``arrow_scaling_factor``.

    arrow_color : str, optional
        Matplotlib-compatible arrow color. Defaults to ``"#FF006C"``.

    arrow_scaling_factor : float | int, optional
        Positive divisor controlling arrow dimensions. Arrow displacement is the arc's
        coordinate displacement divided by this value.
        Arrowhead width and length are the graph's coordinate spans along ``a`` and ``b``, respectively,
        divided by this value. Larger values produce smaller arrows. Defaults to 10.

    Returns
    -------
    matplotlib.axes.Axes
        The supplied axes with arc direction arrows added.
    """

    # Calculate the effective major and minor-axis width of the graph.
    width_a = max(graph.vs['a']) - min(graph.vs['a'])
    width_b = max(graph.vs['b']) - min(graph.vs['b'])

    for arc in graph.es:
        i, j = arc.source, arc.target

        # Calculate midpoint for arrow position
        mid_a = (graph.vs[i]['a'] + graph.vs[j]['a']) / 2
        mid_b = (graph.vs[i]['b'] + graph.vs[j]['b']) / 2

        # Calculate directional vector
        da = graph.vs[j]['a'] - graph.vs[i]['a']
        db = graph.vs[j]['b'] - graph.vs[i]['b']

        # Arrow head scaling factor and adjustments
        arrow_da = da / arrow_scaling_factor  # Horizontal scaling of the arrow direction
        arrow_db = db / arrow_scaling_factor  # Vertical scaling of the arrow direction

        ax.arrow(mid_a - arrow_da / 2, mid_b - arrow_db / 2,
                 arrow_da, arrow_db,
                 head_width=width_a / arrow_scaling_factor,
                 head_length=width_b / arrow_scaling_factor,
                 fc=arrow_color, ec=arrow_color, zorder=3, linestyle='-', linewidth=2)

    return ax


def plot_graph(graph: ig.Graph,
               ax: Axes | None = None,
               figsize: int = 10,
               vertex_color: str = 'k',
               vertex_size: float | int = 1,
               plot_arrows: bool = True,
               arrow_scaling_factor: float | int = 10,
               arrow_color: str = '#FF006C') -> Axes:

    """
    Plots a graph's vertices, arcs, and optionally, an arrow denoting each arc's directionality.

    Parameters
    ----------
    graph : ig.Graph
        Graph whose vertices have numeric coordinate attributes ``a`` and ``b``
        and whose arcs have ``class`` attribute containing ``plot_color`` and ``plot_thickness`` attributes.

    ax : matplotlib.axes.Axes or None, optional
        Axes on which the graph is drawn. If ``None``, creates a new figure and axes.
        Defaults to ``None``.

    figsize : int, optional
        Width and height of a newly created square figure, in inches.
        Ignored when ``ax`` is supplied. Defaults to 10.

    vertex_color : str, optional
        Matplotlib-compatible vertex color. Defaults to ``"k"`` (black).

    vertex_size : float | int, optional
        Vertex marker size in points squared. Defaults to 1.

    arrow_scaling_factor : float | int, optional
        Positive divisor controlling arrow displacement and arrowhead dimensions.
        Larger values produce smaller arrows. Defaults to 10.

    plot_arrows : bool, optional
        Whether to draw an arrow indicating each arc's direction.
        Defaults to ``True``.

    arrow_color : str, optional
        Matplotlib-compatible arrow color. Used only when ``plot_arrows`` is ``True``.
        Defaults to ``"#FF006C"`` (teal).

    Returns
    -------
    matplotlib.axes.Axes
        Axes containing the plotted graph.
    """

    # Check that all vertices have 'a' and 'b' coordinate attributes.
    if not {'a', 'b'}.issubset(graph.vs.attributes()):
        raise ValueError("All vertices must have 'a' and 'b' attributes.")

    # Plot circuity-controlled graph solution network, making each arc the lowest speed class
    if not ax:
        fig, ax = plt.subplots(figsize=(figsize, figsize))
    else:
        fig = ax.figure

    # Plot graph vertices
    ax = plot_graph_vertices(graph, ax, vertex_size, vertex_color)

    # Plot graph arcs
    ax = plot_graph_arcs_by_class(graph, ax)

    # If desired, plot arc directional arrows
    if plot_arrows:
        ax = plot_arc_direction_arrows(graph, ax, arrow_color, arrow_scaling_factor)

    # Show figure
    ax.set_aspect('equal', adjustable='box')
    fig.show()

    return ax
