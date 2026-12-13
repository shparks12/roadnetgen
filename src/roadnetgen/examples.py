import roadnetgen as rng


if __name__ == "__main__":

    # EXAMPLE 1: a square network with 100 vertices and block lengths of 0.1 mi
    circuity_desired = 1.5
    inefficiency_desired = 1.3

    delta_a, delta_b = 0.1, 0.1
    width_a, width_b = delta_a*10, delta_b*10

    road_types = [
        rng.RoadType('tertiary', 25, plot_color='lightgray', plot_thickness=5),  # speed in miles per hour
        rng.RoadType('primary', 60, plot_color='darkgray', plot_thickness=15),
        rng.RoadType('secondary', 35, plot_color='#142C50', plot_thickness=10)]

    graph_c_i, circuity, inefficiency = rng.generate_network(circuity_desired,
                                                             inefficiency_desired,
                                                             delta_a,
                                                             delta_b,
                                                             road_types=road_types,
                                                             width_a=width_a,
                                                             width_b=width_b,
                                                             verbose=True)

    # Plot graph
    rng.plot_graph(graph_c_i, figsize=10, plot_arrows=True, arrow_scaling_factor=50)


    # EXAMPLE 2: a larger rectangular graph with block lengths of 100 and 200 meters
    circuity_desired = 1.5
    inefficiency_desired = 1.3

    delta_a, delta_b = 100, 200
    width_a, width_b = delta_a*100, delta_b*10

    road_types = [
        rng.RoadType('secondary', 9, plot_color='lightgray', plot_thickness=2),  # speed in meters per second
        rng.RoadType('primary', 20, plot_color='darkgray', plot_thickness=4)]

    graph_c_i, circuity, inefficiency = rng.generate_network(circuity_desired, inefficiency_desired,
                                                             delta_a, delta_b, road_types=road_types,
                                                             width_a=width_a, width_b=width_b,
                                                             verbose=True)

    # Plot graph
    rng.plot_graph(graph_c_i, figsize=20, plot_arrows=False)
