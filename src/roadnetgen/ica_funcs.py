import numpy as np


class RoadType:

    """
    Represents roadway speed classes r in R that synthetic network road segments can assume.
    Instances are registered in the shared class attribute ``RoadType.all``, ordered by increasing speed.
    """

    all = []

    def __init__(self, name: str, speed: float | int, plot_color: str = 'gray', plot_thickness: float | int = 1):

        """
        Registers a new roadway class object.

        Parameters
        ----------
        name : str
            Unique roadway class identifier, e.g., ``"arterial"`` or ``"tertiary"``.

        speed : float | int
            Free-flow travel speed associated with roadway class, e.g., 30 mph or 50 kph.
            Distance units must be consistent across CCA and ICA inputs.

        plot_color : str
            Color with which road segments of the roadway class will be plotted,
            e.g., ``"lightgray"`` or ``"#FF006C"``.
            Defaults to ``"gray"``.

        plot_thickness : float | int
            Line thickness with which road segments of the roadway class will be plotted.
            Defaults to 1.
        """

        # Check that no RoadType object with the same speed or name is already defined
        if speed in [obj.speed for obj in RoadType.all]:
            raise ValueError("A RoadType object with the desired speed already exists.")

        if name in [obj.name for obj in RoadType.all]:
            raise ValueError("A RoadType object with the desired name already exists.")

        self.name = name
        self.speed = speed
        self.plot_color = plot_color
        self.plot_thickness = plot_thickness
        RoadType.all.append(self)
        self.update_road_class_indices()

    def __str__(self):
        return f"{self.name}"

    @staticmethod
    def update_road_class_indices() -> None:
        """
        Modifies ``RoadType.all`` in-place such that roadway class objects are listed in order of increasing speed.
        """

        sorted_speeds = np.sort([road.speed for road in RoadType.all])
        for road in RoadType.all:
            road.index = list(sorted_speeds).index(road.speed) + 1

        # Reorder list RoadType.all by the speed attribute
        RoadType.all.sort(key=lambda road: road.speed)

        return


    # TODO: In ICA function code add max_speed = RoadType.all[-1].speed in function 'calc_igraph_inefficiency',
    # which has been updated to 'calc_inefficiency'
