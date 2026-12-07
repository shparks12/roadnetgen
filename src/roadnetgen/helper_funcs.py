from decimal import Decimal


def list_of_floats(val_min: float | int, val_max: float | int, step: float | int) -> list[float]:

    """Return evenly spaced floats starting at ``val_min`` and not exceeding ``val_max``.

    In cases where ``val_max`` - ``val_min`` is not divisible by ``step``, the list will be truncated.

    Parameters
    ----------
    val_min : float | int
        Minimum list value.
    val_max : float | int
        Maximum list value.
    step : float | int
        Step-size between list entries.

    Returns
    -------
    list[float]
        List of evenly-spaced floats in ascending order.
    """

    if val_max < val_min:
        raise ValueError('val_min exceeds val_max.')

    # For exact calculations
    step = Decimal(str(step))
    val_min = Decimal(str(val_min))
    val_max = Decimal(str(val_max))

    return [float(val_min + step * i) for i in range(int((val_max - val_min) / step) + 1)]


