"""Standard pipe and flange sizes (ASME B36.10 outside diameters, B16.5 class 150 flanges), metres."""

PIPE_OD = {'1/2"': 0.0213, '3/4"': 0.0267, '1"': 0.0334, '1-1/2"': 0.0483, '2"': 0.0603, '2-1/2"': 0.0730,
           '3"': 0.0889, '4"': 0.1143, '5"': 0.1413, '6"': 0.1683, '8"': 0.2191, '10"': 0.2730, '12"': 0.3239}
FLANGE_OD = {'1/2"': 0.089, '2"': 0.152, '3"': 0.191, '4"': 0.229}


def nominal_size(radius, tol=0.12):
    """Nominal size whose outside radius is within tol (relative) of `radius`, else None."""
    best = min(PIPE_OD, key=lambda s: abs(PIPE_OD[s] / 2 - radius))
    return best if abs(PIPE_OD[best] / 2 - radius) <= tol * radius else None
