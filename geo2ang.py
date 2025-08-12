import numpy as np

def geo2ang(geo):
    """
    Convert geodesic loss to angl in degrees.
    Args:
        geo (np.ndarray): Geodesic loss values.
    Returns:
        np.ndarray: Angles in degrees, calculated from the geometric representation.
    """
    dot = 1.0 - geo
    dot=np.clip(dot,a_min=0.0,a_max=1.0)
    #print("dot:",dot)
    dot_sqrt = np.sqrt(dot)
    # Ensure dot values are within [0, 1]
    invalid_mask = (dot < 0.0) | (dot > 1.0)
    if np.any(invalid_mask):
        print("Warning: Some 'dot' values are out of range [0, 1]")
        print("Invalid indices:", np.where(invalid_mask)[0])
    nan_mask = np.isnan(dot)
    if np.any(nan_mask):
        print("nan")
    theta = 2 * np.arccos(dot_sqrt)
    theta = theta * 180 / np.pi
    return theta
