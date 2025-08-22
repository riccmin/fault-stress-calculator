import numpy as np
from typing import Tuple



def get_normal_shear_stresses_along_fault(
    stress_tensor_geographic: np.ndarray, strike: float, dip: float, asymmetry_tol:float=1e-8
) -> Tuple[float, float]:
    """
    Compute the normal and shear traction components acting on a fault plane.

    Parameters
    ----------
    stress_tensor_geographic : array_like, shape (3, 3)
        Symmetric stress tensor in geographic coordinates [N, E, D]. 
        Compression is positive.
    strike : float
        Fault strike in degrees, clockwise from North (0-360).
    dip : float
        Fault dip in degrees, from horizontal downward (0-90).

    Returns
    -------
    normal_stress : float
        Signed normal stress on the plane (positive = compressive).
    shear_magnitude : float
        Magnitude of the total shear traction on the plane.

    Notes
    -----
    The function constructs an orthonormal fault-local basis (strike, dip,
    normal), computes the traction vector using Cauchy's formula t = S · n,
    and then projects that traction onto the basis to obtain normal and 
    shear components.
    """
    S = np.asarray(stress_tensor_geographic, dtype=float)
    if S.shape != (3, 3):
        raise ValueError("Geographic stress_tensor_geographic must be a 3x3 array-like")

    # Numerically symmetrize to enforce a physically valid stress tensor.
    if not np.allclose(S, S.T, atol=asymmetry_tol):
        raise ValueError(f"Geographic stress tensor is not symmetric.")

    # Convert angles to radians for trig calculations
    strike_rad = np.deg2rad(strike % 360)
    dip_rad = np.deg2rad(dip)

    # Construct fault-local unit vectors in geographic coordinates [N, E, D]
    # 1) strike_vector: horizontal unit vector parallel to the strike azimuth
    strike_vector = np.array([np.cos(strike_rad), np.sin(strike_rad), 0.0])

    # 2) dip_vector: unit vector pointing down the dip direction within the plane
    dip_vector = np.array(
        [
            -np.sin(strike_rad) * np.cos(dip_rad),
            np.cos(strike_rad) * np.cos(dip_rad),
            np.sin(dip_rad),
        ]
    )

    # 3) normal_vector: unit normal to the plane (points into the hanging wall)
    normal_vector = np.array(
        [
            -np.sin(strike_rad) * np.sin(dip_rad),
            np.cos(strike_rad) * np.sin(dip_rad),
            -np.cos(dip_rad),
        ]
    )

    # Normalize to ensure exact unit vectors (guards against numerical drift)
    strike_vector = strike_vector / np.linalg.norm(strike_vector)
    dip_vector = dip_vector / np.linalg.norm(dip_vector)
    normal_vector = normal_vector / np.linalg.norm(normal_vector)

    # Traction on the plane (Cauchy's formula)
    traction_vector = S @ normal_vector

    # Decompose traction: normal component and two orthogonal in-plane components
    normal_stress = float(np.dot(traction_vector, normal_vector))
    shear_strike = float(np.dot(traction_vector, strike_vector))
    shear_dip = float(np.dot(traction_vector, dip_vector))

    # Total shear magnitude (Euclidean norm of the in-plane components)
    shear_magnitude = float(np.hypot(shear_strike, shear_dip))

    return normal_stress, shear_magnitude


def get_stress_tensor_geographic(
    principal_stresses: np.ndarray, stress_azimuth: float, regime: str
) -> np.ndarray:
    """
    Build a 3x3 stress tensor in geographic coordinates from principal stresses.

    Parameters
    ----------
    principal_stresses : array_like, shape (3,)
        Principal stress magnitudes. They will be sorted internally so that
        sigma1 >= sigma2 >= sigma3 (compression positive convention).
    stress_azimuth : float
        Azimuth (degrees clockwise from North) of the maximum horizontal axis
        (SHmax).
    regime : {'normal', 'strike-slip', 'reverse'}
        Specifies the faulting regime:
        - "normal": σ1 vertical, σ2 and σ3 horizontal
        - "strike-slip": σ2 vertical, σ1 and σ3 horizontal  
        - "reverse": σ3 vertical, σ1 and σ2 horizontal

    Returns
    -------
    stress_tensor_geographic : ndarray, shape (3,3)
        Symmetric stress tensor in geographic coordinates [N, E, D].

    Notes
    -----
    The function constructs an orthonormal set of principal-axis unit vectors
    expressed in geographic coordinates and rotates the diagonal matrix of
    principal stresses into the geographic basis using S_geo = R · diag(σ) · R^T.
    """
    ps = np.asarray(principal_stresses, dtype=float)
    if ps.shape != (3,):
        raise ValueError("principal_stresses must be length-3 array-like")

    # Sort so that sigma1 >= sigma2 >= sigma3 (compression positive)
    sigma1, sigma2, sigma3 = np.sort(ps)[::-1]

    theta = np.deg2rad(stress_azimuth % 360)

    # Define principal-axis unit vectors in geographic coords (N,E,D)
    if regime == "normal":
        # σ1 vertical (down), σ2 (SHmax) horizontal at azimuth 'theta'
        e1 = np.array([0.0, 0.0, 1.0])
        e2 = np.array([np.cos(theta), np.sin(theta), 0.0])
        e3 = np.cross(e1, e2)
    elif regime == "strike-slip":
        # σ2 vertical, σ1 horizontal at azimuth 'theta'
        e2 = np.array([0.0, 0.0, 1.0])
        e1 = np.array([np.cos(theta), np.sin(theta), 0.0])
        e3 = np.cross(e1, e2)
    elif regime == "reverse":
        # σ3 vertical (down), σ1 horizontal at azimuth 'theta'
        e3 = np.array([0.0, 0.0, 1.0])
        e1 = np.array([np.cos(theta), np.sin(theta), 0.0])
        e2 = np.cross(e3, e1)
    else:
        raise ValueError("regime must be one of {'normal','strike-slip','reverse'}")

    # Normalize axes to unit length
    e1 = e1 / np.linalg.norm(e1)
    e2 = e2 / np.linalg.norm(e2)
    e3 = e3 / np.linalg.norm(e3)

    # Rotation matrix: columns are principal-axis unit vectors in geographic coords
    R = np.column_stack((e1, e2, e3))

    # Principal stress matrix (diagonal in principal-axis basis)
    S_principal = np.diag([sigma1, sigma2, sigma3])

    # Rotate to geographic coordinates
    S_geo = R @ S_principal @ R.T

    # Symmetrize for numerical stability
    S_geo = 0.5 * (S_geo + S_geo.T)

    return S_geo



def run_example():
    """
    Example calculation demonstrating how to estimate normal and shear stresses on fault for a given in-situ stress tensor
    """

    # Define stress state parameters
    principal_stresses = [45, 30, 25]  # MPa (compression positive)
    regime = "strike-slip"
    stress_azimuth = 120               # SHmax azimuth


    # Define fault geometry  
    fault_strike = 60    # degrees, measured clockwise from North
    fault_dip = 90       # degrees, vertical fault
    
    print(f"Principal stresses: {principal_stresses[0]}, {principal_stresses[1]}, {principal_stresses[2]} MPa")
    print(f"Stress regime: {regime}")
    print(f"SHmax azimuth: {stress_azimuth}°")
    print(f"Fault strike: {fault_strike}°")
    print(f"Fault dip: {fault_dip}°")
    print()
    
    # Calculate geographic stress tensor
    stress_tensor_geographic = get_stress_tensor_geographic(
        principal_stresses, stress_azimuth, regime
    )
    
    print("Geographic stress tensor (MPa):")
    print(f"{stress_tensor_geographic}")
    print()
    
    # Calculate fault stresses
    normal_stress, shear_stress = get_normal_shear_stresses_along_fault(
        stress_tensor_geographic, fault_strike, fault_dip
    )
    
    print("Fault stress components:")
    print(f"Normal stress: {normal_stress:.2f} MPa")
    print(f"Shear stress magnitude: {shear_stress:.2f} MPa")
    

if __name__ == "__main__":
    run_example()
