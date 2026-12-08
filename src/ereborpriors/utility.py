"""
Utility functions for the ereborpriors package and transformations between sampling and physical parameters.
"""
from __future__ import annotations

import numpy as np
import typing
try:
    import cupy as cp # type: ignore
except (ModuleNotFoundError, ImportError):
    cp = None  # type: ignore

try:
    import few
    from few.utils.geodesic import get_separatrix
    from few.trajectory.inspiral import EMRIInspiral
    from few.utils.constants import YRSID_SI
    few_here = True
except (ModuleNotFoundError, ImportError):
    few = None  # type: ignore
    few_here = False
    YRSID_SI = 365.25 * 24 * 3600  # seconds in a year
    class EMRIInspiral:
        pass  # type: ignore

EPS = 1e-9 # small number to avoid numerical issues in the priors

def get_array_module(x: float | np.ndarray) -> type:
    if isinstance(x, np.ndarray):
        return np
    elif cp is not None and isinstance(x, cp.ndarray):
        return cp
    else:
        raise TypeError("Input must be a numpy or CuPy array.")

def component_mass_coefficients_from_eta(eta: float | np.ndarray, xp=np) -> tuple[np.ndarray, np.ndarray]:
    """
    Coefficients c1, c2 such that m1 = c1 * Mc and m2 = c2 * Mc (m1 >= m2).

    Args:
        eta (ArrayLike): Symmetric mass ratio, in (0, 0.25].
        xp: numpy or cupy.

    Returns:
        tuple[ArrayLike, ArrayLike]: (c1, c2).
    """
    total_over_mc = eta ** (-3 / 5)
    
    # discriminant is (1 - 4 eta)^(1/2), but we clip to avoid NaNs for eta > 0.25 due to floating-point rounding.
    disc = xp.sqrt(xp.clip(1.0 - 4.0 * eta, 0.0, None))

    # m1 = 0.5 * Mc * eta^(-3/5) * (1 + sqrt(1 - 4 eta)), m2 = 0.5 * Mc * eta^(-3/5) * (1 - sqrt(1 - 4 eta))
    return 0.5 * total_over_mc * (1 + disc), 0.5 * total_over_mc * (1 - disc)


def total_mass_mass_ratio_to_component_masses(total_mass: float | np.ndarray, mass_ratio: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert total mass and mass ratio to component masses.

    Args:
        total_mass (float | np.ndarray): Total mass of the binary system.
        mass_ratio (float | np.ndarray): Mass ratio of the binary system. It is assumed that mass_ratio = m1/m2, where m1 >= m2.

    Returns:
        tuple[np.ndarray, np.ndarray]: Component masses m1 and m2.

    Raises:
        ValueError: If mass_ratio is less than 1, since m1 should be greater than or equal to m2.
    """
    if np.any(mass_ratio < 1):
        raise ValueError("Mass ratio must be greater than or equal to 1 (m1 >= m2).")
    
    m2 = total_mass / (1 + mass_ratio)
    m1 = mass_ratio * m2

    assert np.all(m1 >= m2), "Component mass m1 should be greater than or equal to m2."

    return m1, m2

def component_masses_to_total_mass_mass_ratio(m1: float | np.ndarray, m2: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert component masses to total mass and mass ratio.

    Args:
        m1 (float | np.ndarray): Mass of the first component (m1 >= m2).
        m2 (float | np.ndarray): Mass of the second component (m2 <= m1).

    Returns:
        tuple[np.ndarray, np.ndarray]: Total mass and mass ratio.

    Raises:
        ValueError: If m1 is less than m2, since m1 should be greater than or equal to m2.
    """
    if np.any(m1 < m2):
        raise ValueError("Component mass m1 must be greater than or equal to m2.")
    
    total_mass = m1 + m2
    mass_ratio = m1 / m2

    assert np.all(mass_ratio >= 1), "Mass ratio should be greater than or equal to 1 (m1 >= m2)."

    return total_mass, mass_ratio

def chirp_mass_eta_to_component_masses(chirp_mass: float | np.ndarray, eta: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert chirp mass and symmetric mass ratio to total mass and mass ratio.

    Args:
        chirp_mass (float | np.ndarray): Chirp mass of the binary system.
        eta (float | np.ndarray): Symmetric mass ratio of the binary system.

    Returns:
        tuple[np.ndarray, np.ndarray]: Component masses m1 and m2.

    Raises:
        ValueError: If eta is not in the range (0, 0.25], since eta = m1*m2/(m1+m2)^2 and is maximized at 0.25 for equal masses.
    """
    if np.any(eta <= 0) or np.any(eta > 0.25):
        raise ValueError("Symmetric mass ratio eta must be in the range (0, 0.25].")
    
    c1, c2 = component_mass_coefficients_from_eta(eta)
    m1, m2 = c1 * chirp_mass, c2 * chirp_mass

    return m1, m2

def component_masses_to_chirp_mass_eta(m1: float | np.ndarray, m2: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert component masses to chirp mass and symmetric mass ratio.

    Args:
        m1 (float | np.ndarray): Mass of the first component (m1 >= m2).
        m2 (float | np.ndarray): Mass of the second component (m2 <= m1).

    Returns:
        tuple[np.ndarray, np.ndarray]: Chirp mass and symmetric mass ratio.

    Raises:
        ValueError: If m1 is less than m2, since m1 should be greater than or equal to m2.
    """
    if np.any(m1 < m2):
        raise ValueError("Component mass m1 must be greater than or equal to m2.")
    
    total_mass = m1 + m2
    eta = (m1 * m2) / (total_mass ** 2)
    chirp_mass = total_mass * eta ** (3 / 5)

    return chirp_mass, eta

def times_thousands(x: float | np.ndarray) -> np.ndarray:
    """
    Multiply value(s) by 1000. Used for converting from Hz to mHz, Gpc to Mpc, etc.

    Args:
        x (float | np.ndarray | cp.ndarray): Value(s) to be multiplied.

    Returns:
        np.ndarray: Value(s) multiplied by 1000.
    """
    return x * 1e3

def over_thousands(x: float | np.ndarray) -> np.ndarray:
    """
    Divide value(s) by 1000. Used for converting from mHz to Hz, Mpc to Gpc, etc.

    Args:
        x (float | np.ndarray | cp.ndarray): Value(s) to be divided.

    Returns:
        np.ndarray: Value(s) divided by 1000.
    """
    return x * 1e-3

def ten_to_x(x: float | np.ndarray) -> float | np.ndarray:
    """
    Compute 10 raised to the power of x.

    Args:
        x (float | np.ndarray | cp.ndarray): Exponent(s).

    Returns:
        float | np.ndarray: 10 raised to the power of x.
    """
    return 10 ** x

def decouple_spin_sign(a, xI0):
        # Decouple the spin sign from a

        xI0 = np.sign(a) * 1.0  # inclination is either 1 or -1 depending on the sign of a
        a = np.abs(a)  # take the absolute value of a
        return a, xI0

def couple_spin_sign(a, xI0):
    # Couple the spin sign back into a
    a = np.sign(xI0) * a  # restore the sign of a based on xI0
    xI0 = 1.0
    return a, xI0

def evolve_emri_forward(m1: float, m2: float, a: float, p0: float, e0: float, xI: float, Phi_phi: float, Phi_theta: float, Phi_r: float, traj: EMRIInspiral, err: float=1e-11) -> tuple[float, float, float, float, float, float]:
    """
    Map the EMRI parameters back in time from the initial conditions at t=0.

    Args:
        m1 (float): Mass of the primary black hole.
        m2 (float): Mass of the secondary black hole.
        a (float): Spin of the primary black hole.
        p0 (float): Initial semimalatus rectum.
        e0 (float): Initial eccentricity.
        xI (float): Inclination parameter.
        Phi_phi (float): Azimuthal phase.
        Phi_theta (float): Polar phase.
        Phi_r (float): Radial phase.
        traj (EMRIInspiral): Trajectory object containing the evolution information.
        err (float): Error tolerance for the numerical integration.

    Returns:
        tuple[float, float, float, float, float, float]: Initial conditions at t=0 for p0, e0, xI, Phi_phi, Phi_theta, and Phi_r.
    """

    T = 3.0

    t, p_forward, e_forward, xI_forward, Phi_phi_forward, Phi_theta_forward, Phi_r_forward = traj(m1, m2, a, p0, e0, xI, Phi_phi, Phi_theta, Phi_r, T=T, integrate_backwards=False, err=err)

    pf, ef, xIf, Phi_phif, Phi_thetaf, Phi_rf = p_forward[-1], e_forward[-1], xI_forward[-1], Phi_phi_forward[-1], Phi_theta_forward[-1], Phi_r_forward[-1]

    return pf, ef, xIf, Phi_phif, Phi_thetaf, Phi_rf

def evolve_emri_backwards(m1: float, m2: float, a: float, plunge_time: float, ef: float, xI: float, Phi_phi: float, Phi_theta: float, Phi_r: float, traj: EMRIInspiral, err: float=1e-11) -> tuple[float, float, float, float, float, float]:
    """
    Map the EMRI parameters back in time to the initial conditions at t=0.

    Args:
        m1 (float): Mass of the primary black hole.
        m2 (float): Mass of the secondary black hole.
        a (float): Spin of the primary black hole.
        plunge_time (float): Time until plunge in seconds.
        ef (float): Final eccentricity.
        xI (float): Inclination parameter.
        Phi_phi (float): Azimuthal phase.
        Phi_theta (float): Polar phase.
        Phi_r (float): Radial phase.
        traj (EMRIInspiral): Trajectory object containing the evolution information.
        err (float): Error tolerance for the numerical integration.

    Returns:
        tuple[float, float, float, float, float, float]: Initial conditions at t=0 for p0, e0, xI, Phi_phi, Phi_theta, and Phi_r.
    """
    pf = traj.inspiral_generator.func.separatrix_buffer_dist + get_separatrix(a, ef, xI) + 1e-6
    
    plunge_time = plunge_time / YRSID_SI  # convert plunge time from seconds to years
    t_back, p_back, e_back, xI_back, Phi_phi_back, Phi_theta_back, Phi_r_back = traj(m1, m2, a, pf, ef, xI, Phi_phi, Phi_theta, Phi_r, T=plunge_time, integrate_backwards=True, err=err)

    p0, e0, xI0, Phi_phi0, Phi_theta0, Phi_r0 = p_back[0], e_back[0], xI_back[0], Phi_phi_back[0], Phi_theta_back[0], Phi_r_back[0]

    return p0, e0, xI0, Phi_phi0, Phi_theta0, Phi_r0

def evolve_emris_forward(m1: np.ndarray, m2: np.ndarray, a: np.ndarray, p0: np.ndarray, e0: np.ndarray, xI: np.ndarray, Phi_phi: np.ndarray, Phi_theta: np.ndarray, Phi_r: np.ndarray, traj: EMRIInspiral, err: float=1e-11) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Map the EMRI parameters back in time to the initial conditions at t=0 for a batch of sources.

    Args:
        m1 (np.ndarray): Masses of the primary black holes.
        m2 (np.ndarray): Masses of the secondary black holes.
        a (np.ndarray): Spins of the primary black holes.
        plunge_time (np.ndarray): Times until plunge for each source.
        ef (np.ndarray): Final eccentricities for each source.
        xI (np.ndarray): Inclination parameters for each source.
        Phi_phi (np.ndarray): Azimuthal phases for each source.
        Phi_theta (np.ndarray): Polar phases for each source.
        Phi_r (np.ndarray): Radial phases for each source.
        traj (EMRIInspiral): Trajectory object containing the evolution information.
        err (float): Error tolerance for the numerical integration.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]: Initial conditions at t=0 for m1, m2, a, p0, e0, xI0, Phi_phi0, Phi_theta0, and Phi_r0 for each source.
    """
    p_out, e_out, xI_out, Phi_phi_out, Phi_theta_out, Phi_r_out = np.empty_like(m1), np.empty_like(m1), np.empty_like(m1), np.empty_like(m1), np.empty_like(m1), np.empty_like(m1)
    for i in range(len(m1)):
        p_out[i], e_out[i], xI_out[i], Phi_phi_out[i], Phi_theta_out[i], Phi_r_out[i] = evolve_emri_backwards(m1[i], m2[i], a[i], p0[i], e0[i], xI[i], Phi_phi[i], Phi_theta[i], Phi_r[i], traj, err=err)

    return m1, m2, a, p_out, e_out, xI_out, Phi_phi_out, Phi_theta_out, Phi_r_out

def evolve_emris_backwards(m1: np.ndarray, m2: np.ndarray, a: np.ndarray, plunge_time: np.ndarray, ef: np.ndarray, xI: np.ndarray, Phi_phi: np.ndarray, Phi_theta: np.ndarray, Phi_r: np.ndarray, traj: EMRIInspiral, err: float=1e-11) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Map the EMRI parameters back in time to the initial conditions at t=0 for a batch of sources.

    Args:
        m1 (np.ndarray): Masses of the primary black holes.
        m2 (np.ndarray): Masses of the secondary black holes.
        a (np.ndarray): Spins of the primary black holes.
        plunge_time (np.ndarray): Times until plunge for each source.
        ef (np.ndarray): Final eccentricities for each source.
        xI (np.ndarray): Inclination parameters for each source.
        Phi_phi (np.ndarray): Azimuthal phases for each source.
        Phi_theta (np.ndarray): Polar phases for each source.
        Phi_r (np.ndarray): Radial phases for each source.
        traj (EMRIInspiral): Trajectory object containing the evolution information.
        err (float): Error tolerance for the numerical integration.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]: Initial conditions at t=0 for m1, m2, a, p0, e0, xI0, Phi_phi0, Phi_theta0, and Phi_r0 for each source.
    """
    p0_out, e0_out, xI0_out, Phi_phi0_out, Phi_theta0_out, Phi_r0_out = np.empty_like(m1), np.empty_like(m1), np.empty_like(m1), np.empty_like(m1), np.empty_like(m1), np.empty_like(m1)
    for i in range(len(m1)):
        p0_out[i], e0_out[i], xI0_out[i], Phi_phi0_out[i], Phi_theta0_out[i], Phi_r0_out[i] = evolve_emri_backwards(m1[i], m2[i], a[i], plunge_time[i], ef[i], xI[i], Phi_phi[i], Phi_theta[i], Phi_r[i], traj, err=err)

    return m1, m2, a, p0_out, e0_out, xI0_out, Phi_phi0_out, Phi_theta0_out, Phi_r0_out

