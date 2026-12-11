from few.trajectory.inspiral import EMRIInspiral
from few.trajectory.ode import KerrEccEqFlux
from few.utils.constants import YRSID_SI
from ereborpriors.utility import evolve_emris_forward, evolve_emris_backward

import numpy as np
import h5py

ATOL, RTOL = 1e-5, 1e-5
PHASE_ATOL = 1e-3  # radians after a full forward and backward integration
ERR = 1e-8

import time

CATALOG_PATH_LOCAL = "/Volumes/as_storage/mojito/mojito_light_2p5s/catalogues/emri_cat_mojito_lite_processed_MT.hdf5"
CATALOG_PATH_CLUSTER = "/data/asantini/globalfit/MOJITO_DATA/mojito_light_2p5s/catalogues/emri_cat_mojito_lite_processed_MT.hdf5"

parameters = ["PrimaryMassSSBFrame", "SecondaryMassSSBFrame", "PrimarySpinParameter", "SemiLatusRectum", "Eccentricity", "InclinationAngle", "LuminosityDistance", "RightAscension", "Declination", "TimeCoalescenceSSBFrame", "PolarAnglePrimarySpin", "AzimuthalAnglePrimarySpin", "AzimuthalPhase", "PolarPhase", "RadialPhase",]

def read_catalog(catalog_path):
    """
    Read the EMRI catalog from the specified HDF5 file.

    Parameters
    ----------
    catalog_path : str
        Path to the HDF5 file containing the EMRI catalog.

    Returns
    -------
    np.ndarray
        Array of EMRI parameters read from the catalog.
    """
    with h5py.File(catalog_path, 'r') as f:
        params = np.array([[f["Binaries"][param][i] for param in parameters] for i in range(len(f["Binaries"][parameters[0]]))])
    return params

if __name__ == "__main__":
    # Read the EMRI catalog
    try:
        emri_params = read_catalog(CATALOG_PATH_LOCAL)
    except FileNotFoundError:
        emri_params = read_catalog(CATALOG_PATH_CLUSTER)

    traj = EMRIInspiral(func=KerrEccEqFlux, buffer_length=100)


    m1 = emri_params[:, 0]
    m2 = emri_params[:, 1]
    a = emri_params[:, 2]
    p0 = emri_params[:, 3]
    e0 = emri_params[:, 4]
    xI0 = np.cos(emri_params[:, 5])
    Phi_r = emri_params[:, -1]
    Phi_theta = emri_params[:, -2]
    Phi_phi = emri_params[:, -3]

    Phi_r = np.mod(Phi_r, 2 * np.pi)
    Phi_theta = np.mod(Phi_theta, 2 * np.pi)
    Phi_phi = np.mod(Phi_phi, 2 * np.pi)

    m1_f, m2_f, a_f, T_pl, e_f, xI_f, Phi_phi_f, Phi_theta_f, Phi_r_f = evolve_emris_forward(m1, m2, a, p0, e0, xI0, Phi_phi, Phi_theta, Phi_r, traj=traj, err=ERR)
    final_phases = [Phi_phi_f, Phi_theta_f, Phi_r_f]
    m1_b, m2_b, a_b, p0_b, e0_b, xI0_b, Phi_phi_b, Phi_theta_b, Phi_r_b = evolve_emris_backward(
            m1_f, m2_f, a_f, T_pl, e_f, xI_f, *final_phases, traj=traj, err=ERR
        )

    print("Evolving EMRIs forward...")
    tic = time.time()
    m1_f, m2_f, a_f, T_pl, e_f, xI_f, Phi_phi_f, Phi_theta_f, Phi_r_f = evolve_emris_forward(m1, m2, a, p0, e0, xI0, Phi_phi, Phi_theta, Phi_r, traj=traj, err=ERR)
    print(f"Forward evolution took {time.time() - tic:.2f} seconds.")
    # Discard winding numbers just as a periodic MCMC coordinate would.
    final_phases = [Phi_phi_f, Phi_theta_f, Phi_r_f]

    print("Evolving EMRIs backward...")

    tic = time.time()
    m1_b, m2_b, a_b, p0_b, e0_b, xI0_b, Phi_phi_b, Phi_theta_b, Phi_r_b = evolve_emris_backward(
        m1_f, m2_f, a_f, T_pl, e_f, xI_f, *final_phases, traj=traj, err=ERR
    )
    print(f"Backward evolution took {time.time() - tic:.2f} seconds.")
    # Check if the backward evolution recovers the original parameters
    assert np.allclose(m1, m1_b, atol=ATOL, rtol=RTOL), "Primary masses do not match after backward evolution."
    assert np.allclose(m2, m2_b, atol=ATOL, rtol=RTOL), "Secondary masses do not match after backward evolution."
    assert np.allclose(a, a_b, atol=ATOL, rtol=RTOL), "Spin parameters do not match after backward evolution."
    assert np.allclose(p0, p0_b, atol=ATOL, rtol=RTOL), "Semi-latus rectum values do not match after backward evolution. Difference: {}".format(np.abs(p0 - p0_b))
    assert np.allclose(e0, e0_b, atol=ATOL, rtol=RTOL), "Eccentricities do not match after backward evolution. Difference: {}".format(np.abs(e0 - e0_b))
    assert np.allclose(xI0, xI0_b, atol=ATOL, rtol=RTOL), "Inclination angles do not match after backward evolution."

    print(f"Minimum plunge times: {np.min(T_pl):.3f} yr, maximum plunge times: {np.max(T_pl):.3f} yr")
    print(f"Minimum plunge times: {np.min(T_pl * YRSID_SI):.3f} s, maximum plunge times: {np.max(T_pl * YRSID_SI):.3f} s")
    print(f"Minimum eccentricities: {np.min(e_f):.3f}, maximum eccentricities: {np.max(e_f):.3f}")


    for name, initial, recovered in (
        ("Phi_phi", Phi_phi, Phi_phi_b),
        ("Phi_theta", Phi_theta, Phi_theta_b),
        ("Phi_r", Phi_r, Phi_r_b),
    ):
        residual = np.angle(np.exp(1j * (recovered - initial)))
        worst = np.argmax(np.abs(residual))
        print(f"{name} largest residual = {residual[worst]:+.3e} rad (catalogue row {worst})")
        print(f"{name} starting = {initial} rad, recovered = {recovered} rad")
