import streamlit as st
import numpy as np
import astropy.units as u
from astropy.io import ascii
import naima
from naima.plot import color_cycle, marker_cycle
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter
import os
from astropy.constants import c, sigma_sb, h

color_particles = "gray"
color_pion = "C0"
color_brem = "C1"
color_sync = "C3"
color_ic = "C2"

# --- Functions for the slider ---

def dist_axis():
    """
    Define the range of distances in kpc for the slider.
    """
    dist_values_kpc = np.geomspace(0.1, 10, 21)
    ini_dist_values_kpc = dist_values_kpc[int(len(dist_values_kpc)/2)]
    return dist_values_kpc, ini_dist_values_kpc

def p_index_axis():
    """
    Define the range of spectral indices for the slider.
    """
    p_values = np.arange(15,30+1)/10
    p_ini_value = 2
    assert p_ini_value in p_values
    return p_values, p_ini_value

def e_cutoff_axis_GeV():
    """
    Define the range of cutoff energies in GeV for the slider.
    """
    ecut_values_GeV = np.geomspace(10, 1e4, 25)
    ini_ecut_values_GeV = ecut_values_GeV[int(len(ecut_values_GeV)/2)]
    return ecut_values_GeV, ini_ecut_values_GeV

def e_cutoff_axis_TeV():
    """
    Define the range of cutoff energies in TeV for the slider.
    """
    ecut_values_TeV = np.geomspace(10, 1e5, 25)
    ini_ecut_values_TeV = ecut_values_TeV[int(len(ecut_values_TeV)/2)]
    return ecut_values_TeV, ini_ecut_values_TeV

def density_pion_decay_axis():
    """
    Define the range of target densities in cm^-3 in the pion decay model for the slider.
    """
    density_values_cm3 = np.geomspace(10, 1e10, 10)
    ini_density_value_cm3 = 1e8
    assert ini_density_value_cm3 in density_values_cm3
    return density_values_cm3, ini_density_value_cm3

def density_brem_axis():
    """
    Define the range of target densities in cm^-3 in the brem model for the slider.
    """    
    density_values_cm3 = np.geomspace(10, 1e10, 10)
    ini_density_value_cm3 = 1e7
    assert ini_density_value_cm3 in density_values_cm3
    return density_values_cm3, ini_density_value_cm3

def mag_field_sync_axis():
    """
    Define the range of magnetic fields in uGauss in the synchrotron model for the slider.
    """
    values_B_uGauss = np.geomspace(0.1, 1e4, 51)
    ini_value_B_uGauss = 10
    assert ini_value_B_uGauss in values_B_uGauss
    return values_B_uGauss, ini_value_B_uGauss

def mag_field_ssc_axis():
    """
    Define the range of magnetic fields in uGauss in the synchrotron-self-Compton model for the slider.
    """
    values_B_uGauss = np.geomspace(0.1, 1e4, 51)
    ini_value_B_uGauss = 10
    assert ini_value_B_uGauss in values_B_uGauss
    return values_B_uGauss, ini_value_B_uGauss

def photon_field_axis():
    """
    Define the photon fields in the inverse Compton model for the slider. The parameters
    of each photon seed are defined in the get_inverse_compton_sed function.
    """
    photon_field_list = ["CMB", "FIR", "NIR", "Hot star"]
    ini_photon_field = photon_field_list[0]
    return photon_field_list, ini_photon_field

def reset_all_parameters():
    """
    Reset all parameters of the models to their default values.
    """
    _, default_dist = dist_axis()
    _, default_ecut = e_cutoff_axis_GeV()
    _, default_ecut_tev = e_cutoff_axis_TeV()    
    _, default_p = p_index_axis()
    _, default_dens_pion = density_pion_decay_axis()
    _, default_dens_brem = density_brem_axis()
    _, default_B_sync = mag_field_sync_axis()
    _, default_B_ssc = mag_field_ssc_axis()
    _, default_photon_field = photon_field_axis()

    if st.session_state.get("selected_tab") == "Crab Nebula fit":
        st.session_state["dist_crab"] = default_dist
        st.session_state["e_cutoff_crab"] = default_ecut_tev
        st.session_state["B_crab"] = default_B_ssc
        return
    else:
        if st.session_state.active_tab == "Pion Decay":
            st.session_state["dist_pion"] = default_dist
            st.session_state["e_cutoff_pion"] = default_ecut
            st.session_state["p_index_pion"] = default_p
            st.session_state["dens_pion"] = default_dens_pion
        elif st.session_state.active_tab == "Bremsstrahlung":
            st.session_state["dist_brem"] = default_dist
            st.session_state["e_cutoff_brem"] = default_ecut
            st.session_state["p_index_brem"] = default_p
            st.session_state["dens_brem"] = default_dens_brem
        elif st.session_state.active_tab == "Synchrotron":
            st.session_state["dist_sync"] = default_dist
            st.session_state["e_cutoff_sync"] = default_ecut
            st.session_state["p_index_sync"] = default_p
            st.session_state["B_sync"] = default_B_sync
        elif st.session_state.active_tab == "Inverse Compton":
            st.session_state["dist_ic"] = default_dist
            st.session_state["e_cutoff_ic"] = default_ecut
            st.session_state["p_index_ic"] = default_p
            st.session_state["photon_field_ic"] = default_photon_field
        elif st.session_state.active_tab == "Synchrotron-self Compton":
            st.session_state["dist_ssc"] = default_dist
            st.session_state["e_cutoff_ssc"] = default_ecut
            st.session_state["p_index_ssc"] = default_p
            st.session_state["B_ssc"] = default_B_ssc
        return
# --- Functions for the radiative models ---
@st.cache_data
def get_pion_decay_sed(distance_kpc, p, e_cutoff_GeV, n_target_cm3, quantity_type):
    """
    Compute the spectral energy distribution (SED) for neutral pion decay given a 
    certain distance, spectral index p, cutoff energy, and target density.

    Parameters
    ----------
    distance_kpc : float
        Distance to the source in kpc.
    p : float
        Spectral index of the power-law model.
    e_cutoff_GeV : float
        Cutoff energy in GeV.
    n_target_cm3 : float
        Target density in cm^-3.
    quantity_type: str
        Either 'sed' or 'fv'.

    Returns
    -------
    energy_range : np.ndarray
        Energy range in eV.
    y_value : np.ndarray
        Spectral energy distribution in erg cm^-2 s^-1 or flux density in erg cm^-2 s^-1 TeV^-1.
    wp : float
        Total energy in protons above 1 GeV in erg.
    """
    energy_range = np.logspace(8, 13, 50) * u.eV
    distance = distance_kpc * u.kpc  # Assign kpc unit to the distance_kpc variable, hereafter distance
    e_cutoff = e_cutoff_GeV * u.GeV  # Assign GeV unit to the e_cutoff_GeV variable, hereafter e_cutoff
    n_target = n_target_cm3 * u.cm ** -3  # Convert target density to proper unit
    amplitude = 1e36 / u.eV  # Set a normalization value for the spectrum
    e_0 = 1 * u.GeV  # Reference energy of 1 GeV
    part_dist = naima.models.ExponentialCutoffPowerLaw(
        amplitude=amplitude,  # Set the normalization
        e_0=e_0,  # Set the reference energy
        alpha=p,  # Spectral index of particles (determines shape of the power-law model)
        e_cutoff=e_cutoff  # Apply the user-defined cutoff energy
    )
    # Create a pion decay radiation model using the particle distribution and target density
    rad_models = naima.models.PionDecay(particle_distribution=part_dist, nh=n_target)
    
    # Compute the spectral energy distribution (SED) for the given energy range and distance
    if quantity_type=="sed":
        sed = rad_models.sed(photon_energy=energy_range, distance=distance)
        y_value = sed.to(u.Unit("erg cm-2 s-1")).value
    # Compute the differential flux for the given energy range and distance
    elif quantity_type=="fv":
        diff_flux = rad_models.flux(photon_energy=energy_range, distance=distance)
        y_value = (diff_flux*energy_range).to(u.Unit("erg cm-2 s-1 TeV-1")).value
    else:
        raise Exception("Error")

    # Compute the total energy in protons above 1 GeV
    wp = rad_models.compute_Wp(1*u.GeV).to(u.erg).value
    
    return energy_range.value, y_value, wp, amplitude, e_0

@st.cache_data
def get_bremsstrahlung_sed(distance_kpc, p, e_cutoff_GeV, n_medium_cm3, quantity_type):
    """
    Compute the spectral energy distribution (SED) for bremsstrahlung given a 
    certain distance, spectral index p, cutoff energy, and medium density.

    Parameters
    ----------
    distance_kpc : float
        Distance to the source in kpc.
    p : float
        Spectral index of the power-law model.
    e_cutoff_GeV : float
        Cutoff energy in GeV.
    n_medium_cm3 : float
        Target density in cm^-3.
    quantity_type: str
        Either 'sed' or 'fv'.

    Returns
    -------
    energy_range : np.ndarray
        Energy range in eV.
    y_value : np.ndarray
        Spectral energy distribution in erg cm^-2 s^-1 or flux density in erg cm^-2 s^-1 TeV^-1.
    we : float
        Total energy in electrons above 1 GeV in erg.
    """

    energy_range = np.logspace(8, 13, 50) * u.eV
    # Convert input values to astropy units
    distance = distance_kpc * u.kpc
    e_cutoff = e_cutoff_GeV * u.GeV
    n_medium = n_medium_cm3 * u.cm ** -3
    amplitude = 1e31 / u.eV
    e_0 = 100 * u.GeV
    # Define particle distribution with the given cutoff energy
    part_dist = naima.models.ExponentialCutoffPowerLaw(
        amplitude=amplitude,
        e_0=e_0,
        alpha=p,
        e_cutoff=e_cutoff
    )
    rad_models = naima.models.Bremsstrahlung(part_dist, n0=n_medium)
    if quantity_type=="sed":
        sed = rad_models.sed(photon_energy=energy_range, distance=distance)
        y_value = sed.to(u.Unit("erg cm-2 s-1")).value
    elif quantity_type=="fv":
        diff_flux = rad_models.flux(photon_energy=energy_range, distance=distance)
        y_value = (diff_flux*energy_range).to(u.Unit("erg cm-2 s-1 TeV-1")).value
    else:
        raise Exception("Error")
    we = rad_models.compute_We(1*u.GeV).to(u.erg).value
    return energy_range.value, y_value, we, amplitude, e_0

@st.cache_data
def get_synchrotron_sed(distance_kpc, p, e_cutoff_GeV, B_uGauss, quantity_type):
    """
    Compute the spectral energy distribution (SED) for synchrotron radiation given a 
    certain distance, spectral index p, cutoff energy, and magnetic field.

    Parameters
    ----------
    distance_kpc : float
        Distance to the source in kpc.
    p : float
        Spectral index of the power-law model.
    e_cutoff_GeV : float
        Cutoff energy in GeV.
    B_uGauss : float
        Magnetic field in uG.
    quantity_type: str
        Either 'sed' or 'fv'.

    Returns
    -------
    energy_range : np.ndarray
        Energy range in eV.
    y_value : np.ndarray
        Spectral energy distribution in erg cm^-2 s^-1 or flux density in erg cm^-2 s^-1 TeV^-1.
    we : float
        Total energy in electrons above 1 GeV in erg.
    """
    energy_range = np.logspace(-9, 13, 100) * u.eV
    distance = distance_kpc * u.kpc
    e_cutoff = e_cutoff_GeV * u.GeV
    magnetic_field = B_uGauss * u.uG
    amplitude = 1e36 / u.eV
    e_0 = 100 * u.GeV
    part_dist = naima.models.ExponentialCutoffPowerLaw(
        amplitude=amplitude,
        e_0=e_0,
        alpha=p,
        e_cutoff=e_cutoff
    )
    rad_models = naima.models.Synchrotron(part_dist, B=magnetic_field)
    if quantity_type=="sed":
        sed = rad_models.sed(photon_energy=energy_range, distance=distance)
        y_value = sed.to(u.Unit("erg cm-2 s-1")).value
    elif quantity_type=="fv":
        diff_flux = rad_models.flux(photon_energy=energy_range, distance=distance)
        y_value = (diff_flux*energy_range).to(u.Unit("erg cm-2 s-1 TeV-1")).value
    else:
        raise Exception("Error")
    we = rad_models.compute_We(1*u.GeV).to(u.erg).value
    return energy_range.value, y_value, we, amplitude, e_0

@st.cache_data
def get_inverse_compton_sed(distance_kpc, p, e_cutoff_GeV, photon_field, quantity_type):
    """
    Compute the spectral energy distribution (SED) for inverse Compton given a 
    certain distance, spectral index p, cutoff energy, and photon field.

    Parameters
    ----------
    distance_kpc : float
        Distance to the source in kpc.
    p : float
        Spectral index of the power-law model.
    e_cutoff_GeV : float
        Cutoff energy in GeV.
    photon_field : str
        Photon field.
    quantity_type: str
        Either 'sed' or 'fv'.

    Returns
    -------
    energy_range : np.ndarray
        Energy range in eV.
    y_value : np.ndarray
        Spectral energy distribution in erg cm^-2 s^-1 or flux density in erg cm^-2 s^-1 TeV^-1.
    we : float
        Total energy in electrons above 1 GeV in erg.
    """
    energy_range = np.logspace(8, 13, 100) * u.eV
    distance = distance_kpc * u.kpc
    e_cutoff = e_cutoff_GeV * u.GeV
    amplitude = 1e36 / u.eV
    e_0 = 100 * u.GeV
    photon_seed = photon_field  # No conversion needed
    # Define particle distribution with the given cutoff energy
    part_dist = naima.models.ExponentialCutoffPowerLaw(
        amplitude=amplitude,
        e_0=e_0,
        alpha=p,
        e_cutoff=e_cutoff
    )
    # Define additional label for the plot
    if photon_field == "CMB":
        additional_label = "\n($T=2.72$ K, $U_{{\\rm ph}}=0.261$ eV/cm³)"
    elif photon_field == "FIR":
        additional_label = "\n($T=30$ K, $U_{{\\rm ph}}=0.5$ eV/cm³)"
    elif photon_field == "NIR":
        additional_label = "\n($T=3000$ K, $U_{{\\rm ph}}=1$ eV/cm³)"
    elif photon_field == "Hot star":
        Temp=30000 * u.K
        # characteristic_temp=(Temp*k_B).to("eV")
        star_radius=10 * u.Rsun
        radius_process=5000 * u.Rsun
        L=4 * np.pi * sigma_sb * star_radius**2 * Temp**4
        Uph=(L/(4*np.pi*c*radius_process**2)).to("erg cm-3")
        photon_seed=['Hot star', Temp, Uph] 
        additional_label = f"\n($T={Temp.to_value(u.K):1.0f}$ K"+\
                           f", $U_{{\\rm ph}}={Uph.to_value('erg cm-3'):1.3f}$ erg/cm³)"
    else:
        additional_label = ""

    # Create radiation model for Inverse Compton
    rad_models = naima.models.InverseCompton(part_dist, seed_photon_fields=[photon_seed])
    if quantity_type=="sed":
        sed = rad_models.sed(photon_energy=energy_range, distance=distance)
        y_value = sed.to(u.Unit("erg cm-2 s-1")).value
    elif quantity_type=="fv":
        diff_flux = rad_models.flux(photon_energy=energy_range, distance=distance)
        y_value = (diff_flux*energy_range).to(u.Unit("erg cm-2 s-1 TeV-1")).value
    else:
        raise Exception("Error")
    we = rad_models.compute_We(1*u.GeV).to(u.erg).value
    return energy_range.value, y_value, we, amplitude, e_0, additional_label

@st.cache_data
def get_synchrotron_self_compton_sed(distance_kpc, p, e_cutoff_GeV, B_uGauss, quantity_type):
    """
    Compute the spectral energy distribution (SED) for synchrotron-self-compton given a 
    certain distance, spectral index p, cutoff energy, and magnetic field.

    Parameters
    ----------
    distance_kpc : float
        Distance to the source in kpc.
    p : float
        Spectral index of the power-law.
    e_cutoff_GeV : float
        Cutoff energy in GeV.
    B_uGauss : float
        Magnetic field in uG.
    quantity_type: str
        Either 'sed' or 'fv'.

    Returns
    -------
    energy_range : np.ndarray
        Energy range in eV.
    y_value_SYN : np.ndarray
        Spectral energy distribution in erg cm^-2 s^-1 or flux density in erg cm^-2 s^-1 TeV^-1 for synchrotron.
    y_value_IC : np.ndarray
        Spectral energy distribution in erg cm^-2 s^-1 or flux density in erg cm^-2 s^-1 TeV^-1 for IC.
    we : float
        Total energy in electrons above 1 GeV in erg.
    """

    # Define the energy range for the spectrum (from 10^-10 eV to 10^14 eV with 100 points)
    spectrum_energy = np.logspace(-10, 14, 100) * u.eV

    # Convert input values to appropriate astropy units
    distance = distance_kpc * u.kpc
    e_cutoff = e_cutoff_GeV * u.GeV
    amplitude = 1e36 / u.eV
    e_0 = 100 * u.GeV
    B = B_uGauss * u.uG
    
    # Define a particle distribution model using an exponential cutoff power law
    part_dist = naima.models.ExponentialCutoffPowerLaw(
        amplitude=amplitude,
        e_0=e_0,
        alpha=p,
        e_cutoff=e_cutoff
    )
    
    # Compute Synchrotron emission based on the particle distribution and magnetic field
    SYN = naima.models.Synchrotron(part_dist, B=B)
    
    # Define energy array for synchrotron seed photon field
    Esy = np.logspace(-6, 6, 100) * u.eV  # Energy range for synchrotron photons
    Lsy = SYN.flux(Esy, distance=0 * u.cm)  # Compute synchrotron flux at the source

    # Define source radius and compute photon density
    R = 0.01 * u.pc  # Source radius set to 0.01 parsecs
    # The factor 2.24 accounts for geometrical considerations of a uniform spherical emitter
    phn_sy = Lsy / (4 * np.pi * R**2 * c) * 2.24  # Compute seed photon energy density

    # Compute Inverse Compton emission including multiple seed photon fields
    IC = naima.models.InverseCompton(
        part_dist, seed_photon_fields=[['SSC', Esy, phn_sy]]#, 'CMB', 'FIR', 'NIR']
    )

    # Compute SEDs or flux density for both Synchrotron and Inverse Compton
    if quantity_type=="sed":
        sed_IC = IC.sed(photon_energy=spectrum_energy, distance=distance)
        y_value_IC = sed_IC.to(u.Unit("erg cm-2 s-1")).value
    elif quantity_type=="fv":
        diff_flux_IC = IC.flux(photon_energy=spectrum_energy, distance=distance)
        y_value_IC = (diff_flux_IC*spectrum_energy).to(u.Unit("erg cm-2 s-1 TeV-1")).value
    else:
        raise Exception("Error")

    if quantity_type=="sed":
        sed_SYN = SYN.sed(photon_energy=spectrum_energy, distance=distance)
        y_value_SYN = sed_SYN.to(u.Unit("erg cm-2 s-1")).value
    elif quantity_type=="fv":
        diff_flux_SYN = SYN.flux(photon_energy=spectrum_energy, distance=distance)
        y_value_SYN = (diff_flux_SYN*spectrum_energy).to(u.Unit("erg cm-2 s-1 TeV-1")).value
    else:
        raise Exception("Error")

    we = IC.compute_We(1*u.GeV).to(u.erg).value

    return spectrum_energy.value, y_value_SYN, y_value_IC, we, amplitude, e_0

# --- Functions for the Crab Nebula fit by hand ---
@st.cache_data
def load_crab_data():
    """
    Load the Crab Nebula data from the ECSV file.

    Returns
    -------
    data : astropy.table.Table
        Table containing the Crab Nebula data.
    """
    # Asegúrate de que la ruta al archivo sea correcta en tu sistema
    try:
        return ascii.read("./data/CrabNebula/CrabNebula_spectrum.ecsv")
    except:
        return None

@st.cache_data
def get_Crab_synch_ic_sed(dist, e_cut_tev, b_ugauss, quantity_type):
    """
    Compute the spectral energy distribution (SED) for synchrotron-self-compton given a 
    certain distance, cutoff energy, and magnetic field.

    Parameters
    ----------
    dist : float
        Distance to the source in kpc.
    e_cut_tev : float
        Cutoff energy in TeV.
    b_ugauss : float
        Magnetic field in uG.
    quantity_type: str
        Either 'sed' or 'fv'.

    Returns
    -------
    energy_range : np.ndarray
        Energy range in eV.
    y_value_SYN : np.ndarray
        Spectral energy distribution in erg cm^-2 s^-1 or flux density in erg cm^-2 s^-1 TeV^-1 for synchrotron.
    y_value_IC : np.ndarray
        Spectral energy distribution in erg cm^-2 s^-1 or flux density in erg cm^-2 s^-1 TeV^-1 for IC.
    """
    spectrum_energy = np.logspace(-10, 14, 100) * u.eV

    # Definir unidades
    distance = dist * u.kpc
    e_cutoff = e_cut_tev * u.TeV
    B = b_ugauss * u.uG
    
    part_dist = naima.models.ExponentialCutoffBrokenPowerLaw(
        amplitude=3.699e36 / u.eV,  # Amplitude (normalization) for the spectrum
        e_0=1 * u.TeV,  # Reference energy (in TeV)
        e_break=0.265 * u.TeV,  # Break energy in the broken power law
        alpha_1=1.5,  # Spectral index before the break
        alpha_2=3.233,  # Spectral index after the break
        e_cutoff=e_cutoff,  # Apply the user-defined cutoff energy
        beta=2.0,  # Break smoothness factor
    )
    
    # Compute Synchrotron emission based on the particle distribution and magnetic field
    SYN = naima.models.Synchrotron(part_dist, B=B, Eemax=50 * u.PeV, Eemin=0.1 * u.GeV)
    
    # Define an energy array for the synchrotron seed photon field (synchrotron photons)
    Esy = np.logspace(-6, 6, 100) * u.eV
    Lsy = SYN.flux(Esy, distance=0 * u.cm)

    # Define the source radius and calculate the photon energy density for synchrotron seed photons
    R = 2 * u.pc
    phn_sy = Lsy / (4 * np.pi * R**2 * c) * 2.24 

    # Compute Inverse Compton emission considering various seed photon fields (CMB, FIR, NIR, SSC)
    IC = naima.models.InverseCompton(
        part_dist,     
        seed_photon_fields=[
            "CMB",
            ["FIR", 70 * u.K, 0.5 * u.eV / u.cm**3],
            ["NIR", 5000 * u.K, 1 * u.eV / u.cm**3],
            ["SSC", Esy, phn_sy],
        ],
    )

    # Compute SEDs or flux density for both Synchrotron and Inverse Compton
    if quantity_type=="sed":
        sed_IC = IC.sed(photon_energy=spectrum_energy, distance=distance)
        y_value_IC = sed_IC.to(u.Unit("erg cm-2 s-1")).value
    elif quantity_type=="fv":
        diff_flux_IC = IC.flux(photon_energy=spectrum_energy, distance=distance)
        y_value_IC = (diff_flux_IC*spectrum_energy).to(u.Unit("erg cm-2 s-1 eV-1")).value
    else:
        raise Exception("Error")

    if quantity_type=="sed":
        sed_SYN = SYN.sed(photon_energy=spectrum_energy, distance=distance)
        y_value_SYN = sed_SYN.to(u.Unit("erg cm-2 s-1")).value
    elif quantity_type=="fv":
        diff_flux_SYN = SYN.flux(photon_energy=spectrum_energy, distance=distance)
        y_value_SYN = (diff_flux_SYN*spectrum_energy).to(u.Unit("erg cm-2 s-1 eV-1")).value
    else:
        raise Exception("Error")
    
    return spectrum_energy.value, y_value_SYN, y_value_IC


# --- Languages & Translations ---
LANGUAGES = {"Català": "ca", "English": "en"}

if "lang" not in st.session_state:
    st.session_state.lang = "ca"

TRANSLATIONS = {
    "ca": {
        "page_title": "Models de radiació multilongitud d'ona",
        "lang_label": "Idioma",
        "control_panel": "Tauler de control",
        "select_option": "Selecciona una opció:",
        "select_option_help": "Selecciona si vols mostrar diferents processos radiatius o ajustar l'espectre de la Nebulosa del Cranc a ull.",
        "opt_radiative_processes": "Processos radiatius",
        "opt_crab_fit": "Ajust de la Nebulosa del Cranc",
        "powered_by": "amb el suport de",
        "select_option_yaxis": "Seleccioneu quina quantitat voleu representar a l'eix y.",
        "select_option_yaxis_error": "Si us plau, seleccioneu una opció (SED o $F_E$) del botó segmentat!",
        "select_option_yaxis_output": "Opció seleccionada:",

        # Radiative Processes main view
        "rp_title": "Processos radiatius",
        "rp_intro": "Selecciona el procés radiatiu per mostrar la distribució espectral d'energia (SED, erg cm$^{-2}$ s$^{-1}$) o la densitat de flux ($F_E$, erg cm$^{-2}$ s$^{-1}$ TeV$^{-1}$). També pots seleccionar si vols mostrar la distribució d'energia de les partícules.",
        "modifying": "Modificant:",
        "processes": {
            "Synchrotron": "Sincrotró",
            "Inverse Compton": "Compton invers",
            "Synchrotron-self Compton": "Compton invers de sincrotró",
            "Bremsstrahlung": "Bremsstrahlung",
            "Pion Decay": "Desintegració de pions",
        },
        "subheaders": {
            "Synchrotron": "Radiació sincrotró",
            "Inverse Compton": "Radiació Compton invers",
            "Synchrotron-self Compton": "Compton invers de sincrotró",
            "Bremsstrahlung": "Radiació de bremsstrahlung",
            "Pion Decay": "Interaccions protó-protó (desintegració de pions neutres)",
        },

        # Sidebar controls
        "free_params": "Paràmetres lliures per modificar",
        "reset_params": "⟳ Reinicia els paràmetres",
        "fixed_params": "Paràmetres fixos",
        "distance_label": "Distància, $d~(\\rm{kpc})$",
        "distance_help": "Distància fins a la font emissora en kiloparsecs (kpc).",
        "p_index_label": "Índex espectral, $p$",
        "p_index_help": "Índex espectral de la distribució d'energia de les partícules.",
        "ecutoff_label": "E_{\\rm tall}",
        "ecut_gev_help": "Energia de tall de la distribució d'energia de les partícules (energia màxima de les partícules relativistes) en gigaelectronvolts (GeV).",
        "ecut_tev_help": "Energia de tall de la distribució d'energia de les partícules (energia màxima de les partícules relativistes) en teraelectronvolts (TeV).",
        "mag_field_label": "Camp magnètic, $B$ $\\left(\\rm{µG}\\right)$",
        "mag_field_help": "Intensitat del camp magnètic per a la radiació sincrotró en microgauss (µG).",
        "dens_brem_label": "Densitat del medi, $n_{\\rm medium}$ $\\left(\\rm{cm}^{-3}\\right)$",
        "dens_brem_help": "Densitat numèrica del medi per al bremsstrahlung en partícules per centímetre cúbic (cm⁻³).",
        "dens_pion_label": "Densitat del blanc, $n_{\\rm target}$ $\\left(\\rm{cm}^{-3}\\right)$",
        "dens_pion_help": "Densitat numèrica del blanc per a les interaccions protó-protó en partícules per centímetre cúbic (cm⁻³).",
        "photon_seed_label": "Camp de fotons llavor:",
        "photon_seed_help": "Selecciona el tipus de camp de fotons per a la radiació Compton invers.",
        "photon_field_names": {
            "CMB": "CMB",
            "FIR": "FIR",
            "NIR": "NIR",
            "Hot star": "Estrella calenta",
        },

        # Fixed parameters captions
        "fixed_electrons_36": (
            "Distribució d'energia dels electrons relativistes:\n"
            "- Model: llei de potències amb tall exponencial\n"
            "- Amplitud: $10^{36}$ electrons $\\rm{eV}^{-1}$ @ $100~\\rm{GeV}$"
        ),
        "fixed_electrons_31": (
            "Distribució d'energia dels electrons relativistes:\n"
            "- Model: llei de potències amb tall exponencial\n"
            "- Amplitud: $10^{31}$ electrons $\\rm{eV}^{-1}$ @ $100~\\rm{GeV}$"
        ),
        "fixed_protons_36": (
            "Distribució d'energia dels protons relativistes:\n"
            "- Model: llei de potències amb tall exponencial\n"
            "- Amplitud: $10^{36}$ protons $\\rm{eV}^{-1}$ @ $1~\\rm{GeV}$"
        ),
        "fixed_crab": (
            "Distribució d'energia dels electrons relativistes:\n"
            "- Model: llei de potències trencada amb tall exponencial\n"
            "- Amplitud: $3.699 \\times 10^{36}$ electrons $\\rm{eV}^{-1}$ @ $1~\\rm{TeV}$\n"
            "- Energia de trencament: $0.265~\\rm{TeV}$\n"
            "- Índex espectral abans del trencament: $1.5$\n"
            "- Índex espectral després del trencament: $3.233$\n"
            "- Factor de suavitat del trencament: $2.0$"
        ),

        # Toggle & plot labels
        "show_particle_dist": "Mostra la distribució d'energia de les partícules",
        "title_we": "Energia en electrons ($E > 1~\\rm{{GeV}}$): {val:1.1e} erg",
        "title_wp": "Energia en protons ($E > 1~\\rm{{GeV}}$): {val:1.1e} erg",
        "xlabel_energy": "Energia, $E$ (eV)",
        "xlabel_frequency": "Freqüència (Hz)",
        "xlabel_wavelength": "Longitud d'ona (m)",
        "legend_particle_spectrum": "Espectre de partícules",
        "legend_amp_ref": "Amplitud a\nl'energia de referència",
        "legend_cutoff": "Energia de tall",
        "legend_break": "Energia de trencament",
        "legend_photon_seed": "Fotons llavor",
        "legend_distance": "Distància",

        # Expanders, captions & info boxes
        "diagram": "Diagrama",
        "diagram_source": "Font: C. Grupen, Astroparticle Physics, Undergraduate Texts in Physics, Springer (2020), 10.1007/978-3-030-27339-2",
        "image_not_found": "No s'ha trobat la imatge a {img_path}",
        "caption_sync": "Diagrama d'un electró emetent radiació sincrotró en un camp magnètic.",
        "caption_ic": "Diagrama d'un electró dispersant un fotó de baixa energia i transferint-li energia.",
        "caption_brem": "Diagrama d'un electró experimentant bremsstrahlung sobre un nucli.",
        "caption_pion": "Diagrama de les interaccions protó-protó i la posterior desintegració de pions neutres.",
        "ic_seeds_title": "Descripció dels camps de fotons llavor disponibles",
        "ic_seeds_body": (
            "- CMB: Simula el fons còsmic de microones, és a dir, fotons isòtrops amb $T=2.72~\\rm K$ i densitat d'energia de fotons $U_{\\rm ph}=0.261~\\rm eV/cm^{3}$.\n\n"
            "- FIR: Simula l'emissió de pols en l'infraroig llunyà, és a dir, fotons isòtrops amb $T=30~\\rm K$ i densitat d'energia de fotons $U_{\\rm ph}=0.5~\\rm eV/cm^{3}$.\n\n"
            "- NIR: Simula l'emissió estel·lar en l'infraroig proper, és a dir, fotons isòtrops amb $T=3,000~\\rm K$ i densitat d'energia de fotons $U_{\\rm ph}=1~\\rm eV/cm^{3}$.\n\n"
            "- Estrella calenta: Simula els fotons d'una estrella calenta (O-B) al costat d'un objecte compacte en un sistema binari. Detalls específics: fotons amb $T=30,000~\\rm K$ i densitat d'energia de fotons a $5000~R_\\odot$, és a dir, $U_{\\rm ph}=6.1\\times 10^{-3}~\\rm erg/cm^{3}$ $\\left(=3.81\\times 10^{9}~\\rm eV/cm^{3}\\right)$."
        ),
        "brem_info": "Naima considera un medi completament ionitzat amb abundàncies solars. El bremsstrahlung electró-ió és l'únic procés que es considera per sobre de $10~\\rm MeV$.",
        "pion_densities_title": "Densitats numèriques típiques en fonts astrofísiques",
        "pion_densities_body": (
            "Com a referència, a continuació pots trobar algunes densitats numèriques típiques en fonts astrofísiques (de Metzger et al. 2016, MNRAS, 457, 1786):\n\n"
            "- Medi intergalàctic: $n$ ~ $10^{-5}$&ndash;$10^{-4}~\\rm{cm}^{-3}$\n\n"
            "- Restes de supernova (SN): $n$ ~ $1~\\rm{cm}^{-3}$\n\n"
            "- Medi interplanetari: $n$ ~ $1$&ndash;$10~\\rm{cm}^{-3}$\n\n"
            "- Interaccions SNR-núvol: $n$ ~ $10$&ndash;$10^{3}~\\rm{cm}^{-3}$\n\n"
            "- Regions amb objectes estel·lars joves massius: $n$ ~ $10^{3}$&ndash;$10^{6}~\\rm{cm}^{-3}$ (de Bosch-Ramon et al. 2010, A&A, 511, A8)\n\n"
            "- SN de tipus IIn: $n$ ~ $10^{6}$&ndash;$10^{10}~\\rm{cm}^{-3}$\n\n"
            "- Noves: $n$ ~ $10^{8}$&ndash;$10^{11}~\\rm{cm}^{-3}$"
        ),

        # Crab Nebula fit view
        "crab_title": "Ajust multilongitud d'ona de la Nebulosa del Cranc",
        "crab_intro": "Intentem ajustar a mà l'espectre de la Nebulosa del Cranc al llarg de tot l'espectre electromagnètic utilitzant un model de Compton invers de sincrotró (SSC). Pots aconseguir un bon ajust?",
        "crab_info": "El model Compton invers inclou els camps de fotons llavor CMB, FIR, NIR i Compton invers de sincrotró (SSC).",
        "crab_data_not_found": "No s'ha trobat el fitxer de dades de la Nebulosa del Cranc. Comprova la ruta del fitxer.",
    },
    "en": {
        "page_title": "Multiwavelength Radiation Models",
        "lang_label": "Language",
        "control_panel": "Control Panel",
        "select_option": "Select Option:",
        "select_option_help": "Select if you want to display different radiative processes or fit the Crab Nebula spectrum by eye.",
        "opt_radiative_processes": "Radiative Processes",
        "opt_crab_fit": "Crab Nebula fit",
        "powered_by": "powered by",
        "select_option_yaxis": "Select the quantity you want to represent on the y-axis.",
        "select_option_yaxis_error": "Please select one option (SED or $F_E$) from the segmented control",
        "select_option_yaxis_output": "Your selected option:",

        # Radiative Processes main view
        "rp_title": "Radiative Processes",
        "rp_intro": "Select the radiative process to display the spectral energy distribution (SED, erg cm$^{-2}$ s$^{-1}$) or flux density ($F_E$, erg cm$^{-2}$ s$^{-1}$ TeV$^{-1}$). You can also select whether to show the energy distribution of the particles.",
        "modifying": "Modifying:",
        "processes": {
            "Synchrotron": "Synchrotron",
            "Inverse Compton": "Inverse Compton",
            "Synchrotron-self Compton": "Synchrotron-self Compton",
            "Bremsstrahlung": "Bremsstrahlung",
            "Pion Decay": "Pion Decay",
        },
        "subheaders": {
            "Synchrotron": "Synchrotron radiation",
            "Inverse Compton": "Inverse Compton scattering",
            "Synchrotron-self Compton": "Synchrotron-self Compton",
            "Bremsstrahlung": "Bremsstrahlung radiation",
            "Pion Decay": "Proton-Proton Interactions (neutral pion decay)",
        },

        # Sidebar controls
        "free_params": "Free parameters to change",
        "reset_params": "⟳ Reset Parameters",
        "fixed_params": "Fixed parameters",
        "distance_label": "Distance, $d~(\\rm{kpc})$",
        "distance_help": "Distance to the emitting source in kiloparsecs (kpc).",
        "p_index_label": "Spectral Index, $p$",
        "p_index_help": "Spectral index of the particle energy distribution.",
        "ecutoff_label": "E_{\\rm cutoff}",
        "ecut_gev_help": "Cutoff energy of the particle energy distribution (maximum energy of the relativistic particles) in gigaelectronvolts (GeV).",
        "ecut_tev_help": "Cutoff energy of the particle energy distribution (maximum energy of the relativistic particles) in teraelectronvolts (TeV).",
        "mag_field_label": "Magnetic Field, $B$ $\\left(\\rm{µG}\\right)$",
        "mag_field_help": "Magnetic field strength for synchrotron radiation in microgauss (uG).",
        "dens_brem_label": "Medium density, $n_{\\rm medium}$ $\\left(\\rm{cm}^{-3}\\right)$",
        "dens_brem_help": "Medium number density for Bremsstrahlung in particles per cubic centimetre (cm⁻³).",
        "dens_pion_label": "Target density, $n_{\\rm target}$ $\\left(\\rm{cm}^{-3}\\right)$",
        "dens_pion_help": "Target number density for proton-proton interactions in particles per cubic centimetre (cm⁻³).",
        "photon_seed_label": "Photon Seed:",
        "photon_seed_help": "Select the type of photon field for Inverse Compton scattering.",
        "photon_field_names": {
            "CMB": "CMB",
            "FIR": "FIR",
            "NIR": "NIR",
            "Hot star": "Hot star",
        },

        # Fixed parameters captions
        "fixed_electrons_36": (
            "Energy distribution of the relativistic electrons:\n"
            "- Model: Exponential cutoff power law\n"
            "- Amplitude: $10^{36}$ electrons $\\rm{eV}^{-1}$ @ $100~\\rm{GeV}$"
        ),
        "fixed_electrons_31": (
            "Energy distribution of the relativistic electrons:\n"
            "- Model: Exponential cutoff power law\n"
            "- Amplitude: $10^{31}$ electrons $\\rm{eV}^{-1}$ @ $100~\\rm{GeV}$"
        ),
        "fixed_protons_36": (
            "Energy distribution of the relativistic protons:\n"
            "- Model: Exponential cutoff power law\n"
            "- Amplitude: $10^{36}$ protons $\\rm{eV}^{-1}$ @ $1~\\rm{GeV}$"
        ),
        "fixed_crab": (
            "Energy distribution of the relativistic electrons:\n"
            "- Model: Broken power law with exponential cutoff\n"
            "- Amplitude: $3.699 \\times 10^{36}$ electrons $\\rm{eV}^{-1}$ @ $1~\\rm{TeV}$\n"
            "- Energy break: $0.265~\\rm{TeV}$\n"
            "- Spectral index before the break: $1.5$\n"
            "- Spectral index after the break: $3.233$\n"
            "- Break smoothness factor: $2.0$"
        ),

        # Toggle & plot labels
        "show_particle_dist": "Show particle energy distribution",
        "title_we": "Energy in electrons ($E > 1~\\rm{{GeV}}$): {val:1.1e} erg",
        "title_wp": "Energy in protons ($E > 1~\\rm{{GeV}}$): {val:1.1e} erg",
        "xlabel_energy": "Energy, $E$ (eV)",
        "xlabel_frequency": "Frequency (Hz)",
        "xlabel_wavelength": "Wavelength (m)",
        "legend_particle_spectrum": "Particle spectrum",
        "legend_amp_ref": "Amplitude at\nreference energy",
        "legend_cutoff": "Cutoff energy",
        "legend_break": "Energy break",
        "legend_photon_seed": "Photon Seed",
        "legend_distance": "Distance",

        # Expanders, captions & info boxes
        "diagram": "Diagram",
        "diagram_source": "Source: C. Grupen, Astroparticle Physics, Undergraduate Texts in Physics, Springer (2020), 10.1007/978-3-030-27339-2",
        "image_not_found": "Image not found at {img_path}",
        "caption_sync": "Diagram of electron undergoing synchrotron radiation in a magnetic field.",
        "caption_ic": "Diagram of an electron scattering off a low-energy photon and transferring energy to it.",
        "caption_brem": "Diagram of electron undergoing bremsstrahlung on a nucleus.",
        "caption_pion": "Diagram of proton-proton interactions and subsequent neutral pion decay.",
        "ic_seeds_title": "Description of the available photon seeds",
        "ic_seeds_body": (
            "- CMB: Simulates the cosmic microwave background, i.e., isotropic photons with $T=2.72~\\rm K$ and photon energy density $U_{\\rm ph}=0.261~\\rm eV/cm^{3}$.\n\n"
            "- FIR: Simulates the far-infrared dust emission, i.e., isotropic photons with $T=30~\\rm K$ and photon energy density $U_{\\rm ph}=0.5~\\rm eV/cm^{3}$.\n\n"
            "- NIR: Simulates the near-infrared stellar emission, i.e., isotropic photons with $T=3,000~\\rm K$ and photon energy density $U_{\\rm ph}=1~\\rm eV/cm^{3}$.\n\n"
            "- Hot star: Simulates the photons from a hot star (O-B) next to a compact object in a binary system. Specific details: photons with $T=30,000~\\rm K$ and photon energy density at $5000~R_\\odot$, i.e., $U_{\\rm ph}=6.1\\times 10^{-3}~\\rm erg/cm^{3}$ $\\left(=3.81\\times 10^{9}~\\rm eV/cm^{3}\\right)$."
        ),
        "brem_info": "Naima considers a fully ionised medium with solar abundances. Electron-ion bremsstrahlung is the only process that is considered above $10~\\rm MeV$.",
        "pion_densities_title": "Typical number densities in astrophysical sources",
        "pion_densities_body": (
            "For reference, below you can find some typical number densities in astrophysical sources (from Metzger et al. 2016, MNRAS, 457, 1786):\n\n"
            "- Intergalactic medium: $n$ ~ $10^{-5}$&ndash;$10^{-4}~\\rm{cm}^{-3}$\n\n"
            "- Supernova (SN) remnants: $n$ ~ $1~\\rm{cm}^{-3}$\n\n"
            "- Interplanetary medium: $n$ ~ $1$&ndash;$10~\\rm{cm}^{-3}$\n\n"
            "- SNR-cloud interactions: $n$ ~ $10$&ndash;$10^{3}~\\rm{cm}^{-3}$\n\n"
            "- Regions in which there are massive young stellar objects: $n$ ~ $10^{3}$&ndash;$10^{6}~\\rm{cm}^{-3}$ (from Bosch-Ramon et al. 2010, A&A, 511, A8)\n\n"
            "- Type IIn SNe: $n$ ~ $10^{6}$&ndash;$10^{10}~\\rm{cm}^{-3}$\n\n"
            "- Novae: $n$ ~ $10^{8}$&ndash;$10^{11}~\\rm{cm}^{-3}$"
        ),

        # Crab Nebula fit view
        "crab_title": "Crab Nebula Multiwavelength fit",
        "crab_intro": "Let's try to fit by hand the Crab Nebula spectrum across the electromagnetic spectrum using a Synchrotron self-Compton model. Can you obtain a good fit?",
        "crab_info": "The Inverse Compton model includes CMB, FIR, NIR, and Synchrotron self-Compton (SSC) seed fields.",
        "crab_data_not_found": "Crab Nebula data file not found. Please check the file path.",
    },
}

st.set_page_config(page_title=TRANSLATIONS[st.session_state.lang]["page_title"], layout="wide")

# --- General Sidebar Structure ---

# URL oficial del logo de la UB (puedes usar esta o una ruta local "logo_ub.png")
# logo_ub_url = "https://upload.wikimedia.org/wikipedia/commons/e/e6/Logo_Universitat_de_Barcelona.png"
# logo_ub_url = "https://www.iqtc.ub.edu/wp-content/themes/css-grid/img/logo_ub.png"
logo_ub_url = "https://www.ub.edu/portal/documents/6298690/7342921/Logo+Petit.png/c61f1b2f-ca0e-f78f-5f63-a43ffe93ce1f?t=1580137823945"

col1, col2, col3 = st.sidebar.columns([0.1, 1, 0.1])
with col2:
    st.image(logo_ub_url, use_container_width=True)
# Add Facultat de Física
# st.sidebar.markdown("<h3 style='text-align: center;'>Facultat de Física</h3>", unsafe_allow_html=True)

def change_language():
    st.session_state.lang = LANGUAGES[st.session_state.lang_selector]

st.sidebar.selectbox(
    TRANSLATIONS[st.session_state.lang]["lang_label"],
    options=list(LANGUAGES.keys()),
    index=list(LANGUAGES.values()).index(st.session_state.lang),
    key="lang_selector",
    on_change=change_language,
)

t = TRANSLATIONS[st.session_state.lang]

st.sidebar.divider()

st.sidebar.header(t["control_panel"])

# 1. Model Selection. Choose between different radiative processes or fit the Crab Nebula spectrum by eye.
TAB_OPTIONS = ["Radiative Processes", "Crab Nebula fit"]
if "selected_tab" not in st.session_state:
    st.session_state.selected_tab = TAB_OPTIONS[0]

def update_selected_tab():
    st.session_state.selected_tab = st.session_state[f"tab_selection_{st.session_state.lang}"]

tab_selection = st.sidebar.selectbox(
    t["select_option"],
    TAB_OPTIONS,
    index=TAB_OPTIONS.index(st.session_state.selected_tab),
    format_func=lambda x: t["opt_radiative_processes"] if x == "Radiative Processes" else t["opt_crab_fit"],
    key=f"tab_selection_{st.session_state.lang}",
    on_change=update_selected_tab,
    help=t["select_option_help"]
)

st.sidebar.divider() # divider


# --- Main Content Area ---
st.markdown(
    f"""
    <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 5px;">
        <span style="color: #666; font-size: 0.9em;">{t["powered_by"]}</span>
        <strong style="font-size: 1.1em; color: #304C7A;">naima</strong>
        <a href="https://naima.readthedocs.io/en/latest/" target="_blank" style="display: flex; align-items: center; text-decoration: none;">
            <svg height="24" width="24" viewBox="0 0 16 16" style="fill: #24292e;">
                <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"></path>
            </svg>
        </a>
    </div>
    """,
    unsafe_allow_html=True
)

y_axis_options = ["SED", "$F_E$"]
map_yaxis_type={y_axis_options[0]:"sed",y_axis_options[1]:"fv"}

if tab_selection == "Radiative Processes":

    # 2. Initialize the active tab if it doesn't exist
    if "active_tab" not in st.session_state:
        st.session_state.active_tab = "Synchrotron"


    # --- Main area: Buttons for the radiative processes ---
    st.title(t["rp_title"])
    st.markdown(t["rp_intro"])


    # 1. Inject CSS to equalize the height and behavior of the buttons
    st.markdown(
        """
        <style>
        /* Force all buttons to have the same minimum height */
        /* and that the text adjusts if necessary */
        div.stButton > button {
            min-height: 60px;           /* Adjust this value if you want more or less height */
            height: auto;
            padding-top: 10px;
            padding-bottom: 10px;
            line-height: 1.2;
        }
        
        /* Ensure long text does not break the layout */
        div.stButton > button p {
            font-size: 14px;            /* Uniform font size */
            word-wrap: break-word;
        }
        </style>
        """, 
        unsafe_allow_html=True
    )
            
    # Create five columns that will function as buttons
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        if st.button(t["processes"]["Synchrotron"], use_container_width=True):
            st.session_state.active_tab = "Synchrotron"    
    with col2:
        if st.button(t["processes"]["Inverse Compton"], use_container_width=True):
            st.session_state.active_tab = "Inverse Compton"    
    with col3:
        if st.button(t["processes"]["Synchrotron-self Compton"], use_container_width=True):
            st.session_state.active_tab = "Synchrotron-self Compton"    
    with col4:
        if st.button(t["processes"]["Bremsstrahlung"], use_container_width=True):
            st.session_state.active_tab = "Bremsstrahlung"    
    with col5:
        if st.button(t["processes"]["Pion Decay"], use_container_width=True):
            st.session_state.active_tab = "Pion Decay"

    # 3. Dividing line to separate the buttons from the content
    st.divider()

    # --- Sidebar content of the radiative process ---
    # Display the active tab
    st.sidebar.info(f'{t["modifying"]} {t["processes"][st.session_state.active_tab]}')

    st.sidebar.header(t["free_params"])

    # --- Button 1: Synchrotron ---
    if st.session_state.active_tab == "Synchrotron":

        # Botón de Reset específico para esta sección
        st.sidebar.button(t["reset_params"], on_click=reset_all_parameters, use_container_width=True)

        # Distance
        dist_values_kpc, ini_dist_values_kpc = dist_axis()
        distance_kpc = st.sidebar.select_slider(
            t["distance_label"], 
            options=dist_values_kpc,
            value=ini_dist_values_kpc, # Initial value
            format_func=lambda x: f"{x:.2f}", # two decimals
            key="dist_sync",
            help=t["distance_help"]
        )

        # Spectral Index
        p_values, p_ini_value = p_index_axis()
        p_index = st.sidebar.select_slider(
            t["p_index_label"], 
            options=p_values,
            value=p_ini_value, # Initial value
            format_func=lambda x: f"{x:.1f}",
            key="p_index_sync",
            help=t["p_index_help"]
        )    

        # Cutoff
        ecut_values_GeV, ini_ecut_values_GeV = e_cutoff_axis_GeV()
        e_cutoff_GeV = st.sidebar.select_slider(
            # "$E_{\\rm cutoff}~(\\rm{GeV})$"
            f"${t['ecutoff_label']}$ $(\\rm{{GeV}})$",
            options=ecut_values_GeV,
            value=ini_ecut_values_GeV,
            format_func=lambda x: f"{x:.0f}",
            key="e_cutoff_sync",
            help=t["ecut_gev_help"]
        )

        # Magnetic field
        values_B_uGauss, ini_value_B_uGauss = mag_field_sync_axis()
        B_uGauss = st.sidebar.select_slider(
            t["mag_field_label"], 
            options=values_B_uGauss,
            value=ini_value_B_uGauss,
            format_func=lambda x: f"{x:.2e}",
            key="B_sync",
            help=t["mag_field_help"]
        )

        st.sidebar.header(t["fixed_params"])
        
        st.sidebar.caption(t["fixed_electrons_36"])

        # st.sidebar.divider()
        # st.sidebar.write(f"**Current Values:**")
        # st.sidebar.caption(f"Dist: {distance_kpc:.2f} kpc | p: {p_index:.1f}")
        # st.sidebar.caption(f"E_cut: {e_cutoff_GeV:.0f} GeV | B: {B_uGauss:.1e}")

        st.subheader(t["subheaders"]["Synchrotron"])

        y_axis_type = st.segmented_control(
            t["select_option_yaxis"], y_axis_options, selection_mode="single", default="SED"
        )

        yaxis_quantity = map_yaxis_type.get(y_axis_type,None)
        if yaxis_quantity==None:
            st.markdown(t["select_option_yaxis_error"])
            raise Exception(t["select_option_yaxis_error"])
        
        st.markdown(f"{t['select_option_yaxis_output']} {y_axis_type}.")

        bool_show_particle_dist = st.toggle(t["show_particle_dist"], value=False, key=None)

        e_v, s_v, we, amplitude, e_0 = get_synchrotron_sed(distance_kpc, p_index, e_cutoff_GeV, B_uGauss, yaxis_quantity)
        
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.loglog(e_v, s_v, color=color_sync, lw=2, label=f"$d = {distance_kpc:.2f}$ kpc,\n"+\
            f"$p = {p_index:.1f}$,\n"+\
            # f"$E_{{\\rm cutoff}} = {e_cutoff_GeV:.0f}$ GeV,\n"+\
            f"${t['ecutoff_label']} = {e_cutoff_GeV:.0f}$ GeV,\n"+\
            f"$B = {B_uGauss:1.1f}$ µG"
        )
        ax.set_title(t["title_we"].format(val=we))
        ax.set_xlabel(t["xlabel_energy"])
        ax.grid(True, which="both", alpha=0.3)
        if yaxis_quantity=="sed":
            ax.set_ylim(1e-13, 1e-9)
        else:
            ax.set_ylim(1e2, 1e6)            

        # Force to show minor ticks on the x-axis at each decade (logarithmic scale)
        xmin, xmax = ax.get_xlim()
        n_decades = int(np.ceil(np.log10(xmax / xmin))) + 1
        ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=(1.0,), numticks=n_decades))
        ax.xaxis.set_minor_formatter(NullFormatter())

        # Create a secondary x-axis for frequency
        ax_2 = ax.twiny()
        ax_2.set_xscale("log")
        # Convert energy to frequency using ν = E / h
        spectrum_freq_sync = (e_v*u.eV / h).to(u.Hz)
        ax_2.set_xlim(spectrum_freq_sync[0].value, spectrum_freq_sync[-1].value)
        ax_2.set_xlabel(t["xlabel_frequency"])

        fmin, fmax = ax_2.get_xlim()
        n_decades_f = int(np.ceil(np.log10(fmax / fmin))) + 1
        ax_2.xaxis.set_minor_locator(LogLocator(base=10.0, subs=(1.0,), numticks=n_decades_f))
        ax_2.xaxis.set_minor_formatter(NullFormatter())

        if bool_show_particle_dist:
            if yaxis_quantity=="sed":
                ax.set_ylabel("$E^2$ d$\\phi$/d$E$ (erg cm$^{-2}$ s$^{-1}$)", color=color_sync)
            else:
                ax.set_ylabel("$E$ d$\\phi$/d$E$ (erg cm$^{-2}$ s$^{-1}$ TeV$^{-1}$)", color=color_sync)
            ax.tick_params(axis='y', labelcolor=color_sync)
            ax_3 = ax.twinx()
            particle_spectrum=naima.models.ExponentialCutoffPowerLaw.eval(
                e_v * u.eV, 
                amplitude=amplitude, 
                e_0=e_0, 
                alpha=p_index, 
                e_cutoff=e_cutoff_GeV * u.GeV, 
                beta=1
            ).to("eV-1")
            ax_3.plot(
                e_v, 
                (particle_spectrum * (e_v * u.eV)**2).to("eV"),
                color=color_particles,
                label=t["legend_particle_spectrum"],
                ls="--"
            )
            ax_3.scatter(
                e_0.to("eV"), 
                (amplitude*e_0**2).to("eV"),
                color='k',
                label=t["legend_amp_ref"],
                marker="x",
                zorder=100
            )
            dnde_at_cutoff = np.interp(e_cutoff_GeV * 1e9, e_v, particle_spectrum.value)
            ax_3.scatter(
                e_cutoff_GeV * 1e9, 
                (dnde_at_cutoff * (e_cutoff_GeV * 1e9)**2)*u.eV,
                color='k',
                label=t["legend_cutoff"],
                marker="s",
                zorder=100
            )
            ax_3.set_ylabel('$E^2$ d$N$/d$E$ (electrons eV)', color=color_particles)
            ax_3.tick_params(axis='y', labelcolor=color_particles)
            ax_3.set_yscale('log')
            # ax_3.set_ylim([1e18,1e50])
            ax_3.set_ylim([1e55,1e59])

            h1, l1 = ax.get_legend_handles_labels()
            leg1 = ax_3.legend(h1, l1, loc="upper left", title=t["processes"]["Synchrotron"])
            ax_3.add_artist(leg1)
            # Keep the second legend on ax_3 so it stays also above
            ax_3.legend(loc='lower right')
        else:
            if yaxis_quantity=="sed":
                ax.set_ylabel("$E^2$ d$\\phi$/d$E$ (erg cm$^{-2}$ s$^{-1}$)")
            else:
                ax.set_ylabel("$E$ d$\\phi$/d$E$ (erg cm$^{-2}$ s$^{-1}$ TeV$^{-1}$)")
            ax.legend(loc="best", title=t["processes"]["Synchrotron"])

        st.pyplot(fig)

        with st.expander(t["diagram"]):
            # Ruta de la imagen
            img_path = "data/images/synchrotron.png"
            # Verificamos si el archivo existe para evitar errores
            if os.path.exists(img_path):
                st.image(
                    img_path, 
                    caption=t["caption_sync"], 
                    width=500#use_container_width=True
                )
                st.markdown(t["diagram_source"])            
            else:
                st.error(t["image_not_found"].format(img_path=img_path))            

        # st.info("""
        #     - Can you identify the absorbed component of the synchrotron emission?
        #     - What is the spectral index of the emission in the optically thin energies? What about in the optically thick?
        # """)



    # --- Button 2: Inverse Compton ---
    if st.session_state.active_tab == "Inverse Compton":

        # Botón de Reset específico para esta sección
        st.sidebar.button(t["reset_params"], on_click=reset_all_parameters, use_container_width=True)

        # Distance
        dist_values_kpc, ini_dist_values_kpc = dist_axis()
        distance_kpc = st.sidebar.select_slider(
            t["distance_label"], 
            options=dist_values_kpc,
            value=ini_dist_values_kpc, # Initial value
            format_func=lambda x: f"{x:.2f}", # Two decimals
            key="dist_ic",
            help=t["distance_help"]
        )

        # Spectral Index
        p_values, p_ini_value = p_index_axis()
        p_index = st.sidebar.select_slider(
            t["p_index_label"], 
            options=p_values,
            value=p_ini_value, # Initial value
            format_func=lambda x: f"{x:.1f}",
            key="p_index_ic",
            help=t["p_index_help"]
        )    

        # Cutoff
        ecut_values_GeV, ini_ecut_values_GeV = e_cutoff_axis_GeV()
        e_cutoff_GeV = st.sidebar.select_slider(
            # "$E_{\\rm cutoff}~(\\rm{GeV})$", 
            f"${t['ecutoff_label']}$ $(\\rm{{GeV}})$",
            options=ecut_values_GeV,
            value=ini_ecut_values_GeV,
            format_func=lambda x: f"{x:.0f}",
            key="e_cutoff_ic",
            help=t["ecut_gev_help"]
        )

        # Photon field
        photon_field = st.sidebar.selectbox(
            label=t["photon_seed_label"],
            options=['CMB', 'FIR', 'NIR', 'Hot star'],
            index=0,  # Corresponde a 'CMB' (el valor por defecto)
            format_func=lambda x: t["photon_field_names"][x],
            key="photon_field_ic",
            help=t["photon_seed_help"]
        )

        st.sidebar.header(t["fixed_params"])
        st.sidebar.caption(t["fixed_electrons_36"])

        # st.sidebar.divider()
        # st.sidebar.write(f"**Current Values:**")
        # st.sidebar.caption(f"Dist: {distance_kpc:.2f} kpc | p: {p_index:.1f}")
        # st.sidebar.caption(f"E_cut: {e_cutoff_GeV:.0f} GeV | Photon field: {photon_field}")


        st.subheader(t["subheaders"]["Inverse Compton"])

        y_axis_type = st.segmented_control(
            t["select_option_yaxis"], y_axis_options, selection_mode="single", default="SED"
        )

        yaxis_quantity = map_yaxis_type.get(y_axis_type,None)
        if yaxis_quantity==None:
            st.markdown(t["select_option_yaxis_error"])
            raise Exception(t["select_option_yaxis_error"])
        
        st.markdown(f"{t['select_option_yaxis_output']} {y_axis_type}.")

        bool_show_particle_dist = st.toggle(t["show_particle_dist"], value=False, key=None)

        e_v2, s_v2, we, amplitude, e_0, additional_label = get_inverse_compton_sed(distance_kpc, p_index, e_cutoff_GeV, photon_field, yaxis_quantity)
        
        fig2, ax2 = plt.subplots(figsize=(9, 5))
        ax2.loglog(e_v2, s_v2, color=color_ic, lw=2, 
            label=f"$d = {distance_kpc:.2f}$ kpc,\n"+\
            f"${t['ecutoff_label']} = {e_cutoff_GeV:.0f}$ GeV,\n"+\
            f'{t["legend_photon_seed"]} = {t["photon_field_names"][photon_field]}{additional_label}'
        )

        ax2.set_title(t["title_we"].format(val=we))
        ax2.set_xlabel(t["xlabel_energy"])
        ax2.grid(True, which="both", alpha=0.3)
        if yaxis_quantity=="sed":
            ax2.set_ylim(1e-13, 1e-9)
        else:
            ax2.set_ylim(1e-10, 1e-6)            

        if bool_show_particle_dist:
            if yaxis_quantity=="sed":
                ax2.set_ylabel("$E^2$ d$\\phi$/d$E$ (erg cm$^{-2}$ s$^{-1}$)", color=color_ic)
            else:
                ax2.set_ylabel("$E$ d$\\phi$/d$E$ (erg cm$^{-2}$ s$^{-1}$ TeV$^{-1}$)", color=color_ic)

            ax2.tick_params(axis='y', labelcolor=color_ic)
            ax2_2 = ax2.twinx()
            particle_spectrum=naima.models.ExponentialCutoffPowerLaw.eval(
                e_v2 * u.eV, 
                amplitude=amplitude,
                e_0=e_0,
                alpha=p_index, 
                e_cutoff=e_cutoff_GeV * u.GeV, 
                beta=1
            ).to("eV-1")
            ax2_2.plot(
                e_v2 * u.eV, 
                (particle_spectrum * (e_v2 * u.eV)**2).to("eV"),
                color=color_particles,
                label=t["legend_particle_spectrum"],
                ls="--"
            )
            ax2_2.scatter(
                e_0.to("eV"), 
                (amplitude * e_0**2).to("eV"),
                color='k',
                label=t["legend_amp_ref"],
                marker="x",
                zorder=100
            )
            dnde_at_cutoff = np.interp(e_cutoff_GeV * 1e9, e_v2, particle_spectrum.value)
            ax2_2.scatter(
                e_cutoff_GeV * 1e9, 
                (dnde_at_cutoff * (e_cutoff_GeV * 1e9)**2)*u.eV,
                color='k',
                label=t["legend_cutoff"],
                marker="s",
                zorder=100
            )
            ax2_2.set_ylabel('$E^2$ d$N$/d$E$ (electrons eV)', color=color_particles)
            ax2_2.tick_params(axis='y', labelcolor=color_particles)
            ax2_2.set_yscale('log')
            # ax2_2.set_ylim([1e18,1e50])
            ax2_2.set_ylim([1e55,1e59])

            h2, l2 = ax2.get_legend_handles_labels()
            leg2 = ax2_2.legend(h2, l2, title=t["processes"]["Inverse Compton"])
            ax2_2.add_artist(leg2)
            # Keep the second legend on ax_3 so it stays also above
            ax2_2.legend(loc='lower right')
        else:
            ax2.legend(title=t["processes"]["Inverse Compton"])
            if yaxis_quantity=="sed":
                ax2.set_ylabel("$E^2$ d$\\phi$/d$E$ (erg cm$^{-2}$ s$^{-1}$)")
            else:
                ax2.set_ylabel("$E$ d$\\phi$/d$E$ (erg cm$^{-2}$ s$^{-1}$ TeV$^{-1}$)")

        st.pyplot(fig2)

        with st.expander(t["diagram"]):
            # Ruta de la imagen
            img_path = "data/images/ic.png"
            # Verificamos si el archivo existe para evitar errores
            if os.path.exists(img_path):
                st.image(
                    img_path, 
                    caption=t["caption_ic"], 
                    width=500#use_container_width=True
                )
                st.markdown(t["diagram_source"])
            else:
                st.error(t["image_not_found"].format(img_path=img_path))            

        with st.expander(t["ic_seeds_title"]):
            st.markdown(t["ic_seeds_body"])        


    # --- Button 3: Synchrotron-self Compton ---
    if st.session_state.active_tab == "Synchrotron-self Compton":

        # Botón de Reset específico para esta sección
        st.sidebar.button(t["reset_params"], on_click=reset_all_parameters, use_container_width=True)

        # Distance
        dist_values_kpc, ini_dist_values_kpc = dist_axis()
        distance_kpc = st.sidebar.select_slider(
            t["distance_label"], 
            options=dist_values_kpc,
            value=ini_dist_values_kpc, # Initial value
            format_func=lambda x: f"{x:.2f}", # Two decimals
            key="dist_ssc",
            help=t["distance_help"]
        )

        # Spectral Index
        p_values, p_ini_value = p_index_axis()
        p_index = st.sidebar.select_slider(
            t["p_index_label"], 
            options=p_values,
            value=p_ini_value, # Initial value
            format_func=lambda x: f"{x:.1f}",
            key="p_index_ssc",
            help=t["p_index_help"]
        )    

        # Cutoff
        ecut_values_GeV, ini_ecut_values_GeV = e_cutoff_axis_GeV()
        e_cutoff_GeV = st.sidebar.select_slider(
            # "$E_{\\rm cutoff}~(\\rm{GeV})$", 
            f"${t['ecutoff_label']}$ $(\\rm{{GeV}})$",
            options=ecut_values_GeV,
            value=ini_ecut_values_GeV,
            format_func=lambda x: f"{x:.0f}",
            key="e_cutoff_ssc",
            help=t["ecut_gev_help"]
        )

        # Magnetic field
        values_B_uGauss, ini_value_B_uGauss = mag_field_ssc_axis()
        B_uGauss = st.sidebar.select_slider(
            t["mag_field_label"], 
            options=values_B_uGauss,
            value=ini_value_B_uGauss,
            format_func=lambda x: f"{x:.2e}",
            key="B_ssc",
            help=t["mag_field_help"]
        )

        st.sidebar.header(t["fixed_params"])
        st.sidebar.caption(t["fixed_electrons_36"])

        # st.sidebar.divider()
        # st.sidebar.write(f"**Current Values:**")
        # st.sidebar.caption(f"Dist: {distance_kpc:.2f} kpc | p: {p_index:.1f}")
        # st.sidebar.caption(f"E_cut: {e_cutoff_GeV:.0f} GeV | n: {dens_val:.1e}")


        st.subheader(t["subheaders"]["Synchrotron-self Compton"])

        y_axis_type = st.segmented_control(
            t["select_option_yaxis"], y_axis_options, selection_mode="single", default="SED"
        )

        yaxis_quantity = map_yaxis_type.get(y_axis_type,None)
        if yaxis_quantity==None:
            st.markdown(t["select_option_yaxis_error"])
            raise Exception(t["select_option_yaxis_error"])
        
        st.markdown(f"{t['select_option_yaxis_output']} {y_axis_type}.")

        bool_show_particle_dist = st.toggle(t["show_particle_dist"], value=False, key=None)

        e_v3, s_v3_sync, s_v3_ic, we_v3, amplitude, e_0 = get_synchrotron_self_compton_sed(distance_kpc, p_index, e_cutoff_GeV, B_uGauss, yaxis_quantity)
        
        fig3, ax3 = plt.subplots(figsize=(9, 5))
        ax3.loglog(e_v3, s_v3_sync, color=color_sync, lw=2, label=t["processes"]["Synchrotron"])
        ax3.loglog(e_v3, s_v3_ic, color=color_ic, lw=2, label=t["processes"]["Inverse Compton"])
        ax3.set_title(t["title_we"].format(val=we_v3))
        ax3.set_xlabel(t["xlabel_energy"])
        ax3.grid(True, which="both", alpha=0.3)
        if yaxis_quantity=="sed":
            ax3.set_ylim(1e-13, 1e-6)
        else:
            # ax3.set_ylim(1e-23, 1e-6)
            ax3.set_ylim(1e-11, 1e6)
            
            ymin, ymax = ax3.get_ylim()
            n_decades = int(np.ceil(np.log10(ymax / ymin))) + 1
            ax3.yaxis.set_minor_locator(LogLocator(base=10.0, subs=(1.0,), numticks=n_decades))
            ax3.yaxis.set_minor_formatter(NullFormatter())


        # Force to show minor ticks on the x-axis at each decade (logarithmic scale)
        xmin, xmax = ax3.get_xlim()
        n_decades = int(np.ceil(np.log10(xmax / xmin))) + 1
        ax3.xaxis.set_minor_locator(LogLocator(base=10.0, subs=(1.0,), numticks=n_decades))
        ax3.xaxis.set_minor_formatter(NullFormatter())

        # Create a secondary x-axis for frequency
        ax3_2 = ax3.twiny()
        ax3_2.set_xscale("log")
        # Convert energy to frequency using ν = E / h
        spectrum_freq_SSC = (e_v3*u.eV / h).to(u.Hz)
        ax3_2.set_xlim(spectrum_freq_SSC[0].value, spectrum_freq_SSC[-1].value)
        ax3_2.set_xlabel(t["xlabel_frequency"])

        fmin, fmax = ax3_2.get_xlim()
        n_decades_f = int(np.ceil(np.log10(fmax / fmin))) + 1
        ax3_2.xaxis.set_minor_locator(LogLocator(base=10.0, subs=(1.0,), numticks=n_decades_f))
        ax3_2.xaxis.set_minor_formatter(NullFormatter())

        if bool_show_particle_dist:
            if yaxis_quantity=="sed":
                ax3.set_ylabel("$E^2$ d$\\phi$/d$E$ (erg cm$^{-2}$ s$^{-1}$)", color=color_ic)
            else:
                ax3.set_ylabel("$E$ d$\\phi$/d$E$ (erg cm$^{-2}$ s$^{-1}$ TeV$^{-1}$)", color=color_ic)        
            ax3.tick_params(axis='y', labelcolor=color_sync)
            ax3_3 = ax3.twinx()
            particle_spectrum=naima.models.ExponentialCutoffPowerLaw.eval(
                e_v3 * u.eV, 
                amplitude=amplitude,
                e_0=e_0,
                alpha=p_index, 
                e_cutoff=e_cutoff_GeV * u.GeV, 
                beta=1
            ).to("eV-1")
            ax3_3.plot(
                e_v3, 
                (particle_spectrum * (e_v3 * u.eV)**2).to("eV"),
                color=color_particles,
                label=t["legend_particle_spectrum"],
                ls="--"
            )
            ax3_3.scatter(
                e_0.to("eV"), 
                (amplitude * e_0**2).to("eV"),
                color='k',
                label=t["legend_amp_ref"],
                marker="x",
                zorder=100
            )
            dnde_at_cutoff = np.interp(e_cutoff_GeV * 1e9, e_v3, particle_spectrum.value)
            ax3_3.scatter(
                e_cutoff_GeV * 1e9, 
                (dnde_at_cutoff * (e_cutoff_GeV * 1e9)**2)*u.eV,
                color='k',
                label=t["legend_cutoff"],
                marker="s",
                zorder=100
            )
            ax3_3.set_ylabel('$E^2$ d$N$/d$E$ (electrons eV)', color=color_particles)
            ax3_3.tick_params(axis='y', labelcolor=color_particles)
            ax3_3.set_yscale('log')
            # ax3_3.set_ylim([1e18,1e50])
            ax3_3.set_ylim([1e53,1e60])            

            h1, l1 = ax3.get_legend_handles_labels()
            leg1 = ax3_3.legend(
                h1, l1,
                title=f"$d = {distance_kpc:.2f}$ kpc,\n"
                f"$p = {p_index:.1f}$,\n"
                f"${t['ecutoff_label']} = {e_cutoff_GeV:.0f}$ GeV,\n"
                f"$B = {B_uGauss:.1f}$ µG",
                loc="upper left"
            )
            ax3_3.add_artist(leg1)
            # Keep the second legend on ax_3 so it stays also above
            ax3_3.legend(loc='lower right')
        else:            
            if yaxis_quantity=="sed":
                ax3.set_ylabel("$E^2$ d$\\phi$/d$E$ (erg cm$^{-2}$ s$^{-1}$)")
            else:
                ax3.set_ylabel("$E$ d$\\phi$/d$E$ (erg cm$^{-2}$ s$^{-1}$ TeV$^{-1}$)")

            ax3.legend(
                title=f"$d = {distance_kpc:.2f}$ kpc,\n"
                f"$p = {p_index:.1f}$,\n"
                f"${t['ecutoff_label']} = {e_cutoff_GeV:.0f}$ GeV,\n"
                f"$B = {B_uGauss:.1f}$ µG",
                loc="best"
            )
        st.pyplot(fig3)

    # --- Button 4: Bremsstrahlung ---
    if st.session_state.active_tab == "Bremsstrahlung":

        # Botón de Reset específico para esta sección
        st.sidebar.button(t["reset_params"], on_click=reset_all_parameters, use_container_width=True)

        # Distance
        dist_values_kpc, ini_dist_values_kpc = dist_axis()
        distance_kpc = st.sidebar.select_slider(
            t["distance_label"], 
            options=dist_values_kpc,
            value=ini_dist_values_kpc, # Initial value
            format_func=lambda x: f"{x:.2f}", # Two decimals
            key="dist_brem",
            help=t["distance_help"]
        )

        # Spectral Index
        p_values, p_ini_value = p_index_axis()
        p_index = st.sidebar.select_slider(
            t["p_index_label"], 
            options=p_values,
            value=p_ini_value, # Initial value
            format_func=lambda x: f"{x:.1f}",
            key="p_index_brem",
            help=t["p_index_help"]
        )    

        # Cutoff
        ecut_values_GeV, ini_ecut_values_GeV = e_cutoff_axis_GeV()
        e_cutoff_GeV = st.sidebar.select_slider(
            # "$E_{\\rm cutoff}~(\\rm{GeV})$", 
            f"${t['ecutoff_label']}$ $(\\rm{{GeV}})$",
            options=ecut_values_GeV,
            value=ini_ecut_values_GeV,
            format_func=lambda x: f"{x:.0f}",
            key="e_cutoff_brem",
            help=t["ecut_gev_help"]
        )

        # Density
        values_dens_brems, ini_value_dens_brems = density_brem_axis()
        n_medium_cm3 = st.sidebar.select_slider(
            t["dens_brem_label"], 
            options=values_dens_brems,
            value=ini_value_dens_brems,
            format_func=lambda x: f"{x:.2e}",
            key="dens_brem",
            help=t["dens_brem_help"]
        )

        st.sidebar.header(t["fixed_params"])
        st.sidebar.caption(t["fixed_electrons_31"])

        # st.sidebar.write(f"**Current Values:**")
        # st.sidebar.caption(f"Dist: {distance_kpc:.2f} kpc | p: {p_index:.1f}")
        # st.sidebar.caption(f"E_cut: {e_cutoff_GeV:.0f} GeV | n: {n_medium_cm3:.1e}")

        st.subheader(t["subheaders"]["Bremsstrahlung"])

        y_axis_type = st.segmented_control(
            t["select_option_yaxis"], y_axis_options, selection_mode="single", default="SED"
        )

        yaxis_quantity = map_yaxis_type.get(y_axis_type,None)
        if yaxis_quantity==None:
            st.markdown(t["select_option_yaxis_error"])
            raise Exception(t["select_option_yaxis_error"])
        
        st.markdown(f"{t['select_option_yaxis_output']} {y_axis_type}.")

        bool_show_particle_dist = st.toggle(t["show_particle_dist"], value=False, key=None)

        e_v4, s_v4, we, amplitude, e_0 = get_bremsstrahlung_sed(distance_kpc, p_index, e_cutoff_GeV, n_medium_cm3, yaxis_quantity)
        
        fig4, ax4 = plt.subplots(figsize=(9, 5))
        ax4.loglog(e_v4, s_v4, color=color_brem, lw=2, label=f"$d = {distance_kpc:.2f}$ kpc,\n"+\
            f"$p = {p_index:.1f}$,\n"+\
            f"${t['ecutoff_label']} = {e_cutoff_GeV:.0f}$ GeV,\n"+\
            f"$n_{{\\rm medium}} = {n_medium_cm3:.1e}$ cm$^{{-3}}$"
        )

        ax4.set_title(t["title_we"].format(val=we))
        ax4.set_xlabel(t["xlabel_energy"])
        ax4.grid(True, which="both", alpha=0.3)
        if yaxis_quantity=="sed":
            ax4.set_ylim(1e-13, 1e-9)
        else:
            ax4.set_ylim(1e-10, 1e-6)            

        if bool_show_particle_dist:
            if yaxis_quantity=="sed":
                ax4.set_ylabel("$E^2$ d$\\phi$/d$E$ (erg cm$^{-2}$ s$^{-1}$)", color=color_brem)
            else:
                ax4.set_ylabel("$E$ d$\\phi$/d$E$ (erg cm$^{-2}$ s$^{-1}$ TeV$^{-1}$)", color=color_brem)
            ax4.tick_params(axis='y', labelcolor=color_brem)
            ax4_2 = ax4.twinx()
            particle_spectrum=naima.models.ExponentialCutoffPowerLaw.eval(
                e_v4 * u.eV, 
                amplitude=amplitude, 
                e_0=e_0, 
                alpha=p_index, 
                e_cutoff=e_cutoff_GeV * u.GeV, 
                beta=1
            ).to("eV-1")
            ax4_2.plot(
                e_v4, 
                (particle_spectrum * (e_v4 * u.eV)**2).to("eV"),
                color=color_particles,
                label=t["legend_particle_spectrum"],
                ls="--"
            )
            ax4_2.scatter(
                e_0.to("eV"), 
                (amplitude * e_0**2).to("eV"),
                color='k',
                label=t["legend_amp_ref"],
                marker="x",
                zorder=100
            )
            dnde_at_cutoff = np.interp(e_cutoff_GeV * 1e9, e_v4, particle_spectrum.value)
            ax4_2.scatter(
                e_cutoff_GeV * 1e9, 
                (dnde_at_cutoff * (e_cutoff_GeV * 1e9)**2)*u.eV,
                color='k',
                label=t["legend_cutoff"],
                marker="s",
                zorder=100
            )
            ax4_2.set_ylabel('$E^2$ d$N$/d$E$ (electrons eV)', color=color_particles)
            ax4_2.tick_params(axis='y', labelcolor=color_particles)
            ax4_2.set_yscale('log')
            # ax4_2.set_ylim([1e8,1e40])
            ax4_2.set_ylim([1e50,1e54])            

            h1, l1 = ax4.get_legend_handles_labels()
            leg1 = ax4_2.legend(h1, l1, title=t["processes"]["Bremsstrahlung"])
            ax4_2.add_artist(leg1)
            # Keep the second legend on ax_3 so it stays also above
            ax4_2.legend(loc='lower right')
        else:
            ax4.legend(title=t["processes"]["Bremsstrahlung"])
            if yaxis_quantity=="sed":
                ax4.set_ylabel("$E^2$ d$\\phi$/d$E$ (erg cm$^{-2}$ s$^{-1}$)")
            else:
                ax4.set_ylabel("$E$ d$\\phi$/d$E$ (erg cm$^{-2}$ s$^{-1}$ TeV$^{-1}$)")

        st.pyplot(fig4)

        with st.expander(t["diagram"]):
            # Ruta de la imagen
            img_path = "data/images/bremsstrahlung.png"
            # Verificamos si el archivo existe para evitar errores
            if os.path.exists(img_path):
                st.image(
                    img_path, 
                    caption=t["caption_brem"], 
                    width=500#use_container_width=True
                )
                st.markdown(t["diagram_source"])
            else:
                st.error(t["image_not_found"].format(img_path=img_path))            

        st.info(t["brem_info"])


    # --- Button 5: Pion Decay ---
    if st.session_state.active_tab == "Pion Decay":

        # Botón de Reset específico para esta sección
        st.sidebar.button(t["reset_params"], on_click=reset_all_parameters, use_container_width=True)

        # Distance
        dist_values_kpc, ini_dist_values_kpc = dist_axis()
        distance_kpc = st.sidebar.select_slider(
            t["distance_label"], 
            options=dist_values_kpc,
            value=ini_dist_values_kpc, # Initial value
            format_func=lambda x: f"{x:.2f}", # Two decimals
            key="dist_pion",
            help=t["distance_help"]
        )

        # Spectral Index
        p_values, p_ini_value = p_index_axis()
        p_index = st.sidebar.select_slider(
            t["p_index_label"], 
            options=p_values,
            value=p_ini_value, # Initial value
            format_func=lambda x: f"{x:.1f}",
            key="p_index_pion",
            help=t["p_index_help"]
        )    

        # Cutoff
        ecut_values_GeV, ini_ecut_values_GeV = e_cutoff_axis_GeV()
        e_cutoff_GeV = st.sidebar.select_slider(
            # "$E_{\\rm cutoff}~(\\rm{GeV})$", 
            f"${t['ecutoff_label']}$ $(\\rm{{GeV}})$",
            options=ecut_values_GeV,
            value=ini_ecut_values_GeV,
            format_func=lambda x: f"{x:.0f}",
            key="e_cutoff_pion",
            help=t["ecut_gev_help"]
        )

        # Density
        density_values_cm3, ini_density_values_cm3 = density_pion_decay_axis()
        n_target_cm3 = st.sidebar.select_slider(
            t["dens_pion_label"], 
            options=density_values_cm3,
            value=ini_density_values_cm3,
            format_func=lambda x: f"{x:.2e}",
            key="dens_pion",
            help=t["dens_pion_help"]
        )

        st.sidebar.header(t["fixed_params"])
        st.sidebar.caption(t["fixed_protons_36"])

        # st.sidebar.divider()
        # st.sidebar.write(f"**Current Values:**")
        # st.sidebar.caption(f"Dist: {distance_kpc:.2f} kpc | p: {p_index:.1f}")
        # st.sidebar.caption(f"E_cut: {e_cutoff_GeV:.0f} GeV | n: {n_target_cm3:.1e}")

        st.subheader(t["subheaders"]["Pion Decay"])
        # st.write(f"Valor seleccionado: {n_target_cm3:.4f}")

        y_axis_type = st.segmented_control(
            t["select_option_yaxis"], y_axis_options, selection_mode="single", default="SED"
        )

        yaxis_quantity = map_yaxis_type.get(y_axis_type,None)
        if yaxis_quantity==None:
            st.markdown(t["select_option_yaxis_error"])
            raise Exception(t["select_option_yaxis_error"])
        
        st.markdown(f"{t['select_option_yaxis_output']} {y_axis_type}.")


        bool_show_particle_dist = st.toggle(t["show_particle_dist"], value=False, key=None)

        e_v5, s_v5, wp, amplitude, e_0 = get_pion_decay_sed(distance_kpc, p_index, e_cutoff_GeV, n_target_cm3, yaxis_quantity)
        
        fig5, ax5 = plt.subplots(figsize=(9, 5))
        ax5.loglog(e_v5, s_v5, color=color_pion, lw=2, 
            label=f"$d = {distance_kpc:.2f}$ kpc,\n"+\
            f"$p = {p_index:.1f}$,\n"+\
            f"${t['ecutoff_label']} = {e_cutoff_GeV:.0f}$ GeV,\n"+\
            f"$n_{{\\rm target}} = {n_target_cm3:.1e}$ cm$^{{-3}}$"
        )

        ax5.set_title(t["title_wp"].format(val=wp))
        ax5.set_xlabel(t["xlabel_energy"])
        ax5.grid(True, which="both", alpha=0.3)
        if yaxis_quantity=="sed":
            ax5.set_ylim(1e-13, 1e-9)
        else:
            ax5.set_ylim(1e-10, 1e-6)  

        if bool_show_particle_dist:
            if yaxis_quantity=="sed":
                ax5.set_ylabel("$E^2$ d$\\phi$/d$E$ (erg cm$^{-2}$ s$^{-1}$)", color=color_pion)
            else:
                ax5.set_ylabel("$E$ d$\\phi$/d$E$ (erg cm$^{-2}$ s$^{-1}$ TeV$^{-1}$)", color=color_pion)
            ax5.tick_params(axis='y', labelcolor=color_pion)
            ax5_2 = ax5.twinx()
            particle_spectrum=naima.models.ExponentialCutoffPowerLaw.eval(
                e_v5 * u.eV, 
                amplitude=amplitude, 
                e_0=e_0, 
                alpha=p_index, 
                e_cutoff=e_cutoff_GeV * u.GeV, 
                beta=1
            ).to("eV-1")
            ax5_2.plot(
                e_v5, 
                (particle_spectrum * (e_v5 * u.eV)**2).to("eV"),
                color=color_particles,
                label=t["legend_particle_spectrum"],
                ls="--"
            )
            ax5_2.scatter(
                e_0.to("eV"),
                (amplitude * e_0**2).to("eV"),
                color='k',
                label=t["legend_amp_ref"],
                marker="x",
                zorder=100
            )
            dnde_at_cutoff = np.interp(e_cutoff_GeV * 1e9, e_v5, particle_spectrum.value)
            ax5_2.scatter(
                e_cutoff_GeV * 1e9,
                (dnde_at_cutoff * (e_cutoff_GeV * 1e9)**2)*u.eV,
                color='k',
                label=t["legend_cutoff"],
                marker="s",
                zorder=100
            )
            ax5_2.set_ylabel('$E^2$ d$N$/d$E$ (protons eV)', color=color_particles)
            ax5_2.tick_params(axis='y', labelcolor=color_particles)
            ax5_2.set_yscale('log')
            # ax5_2.set_ylim([1e8,1e40])
            ax5_2.set_ylim([1e51,1e55])            

            h1, l1 = ax5.get_legend_handles_labels()
            leg1 = ax5_2.legend(h1, l1, title=t["processes"]["Pion Decay"])
            ax5_2.add_artist(leg1)
            # Keep the second legend on ax_3 so it stays also above
            ax5_2.legend(loc='lower right')
        else:
            ax5.legend(title=t["processes"]["Pion Decay"])
            if yaxis_quantity=="sed":
                ax5.set_ylabel("$E^2$ d$\\phi$/d$E$ (erg cm$^{-2}$ s$^{-1}$)")
            else:
                ax5.set_ylabel("$E$ d$\\phi$/d$E$ (erg cm$^{-2}$ s$^{-1}$ TeV$^{-1}$)")                

        st.pyplot(fig5)

        with st.expander(t["diagram"]):
            # Ruta de la imagen
            img_path = "data/images/npi_decay.png"
            # Verificamos si el archivo existe para evitar errores
            if os.path.exists(img_path):
                st.image(
                    img_path, 
                    caption=t["caption_pion"], 
                    width=500#use_container_width=True
                )
                st.markdown(t["diagram_source"])                
            else:
                st.error(t["image_not_found"].format(img_path=img_path))            

        with st.expander(t["pion_densities_title"]):
            st.markdown(t["pion_densities_body"])        
    
else:

    st.sidebar.header(t["free_params"])

    # Reset parameters
    st.sidebar.button(t["reset_params"], on_click=reset_all_parameters, use_container_width=True)

    # Distance
    dist_values_kpc, ini_dist_values_kpc = dist_axis()
    distance_kpc = st.sidebar.select_slider(
        t["distance_label"], 
        options=dist_values_kpc,
        value=ini_dist_values_kpc, # Initial value
        format_func=lambda x: f"{x:.2f}", # Two decimals
        key="dist_crab",
        help=t["distance_help"]
    )

    # Cutoff
    ecut_values_TeV, ini_ecut_values_TeV = e_cutoff_axis_TeV()
    e_cutoff_TeV = st.sidebar.select_slider(
        # "$E_{\\rm cutoff}~(\\rm{TeV})$", 
        f"${t['ecutoff_label']}$ $(\\rm{{TeV}})$",
        options=ecut_values_TeV,
        value=ini_ecut_values_TeV,
        format_func=lambda x: f"{x:.0f}",
        key="e_cutoff_crab",
        help=t["ecut_tev_help"]
    )

    # Magnetic field
    values_B_uGauss, ini_value_B_uGauss = mag_field_ssc_axis()
    B_uGauss = st.sidebar.select_slider(
        t["mag_field_label"], 
        options=values_B_uGauss,
        value=ini_value_B_uGauss,
        format_func=lambda x: f"{x:.2e}",
        key="B_crab",
        help=t["mag_field_help"]
    )

    st.title(t["crab_title"])
    st.markdown(t["crab_intro"])

    y_axis_type = st.segmented_control(
        t["select_option_yaxis"], y_axis_options, selection_mode="single", default="SED"
    )

    yaxis_quantity = map_yaxis_type.get(y_axis_type,None)
    if yaxis_quantity==None:
        st.markdown(t["select_option_yaxis_error"])
        raise Exception(t["select_option_yaxis_error"])
    
    st.markdown(f"{t['select_option_yaxis_output']} {y_axis_type}.")


    bool_show_particle_dist = st.toggle(t["show_particle_dist"], value=False, key=None)

    st.sidebar.header(t["fixed_params"])
    st.sidebar.caption(t["fixed_crab"])

    crab_data = load_crab_data()
    spectrum_energy, s_syn, s_ic = get_Crab_synch_ic_sed(distance_kpc, e_cutoff_TeV, B_uGauss, yaxis_quantity)

    # Convert energy to frequency using ν = E / h (Planck relation)
    spectrum_freq = (spectrum_energy*u.eV / h).to(u.Hz)

    # Convert frequency to wavelength using λ = c / ν
    spectrum_wavelength = (c / spectrum_freq).to(u.m)

    fig, ax1 = plt.subplots(figsize=(10, 7))
    
    # Plot data
    if crab_data:
        if yaxis_quantity=="sed":
            naima.plot_data(crab_data, e_unit=u.eV, figure=fig)
        else:
            # simplified version of plot_data to have more or less the same plot style
            for group in np.unique(crab_data["group"]):
                    
                    mask_group=crab_data["group"]==group
                    data = crab_data[mask_group]

                    color = color_cycle[int(group) % len(color_cycle)]
                    marker = marker_cycle[int(group) % len(marker_cycle)]

                    yerr_lo = data["flux_error_lo"].quantity
                    y = data["flux"].to(yerr_lo.unit)
                    bad_err = np.where((y - yerr_lo) <= 0.0)
                    yerr_lo[bad_err] = y[bad_err] * (1.0 - 1e-7)
                    yerr = u.Quantity((yerr_lo, data["flux_error_hi"].quantity))

                    opts = dict(
                        zorder=100,
                        marker=marker,
                        ls="",
                        elinewidth=2,
                        capsize=0,
                        mec=color,
                        mew=0.1,
                        ms=5,
                        color=color,
                    )
                    
                    plt.errorbar(
                            data["energy"].quantity.to("eV"),
                            data["flux"].quantity.to("erg / (s cm2)")/data["energy"].quantity.to("eV"),
                            yerr=yerr.to("erg / (s cm2)")/data["energy"].quantity.to("eV"),
                            **opts,
                        )

    else:
        st.error(t["crab_data_not_found"])
        
    # Plot models
    ax1.loglog(spectrum_energy, s_syn, label=t["processes"]["Synchrotron"], color=color_sync, lw=2)
    ax1.loglog(spectrum_energy, s_ic, label=t["processes"]["Inverse Compton"], color=color_ic, lw=2)

    # Axis configuration
    ax1.set_xlabel(t["xlabel_energy"])
    if yaxis_quantity=="sed":
        ax1.set_ylim(1e-15, 1e-7)
    else:
        ax1.set_ylim(1e-27, 1e-4)
        ymin, ymax = ax1.get_ylim()
        n_decades = int(np.ceil(np.log10(ymax / ymin))) + 1
        ax1.yaxis.set_minor_locator(LogLocator(base=10.0, subs=(1.0,), numticks=n_decades))
        ax1.yaxis.set_minor_formatter(NullFormatter())

    ax1.grid(True, which="both", alpha=0.2)

    # Force to show minor ticks on the x-axis at each decade (logarithmic scale)
    xmin, xmax = ax1.get_xlim()
    n_decades = int(np.ceil(np.log10(xmax / xmin))) + 1
    ax1.xaxis.set_minor_locator(LogLocator(base=10.0, subs=(1.0,), numticks=n_decades))
    ax1.xaxis.set_minor_formatter(NullFormatter())


    # Create a secondary x-axis for frequency (in Hz)
    ax2 = ax1.twiny()
    ax2.set_xscale("log")
    ax2.set_xlim(spectrum_freq[0].value, spectrum_freq[-1].value)
    ax2.set_xlabel(t["xlabel_frequency"])

    fmin, fmax = ax2.get_xlim()
    n_decades_f = int(np.ceil(np.log10(fmax / fmin))) + 1
    ax2.xaxis.set_minor_locator(LogLocator(base=10.0, subs=(1.0,), numticks=n_decades_f))
    ax2.xaxis.set_minor_formatter(NullFormatter())

    # Create a third x-axis for wavelength (in meters)
    ax3 = ax1.twiny()
    ax3.set_xscale("log")
    ax3.set_xlim(spectrum_wavelength[0].value, spectrum_wavelength[-1].value)
    ax3.spines['top'].set_position(('outward', 40))
    ax3.set_xlabel(t["xlabel_wavelength"])

    wlmax, wlmin = ax3.get_xlim()
    n_decades_wl = int(np.ceil(np.log10(wlmax / wlmin))) + 1
    ax3.xaxis.set_minor_locator(LogLocator(base=10.0, subs=(1.0,), numticks=n_decades_wl))
    ax3.xaxis.set_minor_formatter(NullFormatter())

    if bool_show_particle_dist:
        if yaxis_quantity=="sed":
            ax1.set_ylabel("$E^2$ d$\\phi$/d$E$ (erg cm$^{-2}$ s$^{-1}$)", color=color_ic)
        else:
            ax1.set_ylabel("$E$ d$\\phi$/d$E$ (erg cm$^{-2}$ s$^{-1}$ eV$^{-1}$)", color=color_ic)
        ax1.tick_params(axis='y', labelcolor=color_sync)
        ax1_4 = ax1.twinx()
        particle_spectrum=naima.models.ExponentialCutoffBrokenPowerLaw.eval(
            spectrum_energy * u.eV, 
            amplitude=3.699e36 / u.eV, 
            e_0=1 * u.TeV, 
            e_break=0.265 * u.TeV, 
            alpha_1=1.5,
            alpha_2=3.233,
            e_cutoff=e_cutoff_TeV * u.TeV, 
            beta=2.0
        ).to("eV-1")
        ax1_4.plot(
            spectrum_energy, 
            (particle_spectrum*(spectrum_energy * u.eV)**2).to("eV"),
            color=color_particles,
            label=t["legend_particle_spectrum"],
            ls="--"
        )
        ax1_4.scatter(
            1e12 * u.eV, 
            (3.699e36 / u.eV * (1e12 * u.eV)**2).to("eV"),
            color='k',
            label=t["legend_amp_ref"],
            marker="x",
            zorder=100
        )
        # dnde_at_break = np.interp(0.265e12, spectrum_energy, particle_spectrum.value) * u.Unit("eV-1")
        dnde_at_break = naima.models.ExponentialCutoffBrokenPowerLaw.eval(
            0.265 * u.TeV, 
            amplitude=3.699e36 / u.eV, 
            e_0=1 * u.TeV, 
            e_break=0.265 * u.TeV, 
            alpha_1=1.5,
            alpha_2=3.233,
            e_cutoff=e_cutoff_TeV * u.TeV, 
            beta=2.0
        ).to("eV-1")

        ax1_4.scatter(
            0.265e12 * u.eV,
            (dnde_at_break*(0.265e12 * u.eV)**2).to("eV"),
            color='k',
            label=t["legend_break"],
            marker="D",
            zorder=100
        )

        # dnde_at_cutoff = np.interp(e_cutoff_TeV * 1e12, spectrum_energy, particle_spectrum.value) * u.Unit("eV-1")
        dnde_at_cutoff = naima.models.ExponentialCutoffBrokenPowerLaw.eval(
            e_cutoff_TeV * u.TeV, 
            amplitude=3.699e36 / u.eV, 
            e_0=1 * u.TeV, 
            e_break=0.265 * u.TeV, 
            alpha_1=1.5,
            alpha_2=3.233,
            e_cutoff=e_cutoff_TeV * u.TeV, 
            beta=2.0
        ).to("eV-1")

        ax1_4.scatter(
            e_cutoff_TeV * 1e12 * u.eV,
            (dnde_at_cutoff*(e_cutoff_TeV * 1e12 * u.eV)**2).to("eV"),
            color='k',
            label=t["legend_cutoff"],
            marker="s",
            zorder=100
        )
        ax1_4.set_ylabel('$E^2$ d$N$/d$E$ (electrons eV)', color=color_particles)
        ax1_4.tick_params(axis='y', labelcolor=color_particles)
        ax1_4.set_yscale('log')
        # ax1_4.set_ylim([1e18,1e50])
        ax1_4.set_ylim([1e56,1e64])

        h1, l1 = ax1.get_legend_handles_labels()
        leg1 = ax1_4.legend(
            h1, l1,
            title=f'{t["legend_distance"]} = {distance_kpc:.2f} kpc,\n'
            f"${t['ecutoff_label']} = {e_cutoff_TeV:.0f}$ TeV,\n"
            f"$B = {B_uGauss:.1f}$ µG",
            loc="best"
        )
        ax1_4.add_artist(leg1)
        # Keep the second legend on ax1 so it stays also above
        ax1_4.legend(loc='lower left')
    else:
        ax1.legend(
            title=f'{t["legend_distance"]} = {distance_kpc:.2f} kpc,\n'
            f"${t['ecutoff_label']} = {e_cutoff_TeV:.0f}$ TeV,\n"
            f"$B = {B_uGauss:.1f}$ µG",
            loc="best"
        )
        if yaxis_quantity=="sed":
            ax1.set_ylabel("$E^2$ d$\\phi$/d$E$ (erg cm$^{-2}$ s$^{-1}$)")
        else:
            ax1.set_ylabel("$E$ d$\\phi$/d$E$ (erg cm$^{-2}$ s$^{-1}$ eV$^{-1}$)")

    st.pyplot(fig)

    st.info(t["crab_info"])
