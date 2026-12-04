Available models
=====

Nomenclature
------------

In its attempt to organize the jungle of evolutionary models published in the recent literature, MADYS establishes a taxonomical classification of models based on four levels of hierarchy: 

* the model family (L1), which can be thought as a container of all the models developed by a certain working team;
* the model suite (L2), that should be characterized by a well-defined set of physical assumptions, equations, atmospheric and evolutionary codes; in general, a suite of model is described by one or more publications;
* the model version (L3). The model suite can be distributed under different flavours, characterized by e.g. varying boundary conditions, treatments of dust, and "minor" differences;
* the model grid (L4), that adds to the previous one the specification of up to six input parameters (metallicity, helium fraction, rotational velocity, alpha enhancement, fraction of stellar surface covered by star spots, and magnetic field.

For example:

.. code-block::

  L1 = model_family: ATMO #(ERC-ATMO @ University of Exeter)
  L2 = model_suite: ATMO2020 #(suite published in Phillips et al. 2020)
  L3 = model_version: ATMO2020-ceq #(version assuming chemical equilibrium)
  L4 = model_grid: ATMO2020-ceq_p0.00 #(solar metallicity)

The class ``ModelHandler`` is meant to handle the model database of MADYS and to assist the user in:

* understanding which models are available;
* resolving the taxonomy of any of them;
* downloading the corresponding files;
* identifying the available filters and customizable parameters.

Many of these tasks are accomplished through the function :py:func:`ModelHandler.available`. In particular, the full model database with its taxonomic tree can be accessed through the command:

.. code-block:: python

   ModelHandler.available('full_model_list')

Calling the same function with argument equal to a valid model suite or version will return -- if at least one grid is locally available -- a detailed verbose description of the model itself, including literature references, customizable parameters, age and mass ranges, taxonomical information and the list of surveys currently featured in the model itself. The range of age, mass and parameters is dynamically adjusted based on the files present in the working path of MADYS, giving precise information on what is actually available for use in MADYS. Additionally, you can set the optional keyword ``show_filters`` to True to return the list of filters supported by the model.

.. code-block:: python

   ModelHandler.available('sonora-flame-skimmer', show_filters=True)

  # isochrone model: Sonora Flame-Skimmer
  # Basic references: Mang et al., ApJ, 1008, 254 (2026)
  # Cloud-free models, reaching effective temperatures down to 50 K.
  # Available both chemical equilibrium and disequilibrium grids.
  # Evolutionary models using disequilibrium assume log(Kzz)=7,
  # as the photometry is not significantly impacted by chemistry
  # atmospheric boundary conditions.
  # Solar mixture: Y = 0.275, Z = 0.01
  # Mass range (M_sun): [0.0001, 0.0800]
  # Age range (Myr): [0.1, 10000.0]
  # Available photometric systems: 
  # 2mass, hr, jwst_miri, jwst_nircam, keck_nirc2, mko, naco, roman_cgi, roman_wfi, sdss, sphere, spitzer, ukirt, wise
  # List of filters: H, IRAC1, IRAC2, IRAC3, IRAC4, J, K, Keck_H, Keck_J, Keck_K, Keck_Kp, Keck_Ks, Keck_Lp, Keck_Ms, MIRI_c_F1065C, MIRI_c_F1140C, MIRI_c_F1550C, MIRI_c_F2300C, MIRI_p_F1000W, MIRI_p_F1130W, MIRI_p_F1280W, MIRI_p_F1500W, MIRI_p_F1800W, MIRI_p_F2100W, MIRI_p_F2550W, MIRI_p_F560W, MIRI_p_F770W, MKO_H, MKO_J, MKO_K, MKO_Lp, MKO_Mp, NACO_H, NACO_J, NACO_K, NACO_L, NACO_M, NIRCAM_p_F070W, NIRCAM_p_F090W, NIRCAM_p_F115W, NIRCAM_p_F140M, NIRCAM_p_F150W, NIRCAM_p_F150W2, NIRCAM_p_F162M, NIRCAM_p_F164N, NIRCAM_p_F182M, NIRCAM_p_F187N, NIRCAM_p_F200W, NIRCAM_p_F210M, NIRCAM_p_F212N, NIRCAM_p_F250M, NIRCAM_p_F277W, NIRCAM_p_F300M, NIRCAM_p_F322W2, NIRCAM_p_F323N, NIRCAM_p_F335M, NIRCAM_p_F356W, NIRCAM_p_F360M, NIRCAM_p_F405N, NIRCAM_p_F410M, NIRCAM_p_F430M, NIRCAM_p_F444W, NIRCAM_p_F460M, NIRCAM_p_F466N, NIRCAM_p_F470N, NIRCAM_p_F480M, Roman_CGI_1A, Roman_CGI_1B, Roman_CGI_1C, Roman_CGI_1F, Roman_CGI_2A, Roman_CGI_2B, Roman_CGI_2C, Roman_CGI_2F, Roman_CGI_3A, Roman_CGI_3B, Roman_CGI_3C, Roman_CGI_3D, Roman_CGI_3E, Roman_CGI_3F, Roman_CGI_3G, Roman_CGI_4A, Roman_CGI_4B, Roman_CGI_4C, Roman_CGI_4F, Roman_WFI_F062, Roman_WFI_F087, Roman_WFI_F106, Roman_WFI_F129, Roman_WFI_F146, Roman_WFI_F158, Roman_WFI_F184, Roman_WFI_F213, SDSS_g, SDSS_i, SDSS_r, SDSS_z, SPH_H, SPH_H2, SPH_H3, SPH_J, SPH_J2, SPH_J3, SPH_K, SPH_K1, SPH_K2, SPH_Y, UKIDSS_h, UKIDSS_j, UKIDSS_k, UKIDSS_y, UKIDSS_z, W1, W2, W3, W4
  # Available metallicities: [-1.0,-0.5,0.0,0.5,1.0,1.5,2.0]
  # Available alpha enhancements: [0.0]
  # Available rotational velocities: [0.0]
  # Available spot fractions: [0.0]
  # Available magnetic field strengths: [0]
  # Available helium fractions: [0.275]
  # Available C/O ratios: [0.5,1.0,1.5,2.5]
  # Model family: Sonora
  # Model suite: sonora-flame-skimmer
  # Call it as: 'sonora-flame-skimmer-ceq'/ 'sonora-flame-skimmer-neq'

If the function is called with no argument, all verbose information about all the model suites available on the local PC will be printed at once.


Usage
------------
Whenever a model is required as input of a MADYS function, the user should intend it as a model version. The parameters uniquely specifying the model grid to be internally employed by the program must be supplied, if needed, by means of optional keywords named ``feh`` ([Fe/H]~[M/H]), ``afe`` ([A/Fe]), ``he`` (helium fraction), ``v_vcrit`` (rotational velocity), ``fspot`` (fraction of the stellar surface covered by starspots), ``B`` (magnetic field) and ``co`` (C/O ratio).

Model grids constitute the input of just one function, :py:func:`ModelHandler.download_model`; additionally, they can be accepted as input of :py:func:`ModelHandler.available`.


Download models
------------
A user can download a model grid through the following function:

.. code-block:: python

   ModelHandler.download_model(model_grid)

This function is automatically called when attempting to use a combination of parameters that is best reproduced by a model grid that is not available in the current working path of MADYS. In this case, the program will ask whether to use the local best-matching model or to download and use the more suitable model available in the Zenodo repository associated to MADYS.


Model extrapolation
------------
Starting from v2.0.0, all models in MADYS can be linearly extrapolated outside their dynamical range. This functionality was introduced to meet a need of the JWST community, which often stumbles across situations where the performances of JWST are so deep that they breach the mass/temperature range where substellar evolutionary models are computed.

Given a DetectionMap `instance <https://madys.readthedocs.io/en/latest/contrast_curves.html>`_, extrapolation can be turned by means of the ``extrapolate`` keyword:

.. code-block:: python

   dpm = instance.DImode_from_contrasts('atmo2023-ceq', plot=True, extrapolate=True)

The option is inherited from the ``IsochroneGrid``, and it can be used there as well.

.. note::

   As usual with extrapolation, this feature must be used with a grain of salt. The reason why models are not computed outside certain temperature ranges is because some of their assumptions — related to physical or chemical processes, or to the neglect of certain species — break down. In addition to this, the linear extrapolation of magnitudes is a rough first order approximation, sacrificing accuracy for numerical robustness.


Piecewise models
------------
For the same reasons underlying the extrapolation feature, we provide a custom model that is assembled in a piecewise way by connecting the BEX suite ($M ∈ [0.02, 2]~M_J$) and the ATMO 2023 suite ($M ∈ [0.5, 75]~M_J$). An example of an interpolated mass track is shown here:

.. image:: images/bex-atmo_interpolation.png

For the BEX part, we employ the bex-petitcode-clear version; for ATMO, we leave to the user the choice among the three versions available therein.

Two additional models named BEX-Dusty and BEX-Cond, employed in the framework of the `SHINE <https://ui.adsabs.harvard.edu/abs/2021A%26A...651A..72V/abstract>`_ survey, are provided too.



