Available filters
=====

About 300 photometric filters are currently available in ``MADYS``. The full set of filters that can be currently handled by the ``SampleObject`` class is reported in the Table below and accessible by calling the function :py:func:`info_filters`:


.. code-block:: python

   madys.info_filters()

while information on a specific filter X can be returned by calling the same function with argument 'X':

.. code-block:: python

   madys.info_filters('J')

.. code-block::

  Quantity name: 'J'
  Description: 2MASS J-band filter
  Reference: Skrutskie et al., AJ 131, 1163 (2006)
  Available in the following models: BHAC15, Geneva, MIST, PARSEC, AMES-Cond, AMES-Dusty, BT-Settl, NextGen, SB12, Sonora Bobcat, SPOTS, STAREVOL, PM13
  Wavelength: 1.234 micron
  Absolute extinction A(l)/A(V): 0.243

Please notice the case-sensitive spelling.

In order for a filter to be employed for parameter determination, it has to be supported by the model of interest. You can check this using the function :py:func:`ModelHandler.available` with the keyword ``show_filters`` set to True. For example:

.. code-block:: python

   madys.ModelHandler.available('sonora-flame-skimmer', show_filters=True)


.. list-table:: Available filters
   :header-rows: 1
   :widths: 7 7 7 7 60 40 80
   :stub-columns: 1

   *  -  Filter
      -  Survey
      -  Mean wvl (µm)
      -  Abs. coeff.
      -  Description
      -  Reference
      -  Models
   *  -  B
      -  bessell
      -  0.4525
      -  1.3170
      -  Johnson-Cousins B-band filter
      -  Bessell, PASP 102, 1181 (1990)
      -  bt-settl, dartmouth, geneva, mist, parsec, parsec2, pm13, spots, starevol
   *  -  B_H
      -  bessell
      -  1.6300
      -  0.1354
      -  Johnson-Cousins H-band filter
      -  Bessell & Brett, PASP 100, 1134 (1988)
      -  bhac15, parsec, parsec2, sb12
   *  -  B_J
      -  bessell
      -  1.2200
      -  0.2466
      -  Johnson-Cousins J-band filter
      -  Bessell & Brett, PASP 100, 1134 (1988)
      -  bhac15, parsec, parsec2, sb12
   *  -  B_K
      -  bessell
      -  2.1900
      -  0.0752
      -  Johnson-Cousins K-band filter
      -  Bessell & Brett, PASP 100, 1134 (1988)
      -  bhac15, parsec, parsec2, sb12
   *  -  Bx
      -  bessell
      -  0.4537
      -  1.2677
      -  Johnson-Cousins B_X-band filter
      -  Bessell, PASP 102, 1181 (1990)
      -  parsec, parsec2
   *  -  CFHT_CH4OFF
      -  cfht
      -  1.5883
      -  0.1428
      -  WIRCAM @ Canada-France-Hawaii Telescope CH4_off-band filter
      -  Puget et al., Proceedings of the SPIE, 5492, 978 (2004)
      -  bhac15
   *  -  CFHT_CH4ON
      -  cfht
      -  1.6910
      -  0.1255
      -  WIRCAM @ Canada-France-Hawaii Telescope CH4_on-band filter
      -  Puget et al., Proceedings of the SPIE, 5492, 978 (2004)
      -  bhac15
   *  -  CFHT_H
      -  cfht
      -  1.6244
      -  0.1364
      -  WIRCAM @ Canada-France-Hawaii Telescope H-band filter
      -  Puget et al., Proceedings of the SPIE, 5492, 978 (2004)
      -  bhac15
   *  -  CFHT_J
      -  cfht
      -  1.2519
      -  0.2338
      -  WIRCAM @ Canada-France-Hawaii Telescope J-band filter
      -  Puget et al., Proceedings of the SPIE, 5492, 978 (2004)
      -  bhac15
   *  -  CFHT_K
      -  cfht
      -  2.1434
      -  0.0781
      -  WIRCAM @ Canada-France-Hawaii Telescope Ks-band filter
      -  Puget et al., Proceedings of the SPIE, 5492, 978 (2004)
      -  bhac15
   *  -  CFHT_Y
      -  cfht
      -  1.0242
      -  0.3543
      -  WIRCAM @ Canada-France-Hawaii Telescope Y-band filter
      -  Puget et al., Proceedings of the SPIE, 5492, 978 (2004)
      -  bhac15
   *  -  CFHT_Z
      -  cfht
      -  0.8793
      -  0.4707
      -  WIRCAM @ Canada-France-Hawaii Telescope Z-band filter
      -  Puget et al., Proceedings of the SPIE, 5492, 978 (2004)
      -  bhac15
   *  -  D51
      -  kepler
      -  0.5100
      -  1.1032
      -  Dunlap Observatory DD51 filter (510 nm)
      -  Brown et al., AJ 142, 112 (2011)
      -  mist
   *  -  G
      -  gaia
      -  0.6419
      -  0.7890
      -  Gaia (E)DR3 G-band filter
      -  Riello et al., A&A, 649, A3 (2021)
      -  atmo2020, atmo2023, bex-atmo2023, mist, parsec, parsec2
   *  -  G2
      -  gaia
      -  0.6419
      -  0.7890
      -  Gaia DR2 G-band filter
      -  Evans et al., A&A, 616, A4 (2018)
      -  ames-cond, ames-dusty, bhac15, bt-settl, dartmouth, geneva, nextgen, pm13, spots, starevol
   *  -  Gbp
      -  gaia
      -  0.5387
      -  1.0020
      -  Gaia (E)DR3 Gbp-band filter
      -  Riello et al., A&A, 649, A3 (2021)
      -  atmo2020, atmo2023, bex-atmo2023, mist, parsec, parsec2
   *  -  Gbp2
      -  gaia
      -  0.5387
      -  1.0020
      -  Gaia DR2 Gbp-band filter
      -  Evans et al., A&A, 616, A4 (2018)
      -  ames-cond, ames-dusty, bhac15, bt-settl, dartmouth, geneva, nextgen, pm13, spots, starevol
   *  -  Grp
      -  gaia
      -  0.7667
      -  0.5890
      -  Gaia (E)DR3 Grp-band filter
      -  Riello et al., A&A, 649, A3 (2021)
      -  atmo2020, atmo2023, bex-atmo2023, mist, parsec, parsec2
   *  -  Grp2
      -  gaia
      -  0.7667
      -  0.5890
      -  Gaia DR2 Grp-band filter
      -  Evans et al., A&A, 616, A4 (2018)
      -  ames-cond, ames-dusty, bhac15, bt-settl, dartmouth, geneva, nextgen, pm13, spots, starevol
   *  -  H
      -  2mass
      -  1.6393
      -  0.1310
      -  2MASS H-band filter
      -  Skrutskie et al., AJ 131, 1163 (2006)
      -  ames-cond, ames-dusty, atmo2020, atmo2023, bex-atmo2023, bhac15, bt-settl, dartmouth, geneva, mist, nextgen, parsec, parsec2, pm13, sonora-bobcat, sonora-flame-skimmer, spots, starevol
   *  -  H_F090M
      -  hst
      -  0.9035
      -  0.4481
      -  NICMOS1 @ Hubble Space Telescope F090M filter
      -  Viana et al., HST Instrument Handbook (2009)
      -  ames-cond, ames-dusty
   *  -  H_F098M
      -  hst
      -  0.9900
      -  0.3782
      -  WFC3_IR @ Hubble Space Telescope F098M filter
      -  Viana et al., HST Instrument Handbook (2009)
      -  atmo2020, atmo2023
   *  -  H_F110W
      -  hst
      -  1.1170
      -  0.2966
      -  NICMOS1/NICMOS2/NICMOS3/WFC3_IR @ Hubble Space Telescope F110W filter
      -  Viana et al., HST Instrument Handbook (2009), Kimble et al., SPIE 7010, 70101E (2008)
      -  ames-cond, ames-dusty
   *  -  H_F127M
      -  hst
      -  1.2746
      -  0.2252
      -  WFC3_IR @ Hubble Space Telescope F127M filter
      -  Viana et al., HST Instrument Handbook (2009)
      -  atmo2020, atmo2023
   *  -  H_F139M
      -  hst
      -  1.3846
      -  0.1898
      -  WFC3_IR @ Hubble Space Telescope F139M filter
      -  Viana et al., HST Instrument Handbook (2009)
      -  atmo2020, atmo2023
   *  -  H_F153M
      -  hst
      -  1.5337
      -  0.1536
      -  WFC3_IR @ Hubble Space Telescope F153M filter
      -  Viana et al., HST Instrument Handbook (2009)
      -  atmo2020, atmo2023
   *  -  H_F160W
      -  hst
      -  1.5258
      -  0.1556
      -  NICMOS1/NICMOS2/NICMOS3 @ Hubble Space Telescope F160W filter
      -  Viana et al., HST Instrument Handbook (2009)
      -  ames-cond, ames-dusty
   *  -  H_F165M
      -  hst
      -  1.6480
      -  0.1323
      -  NICMOS1 @ Hubble Space Telescope F165M filter
      -  Viana et al., HST Instrument Handbook (2009)
      -  ames-cond, ames-dusty
   *  -  H_F187W
      -  hst
      -  1.8714
      -  0.1017
      -  NICMOS2 @ Hubble Space Telescope F187W filter
      -  Viana et al., HST Instrument Handbook (2009)
      -  ames-cond, ames-dusty
   *  -  H_F205W
      -  hst
      -  2.0636
      -  0.0837
      -  NICMOS2 @ Hubble Space Telescope F205W filter
      -  Viana et al., HST Instrument Handbook (2009)
      -  ames-cond, ames-dusty
   *  -  H_F207M
      -  hst
      -  2.0821
      -  0.0823
      -  NICMOS2 @ Hubble Space Telescope F207M filter
      -  Viana et al., HST Instrument Handbook (2009)
      -  ames-cond, ames-dusty
   *  -  H_F222M
      -  hst
      -  2.2175
      -  0.0736
      -  NICMOS2/NICMOS3 @ Hubble Space Telescope F222M filter
      -  Viana et al., HST Instrument Handbook (2009)
      -  ames-cond, ames-dusty
   *  -  H_F237M
      -  hst
      -  2.3691
      -  0.0657
      -  NICMOS2 @ Hubble Space Telescope F237M filter
      -  Viana et al., HST Instrument Handbook (2009)
      -  ames-cond, ames-dusty
   *  -  H_F253M
      -  hst
      -  0.2549
      -  2.2417
      -  FOC (f/96 detector) @ Hubble Space Telescope F253M filter
      -  Paresce, Hubble Space Telescope: Faint object camera instrument handbook. Version 2.0 (1990)
      -  ames-cond, ames-dusty
   *  -  H_F300W
      -  hst
      -  0.2985
      -  1.8250
      -  WFPC2-PC @ Hubble Space Telescope F300W filter
      -  Holtzman et al., PASP 107, 1065 (1995)
      -  ames-cond, ames-dusty
   *  -  H_F336W
      -  hst
      -  0.3344
      -  1.6653
      -  WFC3_UVIS1/WFC3_UVIS2/WFPC1-PC/WFPC1-WF/WFPC2-PC @ Hubble Space Telescope F336W filter
      -  Kimble et al., SPIE 7010, 70101E (2008); Holtzman et al., PASP 107, 1065 (1995); Griffiths, Hubble Space Telescope: Wide field and planetary camera instrument handbook. Version 2.1 (1990)
      -  ames-cond, ames-dusty
   *  -  H_F346M
      -  hst
      -  0.3475
      -  1.6178
      -  FOC (f/96 detector) @ Hubble Space Telescope F346M filter
      -  Paresce, Hubble Space Telescope: Faint object camera instrument handbook. Version 2.0 (1990)
      -  ames-cond, ames-dusty
   *  -  H_F439W
      -  hst
      -  0.4312
      -  1.3384
      -  WFPC1-PC/WFPC1-WF @ Hubble Space Telescope F439W filter
      -  Griffiths, Hubble Space Telescope: Wide field and planetary camera instrument handbook. Version 2.1 (1990)
      -  ames-cond, ames-dusty
   *  -  H_F555W
      -  hst
      -  0.5443
      -  1.0129
      -  ACS_HRC/WFC3_UVIS1/WFC3_UVIS2/WFPC1-PC/WFPC1-WF/WFPC2-PC @ Hubble Space Telescope F555W filter
      -  Ford et al., Proc. SPIE 2807, 184 (1996); Kimble et al., SPIE 7010, 70101E (2008); Griffiths, Hubble Space Telescope: Wide field and planetary camera instrument handbook. Version 2.1 (1990); Holtzman et al., PASP 107, 1065 (1995)
      -  ames-cond, ames-dusty
   *  -  H_F606W
      -  hst
      -  0.6001
      -  0.8825
      -  ACS_HRC/ACS_WFC/WFC3_UVIS1/WFC3_UVIS2/WFPC1-PC/WFPC1-WF/WFPC2-PC @ Hubble Space Telescope F606W filter
      -  Ford et al., Proc. SPIE 2807, 184 (1996); Kimble et al., SPIE 7010, 70101E (2008); Griffiths, Hubble Space Telescope: Wide field and planetary camera instrument handbook. Version 2.1 (1990); Holtzman et al., PASP 107, 1065 (1995)
      -  ames-cond, ames-dusty
   *  -  H_F675W
      -  hst
      -  0.6718
      -  0.7431
      -  WFPC1-PC/WFPC1-WF/WFPC2-PC @ Hubble Space Telescope F675W filter
      -  Griffiths, Hubble Space Telescope: Wide field and planetary camera instrument handbook. Version 2.1 (1990); Holtzman et al., PASP 107, 1065 (1995)
      -  ames-cond, ames-dusty
   *  -  H_F785LP
      -  hst
      -  0.8687
      -  0.4811
      -  WFPC1-PC/WFPC1-WF/WFPC2-PC @ Hubble Space Telescope F785LP filter
      -  Griffiths, Hubble Space Telescope: Wide field and planetary camera instrument handbook. Version 2.1 (1990); Holtzman et al., PASP 107, 1065 (1995)
      -  ames-cond, ames-dusty
   *  -  H_F814W
      -  hst
      -  0.7996
      -  0.5568
      -  ACS_HRC/ACS_WFC/WFC3_UVIS1/WFC3_UVIS2/WFPC1-PC/WFPC1-WF @ Hubble Space Telescope F675W filter
      -  Ford et al., Proc. SPIE 2807, 184 (1996); Kimble et al., SPIE 7010, 70101E (2008); Griffiths, Hubble Space Telescope: Wide field and planetary camera instrument handbook. Version 2.1 (1990)
      -  ames-cond, ames-dusty
   *  -  Hp
      -  hipparcos
      -  0.5025
      -  1.1240
      -  Hipparcos Hp-band filter
      -  Perryman et al., A&A 323, 49 (1997)
      -  mist
   *  -  I
      -  bessell
      -  0.8028
      -  0.5529
      -  Johnson-Cousins I-band filter
      -  Bessell, PASP 102, 1181 (1990)
      -  bex, bhac15, bt-settl, dartmouth, geneva, mist, parsec, parsec2, pm13, spots, starevol
   *  -  IRAC1
      -  spitzer
      -  3.5378
      -  0.0372
      -  Spitzer IRAC-Channel 1 filter (3.6 micron)
      -  Fazio et al., ApJS, 154, 10 (2004)
      -  atmo2020, atmo2023, bhac15, parsec, parsec2, sonora-flame-skimmer, sonora-red-diamondback
   *  -  IRAC2
      -  spitzer
      -  4.4780
      -  0.0296
      -  Spitzer IRAC-Channel 2 filter (4.5 micron)
      -  Fazio et al., ApJS, 154, 10 (2004)
      -  atmo2020, atmo2023, bhac15, parsec, parsec2, sonora-flame-skimmer, sonora-red-diamondback
   *  -  IRAC3
      -  spitzer
      -  5.6962
      -  0.0255
      -  Spitzer IRAC-Channel 3 filter (5.8 micron)
      -  Fazio et al., ApJS, 154, 10 (2004)
      -  bhac15, parsec, parsec2, sonora-flame-skimmer, sonora-red-diamondback
   *  -  IRAC4
      -  spitzer
      -  7.7978
      -  0.0274
      -  Spitzer IRAC-Channel 4 filter (8.0 micron)
      -  Fazio et al., ApJS, 154, 10 (2004)
      -  bhac15, parsec, parsec2, sonora-flame-skimmer, sonora-red-diamondback
   *  -  IRSblue
      -  spitzer
      -  15.7663
      -  0.0278
      -  Spitzer IRS blue channel
      -  Houck, ApJS 154, 18 (2004)
      -  bhac15
   *  -  IRSred
      -  spitzer
      -  22.4764
      -  0.0338
      -  Spitzer IRS red channel
      -  Houck, ApJS 154, 18 (2004)
      -  bhac15
   *  -  I_c
      -  tess
      -  0.7698
      -  0.5943
      -  TESS I_c-band filter
      -  Ricker et al., JATIS 1, 014003 (2015)
      -  mist
   *  -  J
      -  2mass
      -  1.2345
      -  0.2430
      -  2MASS J-band filter
      -  Skrutskie et al., AJ 131, 1163 (2006)
      -  ames-cond, ames-dusty, atmo2020, atmo2023, bex-atmo2023, bhac15, bt-settl, dartmouth, geneva, mist, nextgen, parsec, parsec2, pm13, sonora-bobcat, sonora-flame-skimmer, spots, starevol
   *  -  K
      -  2mass
      -  2.1757
      -  0.0780
      -  2MASS K-band filter
      -  Skrutskie et al., AJ 131, 1163 (2006)
      -  ames-cond, ames-dusty, atmo2020, atmo2023, bex-atmo2023, bhac15, bt-settl, dartmouth, geneva, mist, nextgen, parsec, parsec2, pm13, sonora-bobcat, sonora-flame-skimmer, spots, starevol
   *  -  Keck_H
      -  keck_nirc2
      -  1.6358
      -  0.1344
      -  Keck-NIRC2 H-band filter
      -  https://www2.keck.hawaii.edu/inst/nirc2/filters.html (2011)
      -  atmo2023, bex-atmo2023, sonora-flame-skimmer
   *  -  Keck_J
      -  keck_nirc2
      -  1.2502
      -  0.2345
      -  Keck-NIRC2 J-band filter
      -  https://www2.keck.hawaii.edu/inst/nirc2/filters.html (2011)
      -  atmo2023, bex-atmo2023, sonora-flame-skimmer
   *  -  Keck_K
      -  keck_nirc2
      -  2.2025
      -  0.0745
      -  Keck-NIRC2 K-band filter
      -  https://www2.keck.hawaii.edu/inst/nirc2/filters.html (2011)
      -  atmo2023, bex-atmo2023, sonora-flame-skimmer
   *  -  Keck_Kp
      -  keck_nirc2
      -  2.1272
      -  0.0792
      -  Keck-NIRC2 K'-band filter
      -  https://www2.keck.hawaii.edu/inst/nirc2/filters.html (2011)
      -  atmo2023, bex-atmo2023, sonora-flame-skimmer
   *  -  Keck_Ks
      -  keck_nirc2
      -  2.1500
      -  0.0777
      -  Keck-NIRC2 K''-band filter
      -  https://www2.keck.hawaii.edu/inst/nirc2/filters.html (2011)
      -  atmo2023, bex-atmo2023, sonora-flame-skimmer
   *  -  Keck_Lp
      -  keck_nirc2
      -  3.7869
      -  0.0346
      -  Keck-NIRC2 L'-band filter
      -  https://www2.keck.hawaii.edu/inst/nirc2/filters.html (2011)
      -  atmo2023, bex-atmo2023, sonora-flame-skimmer
   *  -  Keck_Ms
      -  keck_nirc2
      -  4.6705
      -  0.0286
      -  Keck-NIRC2 M''-band filter
      -  https://www2.keck.hawaii.edu/inst/nirc2/filters.html (2011)
      -  atmo2023, bex-atmo2023, sonora-flame-skimmer
   *  -  Kp
      -  kepler
      -  0.6303
      -  0.8202
      -  Kepler K_p-band filter
      -  Koch et al., ApJ 713, 79 (2010)
      -  mist
   *  -  L
      -  bessell
      -  3.4500
      -  0.0383
      -  Johnson-Cousins L-band filter
      -  Bessell & Brett, PASP 100, 1134 (1988)
      -  bhac15, parsec, parsec2
   *  -  Lp
      -  bessell
      -  3.8000
      -  0.0344
      -  Johnson-Cousins L'-band filter
      -  Bessell & Brett, PASP 100, 1134 (1988)
      -  bhac15, parsec, parsec2, sb12
   *  -  M
      -  bessell
      -  4.7500
      -  0.0283
      -  Johnson-Cousins K-band filter
      -  Bessell & Brett, PASP 100, 1134 (1988)
      -  bhac15, parsec, parsec2, sb12
   *  -  METIS_Lp
      -  elt_metis
      -  3.8250
      -  0.0342
      -  METIS @ ELT L'-band filter (tophat function, temporary)
      -  Carlomagno et al., JATIS 6, 035005 (2020)
      -  atmo2023, bex-atmo2023
   *  -  METIS_Mp
      -  elt_metis
      -  4.8000
      -  0.0281
      -  METIS @ ELT M'-band filter (tophat function, temporary)
      -  Carlomagno et al., JATIS 6, 035005 (2020)
      -  atmo2023, bex-atmo2023
   *  -  METIS_N1
      -  elt_metis
      -  8.6500
      -  0.0431
      -  METIS @ ELT N1-band filter (tophat function, temporary)
      -  Carlomagno et al., JATIS 6, 035005 (2020)
      -  atmo2023, bex-atmo2023
   *  -  METIS_N2
      -  elt_metis
      -  11.2500
      -  0.0488
      -  METIS @ ELT N2-band filter (tophat function, temporary)
      -  Carlomagno et al., JATIS 6, 035005 (2020)
      -  atmo2023, bex-atmo2023
   *  -  MIPS160
      -  spitzer
      -  155.0000
      -  0.0000
      -  Spitzer MIPS band at 160 micron
      -  Rieke et al., ApJS 154, 25 (2004)
      -  bhac15, parsec, parsec2
   *  -  MIPS24
      -  spitzer
      -  23.5935
      -  0.0324
      -  Spitzer MIPS band at 24 micron
      -  Rieke et al., ApJS 154, 25 (2004)
      -  bhac15, parsec, parsec2
   *  -  MIPS70
      -  spitzer
      -  70.8908
      -  0.0000
      -  Spitzer MIPS band at 70 micron
      -  Rieke et al., ApJS 154, 25 (2004)
      -  bhac15, parsec, parsec2
   *  -  MIRI_c_F1065C
      -  jwst_miri
      -  10.5628
      -  0.0666
      -  MIRI @ James Webb Space Telescope F1065C coronagraphic filter
      -  Rieke et al., PASP 127, 584 (2015)
      -  atmo2020, atmo2023, bex-atmo2023, sonora-flame-skimmer
   *  -  MIRI_c_F1140C
      -  jwst_miri
      -  11.3103
      -  0.0476
      -  MIRI @ James Webb Space Telescope F1140C coronagraphic filter
      -  Rieke et al., PASP 127, 584 (2015)
      -  atmo2020, atmo2023, bex-atmo2023, sonora-flame-skimmer
   *  -  MIRI_c_F1550C
      -  jwst_miri
      -  15.5168
      -  0.0268
      -  MIRI @ James Webb Space Telescope F1550C coronagraphic filter
      -  Rieke et al., PASP 127, 584 (2015)
      -  atmo2020, atmo2023, bex-atmo2023, sonora-flame-skimmer
   *  -  MIRI_c_F2300C
      -  jwst_miri
      -  22.6446
      -  0.0336
      -  MIRI @ James Webb Space Telescope F2300C coronagraphic filter
      -  Rieke et al., PASP 127, 584 (2015)
      -  atmo2020, atmo2023, bex-atmo2023, sonora-flame-skimmer
   *  -  MIRI_p_F1000W
      -  jwst_miri
      -  9.9531
      -  0.0809
      -  MIRI @ James Webb Space Telescope F1000W photometric filter
      -  Rieke et al., PASP 127, 584 (2015)
      -  atmo2020, atmo2023, bex, bex-atmo2023, bhac15, parsec, parsec2, sonora-flame-skimmer
   *  -  MIRI_p_F1130W
      -  jwst_miri
      -  11.3085
      -  0.0477
      -  MIRI @ James Webb Space Telescope F1130W photometric filter
      -  Rieke et al., PASP 127, 584 (2015)
      -  atmo2020, atmo2023, bex-atmo2023, bhac15, parsec, parsec2, sonora-flame-skimmer
   *  -  MIRI_p_F1280W
      -  jwst_miri
      -  12.8101
      -  0.0297
      -  MIRI @ James Webb Space Telescope F1280W photometric filter
      -  Rieke et al., PASP 127, 584 (2015)
      -  atmo2020, atmo2023, bex, bex-atmo2023, bhac15, parsec, parsec2, sonora-flame-skimmer
   *  -  MIRI_p_F1500W
      -  jwst_miri
      -  15.0635
      -  0.0256
      -  MIRI @ James Webb Space Telescope F1500W photometric filter
      -  Rieke et al., PASP 127, 584 (2015)
      -  atmo2020, atmo2023, bex, bex-atmo2023, bhac15, parsec, parsec2, sonora-flame-skimmer
   *  -  MIRI_p_F1800W
      -  jwst_miri
      -  17.9837
      -  0.0366
      -  MIRI @ James Webb Space Telescope F1800W photometric filter
      -  Rieke et al., PASP 127, 584 (2015)
      -  atmo2020, atmo2023, bex, bex-atmo2023, bhac15, parsec, parsec2, sonora-flame-skimmer
   *  -  MIRI_p_F2100W
      -  jwst_miri
      -  20.7950
      -  0.0360
      -  MIRI @ James Webb Space Telescope F2100W photometric filter
      -  Rieke et al., PASP 127, 584 (2015)
      -  atmo2020, atmo2023, bex, bex-atmo2023, bhac15, parsec, parsec2, sonora-flame-skimmer
   *  -  MIRI_p_F2550W
      -  jwst_miri
      -  25.3640
      -  0.0304
      -  MIRI @ James Webb Space Telescope F2550W photometric filter
      -  Rieke et al., PASP 127, 584 (2015)
      -  atmo2020, atmo2023, bex, bex-atmo2023, bhac15, parsec, parsec2, sonora-flame-skimmer
   *  -  MIRI_p_F560W
      -  jwst_miri
      -  5.6353
      -  0.0256
      -  MIRI @ James Webb Space Telescope F560W photometric filter
      -  Rieke et al., PASP 127, 584 (2015)
      -  atmo2020, atmo2023, bex, bex-atmo2023, bhac15, parsec, parsec2, sonora-flame-skimmer
   *  -  MIRI_p_F770W
      -  jwst_miri
      -  7.6393
      -  0.0263
      -  MIRI @ James Webb Space Telescope F770W photometric filter
      -  Rieke et al., PASP 127, 584 (2015)
      -  atmo2020, atmo2023, bex, bex-atmo2023, bhac15, parsec, parsec2, sonora-flame-skimmer
   *  -  MKO_H
      -  mko
      -  1.6229
      -  0.1366
      -  Mauna Key Observatory NSFCam H-band filter
      -  Tokunaga et al., PASP, 114, 180 (2002)
      -  atmo2020, atmo2023, sonora-flame-skimmer, sonora-red-diamondback
   *  -  MKO_J
      -  mko
      -  1.2457
      -  0.2362
      -  Mauna Key Observatory NSFCam J-band filter
      -  Tokunaga et al., PASP, 114, 180 (2002)
      -  atmo2020, atmo2023, sonora-flame-skimmer, sonora-red-diamondback
   *  -  MKO_K
      -  mko
      -  2.1939
      -  0.0750
      -  Mauna Key Observatory NSFCam K-band filter
      -  Tokunaga et al., PASP, 114, 180 (2002)
      -  atmo2020, atmo2023, sonora-flame-skimmer, sonora-red-diamondback
   *  -  MKO_Kp
      -  mko
      -  21049.9200
      -  0.0000
      -  Mauna Key Observatory NSFCam Kp-band filter
      -  Tokunaga et al., PASP, 114, 180 (2002)
      -  sonora-red-diamondback
   *  -  MKO_Ks
      -  mko
      -  21396.1300
      -  0.0000
      -  Mauna Key Observatory NSFCam Ks-band filter
      -  Tokunaga et al., PASP, 114, 180 (2002)
      -  sonora-red-diamondback
   *  -  MKO_Lp
      -  mko
      -  3.7572
      -  0.0349
      -  Mauna Key Observatory NSFCam L'-band filter
      -  Tokunaga et al., PASP, 114, 180 (2002)
      -  atmo2020, atmo2023, sonora-flame-skimmer, sonora-red-diamondback
   *  -  MKO_Mp
      -  mko
      -  4.6830
      -  0.0286
      -  Mauna Key Observatory NSFCam M'-band filter
      -  Tokunaga et al., PASP, 114, 180 (2002)
      -  atmo2020, atmo2023, sonora-flame-skimmer, sonora-red-diamondback
   *  -  MKO_Y
      -  mko
      -  1.0200
      -  0.3573
      -  Mauna Key Observatory NSFCam Y-band filter
      -  Hillenbrand et al., PASP, 114, 708 (2002)
      -  atmo2020, atmo2023, sonora-red-diamondback
   *  -  N
      -  bessell
      -  10.4000
      -  0.0714
      -  Johnson-Cousins K-band filter
      -  Bessell & Brett, PASP 100, 1134 (1988)
      -  sb12
   *  -  NACO_H
      -  naco
      -  1.6495
      -  0.1321
      -  SPHERE NACO @ VLT H filter
      -  Lenzen et al., Proc. SPIE 4841 (2003)
      -  bex, sonora-flame-skimmer
   *  -  NACO_J
      -  naco
      -  1.2578
      -  0.2315
      -  SPHERE NACO @ VLT J filter
      -  Lenzen et al., Proc. SPIE 4841 (2003)
      -  bex, sonora-flame-skimmer
   *  -  NACO_K
      -  naco
      -  2.1366
      -  0.0786
      -  SPHERE NACO @ VLT Ks filter
      -  Lenzen et al., Proc. SPIE 4841 (2003)
      -  bex, sonora-flame-skimmer
   *  -  NACO_L
      -  naco
      -  3.7914
      -  0.0345
      -  SPHERE NACO @ VLT Lp filter
      -  Lenzen et al., Proc. SPIE 4841 (2003)
      -  bex, sonora-flame-skimmer
   *  -  NACO_M
      -  naco
      -  4.7709
      -  0.0282
      -  SPHERE NACO @ VLT Mp filter
      -  Lenzen et al., Proc. SPIE 4841 (2003)
      -  bex, sonora-flame-skimmer
   *  -  NIRCAM_c_F182M
      -  jwst_nircam
      -  1.8393
      -  0.1058
      -  NIRCAM @ James Webb Space Telescope F182M filter
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex-atmo2023
   *  -  NIRCAM_c_F187N
      -  jwst_nircam
      -  1.8740
      -  0.1018
      -  NIRCAM @ James Webb Space Telescope F187N filter
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex-atmo2023
   *  -  NIRCAM_c_F200W
      -  jwst_nircam
      -  1.9694
      -  0.0919
      -  NIRCAM @ James Webb Space Telescope F200W filter
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex-atmo2023
   *  -  NIRCAM_c_F210M
      -  jwst_nircam
      -  2.0915
      -  0.0817
      -  NIRCAM @ James Webb Space Telescope F210M filter
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex-atmo2023
   *  -  NIRCAM_c_F212N
      -  jwst_nircam
      -  2.1210
      -  0.0796
      -  NIRCAM @ James Webb Space Telescope F212N filter
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex-atmo2023
   *  -  NIRCAM_c_F250M
      -  jwst_nircam
      -  2.5008
      -  0.0601
      -  NIRCAM @ James Webb Space Telescope F250M filter
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex-atmo2023
   *  -  NIRCAM_c_F277W
      -  jwst_nircam
      -  2.7289
      -  0.0525
      -  NIRCAM @ James Webb Space Telescope F277W filter
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex-atmo2023
   *  -  NIRCAM_c_F300M
      -  jwst_nircam
      -  2.9818
      -  0.0462
      -  NIRCAM @ James Webb Space Telescope F300M filter
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex-atmo2023
   *  -  NIRCAM_c_F322W2
      -  jwst_nircam
      -  3.0751
      -  0.0443
      -  NIRCAM @ James Webb Space Telescope F322W2 filter
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex-atmo2023
   *  -  NIRCAM_c_F335M
      -  jwst_nircam
      -  3.3538
      -  0.0396
      -  NIRCAM @ James Webb Space Telescope F335M filter
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex-atmo2023
   *  -  NIRCAM_c_F356W
      -  jwst_nircam
      -  3.5290
      -  0.0373
      -  NIRCAM @ James Webb Space Telescope F356W filter
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex-atmo2023
   *  -  NIRCAM_c_F360M
      -  jwst_nircam
      -  3.6151
      -  0.0363
      -  NIRCAM @ James Webb Space Telescope F360M filter
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex-atmo2023
   *  -  NIRCAM_c_F410M
      -  jwst_nircam
      -  4.0720
      -  0.0322
      -  NIRCAM @ James Webb Space Telescope F410M filter
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex-atmo2023
   *  -  NIRCAM_c_F430M
      -  jwst_nircam
      -  4.2775
      -  0.0307
      -  NIRCAM @ James Webb Space Telescope F430M filter
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex-atmo2023
   *  -  NIRCAM_c_F444W
      -  jwst_nircam
      -  4.3442
      -  0.0303
      -  NIRCAM @ James Webb Space Telescope F444W filter
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex-atmo2023
   *  -  NIRCAM_c_F460M
      -  jwst_nircam
      -  4.6268
      -  0.0288
      -  NIRCAM @ James Webb Space Telescope F460M filter
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex-atmo2023
   *  -  NIRCAM_c_F480M
      -  jwst_nircam
      -  4.8123
      -  0.0280
      -  NIRCAM @ James Webb Space Telescope F480M filter
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex-atmo2023
   *  -  NIRCAM_p_F070W
      -  jwst_nircam
      -  0.7040
      -  0.6919
      -  NIRCAM @ James Webb Space Telescope F070W filter, mean of (A,B)
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex-atmo2023, bhac15, parsec, parsec2, sonora-flame-skimmer
   *  -  NIRCAM_p_F070Wa
      -  jwst_nircam
      -  0.7040
      -  0.6919
      -  NIRCAM @ James Webb Space Telescope F070W filter, module A
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F070Wb
      -  jwst_nircam
      -  0.7040
      -  0.6919
      -  NIRCAM @ James Webb Space Telescope F070W filter, module B
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F090W
      -  jwst_nircam
      -  0.9004
      -  0.4523
      -  NIRCAM @ James Webb Space Telescope F090W filter, mean of (A,B)
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex-atmo2023, bhac15, parsec, parsec2, sonora-flame-skimmer
   *  -  NIRCAM_p_F090Wa
      -  jwst_nircam
      -  0.9004
      -  0.4523
      -  NIRCAM @ James Webb Space Telescope F090W filter, module A
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F090Wb
      -  jwst_nircam
      -  0.9004
      -  0.4523
      -  NIRCAM @ James Webb Space Telescope F090W filter, module B
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F115W
      -  jwst_nircam
      -  1.1504
      -  0.2785
      -  NIRCAM @ James Webb Space Telescope F115W filter, mean of (A,B)
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex, bex-atmo2023, bhac15, parsec, parsec2, sonora-flame-skimmer
   *  -  NIRCAM_p_F115Wa
      -  jwst_nircam
      -  1.1504
      -  0.2785
      -  NIRCAM @ James Webb Space Telescope F115W filter, module A
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F115Wb
      -  jwst_nircam
      -  1.1504
      -  0.2785
      -  NIRCAM @ James Webb Space Telescope F115W filter, module B
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F140M
      -  jwst_nircam
      -  1.4040
      -  0.1849
      -  NIRCAM @ James Webb Space Telescope F140M filter, mean of (A,B)
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex-atmo2023, bhac15, parsec, parsec2, sonora-flame-skimmer
   *  -  NIRCAM_p_F140Ma
      -  jwst_nircam
      -  1.4040
      -  0.1849
      -  NIRCAM @ James Webb Space Telescope F140M filter, module A
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F140Mb
      -  jwst_nircam
      -  1.4040
      -  0.1849
      -  NIRCAM @ James Webb Space Telescope F140M filter, module B
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F150W
      -  jwst_nircam
      -  1.4941
      -  0.1618
      -  NIRCAM @ James Webb Space Telescope F150W filter, mean of (A,B)
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex, bex-atmo2023, bhac15, parsec, parsec2, sonora-flame-skimmer
   *  -  NIRCAM_p_F150W2
      -  jwst_nircam
      -  1.5423
      -  0.1519
      -  NIRCAM @ James Webb Space Telescope F150W2 filter, mean of (A,B)
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex-atmo2023, bhac15, parsec, parsec2, sonora-flame-skimmer
   *  -  NIRCAM_p_F150W2a
      -  jwst_nircam
      -  1.5423
      -  0.1519
      -  NIRCAM @ James Webb Space Telescope F150W2 filter, module A
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F150W2b
      -  jwst_nircam
      -  1.5423
      -  0.1519
      -  NIRCAM @ James Webb Space Telescope F150W2 filter, module B
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F150Wa
      -  jwst_nircam
      -  1.4941
      -  0.1618
      -  NIRCAM @ James Webb Space Telescope F150W filter, module A
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F150Wb
      -  jwst_nircam
      -  1.4941
      -  0.1618
      -  NIRCAM @ James Webb Space Telescope F150W filter, module B
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F162M
      -  jwst_nircam
      -  1.6249
      -  0.1361
      -  NIRCAM @ James Webb Space Telescope F162M filter, mean of (A,B)
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex-atmo2023, bhac15, parsec, parsec2, sonora-flame-skimmer
   *  -  NIRCAM_p_F162Ma
      -  jwst_nircam
      -  1.6249
      -  0.1361
      -  NIRCAM @ James Webb Space Telescope F162M filter, module A
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F162Mb
      -  jwst_nircam
      -  1.6249
      -  0.1361
      -  NIRCAM @ James Webb Space Telescope F162M filter, module B
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F164N
      -  jwst_nircam
      -  1.6450
      -  0.1329
      -  NIRCAM @ James Webb Space Telescope F164N filter, mean of (A,B)
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex-atmo2023, bhac15, sonora-flame-skimmer
   *  -  NIRCAM_p_F164Na
      -  jwst_nircam
      -  1.6450
      -  0.1329
      -  NIRCAM @ James Webb Space Telescope F164N filter, module A
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F164Nb
      -  jwst_nircam
      -  1.6450
      -  0.1329
      -  NIRCAM @ James Webb Space Telescope F164N filter, module B
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F182M
      -  jwst_nircam
      -  1.8393
      -  0.1058
      -  NIRCAM @ James Webb Space Telescope F182M filter, mean of (A,B)
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex-atmo2023, bhac15, parsec, parsec2, sonora-flame-skimmer
   *  -  NIRCAM_p_F182Ma
      -  jwst_nircam
      -  1.8393
      -  0.1058
      -  NIRCAM @ James Webb Space Telescope F182M filter, module A
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F182Mb
      -  jwst_nircam
      -  1.8393
      -  0.1058
      -  NIRCAM @ James Webb Space Telescope F182M filter, module B
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F187N
      -  jwst_nircam
      -  1.8740
      -  0.1018
      -  NIRCAM @ James Webb Space Telescope F187N filter, mean of (A,B)
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex-atmo2023, bhac15, sonora-flame-skimmer
   *  -  NIRCAM_p_F187Na
      -  jwst_nircam
      -  1.8740
      -  0.1018
      -  NIRCAM @ James Webb Space Telescope F187N filter, module A
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F187Nb
      -  jwst_nircam
      -  1.8740
      -  0.1018
      -  NIRCAM @ James Webb Space Telescope F187N filter, module B
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F200W
      -  jwst_nircam
      -  1.9695
      -  0.0919
      -  NIRCAM @ James Webb Space Telescope F200W filter, mean of (A,B)
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex, bex-atmo2023, bhac15, parsec, parsec2, sonora-flame-skimmer
   *  -  NIRCAM_p_F200Wa
      -  jwst_nircam
      -  1.9695
      -  0.0919
      -  NIRCAM @ James Webb Space Telescope F200W filter, module A
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F200Wb
      -  jwst_nircam
      -  1.9695
      -  0.0919
      -  NIRCAM @ James Webb Space Telescope F200W filter, module B
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F210M
      -  jwst_nircam
      -  2.0915
      -  0.0817
      -  NIRCAM @ James Webb Space Telescope F210M filter, mean of (A,B)
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex-atmo2023, bhac15, parsec, parsec2, sonora-flame-skimmer
   *  -  NIRCAM_p_F210Ma
      -  jwst_nircam
      -  2.0915
      -  0.0817
      -  NIRCAM @ James Webb Space Telescope F210M filter, module A
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F210Mb
      -  jwst_nircam
      -  2.0915
      -  0.0817
      -  NIRCAM @ James Webb Space Telescope F210M filter, module B
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F212N
      -  jwst_nircam
      -  2.1210
      -  0.0796
      -  NIRCAM @ James Webb Space Telescope F212N filter, mean of (A,B)
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex-atmo2023, bhac15, sonora-flame-skimmer
   *  -  NIRCAM_p_F212Na
      -  jwst_nircam
      -  2.1210
      -  0.0796
      -  NIRCAM @ James Webb Space Telescope F212N filter, module A
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F212Nb
      -  jwst_nircam
      -  2.1210
      -  0.0796
      -  NIRCAM @ James Webb Space Telescope F212N filter, module B
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F250M
      -  jwst_nircam
      -  2.5008
      -  0.0601
      -  NIRCAM @ James Webb Space Telescope F250M filter, mean of (A,B)
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex-atmo2023, bhac15, parsec, parsec2, sonora-flame-skimmer
   *  -  NIRCAM_p_F250Ma
      -  jwst_nircam
      -  2.5008
      -  0.0601
      -  NIRCAM @ James Webb Space Telescope F250M filter, module A
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F250Mb
      -  jwst_nircam
      -  2.5008
      -  0.0601
      -  NIRCAM @ James Webb Space Telescope F250M filter, module B
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F277W
      -  jwst_nircam
      -  2.7289
      -  0.0525
      -  NIRCAM @ James Webb Space Telescope F277W filter, mean of (A,B)
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex, bex-atmo2023, bhac15, parsec, parsec2, sonora-flame-skimmer
   *  -  NIRCAM_p_F277Wa
      -  jwst_nircam
      -  2.7289
      -  0.0525
      -  NIRCAM @ James Webb Space Telescope F277W filter, module A
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F277Wb
      -  jwst_nircam
      -  2.7289
      -  0.0525
      -  NIRCAM @ James Webb Space Telescope F277W filter, module B
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F300M
      -  jwst_nircam
      -  2.9818
      -  0.0462
      -  NIRCAM @ James Webb Space Telescope F300M filter, mean of (A,B)
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex-atmo2023, bhac15, parsec, parsec2, sonora-flame-skimmer
   *  -  NIRCAM_p_F300Ma
      -  jwst_nircam
      -  2.9818
      -  0.0462
      -  NIRCAM @ James Webb Space Telescope F300M filter, module A
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F300Mb
      -  jwst_nircam
      -  2.9818
      -  0.0462
      -  NIRCAM @ James Webb Space Telescope F300M filter, module B
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F322W2
      -  jwst_nircam
      -  3.0751
      -  0.0443
      -  NIRCAM @ James Webb Space Telescope F322W2 filter, mean of (A,B)
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex-atmo2023, bhac15, parsec, parsec2, sonora-flame-skimmer
   *  -  NIRCAM_p_F322W2a
      -  jwst_nircam
      -  3.0751
      -  0.0443
      -  NIRCAM @ James Webb Space Telescope F322W2 filter, module A
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F322W2b
      -  jwst_nircam
      -  3.0751
      -  0.0443
      -  NIRCAM @ James Webb Space Telescope F322W2 filter, module B
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F323N
      -  jwst_nircam
      -  3.2370
      -  0.0414
      -  NIRCAM @ James Webb Space Telescope F323N filter, mean of (A,B)
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex-atmo2023, bhac15, sonora-flame-skimmer
   *  -  NIRCAM_p_F323Na
      -  jwst_nircam
      -  3.2370
      -  0.0414
      -  NIRCAM @ James Webb Space Telescope F323N filter, module A
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F323Nb
      -  jwst_nircam
      -  3.2370
      -  0.0414
      -  NIRCAM @ James Webb Space Telescope F323N filter, module B
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F335M
      -  jwst_nircam
      -  3.3538
      -  0.0396
      -  NIRCAM @ James Webb Space Telescope F335M filter, mean of (A,B)
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex-atmo2023, bhac15, parsec, parsec2, sonora-flame-skimmer
   *  -  NIRCAM_p_F335Ma
      -  jwst_nircam
      -  3.3538
      -  0.0396
      -  NIRCAM @ James Webb Space Telescope F335M filter, module A
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F335Mb
      -  jwst_nircam
      -  3.3538
      -  0.0396
      -  NIRCAM @ James Webb Space Telescope F335M filter, module B
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F356W
      -  jwst_nircam
      -  3.5290
      -  0.0373
      -  NIRCAM @ James Webb Space Telescope F356W filter, mean of (A,B)
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex, bex-atmo2023, bhac15, parsec, parsec2, sonora-flame-skimmer
   *  -  NIRCAM_p_F356Wa
      -  jwst_nircam
      -  3.5290
      -  0.0373
      -  NIRCAM @ James Webb Space Telescope F356W filter, module A
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F356Wb
      -  jwst_nircam
      -  3.5290
      -  0.0373
      -  NIRCAM @ James Webb Space Telescope F356W filter, module B
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F360M
      -  jwst_nircam
      -  3.6151
      -  0.0363
      -  NIRCAM @ James Webb Space Telescope F360M filter, mean of (A,B)
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex-atmo2023, bhac15, parsec, parsec2, sonora-flame-skimmer
   *  -  NIRCAM_p_F360Ma
      -  jwst_nircam
      -  3.6151
      -  0.0363
      -  NIRCAM @ James Webb Space Telescope F360M filter, module A
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F360Mb
      -  jwst_nircam
      -  3.6151
      -  0.0363
      -  NIRCAM @ James Webb Space Telescope F360M filter, module B
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F405N
      -  jwst_nircam
      -  4.0520
      -  0.0323
      -  NIRCAM @ James Webb Space Telescope F405N filter, mean of (A,B)
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex-atmo2023, bhac15, sonora-flame-skimmer
   *  -  NIRCAM_p_F405Na
      -  jwst_nircam
      -  4.0520
      -  0.0323
      -  NIRCAM @ James Webb Space Telescope F405N filter, module A
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F405Nb
      -  jwst_nircam
      -  4.0520
      -  0.0323
      -  NIRCAM @ James Webb Space Telescope F405N filter, module B
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F410M
      -  jwst_nircam
      -  4.0720
      -  0.0322
      -  NIRCAM @ James Webb Space Telescope F410M filter, mean of (A,B)
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex-atmo2023, bhac15, parsec, parsec2, sonora-flame-skimmer
   *  -  NIRCAM_p_F410Ma
      -  jwst_nircam
      -  4.0720
      -  0.0322
      -  NIRCAM @ James Webb Space Telescope F410M filter, module A
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F410Mb
      -  jwst_nircam
      -  4.0720
      -  0.0322
      -  NIRCAM @ James Webb Space Telescope F410M filter, module B
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F430M
      -  jwst_nircam
      -  4.2775
      -  0.0307
      -  NIRCAM @ James Webb Space Telescope F430M filter, mean of (A,B)
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex-atmo2023, bhac15, parsec, parsec2, sonora-flame-skimmer
   *  -  NIRCAM_p_F430Ma
      -  jwst_nircam
      -  4.2775
      -  0.0307
      -  NIRCAM @ James Webb Space Telescope F430M filter, module A
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F430Mb
      -  jwst_nircam
      -  4.2775
      -  0.0307
      -  NIRCAM @ James Webb Space Telescope F430M filter, module B
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F444W
      -  jwst_nircam
      -  4.3442
      -  0.0303
      -  NIRCAM @ James Webb Space Telescope F444W filter, mean of (A,B)
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex, bex-atmo2023, bhac15, parsec, parsec2, sonora-flame-skimmer
   *  -  NIRCAM_p_F444Wa
      -  jwst_nircam
      -  4.3442
      -  0.0303
      -  NIRCAM @ James Webb Space Telescope F444W filter, module A
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F444Wb
      -  jwst_nircam
      -  4.3442
      -  0.0303
      -  NIRCAM @ James Webb Space Telescope F444W filter, module B
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F460M
      -  jwst_nircam
      -  4.6268
      -  0.0288
      -  NIRCAM @ James Webb Space Telescope F460M filter, mean of (A,B)
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex-atmo2023, bhac15, parsec, parsec2, sonora-flame-skimmer
   *  -  NIRCAM_p_F460Ma
      -  jwst_nircam
      -  4.6268
      -  0.0288
      -  NIRCAM @ James Webb Space Telescope F460M filter, module A
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F460Mb
      -  jwst_nircam
      -  4.6268
      -  0.0288
      -  NIRCAM @ James Webb Space Telescope F460M filter, module B
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F466N
      -  jwst_nircam
      -  4.6540
      -  0.0287
      -  NIRCAM @ James Webb Space Telescope F466N filter, mean of (A,B)
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex-atmo2023, bhac15, sonora-flame-skimmer
   *  -  NIRCAM_p_F466Na
      -  jwst_nircam
      -  4.6540
      -  0.0287
      -  NIRCAM @ James Webb Space Telescope F466N filter, module A
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F466Nb
      -  jwst_nircam
      -  4.6540
      -  0.0287
      -  NIRCAM @ James Webb Space Telescope F466N filter, module B
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F470N
      -  jwst_nircam
      -  4.7080
      -  0.0285
      -  NIRCAM @ James Webb Space Telescope F470N filter, mean of (A,B)
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex-atmo2023, bhac15, sonora-flame-skimmer
   *  -  NIRCAM_p_F470Na
      -  jwst_nircam
      -  4.7080
      -  0.0285
      -  NIRCAM @ James Webb Space Telescope F470N filter, module A
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F470Nb
      -  jwst_nircam
      -  4.7080
      -  0.0285
      -  NIRCAM @ James Webb Space Telescope F470N filter, module B
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F480M
      -  jwst_nircam
      -  4.8123
      -  0.0280
      -  NIRCAM @ James Webb Space Telescope F480M filter, mean of (A,B)
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bex-atmo2023, bhac15, parsec, parsec2, sonora-flame-skimmer
   *  -  NIRCAM_p_F480Ma
      -  jwst_nircam
      -  4.8123
      -  0.0280
      -  NIRCAM @ James Webb Space Telescope F480M filter, module A
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRCAM_p_F480Mb
      -  jwst_nircam
      -  4.8123
      -  0.0280
      -  NIRCAM @ James Webb Space Telescope F480M filter, module B
      -  Horner & Rieke, Proc. SPIE 5487, 628 (2004)
      -  atmo2020, atmo2023, bhac15
   *  -  NIRISS_c_F277W
      -  jwst_niriss
      -  2.7289
      -  0.0525
      -  NIRISS @ James Webb Space Telescope F277W coronagraphic filter
      -  Doyon et al., SPIE 844, 84422R (2012) 
      -  atmo2020, atmo2023
   *  -  NIRISS_c_F380M
      -  jwst_niriss
      -  3.8284
      -  0.0342
      -  NIRISS @ James Webb Space Telescope F380M coronagraphic filter
      -  Doyon et al., SPIE 844, 84422R (2012) 
      -  atmo2020, atmo2023
   *  -  NIRISS_c_F430M
      -  jwst_niriss
      -  4.2775
      -  0.0307
      -  NIRISS @ James Webb Space Telescope F430M coronagraphic filter
      -  Doyon et al., SPIE 844, 84422R (2012) 
      -  atmo2020, atmo2023
   *  -  NIRISS_c_F480M
      -  jwst_niriss
      -  4.8123
      -  0.0280
      -  NIRISS @ James Webb Space Telescope F480M coronagraphic filter
      -  Doyon et al., SPIE 844, 84422R (2012) 
      -  atmo2020, atmo2023
   *  -  NIRISS_p_F090W
      -  jwst_niriss
      -  0.9004
      -  0.4523
      -  NIRISS @ James Webb Space Telescope F090W filter
      -  Doyon et al., SPIE 844, 84422R (2012) 
      -  atmo2020, atmo2023, bex-atmo2023
   *  -  NIRISS_p_F115W
      -  jwst_niriss
      -  1.1504
      -  0.2785
      -  NIRISS @ James Webb Space Telescope F115W filter
      -  Doyon et al., SPIE 844, 84422R (2012) 
      -  atmo2020, atmo2023, bex-atmo2023
   *  -  NIRISS_p_F140M
      -  jwst_niriss
      -  1.4040
      -  0.1849
      -  NIRISS @ James Webb Space Telescope F140M filter
      -  Doyon et al., SPIE 844, 84422R (2012) 
      -  atmo2020, atmo2023, bex-atmo2023
   *  -  NIRISS_p_F150W
      -  jwst_niriss
      -  1.4941
      -  0.1618
      -  NIRISS @ James Webb Space Telescope F150W filter
      -  Doyon et al., SPIE 844, 84422R (2012) 
      -  atmo2020, atmo2023, bex-atmo2023
   *  -  NIRISS_p_F158M
      -  jwst_niriss
      -  1.5866
      -  0.1431
      -  NIRISS @ James Webb Space Telescope F158M filter
      -  Doyon et al., SPIE 844, 84422R (2012) 
      -  atmo2020, atmo2023, bex-atmo2023
   *  -  NIRISS_p_F200W
      -  jwst_niriss
      -  1.9695
      -  0.0919
      -  NIRISS @ James Webb Space Telescope F200W filter
      -  Doyon et al., SPIE 844, 84422R (2012) 
      -  atmo2020, atmo2023, bex-atmo2023
   *  -  NIRISS_p_F277W
      -  jwst_niriss
      -  2.7289
      -  0.0525
      -  NIRISS @ James Webb Space Telescope F277W filter
      -  Doyon et al., SPIE 844, 84422R (2012) 
      -  atmo2020, atmo2023, bex-atmo2023
   *  -  NIRISS_p_F356W
      -  jwst_niriss
      -  3.5290
      -  0.0373
      -  NIRISS @ James Webb Space Telescope F356W filter
      -  Doyon et al., SPIE 844, 84422R (2012) 
      -  atmo2020, atmo2023, bex-atmo2023
   *  -  NIRISS_p_F380M
      -  jwst_niriss
      -  3.8284
      -  0.0342
      -  NIRISS @ James Webb Space Telescope F380M filter
      -  Doyon et al., SPIE 844, 84422R (2012) 
      -  atmo2020, atmo2023, bex-atmo2023
   *  -  NIRISS_p_F430M
      -  jwst_niriss
      -  4.2775
      -  0.0307
      -  NIRISS @ James Webb Space Telescope F430M filter
      -  Doyon et al., SPIE 844, 84422R (2012) 
      -  atmo2020, atmo2023, bex-atmo2023
   *  -  NIRISS_p_F444W
      -  jwst_niriss
      -  4.3442
      -  0.0303
      -  NIRISS @ James Webb Space Telescope F444W filter
      -  Doyon et al., SPIE 844, 84422R (2012) 
      -  atmo2020, atmo2023, bex-atmo2023
   *  -  NIRISS_p_F480M
      -  jwst_niriss
      -  4.8123
      -  0.0280
      -  NIRISS @ James Webb Space Telescope F480M filter
      -  Doyon et al., SPIE 844, 84422R (2012) 
      -  atmo2020, atmo2023, bex-atmo2023
   *  -  NIRSPEC_CLEAR
      -  jwst_nirspec
      -  3.0090
      -  0.0456
      -  NIRISS @ James Webb Space Telescope CLEAR filter
      -  Jakobsen et al., A&A 661, A80 (2022)
      -  parsec, parsec2
   *  -  NIRSPEC_F070LP
      -  jwst_nirspec
      -  3.3466
      -  0.0398
      -  NIRISS @ James Webb Space Telescope F070LP filter
      -  Jakobsen et al., A&A 661, A80 (2022)
      -  parsec, parsec2
   *  -  NIRSPEC_F140X
      -  jwst_nirspec
      -  1.4364
      -  0.1759
      -  NIRISS @ James Webb Space Telescope F140X filter
      -  Jakobsen et al., A&A 661, A80 (2022)
      -  parsec, parsec2
   *  -  PS1_open
      -  panstarrs
      -  0.7461
      -  0.6264
      -  Panstarrs DR1 open filter
      -  Magnier et al., ApJS, 251, 6 (2020)
      -  atmo2020, atmo2023
   *  -  R
      -  bessell
      -  0.6535
      -  0.7759
      -  Johnson-Cousins R-band filter
      -  Bessell, PASP 102, 1181 (1990)
      -  bex, bhac15, bt-settl, dartmouth, geneva, mist, parsec, parsec2, pm13, spots, starevol
   *  -  Roman_CGI_1A
      -  roman_cgi
      -  0.5548
      -  0.9868
      -  Roman CGI 1A filter
      -  Riggs et al., Proceedings of the SPIE, Volume 11823 (2021)
      -  sonora-flame-skimmer
   *  -  Roman_CGI_1B
      -  roman_cgi
      -  0.5745
      -  0.9399
      -  Roman CGI 1B filter
      -  Riggs et al., Proceedings of the SPIE, Volume 11823 (2021)
      -  sonora-flame-skimmer
   *  -  Roman_CGI_1C
      -  roman_cgi
      -  0.5947
      -  0.8943
      -  Roman CGI 1C filter
      -  Riggs et al., Proceedings of the SPIE, Volume 11823 (2021)
      -  sonora-flame-skimmer
   *  -  Roman_CGI_1F
      -  roman_cgi
      -  0.5738
      -  0.9415
      -  Roman CGI 1F filter
      -  Riggs et al., Proceedings of the SPIE, Volume 11823 (2021)
      -  sonora-flame-skimmer
   *  -  Roman_CGI_2A
      -  roman_cgi
      -  0.6142
      -  0.8528
      -  Roman CGI 2A filter
      -  Riggs et al., Proceedings of the SPIE, Volume 11823 (2021)
      -  sonora-flame-skimmer
   *  -  Roman_CGI_2B
      -  roman_cgi
      -  0.6394
      -  0.8025
      -  Roman CGI 2B filter
      -  Riggs et al., Proceedings of the SPIE, Volume 11823 (2021)
      -  sonora-flame-skimmer
   *  -  Roman_CGI_2C
      -  roman_cgi
      -  0.6560
      -  0.7713
      -  Roman CGI 2C filter
      -  Riggs et al., Proceedings of the SPIE, Volume 11823 (2021)
      -  sonora-flame-skimmer
   *  -  Roman_CGI_2F
      -  roman_cgi
      -  0.6594
      -  0.7651
      -  Roman CGI 2F filter
      -  Riggs et al., Proceedings of the SPIE, Volume 11823 (2021)
      -  sonora-flame-skimmer
   *  -  Roman_CGI_3A
      -  roman_cgi
      -  0.6806
      -  0.7279
      -  Roman CGI 3A filter
      -  Riggs et al., Proceedings of the SPIE, Volume 11823 (2021)
      -  sonora-flame-skimmer
   *  -  Roman_CGI_3B
      -  roman_cgi
      -  0.7023
      -  0.6921
      -  Roman CGI 3B filter
      -  Riggs et al., Proceedings of the SPIE, Volume 11823 (2021)
      -  sonora-flame-skimmer
   *  -  Roman_CGI_3C
      -  roman_cgi
      -  0.7259
      -  0.6557
      -  Roman CGI 3C filter
      -  Riggs et al., Proceedings of the SPIE, Volume 11823 (2021)
      -  sonora-flame-skimmer
   *  -  Roman_CGI_3D
      -  roman_cgi
      -  0.7533
      -  0.6164
      -  Roman CGI 3D filter
      -  Riggs et al., Proceedings of the SPIE, Volume 11823 (2021)
      -  sonora-flame-skimmer
   *  -  Roman_CGI_3E
      -  roman_cgi
      -  0.7771
      -  0.5847
      -  Roman CGI 3E filter
      -  Riggs et al., Proceedings of the SPIE, Volume 11823 (2021)
      -  sonora-flame-skimmer
   *  -  Roman_CGI_3F
      -  roman_cgi
      -  0.7293
      -  0.6506
      -  Roman CGI 3F filter
      -  Riggs et al., Proceedings of the SPIE, Volume 11823 (2021)
      -  sonora-flame-skimmer
   *  -  Roman_CGI_3G
      -  roman_cgi
      -  0.7525
      -  0.6175
      -  Roman CGI 3G filter
      -  Riggs et al., Proceedings of the SPIE, Volume 11823 (2021)
      -  sonora-flame-skimmer
   *  -  Roman_CGI_4A
      -  roman_cgi
      -  0.7917
      -  0.5664
      -  Roman CGI 4A filter
      -  Riggs et al., Proceedings of the SPIE, Volume 11823 (2021)
      -  sonora-flame-skimmer
   *  -  Roman_CGI_4B
      -  roman_cgi
      -  0.8239
      -  0.5285
      -  Roman CGI 4B filter
      -  Riggs et al., Proceedings of the SPIE, Volume 11823 (2021)
      -  sonora-flame-skimmer
   *  -  Roman_CGI_4C
      -  roman_cgi
      -  0.8565
      -  0.4934
      -  Roman CGI 4C filter
      -  Riggs et al., Proceedings of the SPIE, Volume 11823 (2021)
      -  sonora-flame-skimmer
   *  -  Roman_CGI_4F
      -  roman_cgi
      -  0.8255
      -  0.5267
      -  Roman CGI 4F filter
      -  Riggs et al., Proceedings of the SPIE, Volume 11823 (2021)
      -  sonora-flame-skimmer
   *  -  Roman_WFI_F062
      -  roman_wfi
      -  0.6200
      -  0.8409
      -  Roman WFI F062 filter
      -  https://roman.gsfc.nasa.gov/science/WFI_technical.html
      -  sonora-flame-skimmer
   *  -  Roman_WFI_F087
      -  roman_wfi
      -  0.8690
      -  0.4808
      -  Roman WFI F087 filter
      -  https://roman.gsfc.nasa.gov/science/WFI_technical.html
      -  sonora-flame-skimmer
   *  -  Roman_WFI_F106
      -  roman_wfi
      -  1.0600
      -  0.3299
      -  Roman WFI F106 filter
      -  https://roman.gsfc.nasa.gov/science/WFI_technical.html
      -  sonora-flame-skimmer
   *  -  Roman_WFI_F129
      -  roman_wfi
      -  1.2930
      -  0.2187
      -  Roman WFI F129 filter
      -  https://roman.gsfc.nasa.gov/science/WFI_technical.html
      -  sonora-flame-skimmer
   *  -  Roman_WFI_F146
      -  roman_wfi
      -  1.4640
      -  0.1691
      -  Roman WFI F146 filter
      -  https://roman.gsfc.nasa.gov/science/WFI_technical.html
      -  sonora-flame-skimmer
   *  -  Roman_WFI_F158
      -  roman_wfi
      -  1.5770
      -  0.1450
      -  Roman WFI F158 filter
      -  https://roman.gsfc.nasa.gov/science/WFI_technical.html
      -  sonora-flame-skimmer
   *  -  Roman_WFI_F184
      -  roman_wfi
      -  1.8420
      -  0.1051
      -  Roman WFI F184 filter
      -  https://roman.gsfc.nasa.gov/science/WFI_technical.html
      -  sonora-flame-skimmer
   *  -  Roman_WFI_F213
      -  roman_wfi
      -  2.1250
      -  0.0793
      -  Roman WFI F213 filter
      -  https://roman.gsfc.nasa.gov/science/WFI_technical.html
      -  sonora-flame-skimmer
   *  -  SDSS_g
      -  sdss
      -  0.4751
      -  1.2030
      -  Sloan Digital Sky Survey g-band filter
      -  Fukugita et al., AJ, 111, 1748 (1996)
      -  ames-cond, ames-dusty, bt-settl, mist, nextgen, parsec, parsec2, sonora-flame-skimmer
   *  -  SDSS_i
      -  sdss
      -  0.7519
      -  0.6183
      -  Sloan Digital Sky Survey i-band filter
      -  Fukugita et al., AJ, 111, 1748 (1996)
      -  ames-cond, ames-dusty, bt-settl, mist, nextgen, parsec, parsec2, sonora-flame-skimmer
   *  -  SDSS_r
      -  sdss
      -  0.6204
      -  0.8400
      -  Sloan Digital Sky Survey r-band filter
      -  Fukugita et al., AJ, 111, 1748 (1996)
      -  ames-cond, ames-dusty, bt-settl, mist, nextgen, parsec, parsec2, sonora-flame-skimmer
   *  -  SDSS_u
      -  sdss
      -  0.3572
      -  1.5836
      -  Sloan Digital Sky Survey u-band filter
      -  Fukugita et al., AJ, 111, 1748 (1996)
      -  ames-cond, ames-dusty, bt-settl, mist, nextgen, parsec, parsec2
   *  -  SDSS_z
      -  sdss
      -  0.8992
      -  0.4520
      -  Sloan Digital Sky Survey z-band filter
      -  Fukugita et al., AJ, 111, 1748 (1996)
      -  ames-cond, ames-dusty, bt-settl, mist, nextgen, parsec, parsec2, sonora-flame-skimmer
   *  -  SM_g
      -  skymapper
      -  0.5075
      -  1.1100
      -  SkyMapper g-band filter
      -  Keller et al., PASA, 24, 1 (2007)
      -  parsec, parsec2
   *  -  SM_i
      -  skymapper
      -  0.7768
      -  0.5851
      -  SkyMapper i-band filter
      -  Keller et al., PASA, 24, 1 (2007)
      -  parsec, parsec2
   *  -  SM_r
      -  skymapper
      -  0.6138
      -  0.8535
      -  SkyMapper r-band filter
      -  Keller et al., PASA, 24, 1 (2007)
      -  parsec, parsec2
   *  -  SM_u
      -  skymapper
      -  0.3493
      -  1.6112
      -  SkyMapper u-band filter
      -  Keller et al., PASA, 24, 1 (2007)
      -  parsec, parsec2
   *  -  SM_v
      -  skymapper
      -  0.3836
      -  1.4940
      -  SkyMapper v-band filter
      -  Keller et al., PASA, 24, 1 (2007)
      -  parsec, parsec2
   *  -  SM_z
      -  skymapper
      -  0.9146
      -  0.4382
      -  SkyMapper z-band filter
      -  Keller et al., PASA, 24, 1 (2007)
      -  parsec, parsec2
   *  -  SPH_H
      -  sphere
      -  1.6250
      -  0.1362
      -  SPHERE IRDIS @ VLT H-band filter
      -  Krol et al., Proc. SPIE 8168 (2011)
      -  ames-cond, ames-dusty, atmo2020, atmo2023, bex, bex-atmo2023, bex-cond, bex-dusty, bhac15, bt-settl, nextgen, sonora-flame-skimmer
   *  -  SPH_H2
      -  sphere
      -  1.5930
      -  0.1420
      -  SPHERE IRDIS @ VLT H2 filter (dual band: H2-H3)
      -  Krol et al., Proc. SPIE 8168 (2011)
      -  ames-cond, ames-dusty, atmo2020, atmo2023, bex, bex-atmo2023, bex-cond, bex-dusty, bhac15, bt-settl, nextgen, sonora-flame-skimmer
   *  -  SPH_H3
      -  sphere
      -  1.6670
      -  0.1292
      -  SPHERE IRDIS @ VLT H3 filter (dual band: H2-H3)
      -  Krol et al., Proc. SPIE 8168 (2011)
      -  ames-cond, ames-dusty, atmo2020, atmo2023, bex, bex-atmo2023, bex-cond, bex-dusty, bhac15, bt-settl, nextgen, sonora-flame-skimmer
   *  -  SPH_H4
      -  sphere
      -  1.7330
      -  0.1193
      -  SPHERE IRDIS @ VLT H4 filter (dual band: H3-H4)
      -  Krol et al., Proc. SPIE 8168 (2011)
      -  ames-cond, ames-dusty, atmo2020, atmo2023, bhac15, bt-settl, nextgen
   *  -  SPH_J
      -  sphere
      -  1.2450
      -  0.2365
      -  SPHERE IRDIS @ VLT J-band filter
      -  Krol et al., Proc. SPIE 8168 (2011)
      -  ames-cond, ames-dusty, atmo2020, atmo2023, bex, bex-atmo2023, bex-cond, bex-dusty, bhac15, bt-settl, nextgen, sonora-flame-skimmer
   *  -  SPH_J2
      -  sphere
      -  1.1900
      -  0.2597
      -  SPHERE IRDIS @ VLT J2 filter (dual band: J2-J3)
      -  Krol et al., Proc. SPIE 8168 (2011)
      -  ames-cond, ames-dusty, atmo2020, atmo2023, bex, bex-atmo2023, bhac15, bt-settl, nextgen, sonora-flame-skimmer
   *  -  SPH_J3
      -  sphere
      -  1.2730
      -  0.2258
      -  SPHERE IRDIS @ VLT J3 filter (dual band: J2-J3)
      -  Krol et al., Proc. SPIE 8168 (2011)
      -  ames-cond, ames-dusty, atmo2020, atmo2023, bex, bex-atmo2023, bhac15, bt-settl, nextgen, sonora-flame-skimmer
   *  -  SPH_K
      -  sphere
      -  2.1820
      -  0.0757
      -  SPHERE IRDIS @ VLT Ks-band filter
      -  Krol et al., Proc. SPIE 8168 (2011)
      -  ames-cond, ames-dusty, atmo2020, atmo2023, bex, bex-atmo2023, bex-cond, bex-dusty, bhac15, bt-settl, nextgen, sonora-flame-skimmer
   *  -  SPH_K1
      -  sphere
      -  2.1100
      -  0.0804
      -  SPHERE IRDIS @ VLT K1 filter (dual band: K1-K2)
      -  Krol et al., Proc. SPIE 8168 (2011)
      -  ames-cond, ames-dusty, atmo2020, atmo2023, bex, bex-atmo2023, bex-cond, bex-dusty, bhac15, bt-settl, nextgen, sonora-flame-skimmer
   *  -  SPH_K2
      -  sphere
      -  2.2510
      -  0.0717
      -  SPHERE IRDIS @ VLT K2 filter (dual band: K1-K2)
      -  Krol et al., Proc. SPIE 8168 (2011)
      -  ames-cond, ames-dusty, atmo2020, atmo2023, bex, bex-atmo2023, bex-cond, bex-dusty, bhac15, bt-settl, nextgen, sonora-flame-skimmer
   *  -  SPH_NDH
      -  sphere
      -  1.5930
      -  0.1420
      -  SPHERE IRDIS @ VLT ND_H filter (dual band: ND_H-H23)
      -  Krol et al., Proc. SPIE 8168 (2011)
      -  ames-cond, ames-dusty, bhac15, bt-settl, nextgen
   *  -  SPH_Y
      -  sphere
      -  1.0430
      -  0.3411
      -  SPHERE IRDIS @ VLT Y-band filter
      -  Krol et al., Proc. SPIE 8168 (2011)
      -  ames-cond, ames-dusty, atmo2020, atmo2023, bex, bex-atmo2023, bex-cond, bex-dusty, bhac15, bt-settl, nextgen, sonora-flame-skimmer
   *  -  SPH_Y2
      -  sphere
      -  1.0220
      -  0.3558
      -  SPHERE IRDIS @ VLT Y2 filter (dual band: Y2-Y3)
      -  Krol et al., Proc. SPIE 8168 (2011)
      -  ames-cond, ames-dusty, atmo2020, atmo2023, bhac15, bt-settl, nextgen
   *  -  SPH_Y3
      -  sphere
      -  1.0760
      -  0.3198
      -  SPHERE IRDIS @ VLT Y3 filter (dual band: Y2-Y3)
      -  Krol et al., Proc. SPIE 8168 (2011)
      -  ames-cond, ames-dusty, atmo2020, atmo2023, bhac15, bt-settl, nextgen
   *  -  T_B
      -  tycho
      -  0.4280
      -  1.3485
      -  Tycho B-band filter
      -  HÃ¸g et al., A&A 355, L27 (2000)
      -  mist
   *  -  T_V
      -  tycho
      -  0.5340
      -  1.0392
      -  Tycho V-band filter
      -  HÃ¸g et al., A&A 355, L27 (2000)
      -  mist
   *  -  U
      -  bessell
      -  0.3656
      -  1.5548
      -  Johnson-Cousins U-band filter
      -  Bessell, PASP 102, 1181 (1990)
      -  bt-settl, geneva, mist, pm13, starevol
   *  -  UKIDSS_h
      -  ukirt
      -  1.6313
      -  0.1352
      -  UKIRT Infrared Deep Sky Survey h-band filter
      -  Lawrence et al., MNRAS 379, 1599 (2007)
      -  bhac15, sonora-flame-skimmer
   *  -  UKIDSS_j
      -  ukirt
      -  1.2483
      -  0.2352
      -  UKIRT Infrared Deep Sky Survey j-band filter
      -  Lawrence et al., MNRAS 379, 1599 (2007)
      -  bhac15, sonora-flame-skimmer
   *  -  UKIDSS_k
      -  ukirt
      -  2.2010
      -  0.0745
      -  UKIRT Infrared Deep Sky Survey k-band filter
      -  Lawrence et al., MNRAS 379, 1599 (2007)
      -  bhac15, sonora-flame-skimmer
   *  -  UKIDSS_y
      -  ukirt
      -  1.0305
      -  0.3498
      -  UKIRT Infrared Deep Sky Survey h-band filter
      -  Lawrence et al., MNRAS 379, 1599 (2007)
      -  bhac15, sonora-flame-skimmer
   *  -  UKIDSS_z
      -  ukirt
      -  0.8817
      -  0.4684
      -  UKIRT Infrared Deep Sky Survey h-band filter
      -  Lawrence et al., MNRAS 379, 1599 (2007)
      -  bhac15, sonora-flame-skimmer
   *  -  Ux
      -  bessell
      -  0.3656
      -  1.5548
      -  Johnson-Cousins U_X-band filter
      -  Bessell, PASP 102, 1181 (1990)
      -  parsec, parsec2
   *  -  V
      -  bessell
      -  0.5525
      -  1.0000
      -  Johnson-Cousins V-band filter
      -  Bessell, PASP 102, 1181 (1990)
      -  bhac15, bt-settl, dartmouth, geneva, mist, parsec, parsec2, pm13, spots, starevol
   *  -  W1
      -  wise
      -  3.3172
      -  0.0402
      -  Wide-field Infrared Survey Explorer (WISE) W1-band filter
      -  Wright et al., AJ 140, 1868 (2010)
      -  ames-cond, ames-dusty, atmo2020, atmo2023, bex, bex-atmo2023, bt-settl, mist, nextgen, parsec, parsec2, pm13, sonora-bobcat, sonora-flame-skimmer, sonora-red-diamondback, spots
   *  -  W2
      -  wise
      -  4.5501
      -  0.0292
      -  Wide-field Infrared Survey Explorer (WISE) W2-band filter
      -  Wright et al., AJ 140, 1868 (2010)
      -  ames-cond, ames-dusty, atmo2020, atmo2023, bex, bex-atmo2023, bt-settl, mist, nextgen, parsec, parsec2, pm13, sonora-bobcat, sonora-flame-skimmer, sonora-red-diamondback
   *  -  W3
      -  wise
      -  11.7281
      -  0.0405
      -  Wide-field Infrared Survey Explorer (WISE) W1-band filter
      -  Wright et al., AJ 140, 1868 (2010)
      -  ames-cond, ames-dusty, atmo2020, atmo2023, bex, bex-atmo2023, bt-settl, mist, nextgen, parsec, parsec2, pm13, sonora-bobcat, sonora-flame-skimmer, sonora-red-diamondback
   *  -  W4
      -  wise
      -  22.0883
      -  0.0343
      -  Wide-field Infrared Survey Explorer (WISE) W1-band filter
      -  Wright et al., AJ 140, 1868 (2010)
      -  ames-cond, ames-dusty, atmo2020, atmo2023, bex, bex-atmo2023, bt-settl, mist, nextgen, parsec, parsec2, pm13, sonora-bobcat, sonora-flame-skimmer, sonora-red-diamondback
   *  -  g
      -  panstarrs
      -  0.4957
      -  1.1550
      -  Panstarrs DR1 g-band filter
      -  Magnier et al., ApJS, 251, 6 (2020)
      -  ames-cond, ames-dusty, atmo2020, atmo2023, bhac15, bt-settl, nextgen, parsec
   *  -  i
      -  panstarrs
      -  0.7522
      -  0.6280
      -  Panstarrs DR1 i-band filter
      -  Magnier et al., ApJS, 251, 6 (2020)
      -  ames-cond, ames-dusty, atmo2020, atmo2023, bhac15, bt-settl, nextgen, parsec
   *  -  logL
      -  hr
      -  0.0000
      -  0.0000
      -  bolometric luminosity of the object [log10[L_sun]]
      -  -
      -  ames-cond, ames-dusty, atmo2020, atmo2023, b97, bex, bex-atmo2023, bex-cond, bex-dusty, bhac15, bt-settl, dartmouth, geneva, mist, nextgen, parsec, parsec2, pm13, sonora-bobcat, sonora-flame-skimmer, sonora-red-diamondback, spots, starevol, yapsi
   *  -  logR
      -  hr
      -  0.0000
      -  0.0000
      -  log10(radius) of the object (unit: R_sun or R_jup)
      -  -
      -  ames-cond, ames-dusty, atmo2020, atmo2023, b97, bex, bex-atmo2023, bex-cond, bex-dusty, bhac15, bt-settl, dartmouth, geneva, mist, nextgen, parsec, parsec2, pm13, sb12, sonora-bobcat, sonora-flame-skimmer, sonora-red-diamondback, spots, starevol, yapsi
   *  -  logT
      -  hr
      -  0.0000
      -  0.0000
      -  log10(effective temperature) of the object (unit: K)
      -  -
      -  ames-cond, ames-dusty, atmo2020, atmo2023, b97, bex, bex-atmo2023, bhac15, bt-settl, dartmouth, geneva, mist, nextgen, parsec, parsec2, pm13, sonora-bobcat, sonora-flame-skimmer, sonora-red-diamondback, spots, starevol, yapsi
   *  -  logg
      -  hr
      -  0.0000
      -  0.0000
      -  surface gravity of the object [log10[gcm-2]]
      -  -
      -  ames-cond, ames-dusty, atmo2020, atmo2023, b97, bex, bex-atmo2023, bhac15, bt-settl, dartmouth, geneva, mist, nextgen, parsec, parsec2, pm13, sb12, sonora-bobcat, sonora-flame-skimmer, sonora-red-diamondback, spots, starevol, yapsi
   *  -  r
      -  panstarrs
      -  0.6211
      -  0.8430
      -  Panstarrs DR1 r-band filter
      -  Magnier et al., ApJS, 251, 6 (2020)
      -  ames-cond, ames-dusty, atmo2020, atmo2023, bhac15, bt-settl, nextgen, parsec
   *  -  w
      -  panstarrs
      -  0.7980
      -  0.5587
      -  Panstarrs DR1 w filter
      -  Magnier et al., ApJS, 251, 6 (2020)
      -  atmo2020, atmo2023
   *  -  y
      -  panstarrs
      -  0.9707
      -  0.3950
      -  Panstarrs DR1 y-band filter
      -  Magnier et al., ApJS, 251, 6 (2020)
      -  ames-cond, ames-dusty, atmo2020, atmo2023, bhac15, bt-settl, nextgen, parsec
   *  -  z
      -  panstarrs
      -  0.8671
      -  0.4870
      -  Panstarrs DR1 z-band filter
      -  Magnier et al., ApJS, 251, 6 (2020)
      -  ames-cond, ames-dusty, atmo2020, atmo2023, bhac15, bt-settl, nextgen, parsec
