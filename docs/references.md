# Citing and references

## Citation

If you use bayes2mt, please cite

> Seo, M.-S., Han, S., Kim, W.-Y., & Kim, Y. (2026). Rupture properties, source scaling, and directivity of small
> intraplate earthquakes: insights from a dense seismic network and Moho-reflected phases in the southern Korean
> Peninsula. *Journal of Geophysical Research: Solid Earth*, 131(12), e2026JB034736.
> <https://doi.org/10.1029/2026JB034736>

together with the methods and software below that your work relies on. The data and scripts of the paper, with
bayes2mt 0.1.3, are archived at [doi:10.5281/zenodo.24281983](https://doi.org/10.5281/zenodo.24281983).

## Methods

| What bayes2mt does | Module | References |
|---|---|---|
| Second-degree moments from apparent durations | `geometry`, `moments` | Backus (1977); Silver (1983); McGuire (2004) |
| ASTFs by EGF deconvolution (projected Landweber) | `pld` | Mori & Frankel (1990); Bertero et al. (1997); Lanza et al. (1999) |
| Deterministic inversion (semidefinite program) | `deterministic` | McGuire (2004); McGuire (2017) |
| Bayesian inversion: Cholesky parameterization | `bayesian` | Atterholt & Ross (2022); Guo et al. (2025) |
| Bayesian inversion: sampled data noise (hierarchical) | `bayesian` | Malinverno & Briggs (2004) |
| Representative model (medoid) | `moments` | Mills et al. (2025) |
| Stress drop of an elliptical crack | `stressdrop` | Eshelby (1957); McGuire & Kaneko (2018) |
| Static stress drop of a slip distribution, and its average | `stressdrop` | Andrews (1980); Ripperger & Mai (2004); Noda et al. (2013) |
| Dynamic ruptures of examples 04 and 05 | `synthetic`, `examples/data/dynamic` | Premus et al. (2020); Harris et al. (2018) |
| Default velocity model for take-off angles | `geometry` | Kim & Kim (1983), as a 1-D gradient model |

## Software

| Package | Used for | References |
|---|---|---|
| [BayesBay](https://bayes-bay.readthedocs.io) | Markov chain Monte Carlo sampling | Magrini et al. (2025) |
| [CVXPY](https://www.cvxpy.org) with [SCS](https://www.cvxgrp.org/scs/) | Semidefinite program | Diamond & Boyd (2016); Agrawal et al. (2018); O'Donoghue et al. (2016) |
| [ObsPy](https://docs.obspy.org) (with TauP) | Waveforms, take-off angles, beach balls | Beyreuther et al. (2010); Crotwell et al. (1999) |
| [ArviZ](https://python.arviz.org) | Convergence diagnostics, density estimates | Kumar et al. (2019); Martin et al. (2026) |
| [NumPy](https://numpy.org), [SciPy](https://scipy.org) | Numerical computing | Harris et al. (2020); Virtanen et al. (2020) |
| [Numba](https://numba.pydata.org) | Fast medoid search | Lam et al. (2015) |
| [pandas](https://pandas.pydata.org) | Tables | McKinney (2010) |
| [Matplotlib](https://matplotlib.org) | Figures | Hunter (2007) |
| [ipywidgets](https://ipywidgets.readthedocs.io) | Interactive picker | — |
| [FD3D_TSN](https://github.com/JanPremus/fd3d_TSN) | Simulated the dynamic ruptures of examples 04 and 05 (not needed to run bayes2mt) | Premus et al. (2020) |

The deterministic inversion follows the MATLAB toolbox of McGuire (2017) and the scripts of Meng et al. (2020).
We thank Jeff McGuire and Haoran Meng for making them publicly available.

The dynamic ruptures of examples 04 and 05 were simulated with FD3D_TSN, the finite-difference dynamic-rupture code
of Jan Premus and František Gallovič ([Premus et al., 2020](https://doi.org/10.1785/0220190374);
[github.com/JanPremus/fd3d_TSN](https://github.com/JanPremus/fd3d_TSN), GNU General Public License). For these runs
a local copy of the code was given a forced nucleation front and, for the two pulse-like ruptures of example 04,
cell-by-cell input of the friction parameters; bayes2mt distributes only the resulting slip rates, not the code.
We thank Jan Premus and František Gallovič for making FD3D_TSN openly available.

## Reference list

- Agrawal, A., Verschueren, R., Diamond, S., & Boyd, S. (2018). A rewriting system for convex optimization problems. *Journal of Control and Decision*, 5(1), 42–60. https://doi.org/10.1080/23307706.2017.1397554
- Andrews, D. J. (1980). A stochastic fault model: 1. Static case. *Journal of Geophysical Research: Solid Earth*, 85(B7), 3867–3877. https://doi.org/10.1029/JB085iB07p03867
- Atterholt, J., & Ross, Z. E. (2022). Bayesian framework for inversion of second-order stress glut moments: Application to the 2019 Ridgecrest sequence mainshock. *Journal of Geophysical Research: Solid Earth*, 127(4). https://doi.org/10.1029/2021JB023780
- Backus, G. E. (1977). Interpreting the seismic glut moments of total degree two or less. *Geophysical Journal International*, 51(1), 1–25. https://doi.org/10.1111/j.1365-246X.1977.tb04187.x
- Bertero, M., Bindi, D., Boccacci, P., Cattaneo, M., Eva, C., & Lanza, V. (1997). Application of the projected Landweber method to the estimation of the source time function in seismology. *Inverse Problems*, 13(2), 465–486. https://doi.org/10.1088/0266-5611/13/2/017
- Beyreuther, M., Barsch, R., Krischer, L., Megies, T., Behr, Y., & Wassermann, J. (2010). ObsPy: A Python toolbox for seismology. *Seismological Research Letters*, 81(3), 530–533. https://doi.org/10.1785/gssrl.81.3.530
- Crotwell, H. P., Owens, T. J., & Ritsema, J. (1999). The TauP Toolkit: Flexible seismic travel-time and ray-path utilities. *Seismological Research Letters*, 70(2), 154–160. https://doi.org/10.1785/gssrl.70.2.154
- Diamond, S., & Boyd, S. (2016). CVXPY: A Python-embedded modeling language for convex optimization. *Journal of Machine Learning Research*, 17(83), 1–5. https://jmlr.org/papers/v17/15-408.html
- Eshelby, J. D. (1957). The determination of the elastic field of an ellipsoidal inclusion, and related problems. *Proceedings of the Royal Society of London. Series A*, 241(1226), 376–396. https://doi.org/10.1098/rspa.1957.0133
- Guo, H., Atterholt, J. W., McGuire, J. J., & Thurber, C. (2025). Evidence for low effective stress within the crust of the subducted Gorda plate from the 2022 December Mw 6.4 Ferndale earthquake sequence. *Seismological Research Letters*, 96(3), 1504–1520. https://doi.org/10.1785/0220240078
- Harris, C. R., Millman, K. J., van der Walt, S. J., et al. (2020). Array programming with NumPy. *Nature*, 585(7825), 357–362. https://doi.org/10.1038/s41586-020-2649-2
- Harris, R. A., Barall, M., Aagaard, B., Ma, S., Roten, D., Olsen, K., et al. (2018). A suite of exercises for verifying dynamic earthquake rupture codes. *Seismological Research Letters*, 89(3), 1146–1162. https://doi.org/10.1785/0220170222
- Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. *Computing in Science & Engineering*, 9(3), 90–95. https://doi.org/10.1109/MCSE.2007.55
- Kim, S. J., & Kim, S. G. (1983). A study on the crustal structure of South Korea by using seismic waves. *Economic and Environmental Geology*, 16(1), 51–61.
- Kumar, R., Carroll, C., Hartikainen, A., & Martin, O. (2019). ArviZ a unified library for exploratory analysis of Bayesian models in Python. *Journal of Open Source Software*, 4(33), 1143. https://doi.org/10.21105/joss.01143
- Lam, S. K., Pitrou, A., & Seibert, S. (2015). Numba: A LLVM-based Python JIT compiler. *Proceedings of the Second Workshop on the LLVM Compiler Infrastructure in HPC*, 1–6. https://doi.org/10.1145/2833157.2833162
- Lanza, V., Spallarossa, D., Cattaneo, M., Bindi, D., & Augliera, P. (1999). Source parameters of small events using constrained deconvolution with empirical Green's functions. *Geophysical Journal International*, 137(3), 651–662. https://doi.org/10.1046/j.1365-246x.1999.00809.x
- Magrini, F., He, J., & Sambridge, M. (2025). BayesBay: a versatile Bayesian inversion framework written in Python. *Seismological Research Letters*, 96(3), 2052–2064. https://doi.org/10.1785/0220240275
- Malinverno, A., & Briggs, V. A. (2004). Expanded uncertainty quantification in inverse problems: Hierarchical Bayes and empirical Bayes. *Geophysics*, 69(4), 1005–1016. https://doi.org/10.1190/1.1778243
- Martin, O. A., Abril-Pla, O., Deklerk, J., Axen, S. D., Carroll, C., Hartikainen, A., & Vehtari, A. (2026). ArviZ: a modular and flexible library for exploratory analysis of Bayesian models. *Journal of Open Source Software*, 11(119), 9889. https://doi.org/10.21105/joss.09889
- McGuire, J. J. (2004). Estimating finite source properties of small earthquake ruptures. *Bulletin of the Seismological Society of America*, 94(2), 377–393. https://doi.org/10.1785/0120030091
- McGuire, J. J. (2017). A MATLAB toolbox for estimating the second moments of earthquake ruptures. *Seismological Research Letters*, 88(2A), 371–378. https://doi.org/10.1785/0220160170
- McGuire, J. J., & Kaneko, Y. (2018). Directly estimating earthquake rupture area using second moments to reduce the uncertainty in stress drop. *Geophysical Journal International*, 214(3), 2224–2235. https://doi.org/10.1093/gji/ggy201
- McKinney, W. (2010). Data structures for statistical computing in Python. *Proceedings of the 9th Python in Science Conference*, 56–61. https://doi.org/10.25080/Majora-92bf1922-00a
- Meng, H., McGuire, J. J., & Ben-Zion, Y. (2020). Semiautomated estimates of directivity and related source properties of small to moderate Southern California earthquakes using second seismic moments. *Journal of Geophysical Research: Solid Earth*, 125(4). https://doi.org/10.1029/2019JB018566
- Mills, C. L., Rudolph, M. L., & Lekić, V. (2025). Exploring and summarizing ensemble solutions to geophysical inverse problems. *Journal of Geophysical Research: Machine Learning and Computation*, 2(4). https://doi.org/10.1029/2024JH000472
- Mori, J., & Frankel, A. (1990). Source parameters for small events associated with the 1986 North Palm Springs, California, earthquake determined using empirical Green functions. *Bulletin of the Seismological Society of America*, 80(2), 278–295. https://pubs.usgs.gov/publication/70016082
- Noda, H., Lapusta, N., & Kanamori, H. (2013). Comparison of average stress drop measures for ruptures with heterogeneous stress change and implications for earthquake physics. *Geophysical Journal International*, 193(3), 1691–1712. https://doi.org/10.1093/gji/ggt074
- O'Donoghue, B., Chu, E., Parikh, N., & Boyd, S. (2016). Conic optimization via operator splitting and homogeneous self-dual embedding. *Journal of Optimization Theory and Applications*, 169(3), 1042–1068. https://doi.org/10.1007/s10957-016-0892-3
- Premus, J., Gallovič, F., Hanyk, L., & Gabriel, A.-A. (2020). FD3D_TSN: A fast and simple code for dynamic rupture simulations with GPU acceleration. *Seismological Research Letters*, 91(5), 2881–2889. https://doi.org/10.1785/0220190374
- Ripperger, J., & Mai, P. M. (2004). Fast computation of static stress changes on 2D faults from final slip distributions. *Geophysical Research Letters*, 31(18), L18610. https://doi.org/10.1029/2004GL020594
- Silver, P. (1983). Retrieval of source-extent parameters and the interpretation of corner frequency. *Bulletin of the Seismological Society of America*, 73(6A), 1499–1511. https://doi.org/10.1785/BSSA07306A1499
- Virtanen, P., Gommers, R., Oliphant, T. E., et al. (2020). SciPy 1.0: Fundamental algorithms for scientific computing in Python. *Nature Methods*, 17(3), 261–272. https://doi.org/10.1038/s41592-019-0686-2
