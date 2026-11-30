# GeophysicalFlows.jl Documentation

## Overview

`GeophysicalFlows.jl` is a collection of modules which leverage the
[FourierFlows.jl](https://github.com/FourierFlows/FourierFlows.jl) framework to provide
solvers for problems in Geophysical Fluid Dynamics, on periodic domains using Fourier-based pseudospectral methods.


## Examples

Examples aim to demonstrate the main functionalities of each module. Have a look at our Examples collection!


!!! note "Fourier transforms normalization"

    Fourier-based pseudospectral methods rely on Fourier expansions. Throughout the
    documentation we denote symbols with hat, e.g., ``\hat{u}``, to be the Fourier transform
    of ``u`` like, e.g.,

    ```math
    u(x) = \sum_{k_x} \hat{u}(k_x) \, e^{i k_x x} .
    ```

    The convention used in the modules is that the Fourier transform of a variable, e.g., `u`
    is denoted with `uh` (where the trailing `h` is there to imply "hat"). Note, however,
    that `uh` is obtained via a FFT of `u` and due to different normalization factors that the
    FFT algorithm uses, `uh` _is not_ exactly the same as ``\hat{u}`` above. Instead,

    ```math
    \hat{u}(k_x) = \frac{𝚞𝚑}{n_x e^{i k_x x_0}} ,
    ```

    where ``n_x`` is the total number of grid points in ``x`` and ``x_0`` is the left-most
    point of our ``x``-grid.

    Read more in the FourierFlows.jl Documentation; see
    [Grids](https://fourierflows.github.io/FourierFlowsDocumentation/stable/grids/) section.


!!! info "Unicode"
    Oftentimes unicode symbols are used in modules for certain variables or parameters. For
    example, `ψ` is commonly used to denote the streamfunction of the flow, or `∂` is used
    to denote partial differentiation. Unicode symbols can be entered in the Julia REPL by
    typing, e.g., `\psi` or `\partial` followed by the `tab` key.

    Read more about Unicode symbols in the
    [Julia Documentation](https://docs.julialang.org/en/v1/manual/unicode-input/).


## Developers

The development of GeophysicalFlows.jl started during the 21st AOFD Meeting 2017 by [Navid C. Constantinou](https://www.navidconstantinou.com)
and [Gregory L. Wagner](https://glwagner.github.io). Since then various people have contributed, including
[Lia Siegelman](https://scholar.google.com/citations?user=BQJtj6sAAAAJ), [Brodie Pearson](https://brodiepearson.github.io),
[André Palóczy](https://scholar.google.com/citations?user=o4tYEH8AAAAJ) (see the
[example in FourierFlows.jl](https://fourierflows.github.io/FourierFlowsDocumentation/stable/literated/OneDShallowWaterGeostrophicAdjustment/)),
and [others](https://github.com/FourierFlows/GeophysicalFlows.jl/graphs/contributors).


## Citing

If you use GeophysicalFlows.jl in research, teaching, or other activities, we would be grateful
if you could mention GeophysicalFlows.jl and cite our paper in JOSS:

Constantinou et al., (2021). GeophysicalFlows.jl: Solvers for geophysical fluid dynamics problems in periodic domains on CPUs & GPUs. _Journal of Open Source Software_, **6(60)**, 3053, doi:[10.21105/joss.03053](https://doi.org/10.21105/joss.03053).

The bibtex entry for the paper is:

```bibtex
@article{GeophysicalFlowsJOSS,
  doi = {10.21105/joss.03053},
  url = {https://doi.org/10.21105/joss.03053},
  year = {2021},
  publisher = {The Open Journal},
  volume = {6},
  number = {60},
  pages = {3053},
  author = {Navid C. Constantinou and Gregory LeClaire Wagner and Lia Siegelman and Brodie C. Pearson and André Palóczy},
  title = {GeophysicalFlows.jl: Solvers for geophysical fluid dynamics problems in periodic domains on CPUs \& GPUs},
  journal = {Journal of Open Source Software}
}
```

## Papers using `GeophysicalFlows.jl`

1. Shi, J. and Kang, W. (2026). Jupiter's polar vortex structure and drift reveal its atmospheric dynamics. arXiv preprint arXiv.2611.36344, doi:[10.48550/arXiv.2611.36344](https://doi.org/10.48550/arXiv.2611.36344).

1. Barman, B. and Ray, R. K. (2026). Fourier-feature-embedded complex-valued physics-informed convolutional residual networks for sparse and gappy noisy flow-field reconstruction. arXiv preprint arXiv.2610.22743, doi:[10.48550/arXiv.2610.22743](https://doi.org/10.48550/arXiv.2610.22743).

1. Parfenyev, V. (2026). Learning minimum-time navigation policies in two-dimensional flows with a genetic algorithm. arXiv preprint arXiv.2610.12177, doi:[10.48550/arXiv.2610.12177](https://doi.org/10.48550/arXiv.2610.12177).

1. Huang, D. Z. and Stuart, A. M. (2026). Cost-accuracy trade-offs: neural operator vs classical numerical solver. arXiv preprint arXiv.2609.24021, doi:[10.48550/arXiv.2609.24021](https://doi.org/10.48550/arXiv.2609.24021).

1. Armstrong, R., Damle, A., and Otto, S. E. (2026). Estimating hierarchically rank structured covariance matrices. arXiv preprint arXiv.2609.09944, doi:[10.48550/arXiv.2609.09944](https://doi.org/10.48550/arXiv.2609.09944).

1. Zhang, Z.-A. and Xie, J.-H. (2026). Area and perimeter rules of velocity circulation in two-dimensional turbulence with large-scale absolute equilibrium. arXiv preprint arXiv.2608.05617, doi:[10.48550/arXiv.2608.05617](https://doi.org/10.48550/arXiv.2608.05617).

1. Holthuijzen, M. F., Chakraborty, A., Krath, E., and Catanach, T. (2026). Surrogate-based Bayesian calibration methods for chaotic systems: a comparison of traditional and nontraditional approaches. _SIAM/ASA Journal on Uncertainty Quantification_, **14**(4), 1563–1591, doi:[10.1137/25M1783618](https://doi.org/10.1137/25M1783618).

1. Lobo, M. and Griffies, S. M. (2026). Forced-dissipative two-layer quasigeostrophic waves, instability, and turbulence over an aligned sloping bottom. _Journal of Physical Oceanography_, **56**(10), 2289–2310, doi:[10.1175/JPO-D-25-0205.1](https://doi.org/10.1175/JPO-D-25-0205.1).

1. Parfenyev, V. (2026). Optimal navigation in two-dimensional flows: control theory and reinforcement learning. _Physical Review E_, **114**(1), 015104, doi:[10.1103/8gbr-vp2r](https://doi.org/10.1103/8gbr-vp2r).

1. He, J. and Wang, Y. (2026). Final states of two-dimensional turbulence above large-scale topography: stationary vortex solutions and barotropic stability. _Physical Review Fluids_, **11**(5), 054801, doi:[10.1103/skm1-d5fm](https://doi.org/10.1103/skm1-d5fm).

1. Krishna Priya, V. R., Patil, S. S., Seshasayanan, K., and Lakkaraju, R. (2026). Two-dimensional turbulence over topography of varying roughness. _Journal of Fluid Mechanics_, **1033**, A33, doi:[10.1017/jfm.2026.11455](https://doi.org/10.1017/jfm.2026.11455).

1. Shi, J. and Kang, W. (2026). Polar vortex dynamics on gas giants: insights from 2D energy cascades. _Proceedings of the National Academy of Sciences_, **123**(4), e2500791123, doi:[10.1073/pnas.2500791123](https://doi.org/10.1073/pnas.2500791123).

1. Sterl, M. F., Palóczy, A., LaCasce, J. H., Baatsen, M. L. J., and Groeskamp, S. (2026). Asymmetric effects of topographic slopes and bottom friction on Lagrangian and Eulerian eddy diffusivities in two-layer QG flow. _Journal of Geophysical Research: Oceans_, **131**(4), e2025JC023770, doi:[10.1029/2025JC023770](https://doi.org/10.1029/2025JC023770).

1. Lemasquerier, D. (2025). Emergence and coalescence of zonal jets: a quasilinear Rossby wave-mean flow interaction model. _Physical Review Fluids_, **10**(12), 124802, doi:[10.1103/pqxy-x728](https://doi.org/10.1103/pqxy-x728).

1. Lobo, M. (2025). Baroclinic energy cycles in two-layer quasi-geostrophic turbulence. _Journal of Fluid Mechanics_, **1023**, A2, doi:[10.1017/jfm.2025.10824](https://doi.org/10.1017/jfm.2025.10824).

1. Wagner, C. M., Lee, A., and Pearson, B. (2025). FluidSF: a Python package for calculating turbulent flow statistics. _Journal of Open Source Software_, **10**(114), 7873, doi:[10.21105/joss.07873](https://doi.org/10.21105/joss.07873).

1. Shokar, I. J. S., Kerswell, R. R., and Haynes, P. H. (2025). Conditioning on PDE parameters to generalise deep learning emulation of stochastic and chaotic dynamics. arXiv preprint arXiv.2509.09599, doi:[10.48550/arXiv.2509.09599](https://doi.org/10.48550/arXiv.2509.09599).

1. Hess, P., Gelbrecht, M., Schötz, C., Aich, M., Huang, Y., Yang, S., and Boers, N. (2025). Generating time-consistent dynamics with discriminator-guided image diffusion models. arXiv preprint arXiv.2505.09089, doi:[10.48550/arXiv.2505.09089](https://doi.org/10.48550/arXiv.2505.09089).

1. Krishna Priya, V. R., Patil, S. S., Roy, S., Aditya, K., and Lakkaraju, R. (2025). Probing quasigeostrophic turbulence via complex networks. _Physical Review Fluids_, **10**(5), 054402, doi:[10.1103/PhysRevFluids.10.054402](https://doi.org/10.1103/PhysRevFluids.10.054402).

1. Pearson, B., Wagner, C., Fox-Kemper, B., and Samelson, R. (2025). Estimating spectral fluxes in quasi-two-dimensional flows with advective structure functions and Bessel functions. _Journal of Physical Oceanography_, **55**(9), 1335–1352, doi:[10.1175/JPO-D-24-0211.1](https://doi.org/10.1175/JPO-D-24-0211.1).

1. Lobo, M., Griffies, S. M., and Zhang, W. (2025). Vertical structure of baroclinic instability in a three-layer quasigeostrophic model over a sloping bottom. _Journal of Physical Oceanography_, **55**(4), 341–359, doi:[10.1175/JPO-D-24-0130.1](https://doi.org/10.1175/JPO-D-24-0130.1).

1. Crowe, M. N. (2025). QGDipoles.jl: a Julia package for calculating dipolar vortex solutions to the quasi-geostrophic equations. _Journal of Open Source Software_, **10**(108), 7767, doi:[10.21105/joss.07767](https://doi.org/10.21105/joss.07767).

1. Crowe, M. N. and Sutyrin, G. G. (2025). Symmetry breaking and nonlinear transformation of two-layer eastward propagating dipoles. _Physics of Fluids_, **37**(2), 021708, doi:[10.1063/5.0251761](https://doi.org/10.1063/5.0251761).

1. Pudig, M. P. and Smith, K. S. (2025). Baroclinic turbulence above rough topography: the vortex gas and topographic turbulence regimes. _Journal of Physical Oceanography_, **55**(5), 611–630, doi:[10.1175/JPO-D-24-0110.1](https://doi.org/10.1175/JPO-D-24-0110.1).

1. Shokar, I. J. S., Haynes, P. H., and Kerswell, R. R. (2024). Extending deep learning emulation across parameter regimes to assess stochastically driven spontaneous transition events. _ICLR 2024 Workshop on AI4DifferentialEquations in Science_. [https://openreview.net/forum?id=7a5gUX4e5q](https://openreview.net/forum?id=7a5gUX4e5q).

1. He, J. and Wang, Y. (2024). Multiple states of two-dimensional turbulence above topography. _Journal of Fluid Mechanics_, **994**, R2, doi:[10.1017/jfm.2024.633](https://doi.org/10.1017/jfm.2024.633).

1. Parfenyev, V., Blumenau, M., and Nikitin, I. (2024). Inferring parameters and reconstruction of two-dimensional turbulent flows with physics-informed neural networks. _JETP Letters_, **120**(8), 599–607, doi:[10.1134/S0021364024602203](https://doi.org/10.1134/S0021364024602203).

1. Shokar, I. J. S., Kerswell, R. R., and Haynes, P. H. (2024). Stochastic latent transformer: efficient modeling of stochastically forced zonal jets. _Journal of Advances in Modeling Earth Systems_, **16**(6), e2023MS004177, doi:[10.1029/2023MS004177](https://doi.org/10.1029/2023MS004177).

1. Bischoff, T. and Deck, K. (2024). Unpaired downscaling of fluid flows with diffusion bridges. _Artificial Intelligence for the Earth Systems_, **3**(2), e230039, doi:[10.1175/AIES-D-23-0039.1](https://doi.org/10.1175/AIES-D-23-0039.1).

1. Kolokolov, I. V., Lebedev, V. V., and Parfenyev, V. M. (2024). Correlations in a weakly interacting two-dimensional random flow. _Physical Review E_, **109**(3), 035103, doi:[10.1103/PhysRevE.109.035103](https://doi.org/10.1103/PhysRevE.109.035103).

1. Parfenyev, V. (2024). Statistical analysis of vortex condensate motion in two-dimensional turbulence. _Physics of Fluids_, **36**(1), 015148, doi:[10.1063/5.0187030](https://doi.org/10.1063/5.0187030).

1. LaCasce, J. H., Palóczy, A., and Trodahl, M. (2024). Vortices over bathymetry. _Journal of Fluid Mechanics_, **979**, A32, doi:[10.1017/jfm.2023.1084](https://doi.org/10.1017/jfm.2023.1084).

1. Drivas, T. D. and Elgindi, T. M. (2023). Singularity formation in the incompressible Euler equation in finite and infinite time. _EMS Surveys in Mathematical Sciences_, **10**(1), 1–100, doi:[10.4171/emss/66](https://doi.org/10.4171/emss/66).

1. Siegelman, L. and Young, W. R. (2023). Two-dimensional turbulence above topography: vortices and potential vorticity homogenization. _Proceedings of the National Academy of Sciences_, **120**(44), e2308018120, doi:[10.1073/pnas.2308018120](https://doi.org/10.1073/pnas.2308018120).

1. Bisits, J. I., Stanley, G. J., and Zika, J. D. (2023). Can we accurately quantify a lateral diffusivity from a single tracer release? _Journal of Physical Oceanography_, **53**(2), 647–659, doi:[10.1175/JPO-D-22-0145.1](https://doi.org/10.1175/JPO-D-22-0145.1).

1. Parfenyev, V. (2022). Profile of a two-dimensional vortex condensate beyond the universal limit. _Physical Review E_, **106**(2), 025102, doi:[10.1103/PhysRevE.106.025102](https://doi.org/10.1103/PhysRevE.106.025102).

1. Siegelman, L., Young, W. R., and Ingersoll, A. P. (2022). Polar vortex crystals: emergence and structure. _Proceedings of the National Academy of Sciences_, **119**(17), e2120486119, doi:[10.1073/pnas.2120486119](https://doi.org/10.1073/pnas.2120486119).

1. Dolce, M. and Drivas, T. D. (2022). On maximally mixed equilibria of two-dimensional perfect fluids. _Archive for Rational Mechanics and Analysis_, **246**(2–3), 735–770, doi:[10.1007/s00205-022-01825-w](https://doi.org/10.1007/s00205-022-01825-w).

1. Palóczy, A. and LaCasce, J. H. (2022). Instability of a surface jet over rough topography. _Journal of Physical Oceanography_, **52**(11), 2725–2740, doi:[10.1175/JPO-D-22-0079.1](https://doi.org/10.1175/JPO-D-22-0079.1).

1. Pearson, B. C., Pearson, J. L., and Fox-Kemper, B. (2021). Advective structure functions in anisotropic two-dimensional turbulence. _Journal of Fluid Mechanics_, **916**, A49, doi:[10.1017/jfm.2021.247](https://doi.org/10.1017/jfm.2021.247).

1. Karrasch, D. and Schilling, N. (2020). Fast and robust computation of coherent Lagrangian vortices on very large two-dimensional domains. _The SMAI Journal of Computational Mathematics_, **6**, 101–124, doi:[10.5802/smai-jcm.63](https://doi.org/10.5802/smai-jcm.63).
