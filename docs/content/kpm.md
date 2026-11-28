+++
title = "Kernel Polynomial Method"
description = "Densities of states and conductivities of large systems by Chebyshev expansions: rescaling with Gershgorin bounds, the moments and their doubling relations, the Jackson kernel, stochastic traces with random-phase vectors, projected and local densities of states, the Chebyshev expansion of the resolvent, Kubo–Bastin conductivities, the Spectrum interface, the GPU, and the validation against the thesis codes."

[extra]
nav = "Kernel Polynomial Method"
+++

The kernel polynomial method (KPM) expands the spectral functions of a Hamiltonian in Chebyshev polynomials. A density of states of \\(N\\) orbitals then costs \\(M\\) products of the sparse Hamiltonian with a few vectors: no diagonalisation, \\(O(M\\, N\_{\mathrm{nz}})\\) operations for \\(N\_{\mathrm{nz}}\\) non-zero entries, and the memory of a few vectors. It reaches millions of orbitals with any disorder. caroli uses it for densities of states (total, projected on an operator, local), for the Kubo–Bastin conductivity tensor of periodic samples, and, in its checks, for exact Green's function elements through the Chebyshev expansion of the resolvent. The number of moments sets the energy resolution; the number of random vectors sets the statistical error of a trace.

For small systems, exact spectra and bands are on [Spectra and bands](@/spectra.md); the operator of a torus applied through FFTs is on [Tori](@/tori.md).

---

## Rescaling

Chebyshev polynomials live on \\([-1, 1]\\), so the Hamiltonian is rescaled ([Conventions](@/conventions.md#chebyshev-expansions)):

$$ \tilde H = \frac{H - e\_0}{\Delta E}, \qquad e\_0 = \frac{E\_{\min} + E\_{\max}}{2}, \qquad \Delta E = 1.01\\, \frac{E\_{\max} - E\_{\min}}{2}. $$

The bounds are Gershgorin's by default: every eigenvalue of a Hermitian \\(H\\) lies in one of the discs centred on \\(\mathrm{Re}\\, H\_{ii}\\) of radius \\(\sum\_{j \ne i} \lvert H\_{ij} \rvert\\), so

$$ E\_{\min} = \min\_i \Big( \mathrm{Re}\\, H\_{ii} - \sum\_{j \ne i} \lvert H\_{ij} \rvert \Big), \qquad E\_{\max} = \max\_i \Big( \mathrm{Re}\\, H\_{ii} + \sum\_{j \ne i} \lvert H\_{ij} \rvert \Big). $$

They cost one pass over the matrix and always hold. They can be loose, which wastes resolution: `Spectrum::bounds` takes tighter bounds known otherwise, widened by the same 1 %. A spectrum outside the bounds makes the expansion diverge; the 1 % margin keeps the extreme eigenvalues away from \\(\pm 1\\), where the reconstruction is singular.

## Chebyshev moments

The Chebyshev polynomials \\(T\_n(x) = \cos(n \arccos x)\\) obey \\(T\_0 = 1\\), \\(T\_1 = x\\), \\(T\_{n+1}(x) = 2x\\, T\_n(x) - T\_{n-1}(x)\\). The moments of a start vector \\(\lvert r \rangle\\) are

$$ \mu\_n = g\_n\\, \langle r \rvert T\_n(\tilde H) \lvert r \rangle, \qquad n = 0, \dots, M - 1, $$

with the kernel \\(g\_n\\) included (caroli stores the damped moments). The vectors \\(\lvert r\_n \rangle = T\_n(\tilde H) \lvert r \rangle\\) follow the same recursion, \\(\lvert r\_{n+1} \rangle = 2 \tilde H \lvert r\_n \rangle - \lvert r\_{n-1} \rangle\\): one sparse product per step, and three vectors in memory.

### Two moments per product

The product rule \\(T\_m T\_n = (T\_{m+n} + T\_{\lvert m-n \rvert})/2\\) gives, for a Hermitian \\(\tilde H\\),

$$ \langle r\_n \vert r\_n \rangle = \frac{\langle r \rvert T\_{2n}(\tilde H) \lvert r \rangle + \langle r \vert r \rangle}{2}, \qquad \langle r\_n \vert r\_{n+1} \rangle = \frac{\langle r \rvert T\_{2n+1}(\tilde H) \lvert r \rangle + \langle r \rvert \tilde H \lvert r \rangle}{2}, $$

so that, before the kernel,

$$ \mu\_{2n} = 2 \langle r\_n \vert r\_n \rangle - \mu\_0, \qquad \mu\_{2n+1} = 2 \langle r\_n \vert r\_{n+1} \rangle - \mu\_1. $$

\\(\lceil M/2 \rceil\\) products give \\(M\\) moments, half the plain recursion (`block_moments`, and the local densities of `Spectrum`). The plain recursion (`moments`) stays for single vectors and for the projected densities, whose left and right vectors differ.

### Blocks of vectors

The start vectors of a trace go through the recursion together, stored interleaved (`x[row·m + v]`, `interleave`), so that each product reads the sparse matrix once for the whole block (`SparseMatrix::apply_block`). The element-wise work and the sums run in parallel in chunks of fixed size, added in a fixed order: the moments do not depend on the number of threads.

## The kernel and the density

A density on \\((-1, 1)\\) is rebuilt from its moments as

$$ \tilde\rho(x) = \frac{1}{\pi \sqrt{1 - x^2}} \Big[ \mu\_0 + 2 \sum\_{n=1}^{M-1} \mu\_n\\, T\_n(x) \Big], $$

and in energy units \\(\rho(E) = \tilde\rho(x) / \Delta E\\) at \\(x = (E - e\_0)/\Delta E\\), zero outside the bounds (`density`; `chebyshev_series` sums the bracket by the recursion of \\(T\_n\\)). The truncated series of a \\(\delta\\) peak oscillates (Gibbs) and goes negative. The Jackson kernel damps the high moments,

$$ g\_n = \frac{(M - n + 1) \cos\dfrac{\pi n}{M + 1} + \sin\dfrac{\pi n}{M + 1} \cot\dfrac{\pi}{M + 1}}{M + 1}, \qquad g\_0 = 1, $$

which keeps the approximation of a positive density positive and turns a \\(\delta\\) peak at \\(x\_0\\) into a nearly Gaussian peak of width about \\((\pi / M) \sqrt{1 - x\_0^2}\\): \\(\pi\\, \Delta E / M\\) in energy at the centre of the spectrum (`Spectrum::resolution`), less towards its edges. The integral of \\(\tilde\rho\\) over \\((-1, 1)\\) is \\(\mu\_0\\) exactly.

## Traces

The density of states is a trace, \\(\rho(E) = \mathrm{Tr}\\, \delta(E - H)\\), with the moments \\(\mu\_n = g\_n\\, \mathrm{Tr}\\, T\_n(\tilde H)\\).

### Random-phase vectors

A random-phase vector has the entries \\(r\_j = e^{2\pi i \varphi\_j}\\), \\(\varphi\_j\\) uniform in \\([0, 1)\\), so \\(\langle r \vert r \rangle = N\\) and the mean of \\(r\_i^{\ast} r\_j\\) over the phases is \\(\delta\_{ij}\\): \\(\langle r \rvert A \lvert r \rangle\\) is an unbiased estimate of \\(\mathrm{Tr}\\, A\\). Its diagonal part is exact for every vector (\\(\lvert r\_j \rvert^2 = 1\\)), and its variance is that of the off-diagonal part,

$$ \mathrm{Var}\\, \langle r \rvert A \lvert r \rangle = \sum\_{i \ne j} \lvert A\_{ij} \rvert^2 \le \mathrm{Tr}\\, (A^{\dagger} A). $$

For \\(A = T\_n(\tilde H)\\), whose eigenvalues lie in \\([-1, 1]\\), \\(\mathrm{Tr}\\, T\_n^2 \le N\\). The mean over \\(R\\) vectors then estimates \\(\mu\_n\\) with a standard deviation of at most \\(\sqrt{N/R}\\), a relative error of at most \\(1/\sqrt{RN}\\) against \\(\mu\_0 = N\\), which is exact. Large systems need few vectors: the error is self-averaging.

### Exact traces

For small systems and tests, `Spectrum::exact_trace` replaces the random vectors by every basis vector; the density-of-states moments take them through the recursion in blocks of 32, so that their memory stays that of a few blocks.

## Projected and local densities of states

With a Hermitian on-site operator \\(O\\), the same matrix on every site (a spin, an orbital or sublattice projector), the projected density of states \\(\mathrm{Tr}\\,[O\\, \delta(E - H)]\\) has the moments \\(g\_n\\, \mathrm{Tr}\\,[O\\, T\_n(\tilde H)]\\), estimated by \\(\langle O r \rvert T\_n(\tilde H) \lvert r \rangle\\) averaged over the random vectors (`Spectrum::projected_dos`).

The local density of states of orbital \\(a\\) of site \\(i\\),

$$ \rho\_{i a}(E) = \langle i a \rvert \delta(E - H) \lvert i a \rangle, $$

starts from the unit vector on that orbital: no random vector, no statistical error. The unit vectors go through the recursion in blocks of 32 with the doubling relations (`Spectrum::orbital_ldos`, and `Spectrum::ldos` summed over the orbitals of each site). The local densities of all the orbitals add up to the density of states.

## The Chebyshev expansion of the resolvent

The Green's function itself has an expansion without kernel. With \\(\tilde z = (z - e\_0)/\Delta E\\) off the real segment \\([-1, 1]\\), \\(s = \sqrt{\tilde z^2 - 1}\\) and \\(t = \tilde z - s\\) chosen with \\(\lvert t \rvert < 1\\), the generating function of the Chebyshev polynomials gives

$$ \frac{1}{\tilde z - x} = \frac{1}{s} \Big[ 1 + 2 \sum\_{n \ge 1} t^n\\, T\_n(x) \Big], \qquad \langle \phi \rvert (z - H)^{-1} \lvert \phi \rangle = \frac{1}{\Delta E\\, s} \Big[ \mu\_0 + 2 \sum\_{n \ge 1} t^n \mu\_n \Big], $$

with \\(\mu\_n = \langle \phi \rvert T\_n(\tilde H) \lvert \phi \rangle\\), unkerneled. For \\(z = E + i\eta\\) the terms decay as \\(\lvert t \rvert^n\\): the imaginary part of the energy plays the role of the kernel, a Lorentzian broadening of exactly \\(\eta\\). The series is cut where \\(\lvert t \rvert^n < 10^{-10}\\), about \\(23\\, \Delta E \sqrt{1 - \tilde E^2} / \eta\\) terms for \\(\eta \ll \Delta E\\), with \\(\tilde E = (E - e\_0)/\Delta E\\).

This expansion is not part of `caroli-kpm`'s interface. The example `born_self_energy` of `caroli-validation` uses it, with the doubling relations, for the exact disorder-averaged Green's function at \\(\mathbf k = 0\\) that checks the [Born approximation](@/born.md): the moments of the \\(\mathbf k = 0\\) plane waves of each orbital on a \\(160 \times 160\\) disordered torus, at \\(\eta = 0.006\\).

## Kubo–Bastin conductivity

### The formula

The conductivity tensor of a periodic sample, in the Kubo–Bastin form expanded in Chebyshev polynomials (García, Covaci and Rappoport), is

$$ \sigma\_{\alpha\beta}(\mu, T) = \frac{4 e^2}{\pi \hbar\\, \Omega\\, \Delta E^2} \int\_{-1}^{1} d\varepsilon\\, \frac{f(\varepsilon)}{(1 - \varepsilon^2)^2}\\, \mathrm{Re} \sum\_{n,m} \Gamma\_{nm}(\varepsilon)\\, \mu\_{nm}, $$

$$ \mu\_{nm} = \frac{g\_n\\, g\_m}{(1 + \delta\_{n0})(1 + \delta\_{m0})}\\, \mathrm{Tr}\\, \big[ v\_\alpha\\, T\_n(\tilde H)\\, v\_\beta\\, T\_m(\tilde H) \big], $$

$$ \Gamma\_{nm}(\varepsilon) = (\varepsilon - i n \sqrt{1 - \varepsilon^2})\\, e^{i n \theta}\\, T\_m(\varepsilon) + (\varepsilon + i m \sqrt{1 - \varepsilon^2})\\, e^{-i m \theta}\\, T\_n(\varepsilon), \qquad \varepsilon = \cos\theta, $$

with \\(\Omega\\) the area (2D) or volume (3D) of the periodic sample and \\(f\\) the Fermi function at the chemical potential \\(\mu\\) and temperature \\(T\\) of the unscaled energy \\(e\_0 + \Delta E\\, \varepsilon\\) (a step at \\(T = 0\\)). With \\(\hbar = e = 1\\) the prefactor is \\(8/(\Omega\\, \Delta E^2)\\) in units of \\(e^2/h\\), the unit of the result. Kwant's `kpm.conductivity` and KITE use the same expansion.

### The velocity

The velocity along a unit vector \\(\hat a\\) is \\(v = i[H, \mathbf r \cdot \hat a]\\) (\\(\hbar = 1\\)), with the entries

$$ v\_{ij} = i\\, H\_{ij}\\, (\mathbf r\_j - \mathbf r\_i) \cdot \hat a, $$

`Model::sparse_velocity`. The displacement is that of the hopping itself, before any reduction into the periodic sample, so that \\(v\\) is the velocity of the infinite crystal on a torus. Peierls phases are kept; on-site terms do not contribute.

### Moments and energy integral

For each random vector, the recursion runs twice: \\(v\_\beta T\_m(\tilde H) \lvert r \rangle\\) for every \\(m\\) is kept as an \\(N \times M\\) matrix \\(R\\), and \\(T\_n(\tilde H) v\_\alpha \lvert r \rangle\\) is computed in batches of 64 columns \\(L\\). The moments accumulate as \\(\mu\_{nm} \mathrel{+}= (L^{\dagger} R)\_{nm}\\), one dense product per batch, and are averaged over the vectors. The cost is \\(2M\\) sparse products and \\(O(N M^2)\\) operations per vector, the memory \\(N M\\) complex numbers.

The energy integral runs over \\(\theta\\), \\(\int d\varepsilon\\, F(\varepsilon) = \int\_0^{\pi} d\theta\\, \sin\theta\\, F(\cos\theta)\\), by the midpoint rule on \\(K = \max(4M, 1024)\\) nodes \\(\theta\_k = \pi (k + 1/2)/K\\), which never reach \\(\varepsilon = \pm 1\\). One set of moments serves every chemical potential of a call.

## The interface: `Spectrum`

`Spectrum` builds the sparse Hamiltonian of a model on a region, open (`Spectrum::new`) or repeated along periods (`Spectrum::periodic`, with the periods in cells), rescales it by its Gershgorin bounds and computes the moments. Densities are per unit energy and per sample: the density of states integrates to the number of orbitals of the region.

| Setting | Default | Meaning |
| --- | --- | --- |
| `moments(M)` | 256 | Number of Chebyshev moments, resolution about \\(\pi\\, \Delta E / M\\) at the centre of the spectrum |
| `vectors(R)` | 10 | Random-phase vectors of the stochastic traces |
| `exact_trace()` | off | Every basis vector instead (small systems) |
| `seed(s)` | 1 | Seed of the random vectors |
| `bounds(lo, hi)` | Gershgorin | Tighter spectral bounds, widened by 1 % |
| `device(options)` | CPU | Where the density-of-states moments run (below) |

| Method | Gives |
| --- | --- |
| `dos(energies)`, `dos_moments()`, `density(μ, energies)` | \\(\mathrm{Tr}\\, \delta(E - H)\\), its moments and where they ran, the density from given moments |
| `projected_dos(O, energies)` | \\(\mathrm{Tr}\\,[O\\, \delta(E - H)]\\) |
| `ldos(sites, energies)`, `orbital_ldos(sites, energies)` | Local densities of states per site, or per orbital |
| `conductivity(a, b, μs, T)` | \\(\sigma\_{ab}\\) in units of \\(e^2/h\\) at each chemical potential, for a sample periodic in every lattice direction; the area or volume comes from the periods |

The `dos` and `conductivity` runs of the [command line](@/cli.md) call these.

## On the GPU

`caroli-gpu` runs the Chebyshev recursion of the density-of-states moments on the GPU, checked against the CPU (`Spectrum::device`, `caroli_kpm::accelerated::moments`). Each step computes \\(T\_{n+1}\\) for every start vector and reduces \\(\langle r\_n \vert r\_n \rangle\\) and \\(\langle r\_n \vert r\_{n+1} \rangle\\) as it goes, the final sums kept in double-single arithmetic, so that only the sums come back. On Apple GPUs, which have no f64, the recursion runs in f32 or in double-single (two f32 per number, about \\(10^{-14}\\)). The CPU recomputes the moments of one start vector in fifty (at least one) in f64, and the GPU those of the same vectors; if the deviation \\(\max\_n \lvert \Delta\mu\_n \rvert / \lvert \mu\_0 \rvert\\) exceeds the tolerance, or the GPU fails, the CPU computes everything. A `Report` says where the moments ran and the deviation measured.

| `Options` | Device | Tolerance |
| --- | --- | --- |
| `cpu()` | CPU, f64 | |
| `exploration()` | GPU, f32 | \\(10^{-3}\\) |
| `accurate()` | GPU, double-single | \\(10^{-9}\\) |

On an M5, the `bench` example of `caroli-gpu` (a \\(512 \times 512\\) BHZ torus with Anderson disorder, a million orbitals) computed the moments in a quarter of the time of 10 CPU cores in f32, in half of it in double-single. A CUDA backend in f64 exists (feature `cuda`) and has not yet run on NVIDIA hardware; the checked path of the KPM uses Metal. The [precision](@/precision.md) page describes the kernels and the checks.

## Accuracy and validation

### Exact checks

| Test | Asserted |
| --- | --- |
| One level at \\(\varepsilon = 0.3\\), 200 moments | \\(\mu\_n = g\_n T\_n(\varepsilon)\\) within \\(10^{-14}\\); \\(\int \tilde\rho = 1\\) within \\(10^{-10}\\) (2000-node Gauss–Chebyshev quadrature); the peak within 0.01 of \\(\varepsilon\\) |
| A diagonal matrix with random phases | The exact trace; the doubling relations give the moments of the plain recursion within \\(10^{-14}\\) |
| The Jackson kernel, 64 moments | \\(g\_0 = 1\\), non-increasing |
| Exact trace of a BHZ flake (\\(\lambda = 0.1\\), \\(6 \times 5\\) sites, 120 orbitals), 48 moments | \\(\mu\_n = g\_n \sum\_i T\_n(x\_i)\\) over the eigenvalues within \\(10^{-10} \times 120\\) |
| Random phases on a \\(24 \times 24\\) square torus, 32 moments, 20 vectors | \\(\mu\_0 = N\\) within \\(10^{-9} N\\); every moment within \\(0.05\\, N\\) of the exact trace; with 4 vectors, \\(\int \rho\\, dE = N\\) within \\(2 \cdot 10^{-3} N\\) |
| BHZ flake with spin mixing (\\(\lambda = 0.2\\), \\(5 \times 4\\)), exact traces, 40 moments | Spin up plus spin down equals the total within \\(10^{-9}\\) of its maximum, and so does the sum of the local densities of all the sites; the two spins are equal (time reversal); the share of the \\(E\_1\\) orbitals departs from 1/2 |

### A Chern insulator

The Qi–Wu–Zhang model, \\(H(\mathbf k) = \sin k\_x\\, \sigma\_x + \sin k\_y\\, \sigma\_y + (m + \cos k\_x + \cos k\_y)\\, \sigma\_z\\), has the Chern number \\(\pm 1\\) for \\(0 < \lvert m \rvert < 2\\): in its gap \\(\sigma\_{xy} = \pm e^2/h\\), opposite for \\(\pm m\\), and \\(\sigma\_{xx} = 0\\).

| Test | Settings | Measured | Asserted |
| --- | --- | --- | --- |
| `kubo_moments` and `kubo_bastin` | \\(32 \times 32\\) torus, 256 moments, 6 vectors, \\(\Delta E = 3.6\\), \\(\mu = -0.3, 0, 0.4\\) | \\(\sigma\_{xy} = -1.0036\\) (\\(m = 1\\)) and \\(+1.0037\\) (\\(m = -1\\)); \\(\sigma\_{xx} = -1.5 \cdot 10^{-6}\\) | \\(\lvert \sigma\_{xy} \rvert\\) within 0.01 of 1, opposite within \\(10^{-3}\\); \\(\lvert \sigma\_{xx} \rvert < 10^{-4}\\); \\(T = 0.05\\) changes less than \\(10^{-3}\\) |
| `Spectrum::conductivity` | \\(32 \times 32\\) torus, 192 moments, 8 vectors, bounds \\(\pm 3\\), \\(\mu = -0.3, 0.2\\) | \\(\sigma\_{xy} = -0.988\\) and \\(+1.009\\); \\(\sigma\_{xx} = -0.006\\) | \\(\sigma\_{xy}\\) within 0.03 of \\(\mp 1\\), \\(\lvert \sigma\_{xx} \rvert < 0.01\\) |

The measured values are those of 28 November 2026. With 8 random vectors on 2048 orbitals, the statistical error is about 1 %.

### The thesis cases ti-dos-kpm-* and graphene-dos-kpm

The thesis KPM programs compute densities of states on tori with magnetic impurities. caroli reproduces their golden outputs with the same random vectors and impurities (drawn by its gfortran-compatible random stream, [Disorder](@/disorder.md)), the torus operator of `caroli-torus` and the plain recursion with the Jackson kernel. The thesis conventions are kept: the random vectors are random phases on the k grid taken to real space by an inverse FFT; only the spin-up components are traced (the serial run of the programs fills the spin-up density alone); the topological insulator keeps the thesis's signs of the \\(A \sin k\\) terms; the Hamiltonian is divided by \\(\Delta E = 1.01\\, (6 + \lvert V\_{\mathrm{exc}} \rvert)\\) for the topological insulator and \\(1.01\\, (3 + 1.6)\\) for graphene, centred on 0; the densities are given per cell at \\(x\_i = i/(10M)\\), \\(i = -M/2, \dots, M/2 - 1\\) (the topological insulator) or at the \\(2M\\) Chebyshev nodes (graphene).

| Case | System | Largest value | Largest difference |
| --- | --- | --- | --- |
| ti-dos-kpm-same-g | BHZ, \\(16 \times 16\\) torus, 25 impurities along \\(z\\), \\(V\_{\mathrm{exc}} = 0.55\\), 64 moments, 2 vectors | 0.83 | \\(2.8 \cdot 10^{-16}\\) |
| ti-dos-kpm-opposite-g | The same, opposite-g | 0.75 | \\(3.3 \cdot 10^{-16}\\) |
| graphene-dos-kpm | Graphene, \\(8 \times 8\\) torus, 25 impurities per sublattice (A along \\(+z\\), B along \\(-z\\)), \\(V\_{\mathrm{exc}} = 1\\), 64 moments, 2 vectors | 4.65 | \\(4.6 \cdot 10^{-15}\\) |

Measured on 28 November 2026; the tests assert \\(10^{-9}\\) of the largest value.

## Limits

- The resolution is set by the number of moments, about \\(\pi\\, \Delta E / M\\) at the centre of the spectrum: loose bounds waste moments, and a narrow feature in a wide spectrum needs many of them.
- The kernel broadens every peak, including band edges and van Hove singularities; a gap appears filled over a width of the resolution.
- A stochastic trace has an error of relative size \\(1/\sqrt{RN}\\) at most; local densities and projected densities of small regions need their own unit vectors or more random ones.
- The Kubo–Bastin conductivity costs \\(O(N M^2)\\) per random vector and keeps \\(N M\\) complex numbers (16 GB for a million orbitals and 1024 moments).
- The expansion of the resolvent needs \\(O(\Delta E / \eta)\\) moments: fine energy resolution on a wide spectrum is expensive.

## In the code

| Item | What |
| --- | --- |
| [`Spectrum`](/doc/caroli/api/caroli_kpm/spectrum/struct.Spectrum.html) | The KPM on a model and a region: [`dos`](/doc/caroli/api/caroli_kpm/spectrum/struct.Spectrum.html#method.dos), [`projected_dos`](/doc/caroli/api/caroli_kpm/spectrum/struct.Spectrum.html#method.projected_dos), [`ldos`](/doc/caroli/api/caroli_kpm/spectrum/struct.Spectrum.html#method.ldos), [`orbital_ldos`](/doc/caroli/api/caroli_kpm/spectrum/struct.Spectrum.html#method.orbital_ldos), [`conductivity`](/doc/caroli/api/caroli_kpm/spectrum/struct.Spectrum.html#method.conductivity), [`resolution`](/doc/caroli/api/caroli_kpm/spectrum/struct.Spectrum.html#method.resolution) |
| [`jackson`](/doc/caroli/api/caroli_kpm/fn.jackson.html) | The Jackson kernel \\(g\_n\\) |
| [`moments`](/doc/caroli/api/caroli_kpm/fn.moments.html), [`block_moments`](/doc/caroli/api/caroli_kpm/fn.block_moments.html) | The plain recursion for one vector; the doubling relations for a block of vectors |
| [`chebyshev_series`](/doc/caroli/api/caroli_kpm/fn.chebyshev_series.html), [`density`](/doc/caroli/api/caroli_kpm/fn.density.html) | \\(\mu\_0 + 2 \sum \mu\_n T\_n(x)\\), and the density on \\((-1, 1)\\) |
| [`random_phases`](/doc/caroli/api/caroli_kpm/fn.random_phases.html), [`interleave`](/doc/caroli/api/caroli_kpm/fn.interleave.html) | Random-phase vectors; blocks of vectors |
| [`kubo_moments`](/doc/caroli/api/caroli_kpm/kubo/fn.kubo_moments.html), [`kubo_bastin`](/doc/caroli/api/caroli_kpm/kubo/fn.kubo_bastin.html) | The moments \\(\mu\_{nm}\\) and the conductivity from them |
| [`accelerated::moments`](/doc/caroli/api/caroli_kpm/accelerated/fn.moments.html) | The moments on the GPU, checked against the CPU |
| [`Options`](/doc/caroli/api/caroli_gpu/struct.Options.html), [`Report`](/doc/caroli/api/caroli_gpu/struct.Report.html), [`Precision`](/doc/caroli/api/caroli_gpu/enum.Precision.html) | `caroli-gpu`: where a checked run goes, what it did, f32 or double-single |
| [`SparseMatrix`](/doc/caroli/api/caroli_model/sparse/struct.SparseMatrix.html) | The sparse Hamiltonian: `spectral_bounds`, `rescaled`, `apply_block` |

## References

- A. Weiße, G. Wellein, A. Alvermann, H. Fehske, *The kernel polynomial method*, Rev. Mod. Phys. 78, 275 (2006).
- J. H. García, L. Covaci, T. G. Rappoport, *Real-space calculation of the conductivity tensor for disordered topological matter*, Phys. Rev. Lett. 114, 116602 (2015).
- A. Bastin, C. Lewiner, O. Betbeder-Matibet, P. Nozières, *Quantum oscillations of the Hall effect of a fermion gas with random impurity scattering*, J. Phys. Chem. Solids 32, 1811 (1971).
- X.-L. Qi, Y.-S. Wu, S.-C. Zhang, *Topological quantization of the spin Hall effect in two-dimensional paramagnetic semiconductors*, Phys. Rev. B 74, 085308 (2006).
- C. W. Groth, M. Wimmer, A. R. Akhmerov, X. Waintal, *Kwant: a software package for quantum transport*, New J. Phys. 16, 063065 (2014).
- S. M. João, M. Anđelković, L. Covaci, T. G. Rappoport, J. M. V. P. Lopes, A. Ferreira, *KITE: high-performance accurate modelling of electronic structure and response functions of large molecules, disordered crystals and heterostructures*, R. Soc. Open Sci. 7, 191809 (2020).
- A. Demion, A. D. Verga, *Nonlinear electric transport in graphene with magnetic disorder*, Phys. Rev. B 90, 085412 (2014).
- A. Demion, *Transport électronique dans le graphène et les isolants topologiques 2D en présence de désordre magnétique*, PhD thesis, Aix-Marseille Université, 2015.
