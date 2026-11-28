+++
title = "Self-Consistent Born Approximation"
description = "Disorder-averaged Green's functions in the self-consistent Born approximation: the mean field and cumulant vertices of Anderson disorder and magnetic impurities, the self-consistency on a k grid, the Anderson-accelerated fixed point, the averaged density of states, the reduced SCBA of the BHZ model with magnetic impurities, and the sign of its mass self-energy, corrected from the published derivation."

[extra]
nav = "Born Approximation"
+++

On average over its disorder, a sample is described by the disorder-averaged Green's function \\(\langle G \rangle\\). The average restores the translation invariance of the clean crystal, and the whole effect of the disorder goes into a self-energy. caroli computes it in the self-consistent Born approximation (SCBA): the mean field of the disorder plus its second cumulant, resummed self-consistently over the non-crossing diagrams. It gives the renormalised band parameters of a disordered crystal (the masses and chemical potentials of a topological insulator), the broadening of its states and its averaged density of states, for the cost of a sum over a k grid per iteration. It is a weak-disorder theory: localisation and the higher cumulants of the disorder are left out, and the exact methods of [transport](@/transport.md) and of the [kernel polynomial method](@/kpm.md) are the references to check it against.

The last part of this page corrects the sign of the mass self-energy in the published Born analysis of the BHZ model with magnetic impurities (L. Raymond, A. D. Verga and A. Demion; chapter 2 of the thesis), with the checks that settle it.

---

## The averaged Green's function

A periodic model \\(H(\mathbf k)\\) with \\(n\\) orbitals per cell carries a random potential \\(V = \sum\_{\mathbf R} U\_{\mathbf R}\\): a matrix \\(U\_{\mathbf R}\\) on the orbitals of each cell \\(\mathbf R\\), independent from cell to cell and identically distributed. Averaged over the disorder, the Green's function is diagonal in \\(\mathbf k\\), and the Dyson equation defines the self-energy:

$$ \langle G \rangle(\mathbf k, z) = \big[ z - H(\mathbf k) - \Sigma(\mathbf k, z) \big]^{-1}, \qquad z = E + i\eta. $$

Write \\(U = \langle U \rangle + \delta U\\). The mean \\(\langle U \rangle\\) is uniform: it is the first-order self-energy, the mean field. At second order the fluctuations of different cells are independent and of zero mean, so only one cell at a time contributes, and the self-energy is local, independent of \\(\mathbf k\\):

$$ \Sigma = \Sigma\_{\mathrm{MF}} + \Sigma\_2, \qquad \Sigma\_{\mathrm{MF}} = \langle U \rangle, \qquad \Sigma\_2 = \big\langle \delta U\\, G\_{\mathrm{loc}}\\, \delta U \big\rangle. $$

In the Born approximation \\(G\_{\mathrm{loc}}\\) is the local Green's function of the mean-field crystal. The self-consistent Born approximation puts the averaged one in its place,

$$ G\_{\mathrm{loc}}(z) = \frac{1}{N\_k} \sum\_{\mathbf k} \big[ z - H(\mathbf k) - \Sigma\_{\mathrm{MF}} - \Sigma\_2(z) \big]^{-1}, $$

which resums every non-crossing diagram of the second cumulant. The crossed diagrams (weak localisation) and the third and higher cumulants are left out.

The fluctuations enter through their second cumulant, a tensor on the orbitals of a cell. caroli writes it as a sum of products of Hermitian matrices with real weights, the vertices \\((w\_t, V\_t)\\):

$$ \langle \delta U \otimes \delta U \rangle = \sum\_t w\_t\\, V\_t \otimes V\_t \quad \Longrightarrow \quad \Sigma\_2 = \sum\_t w\_t\\, V\_t\\, G\_{\mathrm{loc}}\\, V\_t. $$

The unit cell holds every sublattice, so the cell is the unit of independence. An on-site disorder drawn independently on each sublattice is one vertex per sublattice, each acting on the orbitals of its site, as the `scba` run of the [command line](@/cli.md) builds it.

## Disorders

| Disorder | \\(\Sigma\_{\mathrm{MF}}\\) | Vertices \\((w\_t, V\_t)\\) |
| --- | --- | --- |
| Anderson, energies uniform in \\([-W/2, W/2]\\), the same on the orbitals of a site | 0 | \\((W^2/12,\\ \mathbb 1)\\) |
| Magnetic impurities, concentration \\(n\_I\\), exchange \\(J\_I\\) | \\(n\_I J\_I \langle n\_z \rangle\\, S\_z\\) | \\((n\_I J\_I^2 v\_z,\\ S\_z)\\), \\((n\_I J\_I^2 v\_{\perp}/2,\\ S\_x)\\), \\((n\_I J\_I^2 v\_{\perp}/2,\\ S\_y)\\) |
| Independent disorders together | The sum | All the vertices |

### Anderson disorder

On-site energies uniform in \\([-W/2, W/2]\\) ([Conventions](@/conventions.md#disorder)) have zero mean and variance \\(W^2/12\\). With the same energy on every orbital of the cell, `Disorder::anderson(W, n)` gives

$$ \Sigma\_{\mathrm{MF}} = 0, \qquad \Sigma\_2 = \frac{W^2}{12}\\, G\_{\mathrm{loc}}. $$

### Magnetic impurities

A fraction \\(n\_I\\) of the sites carries a classical unit moment \\(\mathbf n\\), coupled through the exchange \\(J\_I\\, \mathbf n \cdot \mathbf S\\), with \\(\mathbf S = (S\_x, S\_y, S\_z)\\) the spin matrices of the model: \\(\mathbf s\\) for same-g and \\(\mathbf s\\, \tau\_z\\) for opposite-g in BHZ ([Conventions](@/conventions.md#spin-and-orbital-matrices)). On a site, \\(U = \eta\\, J\_I\\, \mathbf n \cdot \mathbf S\\), with the occupation \\(\eta \in \\{0, 1\\}\\), \\(\langle \eta \rangle = n\_I\\), independent of the moment.

Every distribution of `Moments` ([Disorder](@/disorder.md)) draws \\(n\_z\\) uniformly in \\([a, 1]\\) with a uniform azimuth:

| `Moments` | \\(a\\) | \\(\langle n\_z \rangle\\) |
| --- | --- | --- |
| `Isotropic` | \\(-1\\) | 0 |
| `Cone { theta0 }` | \\(\cos\theta\_0\\) | \\((1 + \cos\theta\_0)/2\\) |
| `Polarized { mz }` | \\(2 M\_z - 1\\) | \\(M\_z\\) |

So \\(\langle n\_z \rangle = (1 + a)/2\\), \\(\langle n\_z^2 \rangle = (1 + a + a^2)/3\\), \\(\langle n\_x^2 \rangle = \langle n\_y^2 \rangle = (1 - \langle n\_z^2 \rangle)/2\\), and the cross moments vanish. Since \\(\eta^2 = \eta\\), the covariances of \\(X\_a = \eta\\, n\_a\\) are \\(n\_I \langle n\_a n\_b \rangle - n\_I^2 \langle n\_a \rangle \langle n\_b \rangle\\), and

$$ \Sigma\_{\mathrm{MF}} = n\_I J\_I \langle n\_z \rangle\\, S\_z, \qquad \Sigma\_2 = n\_I J\_I^2 \Big[ v\_z\\, S\_z G\_{\mathrm{loc}} S\_z + \frac{v\_{\perp}}{2} \big( S\_x G\_{\mathrm{loc}} S\_x + S\_y G\_{\mathrm{loc}} S\_y \big) \Big], $$

$$ v\_z = \langle n\_z^2 \rangle - n\_I \langle n\_z \rangle^2, \qquad v\_{\perp} = 1 - \langle n\_z^2 \rangle. $$

For the polarised moments of the thesis, \\(\langle n\_z^2 \rangle = M\_z^2 + (1 - M\_z)^2/3\\), so \\(v\_z = (1 - n\_I) M\_z^2 + (1 - M\_z)^2/3\\) and \\(v\_{\perp} = \tfrac{2}{3} (1 - M\_z)(1 + 2 M\_z)\\). `Disorder::magnetic(n_I, J_I, moments, S)` builds the three vertices; the function `magnetic` takes \\(\langle n\_z \rangle\\) and \\(\langle n\_z^2 \rangle\\) directly.

### Independent disorders

Independent disorders add: their mean fields add, and so do their cumulants. `Disorder::and` sums the mean fields and puts the vertices together, for instance magnetic impurities on top of Anderson disorder.

## Self-consistency on a k grid

`Scba::from_model(model, grid, disorder)` samples \\(H(\mathbf k)\\) of the unit cell on a uniform grid of the Brillouin zone, with `grid[a]` points along reciprocal direction \\(a\\) (\\(\mathbf k\\) in radians per cell along each lattice vector, [Conventions](@/conventions.md#hamiltonians)). The grid is that of the thesis codes (`k_grid`): \\(k = 2\pi i/m\\) for \\(i = -m/2, \dots, m/2 - 1\\) when \\(m\\) is even, the grid symmetric about 0 inside \\((-\pi, \pi)\\) when it is odd, \\(k\_x\\) varying fastest. A 3D grid stacks such planes along \\(k\_z\\).

Each evaluation of the map

$$ F(\Sigma\_2) = \sum\_t w\_t\\, V\_t\\, G\_{\mathrm{loc}}(z; \Sigma\_2)\\, V\_t $$

inverts one \\(n \times n\\) matrix per k point: \\(O(N\_k\\, n^3)\\) operations. Blocks of up to 16 orbitals are inverted in place by Gauss–Jordan elimination with partial pivoting, without allocation, larger ones by an LU factorisation. Grids of 512 points or more are summed in parallel, in chunks of 256 k points added in a fixed order, so that the result does not depend on the number of threads.

The energy carries an imaginary part \\(\eta\\). A finite grid is a finite periodic crystal whose local Green's function has poles on the real axis, and \\(\eta\\) smooths them. Inside the bands the self-energy has an imaginary part of its own, the disorder broadening. In the BHZ calculations of the Born addendum, the SCBA masses move by at most \\(6 \cdot 10^{-4}\\) from a \\(256 \times 64\\) to a \\(256 \times 256\\) grid, and by at most \\(2 \cdot 10^{-3}\\) from \\(\eta = 10^{-3}\\) to \\(6 \cdot 10^{-3}\\).

## The fixed point

### Plain mixing

`Scba::solve(z, guess, p, tol, max_iter)` iterates \\(\Sigma\_2 \leftarrow (1 - p)\\, \Sigma\_2 + p\\, F(\Sigma\_2)\\) until the largest element of \\(F(\Sigma\_2) - \Sigma\_2\\), in modulus, is below `tol`. A non-finite update stops it with a NaN residual: a singular local Green's function (a real energy on an eigenvalue of the grid) never looks converged. Mixing converges linearly, and slowly when the map is close to marginal.

### Anderson acceleration

`Scba::solve_anderson(z, guess, depth, tol, max_iter)` finds the same fixed point by Anderson acceleration (Anderson mixing, also known as DIIS), as implemented:

1. \\(\Sigma\_2\\) is flattened into a real vector \\(x\\) of \\(2n^2\\) components, the real and imaginary parts. Each iterate gives \\(g = F(x)\\) and the residual \\(f = g - x\\); the convergence measure is the largest modulus of an element of \\(f\\), NaN as soon as one is NaN.
2. The history holds the last `depth` differences \\(\Delta f\_l = f\_{l+1} - f\_l\\) and \\(\Delta g\_l = g\_{l+1} - g\_l\\).
3. A step solves the least-squares problem

   $$ \gamma = \arg\min\_{\gamma} \Big\lVert f - \sum\_l \gamma\_l\\, \Delta f\_l \Big\rVert, \qquad x\_{\text{new}} = g - \sum\_l \gamma\_l\\, \Delta g\_l, $$

   by its normal equations, regularised by \\(10^{-12}\\) of their mean diagonal and solved by Gaussian elimination with partial pivoting. Without history, or if the normal equations are singular, \\(x\_{\text{new}} = g\\): a plain step.
4. If \\(x\_{\text{new}}\\) is not finite, the history is dropped and \\(x\_{\text{new}} = g\\).
5. \\(F(x\_{\text{new}})\\) is evaluated. If its residual is NaN or at least ten times the previous one, the history is dropped, a restart; otherwise the new differences join the history, the oldest leaving beyond `depth`. The step is kept in both cases.
6. The iteration stops when the residual is below `tol`, or after `max_iter` evaluations of \\(F\\). It returns the last \\(F(x)\\) as \\(\Sigma\_2\\), the number of evaluations (k sums) and the last residual.

The extrapolation minimises the linearised residual over the span of the last iterates, with a full step. On a linear map and without truncation of the history, Anderson acceleration is equivalent to GMRES (Walker and Ni).

| Call | Start | Depth | Tolerance | Largest number of k sums |
| --- | --- | --- | --- | --- |
| `Scba::self_energy(E, η)` | \\(\Sigma\_2 = 0\\) | 8 | \\(10^{-11}\\) | 500 |
| `Scba::sweep(energies, η)` | The previous energy's \\(\Sigma\_2\\) | 8 | \\(10^{-11}\\) | 500 |

A sweep takes each energy from the previous solution. Across a band edge the previous point can lead astray: when a point does not converge (NaN, or a residual above \\(10^{-11}\\)), it is solved again from zero and the better of the two is kept. Only a solution with a finite residual is passed on.

### The averaged density of states

`Scba::dos(E, η, Σ₂)` is the density of states per unit cell,

$$ \rho(E) = -\frac{1}{\pi}\\, \mathrm{Im}\\, \mathrm{Tr}\\, G\_{\mathrm{loc}}(E + i\eta), $$

with the self-energy found at that energy (\\(\Sigma\_2 = 0\\) for the mean-field crystal). `Scba::total_self_energy` gives \\(\Sigma\_{\mathrm{MF}} + \Sigma\_2\\).

## Accuracy and validation

| Test | Asserted |
| --- | --- |
| The Born limit: weak Anderson disorder on the square lattice, \\(W = 0.3\\), \\(48 \times 48\\) grid, \\(E = -1.3\\), \\(\eta = 0.05\\) | \\(\Sigma\_2 = (W^2/12)\\, G^{0}\_{\mathrm{loc}}\\) within 2 % of its modulus, \\(\mathrm{Im}\\, \Sigma\_2 < 0\\) |
| One band, \\(H(\mathbf k) = 0\\), \\(\Sigma = w/(z - \Sigma)\\) | \\(\Sigma = (z - \sqrt{z^2 - 4w})/2\\), the retarded branch, within \\(10^{-10}\\) |
| Anderson acceleration against mixing: BHZ with opposite-g impurities (\\(n\_I = 0.3\\), \\(J\_I = 0.9\\), \\(M\_z = 0.8\\)), \\(32 \times 16\\) grid, \\(z = 0.05 + 10^{-3} i\\) | The same \\(\Sigma\_2\\) within \\(10^{-10}\\) (both to a residual of \\(10^{-12}\\)), with at least five times fewer k sums |
| The moments of the magnetic distributions, 200,000 draws of each | \\(\langle n\_z \rangle\\) and the weight of \\(S\_z\\) within 0.01 |
| The sum rule: BHZ with opposite-g impurities (\\(n\_I = 0.2\\), \\(J\_I = 0.8\\)) and Anderson disorder (\\(W = 0.5\\)), \\(16 \times 16\\) grid, \\(\eta = 0.1\\), 321 energies in \\([-8, 8]\\) | Every residual below \\(10^{-10}\\); \\(\int \rho\\, dE = 4\\) within 0.08, the Lorentzian tails beyond \\(\pm 8\\); \\(\rho \ge 0\\) |
| A real energy on an eigenvalue of the grid | A NaN residual, for both solvers |

The thesis SCBA programs are reproduced with their own grids, weights and iteration schedules (mixing, tolerances, and for the Anderson and matrix programs the shift \\(-i\eta\\) they add to \\(\Sigma\\) before each energy). These two are rebuilt on `Scba::update` and `mix`; the reduced program is replicated as it stands (`ScbaAnalytic`, below). Measured on 28 November 2026, the tests asserting \\(10^{-10}\\):

| Golden case | Program | Largest difference |
| --- | --- | --- |
| ti-scba-anderson | Anderson disorder, \\(16 \times 16\\) grid | \\(4.4 \cdot 10^{-16}\\) |
| ti-scba-matrix-same-g, -opposite-g | Magnetic impurities along \\(z\\), \\(4 \times 4\\) matrix SCBA, \\(32 \times 16\\) grid | \\(2.5 \cdot 10^{-15}\\) |
| ti-scba-analytic-same-g, -opposite-g | The reduced SCBA below, \\(n\_I = 0.4\\), \\(M\_z = 0.8\\), \\(64 \times 16\\) grid | \\(4.9 \cdot 10^{-16}\\) |

## BHZ with magnetic impurities

The two spin blocks of the BHZ model ([Tight-binding models](@/models.md)) are, on the square lattice,

$$ h\_\sigma(\mathbf k) = -D\_{\mathbf k}\\, \tau\_0 + (M - B\_{\mathbf k})\\, \tau\_z + A\\, (\sigma \sin k\_x\\, \tau\_x - \sin k\_y\\, \tau\_y), \qquad B\_{\mathbf k} = B\\, (4 - 2\cos k\_x - 2\cos k\_y), $$

and \\(D\_{\mathbf k}\\) likewise, with \\(\sigma = \pm 1\\) for spin up and down. The thesis parameters are \\(A = 1\\), \\(B = -0.376406\\), \\(D = -0.280933\\), \\(M = -0.137\\): the clean system is topological, \\(M/B > 0\\).

With the moments along \\(z\\) (\\(M\_z = 1\\), the case of the published maps) the exchange conserves \\(s\_z\\), and the two blocks are independent disordered systems. The mean field \\(n\_I J\_I M\_z\\, s\_z \tau\_\alpha\\) (\\(\tau\_\alpha = \tau\_0\\) for same-g, \\(\tau\_z\\) for opposite-g) shifts, block by block,

- the chemical potential, \\(\mu\_\sigma = -\sigma\\, n\_I J\_I M\_z\\), for same-g;
- the mass, \\(M\_\sigma = M + \sigma\\, n\_I J\_I M\_z\\), for opposite-g;

and block \\(\sigma\\) of the mean-field crystal has the Green's function \\([z + \mu\_\sigma - h\_\sigma(\mathbf k; M\_\sigma)]^{-1}\\).

### The reduced SCBA

The longitudinal vertex keeps the spin and the transverse ones exchange the blocks. After the sum over \\(\mathbf k\\) the local Green's function of a block has only \\(\tau\_0\\) and \\(\tau\_z\\) components, which commute with \\(\tau\_\alpha\\), so the coupling drops out of the second-order term:

$$ \Sigma\_\sigma = n\_I J\_I^2\\, \big[ v\_z\\, G\_{\sigma,\mathrm{loc}} + v\_{\perp}\\, G\_{\bar\sigma,\mathrm{loc}} \big] = \Sigma^{0}\_\sigma\\, \tau\_0 + \Sigma^{z}\_\sigma\\, \tau\_z, $$

with \\(\bar\sigma = -\sigma\\). At this order the two couplings differ only through the mean field. The renormalised (barred) parameters make the averaged block a clean block, \\([z + \bar\mu\_\sigma - h\_\sigma(\mathbf k; \bar M\_\sigma)]^{-1}\\):

$$ \bar\mu\_\sigma = \mu\_\sigma - \Sigma^{0}\_\sigma, \qquad \bar M\_\sigma = M\_\sigma + \Sigma^{z}\_\sigma, $$

the mass entering \\(h\_\sigma\\) with a plus sign, and so with a minus sign in \\(z + \mu - h\\). With \\(\Delta\_\sigma = (z + \bar\mu\_\sigma + D\_{\mathbf k})^2 - (\bar M\_\sigma - B\_{\mathbf k})^2 - A^2 (\sin^2 k\_x + \sin^2 k\_y)\\), the k sum gives four equations for the four complex unknowns \\((\bar M\_\uparrow, \bar M\_\downarrow, \bar\mu\_\uparrow, \bar\mu\_\downarrow)\\) at each \\((J\_I, E\_F)\\), \\(z = E\_F + i\eta\\):

$$ \bar\mu\_\sigma = \mu\_\sigma - \frac{n\_I J\_I^2}{N\_k} \sum\_{\mathbf k} \Big[ \frac{v\_z}{\Delta\_\sigma} (z + \bar\mu\_\sigma + D\_{\mathbf k}) + \frac{v\_{\perp}}{\Delta\_{\bar\sigma}} (z + \bar\mu\_{\bar\sigma} + D\_{\mathbf k}) \Big], $$

$$ \bar M\_\sigma = M\_\sigma + \frac{n\_I J\_I^2}{N\_k} \sum\_{\mathbf k} \Big[ \frac{v\_z}{\Delta\_\sigma} (\bar M\_\sigma - B\_{\mathbf k}) + \frac{v\_{\perp}}{\Delta\_{\bar\sigma}} (\bar M\_{\bar\sigma} - B\_{\mathbf k}) \Big]. $$

For \\(M\_z = 1\\), \\(v\_{\perp} = 0\\) and the two blocks decouple. caroli's general SCBA solves the same problem as a \\(4 \times 4\\) matrix and reads \\(\bar M\_\sigma = M + \mathrm{Re}\\,(\Sigma\_{EE} - \Sigma\_{HH})/2\\) and \\(\bar\mu\_\sigma = -\mathrm{Re}\\,(\Sigma\_{EE} + \Sigma\_{HH})/2\\) from the total self-energy \\(\Sigma\_{\mathrm{MF}} + \Sigma\_2\\) of each block.

### Band edges and inversion lines

The renormalised block has its gap at \\(\mathbf k = 0\\), where \\(D\_{\mathbf k} = B\_{\mathbf k} = \sin k = 0\\):

- its bands start at \\(E = -\bar\mu\_\sigma \pm \bar M\_\sigma\\) (real parts), and \\(E\_F\\) lies in its gap when \\(\lvert E\_F + \bar\mu\_\sigma \rvert < \lvert \bar M\_\sigma \rvert\\);
- it is topological when \\(\bar M\_\sigma / B > 0\\) (a band inversion at \\(\Gamma\\); on the lattice, \\(0 < \bar M\_\sigma / B < 4\\)), and the line \\(\bar M\_\sigma = 0\\) is its topological transition.

The parameters depend on \\(E\_F\\) through \\(z\\), so each band edge of a Born phase diagram is the zero contour of \\(E\_F + \bar\mu\_\sigma \mp \bar M\_\sigma\\) on the \\((J\_I, E\_F)\\) grid.

### The thesis program and its replica

The thesis program of the reduced SCBA solves the printed form of these equations (next section) at each point of a \\(64 \times 64\\) grid of \\((J\_I, E\_F)\\): the k sum over a \\(256 \times 64\\) grid, \\(\eta = 10^{-3}\\), a start from the mean field, then a damped fixed point \\(X \leftarrow p\\, F(X) + (1 - p)\\, X\\), with \\(p = 0.15\\) down to a tolerance of \\(10^{-4}\\) (at most 500 iterations), then \\(p = 0.8\\) down to \\(10^{-6}\\). Its replica, `ScbaAnalytic` in `caroli_validation::thesis`, reproduces it:

| Method | What |
| --- | --- |
| `ScbaAnalytic::point(J_I, E_F)`, `run()` | The published program, its two errors included: \\((\bar M\_\uparrow, \bar\mu\_\uparrow, \bar M\_\downarrow, \bar\mu\_\downarrow)\\), real parts |
| `ScbaAnalytic::point_corrected(J_I, E_F)`, `run_corrected()` | The same program with the sign of the mass self-energy and the weight \\(v\_z\\) corrected, everything else unchanged (equations, start, two-stage mixing) |

`point_corrected` is the general SCBA of `caroli_born` with the vertices of `magnetic`: the test `corrected_reduction_is_the_matrix_scba` finds them within \\(7 \cdot 10^{-8}\\) to \\(1.3 \cdot 10^{-7}\\) (asserted \\(10^{-5}\\)) for both couplings, at \\(n\_I = 0.2\\), \\(M\_z = 0.8\\) (so that the spin-flip vertices count), \\(\eta = 10^{-2}\\), \\((J\_I, E\_F) = (0.3, 0.05)\\) and \\((0.9, -0.1)\\).

## The sign of the mass self-energy

The SCBA of the published analysis (Raymond, Verga and Demion, Secs. IV A and IV B; the thesis, chapter 2, section « Discussion : l'approximation de Born ») renormalises the masses of the two spin blocks with the wrong sign, and overestimates the weight \\(v\_z\\) of the longitudinal fluctuations. The program that drew the Born phase diagrams (Fig. 4 of the paper) implements the printed equations faithfully: its replica reproduces the published Born data to \\(10^{-14}\\). This section gives the correct equations, the checks that settle them, and what changes. The full analysis is the [Born addendum](https://github.com/Arnwald/caroli/blob/main/docs/born-addendum/born_addendum.pdf). The numerical results of the paper and its conclusions are unchanged; the Born interpretation is what changes.

### The published equations

The paper and the thesis define the renormalised parameters by

$$ \mathrm{Re}\\, \Sigma \equiv -\mathrm{diag}\big[ (\bar M\_\uparrow - M\_\uparrow)\\, \tau\_z + (\bar\mu\_\uparrow - \mu\_\uparrow)\\, \tau\_0,\\ (\bar M\_\downarrow - M\_\downarrow)\\, \tau\_z - (\bar\mu\_\downarrow - \mu\_\downarrow)\\, \tau\_0 \big] \qquad \text{(as printed)}, $$

which gives the equation for \\(\bar\mu\_\sigma\\) above and, for the masses,

$$ \bar M\_\sigma = M\_\sigma - \frac{n\_I J\_I^2}{N\_k} \sum\_{\mathbf k} \Big[ \frac{v\_z}{\Delta\_\sigma} (\bar M\_\sigma - B\_{\mathbf k}) + \frac{v\_{\perp}}{\Delta\_{\bar\sigma}} (\bar M\_{\bar\sigma} - B\_{\mathbf k}) \Big] \qquad \text{(as printed)}, $$

with the weight \\(v\_z = \langle n\_z^2 \rangle - n\_I^2 M\_z^2 = (1 - n\_I^2) M\_z^2 + (1 - M\_z)^2/3\\). (The printed definition also gives the \\(\tau\_0\\) terms of the two blocks opposite signs; the printed equations for \\(\bar\mu\_\sigma\\) use the same sign for both, the right one.)

### The correct equations

The renormalised parameters are those of a clean block, \\(z + \mu\_\sigma - h\_\sigma(\mathbf k; M\_\sigma) - \Sigma\_\sigma = z + \bar\mu\_\sigma - h\_\sigma(\mathbf k; \bar M\_\sigma)\\). The mass enters \\(h\_\sigma\\) as \\(+M \tau\_z\\), the chemical potential as \\(-\mu\\, \tau\_0\\). Identifying the components:

$$ \mathrm{Re}\\, \Sigma\_\sigma = (\bar M\_\sigma - M\_\sigma)\\, \tau\_z - (\bar\mu\_\sigma - \mu\_\sigma)\\, \tau\_0, $$

$$ \bar M\_\sigma = M\_\sigma + \frac{n\_I J\_I^2}{N\_k} \sum\_{\mathbf k} \Big[ \frac{v\_z}{\Delta\_\sigma} (\bar M\_\sigma - B\_{\mathbf k}) + \frac{v\_{\perp}}{\Delta\_{\bar\sigma}} (\bar M\_{\bar\sigma} - B\_{\mathbf k}) \Big], \qquad v\_z = (1 - n\_I) M\_z^2 + \frac{(1 - M\_z)^2}{3}. $$

The minus sign of the printed definition is right for \\(\mu\\) and wrong for \\(M\\). A one-line check: a uniform, non-random term \\(\delta\\, \tau\_z\\) is a self-energy \\(\Sigma = \delta\\, \tau\_z\\) that shifts the mass to \\(M + \delta\\); the printed definition gives \\(M - \delta\\). It is not a choice of convention either: a convention \\(\langle G \rangle = [g^{-1} + \Sigma]^{-1}\\) flips the \\(\tau\_0\\) and \\(\tau\_z\\) components together, while the printed equations put the same sign in front of both sums although \\(\mu\\) and \\(M\\) enter the Hamiltonian with opposite signs.

The weight: the prefactor \\(n\_I\\) is already taken out of the cumulant \\(n\_I \langle n\_z^2 \rangle - n\_I^2 M\_z^2\\), so the printed \\(v\_z\\) takes it out twice and overestimates the longitudinal fluctuations by a factor \\(1 + n\_I\\) at \\(M\_z = 1\\). The factor is positive: it changes the size of the correction, never its direction. Its size matters: with the corrected sign but the printed weight, the opposite-g spin-up inversion at \\(E\_F = 0.02\\) would fall at \\(J\_I = 0.470\\); with both corrections it lies at 0.410, and the exact masses put it at 0.400.

### Lowest order and the topological Anderson insulator

With the mean-field parameters on the right-hand side, in the continuum (\\(\mathbf k\\) up to \\(k\_{\ast} = \pi\\)), the integrand of \\(\Sigma^{z}\\) tends to \\(B/[(B^2 - D^2) k^2]\\) at large \\(k\\), and its integral is a logarithm, cut off where \\((B^2 - D^2) k\_0^4 \simeq \lvert \Delta\_\sigma(E\_F, 0) \rvert\\):

$$ \mathrm{Re}\\, \Sigma^{z}\_\sigma \simeq \frac{n\_I J\_I^2 v\_z}{8\pi}\\, \frac{B}{B^2 - D^2}\\, \ln \left\lvert \frac{(B^2 - D^2)\\, k\_{\ast}^4}{\Delta\_\sigma(E\_F, 0)} \right\rvert. $$

\\(B^2 > D^2\\) and the logarithm is large and positive when \\(E\_F\\) is in the gap, so \\(\mathrm{Re}\\, \Sigma^{z}\\) has the sign of \\(B\\). With the correct identification, \\(\bar M\_\sigma - M\_\sigma = \mathrm{Re}\\, \Sigma^{z}\_\sigma\\): the disorder moves the mass away from zero on the topological side, \\(\bar M / B\\) grows. This is the renormalisation behind the topological Anderson insulator (Li, Chu, Jain and Shen; Groth et al.; Jiang et al.), the mechanism the paper follows. The printed sign moves the masses towards the trivial side.

For same-g, \\(n\_I = 0.2\\), \\(J\_I = 0.3\\), \\(E\_F = 0\\), spin up (\\(\mu\_\uparrow = -0.06\\)): \\(B/(B^2 - D^2) = -6.0\\), the logarithm is 6.0, and with \\(v\_z = 0.8\\), \\(\mathrm{Re}\\, \Sigma^{z} \simeq -0.021\\). The correct sign gives \\(\bar M\_\uparrow \simeq -0.158\\), against \\(-0.149\\) for the full corrected SCBA and \\(-0.153\\) for the exact mass. The printed sign gives \\(-0.116\\) (\\(-0.112\\) with the printed weight as well, against \\(-0.123\\) for the published SCBA).

### Checks that do not use the derivation

**The matrix SCBA.** The self-energy iterated as a \\(4 \times 4\\) matrix, \\(\Sigma = \sum\_t w\_t V\_t\\, G\_{\mathrm{loc}}\\, V\_t\\), with the exchange vertices and their second-cumulant weights on the same grid, needs no reduction and no identification. The reduced equations with the corrected sign reproduce it to \\(10^{-7}\\) for both couplings (above); with the printed sign they do not.

**The exact renormalised masses.** The disorder-averaged Green's function at \\(\mathbf k = 0\\) defines the self-energy to all orders in \\(J\_I\\):

$$ \Sigma(E) = E + i\eta - H\_0(\mathbf 0) - \langle G(\mathbf 0, E + i\eta) \rangle^{-1}. $$

In each block \\(H\_0(\mathbf 0) = M \tau\_z\\) and \\(\langle G(\mathbf 0) \rangle\\) is diagonal in the E/H basis, so \\(\bar M = M + \mathrm{Re}\\,(\Sigma\_{EE} - \Sigma\_{HH})/2\\), \\(\bar\mu = -\mathrm{Re}\\,(\Sigma\_{EE} + \Sigma\_{HH})/2\\), and the broadening \\(\Gamma = -\mathrm{Im}\\,(\Sigma\_{EE} + \Sigma\_{HH})/2\\), which excludes \\(\eta\\). The elements \\(\langle \phi\_a \rvert (E + i\eta - H)^{-1} \lvert \phi\_a \rangle\\), with \\(\phi\_a\\) the normalised \\(\mathbf k = 0\\) plane wave on orbital \\(a\\), come from the Chebyshev expansion of the resolvent ([Kernel polynomial method](@/kpm.md)) on a \\(160 \times 160\\) periodic lattice with \\(\lfloor n\_I \cdot 160^2 \rfloor\\) impurities, \\(\eta = 0.006\\). Two independent samples agree to \\(10^{-3}\\).

{{<img src="born_masses.webp" alt="Renormalised masses of the two spin blocks against the exchange J_I: exact values (circles), published SCBA (dashed), corrected SCBA (solid) and mean field (dotted). Left: same-g, n_I = 0.2, E_F = 0. Right: opposite-g, n_I = 0.4, E_F = 0.02. A block is topological below zero." />}}

Exact masses from a \\(160 \times 160\\) periodic sample (2 configurations, \\(\eta = 0.006\\)); SCBA on the \\(256 \times 64\\) grid of the thesis program, \\(\eta = 10^{-3}\\). A block is topological for \\(\bar M < 0\\) (\\(B < 0\\)).

| Case | \\(J\_I\\) | Exact | Published | Corrected |
| --- | --- | --- | --- | --- |
| same-g, \\(\bar M\_\uparrow\\), \\(E\_F = 0\\) | 0.2 | \\(-0.1428\\) | \\(-0.1312\\) | \\(-0.1419\\) |
| | 0.4 | \\(-0.1720\\) | \\(-0.1121\\) | \\(-0.1597\\) |
| | 0.6 | \\(-0.2432\\) | \\(-0.0705\\) | \\(-0.1989\\) |
| same-g, \\(\bar M\_\downarrow\\), \\(E\_F = 0\\) | 0.2 | \\(-0.1408\\) | \\(-0.1319\\) | \\(-0.1413\\) |
| | 0.4 | \\(-0.1500\\) | \\(-0.1175\\) | \\(-0.1536\\) |
| | 0.6 | \\(-0.1628\\) | \\(-0.0960\\) | \\(-0.1734\\) |
| opposite-g, \\(\bar M\_\uparrow\\), \\(E\_F = 0.02\\) | 0.30 | \\(-0.0302\\) | \\(+0.0029\\) | \\(-0.0313\\) |
| | 0.35 | \\(-0.0147\\) | \\(+0.0307\\) | \\(-0.0164\\) |
| | 0.40 | \\(+0.0002\\) | \\(+0.0591\\) | \\(-0.0021\\) |
| | 0.45 | \\(+0.0145\\) | \\(+0.0884\\) | \\(+0.0098\\) |
| opposite-g, \\(\bar M\_\downarrow\\), \\(E\_F = 0.02\\) | 0.40 | \\(-0.3377\\) | \\(-0.2506\\) | \\(-0.3422\\) |
| same-g, \\(\bar M\_\downarrow\\), \\(E\_F = -0.05\\) | 0.8 | \\(-0.1790\\) | \\(-0.0605\\) | \\(-0.2084\\) |
| | 1.0 | \\(-0.1964\\) | \\(-0.0176\\) | \\(-0.2569\\) |
| | 1.2 | \\(-0.2150\\) | \\(+0.0331\\) | \\(-0.3129\\) |
| | 1.5 | \\(-0.2485\\) | \\(+0.1235\\) | \\(-0.3511\\) |

- **Direction.** Measured from the mean field, the exact masses move towards the topological side, as the corrected SCBA and unlike the published one.
- **Weak disorder.** At same-g, \\(J\_I = 0.2\\), the corrected SCBA is within \\(10^{-3}\\) of the exact masses; the published one is off by 0.01, in the opposite direction.
- **The chemical potential.** The exact \\(\bar\mu\\) test the sign the derivation keeps. At same-g, \\(E\_F = 0\\), \\(J\_I = 0.4\\): spin up, mean field \\(-0.080\\), corrected SCBA \\(-0.103\\), exact \\(-0.117\\), and \\(-0.060\\) with the sign of the \\(\bar\mu\\) equation reversed; spin down, \\(+0.080\\), \\(+0.067\\), \\(+0.070\\), against \\(+0.092\\) reversed.
- **The inversion.** At opposite-g the exact spin-up mass changes sign at \\(J\_I = 0.40\\), where the corrected SCBA puts it (0.41). The published SCBA puts it at 0.30.
- **The block that carries \\(G = 1\\).** At same-g, \\(E\_F = -0.05\\), deep in the \\(G = 1\\) plateau, the exact spin-down mass stays topological and its gap widens up to \\(J\_I = 1.5\\), with a broadening below 0.005: no state lies at \\(E\_F\\). The published SCBA inverts this block near \\(J\_I = 1.1\\).
- **Convergence.** On a \\(256 \times 256\\) sample and grid the exact masses move by at most \\(2 \cdot 10^{-3}\\) and the SCBA by at most \\(6 \cdot 10^{-4}\\); halving \\(\eta\\) to 0.003 moves the exact masses by at most \\(2 \cdot 10^{-3}\\).

At same-g the two blocks drift away from the corrected SCBA in opposite directions as \\(J\_I\\) grows. This is the third cumulant of the binary disorder, \\(\langle (\delta U)^3 \rangle = \pm\\, n\_I (1 - n\_I)(1 - 2 n\_I)\\, J\_I^3\\), which changes sign with the spin and which the SCBA leaves out. Replacing the impurities by a Gaussian potential of the same mean and variance on every site, which has no higher cumulants, puts the exact masses on the corrected SCBA within \\(3 \cdot 10^{-3}\\) up to \\(J\_I = 0.5\\). Relative to the variance the third cumulant scales as \\((1 - 2 n\_I) J\_I\\), which is why opposite-g at \\(n\_I = 0.4\\) stays so close. Further along the same-g line \\(E\_F = -0.06\\), an impurity band of the spin-up block crosses \\(E\_F\\) (\\(0.4 \lesssim J\_I \lesssim 0.8\\)), and near \\(J\_I \approx 0.87\\), where \\(\langle G(\mathbf 0) \rangle\_{HH}\\) vanishes, the exact \\(\bar M\_\uparrow\\) changes sign through infinity, together with \\(\bar\mu\_\uparrow\\), with a broadening up to 1.2. This is neither a band inversion nor a topological transition, and it lies beyond any Born approximation. A trivial spin-up gap opens beyond it, after the spin-up channel is lost.

**Spin-resolved transport.** With \\(M\_z = 1\\) the transmission splits exactly into \\(T = T\_\uparrow + T\_\downarrow\\), computed block by block by recursive Green's functions ([Recursive Green's function](@/recursive-green.md)) on the ribbons of the published maps (\\(400 \times 64\\) sites, \\(n\_I \cdot 256 \cdot 64\\) impurities in the 256 central columns, 8 configurations; at width 256, 3 configurations with a disordered length of 256):

| Case | \\(W\\) | \\(J\_I\\) | \\(E\_F\\) | \\(T\_\uparrow\\) | \\(T\_\downarrow\\) | Published | Corrected |
| --- | --- | --- | --- | --- | --- | --- | --- |
| same-g | 64 | 1.2 | \\(-0.05\\) | 0.000 | 1.000 | \\(\bar M\_\downarrow = +0.033\\), trivial | \\(\bar M\_\downarrow = -0.313\\) |
| same-g | 64 | 1.3 | \\(-0.12\\) | 0.000 | 1.000 | \\(\bar M\_\downarrow = +0.080\\), trivial | \\(\bar M\_\downarrow = -0.314\\) |
| opposite-g | 64 | 0.30 | 0.02 | 0.840 | 1.000 | \\(\bar M\_\uparrow = +0.003\\) | \\(\bar M\_\uparrow = -0.031\\) |
| opposite-g | 64 | 0.35 | 0.02 | 0.005 | 1.000 | \\(\bar M\_\uparrow = +0.031\\), trivial | \\(\bar M\_\uparrow = -0.016\\) |
| opposite-g | 256 | 0.35 | 0.02 | 0.989 | 1.000 | \\(\bar M\_\uparrow = +0.031\\), trivial | \\(\bar M\_\uparrow = -0.016\\) |
| opposite-g | 256 | 0.40 | 0.02 | 0.339 | 1.000 | \\(\bar M\_\uparrow = +0.059\\) | \\(\bar M\_\uparrow = -0.002\\) |

At same-g, the spin-down block carries a quantised channel, in every configuration, where the published masses make it trivial: a trivial block carries no chiral channel. At opposite-g, the spin-up channel disappears before the exact inversion in the 64-site ribbons, and later when the ribbon is wider: at width 256 and \\(J\_I = 0.35\\), \\(T\_\uparrow = 0.989\\) (the same within 0.002 in the three configurations) where the published SCBA opens a trivial gap of 0.06.

### What changes for the Born phase diagrams

{{<img src="born_phase.webp" alt="Born lines over the published conductance maps. Top: opposite-g, n_I = 0.4; bottom: same-g, n_I = 0.2. Left: the published lines; right: the corrected SCBA. Light blue: G within 0.05 of 1; blue: within 0.05 of 2. Solid lines: spin-up band edges; dashed: spin-down band edges; dotted: lines where a renormalised mass vanishes." />}}

The Born lines over the published conductance maps (Fig. 1 of the paper, 101 configurations at opposite-g and 50 at same-g, \\(M\_z = 1\\)): published on the left, corrected on the right. Light blue: \\(\lvert \langle G \rangle - 1 \rvert < 0.05\\); blue: \\(\lvert \langle G \rangle - 2 \rvert < 0.05\\). Solid: spin-up band edges; dashed: spin-down band edges; dotted: \\(\bar M\_\sigma = 0\\). The figure keeps the thesis labels, F for same-g and AF for opposite-g.

**Same-g.** The published lines invert both masses: \\(\bar M\_\uparrow = 0\\) at \\(J\_I \approx 0.65\\)–\\(0.95\\), then \\(\bar M\_\downarrow = 0\\) at \\(J\_I \approx 1.0\\)–\\(1.2\\). Beyond the second line no block is topological and \\(G\\) should vanish, yet the map shows \\(G = 1\\) up to \\(J\_I = 1.5\\): 566 of its 1065 points at \\(G = 1\\) lie where the published masses make both blocks trivial. With the correct sign no mass changes sign. The corrected lines locate where the spin-up channel starts to fall, at the spin-up band edge, and keep spin down topological, as the exact masses do. Along lines of constant \\(E\_F\\), \\(G\\) leaves 2 at the corrected spin-up band edge, and the plateau begins 0.2 to 0.4 further in \\(J\_I\\).

**Opposite-g.** The published line \\(\bar M\_\uparrow = 0\\) at \\(J\_I \approx 0.29\\) lies at the left edge of the \\(G = 1\\) region, as the paper describes. The corrected one, at \\(J\_I \approx 0.41\\)–\\(0.45\\), lies inside it. The left edge is a finite-width effect. A BHZ edge state of mass \\(M\\) decays into the bulk over (Zhou et al.)

$$ \xi \simeq \frac{A \lvert B \rvert}{\lvert M \rvert \sqrt{B^2 - D^2}} \simeq \frac{1.50}{\lvert M \rvert}\\ \text{sites} $$

(10.7 sites for the clean mass by the exact root). In a ribbon of width \\(W\\) the two counter-propagating spin-up edge states overlap once \\(\xi\\) approaches \\(W\\), and the disorder backscatters between them before the mass changes sign: for \\(W = 64\\), at \\(\lvert \bar M\_\uparrow \rvert \approx 0.015\\)–\\(0.03\\), \\(J\_I \approx 0.30\\)–\\(0.35\\). \\(T\_\uparrow = 1/2\\) at \\(J\_I \approx 0.32\\), 0.355 and 0.39 for \\(W = 64\\), 128 and 256: the transition converges on the exact inversion, 0.40. The wrong sign moves the Born inversion from 0.40 to 0.30, the finite width moves the loss of the channel to 0.32–0.35: the published line fell on the edge of the map by coincidence.

Against the \\(G = 1\\) plateau of the published maps (\\(\lvert \langle G \rangle - 1 \rvert < 0.05\\)), a block counts for one channel if it is topological and \\(E\_F\\) lies in its gap (the localised reading), or if it is topological whatever \\(E\_F\\) (the topological reading). Coverage is the share of the plateau predicted at \\(G = 1\\); precision the share of the points predicted at \\(G = 1\\) that lie on the plateau. Predicting \\(G = 1\\) everywhere gives a coverage of 100 % and a precision of 26 % (same-g) or 6 % (opposite-g).

| Map | | Points at \\(G = 1\\) | Localised, published | Localised, corrected | Topological, published | Topological, corrected |
| --- | --- | --- | --- | --- | --- | --- |
| same-g, \\(n\_I = 0.2\\) | coverage | 1065 | 20 % | 99.9 % | 39 % | 0 % |
| | precision | | 17 % | 35 % | 51 % | – |
| opposite-g, \\(n\_I = 0.4\\) | coverage | 122 | 94 % | 88 % | 96 % | 59 % |
| | precision | | 7 % | 7 % | 9 % | 8 % |

At same-g the corrected lines cover the plateau, and their other \\(G = 1\\) points lie on the crossover before it, where \\(E\_F\\) has left the spin-up gap but the spin-up states still conduct. At opposite-g no version does much better than chance: the \\(G = 1\\) window of the 64-site ribbons is narrow, bounded by the width on the left and by impurity states in the spin-down gap on the right.

### What stays and what changes

Unchanged:

- the numerical results of the paper: the conductance maps, the local currents and the local densities of states (its Figs. 1 to 3);
- its main conclusion: a disorder-induced \\(G = 1\\) Chern-insulator phase for both couplings, carried by the spin-down edge state and caused by the suppression of one spin channel through selective scattering and localisation.

Changed:

- the sign of the mass equations of the SCBA, and the weight \\(v\_z\\);
- the Born phase diagrams and their reading. At same-g the spin-down mass never changes sign. The plateau begins where the spin-up states at \\(E\_F\\) stop conducting, after \\(E\_F\\) has entered the spin-up band, shifted by the mean exchange field; at stronger disorder an impurity band of the spin-up block crosses \\(E\_F\\), and a trivial gap opens only after the spin-up channel is lost. At opposite-g the spin-up inversion lies at \\(J\_I \simeq 0.40\\) for \\(n\_I = 0.4\\), and the left edge of the \\(G = 1\\) region of the maps is set by the width of the ribbons.

caroli's example `ti_magnetic` draws the Born phase diagram from the general SCBA, with the correct sign, over its own conductance maps; it gives \\(\bar M\_\uparrow = -0.0165\\) at opposite-g, \\(J\_I = 0.35\\), \\(E\_F = 0.02\\), and \\(\bar M\_\downarrow = -0.314\\) at same-g, \\(J\_I = 1.3\\), \\(E\_F = -0.12\\). The examples `born_lines`, `born_self_energy`, `born_spin_channels` and `born_wide_maps` of `caroli-validation` compute the published and corrected lines, the exact masses and the spin-resolved transmissions of the addendum.

## Limits

- Second order in the fluctuations, resummed over the non-crossing diagrams: no weak or strong localisation, no third cumulant. Binary disorder (impurities present or absent) departs from it as \\((1 - 2 n\_I) J\_I\\) relative to the variance.
- No impurity bands or resonances: an impurity level crossing \\(E\_F\\) needs a T-matrix or a coherent-potential treatment.
- The self-energy is local and the disorder independent from cell to cell; correlated disorder is outside the model.
- The k grid must resolve \\(\eta\\) and the scales of the bands; a finite grid with \\(\eta \to 0\\) has poles on the real axis.
- The renormalised parameters of a BHZ block are read at \\(\mathbf k = 0\\): they describe the gap at \\(\Gamma\\) only.

## In the code

| Item | What |
| --- | --- |
| [`Scba`](/doc/caroli/api/caroli_born/struct.Scba.html) | \\(H(\mathbf k)\\) on a grid (`hk`), the mean field and the vertices |
| [`Scba::from_model`](/doc/caroli/api/caroli_born/struct.Scba.html#method.from_model) | The SCBA of a model with a `Disorder`, \\(H(\mathbf k)\\) sampled on [`k_grid`](/doc/caroli/api/caroli_born/fn.k_grid.html) |
| [`Scba::self_energy`](/doc/caroli/api/caroli_born/struct.Scba.html#method.self_energy), [`Scba::sweep`](/doc/caroli/api/caroli_born/struct.Scba.html#method.sweep) | \\(\Sigma\_2\\) at one energy, or along a list of energies |
| [`Scba::solve_anderson`](/doc/caroli/api/caroli_born/struct.Scba.html#method.solve_anderson), [`Scba::solve`](/doc/caroli/api/caroli_born/struct.Scba.html#method.solve) | Anderson acceleration, plain mixing |
| [`Scba::update`](/doc/caroli/api/caroli_born/struct.Scba.html#method.update), [`Scba::local_green`](/doc/caroli/api/caroli_born/struct.Scba.html#method.local_green) | The map \\(F\\) and \\(G\_{\mathrm{loc}}\\) |
| [`Scba::dos`](/doc/caroli/api/caroli_born/struct.Scba.html#method.dos), [`Scba::total_self_energy`](/doc/caroli/api/caroli_born/struct.Scba.html#method.total_self_energy) | The averaged density of states, \\(\Sigma\_{\mathrm{MF}} + \Sigma\_2\\) |
| [`Solution`](/doc/caroli/api/caroli_born/struct.Solution.html) | \\(\Sigma\_2\\), the number of k sums, the last change |
| [`Disorder`](/doc/caroli/api/caroli_born/struct.Disorder.html) | [`anderson`](/doc/caroli/api/caroli_born/struct.Disorder.html#method.anderson), [`magnetic`](/doc/caroli/api/caroli_born/struct.Disorder.html#method.magnetic), [`and`](/doc/caroli/api/caroli_born/struct.Disorder.html#method.and) |
| [`anderson`](/doc/caroli/api/caroli_born/fn.anderson.html), [`magnetic`](/doc/caroli/api/caroli_born/fn.magnetic.html) | The mean field and the vertices from the moments |
| [`Moments`](/doc/caroli/api/caroli_disorder/enum.Moments.html) | The distributions of the moments |
| [`bhz_spin`](/doc/caroli/api/caroli_model/presets/fn.bhz_spin.html) | The spin matrices of the same-g and opposite-g exchange |
| `caroli_validation::thesis::ScbaAnalytic` ([source](https://github.com/Arnwald/caroli/blob/main/crates/caroli-validation/src/thesis.rs)) | The thesis reduced SCBA, published (`point`, `run`) and corrected (`point_corrected`, `run_corrected`); not part of the published crates |

## References

- L. Raymond, A. D. Verga, A. Demion, *Anomalous quantum Hall effect induced by disorder in topological insulators*, Phys. Rev. B 92, 075101 (2015), arXiv:1505.07145.
- A. Demion, *Transport électronique dans le graphène et les isolants topologiques 2D en présence de désordre magnétique*, PhD thesis, Aix-Marseille Université, 2015.
- A. Demion, *The sign of the mass self-energy in the Born analysis of "Anomalous quantum Hall effect induced by disorder in topological insulators"*, note, October 2026 ([born_addendum.pdf](https://github.com/Arnwald/caroli/blob/main/docs/born-addendum/born_addendum.pdf)).
- B. A. Bernevig, T. L. Hughes, S.-C. Zhang, *Quantum spin Hall effect and topological phase transition in HgTe quantum wells*, Science 314, 1757 (2006).
- J. Li, R.-L. Chu, J. K. Jain, S.-Q. Shen, *Topological Anderson insulator*, Phys. Rev. Lett. 102, 136806 (2009).
- C. W. Groth, M. Wimmer, A. R. Akhmerov, J. Tworzydło, C. W. J. Beenakker, *Theory of the topological Anderson insulator*, Phys. Rev. Lett. 103, 196805 (2009).
- H. Jiang, L. Wang, Q.-F. Sun, X. C. Xie, *Numerical study of the topological Anderson insulator in HgTe/CdTe quantum wells*, Phys. Rev. B 80, 165316 (2009).
- B. Zhou, H.-Z. Lu, R.-L. Chu, S.-Q. Shen, Q. Niu, *Finite size effects on helical edge states in a quantum spin-Hall system*, Phys. Rev. Lett. 101, 246807 (2008).
- D. G. Anderson, *Iterative procedures for nonlinear integral equations*, J. ACM 12, 547 (1965).
- P. Pulay, *Convergence acceleration of iterative sequences. The case of SCF iteration*, Chem. Phys. Lett. 73, 393 (1980).
- H. F. Walker, P. Ni, *Anderson acceleration for fixed-point iterations*, SIAM J. Numer. Anal. 49, 1715 (2011).
- H. Bruus, K. Flensberg, *Many-Body Quantum Theory in Condensed Matter Physics*, Oxford University Press, 2004 (the disorder average and the Born approximation).
