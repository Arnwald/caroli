+++
title = "Periodic Supercells"
description = "Hamiltonians on periodic two-dimensional supercells (tori) applied through FFTs: the translation-invariant part diagonal in k, the local terms in real space; the Fourier conventions and normalisation, how a hopping model becomes k-space blocks, the layout of the wave functions, the cost, and what uses them: the split-operator evolution and Chebyshev expansions."

[extra]
nav = "Periodic Supercells"
+++

A torus is a sample of \\(n \times n\\) unit cells of a two-dimensional lattice with periodic boundaries in both directions. The clean part of its Hamiltonian is invariant under the translations of the lattice: in the basis of Bloch states it is block diagonal, one small block \\(M(\mathbf k)\\) per wave vector. Disorder and potentials are local in real space. The crate `caroli-torus` applies \\(H = M(\mathbf k) + V(\mathbf x)\\) by moving between the two representations with two-dimensional fast Fourier transforms. This form is used where the k-space blocks themselves are needed: the split-operator time evolution, which exponentiates the kinetic part exactly at every \\(\mathbf k\\), the Chebyshev expansions of the thesis codes on tori, and the projection of a disordered torus onto its Fermi sea.

---

## The torus

The lattice is two-dimensional, with \\(n\_c\\) orbitals in its unit cell, every sublattice included: the components of the torus. The cells are indexed by their integer coordinates \\((x, y)\\), \\(0 \le x, y \lt n\\), along the primitive vectors: cell \\((x, y)\\) sits at \\(x \mathbf a\_1 + y \mathbf a\_2\\), and the periods are \\(n \mathbf a\_1\\) and \\(n \mathbf a\_2\\). The Hamiltonian is that of the \\(n \times n\\) region repeated along these periods at zero twist, `Model::bloch_hamiltonian(region, &[[n, 0, 0], [0, n, 0]], &[0.0, 0.0])` ([Periodic supercells](@/lattices.md#periodic-supercells)), written another way.

A wave function holds the \\(n^2\\) values of each component one after the other,

$$ \psi[x + n y + n^2 c] , \qquad c = 0, \dots, n\_c - 1 , $$

with \\(x\\) fastest, as the Fortran arrays `psi(N, N, N_spin)` of the thesis codes. This is not the layout of a region (site after site, the orbitals of a site together): orbital \\(c\\) of the site \\(s = x + n y\\) of a region listed with \\(x\\) fastest has the index \\(n\_c s + c\\) there and \\(s + n^2 c\\) on the torus. `Region::cuboid` lists \\(x\\) slowest, the transpose of this order.

## Fourier conventions

The transforms are those of FFTW, which the thesis codes used, both unnormalised:

$$ \hat\psi(\mathbf k) = \sum\_{\mathbf x} e^{-i \mathbf k \cdot \mathbf x}\\, \psi(\mathbf x) \quad \text{(forward)} , \qquad \psi(\mathbf x) = \frac{1}{n^2} \sum\_{\mathbf k} e^{i \mathbf k \cdot \mathbf x}\\, \hat\psi(\mathbf k) \quad \text{(backward, divided by } n^2) , $$

with \\(\mathbf k \cdot \mathbf x = k\_1 x + k\_2 y\\), \\(k\_1\\) and \\(k\_2\\) the Bloch phases per cell along the primitive vectors. `Fft2::forward` and `Fft2::backward` compute the two sums without any factor, so that a forward transform followed by a backward one multiplies by \\(n^2\\); `TorusOperator::to_k` applies the forward transform to every component, and `to_x` the backward one divided by \\(n^2\\), its inverse. The k points are in FFT order: the index \\(m\\) stands for

$$ k = \frac{2\pi m}{n} \quad (2m \lt n) , \qquad k = \frac{2\pi (m - n)}{n} \quad (2m \ge n) , $$

in \\([-\pi, \pi)\\), the Nyquist index of an even \\(n\\) being \\(-\pi\\) (`k_value`). The point \\((k\_1, k\_2)\\) has the index \\(m\_1 + n m\_2\\).

With these conventions, a hopping \\(H\_{0 \mathbf n} = \langle \mathbf x \rvert H \lvert \mathbf x + \mathbf n \rangle\\) acts as

$$ (H\psi)(\mathbf x) = \sum\_{\mathbf n} H\_{0 \mathbf n}\\, \psi(\mathbf x + \mathbf n) \quad \Longrightarrow \quad \widehat{H\psi}(\mathbf k) = \sum\_{\mathbf n} H\_{0 \mathbf n}\\, e^{i \mathbf k \cdot \mathbf n}\\, \hat\psi(\mathbf k) = M(\mathbf k)\\, \hat\psi(\mathbf k) , $$

where the shift of the summation variable is exact on the torus, the cells being taken modulo \\(n\\). \\(M(\mathbf k)\\) is the Bloch Hamiltonian of the [conventions](@/conventions.md#hamiltonians), the phase carried by the cell offset \\(\mathbf n\\). In matrix terms, the unitary transform \\(U = F/n\\) (\\(F\\) the forward sum) takes the orbitals to the Bloch states \\(e^{i \mathbf k \cdot \mathbf x}/n\\), and \\(U H\_0 U^{\dagger}\\), \\(H\_0\\) being the translation-invariant part of the Hamiltonian, is block diagonal with the blocks \\(M(\mathbf k)\\), so that

$$ H \psi = F^{-1} \big( M\\, F \psi \big) + V \psi , \qquad F^{-1} = \frac{1}{n^2}\\, (\text{backward}) . $$

## From a hopping model to k-space blocks

`kinetic_from_model(model, n)` builds the \\(n^2\\) blocks: at the k point of index \\(m\_1 + n m\_2\\),

$$ M(\mathbf k) = \sum\_{\mathbf n} H\_{0 \mathbf n}\\, e^{i (k\_1 n\_1 + k\_2 n\_2)} , $$

the Bloch Hamiltonian of a region of one cell (every sublattice) repeated along the two primitive vectors, `Model::bloch_hamiltonian` at the phases \\((k\_1, k\_2)\\). It includes the on-site blocks of the cell and the hoppings of any range, each reduced into the cell with its number of periods. An \\(n\_c \times n\_c\\) block is computed for each of the \\(n^2\\) points.

The blocks are the translation-invariant part only. `kinetic_from_model` reads the on-site matrices of the cell at the origin, site-dependent terms included, and the hoppings as they are at that cell: the model given must be the clean one, its disorder and potentials going into the local terms of the operator. A model with site-dependent hopping terms or Peierls phases is not invariant under the lattice translations and has no blocks \\(M(\mathbf k)\\); the time evolution on tori refuses it ([Time Evolution](@/dynamics.md) treats fields through a uniform vector potential, which keeps the invariance). The blocks are those of the whole cell: a lattice with several sublattices makes a torus of \\(n\_c = \sum\_\alpha n\_\alpha\\) components, as the evolution on tori does.

The local terms are a list of cells \\(s = x + n y\\) with an \\(n\_c \times n\_c\\) matrix on the orbitals of the cell: on-site disorder, magnetic impurities, potentials, any term confined to a cell.

## Applying the Hamiltonian

`TorusOperator::apply(ψ, out)` computes \\(H\psi\\) in four steps:

1. a copy of \\(\psi\\) is transformed forward, one two-dimensional FFT per component;
2. at each k point, the components are multiplied by the block: \\(\hat\phi\_j(\mathbf k) = \sum\_i M\_{ji}(\mathbf k)\\, \hat\psi\_i(\mathbf k)\\);
3. the result is transformed backward and divided by \\(n^2\\);
4. each local term adds \\(V\_s \psi(s)\\) on its cell, with the original \\(\psi\\).

A two-dimensional FFT is \\(n\\) transforms of length \\(n\\) along \\(x\\) (contiguous rows), then \\(n\\) along \\(y\\) (gathered columns), with the plans of rustfft, which handles any length, prime lengths included. From \\(n = 128\\), the rows and the columns are transformed in parallel, the columns through a transposed copy; the result is identical, bit for bit, to that of the serial path.

## Cost

For a torus of \\(n \times n\\) cells with \\(n\_c\\) components and \\(N\_V\\) local terms, one product costs

$$ \underbrace{4 n\_c\\, n\\, \mathcal F(n)}\_{\text{FFTs}} + \underbrace{n^2 n\_c^2}\_{\text{blocks}} + \underbrace{N\_V n\_c^2}\_{\text{local terms}} , $$

with \\(\mathcal F(n) = O(n \log n)\\) the cost of a transform of length \\(n\\): \\(O(n\_c n^2 \log n)\\) for the transforms in all. The blocks take \\(16 n^2 n\_c^2\\) bytes, a wave function \\(16 n^2 n\_c\\). The sparse matrix of the same torus (`Model::sparse_bloch_hamiltonian`) costs \\(O(n^2 n\_c^2 z)\\) per product, \\(z\\) being the number of hopping blocks per cell: fewer operations for short-range models, with no logarithm. The FFT form is not chosen for the speed of a product but for what it gives besides:

- the cost does not depend on the range of the hoppings;
- the kinetic part is block diagonal, so its functions are computed exactly block by block: the exponential \\(e^{-i M(\mathbf k) \delta t}\\) of a time step, the projectors on the bands, the occupied states of the clean Fermi sea;
- the clean bands, and so the exact spectral bounds of the kinetic part, come from the eigenvalues of the \\(n^2\\) blocks.

## What uses it

**The split-operator evolution** (`caroli_dynamics::SplitOperator` and `Torus`) advances a state by

$$ \psi(t + \delta t) = e^{-i V \delta t/2}\\, F^{-1} e^{-i M(\mathbf k, t + \delta t/2)\\, \delta t} F\\, e^{-i V \delta t/2}\\, \psi(t) , $$

second order in \\(\delta t\\), with the transforms and k points of `caroli-torus` (`Fft2`, `k_value`). A uniform vector potential \\(\mathbf A(t)\\) enters the blocks through the Peierls factor \\(e^{-i \mathbf A \cdot \mathbf d}\\) of each bond, which leaves them diagonal in \\(\mathbf k\\); without local terms the state stays in k space and every k point evolves on its own. [Time Evolution](@/dynamics.md) describes the method, its observables and its accuracy.

**Chebyshev expansions** take the Hamiltonian as any linear operator: `caroli_kpm::moments` calls a closure for \\(\tilde H \psi\\), and the torus operator, rescaled, serves as one. The densities of states of the thesis codes on tori (the BHZ model with magnetic impurities, graphene) are reproduced this way to rounding error (below). The evolution on tori uses the same operator for the Fermi sea of a disordered torus: random-phase vectors projected by a Chebyshev expansion of \\(\theta(\mu - H)\\), with the spectral bounds of the clean bands widened by the largest row sum of the local terms. The [kernel polynomial method](@/kpm.md) gives the expansions; its high-level `Spectrum` works on the sparse matrix of any region, open or periodic, rather than on this operator.

## Accuracy and tests

| Test | What it checks |
| --- | --- |
| `fft_conventions` (`caroli-torus`) | On a 6 × 6 grid, the forward transform equals the direct sum \\(\sum\_{\mathbf x} e^{-i \mathbf k \cdot \mathbf x} \psi(\mathbf x)\\) to \\(10^{-12}\\), and backward after forward gives \\(n^2 \psi\\) to \\(10^{-13}\\) |
| `parallel_fft_is_identical` (`caroli-torus`) | At \\(n = 128\\), the parallel transform equals the serial one bit for bit |
| `matches_real_space_hamiltonian` (`caroli-torus`) | A 4 × 4 torus of two orbitals, a complex hopping matrix \\(t\\) along \\(x\\) and \\(t^{\dagger}\\) along \\(y\\), a Hermitian on-site block and a local term: `apply` equals the dense Hamiltonian of the periodic supercell to \\(10^{-12}\\) on every entry |

The golden cases of the thesis that run on tori, measured on 28 November 2026 (`cargo test -p caroli-validation`), with the thesis's random vectors and impurities:

| Golden case | Method | Largest difference |
| --- | --- | --- |
| `ti-dos-kpm-same-g`, `-opposite-g` | Chebyshev moments with the torus operator, BHZ with magnetic impurities | \\(3.3 \times 10^{-16}\\) on densities of states up to 0.83 |
| `graphene-dos-kpm` | The same on graphene | \\(4.6 \times 10^{-15}\\) on densities of states up to 4.65 |
| `graphene-current-clean`, `-af`, `-para` | Split-operator evolution under a field | \\(4.8 \times 10^{-16}\\) on currents up to \\(1.2 \times 10^{-2}\\) |
| `graphene-width`, `graphene-density` | The same for a wave packet | \\(2.8 \times 10^{-16}\\) on its width, \\(2.5 \times 10^{-20}\\) on the sublattice densities |

## In the code

Crate `caroli-torus` (re-exported as `caroli::torus`):

| Item | Role |
| --- | --- |
| [`TorusOperator`](/doc/caroli/api/caroli_torus/struct.TorusOperator.html) | \\(H = M(\mathbf k) + V(\mathbf x)\\): `new(n, comps, kinetic, local)`, [`apply`](/doc/caroli/api/caroli_torus/struct.TorusOperator.html#method.apply), [`to_k`](/doc/caroli/api/caroli_torus/struct.TorusOperator.html#method.to_k), [`to_x`](/doc/caroli/api/caroli_torus/struct.TorusOperator.html#method.to_x), `len`, `fft` |
| [`Fft2`](/doc/caroli/api/caroli_torus/struct.Fft2.html) | Unnormalised two-dimensional transforms, `forward` and `backward` |
| [`kinetic_from_model`](/doc/caroli/api/caroli_torus/fn.kinetic_from_model.html) | The blocks \\(M(\mathbf k)\\) of a clean model |
| [`k_value`](/doc/caroli/api/caroli_torus/fn.k_value.html) | The wave number of an FFT index |
| [`caroli_dynamics::SplitOperator`](/doc/caroli/api/caroli_dynamics/struct.SplitOperator.html), [`caroli_dynamics::torus::Torus`](/doc/caroli/api/caroli_dynamics/torus/struct.Torus.html) | The split-operator evolution on tori |
| [`caroli_kpm::moments`](/doc/caroli/api/caroli_kpm/fn.moments.html) | Chebyshev moments of any operator given as a closure |

## References

- J. W. Cooley and J. W. Tukey, *An algorithm for the machine calculation of complex Fourier series*, Math. Comp. 19, 297 (1965).
- M. Frigo and S. G. Johnson, *The design and implementation of FFTW3*, Proc. IEEE 93, 216 (2005): the conventions of the transforms.
- M. D. Feit, J. A. Fleck and A. Steiger, *Solution of the Schrödinger equation by a spectral method*, J. Comput. Phys. 47, 412 (1982): the split-operator method.
- A. Weiße, G. Wellein, A. Alvermann and H. Fehske, *The kernel polynomial method*, Rev. Mod. Phys. 78, 275 (2006).
- A. Demion and A. D. Verga, *Nonlinear electric transport in graphene with magnetic disorder*, Phys. Rev. B 90, 085412 (2014): graphene with magnetic impurities on tori under a field.
