+++
title = "Conventions and Units"
description = "The units, signs and notation shared by every page of the caroli documentation and by the code: energies, Green's functions and self-energies, leads, Bloch and Peierls phases, currents, spin and orbital matrices, Chebyshev expansions and time evolution."

[extra]
nav = "Conventions and Units"
+++

Every page of this documentation, and every formula in the doc comments of the code, follows the conventions below. A page that needs another symbol defines it where it first appears.

---

## Units

| Quantity | Unit |
| --- | --- |
| Length | The lattice constant: \\(a = 1\\). Positions are in units of the lattice vectors' length, the area of a cell in units of \\(a^2\\) |
| Energy | The model's own unit, usually the nearest-neighbour hopping \\(t = 1\\). The BHZ preset is in units of \\(A/a\\) (72.9 meV for HgTe with \\(A = 364.5\\) meV·nm and \\(a = 5\\) nm); the graphene preset in units of its hopping |
| Constants | \\(\hbar = 1\\), \\(e = 1\\): times are in units of \\(\hbar / t\\), a magnetic field is a phase per unit area, a force \\(F\\) is \\(eE\\) in units of \\(t / a\\) |
| Transmission | Dimensionless, summed over every channel of the leads, spin included |
| Conductance | \\(G = (e^2/h)\\,T(E\_F)\\): a spinful channel counts twice, one per spin |
| Spectral current | Per unit energy, in units of \\(e/h\\): the current is \\(I = (e/h)\\int dE\\,j(E)\\) |
| Density of states | Per unit energy and, when said so, per site or per cell |

## Hamiltonians

A tight-binding Hamiltonian is a Hermitian matrix \\(H\\) on the orbitals of a finite region. Site \\(i\\) owns the orbitals \\(\mathrm{offset}(i), \dots, \mathrm{offset}(i) + n\_i - 1\\); \\(H\_{ij}\\) is the \\(n\_i \times n\_j\\) block \\(\langle i \rvert H \lvert j \rangle\\). A model lists its on-site blocks and its hoppings \\(\langle (\mathbf R, a) \rvert H \lvert (\mathbf R + \mathbf n, b) \rangle\\), the reverse hops being their conjugates.

The Bloch Hamiltonian of a periodic model is

$$ H(\mathbf k) = \sum\_{\mathbf n} H\_{0\mathbf n}\\, e^{i \mathbf k \cdot \mathbf n}, $$

with \\(\mathbf n\\) the cell offset of a hopping (in units of the lattice vectors, \\(\mathbf k\\) in radians per cell along each of them).

## Green's functions

| Symbol | Definition |
| --- | --- |
| \\(z\\) | Complex energy, \\(z = E + i\eta\\). At a real energy the retarded limit \\(\eta \to 0^{+}\\) is taken exactly by the lead self-energies (\\(\eta = 0\\) inside the device) |
| \\(G(z)\\) | Retarded Green's function of the device with its leads, \\(G = (z - H - \Sigma)^{-1}\\), \\(\Sigma = \sum\_p \Sigma\_p\\) |
| \\(g\\) | Surface Green's function of a semi-infinite lead, on its first cell |
| \\(\Sigma\_p\\) | Self-energy of lead \\(p\\) on the device orbitals it couples to: \\(\Sigma\_p = V\_p\\, g\_p\\, V\_p^{\dagger}\\) |
| \\(\Gamma\_p\\) | Broadening, \\(\Gamma\_p = i\\,(\Sigma\_p - \Sigma\_p^{\dagger})\\), Hermitian and positive semi-definite |
| \\(T\_{pq}(E)\\) | Transmission from lead \\(q\\) to lead \\(p\\): \\(T\_{pq} = \mathrm{Tr}\\,[\Gamma\_p\\, G\_{pq}\\, \Gamma\_q\\, G\_{pq}^{\dagger}]\\) (the Caroli formula) |
| \\(G^{\lt}\\) | Lesser Green's function, \\(G^{\lt} = i \sum\_p f\_p\\, G\\, \Gamma\_p\\, G^{\dagger}\\) in the steady state |
| \\(f\_p(E)\\) | Occupation of lead \\(p\\) (a Fermi function, or 0 and 1 for a bias window) |

The local density of states of orbital \\(a\\) is \\(\rho\_a(E) = -\mathrm{Im}\\, G\_{aa}(E) / \pi\\).

## Leads

A lead is a semi-infinite periodic wire, described by two matrices of its unit cell:

| Symbol | Meaning |
| --- | --- |
| \\(h\_{00}\\) | The cell Hamiltonian (`Lead::h00`) |
| \\(h\_{01}\\) | The coupling to the next cell along the lead's axis: \\(h\_{01} = \langle n \rvert H \lvert n + 1 \rangle\\), towards \\(+\infty\\) (`Lead::h01`) |

In a two-terminal device of \\(N\\) slices (`TwoTerminal`), slice \\(n\\) has the Hamiltonian \\(H\_{nn}\\) and \\(V\_n = \langle n \rvert H \lvert n + 1 \rangle\\) couples it to the next. The left lead couples to slice 0 through its own \\(h\_{01}\\) (\\(\langle \text{lead} \rvert H \lvert 0 \rangle\\)), the right lead to slice \\(N - 1\\) through its \\(h\_{01}\\) (\\(\langle N - 1 \rvert H \lvert \text{lead} \rangle\\)): leads and device share the cross-section at the interfaces. The Bloch modes of a lead are written \\(\psi\_n = \varphi\\, \lambda^n\\), with \\(\lambda = e^{ik}\\) for a propagating mode.

## Magnetic fields

A field enters through Peierls phases: the hopping \\(\langle i \rvert H \lvert j \rangle\\) is multiplied by

$$ \exp\\big(i\\, \phi(\mathbf r\_i, \mathbf r\_j)\\big), \qquad \phi(\mathbf r\_i, \mathbf r\_j) = \int\_{\mathbf r\_j}^{\mathbf r\_i} \mathbf A \cdot d\mathbf l. $$

A uniform field \\(B\hat z\\) is given by \\(b\\), the phase per unit area in units of \\(\hbar/(e a^2)\\): the phase around a loop is \\(b\\) times the area it encloses, counterclockwise, and the flux quantum is \\(2\pi\\). The Landau gauges are \\(\mathbf A = (-b y, 0, 0)\\), invariant along \\(x\\), and \\(\mathbf A = (0, b x, 0)\\), invariant along \\(y\\); the symmetric gauge is \\(\mathbf A = b\\,(-y, x, 0)/2\\). A time-dependent uniform vector potential \\(\mathbf A(t)\\) multiplies a hopping of displacement \\(\mathbf d\\) by \\(e^{-i \mathbf A \cdot \mathbf d}\\); a constant force is \\(\mathbf A(t) = -\mathbf F t\\), so that the crystal momentum moves as \\(\mathbf k + \mathbf F t\\).

## Currents

The spectral particle current through a bond, from site \\(i\\) to site \\(j\\), is

$$ j\_{i \to j}(E) = 2\\,\mathrm{Re}\\,\mathrm{Tr}\\,\big[H\_{ij}\\, G^{\lt}\_{ji}(E)\big]. $$

Summed over a cross-section of a two-terminal device it equals \\(T(E)\\,[f\_L(E) - f\_R(E)]\\). With an on-site operator \\(O\\) (spin, orbital), the operator current is \\(\mathrm{Re}\\,\mathrm{Tr}\\,[(O H\_{ij} + H\_{ij} O)\\, G^{\lt}\_{ji}]\\).

## Spin and orbital matrices

| Symbol | Acts on |
| --- | --- |
| \\(s\_0, s\_x, s\_y, s\_z\\) | Spin (Pauli matrices and the identity) |
| \\(\tau\_0, \tau\_x, \tau\_y, \tau\_z\\) | An orbital or sublattice pair: the electron-like and hole-like bands \\((E\_1, H\_1)\\) of BHZ |
| \\(\Gamma\_{ij}\\) | The \\(4 \times 4\\) Dirac matrices of the BHZ basis \\((E\_1\uparrow, H\_1\uparrow, E\_1\downarrow, H\_1\downarrow)\\), as in the thesis codes |

The exchange coupling of a classical moment \\(\mathbf n\\) to the BHZ electrons is called **same-g** (\\(g\_E = g\_H\\), \\(J\\, \mathbf n \cdot \mathbf s\\)) or **opposite-g** (\\(g\_E = -g\_H\\), \\(J\\, \mathbf n \cdot \mathbf s\\, \tau\_z\\)). The thesis codes call them "ferro" and "antiferro"; they are not magnetic orders.

## Disorder

| Symbol | Meaning |
| --- | --- |
| \\(W\\) | Width of a uniform Anderson distribution: on-site energies in \\([-W/2, W/2]\\), variance \\(W^2/12\\) |
| \\(n\_I\\) | Concentration of magnetic impurities: the fraction of sites that carry one |
| \\(J\_I\\) | Exchange coupling of an impurity |
| \\(M\_z\\) | Polarisation of the moments, \\(\langle n\_z \rangle\\); \\(M\_z = 1\\) when they all point along \\(+z\\) |
| \\(\langle \cdot \rangle\\) | Average over disorder configurations |

## Chebyshev expansions

Spectral and dynamical methods rescale the Hamiltonian into \\((-1, 1)\\):

$$ \tilde H = \frac{H - e\_0}{\Delta E}, $$

with \\(e\_0\\) the centre of the spectral bounds and \\(\Delta E\\) a little more than half their width (Gershgorin's bounds by default). \\(T\_n\\) are the Chebyshev polynomials, \\(T\_{n+1}(x) = 2x\\,T\_n(x) - T\_{n-1}(x)\\); the moments are \\(\mu\_n = \langle r \rvert T\_n(\tilde H) \lvert r \rangle\\), damped by a kernel \\(g\_n\\) (Jackson's) where the page says so.

## Time evolution

States evolve by \\(i\\,\partial\_t \psi = H(t)\\,\psi\\), so \\(\psi(t + \delta t) = e^{-i H \delta t} \psi(t)\\) for a constant \\(H\\). The discrete-time quantum walks of [Quantum walks](@/quantum-walks.md) have their own one-step operator \\(U = V(J)\\, M\\, C\\).

## Matrices and indices

\\(A^{\dagger}\\) is the conjugate transpose, \\(\bar z\\) or \\(z^{\ast}\\) the complex conjugate, \\(\mathrm{Tr}\\) the trace, \\(\mathbb 1\\) the identity. Indices of orbitals and sites start at 0, as in the code.
