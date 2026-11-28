+++
title = "Keldysh: Densities and Currents"
description = "The non-equilibrium steady state of a device between leads: the lesser Green's function built from the electrons each lead injects, occupied densities, bias windows, bond, interface and spin currents, current conservation, the two ways caroli computes them (recursive Green's functions and the scattering states of nested dissection), and their validation against the thesis codes."

[extra]
nav = "Keldysh"
+++

When the leads of a device sit at different chemical potentials, a current flows and the device is no longer in equilibrium. caroli computes this steady state for non-interacting electrons: the lesser Green's function \\(G^{\lt}\\), made of the electrons each lead injects, and from it the occupied local densities, the current through every bond, spin densities and spin currents. Use it to see where the current flows (edge channels, paths around impurities), how a bias fills a sample, or how a conductance splits between the spins. The transmission alone is on [Green's functions and the Caroli formula](@/transport.md).

Two routes give the same \\(G^{\lt}\\): a recursion over the slices of a two-terminal device (`caroli-keldysh`), and the scattering states of the nested-dissection solvers, for any number of leads (`caroli-green`). They agree to \\(10^{-10}\\). The recursion reproduces the local currents of the thesis codes to \\(10^{-17}\\).

---

## The steady state

A device of Hamiltonian \\(H\\) is coupled to leads \\(p = 1, 2, \dots\\). Each lead is a reservoir of non-interacting electrons in equilibrium, with the occupation \\(f\_p(E)\\): a Fermi function of chemical potential \\(\mu\_p\\) and temperature \\(T\_p\\), or a step. Nothing in the device exchanges energy with the electrons (no phonons, no interactions), so an electron injected at the energy \\(E\\) leaves through one of the leads at the same energy. The steady state is a sum over energies of independent scattering problems.

Lead \\(p\\) acts on the device through its retarded self-energy \\(\Sigma\_p\\) and its broadening \\(\Gamma\_p = i(\Sigma\_p - \Sigma\_p^{\dagger})\\) ([Conventions](@/conventions.md#green-s-functions)). It injects its electrons through the lesser self-energy

$$ \Sigma^{\lt}\_p(E) = i\\, f\_p(E)\\, \Gamma\_p(E), $$

and the Keldysh equation of the steady state gives the lesser Green's function of the device:

$$ G^{\lt}(E) = G\\, \Big( \sum\_p \Sigma^{\lt}\_p \Big)\\, G^{\dagger} = i \sum\_p f\_p(E)\\, G(E)\\, \Gamma\_p(E)\\, G^{\dagger}(E), $$

with \\(G = (E - H - \Sigma)^{-1}\\) the retarded Green's function, \\(\Sigma = \sum\_p \Sigma\_p\\), and \\(G^{\dagger}\\) the advanced one. \\(G^{\lt}\\) is anti-Hermitian, \\((G^{\lt})^{\dagger} = -G^{\lt}\\). Its diagonal blocks hold the occupations, its blocks between coupled sites the currents.

Each term is the spectral function of the electrons one lead injects, \\(A\_p = G\\, \Gamma\_p\\, G^{\dagger}\\). At a real energy they make up the whole spectral function of the device,

$$ A = i\\,(G - G^{\dagger}) = G\\, \Gamma\\, G^{\dagger} = \sum\_p A\_p, \qquad \Gamma = \sum\_p \Gamma\_p, $$

because \\(G^{-1} - (G^{\dagger})^{-1} = \Sigma^{\dagger} - \Sigma = i\Gamma\\). In equilibrium (every \\(f\_p = f\\)) this gives \\(G^{\lt} = i f A\\): the occupied density is \\(f\\) times the local density of states.

The identity needs \\(G\\) to exist. A bound state of the device couples to no lead and makes \\(E - H - \Sigma\\) singular at its energy; the leads do not fill it. \\(G^{\lt}\\) describes the scattering states only.

### Scattering states

Write each broadening as \\(\Gamma\_p = W\_p W\_p^{\dagger}\\), with one column of \\(W\_p\\) per open channel of lead \\(p\\). Then

$$ G\\, \Gamma\_p\\, G^{\dagger} = \psi\_p\\, \psi\_p^{\dagger}, \qquad \psi\_p = G\\, W\_p, \qquad G^{\lt} = i \sum\_p f\_p\\, \psi\_p\\, \psi\_p^{\dagger}. $$

Column \\(c\\) of \\(\psi\_p\\) solves \\((E - H - \Sigma)\\, \psi = W\_p e\_c\\): it is the part on the device of the scattering state that lead \\(p\\) feeds through channel \\(c\\), reflected and transmitted into the other leads. Another basis of the channels, \\(W\_p U\\) with \\(U\\) unitary, mixes the columns and leaves \\(\psi\_p \psi\_p^{\dagger}\\) unchanged.

## Occupied densities

The occupied spectral density of orbital \\(a\\), per unit energy, is

$$ n\_a(E) = \frac{\mathrm{Im}\\, G^{\lt}\_{aa}(E)}{2\pi} = \sum\_p f\_p(E)\\, \frac{(\psi\_p \psi\_p^{\dagger})\_{aa}}{2\pi} \ge 0, $$

and \\(\int dE\\, n\_a(E)\\) is the number of electrons the leads put on the orbital (the spin is part of the orbitals).

| Occupations | \\(n\_a(E)\\) is |
| --- | --- |
| Every \\(f\_p = 1\\) | The local density of states of the scattering states, \\(-\mathrm{Im}\\, G\_{aa}/\pi\\) |
| \\(f\_q = 1\\), the others 0 | The density of the states lead \\(q\\) injects, \\((A\_q)\_{aa}/2\pi\\) |
| Every \\(f\_p = f(E)\\) | \\(f(E)\\) times the local density of states (equilibrium) |
| Steps at \\(\mu\_L > \mu\_R\\) | The local density of states below \\(\mu\_R\\), the left-injected states alone between \\(\mu\_R\\) and \\(\mu\_L\\), nothing above |

With an on-site operator \\(O\\), a Hermitian matrix on the orbitals of a site (the spin \\(s\_z\\), an orbital projector), the density of site \\(i\\) is

$$ n^{O}\_i(E) = \frac{\mathrm{Tr}\\,[O\\, G^{\lt}\_{ii}(E)]}{2\pi i} = \sum\_p f\_p \sum\_c \frac{\psi\_{p,c}(i)^{\dagger}\\, O\\, \psi\_{p,c}(i)}{2\pi}, $$

where \\(\psi\_{p,c}(i)\\) is column \\(c\\) of \\(\psi\_p\\) on the orbitals of site \\(i\\). \\(O = 1\\) gives the occupied density of the site, \\(O = s\_z\\) its spin density along \\(z\\).

## Currents

### Bond currents

The particle current from site \\(i\\) to a coupled site \\(j\\), per unit energy, is

$$ j\_{i \to j}(E) = 2\\,\mathrm{Re}\\,\mathrm{Tr}\\,\big[H\_{ij}\\, G^{\lt}\_{ji}(E)\big], $$

with \\(H\_{ij} = \langle i \rvert H \lvert j \rangle\\) the hopping block and the trace over the orbitals of the two sites. Its unit is \\(e/h\\): the current through the bond is \\(I\_{i \to j} = (e/h) \int dE\\, j\_{i \to j}(E)\\), positive when electrons flow from \\(i\\) to \\(j\\). It is antisymmetric, \\(j\_{j \to i} = -j\_{i \to j}\\), since \\((G^{\lt})^{\dagger} = -G^{\lt}\\) and \\(H\_{ji} = H\_{ij}^{\dagger}\\).

### Kirchhoff's law and the Landauer current

Summed over the bonds of a site \\(i\\), the currents make a commutator:

$$ \sum\_{j} j\_{i \to j}(E) = \mathrm{Tr}\\,\big[H G^{\lt} - G^{\lt} H\big]\_{ii}. $$

With \\(H = E - \Sigma - G^{-1}\\) on the left of \\(G^{\lt}\\), \\(H = E - \Sigma^{\dagger} - (G^{\dagger})^{-1}\\) on its right, and \\(G^{\lt} = G\\, \Sigma^{\lt} G^{\dagger}\\),

$$ H G^{\lt} - G^{\lt} H = G\\, \Sigma^{\lt} - \Sigma^{\lt} G^{\dagger} + G^{\lt} \Sigma^{\dagger} - \Sigma\\, G^{\lt}. $$

On a site that no lead touches, \\(\Sigma\\) and \\(\Sigma^{\lt}\\) have neither row nor column, and the sum vanishes: **Kirchhoff's law holds at every inner site, at every energy.** On the sites that lead \\(p\\) touches, the same terms are the current that enters the device from lead \\(p\\). Summed over them, with \\(G - G^{\dagger} = -iA\\),

$$ J\_p(E) = \mathrm{Tr}\\,\big[\Sigma^{\lt}\_p (G - G^{\dagger}) + G^{\lt} (\Sigma\_p^{\dagger} - \Sigma\_p)\big] = \sum\_q T\_{pq}(E)\\, \big[f\_p(E) - f\_q(E)\big], $$

the Landauer–Büttiker current, with \\(T\_{pq} = \mathrm{Tr}\\,[\Gamma\_p G \Gamma\_q G^{\dagger}]\\). With lead \\(q\\) alone filled (\\(f\_q = 1\\), the others 0), \\(T\_{pq}\\) leaves through each other lead \\(p\\). In a two-terminal device every cross-section carries the same current, the one that enters from the left:

$$ \sum\_{i \in \mathcal L,\\, j \in \mathcal R} j\_{i \to j}(E) = T(E)\\, \big[f\_L(E) - f\_R(E)\big], $$

with \\(\mathcal L\\) and \\(\mathcal R\\) the sites on either side of the cut. The electrons of each lead satisfy these laws on their own: replacing \\(\Sigma^{\lt}\\) by \\(\Sigma^{\lt}\_p\\) changes nothing in the argument.

### Interface currents

A two-terminal device cut into slices couples slice \\(n\\) to slice \\(n + 1\\) through \\(V\_n = \langle n \rvert H \lvert n+1 \rangle\\) ([Conventions](@/conventions.md#leads)). The current through the cut between them, the sum of the bond currents across it, is

$$ j\_n(E) = 2\\,\mathrm{Re}\\,\mathrm{Tr}\\,\big[V\_n\\, G^{\lt}\_{n+1,n}(E)\big] = T(E)\\, \big[f\_L(E) - f\_R(E)\big] \quad \text{for every } n. $$

### Spin and other operator currents

With an on-site operator \\(O\\), the same matrix on every site, the current of \\(O\\) through a bond is

$$ j^{O}\_{i \to j}(E) = \mathrm{Re}\\,\mathrm{Tr}\\,\big[(O H\_{ij} + H\_{ij} O)\\, G^{\lt}\_{ji}(E)\big], $$

which is \\(j\_{i \to j}\\) for \\(O = 1\\). A spin-up electron counts \\(+1\\) in the current of \\(s\_z\\), a spin-down one \\(-1\\) (there is no factor \\(\hbar/2\\)).

When \\(O\\) commutes with every block of \\(H\\), as \\(s\_z\\) in a model that conserves the spin, the argument above holds with \\(O\\) inside the trace. The current of \\(O\\) then obeys Kirchhoff's law, and the current of \\(s\_z\\) through every cross-section of a two-terminal device is \\((T\_{\uparrow} - T\_{\downarrow})(f\_L - f\_R)\\), each spin block being a device of its own. When \\(O\\) does not commute with \\(H\\) (spin–orbit coupling that mixes the spins, moments away from the \\(z\\) axis), its current has sources and sinks inside the device.

## Bias windows and energy integrals

The occupations are \\(f\_p(E) = f(E; \mu\_p, T\_p)\\), from `fermi(E, μ, T)`: a Fermi–Dirac function written so that it never overflows, and at \\(T = 0\\) a step with \\(f(\mu) = 1\\).

| Regime | Occupations | What the currents give |
| --- | --- | --- |
| Linear response, \\(T = 0\\) | \\(f\_L = 1\\), \\(f\_R = 0\\) at \\(E\_F\\) | The currents per unit bias: a small bias \\(V\\) drives \\((e^2/h)\\, j\_{i \to j}(E\_F)\\, V\\) through each bond, and \\(G = (e^2/h)\\, T(E\_F)\\) through each cross-section |
| Finite bias, \\(T = 0\\) | \\(f\_L - f\_R = 1\\) for \\(\mu\_R < E \le \mu\_L\\) | The current \\(I = (e/h) \int dE\\, j(E)\\), integrated over the window |
| Finite temperature | Fermi functions | The same integral, over the energies where \\(f\_L \ne f\_R\\) |

A run computes \\(G^{\lt}\\) at the energies it is given. The integral, \\(I \approx (e/h) \sum\_k j(E\_k)\\, \Delta E\\), is left to the caller: the thesis cases below sum three energies across a window of \\(\pm 10^{-3}\\).

caroli solves no Poisson equation: the potential inside the device is the one the model holds. A bias enters through the occupations of the leads and, where the physics asks for it, through potentials set by hand. `TwoTerminal::with_lead_potentials(v_L, v_R)` adds \\(v\\, \mathbb 1\\) to the cell Hamiltonian of each lead, which shifts its bands, and an on-site term of the model carries any profile inside the device (the thesis cases use a linear drop).

## The recursive computation

For a two-terminal device of \\(N\\) slices (`TwoTerminal`), `Lesser::compute(sys, E, method, f_L, f_R)` builds the blocks of \\(G^{\lt}\\) that the local observables need, separately for the electrons of each lead (`Injected`):

- the diagonal block \\(G^{\lt}\_{nn}\\) of every slice;
- the block \\(G^{\lt}\_{n,n+1}\\) between each slice and the next.

The hoppings of a slice reach only its neighbours, so these blocks hold every on-site density and every bond current.

The left lead couples to slice 0 and the right lead to slice \\(N - 1\\), so each lead needs one column of the retarded Green's function. The two sweeps of the [recursive Green's function](@/recursive-green.md) give at one energy \\(g^{L}\_n\\), the Green's function of slices \\(0, \dots, n\\) with the left lead alone, and \\(g^{R}\_n\\), that of slices \\(n, \dots, N - 1\\) with the right lead alone (`Sweeps`). From the full diagonal blocks at the two ends,

$$ G\_{n0} = g^{R}\_n\\, V\_{n-1}^{\dagger}\\, G\_{n-1,0}, \qquad G\_{n,N-1} = g^{L}\_n\\, V\_n\\, G\_{n+1,N-1}, $$

and the lesser blocks injected by each lead are

$$ G^{\lt,L}\_{nm} = i f\_L\\, G\_{n0}\\, \Gamma\_L\\, G\_{m0}^{\dagger}, \qquad G^{\lt,R}\_{nm} = i f\_R\\, G\_{n,N-1}\\, \Gamma\_R\\, G\_{m,N-1}^{\dagger}, \qquad m \in \\{n, n+1\\}. $$

The transmission comes from the same Green's functions, \\(T = \mathrm{Tr}\\,[\Gamma\_L G\_{0,N-1} \Gamma\_R G\_{0,N-1}^{\dagger}]\\), so that the currents and \\(T\\) agree to rounding. The cost is that of the recursive transmission: \\(O(N W^3)\\) operations and \\(O(N W^2)\\) memory for slices of \\(W\\) orbitals.

The lead self-energies follow the method chosen:

| `SelfEnergyMethod` | Leads | Device |
| --- | --- | --- |
| `Modes` | Mode matching at the real energy, exact ([Lead modes](@/lead-modes.md)) | Real energy |
| `ModesBroadened { eta }` | Mode matching at \\(E + i\eta\\) | Real energy, as in the thesis codes |
| `Decimation { eta }` | Lopez Sancho–Rubio decimation at \\(E + i\eta\\) | \\(E + i\eta\\) |

From the blocks, `occupation(n)` gives \\(n\_a(E)\\) on slice \\(n\\), `interface_current(sys, n)` the current from slice \\(n\\) to slice \\(n + 1\\) (reading \\(G^{\lt}\_{n+1,n} = -(G^{\lt}\_{n,n+1})^{\dagger}\\)), and `bond_currents(sys)` the current through every bond inside a slice and between neighbouring slices. Bond currents need the sites of each slice, which `TwoTerminal::from_model` records.

## Scattering states by nested dissection

The [nested-dissection](@/nested-dissection.md) solvers give the scattering states on the whole device in one elimination, for two leads (`NestedTwoTerminal::scattering_states`) or any number (`NestedMultiTerminal::scattering_states`):

1. **Channels.** \\(\Gamma\_p\\), made exactly Hermitian, is diagonalised. Its eigenvectors with eigenvalues above \\(10^{-12}\\) of the largest, scaled by the square roots of their eigenvalues, are the columns of \\(W\_p\\): \\(W\_p W\_p^{\dagger} = \Gamma\_p\\), one column per open channel.
2. **Elimination.** \\(\psi\_p\\) solves \\((E - H - \Sigma)\\, \psi\_p = W\_p\\), whose right-hand side lives on the lead orbitals, which are never eliminated. The separators are eliminated as for the transmission, and each front keeps \\(X = F\_{11}^{-1} F\_{12}\\), with \\(F\_{11}\\) the block of its separator and \\(F\_{12}\\) its coupling to the rest of the front.
3. **Root.** The variables delayed up to the root are eliminated there in turn, and the Schur complement \\(S\\) on the lead orbitals is factorised once and solved for every channel of every lead, \\(S x = W\\).
4. **Back-substitution.** The right-hand side vanishes on every eliminated variable, so each front gives its separator from its boundary, \\(\psi\_{\text{sep}} = -X\\, \psi\_{\text{boundary}}\\), from the root down to the leaves.

The elimination costs what the transmission costs: \\(O(n^3)\\) for an \\(n \times n\\) sample, \\(O(L W^2)\\) for a strip of length \\(L\\) and width \\(W\\). The back-substitution adds one product per front, with as many columns as channels. The memory holds the factors, \\(O(N \log N)\\) for a two-dimensional sample of \\(N\\) orbitals, and the states, \\(N\\) times the number of channels. Independent blocks of orbitals (the two spin blocks of BHZ with spin-conserving disorder) are solved one after the other, their channels side by side.

Every observable is then a quadratic form in the states, evaluated on the entries it needs:

$$ G^{\lt}\_{ba} = i \sum\_p f\_p \sum\_c \psi\_{p,bc}\\, \psi\_{p,ac}^{\ast}. $$

One solve per energy serves every set of occupations: each lead alone, linear response, a bias window.

| Method | Gives |
| --- | --- |
| `ScatteringStates::occupation(f)` | \\(n\_a(E)\\) on every orbital, one occupation per lead in `f` (two-terminal devices: left, then right) |
| `site_densities(states, f, O)` | \\(n^{O}\_i(E)\\) on every site, \\(O = 1\\) for `None` |
| `bond_currents(states, f)` | \\(j\_{i \to j}(E)\\) for every pair of coupled sites, once, from the site of lower index in the region |
| `operator_currents(states, f, O)` | \\(j^{O}\_{i \to j}(E)\\), the same bonds |

The `local` run of the [command line](@/cli.md) uses these, averaged over the energies it is given.

## Accuracy and validation

### The two routes against each other

The test `nested_states` of `caroli-keldysh` compares the scattering states of `NestedTwoTerminal` with `Lesser` (lead self-energies by mode matching) at three or four energies per system, for the occupations \\((f\_L, f\_R) = (1, 0)\\) and \\((0.3, 0.8)\\):

| System | Disorder (uniform on-site, width) | Asserted |
| --- | --- | --- |
| Square lattice, \\(10 \times 7\\) | 1.5 | Every occupied density and every bond current within \\(10^{-10}\\); the bond currents across each cut between slices add up to \\(T(f\_L - f\_R)\\) within \\(10^{-9}\\) |
| BHZ, \\(8 \times 6\\), two spin blocks | 0.6 | The same |
| Graphene, \\(7 \times 5\\) cells | 0.8 | The same |
| Square lattice, \\(9 \times 8\\), field \\(b = 0.15\\) | 1.0 | The same |

The multi-terminal solver, with two leads at the ends of an \\(11 \times 6\\) disordered ribbon, gives the occupations and bond currents of the two-terminal one within \\(10^{-10}\\).

### Conservation laws

| Test | Asserted |
| --- | --- |
| Chain of 7 sites with an impurity of 0.8, three energies and occupations \\((1, 0)\\), \\((0.7, 0.2)\\), \\((0, 1)\\) | Every interface current equals \\(T(f\_L - f\_R)\\) within \\(10^{-12}\\) |
| Chain of 5 sites, impurity of \\(-0.4\\), \\(E = 0.45\\), \\(f\_L = f\_R = 1\\) | \\(n\_a = -\mathrm{Im}\\, G\_{aa}/\pi\\) within \\(10^{-12}\\) (equilibrium) |
| Cross of a \\(9 \times 7\\) square and four arms of 4 sites, disordered (1.5), and in a field (\\(b = 0.2\\), disorder 0.5); each lead filled alone | The current out of arm \\(p\\) is \\(T\_{pq}\\), the current into arm \\(q\\) is \\(\sum\_{r \ne q} T\_{rq}\\), within \\(10^{-9}\\); Kirchhoff's law at every site no lead touches within \\(10^{-9}\\) |
| Disordered BHZ ribbon \\(10 \times 7\\) (0.6) with a Zeeman term \\(0.04\\, s\_z\\), so that \\(T\_{\uparrow} \ne T\_{\downarrow}\\) | The \\(s\_z\\) current through every cut equals \\(T\_{\uparrow} - T\_{\downarrow}\\) within \\(10^{-9}\\); \\(O = 1\\) gives the bond currents and the site densities within \\(10^{-12}\\) |

### The thesis cases ti-lcur-*

The thesis program of local currents computes the Keldysh bond currents and occupied densities of a BHZ ribbon with magnetic impurities. Its three golden cases ([Validation](@/validation.md)) are rebuilt with `Lesser` on the same devices (`caroli_validation::thesis::LocalCurrents`):

- a BHZ ribbon (preset parameters: \\(M = -0.137\\), \\(B = -0.376406\\), \\(D = -0.280933\\), \\(A = 1\\), \\(C = 0\\)) of \\(20 \times 8\\) sites between two lead slices;
- impurities at the positions the thesis program wrote, which caroli's gfortran-compatible random stream draws identically ([Disorder](@/disorder.md)): 51 moments along \\(+z\\) with \\(J\_I = 0.33\\) in the central \\(8 \times 8\\) sites, same-g or opposite-g; or, for the Anderson case, on-site energies \\(0.33\\, n\_z\\) with \\(n\_z\\) uniform in \\([-1, 1]\\) on the 128 sites of the central \\(16 \times 8\\);
- leads shifted by \\(+10^{-3}\\) and \\(-10^{-3}\\), with the potential dropping linearly across the sample; steps at \\(\mu\_{L,R} = E\_F \pm 10^{-3}\\), \\(E\_F = 0.035\\);
- the energies \\(E\_F - 0.0009\\), \\(E\_F\\) and \\(E\_F + 0.0009\\), summed with \\(\Delta e = 0.0009\\);
- lead self-energies by mode matching at \\(E + i\eta\\), \\(\eta = 10^{-5}\\) (`ModesBroadened`), the device at real energy.

The golden files keep the thesis's conventions, which the comparison rebuilds from caroli's lesser blocks:

- the currents are resolved by orbitals: each site holds the element-wise products \\(-2\\,\mathrm{Re}\\,[(t\_x^{\dagger})\_{ab}\\, G^{\lt}\_{ab}]\\) for its bond along \\(x\\), and \\(-2\\,\mathrm{Re}\\,[(t\_y)\_{ab}\\, G^{\lt}\_{ab}]\\) for its bond along \\(y\\), with \\(G^{\lt}\\) the block from the site to its neighbour along \\(x\\), from the next row to the site along \\(y\\);
- the \\(x\\) products of the electrons of the right lead are taken one slice to the left;
- the \\(y\\) bonds run from rows 2 to 3 up to rows \\(N\_y - 1\\) to \\(N\_y\\) (counting from 1): the bond between rows 1 and 2 is missing;
- the currents are summed over the energies and multiplied by \\(\Delta e\\); the densities are \\(\mathrm{Im}\\, G^{\lt}\_{aa}/\pi\\), twice caroli's \\(n\_a\\), one map per energy.

| Case | Impurities | Largest current | Currents, largest difference | Densities, largest difference |
| --- | --- | --- | --- | --- |
| ti-lcur-same-g | 51 | \\(9.2 \cdot 10^{-4}\\) | \\(1.2 \cdot 10^{-17}\\) | \\(1.3 \cdot 10^{-14}\\) |
| ti-lcur-opposite-g | 51 | \\(8.8 \cdot 10^{-4}\\) | \\(1.3 \cdot 10^{-17}\\) | \\(1.4 \cdot 10^{-14}\\) |
| ti-lcur-anderson | 128 | \\(1.0 \cdot 10^{-3}\\) | \\(1.7 \cdot 10^{-17}\\) | \\(1.6 \cdot 10^{-14}\\) |

The test asserts \\(10^{-9}\\) on both; the differences above were measured on 28 November 2026. On the same devices, every interface carries \\(T(f\_L - f\_R)\\) within \\(10^{-8}\\). The 2014 manuscript code (golden case ti-cond-ldos-current: an Anderson-disordered \\(12 \times 8\\) ribbon, leads at \\(E + 10^{-3} i\\), Fermi functions at \\(k\_B T = 5 \cdot 10^{-3}\\)) is reproduced with `Lesser` as well: conductance, local densities of states and orbital-resolved bond currents within \\(1.3 \cdot 10^{-14}\\), \\(2.9 \cdot 10^{-14}\\) and \\(4.3 \cdot 10^{-15}\\) of their largest values.

The element-wise product equals the current \\(2\\,\mathrm{Re}\\,\mathrm{Tr}\\,[H\_{ij} G^{\lt}\_{ji}]\\) on the \\(x\\) bonds, whose hopping block \\(D\\,\Gamma\_0 + B\\,\Gamma\_{55} - (i A/2)\\,\Gamma\_{33}\\) is symmetric. On the \\(y\\) bonds it reverses the sign of the symmetric part \\(D\\,\Gamma\_0 + B\\,\Gamma\_{55}\\) of the hopping. `Lesser::bond_currents` and the scattering states compute the currents themselves. The example `lcur_impact` of `caroli-validation` measures the difference on the runs of the published local-current maps.

## Limits

- Non-interacting, elastic transport: no inelastic scattering, no dephasing, no self-consistent potential. The potential profile under bias is the one the model is given.
- The leads fill only the scattering states; bound states of the device are left out of \\(G^{\lt}\\).
- `Lesser` serves two terminals; its bond currents need the slices of a model. Any number of leads goes through `NestedMultiTerminal`.
- At a subband edge of a lead, its self-energy is the limit from above, computed at \\(E + \delta\\) ([Lead modes](@/lead-modes.md)), and so are the currents.
- The scattering states take \\(N\\) times the number of open channels in memory, on top of the factors of the elimination.
- The energy integral of a finite bias is left to the caller.

## In the code

| Item | Crate | What |
| --- | --- | --- |
| [`Lesser`](/doc/caroli/api/caroli_keldysh/struct.Lesser.html) | `caroli-keldysh` | The blocks \\(G^{\lt}\_{nn}\\), \\(G^{\lt}\_{n,n+1}\\) of a two-terminal device at one energy, per lead, with \\(T\\) and the occupations used |
| [`Lesser::compute`](/doc/caroli/api/caroli_keldysh/struct.Lesser.html#method.compute) | | From a `TwoTerminal`, an energy, a `SelfEnergyMethod` and \\((f\_L, f\_R)\\) |
| [`diag`](/doc/caroli/api/caroli_keldysh/struct.Lesser.html#method.diag), [`next`](/doc/caroli/api/caroli_keldysh/struct.Lesser.html#method.next) | | The blocks of both leads together |
| [`occupation`](/doc/caroli/api/caroli_keldysh/struct.Lesser.html#method.occupation), [`interface_current`](/doc/caroli/api/caroli_keldysh/struct.Lesser.html#method.interface_current), [`bond_currents`](/doc/caroli/api/caroli_keldysh/struct.Lesser.html#method.bond_currents) | | \\(n\_a(E)\\) of a slice, \\(j\_n(E)\\), \\(j\_{i \to j}(E)\\) |
| [`Injected`](/doc/caroli/api/caroli_keldysh/struct.Injected.html) | | The blocks of the electrons of one lead |
| [`fermi`](/doc/caroli/api/caroli_keldysh/fn.fermi.html) | | Fermi–Dirac occupation, a step at \\(T = 0\\) |
| [`NestedTwoTerminal::scattering_states`](/doc/caroli/api/caroli_green/nested/struct.NestedTwoTerminal.html#method.scattering_states) | `caroli-green` | \\(\psi\_L\\), \\(\psi\_R\\) on every orbital of the device |
| [`NestedMultiTerminal::scattering_states`](/doc/caroli/api/caroli_green/nested_multi/struct.NestedMultiTerminal.html#method.scattering_states) | | \\(\psi\_p\\) for every lead |
| [`ScatteringStates`](/doc/caroli/api/caroli_green/nested/struct.ScatteringStates.html) | | The states, one matrix per lead; [`occupation`](/doc/caroli/api/caroli_green/nested/struct.ScatteringStates.html#method.occupation) |
| [`bond_currents`](/doc/caroli/api/caroli_green/nested/struct.NestedTwoTerminal.html#method.bond_currents), [`operator_currents`](/doc/caroli/api/caroli_green/nested/struct.NestedTwoTerminal.html#method.operator_currents), [`site_densities`](/doc/caroli/api/caroli_green/nested/struct.NestedTwoTerminal.html#method.site_densities) | | Observables of the two-terminal solver; the same methods on [`NestedMultiTerminal`](/doc/caroli/api/caroli_green/nested_multi/struct.NestedMultiTerminal.html) |
| [`BondCurrent`](/doc/caroli/api/caroli_green/nested/struct.BondCurrent.html) | | A bond `from`, `to` and its current (also exported by `caroli-keldysh`) |
| [`TwoTerminal::sweeps`](/doc/caroli/api/caroli_green/struct.TwoTerminal.html#method.sweeps), [`Sweeps`](/doc/caroli/api/caroli_green/struct.Sweeps.html) | | The recursive sweeps and the columns \\(G\_{n0}\\), \\(G\_{n,N-1}\\) |
| [`TwoTerminal::with_lead_potentials`](/doc/caroli/api/caroli_green/struct.TwoTerminal.html#method.with_lead_potentials) | | Shifts the leads' bands (bias) |
| [`SelfEnergyMethod`](/doc/caroli/api/caroli_green/enum.SelfEnergyMethod.html) | | How the lead self-energies are computed |

## References

- L. V. Keldysh, *Diagram technique for nonequilibrium processes*, Zh. Eksp. Teor. Fiz. 47, 1515 (1964) [Sov. Phys. JETP 20, 1018 (1965)].
- C. Caroli, R. Combescot, P. Nozières, D. Saint-James, *Direct calculation of the tunneling current*, J. Phys. C: Solid State Phys. 4, 916 (1971).
- M. Büttiker, *Four-terminal phase-coherent conductance*, Phys. Rev. Lett. 57, 1761 (1986).
- Y. Meir, N. S. Wingreen, *Landauer formula for the current through an interacting electron region*, Phys. Rev. Lett. 68, 2512 (1992).
- S. Datta, *Electronic Transport in Mesoscopic Systems*, Cambridge University Press, 1995.
- M. P. Lopez Sancho, J. M. Lopez Sancho, J. Rubio, *Highly convergent schemes for the calculation of bulk and surface Green functions*, J. Phys. F: Met. Phys. 15, 851 (1985).
- A. Demion, *Transport électronique dans le graphène et les isolants topologiques 2D en présence de désordre magnétique*, PhD thesis, Aix-Marseille Université, 2015.
