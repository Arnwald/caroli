+++
title = "Green's Functions and the Caroli Formula"
description = "Steady-state transport through an open tight-binding system: the retarded Green's function, the lead self-energies and broadenings, the Landauer and Caroli formulas, multi-terminal Landauer–Büttiker and the lead voltages, how leads are attached, the self-energy methods, independent blocks, and which solver to use for what."

[extra]
nav = "Green's Functions and Caroli"
+++

caroli computes the coherent, non-interacting steady state of an open system: a finite device, which may hold disorder, impurities and a magnetic field, connected to semi-infinite clean leads. At each energy \\(E\\) it gives the transmission \\(T\_{pq}(E)\\) from every lead \\(q\\) into every lead \\(p\\). The conductance (Landauer), the resistances of a multi-terminal device (Landauer–Büttiker) and, with the scattering states, the local densities and currents follow from it. This page sets up the equations that every transport solver of the `caroli-green` crate shares, says how the leads are attached and which solver to use for what.

The next pages give the details: [Lead Modes and Self-Energies](@/lead-modes.md) for the leads, [Recursive Green's Function](@/recursive-green.md) and [Nested Dissection](@/nested-dissection.md) for the two ways of solving the device, [Scattering Matrix and Scattering States](@/scattering.md) for the mode-resolved quantities. [Keldysh](@/keldysh.md) covers the lesser Green's function, the occupations and the currents out of equilibrium.

---

## The open system

The device is a finite region with the tight-binding Hamiltonian \\(H\\), on the orbitals of the region in their order ([Conventions](@/conventions.md#hamiltonians)). Each lead \\(p\\) is a semi-infinite periodic wire. Its cells are numbered \\(j = 1, 2, \dots\\) going away from the device; all have the same cell Hamiltonian \\(H\_p^0\\), and \\(H\_p^1 = \langle j \rvert H \lvert j + 1 \rangle\\) couples a cell to the next one further away. \\(V\_p = \langle D \rvert H \lvert 1 \rangle\\) couples the device to the first cell. The leads are not coupled to each other.

| Symbol | Meaning |
| --- | --- |
| \\(H\\) | Device Hamiltonian, \\(n \times n\\) |
| \\(H\_p^0,\\ H\_p^1\\) | Cell Hamiltonian of lead \\(p\\), and its hopping to the next cell away from the device |
| \\(V\_p\\) | Coupling of the device orbitals to the first cell of lead \\(p\\) |
| \\(g\_p\\) | Surface Green's function of lead \\(p\\): the block of its Green's function on its first cell |
| \\(\Sigma\_p,\\ \Gamma\_p\\) | Self-energy and broadening of lead \\(p\\), on the device orbitals it couples to |
| \\(G\\) | Retarded Green's function of the device with all its leads |
| \\(G\_{pq}\\) | Block of \\(G\\) between the orbitals coupled to lead \\(p\\) (rows) and to lead \\(q\\) (columns) |
| \\(N\_p\\) | Number of propagating channels of lead \\(p\\) at the energy \\(E\\) |
| \\(W\_p\\) | A square root of the broadening, \\(W\_p W\_p^{\dagger} = \Gamma\_p\\), one column per channel |
| \\(T\_{pq}\\) | Transmission from lead \\(q\\) into lead \\(p\\), dimensionless, spin included |

Energies are in the model's unit, with \\(\hbar = e = 1\\) ([Units](@/conventions.md#units)).

## The retarded Green's function and the lead self-energies

The Hamiltonian of the whole system has the block structure

$$ \mathcal H = \begin{pmatrix} H & V\_1 & V\_2 & \cdots \\\\ V\_1^{\dagger} & \mathcal H\_1 & 0 & \cdots \\\\ V\_2^{\dagger} & 0 & \mathcal H\_2 & \cdots \\\\ \vdots & \vdots & \vdots & \ddots \end{pmatrix}, \qquad \mathcal H\_p = \begin{pmatrix} H\_p^0 & H\_p^1 & 0 & \cdots \\\\ H\_p^{1\dagger} & H\_p^0 & H\_p^1 & \cdots \\\\ 0 & H\_p^{1\dagger} & H\_p^0 & \cdots \\\\ \vdots & \vdots & \vdots & \ddots \end{pmatrix}, $$

infinite because of the leads. Its retarded Green's function is \\((z - \mathcal H)^{-1}\\) at \\(z = E + i\eta\\), \\(\eta \to 0^{+}\\). The column of the device in \\((z - \mathcal H)\\,\mathcal G = 1\\) reads

$$ (z - H)\\, G - \sum\_p V\_p\\, \mathcal G\_{pD} = 1, \qquad (z - \mathcal H\_p)\\, \mathcal G\_{pD} - V\_p^{\dagger}\\, G = 0. $$

The second equation gives \\(\mathcal G\_{pD} = (z - \mathcal H\_p)^{-1} V\_p^{\dagger} G\\). Since \\(V\_p\\) reaches only the first cell of the lead, only the first-cell block of \\((z - \mathcal H\_p)^{-1}\\) remains, the surface Green's function \\(g\_p\\), and

$$ G = \Big(z - H - \sum\_p \Sigma\_p\Big)^{-1}, \qquad \Sigma\_p = V\_p\\, g\_p\\, V\_p^{\dagger}. $$

The leads are eliminated exactly: the self-energy \\(\Sigma\_p\\) is a dense matrix on the device orbitals that lead \\(p\\) touches, energy-dependent and not Hermitian. The limit \\(\eta \to 0^{+}\\) is taken inside \\(g\_p\\) by keeping the modes of the lead that leave the device or decay away from it ([Lead Modes and Self-Energies](@/lead-modes.md)), so the device itself is solved at the real energy, with \\(\eta = 0\\).

The broadening of lead \\(p\\) is

$$ \Gamma\_p = i\\,(\Sigma\_p - \Sigma\_p^{\dagger}) = V\_p\\, a\_p\\, V\_p^{\dagger}, \qquad a\_p = i\\,(g\_p - g\_p^{\dagger}), $$

Hermitian and positive semi-definite, of rank \\(N\_p\\) at most: \\(a\_p\\) is the spectral function of the lead surface, nonzero only through its propagating modes. It is the rate at which electrons leave the device into the lead: under the effective Hamiltonian \\(H + \Sigma\\), a device state loses its norm as \\(\partial\_t\\, \psi^{\dagger}\psi = i\\, \psi^{\dagger} (\Sigma^{\dagger} - \Sigma)\\, \psi = -\sum\_p \psi^{\dagger} \Gamma\_p\\, \psi\\). The spectral function of the device is \\(A = i\\,(G - G^{\dagger}) = G\\, \Gamma\\, G^{\dagger}\\) with \\(\Gamma = \sum\_p \Gamma\_p\\), away from the bound states of the device, which no lead reaches.

## Two ways to attach a lead

The constructors build \\(H\\) from a model on a region, and the leads from a clean `lead` model: the device's model may carry disorder, impurities or potentials, while the lead model must be the same from cell to cell along each lead. Both kinds of constructor check that the lead Hamiltonian is the same from one cell to the next, in the gauge of the lead, and that the device and the leads carry the same uniform field. In a field each lead is expressed in the Landau gauge invariant along it, whatever its direction ([Magnetic Field](@/magnetic-field.md)).

### Two leads along an axis

`TwoTerminal::from_model` and `NestedTwoTerminal::from_model` cut the region into slices along a primitive vector, one slice per cell coordinate along it. The left lead continues slice 0 towards \\(-\infty\\), the right lead continues the last slice \\(N - 1\\) towards \\(+\infty\\): their cells are copies of the end slices in the lead model, with \\(h\_{00}\\) the Hamiltonian of the slice and \\(h\_{01} = \langle n \rvert H \lvert n + 1 \rangle\\) the coupling to the next copy along the axis ([Leads](@/conventions.md#leads)). A lead hopping that skips a cell along the axis is refused.

Leads and device share the cross-section, and the coupling between the last lead cell and the end slice is the lead's own \\(h\_{01}\\). The self-energies sit on the end slices:

$$ \Sigma\_L = h\_{01}^{\dagger}\\, g\_L\\, h\_{01} \quad \text{on slice } 0, \qquad \Sigma\_R = h\_{01}\\, g\_R\\, h\_{01}^{\dagger} \quad \text{on slice } N - 1, $$

where \\(g\_L\\) and \\(g\_R\\) are the surface Green's functions of the semi-infinite leads that end at cells \\(-1\\) and \\(N\\). Mode matching gives \\(\Sigma\_L\\) and \\(\Sigma\_R\\) directly, without forming \\(g\\) ([The self-energies](@/lead-modes.md#the-self-energies)). `TwoTerminal::with_lead_potentials` adds a constant potential to each lead, which shifts its bands: the bias of a non-equilibrium calculation.

### Leads anywhere: interfaces

`MultiTerminal::from_model` and `NestedMultiTerminal::from_model` take one `Interface` per lead: the device sites where the lead attaches (`slice`) and the lattice step that points away from the device (`outward`). The first lead cell is the slice translated by one step, and it must lie outside the device; the following cells continue outward. The lead's \\(h\_{00}\\) is the Hamiltonian of the slice, and its \\(h\_{01}\\) the coupling from a cell to the next one outward; no hopping of the lead may reach further.

The coupling \\(V\_p\\) is the lead model's hopping between the whole device and the first lead cell. A lead therefore couples to every device orbital that its first cell reaches, including orbitals outside the interface slice (slanted bonds, other sublattices). The self-energy is \\(\Sigma\_p = V\_p\\, g\_p\\, V\_p^{\dagger}\\) on these orbitals, with the surface Green's function of the first cell \\(g\_p = (E - h\_{00} - \Sigma\_{\mathrm{rest}})^{-1}\\), where \\(\Sigma\_{\mathrm{rest}}\\) is the self-energy of the cells beyond it ([Surface Green's function](@/lead-modes.md#surface-green-s-function)). A lead may attach to any face, at any place, and a cross, a Hall bar or a ring with its leads is described this way. The test `narrow_lead_on_graphene` moves one lead cell of a narrow graphene lead into the device, which changes the sites the lead touches but not the physics: the transmission changes by less than \\(10^{-9}\\).

## The Caroli formula

The electrons that lead \\(q\\) injects at the energy \\(E\\) occupy the scattering states \\(\psi\_q = G\\, W\_q\\), one column per channel, with \\(W\_q W\_q^{\dagger} = \Gamma\_q\\) ([Scattering states](@/scattering.md#scattering-states)). By the decay rate above, the particle current that a device state \\(\psi\\) sends into lead \\(p\\) is \\(\psi^{\dagger} \Gamma\_p\\, \psi\\). Summed over the channels of lead \\(q\\), the current from \\(q\\) into \\(p\\) per unit energy, in units of \\(e/h\\), is

$$ T\_{pq}(E) = \mathrm{Tr}\\,\big[W\_q^{\dagger} G^{\dagger}\\, \Gamma\_p\\, G\\, W\_q\big] = \mathrm{Tr}\\,\big[\Gamma\_p\\, G\_{pq}\\, \Gamma\_q\\, G\_{pq}^{\dagger}\big]. $$

For two leads it is the Caroli formula,

$$ T(E) = \mathrm{Tr}\\,\big[\Gamma\_L\\, G\_{1N}\\, \Gamma\_R\\, G\_{1N}^{\dagger}\big], $$

with \\(G\_{1N}\\) the block of \\(G\\) between the first and the last slice (slices \\(0\\) and \\(N - 1\\) of the code). Caroli, Combescot, Nozières and Saint-James obtained it for a tunnel junction (1971); Fisher and Lee related the Green's function to the scattering matrix (1981), and Meir and Wingreen derived the current from the Keldysh formalism (1992). Only the blocks of \\(G\\) between the orbitals the leads touch enter, and they are what the solvers compute.

Its properties, which the tests check:

- \\(T\_{pq} \geq 0\\), and for \\(p \neq q\\) it is the sum of \\(\lvert S\_{pq} \rvert^2\\) over the propagating modes ([Scattering Matrix and Scattering States](@/scattering.md)), so that \\(T\_{pq} \leq \min(N\_p, N\_q)\\).
- A clean wire between identical leads transmits each open channel fully: \\(T = N\\). A clean BHZ ribbon gives exact integers (to \\(10^{-8}\\) in `clean_ribbon_conductance`), and \\(T = 2\\) in its gap, the two helical edge channels.
- Without a magnetic field \\(T\_{pq} = T\_{qp}\\); in a field, Onsager and Büttiker's reciprocity \\(T\_{pq}(B) = T\_{qp}(-B)\\) holds (to \\(10^{-9}\\) in `hall_cross_onsager`, a disordered cross).
- The transmission is the sum of the transmission eigenvalues, the squared singular values of \\(W\_L^{\dagger} G\_{1N} W\_R\\) ([Transmission eigenvalues](@/scattering.md#transmission-eigenvalues-and-shot-noise)).

### How the trace is computed

`broadening` forms \\(\Gamma\_{ij} = i\\,(\Sigma\_{ij} - \overline{\Sigma\_{ji}})\\) entry by entry, Hermitian by construction. The trace takes two matrix products instead of three: with \\(A = \Gamma\_p\\, G\\) and \\(B = G\\, \Gamma\_q\\),

$$ \mathrm{Tr}\\,\big[\Gamma\_p\\, G\\, \Gamma\_q\\, G^{\dagger}\big] = \sum\_{ij} A\_{ij}\\, \overline{B\_{ij}}, $$

since \\((\Gamma\_q G^{\dagger})\_{ji} = \overline{(G\\, \Gamma\_q)\_{ij}}\\) for a Hermitian \\(\Gamma\_q\\). The sum is real up to rounding, and its real part is kept. The products go through `caroli-dense` ([Dense Kernels](@/dense-kernels.md)), Accelerate's BLAS on macOS.

### The diagonal is not a reflection

\\(T\_{pp} = \mathrm{Tr}\\,[\Gamma\_p\\, G\_{pp}\\, \Gamma\_p\\, G\_{pp}^{\dagger}]\\), the diagonal of `transmissions`, is not the probability of reflection into lead \\(p\\). Up to unitary changes of the channel bases, the reflection block of the scattering matrix is \\(S\_{pp} = -1 + i\\, W\_p^{\dagger} G\_{pp} W\_p\\) (Fisher and Lee). With the identity \\(i\\,(G - G^{\dagger}) = G\\, \Gamma\\, G^{\dagger}\\), the reflection is

$$ R\_p = \sum \lvert S\_{pp} \rvert^2 = N\_p - \sum\_{q \neq p} T\_{pq}. $$

In the disordered four-terminal cross of the scattering-matrix test, lead 0 has three channels at \\(E = -2.7\\): \\(R\_0 = 0.52\\), while \\(T\_{00} = 3.11\\).

## Current and conductance

Each lead \\(p\\) is a reservoir with occupation \\(f\_p(E)\\). The current that flows from lead \\(p\\) into the device is

$$ I\_p = \frac{e}{h} \int dE \sum\_{q \neq p} \big[\\, T\_{qp}(E)\\, f\_p(E) - T\_{pq}(E)\\, f\_q(E) \\,\big], $$

and for two leads it is the Landauer formula, \\(I = (e/h) \int dE\\; T(E)\\, [f\_L(E) - f\_R(E)]\\). In linear response at the Fermi energy \\(E\_F\\), the conductance (written \\(\mathcal G\\) here, to keep \\(G\\) for the Green's function) is

$$ \mathcal G = \frac{e^2}{h} \int dE\\; T(E) \left( -\frac{\partial f}{\partial E} \right) \\;\longrightarrow\\; \frac{e^2}{h}\\, T(E\_F) \quad \text{at zero temperature}. $$

The transmission is summed over every channel of the leads, spin included: a spinful channel counts twice, once per spin. A model without spin in its orbitals describes one spin species, and the conductance of spin-degenerate electrons is then \\(2 (e^2/h)\\, T\\). Densities, bond currents and occupations out of equilibrium are on the [Keldysh](@/keldysh.md) page.

## Several leads: Landauer–Büttiker

In linear response, with \\(V\_q\\) the voltage of lead \\(q\\) (its electrochemical potential over \\(e\\)) and the transmissions at \\(E\_F\\), the current into the device from lead \\(p\\) is

$$ I\_p = \frac{e^2}{h} \sum\_{q \neq p} \big( T\_{qp}\\, V\_p - T\_{pq}\\, V\_q \big). $$

The scattering matrix is unitary, which gives the sum rules

$$ \sum\_{q \neq p} T\_{qp} = \sum\_{q \neq p} T\_{pq} = N\_p - R\_p. $$

So the currents add up to zero (current conservation), and a uniform shift of all the voltages changes no current: only voltage differences matter, and one lead is grounded. The scattering-matrix tests check the unitarity these sums rest on to \\(10^{-9}\\).

`lead_voltages(t, currents, ground)` solves these equations for the voltages. `t[p][q]` is \\(T\_{pq}\\), `currents[p]` the current that flows into the device from lead \\(p\\) (they must add up to zero, to \\(10^{-12}\\) of their size), and lead `ground` is at zero. It drops the row and the column of the ground from the conductance matrix \\(\mathcal G\_{pp} = \sum\_{r \neq p} T\_{rp}\\), \\(\mathcal G\_{pq} = -T\_{pq}\\), and solves the rest by LU. Currents are in units of \\((e^2/h) \times\\) voltage, so a unit current from a source to a drain gives the voltages as resistances in units of \\(h/e^2\\):

| Resistance | From a unit current from lead \\(s\\) to lead \\(d\\) |
| --- | --- |
| Two-terminal | \\(V\_s - V\_d\\) |
| Four-terminal, probes \\(k\\) and \\(l\\) | \\(V\_k - V\_l\\), the probes carrying no current |
| Hall, \\(R\_{xy}\\) | \\(V\_k - V\_l\\) with the probes on opposite edges, across the current |
| Longitudinal, \\(R\_{xx}\\) | \\(V\_k - V\_l\\) with the probes on the same edge, along the current |

In the Hall bar of the tutorials (`hall_bar`: a cross 40 sites wide with arms of 10, a field \\(b = 0.1\\), a current from the left lead to the grounded right one, the bottom and top leads as voltage probes), the Hall resistance is \\(\pm 1/\nu\\) and the two-terminal resistance \\(1/\nu\\) on the plateaus \\(\nu = 1\\) and \\(2\\) (\\(E = -3.8\\) and \\(-3.6\\)), to \\(10^{-6}\\). In the quantum Hall regime of a disordered cross, each lead sends \\(\nu\\) channels into the next lead around the cross and less than \\(10^{-6}\\) elsewhere (`hall_cross_chirality`).

## Self-energy methods

`SelfEnergyMethod` chooses how the leads are solved, in the solvers that take it:

| Method | Leads | Device | Use |
| --- | --- | --- | --- |
| `Modes` | Mode matching at the real energy, exact | Real energy | The default, and the only method of the nested solvers |
| `ModesBroadened { eta }` | Mode matching at \\(E + i\eta\\) | Real energy | Reproduces the thesis codes, whose leads were solved by a generalised Schur decomposition at \\(E + i\eta\\) ([The thesis formula](@/recursive-green.md#the-thesis-formula)) |
| `Decimation { eta }` | Lopez Sancho–Rubio decimation at \\(E + i\eta\\) | \\(E + i\eta\\) | An independent cross-check; it needs \\(\eta\\) and loses its accuracy near the eigenvalues of the lead cell ([Decimation](@/lead-modes.md#decimation)) |

`TwoTerminal` (`transmission_with`, `transmissions`, `solve`, `sweeps`, `self_energies`), `MultiTerminal::solve` and `AttachedLead` take a method. `NestedTwoTerminal` and `NestedMultiTerminal` always use exact mode matching.

A failure is reported as a `GreenError`. `Singular(E)` means that a lead self-energy is undefined at \\(E\\) even after the small shifts tried at subband edges and at bound states of the lead surface ([Subband edges and surface bound states](@/lead-modes.md#subband-edges-and-surface-bound-states)), or, in the nested solvers, that the device matrix itself is singular. `ModeCount` means that the modes did not split evenly into right- and left-going ones, and `NoConvergence` that decimation did not converge in 200 steps.

## Which solver for what

| Solver | Leads | Cost per energy | Gives | Use it for |
| --- | --- | --- | --- | --- |
| [`NestedTwoTerminal`](@/nested-dissection.md) | Two, along an axis | \\(O(n^3)\\) for an \\(n \times n\\) sample, \\(O(L W^2)\\) for a strip | \\(T\\), transmission eigenvalues, Fano factor, \\(S\\), scattering states, densities and currents | Two-terminal transport in general; disorder averages (reused self-energies); single precision for previews |
| [`NestedMultiTerminal`](@/nested-dissection.md) | Any number, anywhere | The elimination plus one dense inverse on the lead orbitals | Every \\(T\_{pq}\\), sector transmissions, \\(S\\), scattering states, densities and currents | Crosses, Hall bars, rings, normal–superconductor junctions |
| [`TwoTerminal`](@/recursive-green.md) | Two, along an axis | \\(O(L W^3)\\) | \\(T\\), \\(G\_{1N}\\), the blocks \\(G\_{nn}\\), \\(G\_{n0}\\), \\(G\_{n,N-1}\\) of every slice | Slice-by-slice quantities (the recursive lesser Green's function of [Keldysh](@/keldysh.md)), the choice of `SelfEnergyMethod`, the thesis formula, a reference |
| `MultiTerminal` | Any number, anywhere | \\(O(n^3)\\) in the device orbitals | The whole \\(G\\) of the device | Small devices (a few thousand orbitals), the reference of the multi-terminal tests |

Here \\(L\\) is the number of slices and \\(W\\) the number of orbitals of a slice; an \\(n \times n\\) sample has \\(L = n\\) and \\(W = n\\) times the orbitals per site. On the benchmark problems (one thread, Mac mini M4 Pro, 12 October 2026), a disordered square sample of \\(W = 256\\) takes 0.071 s per energy by nested dissection and 0.73 s by the recursive Green's function; Kwant takes 1.07 s ([Benchmarks](@/nested-dissection.md#benchmarks)).

The solvers agree with each other. Nested dissection matches the recursive Green's function to \\(10^{-9} (1 + T)\\) in the tests (square, BHZ, graphene, constrictions, long strips, cubic samples, fields), and `NestedMultiTerminal` matches `MultiTerminal` to \\(10^{-9} (1 + T)\\) on crosses of square and BHZ lattices and on graphene with a narrow lead. Measured on the square and BHZ samples of these tests, the differences are \\(1.2 \cdot 10^{-14}\\) and \\(2.0 \cdot 10^{-14}\\) (28 November 2026, on Linux with faer's kernels). `TwoTerminal::transmissions` and `NestedTwoTerminal::transmissions` run their energies in parallel; within one energy, nested dissection also runs its independent blocks and the branches of its tree in parallel.

## Independent blocks

When no matrix of the device or of the leads couples two sets of orbitals, the problem splits into independent blocks, and the transmission is the sum of the blocks' transmissions. The two spin blocks of BHZ under spin-conserving disorder are the usual case. Each block is solved alone, which saves arithmetic: a dense step on \\(W\\) orbitals costs \\(W^3\\), on \\(b\\) blocks of \\(W/b\\) orbitals \\(W^3/b^2\\).

- `TwoTerminal::blocks` finds them by union–find over the nonzero entries of every slice, coupling and lead matrix (one set when the slices differ in size). `restricted` builds the system of one block, `transmission_by_blocks` sums their transmissions, and `transmissions` always solves by blocks. `transmission` solves the whole cross-section.
- `NestedTwoTerminal` and `NestedMultiTerminal` find the blocks from the sparse Hamiltonian and the lead matrices when they are built (`block_count`), and always solve them separately, on the same geometric tree. A two-terminal block that does not reach both lead slices carries no current and is dropped; a multi-terminal block keeps the part of each lead it reaches.

In the test `blocks_of_bhz_with_spin_conserving_disorder`, a disordered BHZ ribbon five sites wide (20 orbitals per slice) splits into two blocks of 10, whose transmissions add up to that of the whole system to \\(10^{-10}\\).

## Reusing the lead self-energies

The leads enter the device problem only through \\(\Sigma\_p\\), on the orbitals they touch. Nested dissection eliminates the inside of the device without them and adds them at the very end ([The root](@/nested-dissection.md#the-root)). The self-energies of one energy therefore serve every system with the same leads, such as all the disorder configurations of an average:

- `NestedTwoTerminal::self_energies(E)` computes them once, block by block, in a `LeadSelfEnergies`;
- `transmission_with(&sigma)` solves a system with them. It checks that the system has the same leads and the same lead orbitals in each block, and panics otherwise.

In `reused_self_energies` (BHZ, two disorder strengths), the transmission with the reused self-energies equals the system's own to \\(10^{-12}\\). For BHZ at \\(W = 128\\) the leads take 85 % of the time per energy, so a disorder average runs about 6 times faster (measured on an M5, [ARCHITECTURE.md](https://github.com/Arnwald/caroli/blob/main/ARCHITECTURE.md)). The `caroli` command does this for the disorder configurations of its two-terminal transmission runs ([Command Line](@/cli.md)).

## In the code

Crate `caroli-green`:

| Item | What |
| --- | --- |
| [`TwoTerminal`](/doc/caroli/api/caroli_green/struct.TwoTerminal.html), [`Lead`](/doc/caroli/api/caroli_green/struct.Lead.html) | Slices and couplings between two leads; [`from_model`](/doc/caroli/api/caroli_green/struct.TwoTerminal.html#method.from_model), [`transmission`](/doc/caroli/api/caroli_green/struct.TwoTerminal.html#method.transmission), [`transmissions`](/doc/caroli/api/caroli_green/struct.TwoTerminal.html#method.transmissions), [`with_lead_potentials`](/doc/caroli/api/caroli_green/struct.TwoTerminal.html#method.with_lead_potentials) |
| [`blocks`](/doc/caroli/api/caroli_green/struct.TwoTerminal.html#method.blocks), [`restricted`](/doc/caroli/api/caroli_green/struct.TwoTerminal.html#method.restricted), [`transmission_by_blocks`](/doc/caroli/api/caroli_green/struct.TwoTerminal.html#method.transmission_by_blocks) | Independent blocks of the recursive solver |
| [`NestedTwoTerminal`](/doc/caroli/api/caroli_green/nested/struct.NestedTwoTerminal.html) | Two terminals by nested dissection; [`self_energies`](/doc/caroli/api/caroli_green/nested/struct.NestedTwoTerminal.html#method.self_energies), [`transmission_with`](/doc/caroli/api/caroli_green/nested/struct.NestedTwoTerminal.html#method.transmission_with), [`LeadSelfEnergies`](/doc/caroli/api/caroli_green/nested/struct.LeadSelfEnergies.html) |
| [`MultiTerminal`](/doc/caroli/api/caroli_green/multi/struct.MultiTerminal.html), [`Interface`](/doc/caroli/api/caroli_green/multi/struct.Interface.html), [`AttachedLead`](/doc/caroli/api/caroli_green/multi/struct.AttachedLead.html), [`MultiSolution`](/doc/caroli/api/caroli_green/multi/struct.MultiSolution.html) | Leads anywhere, dense solve; `MultiSolution::transmission` gives \\(T\_{pq}\\) |
| [`NestedMultiTerminal`](/doc/caroli/api/caroli_green/nested_multi/struct.NestedMultiTerminal.html) | Leads anywhere by nested dissection; [`transmissions`](/doc/caroli/api/caroli_green/nested_multi/struct.NestedMultiTerminal.html#method.transmissions) gives every \\(T\_{pq}\\) |
| [`lead_voltages`](/doc/caroli/api/caroli_green/multi/fn.lead_voltages.html) | Landauer–Büttiker voltages for given currents |
| [`SelfEnergyMethod`](/doc/caroli/api/caroli_green/enum.SelfEnergyMethod.html), [`GreenError`](/doc/caroli/api/caroli_green/enum.GreenError.html) | How the leads are solved; what can fail |
| [`broadening`](/doc/caroli/api/caroli_green/fn.broadening.html), [`trace`](/doc/caroli/api/caroli_green/fn.trace.html) | \\(\Gamma = i\\,(\Sigma - \Sigma^{\dagger})\\); the trace of a matrix |

The prelude of the facade crate [`caroli`](/doc/caroli/api/caroli/index.html) re-exports the solvers, `Interface`, `Lead`, `LeadSelfEnergies`, `SelfEnergyMethod` and `lead_voltages`.

## References

- R. Landauer, *Spatial variation of currents and fields due to localized scatterers in metallic conduction*, IBM J. Res. Dev. 1, 223 (1957).
- C. Caroli, R. Combescot, P. Nozières, D. Saint-James, *Direct calculation of the tunneling current*, J. Phys. C: Solid State Phys. 4, 916 (1971).
- D. S. Fisher, P. A. Lee, *Relation between conductivity and transmission matrix*, Phys. Rev. B 23, 6851 (1981).
- M. Büttiker, *Four-terminal phase-coherent conductance*, Phys. Rev. Lett. 57, 1761 (1986).
- M. Büttiker, *Symmetry of electrical conduction*, IBM J. Res. Dev. 32, 317 (1988).
- Y. Meir, N. S. Wingreen, *Landauer formula for the current through an interacting electron region*, Phys. Rev. Lett. 68, 2512 (1992).
- S. Datta, *Electronic Transport in Mesoscopic Systems*, Cambridge University Press (1995).
- C. W. Groth, M. Wimmer, A. R. Akhmerov, X. Waintal, *Kwant: a software package for quantum transport*, New J. Phys. 16, 063065 (2014).
