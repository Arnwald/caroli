//! The input file: TOML tables read with serde. Unknown keys are errors, so that a misspelt
//! option does not pass unnoticed.

use serde::Deserialize;
use std::collections::BTreeMap;

/// A number, or an expression of the parameters (`"J/2"`, `"2*pi/3"`; see
/// [`caroli::model::continuum`] for the syntax).
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum Num {
    /// A plain number.
    Value(f64),
    /// An expression of the parameters, evaluated by [`Params::num`](crate::build::Params::num).
    Expr(String),
}

/// Values of a scanned quantity: one number, a list, or a range.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum Values {
    /// A single value.
    One(Num),
    /// Values in this order.
    List(Vec<Num>),
    /// Evenly spaced values.
    Range(Range),
}

/// `{ from, to, count }` (both ends included) or `{ from, to, step }`.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Range {
    /// First value.
    pub from: Num,
    /// Last value; with `step`, the values stop at it (included when it falls on the grid).
    pub to: Num,
    /// Number of values from `from` to `to` (only `from` for 1); exactly one of `count` and `step`.
    pub count: Option<usize>,
    /// Spacing of the values `from + k·step` (positive).
    pub step: Option<Num>,
}

/// The input file: parameters, clean model, disorder, sample and calculations.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Input {
    /// Title, printed first by `caroli check`.
    pub title: Option<String>,
    /// Named numbers (or expressions of the others) used by every expression of the file.
    #[serde(default)]
    pub parameters: BTreeMap<String, Num>,
    /// The clean model, `[model]`.
    pub model: ModelInput,
    /// Disorder terms, `[[disorder]]` (none by default).
    #[serde(default)]
    pub disorder: Vec<DisorderInput>,
    /// The sample, `[system]`.
    #[serde(default)]
    pub system: SystemInput,
    /// The calculations, `[[run]]` (at least one), numbered from 0 in the order of the file.
    #[serde(default, rename = "run")]
    pub runs: Vec<RunInput>,
}

/// The clean model, `[model]`: exactly one of `preset`, `continuum` and `lattice`, and the terms
/// added to it.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelInput {
    /// `bhz`, `bhz-up`, `bhz-down`, `graphene`, `chain`, `square`, `cubic`, `qwz`.
    pub preset: Option<String>,
    /// A k·p Hamiltonian discretised on a chain, square or cubic lattice of constant `spacing`.
    pub continuum: Option<String>,
    /// A lattice of one's own, with `onsite` and `hopping` entries.
    pub lattice: Option<LatticeInput>,
    /// Lattice constant (continuum, chain, square, cubic) or nearest-neighbour distance
    /// (graphene). Default 1.
    pub spacing: Option<Num>,
    /// BHZ parameters (defaults: the HgTe values of the thesis).
    pub a: Option<Num>,
    /// BHZ `B`, of the mass `M − B k²` (default −0.376406).
    pub b: Option<Num>,
    /// BHZ `C`, a uniform energy shift (default 0).
    pub c: Option<Num>,
    /// BHZ `D`, of the term `C − D k²` common to both orbitals (default −0.280933).
    pub d: Option<Num>,
    /// BHZ mass `M` (default −0.137, the inverted regime `M/B > 0`).
    pub mass: Option<Num>,
    /// BHZ `λ`, a spin-orbit coupling between the spin blocks (default 0).
    pub lambda: Option<Num>,
    /// Hopping energy of the graphene, chain, square and cubic presets (`−t` between neighbours,
    /// default 1).
    pub t: Option<Num>,
    /// Mass of the `qwz` preset (default 1; a Chern insulator for `0 < |m| < 2`).
    pub m: Option<Num>,
    /// Spin degeneracy for the graphene, chain, square and cubic presets (two orbitals per site,
    /// spin fastest).
    #[serde(default)]
    pub spin: bool,
    /// On-site matrices: set for a lattice of one's own, added to a preset.
    #[serde(default)]
    pub onsite: Vec<OnsiteInput>,
    /// Hoppings added to the model.
    #[serde(default, rename = "hopping")]
    pub hoppings: Vec<HoppingInput>,
    /// Uniform magnetic field: phase per unit area (the flux quantum is 2π).
    pub field: Option<Num>,
}

/// A lattice of one's own, `[model.lattice]`: its primitive vectors and sublattices.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LatticeInput {
    /// Primitive vectors (1 to 3, each with 1 to 3 components).
    pub vectors: Vec<Vec<f64>>,
    /// Sublattices, numbered from 0 in this order (the indices of the `onsite` and `hopping` terms).
    pub sublattices: Vec<SublatticeInput>,
}

/// A sublattice of a [`LatticeInput`]: `{ name, position, orbitals }`.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SublatticeInput {
    /// Name (default `s0`, `s1`, ... after its index).
    pub name: Option<String>,
    /// Position in the unit cell (cartesian, missing components 0; default the origin).
    #[serde(default)]
    pub position: Vec<f64>,
    /// Orbitals on each site (default 1).
    #[serde(default = "one")]
    pub orbitals: usize,
}

fn one() -> usize {
    1
}

/// An on-site term, `[[model.onsite]]`.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OnsiteInput {
    /// Index of the sublattice (default 0).
    #[serde(default)]
    pub sublattice: usize,
    /// Matrix expression, square of the sublattice's number of orbitals.
    pub matrix: String,
}

/// A hopping, `[[model.hopping]]`: `⟨(R, from)| H |(R + offset, to)⟩`, the reverse hop added.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HoppingInput {
    /// Sublattice of the site in cell `R` (default 0).
    #[serde(default)]
    pub from: usize,
    /// Sublattice of the site in cell `R + offset` (default 0).
    #[serde(default)]
    pub to: usize,
    /// Cell offset of the `to` site (one integer per lattice direction).
    pub offset: Vec<i64>,
    /// Matrix expression: rows the orbitals of `from`, columns those of `to`.
    pub matrix: String,
}

/// A disorder term, `[[disorder]]`, drawn anew for each configuration on its cells and
/// sublattices.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DisorderInput {
    /// `anderson` or `magnetic`.
    #[serde(rename = "type")]
    pub kind: String,
    /// Anderson: on-site energies uniform in [−W/2, W/2].
    pub strength: Option<Num>,
    /// Magnetic: fraction of the sites carrying a moment, exchange `J` (`J n·S`).
    pub concentration: Option<Num>,
    /// Magnetic: exchange energy `J` of the coupling `J n·S` of a moment `n` (required).
    pub exchange: Option<Num>,
    /// `isotropic`, `polarized` (mean `mz` along z) or `cone` (half-angle `theta0`, degrees).
    pub moments: Option<String>,
    /// Polarized moments: mean `n_z` in [0, 1], `n_z` uniform in `[2 mz − 1, 1]` (default 1).
    pub mz: Option<Num>,
    /// Cone moments: half-angle around z (degrees; required).
    pub theta0: Option<Num>,
    /// Spin matrices `S`: `same-g` or `opposite-g` (BHZ), `pauli` (two orbitals), or three
    /// matrix expressions.
    pub spin: Option<SpinInput>,
    /// Cells where the disorder lies: `[first, end)` per lattice direction (`x`, `y`, `z`).
    pub cells: Option<CellsInput>,
    /// Sublattices that carry it (all by default).
    pub sublattices: Option<Vec<usize>>,
    /// Seed of the first configuration; configuration `c` uses `seed + c`.
    pub seed: Option<u64>,
}

/// The spin matrices `S` of a magnetic disorder: a name, or three matrix expressions.
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum SpinInput {
    /// `pauli` (the Pauli matrices, two orbitals), `same-g` or `opposite-g` (BHZ, `g_E = ±g_H`).
    Name(String),
    /// `[S_x, S_y, S_z]`, square of the number of orbitals of a site.
    Matrices(Vec<String>),
}

/// Cells of a disorder term: `[first, end)` along each lattice direction, numbered from 0 (all the
/// cells of a direction without a range).
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CellsInput {
    /// Cells `[first, end)` along the first lattice direction (all by default).
    pub x: Option<[i64; 2]>,
    /// Cells `[first, end)` along the second lattice direction (all by default).
    pub y: Option<[i64; 2]>,
    /// Cells `[first, end)` along the third lattice direction (all by default).
    pub z: Option<[i64; 2]>,
}

/// The sample, `[system]`: its size, its boundaries and its leads.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SystemInput {
    /// Cells along each lattice direction.
    pub size: Option<Vec<usize>>,
    /// Periodic boundaries in every direction (a torus): spectra, densities of states,
    /// conductivities, time evolution.
    #[serde(default)]
    pub periodic: bool,
    /// Leads on the faces of the sample, `-x`, `+x`, `-y`, `+y`, `-z`, `+z` (default `-x`, `+x`).
    pub leads: Option<Vec<String>>,
}

/// One calculation.
#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "type", rename_all = "kebab-case")]
pub enum RunInput {
    /// `type = "transmission"`: transmissions between the leads.
    Transmission(TransmissionRun),
    /// `type = "local"`: scattering states on every site.
    Local(LocalRun),
    /// `type = "bands"`: bands of the ribbon or of the bulk.
    Bands(BandsRun),
    /// `type = "spectrum"`: eigenvalues of the sample.
    Spectrum(SpectrumRun),
    /// `type = "dos"`: densities of states by the kernel polynomial method.
    Dos(DosRun),
    /// `type = "conductivity"`: Kubo–Bastin conductivities of a periodic sample.
    Conductivity(ConductivityRun),
    /// `type = "scba"`: the self-consistent Born approximation of the disorder.
    Scba(ScbaRun),
    /// `type = "evolution"`: time evolution on a torus under a uniform force.
    Evolution(EvolutionRun),
}

/// Transmissions between the leads, averaged over nothing: one row per configuration.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TransmissionRun {
    /// File name of the table (default `NN-transmission.csv`, `NN` the index of the run).
    pub output: Option<String>,
    /// Energies of the transmissions (the `energy` column).
    pub energies: Values,
    /// Scanned parameters (name → values, each declared in `[parameters]`): every combination.
    #[serde(default)]
    pub scan: BTreeMap<String, Values>,
    /// Number of disorder configurations, the `config` column (default 1).
    pub configurations: Option<usize>,
    /// Labels of the orbitals of a lead site (spin sectors: `[0, 0, 1, 1]` for BHZ): the
    /// transmissions between sectors.
    pub sectors: Option<Vec<usize>>,
}

/// Scattering states: bond currents, densities and local densities of states on every site.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LocalRun {
    /// File name of the table (default `NN-local.csv`, `NN` the index of the run).
    pub output: Option<String>,
    /// Energies of the window (the quantities are averaged over them).
    pub energies: Values,
    /// Scanned parameters (name → values, each declared in `[parameters]`): every combination.
    #[serde(default)]
    pub scan: BTreeMap<String, Values>,
    /// Number of disorder configurations, the `config` column (default 1).
    pub configurations: Option<usize>,
    /// Occupation of each lead (default: the first lead injects, the others are empty).
    pub occupations: Option<Vec<f64>>,
    /// On-site operators (name → matrix expression): their densities and currents.
    #[serde(default)]
    pub operators: BTreeMap<String, String>,
}

/// Bands of the ribbon (the sample's cross-section repeated along the first lead axis), or of
/// the bulk along a path.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BandsRun {
    /// File name of the table (default `NN-bands.csv`, `NN` the index of the run).
    pub output: Option<String>,
    /// Scanned parameters (name → values, each declared in `[parameters]`): every combination.
    #[serde(default)]
    pub scan: BTreeMap<String, Values>,
    /// Bloch phases `k·a` of the ribbon (default 201 values in [−π, π]).
    pub k: Option<Values>,
    /// Bulk bands: corners of a path in Bloch phases (one per lattice direction).
    pub path: Option<Vec<Vec<Num>>>,
    /// Points per segment of the path.
    pub points: Option<usize>,
}

/// Eigenvalues of the finite (or periodic) sample.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpectrumRun {
    /// File name of the table (default `NN-spectrum.csv`, `NN` the index of the run).
    pub output: Option<String>,
    /// Scanned parameters (name → values, each declared in `[parameters]`): every combination.
    #[serde(default)]
    pub scan: BTreeMap<String, Values>,
    /// Number of disorder configurations, the `config` column (default 1).
    pub configurations: Option<usize>,
}

/// Densities of states by the kernel polynomial method.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DosRun {
    /// File name of the table (default `NN-dos.csv`, `NN` the index of the run).
    pub output: Option<String>,
    /// Energies of the densities of states (the `energy` column).
    pub energies: Values,
    /// Scanned parameters (name → values, each declared in `[parameters]`): every combination.
    #[serde(default)]
    pub scan: BTreeMap<String, Values>,
    /// Number of disorder configurations, the `config` column (default 1).
    pub configurations: Option<usize>,
    /// Chebyshev moments, which set the energy resolution (default 512).
    pub moments: Option<usize>,
    /// Random vectors of the stochastic trace (default 10).
    pub vectors: Option<usize>,
    /// Seed of the random vectors, `seed + c` for configuration `c` (default: seed 1 for all).
    pub seed: Option<u64>,
    /// Bounds `[lower, upper]` of the spectrum, tighter than Gershgorin's for a finer resolution:
    /// they must hold every eigenvalue.
    pub bounds: Option<[f64; 2]>,
    /// On-site operators (name → matrix expression): projected densities of states.
    #[serde(default)]
    pub projections: BTreeMap<String, String>,
}

/// Kubo–Bastin conductivities of a periodic sample.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConductivityRun {
    /// File name of the table (default `NN-conductivity.csv`, `NN` the index of the run).
    pub output: Option<String>,
    /// Chemical potentials.
    pub energies: Values,
    /// Scanned parameters (name → values, each declared in `[parameters]`): every combination.
    #[serde(default)]
    pub scan: BTreeMap<String, Values>,
    /// Number of disorder configurations, the `config` column (default 1).
    pub configurations: Option<usize>,
    /// Components, `xx`, `xy`, ... (default `xx`, `xy`).
    pub components: Option<Vec<String>>,
    /// Temperature `k_B T` of the Fermi function (energy units; default 0, a step).
    pub temperature: Option<Num>,
    /// Chebyshev moments (default 256; the cost grows as their square).
    pub moments: Option<usize>,
    /// Random vectors of the stochastic trace (default 10).
    pub vectors: Option<usize>,
    /// Seed of the random vectors, `seed + c` for configuration `c` (default: seed 1 for all).
    pub seed: Option<u64>,
    /// Bounds `[lower, upper]` of the spectrum, tighter than Gershgorin's for a finer resolution:
    /// they must hold every eigenvalue.
    pub bounds: Option<[f64; 2]>,
}

/// The self-consistent Born approximation of the model with its disorder.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScbaRun {
    /// File name of the table (default `NN-scba.csv`, `NN` the index of the run).
    pub output: Option<String>,
    /// Energies, solved in this order, each from the previous solution.
    pub energies: Values,
    /// Scanned parameters (name → values, each declared in `[parameters]`): every combination.
    #[serde(default)]
    pub scan: BTreeMap<String, Values>,
    /// k points per lattice direction (default 64).
    pub k_grid: Option<Vec<usize>>,
    /// Imaginary part of the energy (default 1e-3).
    pub eta: Option<Num>,
}

/// Time evolution on a torus under a uniform force.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvolutionRun {
    /// File name of the table (default `NN-evolution.csv`, `NN` the index of the run).
    pub output: Option<String>,
    /// Scanned parameters (name → values, each declared in `[parameters]`): every combination.
    #[serde(default)]
    pub scan: BTreeMap<String, Values>,
    /// Number of disorder configurations, the `config` column (default 1).
    pub configurations: Option<usize>,
    /// Force on the electrons (an electric field, the charge absorbed): `k → k + F t`.
    pub force: Option<Vec<Num>>,
    /// Time step (in units of `ħ` over the energy unit).
    pub dt: Num,
    /// Number of time steps.
    pub steps: usize,
    /// Observables every `every` steps (default 1).
    pub every: Option<usize>,
    /// Fermi energy of the excited-carrier count (default 0).
    pub fermi: Option<Num>,
    /// The initial state (`fermi-sea`, `band` or `localized`).
    pub initial: InitialInput,
}

/// The initial state of an [`EvolutionRun`], tagged by its `type`.
#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "type", rename_all = "kebab-case")]
pub enum InitialInput {
    /// The Fermi sea below `fermi`, as random-phase superpositions of the occupied states: the
    /// clean bands, or with disorder the ground state of the disordered Hamiltonian (a Chebyshev
    /// projection with `moments` terms, default 1024).
    FermiSea {
        /// Fermi energy (default 0).
        fermi: Option<Num>,
        /// Random-phase vectors of the stochastic trace (default 1).
        vectors: Option<usize>,
        /// Seed of the random phases, `seed + c` for configuration `c` (default 1).
        seed: Option<u64>,
        /// Chebyshev moments of the projection, with disorder only (default 1024).
        moments: Option<usize>,
    },
    /// The clean bands below `fermi` (only those on `orbitals` of the cell if given, e.g. one
    /// spin), as random-phase superpositions, also with disorder (which sets them in motion); the
    /// excited carriers are counted in the same bands.
    Band {
        /// Fermi energy (default 0).
        fermi: Option<Num>,
        /// Random-phase vectors of the stochastic trace (default 1).
        vectors: Option<usize>,
        /// Seed of the random phases, `seed + c` for configuration `c` (default 1).
        seed: Option<u64>,
        /// Orbitals of the unit cell whose bands are filled (default all): whole groups that the
        /// hoppings couple, e.g. `[0, 2]` for one spin of spinful graphene.
        orbitals: Option<Vec<usize>>,
    },
    /// One orbital of one cell, projected on the band states in `window` if given.
    Localized {
        /// Cell `[x, y]` of the orbital, inside the `n × n` torus.
        cell: Vec<usize>,
        /// Orbital of the unit cell, every sublattice counted (default 0).
        orbital: Option<usize>,
        /// Energy window `[lo, hi]` of the clean band states it is projected on (default: none).
        window: Option<[f64; 2]>,
    },
}
