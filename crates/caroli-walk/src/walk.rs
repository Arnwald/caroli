//! The walk operator `U = V(J) M C` and its application on the CPU, in f64 or f32.

use crate::graph::Graph;
use caroli_model::{CMat, SparseMatrix, c64};
use num_complex::Complex;
use num_traits::Float;
use rayon::prelude::*;

/// Spin configurations per parallel task.
#[cfg(not(test))]
const CHUNK: usize = 1 << 14;
/// Small pieces in the tests, so that their small walks go through every way of cutting the rows
/// (several pieces per row, edge spins above the piece).
#[cfg(test)]
const CHUNK: usize = 1 << 2;

/// The real type of a state on the CPU: `f64`, or `f32` for half the memory traffic and twice
/// the SIMD width, at about 10⁻⁷ of relative error per step (see [`crate::gpu`] for checked
/// runs in reduced precision).
pub trait Real: Float + Send + Sync + std::fmt::Debug + 'static {
    /// `x` in this type: rounded to `f32`, unchanged for `f64`.
    fn of(x: f64) -> Self;
    /// The value in `f64` (exact).
    fn wide(self) -> f64;
}

impl Real for f64 {
    fn of(x: f64) -> Self {
        x
    }
    fn wide(self) -> f64 {
        self
    }
}

impl Real for f32 {
    fn of(x: f64) -> Self {
        x as f32
    }
    fn wide(self) -> f64 {
        self as f64
    }
}

fn narrow<T: Real>(z: c64) -> Complex<T> {
    Complex::new(T::of(z.re), T::of(z.im))
}

/// A state converted to f32.
pub fn to_single(psi: &[c64]) -> Vec<Complex<f32>> {
    psi.par_iter().map(|&z| narrow(z)).collect()
}

/// A state converted to f64.
pub fn to_double(psi: &[Complex<f32>]) -> Vec<c64> {
    psi.par_iter().map(|z| c64::new(z.re as f64, z.im as f64)).collect()
}

/// The rows of every node of `graph`, in order: `(x, ψ[offsets[x] L .. offsets[x + 1] L])` for
/// rows of `l` configurations. The half-edges of a node are consecutive
/// ([`Graph::half_edges_of`]), so each node owns one block of the state.
fn node_blocks<'a, T>(
    graph: &'a Graph,
    l: usize,
    psi: &'a mut [Complex<T>],
) -> impl Iterator<Item = (usize, &'a mut [Complex<T>])> {
    let mut rest = psi;
    (0..graph.nodes()).map(move |x| {
        let (block, tail) = std::mem::take(&mut rest).split_at_mut(graph.degree(x) * l);
        rest = tail;
        (x, block)
    })
}

/// Rows `i` and `j` (`i ≠ j`) of `l` entries of the state, borrowed together.
fn two_rows<T>(psi: &mut [T], l: usize, i: usize, j: usize) -> (&mut [T], &mut [T]) {
    debug_assert_ne!(i, j, "two distinct rows");
    if i < j {
        let (low, high) = psi.split_at_mut(j * l);
        (&mut low[i * l..(i + 1) * l], &mut high[..l])
    } else {
        let (low, high) = psi.split_at_mut(i * l);
        (&mut high[..l], &mut low[j * l..(j + 1) * l])
    }
}

/// Runs `f` on the successive pieces of `size` entries of `row`, in parallel or on the calling
/// thread.
fn each_piece<T: Send>(row: &mut [T], size: usize, parallel: bool, f: impl Fn(&mut [T]) + Sync + Send) {
    if parallel {
        row.par_chunks_mut(size).for_each(f);
    } else {
        row.chunks_mut(size).for_each(f);
    }
}

/// Runs `f` on the matching pieces of `size` entries of `a` and `b`, in parallel or on the
/// calling thread.
fn each_pair<T: Send>(
    a: &mut [T],
    b: &mut [T],
    size: usize,
    parallel: bool,
    f: impl Fn(&mut [T], &mut [T]) + Sync + Send,
) {
    if parallel {
        a.par_chunks_mut(size).zip(b.par_chunks_mut(size)).for_each(|(a, b)| f(a, b));
    } else {
        a.chunks_mut(size).zip(b.chunks_mut(size)).for_each(|(a, b)| f(a, b));
    }
}

/// `(p, α, β)` of the edge update, in the precision of the state.
type Exchange<T> = (Complex<T>, Complex<T>, Complex<T>);

/// The edge update on runs of quadruples: `a0, a1` (half-edge `a`, edge spin up and down),
/// `b0, b1` (half-edge `b`); `(p, α, β)` from [`SpinWalk::exchange`]. With `ACC`, returns the
/// probabilities `Σ |a'|²`, `Σ |b'|²` of the updated entries.
#[inline]
fn exchange_run<T: Real, const ACC: bool>(
    a0: &mut [Complex<T>],
    a1: &mut [Complex<T>],
    b0: &mut [Complex<T>],
    b1: &mut [Complex<T>],
    (p, alpha, beta): Exchange<T>,
) -> (f64, f64) {
    let (mut sa, mut sb) = (T::zero(), T::zero());
    for (((x0, x1), y0), y1) in a0.iter_mut().zip(a1.iter_mut()).zip(b0.iter_mut()).zip(b1.iter_mut()) {
        let (u0, u1, v0, v1) = (*x0, *x1, *y0, *y1);
        *x0 = p * v0;
        *x1 = alpha * v1 + beta * u0;
        *y0 = beta * v1 + alpha * u0;
        *y1 = p * u1;
        if ACC {
            sa = sa + x0.norm_sqr() + x1.norm_sqr();
            sb = sb + y0.norm_sqr() + y1.norm_sqr();
        }
    }
    (sa.wide(), sb.wide())
}

/// The edge update for a low spin bit `B`: the rows `a`, `b` in blocks of `2B` configurations,
/// the first `B` with the spin up.
#[inline]
fn edge_blocks<T: Real, const B: usize, const ACC: bool>(
    a: &mut [Complex<T>],
    b: &mut [Complex<T>],
    (p, alpha, beta): Exchange<T>,
) -> (f64, f64) {
    let (mut sa, mut sb) = (T::zero(), T::zero());
    for (a, b) in a.chunks_exact_mut(2 * B).zip(b.chunks_exact_mut(2 * B)) {
        for i in 0..B {
            let (u0, u1, v0, v1) = (a[i], a[i + B], b[i], b[i + B]);
            a[i] = p * v0;
            a[i + B] = alpha * v1 + beta * u0;
            b[i] = beta * v1 + alpha * u0;
            b[i + B] = p * u1;
            if ACC {
                sa = sa + a[i].norm_sqr() + a[i + B].norm_sqr();
                sb = sb + b[i].norm_sqr() + b[i + B].norm_sqr();
            }
        }
    }
    (sa.wide(), sb.wide())
}

/// The edge update when the edge spin is a low bit (`2 bit` fits in a piece): `a`, `b` hold
/// whole blocks of `2 bit` configurations of the two rows, the first `bit` with the spin up.
#[inline]
fn edge_span<T: Real, const ACC: bool>(
    bit: usize,
    a: &mut [Complex<T>],
    b: &mut [Complex<T>],
    k: Exchange<T>,
) -> (f64, f64) {
    match bit {
        1 => edge_blocks::<T, 1, ACC>(a, b, k),
        2 => edge_blocks::<T, 2, ACC>(a, b, k),
        4 => edge_blocks::<T, 4, ACC>(a, b, k),
        _ => {
            let (mut sa, mut sb) = (0.0, 0.0);
            for (a, b) in a.chunks_exact_mut(2 * bit).zip(b.chunks_exact_mut(2 * bit)) {
                let ((a0, a1), (b0, b1)) = (a.split_at_mut(bit), b.split_at_mut(bit));
                let (x, y) = exchange_run::<T, ACC>(a0, a1, b0, b1, k);
                sa += x;
                sb += y;
            }
            (sa, sb)
        }
    }
}

/// Coin `R(θ) = [[cos θ, −sin θ], [sin θ, cos θ]]` on the two colors of a node.
///
/// The motion leaves the walker on the edge it came along, so on a ring the coin angle `θ` sets
/// what it does next: it turns back with amplitude `cos θ` and goes on with amplitude `sin θ`.
/// At `θ = 0` the walker bounces on one edge forever, at `θ = π/2` it runs around the ring.
pub fn rotation(theta: f64) -> CMat {
    let (s, c) = theta.sin_cos();
    CMat::from_fn(2, 2, |i, j| c64::new([[c, -s], [s, c]][i][j], 0.0))
}

/// Grover coin `2/d 𝟙 − I` (`𝟙` the matrix of ones).
pub fn grover(d: usize) -> CMat {
    CMat::from_fn(d, d, |i, j| c64::new(2.0 / d as f64 - if i == j { 1.0 } else { 0.0 }, 0.0))
}

/// Fourier coin `e^{2iπ jk/d} / √d`.
pub fn fourier(d: usize) -> CMat {
    let norm = 1.0 / (d as f64).sqrt();
    CMat::from_fn(d, d, |j, k| c64::from_polar(norm, 2.0 * std::f64::consts::PI * (j * k) as f64 / d as f64))
}

/// A walker on a graph coupled to one spin per edge (K. Sellapillay and A. D. Verga, Phys. Rev.
/// E 103, 032123 (2021)). One step is `U = V(J) M C`:
///
/// - the coin `C` applies `coins[x]` to the colors of each node `x`;
/// - the motion `M` swaps the two half-edges of every edge, `|x c_y s⟩ ↔ |y c_x s⟩`;
/// - the interaction `V(J) = exp(i J τ·σ / 4)` couples, on every edge, the walker's side of the
///   edge (`τ`) to the edge spin (`σ`): an exchange that can move the walker across the edge
///   while flipping the spin.
///
/// The state is `ψ[h · 2^|E| + s]`: half-edge `h`, spin configuration `s` (bit `e` of `s` is the
/// spin of edge `e`, 0 for up).
#[derive(Clone, Debug)]
pub struct SpinWalk {
    graph: Graph,
    coins: Vec<CMat>,
    j: f64,
}

impl SpinWalk {
    /// Walk with one coin per node (a `d_x × d_x` unitary) and coupling `j`.
    pub fn new(graph: Graph, coins: Vec<CMat>, j: f64) -> Self {
        assert_eq!(coins.len(), graph.nodes(), "one coin per node");
        for (x, c) in coins.iter().enumerate() {
            let d = graph.degree(x);
            assert!(c.nrows() == d && c.ncols() == d, "node {x}: the coin must be {d} × {d}");
        }
        assert!(graph.edges() < usize::BITS as usize - 8, "too many spins");
        Self { graph, coins, j }
    }

    /// The one-dimensional lattice of the paper: a ring of `n` nodes, coin `R(θ)` everywhere.
    pub fn ring(n: usize, theta: f64, j: f64) -> Self {
        Self::new(Graph::cycle(n), vec![rotation(theta); n], j)
    }

    /// The graph of the walk; edge `e` carries spin `e`.
    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    /// The coin of each node `x` (`d_x × d_x`, on its colors).
    pub fn coins(&self) -> &[CMat] {
        &self.coins
    }

    /// Particle–spin coupling `J`.
    pub fn coupling(&self) -> f64 {
        self.j
    }

    /// Spin configurations per half-edge, `2^|E|`.
    pub fn row_len(&self) -> usize {
        1usize << self.graph.edges()
    }

    /// Dimension of the Hilbert space, `2|E| · 2^|E|`.
    pub fn dimension(&self) -> usize {
        self.graph.half_edges() * self.row_len()
    }

    /// The edge part `V(J) M` on the four amplitudes `(a0, a1, b0, b1)` of an edge: half-edges
    /// `a`, `b`, edge spin 0 or 1. Returns `(p, α, β)` such that
    /// `a0' = p b0`, `a1' = α b1 + β a0`, `b0' = β b1 + α a0`, `b1' = p a1`.
    pub fn exchange(&self) -> (c64, c64, c64) {
        let j = self.j;
        let q = c64::from_polar(1.0, -j / 4.0);
        (c64::from_polar(1.0, j / 4.0), q * (j / 2.0).cos(), q * c64::new(0.0, (j / 2.0).sin()))
    }

    /// One step `ψ ← U ψ`, on all the threads of the rayon pool (f64 or f32 state).
    ///
    /// # Panics
    ///
    /// If `psi.len()` is not [`Self::dimension`], as every method that takes a state.
    pub fn step<T: Real>(&self, psi: &mut [Complex<T>]) {
        self.coin(psi, true);
        self.edges(psi, true);
    }

    /// `steps` steps.
    pub fn steps<T: Real>(&self, psi: &mut [Complex<T>], steps: usize) {
        for _ in 0..steps {
            self.step(psi);
        }
    }

    /// One step on the calling thread only: for many small walks run side by side (a scan of
    /// parameters), each state staying in its core's cache.
    pub fn step_serial<T: Real>(&self, psi: &mut [Complex<T>]) {
        self.coin(psi, false);
        self.edges(psi, false);
    }

    /// `steps` steps on the calling thread only.
    pub fn steps_serial<T: Real>(&self, psi: &mut [Complex<T>], steps: usize) {
        for _ in 0..steps {
            self.step_serial(psi);
        }
    }

    /// `ψ ← C ψ`, the coin part of a step.
    pub fn coin_pass<T: Real>(&self, psi: &mut [Complex<T>]) {
        self.coin(psi, true);
    }

    /// `ψ ← V(J) M ψ`, the motion and interaction part of a step.
    pub fn edge_pass<T: Real>(&self, psi: &mut [Complex<T>]) {
        self.edges(psi, true);
    }

    /// `ψ ← C ψ`: every node's coin on its own block of rows ([`node_blocks`]).
    fn coin<T: Real>(&self, psi: &mut [Complex<T>], parallel: bool) {
        assert_eq!(psi.len(), self.dimension(), "state of the wrong dimension");
        let l = self.row_len();
        if parallel {
            let blocks: Vec<_> = node_blocks(&self.graph, l, psi).collect();
            blocks.into_par_iter().for_each(|(x, block)| self.coin_node(x, block, true));
        } else {
            node_blocks(&self.graph, l, psi).for_each(|(x, block)| self.coin_node(x, block, false));
        }
    }

    /// The coin of node `x` on its rows, `block` (`d_x` rows of `L` configurations), by pieces of
    /// `CHUNK` configurations.
    fn coin_node<T: Real>(&self, x: usize, block: &mut [Complex<T>], parallel: bool) {
        let (l, coin) = (self.row_len(), &self.coins[x]);
        let c = |i: usize, j: usize| narrow::<T>(coin[(i, j)]);
        match self.graph.degree(x) {
            0 => {}
            1 => {
                let c = c(0, 0);
                each_piece(block, CHUNK, parallel, |row| row.iter_mut().for_each(|v| *v = *v * c));
            }
            2 => {
                let (u, v) = block.split_at_mut(l);
                if (0..4).all(|k| coin[(k / 2, k % 2)].im == 0.0) {
                    // A real coin (the rotation R(θ)): half the multiplications.
                    let (c00, c01, c10, c11) = (c(0, 0).re, c(0, 1).re, c(1, 0).re, c(1, 1).re);
                    each_pair(u, v, CHUNK, parallel, |u, v| {
                        for (u, v) in u.iter_mut().zip(v.iter_mut()) {
                            let (a, b) = (*u, *v);
                            *u = a * c00 + b * c01;
                            *v = a * c10 + b * c11;
                        }
                    });
                } else {
                    let (c00, c01, c10, c11) = (c(0, 0), c(0, 1), c(1, 0), c(1, 1));
                    each_pair(u, v, CHUNK, parallel, |u, v| {
                        for (u, v) in u.iter_mut().zip(v.iter_mut()) {
                            let (a, b) = (*u, *v);
                            *u = c00 * a + c01 * b;
                            *v = c10 * a + c11 * b;
                        }
                    });
                }
            }
            d => {
                let matrix: Vec<Complex<T>> = (0..d * d).map(|k| c(k / d, k % d)).collect();
                // Piece k of every row: the d amplitudes of each configuration of the piece.
                let mut pieces: Vec<Vec<&mut [Complex<T>]>> =
                    (0..l.div_ceil(CHUNK)).map(|_| Vec::with_capacity(d)).collect();
                for row in block.chunks_exact_mut(l) {
                    for (piece, part) in pieces.iter_mut().zip(row.chunks_mut(CHUNK)) {
                        piece.push(part);
                    }
                }
                let apply = |mut views: Vec<&mut [Complex<T>]>| {
                    let zero = Complex::new(T::zero(), T::zero());
                    let mut buf = vec![zero; d];
                    for i in 0..views.first().map_or(0, |v| v.len()) {
                        for (b, v) in buf.iter_mut().zip(&views) {
                            *b = v[i];
                        }
                        for (r, v) in views.iter_mut().enumerate() {
                            v[i] = (0..d).fold(zero, |acc, k| acc + matrix[r * d + k] * buf[k]);
                        }
                    }
                };
                if parallel {
                    pieces.into_par_iter().for_each(apply);
                } else {
                    pieces.into_iter().for_each(apply);
                }
            }
        }
    }

    /// `(p, α, β)` in the precision of the state.
    fn exchange_in<T: Real>(&self) -> Exchange<T> {
        let (p, alpha, beta) = self.exchange();
        (narrow(p), narrow(alpha), narrow(beta))
    }

    /// `ψ ← V(J) M ψ`: every edge on its two rows ([`Self::edge_serial`]).
    fn edges<T: Real>(&self, psi: &mut [Complex<T>], parallel: bool) {
        assert_eq!(psi.len(), self.dimension(), "state of the wrong dimension");
        let (l, k) = (self.row_len(), self.exchange_in::<T>());
        if parallel {
            // Every half-edge is a side of one edge: the edges own disjoint pairs of rows.
            let mut rows: Vec<Option<&mut [Complex<T>]>> = psi.chunks_exact_mut(l).map(Some).collect();
            let edges: Vec<_> = (0..self.graph.edges())
                .map(|e| {
                    let (ha, hb) = self.graph.halves(e);
                    let mut take = |h: usize| rows[h].take().expect("each half-edge is a side of one edge");
                    (e, take(ha), take(hb))
                })
                .collect();
            edges.into_par_iter().for_each(|(e, a, b)| self.edge_parallel(e, a, b, k));
        } else {
            for e in 0..self.graph.edges() {
                let (ha, hb) = self.graph.halves(e);
                let (a, b) = two_rows(psi, l, ha, hb);
                self.edge_serial::<T, false>(e, a, b, k, |_, _| {});
            }
        }
    }

    /// One step on the calling thread, adding the probability of every half-edge after the step
    /// to `acc` (`Σ_s |ψ(h, s)|²`, one entry per half-edge) at no extra sweep over memory: for
    /// time averages in scans of parameters.
    ///
    /// # Panics
    ///
    /// If `psi.len()` is not [`Self::dimension`] or `acc.len()` is not the number of half-edges.
    pub fn step_serial_accumulate<T: Real>(&self, psi: &mut [Complex<T>], acc: &mut [f64]) {
        assert_eq!(acc.len(), self.graph.half_edges(), "one accumulator per half-edge");
        self.coin(psi, false);
        let (l, k) = (self.row_len(), self.exchange_in::<T>());
        for e in 0..self.graph.edges() {
            let (ha, hb) = self.graph.halves(e);
            let (a, b) = two_rows(psi, l, ha, hb);
            self.edge_serial::<T, true>(e, a, b, k, |pa, pb| {
                acc[ha] += pa;
                acc[hb] += pb;
            });
        }
    }

    /// Edge `e` on its rows `a` and `b` (its half-edges, [`Graph::halves`]), on the calling
    /// thread, by pieces of `CHUNK` quadruples: a whole range of `2 CHUNK` configurations when
    /// the edge spin is a low bit, or `CHUNK` configurations with the spin up and their partners,
    /// `2^e` further, when it is a high bit. With `ACC`, `sink` receives the probabilities of the
    /// updated entries of each piece, in order.
    fn edge_serial<T: Real, const ACC: bool>(
        &self,
        e: usize,
        a: &mut [Complex<T>],
        b: &mut [Complex<T>],
        k: Exchange<T>,
        mut sink: impl FnMut(f64, f64),
    ) {
        let (bit, span) = (1usize << e, self.row_len().min(2 * CHUNK));
        if 2 * bit <= span {
            for (a, b) in a.chunks_mut(span).zip(b.chunks_mut(span)) {
                let (pa, pb) = edge_span::<T, ACC>(bit, a, b, k);
                sink(pa, pb);
            }
        } else {
            // Blocks of 2 bit configurations, the spin up in the first half: one piece is a run
            // of each half of both rows.
            let run = span / 2;
            for (a, b) in a.chunks_exact_mut(2 * bit).zip(b.chunks_exact_mut(2 * bit)) {
                let ((a0, a1), (b0, b1)) = (a.split_at_mut(bit), b.split_at_mut(bit));
                let runs = a0
                    .chunks_mut(run)
                    .zip(a1.chunks_mut(run))
                    .zip(b0.chunks_mut(run))
                    .zip(b1.chunks_mut(run));
                for (((a0, a1), b0), b1) in runs {
                    let (pa, pb) = exchange_run::<T, ACC>(a0, a1, b0, b1, k);
                    sink(pa, pb);
                }
            }
        }
    }

    /// [`Self::edge_serial`] on all the threads of the rayon pool, without the probabilities.
    fn edge_parallel<T: Real>(&self, e: usize, a: &mut [Complex<T>], b: &mut [Complex<T>], k: Exchange<T>) {
        let (bit, span) = (1usize << e, self.row_len().min(2 * CHUNK));
        if 2 * bit <= span {
            a.par_chunks_mut(span).zip(b.par_chunks_mut(span)).for_each(|(a, b)| {
                edge_span::<T, false>(bit, a, b, k);
            });
        } else {
            let run = span / 2;
            a.par_chunks_exact_mut(2 * bit).zip(b.par_chunks_exact_mut(2 * bit)).for_each(|(a, b)| {
                let ((a0, a1), (b0, b1)) = (a.split_at_mut(bit), b.split_at_mut(bit));
                a0.par_chunks_mut(run)
                    .zip(a1.par_chunks_mut(run))
                    .zip(b0.par_chunks_mut(run))
                    .zip(b1.par_chunks_mut(run))
                    .for_each(|(((a0, a1), b0), b1)| {
                        exchange_run::<T, false>(a0, a1, b0, b1, k);
                    });
            });
        }
    }

    /// The one-step operator `U` as a sparse matrix (at most `2 d_max` entries per column).
    pub fn matrix(&self) -> SparseMatrix {
        let l = self.row_len();
        let (p, alpha, beta) = self.exchange();
        // V M on |h, s⟩.
        let vm = |h: usize, s: usize| -> Vec<(usize, usize, c64)> {
            let e = self.graph.edge_of(h);
            let (ha, hb) = self.graph.halves(e);
            let bit = 1usize << e;
            let down = s & bit != 0;
            match (h == ha, down) {
                (true, false) => vec![(ha, s | bit, beta), (hb, s, alpha)],
                (true, true) => vec![(hb, s, p)],
                (false, false) => vec![(ha, s, p)],
                (false, true) => vec![(ha, s, alpha), (hb, s & !bit, beta)],
            }
        };
        let mut entries = Vec::with_capacity(self.dimension() * 2 * self.graph.max_degree());
        for x in 0..self.graph.nodes() {
            let rows = self.graph.half_edges_of(x);
            for (c, h) in rows.clone().enumerate() {
                for s in 0..l {
                    for (r, hr) in rows.clone().enumerate() {
                        let w = self.coins[x][(r, c)];
                        if w == c64::new(0.0, 0.0) {
                            continue;
                        }
                        for (ho, so, v) in vm(hr, s) {
                            entries.push((ho * l + so, h * l + s, v * w));
                        }
                    }
                }
            }
        }
        SparseMatrix::from_triplets(self.dimension(), entries)
    }

    /// The product state `walker ⊗ spins[0] ⊗ … ⊗ spins[|E| − 1]`, with `walker` the amplitude
    /// on each half-edge and `spins[e]` the (up, down) amplitudes of spin `e`.
    pub fn product_state(&self, walker: &[c64], spins: &[[c64; 2]]) -> Vec<c64> {
        assert_eq!(walker.len(), self.graph.half_edges(), "one walker amplitude per half-edge");
        assert_eq!(spins.len(), self.graph.edges(), "one spin state per edge");
        let mut config = vec![c64::new(1.0, 0.0)];
        for spin in spins {
            let down: Vec<c64> = config.iter().map(|v| v * spin[1]).collect();
            config.iter_mut().for_each(|v| *v *= spin[0]);
            config.extend(down);
        }
        let l = self.row_len();
        let mut psi = vec![c64::new(0.0, 0.0); self.dimension()];
        psi.par_chunks_mut(l).zip(walker.par_iter()).for_each(|(row, &w)| {
            if w != c64::new(0.0, 0.0) {
                row.iter_mut().zip(&config).for_each(|(v, &c)| *v = w * c);
            }
        });
        psi
    }

    /// Walker on color `c` of node `x` (a half-edge), as the `walker` of [`Self::product_state`].
    pub fn localized(&self, x: usize, c: usize) -> Vec<c64> {
        let mut w = vec![c64::new(0.0, 0.0); self.graph.half_edges()];
        w[self.graph.half_edge(x, c)] = c64::new(1.0, 0.0);
        w
    }
}

/// Spin up `|0⟩`.
pub const UP: [c64; 2] = [c64::new(1.0, 0.0), c64::new(0.0, 0.0)];

/// Spin along +x, `|+⟩ = (|0⟩ + |1⟩)/√2`.
pub const PLUS: [c64; 2] =
    [c64::new(std::f64::consts::FRAC_1_SQRT_2, 0.0), c64::new(std::f64::consts::FRAC_1_SQRT_2, 0.0)];

#[cfg(test)]
mod tests {
    use super::*;

    fn random_state(n: usize, seed: u64) -> Vec<c64> {
        let mut x = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        let v: Vec<c64> = (0..n).map(|_| c64::new(next(), next())).collect();
        let norm = v.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
        v.iter().map(|z| z / norm).collect()
    }

    fn distance(a: &[c64], b: &[c64]) -> f64 {
        a.iter().zip(b).map(|(x, y)| (x - y).norm_sqr()).sum::<f64>().sqrt()
    }

    /// The structured step and the explicit matrix agree, on rings and on a graph of degree 3.
    #[test]
    fn step_matches_matrix() {
        let walks = [
            SpinWalk::ring(3, 0.4, 0.9),
            SpinWalk::ring(5, std::f64::consts::FRAC_PI_3, 1.0),
            SpinWalk::new(
                Graph::from_edges(4, &[(0, 1), (0, 2), (0, 3), (1, 2)]),
                vec![
                    fourier(3),
                    grover(2),
                    rotation(0.3),
                    CMat::from_fn(1, 1, |_, _| c64::from_polar(1.0, 0.7)),
                ],
                0.6,
            ),
        ];
        for (k, walk) in walks.iter().enumerate() {
            let u = walk.matrix();
            let psi = random_state(walk.dimension(), k as u64 + 1);
            let mut stepped = psi.clone();
            walk.step(&mut stepped);
            let mut product = vec![c64::new(0.0, 0.0); psi.len()];
            u.apply(&psi, &mut product);
            assert!(distance(&stepped, &product) < 1e-13, "walk {k}");
        }
    }

    /// `U` is unitary: its columns are orthonormal.
    #[test]
    fn unitary() {
        let walk = SpinWalk::ring(3, 0.8, 2.1);
        let n = walk.dimension();
        let columns: Vec<Vec<c64>> = (0..n)
            .map(|j| {
                let mut v = vec![c64::new(0.0, 0.0); n];
                v[j] = c64::new(1.0, 0.0);
                walk.step(&mut v);
                v
            })
            .collect();
        for i in 0..n {
            for j in 0..n {
                let dot: c64 = columns[i].iter().zip(&columns[j]).map(|(a, b)| a.conj() * b).sum();
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((dot - expected).norm() < 1e-13, "columns {i}, {j}");
            }
        }
    }

    /// Without coupling the spins are spectators: the walker follows the free walk on 2|E|
    /// amplitudes, whatever the spin state.
    #[test]
    fn free_walk() {
        let (n, theta) = (6, 0.7);
        let walk = SpinWalk::ring(n, theta, 0.0);
        let spins = vec![PLUS; n];
        let mut psi = walk.product_state(&walk.localized(2, 0), &spins);
        // The free walk alone: no spins, the same graph.
        let free = SpinWalk::ring(n, theta, 0.0);
        let mut w = walk.localized(2, 0);
        for _ in 0..25 {
            walk.step(&mut psi);
            // Free step on the walker amplitudes: coin then swap of the edge half-edges.
            let mut next = w.clone();
            for x in 0..n {
                let (a, b) = (w[2 * x], w[2 * x + 1]);
                let c = &free.coins()[x];
                next[2 * x] = c[(0, 0)] * a + c[(0, 1)] * b;
                next[2 * x + 1] = c[(1, 0)] * a + c[(1, 1)] * b;
            }
            for e in 0..n {
                let (ha, hb) = free.graph().halves(e);
                next.swap(ha, hb);
            }
            w = next;
            let expected = walk.product_state(&w, &spins);
            assert!(distance(&psi, &expected) < 1e-12);
        }
    }

    #[test]
    fn single_precision() {
        let walk = SpinWalk::ring(8, 0.7, 1.1);
        let psi = random_state(walk.dimension(), 13);
        let mut double = psi.clone();
        let mut single = to_single(&psi);
        walk.steps(&mut double, 50);
        walk.steps(&mut single, 50);
        let error = distance(&to_double(&single), &double);
        assert!(error > 1e-12 && error < 1e-4, "f32 after 50 steps: {error:e}");
    }

    #[test]
    fn accumulated_probabilities() {
        let walk = SpinWalk::ring(7, 0.9, 0.4);
        let mut psi = random_state(walk.dimension(), 11);
        let mut acc = vec![0.0; walk.graph().half_edges()];
        walk.step_serial_accumulate(&mut psi, &mut acc);
        let mut stepped = random_state(walk.dimension(), 11);
        walk.step(&mut stepped);
        assert!(distance(&psi, &stepped) < 1e-15);
        for (a, b) in acc.iter().zip(&walk.half_edge_probabilities(&psi)) {
            assert!((a - b).abs() < 1e-14);
        }
    }

    #[test]
    fn serial_matches_parallel() {
        let walk = SpinWalk::ring(9, 0.6, 1.3);
        let mut a = random_state(walk.dimension(), 5);
        let mut b = a.clone();
        walk.steps(&mut a, 7);
        walk.steps_serial(&mut b, 7);
        assert!(distance(&a, &b) < 1e-15);
    }

    /// The coin pass then the edge pass make one step.
    #[test]
    fn passes_make_a_step() {
        let walk = SpinWalk::ring(6, 0.5, 0.8);
        let mut a = random_state(walk.dimension(), 3);
        let mut b = a.clone();
        walk.coin_pass(&mut a);
        walk.edge_pass(&mut a);
        walk.step(&mut b);
        assert!(distance(&a, &b) < 1e-15);
    }

    /// A state of the wrong length is refused, never written past its end.
    #[test]
    #[should_panic(expected = "state of the wrong dimension")]
    fn coin_pass_checks_the_dimension() {
        let walk = SpinWalk::ring(4, 0.3, 0.5);
        let mut psi = vec![c64::new(1.0, 0.0); 4];
        walk.coin_pass(&mut psi);
    }

    #[test]
    #[should_panic(expected = "state of the wrong dimension")]
    fn edge_pass_checks_the_dimension() {
        let walk = SpinWalk::ring(4, 0.3, 0.5);
        let mut psi = vec![c64::new(1.0, 0.0); walk.dimension() + 1];
        walk.edge_pass(&mut psi);
    }

    #[test]
    #[should_panic(expected = "state of the wrong dimension")]
    fn serial_step_checks_the_dimension() {
        let walk = SpinWalk::ring(4, 0.3, 0.5);
        let mut psi = vec![c64::new(1.0, 0.0); walk.dimension() - 1];
        let mut acc = vec![0.0; walk.graph().half_edges()];
        walk.step_serial_accumulate(&mut psi, &mut acc);
    }

    #[test]
    fn product_states() {
        let walk = SpinWalk::ring(3, 0.1, 0.2);
        let psi = walk.product_state(&walk.localized(1, 0), &[UP, PLUS, UP]);
        let l = walk.row_len();
        let h = walk.graph().half_edge(1, 0);
        // Spin 1 is the middle bit: configurations 0 and 2 carry 1/√2.
        assert!((psi[h * l] - PLUS[0]).norm() < 1e-15 && (psi[h * l + 2] - PLUS[1]).norm() < 1e-15);
        assert!(psi.iter().map(|z| z.norm_sqr()).sum::<f64>() - 1.0 < 1e-15);
    }
}
