+++
title = "Dense Linear Algebra"
description = "The dense complex kernels behind the transport solvers (crate caroli-dense): Schur decompositions, complex and real, and their blocked reordering, LU with pivots and a condition estimate, QR, SVD, the Hermitian eigensolver and matrix products; Apple Accelerate against faer and the in-house QR algorithm, single precision through the Field trait, the choice of library at run time, measured speeds and the policy on unsafe code."

[extra]
nav = "Dense Linear Algebra"
+++

Steady-state transport spends most of its time in a few dense kernels on matrices of tens to thousands of rows: the Schur decomposition and reordering that give the modes of a lead, the LU factorisations and products that eliminate the fronts of nested dissection, the products of the self-energies and of the Caroli trace. `caroli-dense` gathers them behind one interface. On macOS they call Apple's Accelerate framework, whose LAPACK and BLAS run on the matrix units of Apple silicon; elsewhere they use faer, a Rust linear algebra library, with an in-house QR algorithm for the Schur decomposition. The reordering of a Schur form is in-house everywhere, a blocked algorithm several times faster than LAPACK's. This page says what each kernel computes, how, and to what accuracy; the methods that call them are described in [Lead modes](@/lead-modes.md) and [Nested dissection](@/nested-dissection.md).

---

## Where the time goes

| Stage of a transport calculation | Dense kernels | Size |
| --- | --- | --- |
| Lead modes, general algorithm | SVD of the coupling \\(h\_{01}\\); LU of the stabilised resolvent; products; LU of the pencil; Schur decomposition and reordering; QR of the mode bases; condition estimates | Cell size \\(n\\); pencil \\(2r\\), \\(r\\) the rank of \\(h\_{01}\\) |
| Lead modes, Hermitian definite coupling | Hermitian eigensolver | \\(n\\) |
| Nested dissection, each front | LU of the separator block, triangular solves, one product: a Schur complement | Up to a few thousand variables at the root of a large sample |
| Recursive Green's function | One inversion per slice | Slice size |
| Self-energies, Caroli trace, scattering matrix | Products | Lead size |

Measured on an M5, one thread (`ARCHITECTURE.md`): for BHZ leads at \\(W = 128\\), two spin blocks with a pencil of 512 each, the Schur decomposition is 60 % of the time per energy. For a square lattice at \\(W = 256\\) with the general mode algorithm, a whole solve took 0.47 s per energy, most of it (0.35 s) in the Schur decomposition of the lead pencil, against 0.11 s for the elimination of the fronts; once the Hermitian fast path removes the Schur decomposition for such leads, the elimination is the main cost. The fronts of nested dissection cost \\(O(n^3)\\) in all for an \\(n \times n\\) sample, most of it in the largest fronts near the root.

## The kernels

All matrices are faer matrices of complex f64 (`Mat<c64>`), stored column by column.

### Complex Schur decomposition

[`schur`](/doc/caroli/api/caroli_dense/fn.schur.html) returns \\((Q, T)\\) with

$$ A = Q\\, T\\, Q^{\dagger}, \qquad Q^{\dagger} Q = 1, \qquad T\_{ij} = 0 \quad \text{for } i \gt j, $$

the zeros below the diagonal exact. The eigenvalues are the diagonal of \\(T\\), and the first \\(k\\) columns of \\(Q\\) span the invariant subspace of the first \\(k\\) eigenvalues. The lead modes use these subspaces in place of eigenvectors, because the eigenvectors of strongly evanescent modes are nearly dependent.

Both implementations first reduce \\(A\\) to upper Hessenberg form \\(H\\) by Householder reflections, then run the QR algorithm on \\(H\\), accumulating every transformation into \\(Q\\).

**Accelerate** calls `zgehrd` (Hessenberg reduction), `zunghr` (its unitary factor) and `zhseqr` (the multishift QR algorithm with aggressive early deflation, which computes the whole Schur form into the factor it is given).

**The in-house version** follows faer's Hessenberg reduction with the implicit single-shift QR algorithm of LAPACK's `zlahqr`. On the active block \\([l, m]\\), the shift is the eigenvalue of the trailing \\(2 \times 2\\) block closest to \\(h\_{mm}\\) (Wilkinson's shift),

$$ \mu = \frac{h\_{m-1,m-1} + h\_{mm}}{2} \pm \sqrt{\Big(\frac{h\_{m-1,m-1} - h\_{mm}}{2}\Big)^2 + h\_{m-1,m}\\, h\_{m,m-1}}. $$

The step is a chase of the bulge from \\(l\\) to \\(m\\) by Givens rotations, applied to whole rows and columns of \\(H\\) (so that \\(T\\) comes out complete) and to \\(Q\\). A subdiagonal entry is set to zero when it is negligible next to its two diagonal neighbours, with \\(\varepsilon\\) the machine epsilon (\\(2.2 \cdot 10^{-16}\\)):

$$ \lvert h\_{k,k-1} \rvert \le \varepsilon \big( \lvert h\_{k-1,k-1} \rvert + \lvert h\_{kk} \rvert \big). $$

After ten iterations on one eigenvalue, a subdiagonal entry below \\(\varepsilon \lVert H \rVert\_F\\) is also accepted: a normwise backward error of one rounding unit. This deflates the clusters of tiny eigenvalues, such as the zero eigenvalues of a low-rank matrix, whose diagonal entries shrink as fast as the subdiagonal ones and never pass the first test. Every tenth iteration on one eigenvalue uses the exceptional shift \\(h\_{mm} + 0.75 \lvert h\_{m,m-1} \rvert\\) to break cycles. After \\(30 \max(n, 10)\\) iterations in all, or for a matrix with an infinite or NaN entry, the decomposition fails with `DenseError::Schur`.

The rotations are those of LAPACK's `zlartg`: \\(G = \begin{pmatrix} c & s \\\\ -\bar s & c \end{pmatrix}\\) with \\(c\\) real and \\(G (f, g)^{T} = (r, 0)^{T}\\). The pair \\((f, g)\\) is first scaled exactly by \\(2^{\pm 600}\\) when its largest component lies outside \\([2^{-500}, 2^{500}]\\): a subnormal norm would carry too few digits, and the rotation would not be unitary.

faer has a multishift QR algorithm of its own, but its standard Schur decomposition is private to the crate, and its generalised (QZ) one is slow for pencils near \\(n = 80\\): hence the in-house QR.

### Real Schur form

A lead whose cell, coupling and energy are all real, such as a graphene ribbon without a magnetic field, keeps its pencil real. [`schur_of_real`](/doc/caroli/api/caroli_dense/fn.schur_of_real.html) then computes the real Schur form \\(A = Q T Q^{T}\\) with real arithmetic, through Accelerate's `dgehrd`, `dorghr` and `dhseqr`: a quarter of the arithmetic of the complex decomposition. \\(T\\) is quasi-triangular, with a \\(2 \times 2\\) block for each pair of complex conjugate eigenvalues.

Each block is then made triangular by a complex rotation, as MATLAB's `rsf2csf` does. For a block \\(B = \begin{pmatrix} b\_{11} & b\_{12} \\\\ b\_{21} & b\_{22} \end{pmatrix}\\) with an eigenvalue \\(\lambda\\), the vector \\((\lambda - b\_{22},\\, b\_{21})\\) is an eigenvector of \\(B\\). With

$$ \lambda - b\_{22} = \frac{b\_{11} - b\_{22}}{2} + \sqrt{\Big(\frac{b\_{11} - b\_{22}}{2}\Big)^2 + b\_{12}\\, b\_{21}}, \qquad (\gamma, \sigma) = \frac{(\lambda - b\_{22},\\, b\_{21})}{\sqrt{\lvert \lambda - b\_{22} \rvert^2 + \lvert b\_{21} \rvert^2}}, $$

the rotation \\(G = \begin{pmatrix} \bar\gamma & \bar\sigma \\\\ -\sigma & \gamma \end{pmatrix}\\) is applied as \\(T \leftarrow G T G^{\dagger}\\) on the two rows and columns of the block, and \\(Q \leftarrow Q G^{\dagger}\\). The first column of \\(G^{\dagger}\\) is the eigenvector, so the block's subdiagonal entry vanishes and is set to an exact zero. The block is first scaled by a power of two, exactly: the blocks of clusters of tiny eigenvalues would otherwise underflow in the squares. Each block costs \\(O(n)\\). The result is a complex Schur decomposition like that of `schur`, and everything after it is unchanged.

The real form costs a third of the complex one at \\(n = 512\\) to 1024, and graphene ribbons, whose time goes to their leads, run 1.5 to 1.6 times faster at \\(W = 128\\) and 256 (`ARCHITECTURE.md`). Without Accelerate, `schur_of_real` is `schur`.

### Reordering a Schur form

The lead modes need the eigenvalues of each class (right-going, propagating, left-going) gathered at the front of \\(T\\), in turn. Two adjacent eigenvalues \\(t\_{11} = T\_{kk}\\) and \\(t\_{22} = T\_{k+1,k+1}\\) are swapped as in LAPACK's `ztrexc`: the rotation with \\(G\\, (T\_{k,k+1},\\, t\_{22} - t\_{11})^{T} = (r, 0)^{T}\\) is applied to rows \\(k, k+1\\) right of the block, to columns \\(k, k+1\\) above it and to \\(Q\\); then the two diagonal entries are exchanged exactly, \\(T\_{k,k+1}\\) is left as it is and the subdiagonal stays an exact zero. The first column of \\(G^{\dagger}\\) is the eigenvector of the block for \\(t\_{22}\\), which is why the block comes out triangular with \\(t\_{22}\\) first.

- [`reorder`](/doc/caroli/api/caroli_dense/fn.reorder.html) sorts the eigenvalues by integer keys, stably, by adjacent swaps on the whole matrix (an insertion sort). It is cheap when few eigenvalues move.
- [`partition`](/doc/caroli/api/caroli_dense/fn.partition.html) moves the selected eigenvalues to the front, keeping the order among the selected and among the others, as LAPACK's `ztrsen`. It follows Kressner's block algorithm: batches of up to 32 selected eigenvalues, spread over at most half a window, move up together through windows of 64 positions. Within a window the swaps act on a copy of its diagonal block (at most \\(64 \times 64\\)) and accumulate their rotations into a unitary \\(U\\) of the same size; the rest of the matrix is then updated by three matrix products, \\(T\_{\mathrm{right}} \leftarrow U^{\dagger} T\_{\mathrm{right}}\\), \\(T\_{\mathrm{above}} \leftarrow T\_{\mathrm{above}} U\\) and \\(Q\_{\mathrm{window}} \leftarrow Q\_{\mathrm{window}} U\\). Most of the work becomes matrix products.

Moving half the spectrum of a \\(512 \times 512\\) matrix to the front takes 17 ms this way, against 145 ms swap by swap and 181 ms with Accelerate's `ztrsen` (M5, one thread, `ARCHITECTURE.md`).

### LU factorisation and condition estimate

[`Lu`](/doc/caroli/api/caroli_dense/struct.Lu.html) factorises a square matrix with partial pivoting, \\(PA = LU\\) (Accelerate's `zgetrf`, or faer's), and solves with \\(A\\) or \\(A^{\dagger}\\) in place (`zgetrs` with `N` or `C`). An exactly zero pivot does not stop the factorisation: it shows in `pivot_range`, the smallest and largest moduli of the diagonal of \\(U\\), which the callers compare to decide whether a block is singular.

`inverse_condition_1` estimates the reciprocal condition number in the 1-norm, as LAPACK's `zgecon`,

$$ \kappa\_1^{-1} = \frac{1}{\lVert A \rVert\_1\\, \lVert A^{-1} \rVert\_1}, \qquad \lVert A \rVert\_1 = \max\_j \sum\_i \lvert A\_{ij} \rvert, $$

where \\(\lVert A^{-1} \rVert\_1\\) is never formed: Hager's method with Higham's refinements (LAPACK's `zlacn2`) finds a lower estimate of it from at most five pairs of solves with \\(A\\) and \\(A^{\dagger}\\), starting from \\(x = (1/n, \dots, 1/n)\\) and moving to the column \\(e\_j\\) that the gradient points to, then compares it with \\(2 \lVert A^{-1} x \rVert\_1 / 3n\\) for \\(x\_i = (-1)^i (1 + i/(n-1))\\). A zero or NaN pivot gives 0. The lead modes use it to detect a singular basis of right-going or left-going modes (a bound state of the lead surface), in place of an SVD.

### QR, SVD and the Hermitian eigensolver

| Kernel | Accelerate | faer |
| --- | --- | --- |
| [`orthonormal_columns`](/doc/caroli/api/caroli_dense/fn.orthonormal_columns.html): the thin \\(Q\\) of a QR factorisation of a full-rank \\(m \times n\\) matrix, \\(m \ge n\\) | `zgeqrf`, `zungqr` | `qr().compute_thin_Q()` |
| [`svd`](/doc/caroli/api/caroli_dense/fn.svd.html): thin SVD \\(A = U \operatorname{diag}(s) V^{\dagger}\\), singular values in decreasing order | `zgesdd` (divide and conquer) | `thin_svd` |
| [`svd_of_real`](/doc/caroli/api/caroli_dense/fn.svd_of_real.html): the same for a real matrix, with real singular vectors | `dgesdd` | as `svd` (complex) |
| [`hermitian_eigen`](/doc/caroli/api/caroli_dense/fn.hermitian_eigen.html): \\(A = V \operatorname{diag}(w) V^{\dagger}\\) from the lower triangle, eigenvalues in increasing order | `zheevd` (divide and conquer) | `self_adjoint_eigen` |

The real SVD exists because a complex decomposition of a real matrix may mix degenerate singular vectors with arbitrary phases, which would make the real pencil of the lead modes complex.

### Products

[`matmul`](/doc/caroli/api/caroli_dense/fn.matmul.html) computes \\(C \leftarrow \alpha\\, \mathrm{op}(A)\\, \mathrm{op}(B)\\) or \\(C \leftarrow C + \alpha\\, \mathrm{op}(A)\\, \mathrm{op}(B)\\), with \\(\mathrm{op}\\) the identity, the transpose or the adjoint ([`Op`](/doc/caroli/api/caroli_dense/enum.Op.html)), on views of larger matrices; [`product`](/doc/caroli/api/caroli_dense/fn.product.html) returns a new matrix. Through Accelerate it is BLAS's `zgemm`. The products of lead-sized matrices in the transport solvers all go through it, never through faer's `*` operator: the self-energies \\(V g V^{\dagger}\\), the Caroli trace, the scattering matrix and the recursive Green's function. The Caroli trace takes two products instead of three, since \\(\Gamma\_q\\) is Hermitian:

$$ \mathrm{Tr}\\,\big[\Gamma\_p\\, G\\, \Gamma\_q\\, G^{\dagger}\big] = \sum\_{ij} (\Gamma\_p G)\_{ij}\\, \overline{(G \Gamma\_q)\_{ij}} . $$

## Two libraries

### Apple Accelerate

With the `accelerate` feature (on by default) on macOS, the kernels call Accelerate's LAPACK 3.9 interface, the `$NEWLAPACK` symbols with 32-bit integers, and its BLAS. The framework is part of the system, so nothing is installed, but this interface needs macOS 13.3 or later. Three details matter:

- **Leading dimensions.** faer stores a matrix by columns, so a matrix or a view goes to LAPACK as a pointer and a leading dimension, its column stride. A view whose rows are not contiguous (a transposed view), or whose column stride is shorter than its number of rows, cannot be described that way: the product then falls back to faer, and a solve works on a column-major copy.
- **Workspace queries.** Every routine that takes a workspace is called first with `lwork = −1`, which only writes the optimal size; the Schur decomposition takes the largest of its three queries (`zgehrd`, `zunghr`, `zhseqr`) for one workspace, the Hermitian eigensolver queries its three workspaces.
- **Failures.** A routine that returns a nonzero `info` gives a `DenseError` (the Schur decomposition, the SVD, the eigensolver did not converge), except `zgetrf`, whose positive `info` only flags an exactly zero pivot in a complete factorisation.

Accelerate's products are 5 times faster than faer's at \\(n = 512\\) on one thread (M5). On all the cores at once (one BLAS thread per worker, 56 energies on a Mac mini), Accelerate on every core beats faer and any mix of the two: faer is 2 to 3 times slower per call, so letting some cores run it while others hold the matrix units loses (`ARCHITECTURE.md`).

### faer and the in-house QR algorithm

Elsewhere, or with the feature off, every kernel runs faer (its LU with partial pivoting, QR, SVD, Hermitian eigensolver and products), and the Schur decomposition is the in-house QR algorithm above. The reordering is the same code on both. Unoptimised, these loops are unusably slow: the workspace builds its dependencies optimised even in debug builds, and the Linux tests run under the `ci` profile (optimised, with debug assertions and overflow checks).

### Choosing at run time

[`set_backend`](/doc/caroli/api/caroli_dense/fn.set_backend.html) chooses the library of the whole process ([`Backend`](/doc/caroli/api/caroli_dense/enum.Backend.html)`::Accelerate` or `Backend::Faer`), and [`backend`](/doc/caroli/api/caroli_dense/fn.backend.html) returns the current choice. Before any call to `set_backend`, the environment variable `CAROLI_DENSE_BACKEND` (`accelerate` or `faer`) sets the initial choice; the default is Accelerate. The choice is read at every call, so it can change between two calculations, for instance to compare the two libraries on the same problem. In a build without Accelerate both choices run faer; [`BACKEND`](/doc/caroli/api/caroli_dense/constant.BACKEND.html) names what the build can use.

## Single precision: the `Field` trait

The eliminations of nested dissection are generic over the scalar [`Field`](/doc/caroli/api/caroli_dense/trait.Field.html): `c64`, or `c32` for the fronts in single precision ([Reduced precision and the GPU](@/precision.md)). Its central operation is the Schur complement of a front,

$$ F = \begin{pmatrix} F\_{11} & F\_{12} \\\\ F\_{21} & F\_{22} \end{pmatrix}, \qquad X = F\_{11}^{-1} F\_{12}, \qquad S = F\_{22} - F\_{21} X, $$

with \\(F\_{11}\\) the \\(n\_e \times n\_e\\) block of the variables eliminated at the node and \\(F\_{22}\\) that of its boundary. `Field::schur` returns \\((S, X)\\), or nothing when the LU of \\(F\_{11}\\) has a pivot below \\(\tau\\) times the largest modulus of \\(F\_{11}\\): the block is then numerically singular, and nested dissection delays its variables to the parent front.

| | `c64` | `c32` |
| --- | --- | --- |
| Pivot threshold \\(\tau\\) (`PIVOT_TOL`) | \\(10^{-11}\\), about \\(10^5\\) times the rounding error | \\(10^{-5}\\), about 100 times the rounding error |
| Through Accelerate | `Lu` and `matmul` (`zgetrf`, `zgetrs`, `zgemm`) | `cgetrf`, `cgetrs`, `cgemm` |
| Elsewhere | faer's LU and product | faer's LU and product |

Through Accelerate, the Schur step of a front of 128 to 2048 variables is 2.7 to 3.7 times faster in `c32` (M5). A stricter `c32` threshold would refuse more ill-conditioned blocks, which nested dissection then delays to larger fronts: more accurate, but up to 3 times slower than `c64`.

Small fronts do not call the library at all. Below 64 variables, the time of a front went to calls, copies and index searches more than to arithmetic, so `caroli-green` eliminates them by plain Gaussian elimination in a copy of the front (`small_schur`): partial pivoting within the separator rows, the same pivot test, rank-one updates of the trailing columns, and \\(X\\) by back-substitution only when the scattering states need it. With the assembly plans of the fronts, computed once with the tree, this gained 12 % on the square lattice at \\(W = 256\\) and 9 % at \\(W = 512\\) (M5, one thread). The domains of the elimination tree stop being split at 16 orbitals.

## Measured speed

On an M5, one thread, from `ARCHITECTURE.md`:

| Kernel or stage | Measured |
| --- | --- |
| Products, \\(n = 512\\) | Accelerate 5× faster than faer |
| Schur decomposition of a lead pencil, \\(n = 512\\) | `zhseqr` 0.35 s; faer's private multishift QR 0.31 s with the Schur vectors (1.8× faster for the eigenvalues alone) |
| Half the spectrum of a \\(512 \times 512\\) Schur form moved to the front | Blocked `partition` 17 ms; swap by swap 145 ms; Accelerate's `ztrsen` 181 ms |
| Real Schur form against the complex one, \\(n = 512\\) to 1024 | A third of the time |
| `NestedTwoTerminal`, square lattice at \\(W = 256\\), general mode algorithm (pencil of 512) | 1.35 s to 0.47 s per energy when the dense kernels moved to `caroli-dense` and Accelerate; the propagating modes from 228 ms to 19 ms with batched products |
| BHZ at \\(W = 128\\) with every stage of the general algorithm through Accelerate (SVD, the four blocks of the pencil in one product, QR, LU condition estimates) | 0.72 s to 0.62 s per energy |
| Schur step of a front, 128 to 2048 variables, `c32` against `c64` | 2.7–3.7× |

The transport benchmarks against Kwant, TBtrans and Quantica.jl, which measure the whole solvers, are in [Validation and benchmarks](@/validation.md).

## Accuracy and tests

Every kernel is tested on both libraries in the Linux job (faer) and the macOS job (Accelerate) of the CI:

| Test | What it checks | Tolerance |
| --- | --- | --- |
| `schur_decompositions` | In-house and Accelerate Schur decompositions, \\(n\\) = 1, 2, 5, 40, 97, 200: \\(Q T Q^{\dagger} = A\\), \\(Q^{\dagger}Q = 1\\), \\(T\\) exactly triangular, eigenvalues as faer's | \\(10^{-11}\\); eigenvalues \\(10^{-9}\\) |
| `schur_of_real_matrices` | Real path, \\(n\\) = 1, 2, 7, 60, 257: residual and unitarity, exact triangle, each eigenvalue matched to one of the complex decomposition | \\(10^{-12} n\\); \\(10^{-9}\\) |
| `partition_and_reorder` | \\(n\\) up to 300, three cuts of the spectrum: the Schur relation after `partition`, the stable order of the diagonal, the invariant subspace \\(A Q\_1 = Q\_1 T\_{11}\\), the same subspace as the swaps of `reorder` | \\(10^{-10}\\); subspaces \\(10^{-9}\\) |
| `lu_solves`, `condition_estimate` | Solves with \\(A\\) and \\(A^{\dagger}\\), strided right-hand sides; the smallest pivot of a singular matrix below \\(10^{-14}\\) of the largest; the estimate within a factor \\(n\\) above and \\(n^2\\) below \\(\sigma\_{\min} / \sigma\_{\max}\\) | \\(10^{-12}\\); adjoint solves \\(10^{-9}\\) |
| `qr_and_svd`, `svd_of_real_matrices` | Orthonormal columns spanning the columns of \\(A\\); reconstruction from the SVD, decreasing singular values, real factors | \\(10^{-13}\\), \\(10^{-12}\\) |
| `products_match_faer` | Every pair of operations, both accumulation modes, views with a column stride above their row count, a row-major view through the fallback | \\(10^{-13}\\) |
| `backends_agree` | The same LU solution, product, singular values and eigenvalues from both libraries in one process, switched with `set_backend` | \\(10^{-11}\\) |
| `single_schur_follows_double`, `singular_block_is_refused` | `c32` Schur complements against `c64` (Accelerate and faer paths); two equal rows in \\(F\_{11}\\) refused in both precisions | relative \\(10^{-5}\\) |

## Unsafe code

The calls into Accelerate are the crate's only unsafe code. They live in one private module, compiled only on macOS with the feature, which alone is allowed `unsafe` against the workspace's `unsafe_code = "deny"`. Its `extern "C"` block declares the LAPACK and BLAS routines; each of its 21 unsafe blocks carries a `SAFETY` comment saying why the call is sound: valid pointers and dimensions, column-major views whose leading dimensions were checked, a workspace of the queried size, a destination that BLAS does not read when \\(\beta = 0\\). The workspace lint `clippy::undocumented_unsafe_blocks` flags a block without one, and the CI, which treats warnings as errors, runs Clippy on macOS, where this module exists. Everything else in the crate, the in-house QR and the reordering included, is safe Rust.

## In the code

Crate `caroli-dense`:

| Item | What it does |
| --- | --- |
| [`schur`](/doc/caroli/api/caroli_dense/fn.schur.html), [`schur_of_real`](/doc/caroli/api/caroli_dense/fn.schur_of_real.html) | Complex Schur decomposition; through the real Schur form for a real matrix |
| [`partition`](/doc/caroli/api/caroli_dense/fn.partition.html), [`reorder`](/doc/caroli/api/caroli_dense/fn.reorder.html) | Blocked stable partition of a Schur form; stable sort by keys |
| [`Lu`](/doc/caroli/api/caroli_dense/struct.Lu.html), [`norm_1`](/doc/caroli/api/caroli_dense/fn.norm_1.html) | LU with partial pivoting, solves with \\(A\\) and \\(A^{\dagger}\\), [`pivot_range`](/doc/caroli/api/caroli_dense/struct.Lu.html#method.pivot_range), [`inverse_condition_1`](/doc/caroli/api/caroli_dense/struct.Lu.html#method.inverse_condition_1) |
| [`orthonormal_columns`](/doc/caroli/api/caroli_dense/fn.orthonormal_columns.html), [`svd`](/doc/caroli/api/caroli_dense/fn.svd.html), [`svd_of_real`](/doc/caroli/api/caroli_dense/fn.svd_of_real.html), [`Svd`](/doc/caroli/api/caroli_dense/struct.Svd.html), [`hermitian_eigen`](/doc/caroli/api/caroli_dense/fn.hermitian_eigen.html), [`is_real`](/doc/caroli/api/caroli_dense/fn.is_real.html) | QR, SVD, Hermitian eigensolver |
| [`matmul`](/doc/caroli/api/caroli_dense/fn.matmul.html), [`product`](/doc/caroli/api/caroli_dense/fn.product.html), [`Op`](/doc/caroli/api/caroli_dense/enum.Op.html) | Products |
| [`Field`](/doc/caroli/api/caroli_dense/trait.Field.html) | `c64` and `c32` for the eliminations: the Schur complement of a front with its pivot test |
| [`set_backend`](/doc/caroli/api/caroli_dense/fn.set_backend.html), [`backend`](/doc/caroli/api/caroli_dense/fn.backend.html), [`Backend`](/doc/caroli/api/caroli_dense/enum.Backend.html), [`BACKEND`](/doc/caroli/api/caroli_dense/constant.BACKEND.html) | The library at run time |
| [`DenseError`](/doc/caroli/api/caroli_dense/enum.DenseError.html) | A decomposition that did not converge |

The small-front elimination (`small_schur`) and its thresholds are in `caroli-green`'s `nested` module.

## References

- G. H. Golub, C. F. Van Loan, *Matrix Computations*, 4th ed., Johns Hopkins University Press, 2013: the Hessenberg reduction, the implicit single-shift QR algorithm and Wilkinson's shift, Givens rotations.
- E. Anderson et al., *LAPACK Users' Guide*, 3rd ed., SIAM, 1999: `zlahqr`, `zhseqr`, `ztrexc`, `ztrsen`, `zgecon` and the routines called through Accelerate.
- K. Braman, R. Byers, R. Mathias, *The multishift QR algorithm. Part I: Maintaining well-focused shifts and level 3 performance*, SIAM J. Matrix Anal. Appl. **23**, 929 (2002); *Part II: Aggressive early deflation*, SIAM J. Matrix Anal. Appl. **23**, 948 (2002). The algorithm of `zhseqr`.
- D. Kressner, *Block algorithms for reordering standard and generalized Schur forms*, ACM Trans. Math. Softw. **32**, 521 (2006). The blocked reordering.
- W. W. Hager, *Condition estimates*, SIAM J. Sci. Stat. Comput. **5**, 311 (1984).
- N. J. Higham, *FORTRAN codes for estimating the one-norm of a real or complex matrix, with applications to condition estimation*, ACM Trans. Math. Softw. **14**, 381 (1988).
- S. El Kazdadi, *faer*, a linear algebra library for Rust, https://github.com/sarah-quinones/faer-rs.
