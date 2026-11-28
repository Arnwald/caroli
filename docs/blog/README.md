# The article on demaudio.com

`thesis-codes-in-rust/` is an article for the author's website (demaudio.com, a Zola site in a
private repository), in its section Beyond audio (`content/beyond-audio/`), one folder per post,
its images next to its `index.md`; both copies stay identical. It tells how caroli was rebuilt
from the thesis codes, what the thesis was checked against, the
speed against Kwant, TBtrans and Quantica.jl, the memory error found in the quantum walk (the one
place where the compiler's checks had been switched off) and the sign error of the Born analysis of
Raymond, Verga and Demion (2015).

It is in English, in the site's voice (first person, plain, factual), with the site's conventions:
front matter `title`, `date`, `description`, `[extra] author`, `math = true` for KaTeX, formulas
written `\\( … \\)` and `$$ … $$` with escaped underscores (`\_`).

## Where its numbers come from

| In the article | Source |
|---|---|
| 26 golden cases, agreement to 1e-13 … 1e-17, the `Re Γ` truncation | `ARCHITECTURE.md`, section Validation; `reference/baseline/README.md` |
| Speed and memory against Kwant, TBtrans and Quantica.jl | `benchmarks/results/report-2026-10-12-53d13c9.md` (Mac mini M4 Pro) |
| The quantum-walk scan, 4.4 h against 3.7 min | `benchmarks/results/walk-report-2026-10-12-c660c96.md` |
| The memory error and its fix | commit 5b22270 (`caroli-walk`: the CPU walk without unsafe code) |
| The Born error, the checks and the coverage of the plateau | `docs/born-addendum/born_addendum.tex` |

## Figures

`born-masses.webp` and `born-phase.webp` are `docs/born-addendum/figures/born_masses.png` and
`born_phase.png` (drawn by `crates/caroli-validation/examples/plot_born_masses.py` and
`plot_born_phase.py` from the examples `born_self_energy` and `born_lines`), resized to 1600 pixels
wide and saved as WebP at quality 80, as the site asks.
