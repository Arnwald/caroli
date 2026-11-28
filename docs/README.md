# caroli documentation

Two documentations, published together at https://demaudio.com/doc/caroli/:

- **The maths and the physics** of every method (this folder, built with
  [Zola](https://www.getzola.org) 0.23 on the model of LinFIR's and Huygens's documentations, whose
  look, templates, styles and search it shares): what each solver computes, its equations and
  conventions, the algorithms, their accuracy and how they were validated.
- **The API reference**: rustdoc's pages of the published crates, built from the doc comments
  (`cargo doc`), at `/doc/caroli/api/`.

Zola reads only `config.toml`, `content/`, `templates/`, `static/` and `images/`. The other files
of this folder (`development.md`, `publication.md`, `kwant-to-caroli.md`, `graphene-campaign.md`,
`born-addendum/`) are notes outside the site; the pages may link to them on GitHub.

## Layout

| Path | What |
|------|------|
| `config.toml` | Zola configuration: `base_url` is a path (`/doc/caroli`); `[translations]` the templates' words; `extra` names the product and the links of the header. |
| `content/_index.md` | The introduction, and `extra.parts`: the sidebar, previous/next and print order. |
| `content/<page>.md` | One file per page. The URL is `/doc/caroli/<page>/`. |
| `content/print.md` | The whole documentation on one page (template `print.html`), which the search reads. |
| `images/` | Figures (PNG or WebP), converted to WebP at build time. |
| `icons/` | Inline SVG icons used by the templates. |
| `templates/` | `base.html` (layout), `print.html`, `404.html`, `components.html` (`img`, `icon`), `sitemap.xml`: Huygens's, the product named by `config.toml`, in one language. |
| `static/` | `docs.css`, `docs.js`, Inter fonts (SIL OFL 1.1, `fonts/OFL.txt`), KaTeX (MIT, `katex/LICENSE`), DEM Audio's logos. |
| `build.sh` | Builds the site and the API reference into `public/` (not in git). |
| `publish.sh` | Uploads `public/` to the server (SFTP, `lftp`). |

## Writing

- **Front matter**: every page starts with `+++ title = "..." description = "..." +++`; the title is
  the page's H1, so the Markdown starts at the first `##`. Optional `[extra]` key: `nav`, a shorter
  label for the sidebar.
- **New page**: create `content/<slug>.md` and add `"<slug>.md"` to a part of `content/_index.md`.
- **Links**: `[text](@/page.md)` or `[text](@/page.md#anchor)`. Zola checks every internal link
  and anchor at build time: a broken one fails the build. Anchors are the heading in lower case,
  words joined by `-` (`## Lead self-energies` → `#lead-self-energies`). To the API reference:
  `[`NestedTwoTerminal`](/doc/caroli/api/caroli_green/struct.NestedTwoTerminal.html)`.
- **Figures**: `{{<img src="born_phase.png" alt="..." />}}` shows `images/born_phase.png`.
- **Content is a Tera template**: `{{`, `{%` and `{#` must never appear in the text (in LaTeX,
  write `{ {` with a space, or avoid nested braces).

### Formulas

KaTeX renders `$$ ... $$` and `\\[ ... \\]` as display, `\\( ... \\)` inline; it is loaded only
on the pages that have formulas. Markdown runs first, and it removes a backslash in front of any
ASCII punctuation, so:

| You want | Write |
|---|---|
| inline `\(x\)` | `\\(x\\)` |
| display | `$$ x $$` on its own lines, or `\\[ x \\]` |
| `a_i` (underscores) | `a\_i`, always, or `_` pairs turn into italics |
| `\,` `\;` `\!` `\{` `\}` `\|` `\#` `\%` | `\\,` `\\;` `\\!` `\\{` `\\}` `\\|` `\\#` `\\%` |
| a LaTeX line break `\\` | `\\\\` |
| `a^*` | `a^{\ast}` (a bare `*` may start italics) |
| `<`, `>` | `<` and `>` with spaces around them, or `\lt`, `\gt` |
| `|x|` in a table | `\lvert x \rvert` (a bare `|` splits the cell) |

Commands made of letters (`\frac`, `\sum`, `\Gamma`, `\mathrm`, `\operatorname`) need no change.

### Style

- English, plain and factual, for a physicist who wants to know exactly what is computed. Short
  sentences; one idea per paragraph; no marketing words.
- Every page: what the method computes, the equations (with the conventions of
  [Conventions and units](content/conventions.md)), how the code solves them (algorithm, cost,
  stability, special cases), its accuracy and how it is checked (tests, golden cases, numbers),
  and where it lives in the code (crate, types, functions, linked to the API reference).
- Notation is shared by every page (`content/conventions.md`): `H`, `G = (E + i0⁺ − H − Σ)⁻¹`,
  `Σ`, `Γ = i(Σ − Σ†)`, `h_{00}`, `h_{01}`, `T(E)`, `G^<`, `f_p`, `μ_n`, `T_n`, `ψ`. A page that
  needs another symbol defines it where it first appears.
- Numbers quoted from the tests, the golden cases or the benchmarks say where they come from.
- References at the end of the page (authors, title, journal, year), and in
  `content/references.md`.

## Build and preview

```bash
docs/build.sh            # the site (Zola) and the API reference (rustdoc) into docs/public
zola --root docs serve   # live preview of the site alone at http://127.0.0.1:1111
docs/publish.sh          # upload docs/public to demaudio.com/doc/caroli (FTP_SERVER, FTP_USERNAME, FTP_PASSWORD)
```
