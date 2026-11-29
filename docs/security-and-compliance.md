# protee — security, supply chain and compliance

*A file to help assess protee. It describes a process, which holds from
one version to the next; the facts of each version are read from the
artifacts of its release (section 3).*

| Item | Value |
|---|---|
| Component | protee, a Python package of graph and operations research algorithms |
| Versions described | every version whose tag carries this file, as long as none of the changes of section 4 occurs; the history of the file (`git log -- docs/security-and-compliance.md`) shows when it changed, and why |
| Repository | <https://github.com/miki4iaml/protee> |
| Licence | BSD-3-Clause (code); MIT (embedded JavaScript); Licence Ouverte 2.0 (embedded value set) |
| Persistent identifier | concept DOI [10.5281/zenodo.24619907](https://doi.org/10.5281/zenodo.24619907) on Zenodo: it stands for all versions and resolves to the latest; each version from 0.2.0 has its own DOI, listed on that record |
| Vulnerability reporting | GitHub private reporting, see [`.github/SECURITY.md`](../.github/SECURITY.md) |

## 1. Purpose and method

This file is for those who must authorize the use of protee on a
laboratory network, in particular one without direct Internet access, and
for the users who prepare that request. It describes:
- how the component behaves when it runs;
- how it is developed, checked and published;
- how licences and the rights of sources are respected;
- the regulatory landmarks that apply;
- the known limits, and what remains for the user to do;
- the outlook, tied to the DevSecOps cycle.

It separates the process from the inventory of a version. The process
changes rarely, and only with one of the changes that section 4 lists.
The inventory of a version (the versions of its dependencies, their
licences one by one, its tests, its DOI) changes with each release: this
file does not copy it, but points to the artifact that holds it, produced
or attested with the release (section 3).

Each statement points to something that can be checked. Four levels of
evidence are told apart:
- **[public]**: anyone can check it, in the repository, on PyPI, on
  Zenodo or in the logs of continuous integration;
- **[administrator]**: a setting of the GitHub repository, visible to its
  administrator only, declared here by the maintainer;
- **[maintainer]**: a practice declared by the maintainer, with no public
  trace to check today;
- **[user]**: a check the user makes.

The file is neither a certification, nor an independent audit, nor legal
advice.

**Citing this file**: by its path in the repository at a given version
(file `docs/security-and-compliance.md` of the tag `vX.Y.Z`). A citation
then names a fixed text that can be checked.

## 2. Summary

| Area | Finding |
|---|---|
| Running | No network access, no telemetry, no file written unless the caller asks. Works entirely offline. One subprocess only: orthogonal edges are laid out by a child process of the same Python, without a shell. The methods backed by SciPy, which the caller names, run its compiled code in the same process, check its answers, and record it as their engine. The conversion of units (extra `units`) keeps no cache on disk, and refuses a conversion it cannot make exactly. |
| Input data | Graphs and node-link documents are data: checked against the format, never executed; the package uses neither `eval` nor `exec`. Texts drawn in SVG or HTML are escaped, and links that would open a script are dropped. An image given for the footer of a figure is embedded as an image, never linked. Rulebooks are read from TOML strictly. Results pickle, so that a worker process can return them; protee itself never loads a pickle. |
| Dependencies | Two runtime dependencies, NumPy and SciPy, under permissive licences; their wheels bundle compiled libraries, among them the GCC runtime (GPL with its runtime exception) and, on Linux and macOS, libquadmath (LGPL); SciPy includes the HiGHS solver (MIT). Optional extras: `viz` (pygraphviz, with its bundled Graphviz under EPL-2.0) and `units` (pint, pure Python, BSD-3-Clause). Section 5. |
| Approach | DevSecOps principles applied from planning to publication on PyPI, with the security means GitHub offers to public repositories (section 14). |
| Development | Protected branches, owner review, signed and verified commits, blocking automatic checks, code scanning (CodeQL), secret detection. |
| Publication | Built once, provenance (SLSA Build Level 2) and software bill of materials (SBOM) attested, published without a stored token after human approval, rehearsal on TestPyPI; each version archived on Zenodo with its own DOI since 0.2.0. |
| Licences and sources | Code BSD-3-Clause; embedded third-party files declared with their licences; embedded values taken from a public text, with its notice. |
| Regulation | No personal data processed; free software, not monetized; the right of rights holders to object is respected. |
| Main limits | One maintainer; version 0.x; no external audit; the compiled code of an external engine is checked through its answers, not reviewed. |

## 3. Where the facts of a version are

Each fact below changes with the releases. Its authoritative source is an
artifact of the version, at its tag `vX.Y.Z` or attested with it; this
file does not repeat it [public].

| Fact of a version | Authoritative source |
|---|---|
| Version and date | `pyproject.toml` and `CITATION.cff` at the tag; the GitHub release |
| What changed | the section of the version in `CHANGELOG.md`, which is also the notes of its GitHub release |
| Declared dependencies, their lower bounds, the extras | `pyproject.toml` at the tag (`dependencies`, `optional-dependencies`), and the metadata of the published wheel (`Requires-Dist`) |
| Versions resolved and tested, with their digests | `uv.lock` at the tag |
| Components of a version | the CycloneDX SBOM attested with its release: the runtime dependencies and those of the extras, with their versions and package URLs (section 8) |
| Licence of each dependency | the metadata of each package at that version (its PyPI page, the `License-Expression` or `License` field and the classifiers), and the licence files of its wheel, which also name the libraries the wheel bundles |
| Provenance of the published files | their provenance attestation, shown by PyPI (PEP 740) and checked with `gh attestation verify` (section 8) |
| DOI of a version | the Zenodo record of the concept DOI, which lists every archived version with its own DOI |
| Checks and tests run, their results, the coverage | `.pre-commit-config.yaml` and `.github/workflows/ci.yml` at the tag, and the logs of their run on the tagged commit (Actions tab of the repository) |
| Embedded third-party files | `src/protee/_assets/NOTICE.md` at the tag: versions, origin, SHA-256 digests as published and as shipped |
| Embedded value sets | `src/protee/constraints/data/` at the tag, each with its notice |
| Engine of a result | the field `engine` of the result, and the provenance record built from it (section 6) |

On the target workstation, the `.dist-info` folder of each installed
package holds its metadata and its licence files, readable offline.

## 4. When this page changes

This page changes when the process it describes changes, that is when a
version brings one of these changes:
1. a runtime dependency or an optional extra added or removed, or a
   change of licence category among them, including the libraries their
   wheels bundle and the code compiled into them;
2. a new external engine, or a new part of one that a method runs (as
   the methods of section 5 run parts of SciPy), or new embedded
   third-party code, such as a JavaScript file of the exploration page,
   or a change of licence of one; a new version of an embedded file,
   recorded in its notice, is not one;
3. a change to the release or CI workflows (a job, a step, a trigger, an
   environment, a permission, a required check) or to the checks and
   hooks; the update of a pinned action or of a tool's version is not
   one;
4. a change of the supported Python versions or operating systems;
5. a change of signing, publication or provenance (tags, releases,
   attestations, SBOM, PyPI, TestPyPI, Zenodo);
6. a new kind of data shipped in the package, or data from a new source;
7. a change to the behaviour that section 6 describes: network,
   processes, files written, inputs read, what pickles, what a result
   records;
8. a known limit lifted or found (section 12), or a checkpoint that
   changes state (section 13);
9. a change of the project's status (its maintainer, a monetization) or
   of the texts that section 11 cites.

A version that brings none of them needs no change to this page: its
facts are in the artifacts of section 3. The release procedure checks
these changes for each version ([`.github/CONTRIBUTING.md`](../.github/CONTRIBUTING.md),
section *Releasing*). Most of them show in the section of the version in
`CHANGELOG.md`, and in the difference since the previous tag, here
`vX.Y.Z`:

```
git diff --stat vX.Y.Z -- pyproject.toml .pre-commit-config.yaml .github/workflows .github/dependabot.yml scripts src/protee/_assets src/protee/constraints/data src/protee/schemas
```

## 5. Description of the component

protee is a Python package of graph and operations research algorithms
whose methods are chosen explicitly, compared, and backed by certificates
and diagnostics. It also turns requirements taken from a source into
traceable constraints on graphs, and derives the values these constraints
compare with from the description of a subject (technical sheets of
members, groups of members with their counts), each value with its trace.
It supports the Python versions that `requires-python` and the
classifiers of `pyproject.toml` declare, and is tested on Ubuntu and
Windows (section 7.2).

**Runtime dependencies** [public: `pyproject.toml`, `uv.lock`, metadata
of each package]: NumPy and SciPy, both under the BSD-3-Clause licence.
`pyproject.toml` declares lower bounds, not pinned versions, by a rule it
states beside them; `uv.lock` holds the versions tested; section 9
installs at locked versions. `import protee` imports neither of them: the
subpackages that use NumPy import it when they are first used, and SciPy
is imported at the first call of a method backed by it, never before.

Their binary wheels also bundle compiled libraries, which their licence
files declare (`LICENSE.txt` in the `.dist-info` folder of the installed
wheel): OpenBLAS (BSD-3-Clause), the LAPACK it contains
(BSD-3-Clause-Open-MPI) and the GCC runtime library (GPL-3.0-or-later WITH
GCC-exception-3.1); the wheels for Linux and macOS also declare
libquadmath (LGPL-2.1-or-later). These files were read on the wheels for
Windows (x86-64), Linux (manylinux x86-64) and macOS (ARM 64); the wheels
of other platforms were not.

SciPy also compiles into its wheels code from other projects, which its
source tree lists with their licences (`LICENSES_bundled.txt`), all
permissive: BSD, MIT, Boost, Apache-2.0 with the LLVM exception, the Qhull
licence. The licence file of its wheels does not repeat that list. HiGHS
is one of them: compiled into `scipy.optimize`, it is under the MIT
licence, as `LICENSES_bundled.txt` declares and as the compiled library
states in its own banner ("under MIT licence terms").

**What runs of SciPy** [public: `src/protee/_csgraph.py`,
`src/protee/flow/_highs.py`, `src/protee/flow/_assignment_lsa.py`,
[`docs/scale.md`](scale.md)]: only the methods backed by SciPy, which the
caller names; no method in pure Python calls it. The registry of each
module (`methods()`) lists every method with its guarantee, and the
domain of those backed by SciPy.

| Methods | SciPy functions | Compiled code that runs | Licence |
|---|---|---|---|
| `dijkstra_csgraph`, `dinic_csgraph`, `successive_shortest_paths_csgraph` | `scipy.sparse.csgraph` (`dijkstra`, `breadth_first_order`, `maximum_flow` by Dinic's algorithm) | SciPy's own | BSD-3-Clause |
| `highs` (minimum cost flow) | `scipy.optimize.linprog`, dual simplex (`highs-ds`) | HiGHS, compiled into SciPy | MIT |
| `jonker_volgenant` (assignment) | `scipy.optimize.linear_sum_assignment` | SciPy's own | BSD-3-Clause |

**Optional extras** [public: `pyproject.toml`, `uv.lock`, metadata of each
package]:
- `viz`: pygraphviz (BSD-3-Clause), for the SVG drawing and the
  exploration page. Its wheels bundle the Graphviz library and programs,
  under the Eclipse Public License 2.0 (text in the wheel,
  `LICENSE.graphviz`). On a platform without a wheel (its PyPI page lists
  those with one), pygraphviz builds from its source archive against a
  Graphviz installed on the workstation.
- `units`: pint (BSD-3-Clause), for the exact conversion of units in the
  derivations and the readable display of values. pint and the packages
  it requires are pure Python (`py3-none-any` wheels), under permissive
  licences (BSD, MIT, PSF-2.0). protee imports pint on first use, never
  on `import protee.constraints`, and creates its registry without a disk
  cache: it writes no file (section 6).

**Development dependencies** [public: `pyproject.toml`, group `dev`]: the
tools of the checks, the test oracles, and the type stubs of SciPy
(scipy-stubs, by the SciPy project, with optype and numpy-typing-compat,
all BSD-3-Clause). They run on contributors' workstations and in
continuous integration only: protee neither ships nor imports them, and
its SBOM leaves them out. Some are under copyleft licences (codespell,
GPL-2.0-only; Hypothesis, MPL-2.0); protee does not redistribute them.

**Embedded data** [public]:
- the JavaScript of the exploration page, cytoscape.js and
  cytoscape-expand-collapse (MIT), in `src/protee/_assets/`, whose
  `NOTICE.md` gives their versions, their origin and the SHA-256 digests
  of the files as published and as shipped;
- the JSON Schema of the exchange format `protee-node-link/0`
  (`src/protee/schemas/`), written by protee;
- a value set taken from a public text, the French order of 4 May 2006 on
  exceptional transport (`src/protee/constraints/data/`), reused under the
  Licence Ouverte 2.0, credited in the notice of the file.

## 6. Behaviour when running

**Network, processes, files** [public, checkable by reading the code in
`src/protee/`]:
- no network access: the package imports no network module
  (`urllib.parse`, which reads the links of a document, parses text
  only); the rule "works on an offline workstation" is part of the
  project's rules (`AGENTS.md`);
- one subprocess: the drawing calls the Graphviz library that pygraphviz
  loads into the same process, and never the Graphviz programs its wheels
  also contain, except for orthogonal edges (`splines="ortho"`). Their
  routing in Graphviz can stop the process that runs it, so
  `protee.viz.render_svg` lays them out in a child process of the same
  Python (`sys.executable -I`, its arguments as a list, no shell, the
  import path and the DOT text on its input), which writes the SVG; it
  raises an error if that child stops or cannot start, whatever the
  spelling of `ortho`;
- the methods backed by SciPy run its compiled code, and HiGHS for
  `highs`, in the same process, on arrays that protee builds from the
  caller's data. SciPy and NumPy import standard modules of their own,
  among them `socket` and `subprocess`; during these methods, they make
  no network connection, start no process and write no file, which
  Python's audit hooks (`sys.addaudithook`) can check;
- an image given as the footer of a figure (`render_svg(footer=...)`, or
  of the page, `render_html(footer=...)`) is bytes, never a file name or a
  URL: only a PNG or an SVG with a `viewBox` is read (an SVG with a
  DOCTYPE is refused), and it is embedded whole as an image (an `image`
  element in the SVG, an `img` element in the page, with a `data:` URI),
  which browsers draw without running its scripts or fetching anything;
- a formula shown in the exploration page (`render_html(math=...)`) is
  data, never markup: a tree checked in Python (eleven MathML elements of
  a closed list, no attribute; at most 4000 elements and texts, 20,000
  characters of text, 32 levels), then built by the page element by
  element (`createElementNS`), its texts as text nodes; the page script
  uses neither `innerHTML` nor `setAttribute`;
- the extra `units` [public: `src/protee/constraints/_units.py`]: pint is
  imported on first use, never by `import protee.constraints`, and a value
  already in the unit of its parameter never needs it; its registry is
  created once per process, under a lock, without a cache on disk
  (`cache_folder=None`), from the definitions shipped in pint's package:
  it writes no file and fetches nothing (pint and the packages it requires
  import no network module, checked in their sources when the extra was
  added). A conversion is exact, its factor a fraction recorded in the
  trace of the value; it is refused, rather than guessed, for a unit pint
  does not know, two units of different dimensions, an angle and a unit
  that is not one (a grade in % is the tangent of its angle), a factor
  that is not a rational number (pi, a root), a unit with an offset
  (`degC`) and a calendar convention (a year, a month);
- no telemetry and no data collection;
- no file written unless the caller asks: the writers of `protee.io`
  (`write_node_link`, `write_arcs_csv`, `write_dimacs_min`) write the file
  they are given; the drawing functions return text;
- embedded data is read only, through `importlib.resources`.

**Methods backed by SciPy** [public: [`docs/scale.md`](scale.md), the
registries (`methods()`), the tests]:
- **Named, never chosen silently.** The caller names the method; protee
  does not switch between a method in pure Python and one backed by
  SciPy behind the caller's back. The one fallback protee makes itself,
  the maximum flow that supports a minimum cost flow method, is recorded
  in the result (`Feasibility.method`).
- **Declared domain.** SciPy computes in 64-bit floats, or 32-bit ints
  for the maximum flow. Each method states its domain in its registry;
  numbers beyond it are refused with a `ValueError` that names a method
  in pure Python, which reads them exactly. No number is rounded
  silently.
- **Answers checked.** protee checks what SciPy returns: distances against
  every arc, the conservation of a flow and the value of its cut, every
  bound and conservation constraint and the complementary slackness for
  `highs`, each row once and no column beyond its capacity for
  `jonker_volgenant`, whose dual values protee recovers itself. An answer
  that fails a check raises a `RuntimeError`, never a wrong result.
- **Known defects guarded.** `scipy.sparse.csgraph.maximum_flow` computes
  in 32-bit ints without a check: beyond `2**31 - 1`, it returns a zero or
  a wrong flow without error, which is reported upstream
  ([scipy/scipy#26888](https://github.com/scipy/scipy/issues/26888));
  protee sums the capacities by pair of nodes, both directions together,
  and refuses a sum beyond that limit. `linear_sum_assignment`, given
  more rows than columns, assigns some rows only, without error: protee
  never gives it such a matrix. When several shortest paths are valid,
  SciPy's choice may vary with its version: protee keeps the distances,
  which are unique, and rebuilds a canonical tree.

**Results** [public: `src/protee/results.py`, [`docs/results.md`](results.md)]:
- every result carries the version of protee and a SHA-256 fingerprint of
  its inputs, its method and its parameters, computed on a canonical form,
  so that a replay that differs can be reported. A fingerprint identifies
  inputs; it is not a signature: anyone can compute it, and it proves
  neither the origin nor the integrity of a result exchanged between
  parties;
- the result of a method backed by SciPy records its engine in `engine`:
  `"scipy <version> (<system>, <architecture>)"`, SciPy's version, the
  operating system and the processor architecture of the process, and
  nothing else: no host name, user or path, nor how SciPy was built. A
  method in pure Python records `None`. `engine` is outside the
  fingerprint of the inputs; the provenance record of a result built from
  requirements (`protee.constraints.provenance`) keeps it, and reports a
  change of it;
- with the same installation of its engine, a method backed by SciPy
  gives the same result on the same inputs. Its status, its optimal value
  and its certificates of infeasibility and unboundedness never depend on
  the engine; a solution among several optima, and its dual values, may
  ([`docs/scale.md`](scale.md), *Determinism and the engine*);
- results, and the objects of the requirement chain that a worker process
  may return (value sets, requirement sets, resolved values, rows of the
  requirement table, reports of checks), pickle. protee itself never
  loads a pickle (the package does not import `pickle`); a pickle from an
  untrusted source must not be loaded, since unpickling can run code
  (Python documentation, module `pickle`).

**Input data** [public: `src/protee/io.py`, `src/protee/viz.py`,
`src/protee/constraints/`]:
- a node-link document is plain JSON data; `protee.io.check_node_link`
  lists its departures from the format, and the drawing refuses a document
  that does not follow it; the JSON Schema of the format allows a consumer
  to check a document without protee;
- `read_node_link` refuses the non-JSON tokens `NaN` and `Infinity`;
  `write_node_link` writes strict JSON;
- a rulebook and its values are read from TOML text (`tomllib`, from the
  standard library), strictly: an unknown or missing key is refused, and
  the notice of the source is required. A value is a number, a label or
  nothing (to be set): a NumPy number is kept as the Python number of the
  same value, any other type is refused, and so is NaN;
- the package contains no `eval` and no `exec`; no text of a document is
  executed;
- the texts of a document are escaped where they are drawn: quoted in the
  Graphviz DOT language, every `&` written `&amp;` so that a character
  reference is drawn as written and never decoded by the reader of the
  SVG (a character that XML cannot carry is refused), escaped in HTML, and
  every `<` escaped in the data of the exploration page, so that no text
  can close or comment out an element;
- a node's link is kept only for an `http`, `https` or `mailto` address
  or a link relative to the page, read as a browser reads it (character
  references decoded): a `javascript:` or `data:` address, or a link to
  another host without a scheme (`//host`, which a page opened from a
  file reads as `file://host`), is dropped from the SVG and from the
  page;
- the exploration page fetches nothing: it embeds its scripts and opens
  offline.

**Concurrency** [public]: no mutable global state, with one exception:
the unit registry of the extra `units`, created on first use, once per
process and under a lock, and never changed by protee; every call to pint
holds that lock. Reference data is immutable (frozen structures, read-only
arrays). A graph keeps what it computes on first demand (the fingerprint
of its structure, its array view for the methods backed by SciPy): read
only, and the same whichever call computes it.

## 7. Secure development: practices and checks (DevSecOps approach)

### 7.1 Change management

- **Protected branches** [administrator]: on `develop` and `main`,
  deletion and history rewriting are forbidden; every change goes through
  a pull request, up to date with its target branch; merged as one commit
  (squash) on `develop`, by a merge commit on `main`.
- **Checks required before merging** [administrator, public results]:
  quality (all the automatic checks of section 7.2, strict typing
  included), signatures, and the tests on every configuration of the
  matrix of continuous integration.
- **Owner review** [public: `.github/CODEOWNERS`]: changes to the
  workflows, the scripts, the configuration of the checks and the
  instruction files of coding agents need the maintainer's review.
- **Signed and verified commits** [administrator, checkable on each
  commit]: required on the protected branches; a check of continuous
  integration (`signatures`) also verifies each commit of a pull request,
  which the squash merge would hide.

### 7.2 Automatic checks

Run on each contributor's workstation before each commit, then replayed
identically in continuous integration [public:
`.pre-commit-config.yaml`, `.github/workflows/ci.yml`]:
- formatting, static analysis (ruff), strict typing (mypy), spelling
  (codespell);
- **secret detection** (gitleaks, private key detection);
- **security analysis of the GitHub Actions workflows** (zizmor);
- **integrity**: refusal of invisible or control characters, of
  unauthorized instruction files of coding agents and of files that must
  stay local (`scripts/check_integrity.py`);
- **confidentiality**: refusal of personal or internal data in files and
  commit messages (`scripts/check_anonymity.py`), and of metadata in
  images (`scripts/check_image_metadata.py`);
- format of commit messages (Conventional Commits, ASCII-only subject).

Continuous integration also checks that the lock file `uv.lock` matches
`pyproject.toml` [public: `.github/workflows/ci.yml`].

**Tests** [public]: run on the complete and blocking matrix, Ubuntu and
Windows for each supported Python version (`.github/workflows/ci.yml`),
including property-based tests (Hypothesis) and tests against independent
oracles (NetworkX, HiGHS, jsonschema, enumeration, the definitions of
units); a shared conformity suite runs every method of a problem, in pure
Python or backed by SciPy, on the same instances. Branch coverage is
measured, with a floor of 80 % required in each configuration. The number
of tests and the coverage of a version are in the logs of its run
(section 3).

### 7.3 Platform security

- **GitHub Actions pinned by digest** (commit SHA), not by a moving tag
  [public: workflows; administrator: pinning enforced by the repository];
  only actions from GitHub and verified creators are allowed
  [administrator].
- **Least privilege** [public: workflows; administrator]: read-only
  permissions by default, raised only in the job that needs them;
  workflows cannot approve a pull request.
- **No stored secret**: publication on PyPI authenticates with short-lived
  OIDC tokens [public: workflows].
- **Code scanning**: CodeQL (Python and GitHub Actions) [administrator,
  results in the Security tab].
- **Dependencies**: Dependabot alerts and security updates; version
  updates grouped and proposed seven days at the earliest after their
  release, so that a compromised version has more chances of being
  detected before it is adopted [public: `.github/dependabot.yml`].
  Dependabot does not watch the embedded JavaScript: the GitHub Advisory
  Database is checked for it before each release [public: release
  procedure in `.github/CONTRIBUTING.md`].
- **Secrets**: detection and push protection [administrator].
- **Vulnerabilities**: private reporting enabled, policy published
  [public: `.github/SECURITY.md`].

### 7.4 Coding agents

The project uses coding agents (artificial intelligence assistants). Every
contribution is reviewed and signed by a human, who answers for it. The
instruction files of these agents are treated as code: owner review,
integrity check, and contributions from others read as differences,
without running them in an environment where an agent works [public:
`.github/CONTRIBUTING.md`, section "Coding agents"].

## 8. Publication and provenance

[public: `.github/workflows/release.yml`, `.github/CONTRIBUTING.md`
(section "Releasing"), PyPI, TestPyPI, GitHub, Zenodo]
- Version tags (`v*`) are protected against deletion and modification;
  GitHub releases are immutable [administrator].
- Publication is triggered by a GitHub release, made from a version tag
  signed by the maintainer. The workflow checks that the tag matches the
  declared version, builds the package **once**, checks it
  (`twine check --strict`, no relative link left in its description) and
  publishes exactly the files it built.
- It produces two **signed attestations** (Sigstore) of the wheel and the
  source archive, with GitHub's artifact attestation actions: the
  provenance of the build and a software bill of materials (SBOM) in the
  CycloneDX format, written by `uv export --no-dev --all-extras` from
  `uv.lock`: the runtime dependencies and those of the optional extras.
  According to GitHub's documentation, a provenance attestation of this
  kind meets Build Level 2 of SLSA v1.0.
- Publication on PyPI goes through **Trusted Publishing** (OIDC, no stored
  token), after **human approval** of the protected environment `pypi`,
  reserved to the tags `v*`.
- A release can first be **rehearsed** on TestPyPI, with a unique
  development version (`X.Y.Z.devN`), without creating a release, and
  from the branch `develop` only (environment `testpypi`).
- PyPI shows the provenance attestation (PEP 740) of each published file;
  it names the repository `miki4iaml/protee`, the workflow `release.yml`
  and the environment `pypi`.
- From version 0.2.0 on, each GitHub release is archived on **Zenodo**
  with its own DOI. The concept DOI `10.5281/zenodo.24619907` stands for
  all versions, resolves to the latest, and lists the DOI of each.
  Version 0.1.0 is not archived on Zenodo.

**Verification** [user, on a connected workstation], `X.Y.Z` being the
version to check:

```
gh attestation verify protee-X.Y.Z-py3-none-any.whl --repo miki4iaml/protee
gh attestation verify protee-X.Y.Z-py3-none-any.whl --repo miki4iaml/protee --predicate-type https://cyclonedx.org/bom
```

The first command checks the provenance, the second the SBOM, which the
first does not check. The same commands verify the source archive
(`protee-X.Y.Z.tar.gz`). `gh attestation download`, with the same
arguments, saves the attestations for offline use; the SBOM is the
predicate of the attestation of type `https://cyclonedx.org/bom`.

## 9. Installation on a network without Internet access

A suggested procedure, to adapt to local rules [user], `X.Y.Z` being the
version to install:
1. On a connected workstation, download protee and its dependencies for
   the target platform (with the extra `viz` if the drawing is needed,
   `units` for the conversion of units):

   ```
   python -m pip download "protee[viz,units]==X.Y.Z" --dest packages --only-binary=:all:
   ```

   For another platform or Python version than the workstation's, give
   `--platform` and `--python-version`. pygraphviz publishes wheels for
   some platforms only (its PyPI page lists them); pint and the packages
   it requires publish pure Python wheels.
2. Verify the attestations of protee (section 8) and record the SHA-256
   digests of the downloaded files.
3. Transfer the files following the local procedure, after the required
   antivirus check.
4. On the target workstation, install without network access:

   ```
   python -m pip install --no-index --find-links packages "protee[viz,units]==X.Y.Z"
   ```

5. protee then works entirely offline, its exploration page included.

To lock versions and digests, steps 1 and 4 go through a requirements
file with digests (`--require-hashes`), written on the connected
workstation for the target platform, for instance with uv, from a file
`requirements.in` that holds the line `protee[viz,units]==X.Y.Z` (the
platform and Python version are examples):

```
uv pip compile requirements.in --generate-hashes --refresh-package protee --python-version 3.12 --python-platform x86_64-manylinux_2_28 --output-file requirements.txt
python -m pip download -r requirements.txt --require-hashes --only-binary=:all: --platform manylinux_2_28_x86_64 --python-version 3.12 --dest packages
```

then, on the target workstation:

```
python -m pip install --no-index --find-links packages --require-hashes -r requirements.txt
```

`--refresh-package protee` makes uv read the index again: just after a
publication, its cache may still hold the former index, without the new
version.

## 10. Licences, citations and rights of sources

- **Code**: BSD-3-Clause. Every source file carries its SPDX licence
  identifier [public].
- **Embedded third-party files** [public: `pyproject.toml`,
  `src/protee/_assets/NOTICE.md`, `src/protee/constraints/data/`]: the
  JavaScript of the exploration page (MIT) and the value set reused under
  the Licence Ouverte 2.0. The licence expression of the package declares
  them all (`BSD-3-Clause AND MIT AND etalab-2.0`). The texts of the MIT
  licences ship in the package; the Licence Ouverte 2.0 asks for the
  source to be acknowledged, which the notice of the value set does.
- **Runtime dependencies**: NumPy and SciPy (BSD-3-Clause), the libraries
  their wheels bundle, and the code SciPy compiles in, HiGHS (MIT) among
  it (section 5). protee does not redistribute them: the user installs
  them with protee.
- **Optional extra `viz`**: pygraphviz (BSD-3-Clause) and the Graphviz it
  bundles (Eclipse Public License 2.0). protee does not redistribute
  Graphviz: the user installs it with pygraphviz.
- **Optional extra `units`**: pint (BSD-3-Clause) and the packages it
  requires, under permissive licences (BSD, MIT, PSF-2.0); the licence of
  each, at a given version, is in its metadata (section 3).
- **Development dependencies**: neither shipped nor imported by protee
  (section 5).
- **Traceability of requirements** [public: `protee.constraints`]: each
  requirement keeps its source (document, edition, paragraph); each value
  keeps its origin, its rulebook, its edition and its precedence; each
  derived value keeps its derivation (the rule, the members that fix it,
  every input with its source and state, the assumptions, the conversions
  with their exact factors); each result records its provenance (method,
  parameters, version, external engine if any, digests of its inputs, and
  the derivations of the values it used).
- **Citing protee**: `CITATION.cff` [public], which gives the concept DOI
  `10.5281/zenodo.24619907`, standing for all versions; each version from
  0.2.0 has its own DOI (section 8).
- **Rights of source documents** [maintainer]:
  - standards under licence (ISO, AFNOR) are for internal use only: never
    reproduced, never published;
  - the package ships only value sets taken from public texts, each with
    its notice; no source document is redistributed, neither in the
    repository nor in the package [public, checkable by the content of
    the repository and of the package];
  - before a document is analysed, a clause forbidding its processing by
    artificial intelligence is looked for; a document that carries one is
    not analysed;
  - protections against robots and paid access are never bypassed.
- **Personal data**: none collected; automatic checks keep personal or
  internal data out of the repository (section 7.2).

## 11. Regulatory landmarks

These landmarks inform the assessment of an organization; they are not
legal advice.

- **Data protection (GDPR)**: protee collects, transmits and keeps no
  personal data. It therefore performs no processing within the meaning of
  Regulation (EU) 2016/679; the data a user gives it stay under that
  user's responsibility.
- **Cyber Resilience Act** (Regulation (EU) 2024/2847): it targets products
  made available on the market, that is supplied in the course of a
  commercial activity (recital 18). Its article 14 (reporting obligations)
  applies since 11 September 2026, its other provisions from 11 December
  2027 (article 71, paragraph 2). According to the text:
  - supplying free software that its manufacturer does not monetize is not
    a commercial activity (recital 18);
  - hosting it in an open repository or a package manager is not, in
    itself, making it available on the market (recital 20);
  - the status of open-source software steward is reserved to legal
    persons (article 3, point 14).

  protee, supplied free of charge by a natural person, is therefore, on
  this reading, outside the scope of these obligations. A manufacturer who
  integrates protee into a product placed on the market exercises due
  diligence on this component (article 13, paragraph 5) and reports its
  vulnerabilities to its maintainer (article 13, paragraph 6). The SBOM,
  the attestations and the reporting policy (`.github/SECURITY.md`) make
  this diligence easier. protee also applies several practices the
  regulation expects from manufacturers: a vulnerability handling policy,
  an SBOM, security updates.
- **Text and data mining**: Directive (EU) 2019/790 (article 4),
  transposed in article L. 122-5-3 of the French intellectual property
  code, lets rights holders object to the mining of their works; under
  article R. 122-28 of the same code, the objection need not be reasoned
  and may be expressed by any means. Checking for prohibition clauses
  before an analysis (section 10) respects this right to object.
- **Licences**: the BSD-3-Clause and MIT licences allow use, modification
  and redistribution, including internally, provided the copyright notice
  and the licence are kept; so does the PSF-2.0 licence of
  typing-extensions, required by pint, which also asks for a brief
  summary of the changes in a derived work made available to others; the
  Licence Ouverte 2.0 allows reuse provided the source is acknowledged.
  The other permissive licences of the code SciPy compiles in (section 5)
  likewise allow use; their conditions apply to whoever redistributes
  that code. The Eclipse Public License 2.0 of Graphviz, in the optional
  extra, and the LGPL-2.1-or-later of libquadmath, bundled in some wheels
  of NumPy and SciPy, are weak copyleft licences: they constrain whoever
  redistributes these libraries, not their use. The GCC runtime library
  bundled in those wheels is under the GPL with the GCC Runtime Library
  Exception, whose stated purpose is to allow programs under other
  licences, proprietary ones included, to use it.

## 12. Known limits and open points

- **One maintainer.** The continuity of the project and the time to fix
  rest on one person; acknowledging a report within seven days is a
  target, not a contractual commitment (`.github/SECURITY.md`).
- **Version 0.x.** The public interface is not yet stable; only the latest
  published version receives security fixes.
- **No independent audit** of security or code has been carried out.
- **No standardized assessment published** (OpenSSF Scorecard, OpenSSF
  Best Practices badge).
- **SLSA**: Build Level 3 would need an isolated build in a reusable
  workflow; it is not targeted today.
- **Binary reproducibility** of the build is not checked. The SVG drawings
  are identical for the same document, the same versions and the same
  fonts: Graphviz measures text with the fonts of the workstation.
- **SBOM**: attested on GitHub, it is not published on PyPI, which accepts
  only two attestation predicates (SLSA Provenance and PyPI Publish, both
  published for protee), not a CycloneDX SBOM; it is fetched and verified
  with `gh attestation download` and `gh attestation verify` (section 8),
  and the releases being immutable, it is not attached to them either. It
  lists the runtime dependencies and those of the optional extras (since
  0.4.0; up to 0.3.0, the runtime ones only), with their versions and
  package URLs, but neither which are optional (`pyproject.toml` tells),
  nor their licences (the metadata of each package, section 3), nor the
  libraries their wheels bundle and the code SciPy compiles in
  (section 5).
- **External engine.** The methods backed by SciPy run compiled code that
  protee neither builds nor reviews: SciPy's, and the HiGHS it includes.
  protee checks their answers and guards the known defects (section 6),
  not their code. `engine` records SciPy's version, the operating system
  and the architecture, not the build (its linear algebra library, its
  compiler): a solution among several optima may change with any of
  them. `dinic_csgraph` keeps a domain of 32-bit sums of capacities,
  since SciPy does not check its own overflow (reported upstream,
  section 6).
- **Scale.** No method stops on a clock (a work limit, where a method has
  one, is a counter): bounding the time is up to the caller. Some
  diagnostics and checks are out of reach on large networks
  ([`docs/scale.md`](scale.md), *Out of reach at scale*).
- **Versions of dependencies**: the package declares lower bounds; locking
  versions and digests is up to the user (section 9).
- **Verifying attestations** needs network access; it is done on a
  connected workstation, before the transfer.
- **No lint rule forbids `eval` or `exec`** in the package: their absence
  is checked by reading the code, not enforced by a blocking rule.
- **Embedded JavaScript**: Dependabot does not watch it; the advisories are
  checked by hand before each release.
- **No fuzzing** of the readers of the formats; property-based tests cover
  the writing and reading of node-link documents, not arbitrary input.
- **Rights of sources**: the practices of section 10 marked [maintainer]
  are not yet written in the public rules of the project
  (`.github/CONTRIBUTING.md`), where they would become checkable and
  binding on contributors.

## 13. Checklist

| # | Checkpoint | State | Where to check |
|---|---|---|---|
| 1 | Code licence compatible with the intended use | Done (BSD-3-Clause) | `LICENSE` |
| 2 | Licences of embedded data and dependencies identified | Done | `pyproject.toml`, `NOTICE.md`, sections 3 and 5 |
| 3 | No network access or telemetry when running | Done | Source code, section 6 |
| 4 | No execution of supplied text (`eval`, `exec`) | Done, by code reading | Source code, section 6 |
| 5 | No personal data processed | Done | Sections 6 and 11 |
| 6 | Protected branches, review and signed commits | Done | Commit history, section 7.1 |
| 7 | Blocking automatic checks and tests | Done | Logs of continuous integration |
| 8 | Secret detection, code scanning | Done | `.pre-commit-config.yaml`, Security tab |
| 9 | Pinned actions, least privilege | Done | `.github/workflows/` |
| 10 | Attested publication (SLSA Build Level 2), without a stored token | Done | `release.yml`, PyPI, `gh attestation verify` |
| 11 | Vulnerability reporting policy | Done | `.github/SECURITY.md` |
| 12 | Sources of requirements and values traced | Done | `protee.constraints`, embedded value set |
| 13 | Texts drawn in SVG or HTML escaped, script links dropped | Done | `src/protee/viz.py`, tests |
| 14 | Rules on the rights of sources written and public | To do | Section 12 |
| 15 | Blocking rule against `eval` and `exec` | To do | Section 12 |
| 16 | Attestation checked before transfer | Up to the user | Section 8 |
| 17 | Versions and digests locked at installation | Up to the user | Section 9 |
| 18 | Independent audit | To do | — |
| 19 | OpenSSF assessment published | To do | — |
| 20 | Binary reproducibility checked, SLSA Build Level 3 | To do | — |
| 21 | Continuity beyond one maintainer | To do | — |
| 22 | Fuzzing of the format readers | To do | Section 12 |
| 23 | SBOM published on PyPI | To do | Section 12 |
| 24 | Persistent identifier (DOI) for each version | Done from 0.2.0 (0.1.0 not archived) | `CITATION.cff`, Zenodo, section 8 |
| 25 | External engine named by the caller, its domain guarded, its answers checked, recorded in results | Done | `docs/scale.md`, section 6 |

## 14. Outlook and DevSecOps principles

The DevSecOps approach builds security into each stage of the software
life cycle, automates it, and shares its responsibility between those who
develop the software and those who operate it. protee applies it to the
stages it controls, from planning to publication on PyPI, its only channel
of distribution of the package today (Zenodo archives the source of each
release since 0.2.0). Deployment and operation take place in the user's
information system: the project contributes what it supplies (offline
operation, attestations, SBOM, installation procedure), without
controlling them.

The project uses for this the security means GitHub offers free of charge
to public repositories: protection rules for branches and tags, CodeQL
code scanning, secret detection and push protection, Dependabot alerts
and updates, private vulnerability reporting, protected environments, OIDC
tokens, artifact attestations and immutable releases.

The project will keep following DevSecOps principles and good practices.
Any change to its chain that section 4 lists will be described in this
file, versioned with the code, whose history dates it. This is an
intention of the maintainer, not a contractual commitment.

The table below ties each checkpoint of section 13 to a stage of the
DevOps cycle, and to the corresponding practices of the NIST SSDF
(SP 800-218, version 1.1). A checkpoint may belong to several stages.

| Stage | Contribution of protee | Done | To do | Up to the user | SSDF practices |
|---|---|---|---|---|---|
| Plan | Project rules, offline operation required, dependencies under identified open licences | 1, 2, 12 | 14, 21 | — | PO.1, PO.2, PW.4 |
| Code | No execution of supplied text, escaping of drawn texts, answers of external engines checked, owner review, signed commits, checks before commit | 3, 4, 5, 6, 8, 13, 25 | 15 | — | PS.1, PW.1, PW.4, PW.5, PW.7 |
| Build | Pinned actions, least privilege, built once | 9 | 20 | — | PO.3, PO.5, PW.6 |
| Test | Blocking checks and tests on every configuration of the matrix, oracles, CodeQL | 7, 8 | 18, 22 | — | PO.4, PW.7, PW.8 |
| Release | Attestations, Trusted Publishing, human approval, rehearsal, immutable releases, archives with a DOI | 10, 24 | 23 | — | PS.2, PS.3 |
| Deploy | Offline installation procedure (section 9) | — | — | 16, 17 | PS.2, PW.4 (user side) |
| Operate | Offline operation, without network, telemetry or personal data; engine recorded in results | 3, 5, 25 | — | — | PW.9 |
| Monitor | Dependabot, CodeQL, private vulnerability reporting, advisories of embedded JavaScript checked | 11 | 19 | — | RV.1, RV.2 |

Checkpoints 1, 12 and 14 (licences, traceability of requirements, rights
of sources) belong to legal compliance and scientific integrity; the SSDF
does not cover them.

**Outlook.** Integrating protee into an information system run with
DevOps (containers, orchestration, continuous deployment, central
management of secrets) is the organization's business. The published
attestations and SBOM can feed the verification of components when
images are built. The project publishes no container image today.

## References

- Scientific Python, SPEC 8, *Securing the Release Process*:
  <https://scientific-python.org/specs/spec-0008/>.
- GitHub, *Using artifact attestations to establish provenance for
  builds* (SLSA v1.0 Build Level 2):
  <https://docs.github.com/en/actions/security-guides/using-artifact-attestations-to-establish-provenance-for-builds>.
- PEP 740, *Index support for digital attestations*.
- NIST SP 800-218, *Secure Software Development Framework (SSDF)
  Version 1.1*, February 2022: <https://csrc.nist.gov/pubs/sp/800/218/final>.
- Regulation (EU) 2024/2847 (Cyber Resilience Act), OJ L of 20 November
  2024: <http://data.europa.eu/eli/reg/2024/2847/oj>; recitals 18 to 20,
  articles 3, 13, 14, 24 and 71.
- European Commission, *Cyber Resilience Act — open source*:
  <https://digital-strategy.ec.europa.eu/en/policies/cra-open-source>.
- Regulation (EU) 2016/679 (GDPR); Directive (EU) 2019/790, article 4;
  French intellectual property code, articles L. 122-5-3 and R. 122-28.
- Etalab, Licence Ouverte 2.0 (SPDX `etalab-2.0`):
  <https://spdx.org/licenses/etalab-2.0.html>.
- GNU, *GCC Runtime Library Exception*, version 3.1:
  <https://www.gnu.org/licenses/gcc-exception-3.1.html>.
- SciPy, licences of the code compiled into its wheels,
  `LICENSES_bundled.txt` of its source tree:
  <https://github.com/scipy/scipy/blob/main/LICENSES_bundled.txt>.
- HiGHS, linear optimization software (MIT licence): <https://highs.dev/>.
- Python documentation, module `pickle` ("The pickle module is not
  secure. Only unpickle data you trust."):
  <https://docs.python.org/3/library/pickle.html>.
- Python documentation, audit events (`sys.addaudithook`):
  <https://docs.python.org/3/library/audit_events.html>.
- Security policy of the project: `.github/SECURITY.md`.
- Rules of the project: `AGENTS.md`, `.github/CONTRIBUTING.md`.
