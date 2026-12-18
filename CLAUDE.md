# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

MyESL2 (My Evolutionary Sparse Learning 2) is a C++20 tool for sparse regression-based classification on genomic data. It supports FASTA alignment inputs (nucleotide/protein) and tabular numeric inputs, and is designed for comparative genomic analysis across any set of organisms.

## Building the Project

### Windows with Visual Studio

First, set up the Visual Studio environment (required for CMake):

```cmd
"D:\programs\Microsoft Visual Studio\VC\Auxiliary\Build\vcvars64.bat"
```

Then build:

```cmd
mkdir build
cd build
cmake ..
cmake --build .
```

Or use the Visual Studio generator:

```cmd
cmake -G "Visual Studio 17 2022" -A x64 -S . -B build
cmake --build build --config Release
```

The executable will be in `build\bin\myesl2.exe`.

### Running

```cmd
.\build\bin\myesl2.exe
```

Or from the build directory:

```cmd
cd build\bin
myesl2.exe
```

## Project Structure

```
.
├── src/              Source files
├── include/          Header files
├── Fungi_data/       Example data (fungal FASTA alignments and labels)
├── build/            Build output (generated, in .gitignore)
├── CMakeLists.txt    CMake build configuration
└── CLAUDE.md         This file
```

## Data Structure

### Fungi_data/

The main data directory containing:

- **A_B_Hyp.txt**: Species labels file mapping 50 fungal species (example dataset) to binary classifications (-1 or 1). First 40 species are labeled -1, last 10 are labeled 1.

- **aln.txt**: List of paths to all ~960 BUSCO protein alignment files

- **aln_200.txt**: Subset listing 200 alignment files (likely for testing or quick analysis)

- **aln/**: Directory containing ~960 BUSCO (Benchmarking Universal Single-Copy Orthologs) protein multiple sequence alignment files in FASTA format. Each file:
  - Named as `BUSCOfEOG[ID].domain.aa.aln.trimmed.fasta`
  - Contains aligned protein sequences from multiple species (fungal example dataset)
  - Sequences are conserved single-copy orthologs across the species
  - Pre-aligned and trimmed for quality

## Working with the Data

The example alignment files are protein sequences in FASTA format where each species has one sequence per file. Species names match those in A_B_Hyp.txt. MyESL2 supports any genomic dataset in this format (not limited to fungi).

## Modes

MyESL2 has six main commands: `train`, `evaluate`, `drphylo`, `aim`, `psc`, and `visualize`.

### PSC (Paired Species Contrast)

The `psc` mode detects molecular convergence across species using paired species contrasts. It takes FASTA alignments directly (not PFF) and performs gap cancellation, in-memory feature encoding, sparse group lasso training, and cross-combo gene ranking aggregation.

Key files:
- `include/pipeline_psc.hpp` - Types and `run_psc()` declaration
- `src/pipeline_psc.cpp` - Full PSC pipeline implementation
- `include/encoder.hpp` - `encode_raw_sequences()` for in-memory encoding (used by PSC)

PSC reuses the existing solver (`regression::createRegressionAnalysis`) and newick tree parser (`newick.hpp`) without modifications.

### VCF input (`--datatype vcf`)

VCF genotypes are read directly into the feature matrix, skipping any FASTA
intermediate — which matters because a FASTA character cannot represent a
heterozygote, while the `arma::fmat` feature matrix holds fractional values.

Architecture: VCF reuses the **numeric** (float-matrix) path, not the FASTA path.

- `src/vcf_parser.cpp` / `include/vcf_parser.hpp` — parses `.vcf`/`.vcf.gz`
  (zlib `gzopen`, which also reads uncompressed input), applies the het-mode
  dosage rule, and writes a `.vnf` cache.
- `.vnf` uses the **PNF on-disk layout** (`include/pnf_format.hpp`) so
  `numeric::read_pnf_metadata` / `read_pnf_data` are reused verbatim; the
  distinct extension only prevents cache collisions with `.pnf`. Tabular input
  is written by `numeric::write_pnf()`. VCF is read twice: pass 1 collects the
  labels for the header, pass 2 streams each column to `numeric::PnfColumnWriter`,
  so conversion holds the labels and a 16 MiB block, never the genotype matrix.
- `pipeline_encode.cpp` — the numeric branch condition is
  `datatype == "numeric" || datatype == "vcf"`; VCF adds an allele-column filter
  (carrier counts, monomorphic sites, `--drop-major-allele`) that runs *after*
  sample selection, mirroring `encoder.cpp:364-387`.
- `evaluate` works because its numeric branch resolves features **by label name**
  (`pipeline_evaluate.cpp:210-228`), unlike the FASTA branch's single-char allele
  comparison — which is also why multi-character alleles (indels, `<DEL>`) work.

Feature labels are `{stem}_{chrom}:{pos}_{allele}`. **Do not parse these with the
FASTA `rfind('_')`-twice parser** — chromosome names contain underscores
(`chr1_KI270706v1_random`) and it would mis-split the stem. Use the
longest-stem-prefix match plus a split at the final `_` (`split_vcf_label` in
`pipeline_train.cpp`). Position tokens are sorted via `pss_pos_key()`, since
`chr1:100` is not parseable by `stoul`.

`--het-mode dosage|presence|alt-dominant` (default `dosage`) controls heterozygote
weighting. It is persisted in three places, all of which must stay in sync:
`preprocess_config` (so encode agrees), the `.vnf` header's `het_mode` key (so a
stale cache is re-converted), and `vcf_encoding.txt` beside the model (so evaluate
re-encodes identically). `pipeline_utils::input_stem()` strips a trailing `.gz`
so `sample.vcf.gz` and `sample.vcf` share the gene name `sample`.

Not supported for VCF: `--minor-column` / `--tiered-minor-col` (rejected with an
error), `psc` mode, and multiallelic sites split across records (rejected;
merge with `bcftools norm -m+any`).

### Encoding Options

- `--minor-column`: Adds a per-gene binary summary column (`{stem}_minor`) indicating whether each species has any non-major allele in that gene. Writes `minor_alleles.txt` listing which feature labels are minor alleles, used by evaluate to reconstitute the column for new species.
- `--tiered-minor-col`: Adds up to 4 per-gene binary columns (`{stem}_tminor_Xpct`) at frequency thresholds 0%, 0.1%, 1%, and 5%. A tier column is 1 if the species has any minor allele at any position in the gene whose per-position frequency exceeds the threshold. Writes `tiered_minor_alleles.txt` (stem, pos, allele, freq). Mutually exclusive with `--minor-column`. Evaluate uses `--tiered-minor-alleles <file>` to locate the auxiliary file.
- `--drop-major-allele`: Excludes the most frequent allele column from FASTA encoding.
- `--auto-bit-ct X`: Sets `min_minor = ceil(X% × minority_class_size)`.

### Grid-Loop Threading (train / drphylo / aim / adaptive)

`--threads N` (default: every core the process may use, `TrainOptions::threads = 0`; `pipeline_utils::available_cores()` counts the Linux affinity mask, so `taskset`, Slurm and cpusets limit it, but not a CPU quota) parallelises the lambda grid solver loop in addition to preprocessing/encoding (previously only the preprocess phase was threaded). Train runs no more grid workers than encode's memory model found fit `--max-mem` (`EncodeResult::solver_threads`). The `--min-groups` skip-ahead ratchet is disabled while the parallel loop runs (the ratchet relies on sequential gene-count ordering). Pass `--prune-skipped-lambda` to replay the skip-ahead logic after the parallel loop finishes, deleting the contents of `lambda_<idx>/` directories that a single-threaded run would have skipped (the dirs are preserved as sentinels for drphylo aggregation). Without `--threads` the prune is implied, so a default run (drphylo's `--min-groups 3` included) keeps the sequential run's models; it still solves the points the sequential run would skip. The path (sequential or parallel) follows the threads asked for; a `--max-mem` cut lowers only the worker count, so the models never depend on `--max-mem`. Grid-loop parallelism is disabled when `--nfolds > 0`. OpenBLAS runs on one thread, so fp32 results never depend on `--threads` or the core count (`include/blas_threads.hpp`): `main()` sets it unless `OPENBLAS_NUM_THREADS`, `GOTO_NUM_THREADS` or `OMP_NUM_THREADS` is set, and the parallel grid holds one thread per worker whatever the environment says (`GridBlasThreads`), so only the sequential path can use an environment's count. The bundled Linux and Windows OpenBLAS keep one count per process; the macOS one is an OpenMP build that reads the calling thread's OpenMP count, so the main thread and each worker also set their own (`single_on_this_thread()`). `psc` has its own independent grid-loop threading, and uses the same guard.

### Lambda grid (train / drphylo / aim / adaptive)

- Every lambda value reaching these paths must lie in the open interval `(0,1)`. Values from `--lambda`, `--lambda-file`, or any `--lambda-grid` sweep that fall outside (including the boundary values `0` and `1`) raise an error before any solving happens.
- `--use-logspace` replaces a `--lambda-grid` linear sweep with `λ_i = vmin × (vmax_eff/vmin)^(i/(N-1))`, where `vmax_eff` is the largest sweep value strictly `< vmax` and `< 1` (i.e. anchored to the largest *valid* point the linear sweep would have produced, not to `vmax` itself). Applies only to `--lambda-grid` — `--lambda-file` and single-`--lambda` values pass through verbatim. PSC has its own independent `--use-logspace` with different anchor semantics (uses `--initial-lambda*` / `--final-lambda*`).

### Group penalty (train / drphylo / aim)

PSC's group-penalty system (`std`/`sqrt`/`linear`/`median`) is shared with these commands via `include/group_penalty.hpp`. Flags: `--group-penalty-type` (default `std` = `sqrt(feature_count)`, preserves prior behavior), `--initial-gp-value` / `--final-gp-value` / `--gp-step` (used by the `linear` mode to drive a penalty sweep). When the type is anything other than `std`, or when more than one penalty term is produced, the lambda subdirs are nested one level deeper under `penalty_<N>/` and `gss_median.txt` / `bss_median.txt` / `pss_median.txt` are written inside each penalty dir. Adaptive sparsification forwards these flags through `TrainOptions` automatically.

### PSC inputs and outputs (additions)

- `--alignments-list <file>`: list file specifying overlapping groups of alignments (one group per line, comma-separated paths relative to `alignments_dir`). Required for the olsg solvers when groups have >1 entry; resolved field array is written to `<output_dir>/<base>_field.csv` and injected via `params["field"]` (does not overwrite a user-supplied `--param field=`). Without the flag, the legacy directory-enumeration path is preserved byte-for-byte.
- `--dump-weights`: opt-in TSV dump of the full feature-weight vector from every solver call to `<output_dir>/[combo_N/][penalty_P/]lambda_L/weights.tsv`. The `combo_N/` and `penalty_P/` layers are skipped when there is only one combo or only one penalty term. Each worker writes a unique leaf file, so the parallel grid path needs no additional synchronization.

### Virtual-expansion overlap methods (ol_sg_lasso_*)

The `ol_sg_lasso_logisticr` / `ol_sg_lasso_leastr` solvers return an F-length parameter vector where F = expanded-field length (one entry per (feature, group) pair). The original feature count n ≤ F whenever any feature appears in more than one group.

- **PSC** (`pipeline_psc.cpp:1799-1855`): keeps the un-aggregated `params` vector for gene_gss / selected_sites computation (so reporting matches train's `sum_j |beta_j|`), and separately sums the expanded copies into an original-feature `result.beta` for predictions and dump-weights. Sum (not max) preserves the model's prediction since each expanded copy multiplies the same input column: `(sum_j beta_j) * x[i]`.
- **Train/drphylo/aim/adaptive** (`pipeline_train.cpp:738-745`): write `weights.txt` (one row per expanded copy via `expanded.map`) plus `weights_grouped.txt` (same rows with a Group column). No in-place aggregation — duplicate-label rows are emitted and downstream consumers sum at read time. `expanded.map` and its labels are built once, before the grid loop; workers only read them (building the file per model raced).
- **Evaluate** (`pipeline_evaluate.cpp`): FASTA branch prefers `weights_grouped.txt` and accumulates via `+=` at scoring time (line 577-578). Numeric branch uses `raw_weights[label] += w` to accumulate (line 119).

Per-gene significance reporting (`gene_gss`) is `sum_j |beta_j|` over expanded copies in both PSC and train — same value in both paths.

### Feature matrix storage (train / drphylo / aim)

The solvers read the feature matrix only through `fm::FeatureMatrix::multiply` (A·x and Aᵀ·r), declared in `include/feature_matrix.hpp`. Keep it that way: everything else reads cells through `value()` / `column()`, including CV held-out predictions, `--write-features` and the normalization fit (`fm::fit_normalization`). CV folds and class balancing use `subset_rows()`.

- **`DenseMatrix<float|double>`** makes the same `cblas_?gemv` call the solvers made before, so dense output is byte-identical to earlier versions. Encode builds, normalizes and balances in float. An fp64 run then converts once, at the end of encode (`fm::in_precision`), not per solver call.
- **`PackedMatrix`** (`include/packed_matrix.hpp`, `src/packed_matrix.cpp`) stores 2-bit codes, 4 rows per byte, column by column, with a matrix-wide table of up to four values (`values[0] = 0`).
  - Normalization is stored as parameters and applied through `feature_normalize::value` in a per-column lookup, so every decoded cell is bit-identical to the dense cell.
  - Products decode 256-column tiles into a `thread_local` scratch and call gemv. Aᵀ·r matches dense bit for bit; A·x can differ in the last bits once a matrix has more than one tile.
- **Encode:**
  - FASTA pass 2 writes through `encoder::CellSink`, dense or packed. Columns never share a byte, so concurrent genes need no locking.
  - VCF packs from its read columns when `fm::packed_value_table` fits every genotype value.
  - With `--feature-normalize`, the cells of a sample missing from a numeric/VCF file hold NaN until normalized: `fm::fit_normalization` leaves them out and `feature_normalize::value` maps them to 0 (the column mean), so they add nothing, as in evaluate. Packed codes cannot tell them from genotype 0, so such a VCF run stays dense. Without normalization they are 0, as before.
  - Numeric is always dense.
- **`--matrix-storage auto|dense|packed`.** `auto` (the default) stores dense when the run fits `--max-mem`, else packed. The decision comes from `include/memory_model.hpp`, which encode and adaptive sparsification share. Its estimate is the larger of two peaks:
  - the encode peak: the matrix being built, each FASTA worker's raw alignment (`encode_scratch`), numeric/VCF columns until assembly, the class-balanced copy and the fp64 conversion. `choose()` also returns the encode worker count and the solver thread count: the most of each that fit, workers checked before pass 1 and again before pass 2. Workers move only the encode peak and threads only the train peak. `auto` cuts threads only when neither storage fits with all of them, then takes whichever fits more. When nothing fits on one worker and one thread, `--param disable_mc=1` keeps every worker and thread, while adaptive's own encodes (`shrink_workers_over_budget`) run as few as keep the overshoot smallest. The solver thread count asked for is `EncodeOptions::solver_threads` (train's `--threads`) capped at `lambda_count` (`lambda_pair_count()`, which expands grids with train's own `lambda_sweep()`). Adaptive reserves one alignment buffer per combo and for the final list, never one per thread. It sizes combos for the exploration grid (its point count, up to `--threads` solver threads, no folds), so its chunking depends on `--threads`; it sizes the final list for the run's own lambdas and folds on one solver thread, so threads are cut before genes are dropped. It leaves out a gene that cannot fit on its own, and refuses when none can;
  - the train peak: the matrix, the label map (sized from the mean label length), the overlap field and `ol_sg_lasso`'s expanded labels, per-thread solver vectors by method (`coef_vectors`), the packed decode tile and a CV fold's matrix.

  When you change solver working vectors or encode buffers, update the model and its calibration comment.
- **glibc mmap threshold:** `main()` fixes it at 1 MiB (`mallopt(M_MMAP_THRESHOLD)`). Left dynamic, it rises after the first large free, and worker threads' solver vectors and alignment buffers then stay resident in their arenas, which `malloc_trim` cannot shrink. Measurements that predate the fix count that retention. Code that allocates large scratch per call in a hot loop now maps and faults it in every time: keep such buffers for the whole solve, as `overlapping()` does with `OverlappingWorkspace`, and pass them on as `__restrict` parameters: the compiler knows a fresh `malloc()` aliases nothing, and loses that for pointers into a kept buffer. The threshold only governs growing the heap: once it holds large free regions (a combo, clade or AIM iteration after the first), glibc places a matrix there, and its pages stay resident after it is freed until `release_freed_heap()`. Call it after a large object is destroyed (adaptive scopes each combo's encode and train in a block for this), not while it is still alive.
- **Resume:** `identity.matrix_storage` records the request and is checked before encode. `encoded.matrix_storage` records what `auto` resolved to; it belongs to the `encoded.*` key class, which is checked only after encode. `auto` and the storage it resolved to count as the same request (`run_manifest::same_storage_request`). Manifests without the keys count as `auto` resolved to dense.
- **Verifying a change:**
  - Dense output must stay byte-identical.
  - Packed `--write-features` must equal dense.
  - fp64 packed weights match dense to about 1e-16.
  - fp32 packed can drift on rounding-sensitive fits about as much as dense does between `OPENBLAS_NUM_THREADS` settings.
- **PSC** wraps its per-combo matrix with `fm::make_dense` and never packs.
- **The overlap field** is a 0-based `regression::Field` (`std::vector<int32_t>`). It is loaded once per run by `regression::load_field` and shared by every solver call. The solver wrapper validates every index and group range.

## Code Architecture

### PFF (Parsed FASTA File) Format

The project implements a custom binary format for efficient access to aligned sequences:

- **include/pff_format.hpp**: Complete PFF format specification with extensive documentation
  - Metadata structure (`PFFMetadata`)
  - Two orientations: `COLUMN_MAJOR` (position-wise) and `ROW_MAJOR` (sequence-wise)
  - Efficient offset calculation for random access

- **include/fasta_parser.hpp**: API for FASTA/PFF conversions
  - `fasta_to_pff()`: Convert FASTA to PFF format
  - `read_pff_metadata()`: Read metadata without loading sequence data
  - `read_pff_sequence()`: Extract individual sequences
  - `read_pff_position()`: Extract alignment columns

- **src/fasta_parser.cpp**: Implementation of FASTA parsing and PFF I/O

### Usage Examples

Convert FASTA to column-major PFF (efficient for position-wise analysis):
```bash
myesl2 convert input.fasta output.pff column
```

Convert to row-major PFF (efficient for sequence-wise analysis):
```bash
myesl2 convert input.fasta output.pff row
```

Display PFF file information:
```bash
myesl2 info output.pff
```

### Documentation

Complete format specification: `docs/PFF_FORMAT_SPEC.md`

Key implementation files with extensive inline documentation:
- `include/pff_format.hpp` - 200+ lines of format documentation
- `include/fasta_parser.hpp` - API documentation with examples
- `src/fasta_parser.cpp` - Implementation details

## Disabled features

The PSC auto-pairs feature is **disabled at the CLI surface only**. All implementation logic in `src/pipeline_psc.cpp` (`run_auto_pairs`, the activator branch, helper functions) and the `PscOptions` fields in `include/pipeline_psc.hpp` are intact and still compile — only the `main.cpp` argv parsing, help text, and contrast-source validation are commented out. Re-enabling does not require any code changes, just uncommenting.

### Gated flags (PSC mode)

- `--auto-pairs-tree <file>` — activator (one of the four contrast sources)
- `--auto-pairs-method <name>` — tuning sub-flag
- `--auto-pairs-num-alternates N` — tuning sub-flag
- `--auto-pairs-max-combinations N` — tuning sub-flag

### Where the gates live

All edits are in `src/main.cpp`. Each commented block carries an `AUTO-PAIRS DISABLED` breadcrumb comment.

1. CLI parsing — the `else if (arg == "--auto-pairs-tree" ...)` line in the PSC contrast-source block, and the four-line Auto-pairs subsection (label comment + three tuning flags) at the end of the PSC argv loop.
2. Help text — the `--auto-pairs-tree` line under the PSC "Species contrast source" subsection, and the entire `Auto-pairs:` subsection at the end of the PSC help block.
3. Contrast-source validation — the `if (!psc_opts.auto_pairs_tree.empty()) ++sources;` line; the two `throw std::runtime_error(...)` messages no longer mention `--auto-pairs-tree`.

### Re-enable recipe

In `src/main.cpp`:

1. Search for `AUTO-PAIRS DISABLED` (5 occurrences). At each site, uncomment the lines immediately following the breadcrumb.
2. Restore `--auto-pairs-tree` in the two `runtime_error` strings under the contrast-source validation.

Rebuild. No changes to `pipeline_psc.{hpp,cpp}` are required.
