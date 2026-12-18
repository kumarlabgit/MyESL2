# dev-v0.2.85 — 2026-12-17

Runs too large for a dense feature matrix can now often finish without dropping genes. FASTA and most VCF matrices can be stored **packed**, at 2 bits per cell instead of 32, and a single memory model now decides from `--max-mem` how the matrix is stored, how many alignments are encoded at once, and how many lambda points are solved at once. `--threads` now defaults to every core the run may use, for the lambda grid as well as for encoding. OpenBLAS runs on one thread, so results no longer depend on the thread count.

The rest of the release is correctness work: feature normalization of numeric and VCF input, `aim` on numeric and VCF input, overlapping alignment lists, and the column labels of `eval_SPS_SPP.txt`.

**Re-run results from earlier versions in any of these cases:**
- numeric or VCF input with `--feature-normalize` (the default for numeric input), combined with `--nfolds`, with `--class-bal up` or `down`, or with species missing from some of the input files;
- `aim` on numeric or VCF input, or with `--minor-column` or `--tiered-minor-col`;
- `--adaptive-sparsification` on an overlapping alignment list or on `.vcf.gz` files, both of which lost genes;
- a `--param disable_mc=1` run that printed `[max_mem] warning: … (ignored)` while encoding, which means it trained on only some of its genes;
- a numeric or VCF run without normalization, or an `ol_sg_lasso_*` run, written into an output directory that already held another run.

**Re-evaluate group-penalty sweeps on numeric input, or on VCF input with `--feature-normalize`** (any `--group-penalty-type` other than `std`). Their evaluation files and accuracy were computed on unnormalized features. The weights are correct, and `evaluate --from-run <dir> --re-evaluate` fixes the rest.

**`eval_SPS_SPP.txt` had its `SPP` and `SCP` columns swapped.** In files from earlier versions, the column headed `SPP` holds SCP, and the column headed `SCP` holds SPP.

## New — packed feature-matrix storage
Earlier versions always stored the feature matrix dense: 4 bytes per cell, or 8 with `--precision fp64`. A FASTA cell holds only 0 or 1, and a VCF genotype one of a few values, so a cell fits in two bits: a code into a table of up to four values, decoded as the solver reads it. For 84 samples, a column takes 21 bytes instead of 336.

```
--matrix-storage auto|dense|packed      (train, drphylo, aim; default auto)
```

- **`auto` stores the matrix dense when the run fits `--max-mem`, and packed when it does not.** Encode prints its choice (`Feature matrix storage: packed, …`). The choice is made at every encode, so near the limit, drphylo clades, `aim` iterations and adaptive combos can differ. Pass `dense` or `packed` to fix it.
- **What can be packed:** FASTA input, including `--minor-column` and `--tiered-minor-col` columns, and VCF input with at most three distinct nonzero genotype values. That covers diploid and triploid data in any `--het-mode`. Numeric input is always dense. So is a normalized VCF run with species missing from a file (see the normalization fixes below). `psc` always uses dense storage.
- **Results.** Packed and dense matrices hold exactly the same values, so `--write-features` output is identical. Their products round differently in the last bits. Most models are byte-identical or nearly so. Fits that are sensitive to rounding differ about as much as a dense run does when `OPENBLAS_NUM_THREADS` changes. With `--precision fp64`, packed and dense agreed to about 1e-15.
- **Memory and speed.** On 97 samples × 2.47 million columns (2,000 DrPhylo genes, 8 threads), packed storage cut peak memory from 1.51 to 0.68 GiB. It also ran faster, 1:55 against 2:40, because dense products are limited by memory bandwidth. On small matrices that fit in cache, packed products are 2–4× slower, so `auto` keeps those runs dense.
- **Resume.** A resumed run must use the storage of the run it resumes. `auto` and the storage it chose count as the same request, so a run where `auto` chose packed can be resumed with `--matrix-storage packed`. `--resume` refuses any other change unless `--resume-force` is given. That includes `auto` choosing differently because `--max-mem` or `--threads` changed.

## New — runs shrink to fit `--max-mem` instead of stopping
`--max-mem` (default 8 GB) was checked against an estimate covering the matrix, a fixed allowance for each solver thread's vectors, and a flat cost per feature label. The estimate left out several large costs:
- the alignment each FASTA encode worker reads whole;
- the numeric and VCF columns held until the matrix is assembled;
- the class-balanced copy;
- the fp64 copy;
- the overlap field.

A run over the limit stopped with `max_mem_exceeded`, or started `--adaptive-sparsification` if that was given.

Encode and adaptive sparsification now share one model. It estimates the larger of the encode peak and the train peak, counting each method's own working vectors and the labels' real length. On the 2,000-gene DrPhylo run, it estimates 1.59 GiB dense against 1.51 GiB measured, and 0.75 GiB packed against 0.68 GiB.

A run that does not fit now adapts instead of stopping:
- **Storage:** `auto` stores the matrix packed when dense does not fit.
- **Encode workers:** FASTA encoding runs as many alignments at once as fit. It refuses before reading anything if even one alignment does not fit on its own.
- **Solver threads:** each lambda point solved at once holds its own working vectors. When neither storage fits with every thread, the grid solves as many points at once as fit, in whichever storage fits more:

  ```
  Solver threads: 3 of 8, so the run fits --max-mem
  ```

  The models a run produces do not depend on `--max-mem`. Only the number solved at once does.

Only a run that does not fit on one thread stops with `max_mem_exceeded`, or starts `--adaptive-sparsification` if that is given. With `--param disable_mc=1`, a run that does not fit keeps every worker and thread, and warns instead.

**Converting inputs to their caches** runs before encode's check, and nothing limited its memory:
- **FASTA.** Each conversion holds the whole alignment, about its file's size, and one ran per thread. A conversion now starts only while the files being converted fit in `--max-mem` minus what the process already holds. A file too large on its own converts alone (`Converting fewer files at once, so they fit --max-mem`). Four 85 MB alignments at `--threads 4` under a 250 MB limit used to peak at 337 MiB. They now peak at 192 MiB, with identical caches.
- **VCF.** Conversion held every allele column of every sample in the file, including samples the hypothesis never selects. It now reads the file twice: first for the feature labels, then to stream the columns to the cache through a 16 MiB buffer.
  - On 1,000 samples × 85,470 columns, the conversion peak fell from 345 to 32 MiB, with byte-identical `.vnf` files.
  - The second read takes time: in our tests, conversion took about 12% longer for a plain VCF and 28% longer for a gzipped one.
  - A file that changes between the two reads stops the conversion with `VCF changed during conversion`.

**Adaptive sparsification** uses the same model:
- FASTA chunks are sized at packed costs, so far fewer genes are dropped.
- Each combo is sized for what it trains: the 3×3 exploration grid, on up to `--threads` solver threads. The chunking, and with it the genes chosen, therefore depends on `--threads`. A combo that still exceeds its share trains on fewer threads.
- The final list is sized for one solver thread and trains on as many threads as fit, so threads are given up before genes.
- A gene too large to fit on its own is left out, and the run names it. If no gene fits, the run refuses.
- The size probe now counts columns as encode does, instead of encoding them. On six 84 × 40,000-column alignments, its peak fell from 568 to 93 MB.

As a result, adaptive runs can keep different genes than they did in earlier versions.

## New — training uses less memory
- **Solvers.** The solvers keep four to six coefficient-length vectors per fit. They solve in place, and no longer copy the result twice on the way out. Output is byte-identical.
- **fp64.** An fp64 run converts the matrix to double once, at the end of encode. Before, every solver call made its own copy in every grid thread. On 10 Fungi genes at 4 threads, fp64 peak memory fell from 71 to 26 MB, with identical output.
- **Numeric and VCF caches** are read straight into columns. A 300,000-column VCF encode peaked at 506 MB, and now peaks at 308 MB dense or 233 MB packed.
- **Freed memory** is returned to the system after each model is scored, after class balancing and the fp64 conversion, and between drphylo clades, `aim` iterations and adaptive combos. Before, each worker's heap kept the per-model score tables, so memory grew with `--threads`. On one dense fit at 16 threads, peak memory fell from 318 to 260 MB, with the same run time.
- **Linux only:** `main()` fixes glibc's mmap threshold at 1 MiB. When glibc adjusted the threshold itself, worker threads' solver vectors and alignment buffers stayed in memory after they were freed.

## Behavior change — `--threads` defaults to every core the run may use, for the lambda grid too
Without `--threads`, encoding used to run on every core and the lambda grid on one. Both now default to every core the process may use. `--threads N` still sets both.

That count follows the CPU affinity mask, so `taskset`, a Slurm allocation, or a cpuset limits it. A CPU quota such as `docker --cpus` does not. Earlier versions counted every core in the machine: under `taskset -c 0-3` on a 28-core node, encode started 28 workers. It now starts 4, with identical output. `evaluate`, and drphylo's per-clade evaluation, use the same count.

A `--min-groups` grid skips its sparser points once a model selects that many genes or fewer, which only a sequential run can do. This includes drphylo's default, `--min-groups 3`. Without `--threads`, such a grid now runs in parallel. It is then pruned to the models a sequential run keeps, as `--prune-skipped-lambda` does, so the run keeps the same models. It also solves the points a sequential run would skip, so it can use more CPU time, though it takes less wall time.

## Behavior change — OpenBLAS runs on one thread
Earlier versions left OpenBLAS at its own default, one thread per core. With `--threads` above 1 and `OPENBLAS_NUM_THREADS` unset, every grid worker started a full set of OpenBLAS threads. Now that the grid runs on every core by default, MyESL2 sets OpenBLAS to one thread unless `OPENBLAS_NUM_THREADS`, `GOTO_NUM_THREADS` or `OMP_NUM_THREADS` is set. A parallel grid holds one OpenBLAS thread per worker regardless of the environment.

- **Speed.** On 10 Fungi genes with an 81-point grid at `--threads 8` and the environment unset:

  | Precision | Before (wall / CPU) | Now (wall / CPU) |
  |---|---|---|
  | fp32 | 1.30 s / 34.5 s | 0.27 s / 3.2 s |
  | fp64 | 3.60 s / 98 s | 0.61 s / 5.7 s |

- **fp32 results no longer depend on `--threads` or the core count.** OpenBLAS rounds differently on several threads, so fp32 results can differ in the last bits from earlier versions' runs that did not set `OPENBLAS_NUM_THREADS=1`.
- **Runs that solve one lambda at a time** (`--threads 1`, a single `--lambda`, or `--nfolds`) lose OpenBLAS's own threading. A one-lambda solve on 200 Fungi genes takes about 40% longer (1.86 s of wall time against 1.31 s) and uses 15× less CPU. Set `OPENBLAS_NUM_THREADS` to give such runs more threads; their fp32 results can then differ in the last bits.
- **macOS.** The bundled macOS OpenBLAS is an OpenMP build, which reads each thread's own count, so the main thread and each grid worker set their own.

## Bug fix — `eval_SPS_SPP.txt` had its SPP and SCP columns swapped
- `SPP` is the logistic transform of `SPS`, `1/(1+e^-SPS)`.
- `SCP` is SPP rescaled within each class so that the most confident species scores 1: `(SPP-0.5)/(max SPP-0.5)` for positives, mirrored for negatives. A misclassified species scores 0.

Each column held the other's values. They now hold their own, and the header order is unchanged. The `visualize` SVG showed the rescaled value all along and is unchanged. The dev-v0.2.83 notes call that rescaling "the SPP normalisation"; it is SCP's.

## Bug fix — evaluating a group-penalty sweep missed files beside the model
`evaluate` reads four files that training leaves in its output directory: `feature_normalization.txt`, `vcf_encoding.txt`, `minor_alleles.txt` and `tiered_minor_alleles.txt`. It looked for them beside the weights and one level up. That misses them when a run sweeps group penalties and its models sit in `penalty_N/lambda_N/`, as they do for any `--group-penalty-type` other than `std`. The effects:

- **Numeric models, and VCF models trained with `--feature-normalize`,** were silently scored on raw features. Training's own evaluation was affected too, so `eval.txt`, the SPS/SPP files and the accuracy of every such sweep were wrong. The weights were correct.
- **VCF models** fell back to `--het-mode dosage`, with a warning.
- **Models with a `_minor` or `_tminor_*` weight** could not be evaluated (`minor_alleles.txt required for _minor weights but not found`).

All four files are now also found one level further up, but only under a `penalty_N` directory, so a file from an unrelated run higher up is never used. Numeric evaluation also says when it finds no normalization file. `evaluate --from-run <dir> --re-evaluate` corrects an existing run.

## Bug fix — feature normalization was fitted on the wrong samples
Three fixes, all for numeric and VCF input with `--feature-normalize`, which numeric input uses by default. Each changes the models of the runs it applies to. Runs without normalization, and all FASTA runs, are unchanged.

- **Cross-validation folds were normalized with their held-out samples.**
  - Before: with `--nfolds`, the whole dataset was normalized once and then split. No labels leaked, but a column's scale decides how heavily it is penalized. The samples a fold held out therefore helped choose the features of the model then tested on them. This affected nearly every numeric cross-validation run.
  - Now: each fold is normalized from its own training samples, and the same transform is applied to its held-out samples before predicting them. A fold's model is now exactly what training on its training samples alone gives.
  - Each fold's parameters are saved beside its weights as `feature_normalization_fold_k.txt`, which `evaluate` uses for that fold's model. Fold models from earlier versions still use the run-level file they were trained with.
- **Normalization was fitted before class balancing.**
  - Before: the README has always said normalization applies after balancing, to the matrix the solver sees. In fact, samples that `--class-bal down` dropped still counted toward each column's mean and scale, and the copies that `--class-bal up` added did not.
  - Now: normalization is fitted on the balanced samples, so down-sampling gives exactly the model that training on the kept samples alone gives. `--write-features` still writes every sample, normalized as the model expects.
- **Species missing from an input file distorted the fit.**
  - Before: a species absent from a numeric file, or from one of several VCF files, was encoded as 0 in that file's columns. Those zeros counted in the columns' mean and scale, and were then normalized to nonzero values. `evaluate`, meanwhile, gives the same species nothing from that file. Training-time and `evaluate` predictions therefore disagreed: by up to 0.089 on a 10-gene numeric fixture, and by 0.57 on a two-file VCF with `zscore`.
  - Now: those cells are left out of the fit and take the column mean, which is 0 after the transform, so training-time and `evaluate` predictions agree to float rounding.
  - Packed storage cannot represent such cells, so a VCF run with missing species is stored dense, and `--matrix-storage packed` is refused for it.

`--resume` refuses runs of the first two kinds started by an earlier version, since their remaining models would be on a different scale from the finished ones. Nothing records the third change, so do not use `--resume` to carry such a run over from an earlier version.

## Bug fix — `aim` scored numeric, VCF and minor-column features wrongly
To sweep accuracy, `aim` rebuilds each selected feature's values for every species. Only FASTA site features came out right:

- **Numeric labels** were split at the last underscore. A feature such as `{stem}_p0_M` looked for a gene `{stem}_p0`, found none, and scored 0; the 10-gene numeric fixture selected no features. Labels now match the longest input stem, as in `evaluate`.
- **Numeric values** were taken raw, though the model was trained on normalized ones. They now go through the iteration's `feature_normalization.txt`.
- **VCF features** were looked up as FASTA sites and not found. They are now read from the `.vnf` cache.
- **`_minor` and `_tminor_*` features.** `_minor` features scored 0, and a `_tminor_*` feature zeroed every feature of its gene. Both are now rebuilt from `minor_alleles.txt` and `tiered_minor_alleles.txt`, as in `evaluate`.
- **Dropout.** Numeric and VCF encoding ignored the dropout list, so every iteration retrained on the same matrix. Encoding now leaves those columns out, and says so (`Dropout: N column(s) left out`).

The rebuilt values now equal the encoded matrix (`--write-features`) for every feature, on numeric, FASTA, `--minor-column` and `--tiered-minor-col` runs. `aim` on plain FASTA input gives the same results as before.

## Bug fix — overlapping alignment lists
An overlapping list puts several comma-separated files on one line, or one file on several lines.

- **Only the overlap methods are accepted.** `sg_lasso_*` and `gl_logisticr` read the group table as column ranges, which an overlapping list's table is not. `sg_lasso_logisticr` crashed with a segmentation fault, and `gl_logisticr` stopped with an unclear index error. Encode now refuses the combination before reading any alignment, in `train`, `drphylo` and `aim`:

  ```
  --method sg_lasso_logisticr cannot use this alignment list: it puts several files on one line or one file on several lines, which only the overlap methods support (ol_sg_lasso_logisticr, ol_sg_lasso_leastr, olsg_lasso_logisticr, olsg_lasso_leastr)
  ```

- **Adaptive sparsification kept only the first file of each line.**
  - Before: a file that was never first on a line was dropped from the run. Every combo and the final list had one file per line, so the overlap groups were lost.
  - Now: it reads every file. Each combo's list and the final list are written as the list's own lines, cut down to the genes they hold, and chunk sizes count the overlap.
  - With `--method none`, an overlapping list's genes are ranked with `ol_sg_lasso_logisticr`, since `sg_lasso_logisticr` cannot use the list.
  - A list with one file per line gives byte-identical results.
- **`olsg_lasso_*` cross-validation crashed**, because its fold constructors selected columns instead of rows. Each fold is now built from its own training rows, and each fold's model is byte-identical to training on that fold's samples alone.
- **`olsg_lasso_*` on a non-overlapping list failed**, asking for a field parameter. It now treats each column as its own group entry, as `ol_sg_lasso_*` does. Its models equal those of a run given that identity field with `--param field=`.
- **`ol_sg_lasso_*` with `--threads` above 1 sometimes failed with `stoi`.** Every grid worker rebuilt `expanded.map` while others were reading it. The file is now built once, before the grid. It is also written atomically, so a truncated copy left by an interrupted run is no longer taken as complete.
- **fp32 `olsg_lasso_*` mishandled fields past 16,777,216 entries.** A float cannot hold every integer above 2^24, and these solvers kept both the field indices and the group bounds in floats. Past that size, groups covered the wrong entries. Both are now exact integers, and smaller runs are byte-identical.
- **Malformed field files are refused.** An empty entry (`3,,5`, or a trailing comma) was skipped, shifting every later index, and `olsg_lasso_*` then wrote past the end of the field. Every entry must now be a single number in range, and the solver checks that every group lies inside the field.

## Bug fix — a rerun reused files an earlier run left in its output directory
A run written into a directory that already held another run kept three of that run's files:

- `feature_normalization.txt`, which `evaluate` then applied to a numeric or VCF run trained with `--feature-normalize none`;
- `field.txt`, which `ol_sg_lasso_*` on a non-overlapping list took as its identity field. A directory that had held an overlapping run therefore made the new run fail, or train with the old run's groups;
- `expanded.map`, which `ol_sg_lasso_*` reused to label its weights, whatever field the map was built from.

Now:
- encode removes `feature_normalization.txt` before writing its own;
- encode removes `field.txt` and `group_indices.txt` when the list does not overlap;
- the identity field is built in memory;
- `expanded.map` is always rebuilt from the run's own field.

## Bug fix — `--param disable_mc=1` trained on only some of the genes
`--param disable_mc=1` is meant to turn the `--max-mem` limit into a warning. Instead, once the estimate passed the limit, encode stopped reading new alignments. The run printed `[max_mem] warning: … (ignored)`, trained on the genes it had read so far, and finished normally. It now encodes every file.

## Bug fix — smaller fixes
- `--class-bal up` or `down` on a hypothesis with only one class now stops with `--class-bal up needs samples of both classes, but the hypothesis has only one`. It used to crash or never finish.
- Adaptive sparsification left out `.vcf.gz` inputs, because it named them `sample.vcf` where encode names them `sample`.
- `gl_logisticr` with `--param q` of 1e6 or more aborted when the last alignment encoded to no columns.

## Documentation
- **Matrix storage and memory.** The README documents `--matrix-storage` in a new *Feature matrix storage* section, and `--max-mem` now describes the peak-memory estimate it checks.
- **`--threads`** describes its new default and how OpenBLAS threads are set.
- **`eval_SPS_SPP.txt`** now has definitions of `SPS`, `SPP` and `SCP`.
- **Normalization.**
  - The normalization section covers per-fold normalization, `feature_normalization_fold_k.txt`, and species missing from a file.
  - It now says VCF accepts `--feature-normalize` (default `none`); only FASTA rejects it.
  - `evaluate`'s description of where it finds the normalization file covers `penalty_N/lambda_N` layouts and fold models.
- **Methods.** The method table says an overlapping list needs an overlap method, and no longer says `olsg_lasso_*` requires `--param field`.
- **CLAUDE.md** describes, for contributors:
  - the feature-matrix interface the solvers must stay behind;
  - packed storage;
  - the memory model;
  - the threading and OpenBLAS rules.

**Full Changelog**: https://github.com/kumarlabgit/MyESL2/compare/dev-v0.2.84...dev-v0.2.85
