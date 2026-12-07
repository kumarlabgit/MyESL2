# dev-v0.2.84 — 2026-12-07

`train` can now take its hypotheses from a phylogenetic tree. The release also fixes a cross-validation leak that inflated accuracy under `--class-bal up`, and finishes the response-file error work from dev-v0.2.83.

**If you have cross-validation results from `--class-bal up`, re-run them.** Runs using `--cv-assignments`, or any other class balancing, are unaffected.

## New — `train --tree` trains one hypothesis per clade
Testing several clades with `train` meant writing a hypothesis file for each and running the command once per file. `drphylo` could read a tree, but it also brings its own defaults and aggregation stage, which is not always what is wanted.

```
myesl2 train <list.txt> <output_dir> --tree <tree.nwk> --clade-list <file> [options]
```

Each selected clade gets its own directory, `<output_dir>/<clade>/`, holding a generated `hypothesis.txt` and everything `train` normally produces. Clades are chosen with `--clade-list` (node names, one per line), `--gen-clade-list lower,upper` (every unnamed node with a leaf count in that range), or both. `taskfile` accepts `tree`, `clade-list`, and `gen-clade-list` for `train`.

**A clade's results are the same as running `train` on its `hypothesis.txt` alone.** Both modes go through the same per-hypothesis code, so this holds by construction rather than by keeping two copies in step. Compared against standalone runs for two clades under six configurations, every result file was byte-identical; only logs and recorded file paths differed. `train` without `--tree` is unchanged.

Some details worth knowing:

- **Labels match `drphylo`.** The same tree and `--class-bal` value generate the same hypothesis files. By default (`phylo`), a clade is contrasted with a sample of nearby species rather than the whole tree; `up`, `down`, and `weighted` use every other species.
- **Class weights do not.** In the `phylo` modes `drphylo` also applies class weights. `train` does not, because a standalone `train` run would not.
- **No cross-lambda aggregation.** `hss_summary.txt` and the averaged run-level predictions remain specific to `drphylo`.
- **`--resume` skips finished clades.** A clade counts as finished only when all of its models are solved *and* scored. Anything less goes through the ordinary resume path, which also restores any missing median files.
- **`--write-features` is refused with `--tree`**, as is `--write-features-transposed`, since every clade would overwrite the same file.

## Bug fix — `--class-bal up` leaked training samples into cross-validation folds
`--class-bal up` balances the classes by appending copies of minority-class samples, and fold assignment worked row by row. Copies of one sample could therefore land in different folds, so a fold model was tested on samples it had also been trained on, and the reported accuracy was too high. On a five-alignment run with four folds, **all four** duplicated samples were split this way, both with and without `--cv-seed`.

Folds are now assigned per distinct sample, and every copy follows its original. When copies are grouped, the run says how many:

```
CV folds assigned per sample: 4 duplicated row(s) kept in the same fold as their original
```

Runs without duplicated samples get exactly the folds they had before, seeded or not, with byte-identical fold weights. `--cv-assignments` was never affected, because it assigns folds by name.

Do not use `--resume` to carry an affected run over from an earlier version. The run manifest does not record the fold-assignment rule, so the resumed run would mix models trained on old and new folds.

## Bug fix — `aim` reported response-file problems unintelligibly
dev-v0.2.83 moved `train` and `evaluate` onto one shared response-file parser, but `aim` kept a separate copy with the same fault: a stray header line produced the standard library's own message, with no file or line number.

```
before:  Error: stod
after:   Error: Hypothesis file <path> line 1: invalid label value "Response" (expected -1, 0, or 1)
```

`aim` now uses the shared parser and reports the same errors as the other commands. Its results on valid files are unchanged.

## Behavior change — `--cv-seed` and `--cv-assignments` now require `--nfolds`
Both flags choose cross-validation folds, and both were silently ignored when `--nfolds` was missing, so a forgotten `--nfolds` looked like a cross-validation run that never happened. `train`, `drphylo`, and `aim` now refuse the combination, as they already did for `--cv-scores`. `--cv-seed -1`, the documented default, is still accepted.

## Documentation
- The README now documents `--cv-seed` and `--cv-assignments`, which were previously described only in the command-line help.
- The README's `--method` entry is corrected. It still said that omitting the flag skips regression, although `train` now defaults to `sg_lasso_logisticr`; pass `--method none` to skip it.

**Full Changelog**: https://github.com/kumarlabgit/MyESL2/compare/dev-v0.2.83...dev-v0.2.84
