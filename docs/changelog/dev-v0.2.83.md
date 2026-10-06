# dev-v0.2.83 — 2026-10-06

This release is correctness work from two user reports, centred on `evaluate` — though the cache fix below applies to `preprocess` and therefore to `train` as well.

The larger one is worth recording in full, because the shape of it explains most of what follows. A user was doing training/testing data isolation by training a model on alignments holding only the training species, then overwriting each alignment in place — same filenames, same lengths, same positions — with the held-out species instead, and running `evaluate` against that. The predictions that came back were clearly wrong, but it was not obvious whether the cause was a stale cache, a response file naming species the alignments did not contain, or something else.

It turned out to be two independent defects, both of which failed silently:

- the cache could not tell that an input file had been **replaced**, because every reuse check compared the source *path* and nothing else, so `evaluate` happily re-scored the previous run's species;
- species the model **cannot** score were reported with the bare intercept as their prediction and counted in the accuracy metrics as though that were a real result.

The workflow itself was sound — the same command against a clean cache produced correct test-set predictions all along. Both defects are fixed below, together with a change to what `evaluate` reports for species it cannot score, so that the distinction is visible in the output rather than having to be inferred.

The second, separate report was that an accidental header line in a response file made `evaluate` fail with nothing but `invalid stod argument`, where `train` had long reported the file, the line and the offending text. That is fixed in the last entry.

## Bug fix — a replaced input file was not detected as stale
Every cache-reuse predicate compared the source **path** and nothing else — no size, no mtime, no content. A file replaced at the same path therefore kept its old cache entry, which broke a legitimate train/test isolation workflow: train on alignments holding only the training species, overwrite each file in place with the same filenames, lengths and positions but only the held-out species, then evaluate. Measured on 42 disjoint species per half over three alignments, `evaluate` re-scored the **42 training species**, left `TrueValue` blank on every row, and reported `TP=TN=FP=FN=0` with accuracy `0.0000`. The same command against a clean cache produced correct test-set predictions, so the workflow was sound; only the cache was wrong.

Cache headers now record the source's size and modification time — `SOURCE_SIZE` / `SOURCE_MTIME` in PFF, `source_size` / `source_mtime` in PNF and VNF — and all five reuse predicates across `preprocess` and `evaluate` require them to match the file on disk. mtime is stored as the implementation's own tick count, which is not portable between platforms and does not need to be: a cache is local to the machine that built it, and a stamp that fails to parse or compare simply counts as stale.

One site was easy to overlook. `evaluate` converts only the genes the model selected, but it seeds its species universe from the cached metadata of **every** listed alignment. Before that read was stamp-checked too, a replaced alignment the model did not reference still contributed its previous species, and the output held **80 rows** — 42 stale training species unioned with 38 fresh test species. With it, a stale-cache run is byte-identical to a clean-cache run.

**A header without the stamp reads as stale**, so caches written before this release are re-converted once rather than trusted indefinitely; expect one full re-conversion on first run. The counter reporting it previously read `Re-converting (orientation mismatch)` and now reads `Re-converting (stale or mismatched)`, since it covers both causes.

## Behavior change — species the model cannot score report `N/A` and are excluded from the metrics
A species present in the input alignments but absent from every gene the model selected receives no contribution, so its prediction was exactly the intercept — indistinguishable from a genuine near-zero score, and silently folded into the accuracy summary as though it were a real prediction. This is more common than it sounds, because sparse regression selects few genes: in the reported case the model used **1 of 3** genes, and 4 of 42 species lacked it. All four received `0.016355`, all four carried real labels, and because the intercept is positive all four predicted "positive" — two landing as true positives by luck and two as false positives, which were the run's only false positives.

Such species are now excluded from TP/TN/FP/FN, the rates, accuracy and AUC, and a notice naming them prints immediately above the numbers, listing up to five and then `... and N more`:

```
--- Classification metrics (threshold = 0) ---
  NOTE: 12 of 50 labelled species are absent from every gene this model
        selected, so they score as the intercept alone and are
        EXCLUDED from the metrics below:
          Arxula_adeninivorans
          ... and 7 more
  TP=19  TN=18  FP=0  FN=1
```

On the reported case the metrics go from `TP=21 TN=18 FP=2 FN=1` / accuracy 0.9286 / AUC 0.9909 to `TP=19 TN=18 FP=0 FN=1` / accuracy 0.9737 / AUC 1.0000. The notice is suppressed entirely when nothing is excluded.

In the prediction files those species now read **`N/A`** rather than the intercept: `eval.txt` in `PredictedValue`, and `eval_SPS_SPP.txt` in `SPS`, `SPP` and `SCP`. `Response` is kept, since the label is known even when the prediction is not. The sentinel travels as a NaN prediction, which is also excluded from the SPP normalisation scan — otherwise a single unscoreable species could rescale every other species' SPP.

Scoreability is determined from each selected gene's `seq_ids`, not from whether a contribution happened to land. A species carrying the major allele at every selected position legitimately scores 0 and is still scoreable; testing for a zero sum would have wrongly excluded it.

`eval_gene_predictions.txt` deliberately keeps numeric predictions. It is a machine-consumed intermediate: the visualizer parses it, and `evaluate_drphylo_aggregate` uses its `Prediction` column for per-lambda RMSE and accuracy, for the grid cutoff, and for the cross-lambda mean. A non-numeric or NaN value there would propagate into all of those and silently drop lambdas from the aggregation.

## Behavior change — `evaluate` restricts its output to the response file
When `--hypothesis` is supplied, species absent from it are now dropped from every prediction file. The caller has named the species they are asking about; the rest are noise in the output. One filter applied to the species map after the response file is read covers all five writers, since each iterates it.

Without a response file nothing is dropped: every species across all listed alignments still gets a row, exactly as before, with the `N/A` change above applied to any the model cannot score.

This changes `drphylo`, which calls `evaluate` with each clade's hypothesis. The `Control` clade of the regression fixture labels 72 of the 86 species in its alignments, so its `eval.txt`, `eval_SPS_SPP.txt` and `eval_gene_predictions.txt` lose 14 rows — species carrying `TrueValue 0.000000`, genuinely unlabelled rather than unscoreable. `Clade_X1` labels all 86 and is untouched, which confirms the filter drops only unlabelled species. Row-set invariance across a lambda sweep still holds, because a clade's hypothesis is constant. Those three golden files are regenerated accordingly; the comparator's value checks all passed beforehand and only the line counts differed, so the retained rows are unchanged.

## Bug fix — `evaluate` reported response-file problems unintelligibly
`evaluate` parsed the response file with an unguarded `std::stod`, so a stray header line surfaced as the standard library's own message — `stod` on libstdc++, `invalid stod argument` on MSVC — naming neither the file, nor the line, nor the fact that the response file was at fault:

```
before:  Error: stod
after:   Error: Hypothesis file <path> line 1: invalid label value "Response" (expected -1, 0, or 1)
```

`train` had validated the same file carefully for some time; the two had simply drifted. Rather than add a third copy of train's parser, it is factored into one shared routine called from `encode()`, `encode_sizes()` (which carried a byte-identical duplicate) and `evaluate()`, so matching behaviour is structural rather than maintained by hand.

`evaluate` now reports, identically to `train`: an unparseable value with its file, line number and the offending text; a value outside -1/0/1; trailing characters after an otherwise valid number; a warning naming any line with no delimiter; and an error when every non-empty line was malformed, where it previously announced "0 labelled species" and silently produced no metrics. It also trims leading whitespace before parsing, so a space-padded value is accepted rather than rejected.

Note this is a behaviour change as well as a message change: a response file with a header, an out-of-range label, or trailing junk now **fails** where it previously either threw cryptically or silently skipped the line.

**Full Changelog**: https://github.com/kumarlabgit/MyESL2/compare/dev-v0.2.82...dev-v0.2.83
