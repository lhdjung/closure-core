# Adapting unsum to the current closure-core

This guide lists every change in closure-core since the version unsum uses
that affects unsum, and says exactly what to change in unsum for each one.

- **From:** unsum `6d83a70` ("Adopt current closure-core and store samples as
  counts"). Its `src/rust/Cargo.lock` pins closure-core `optimize#5d63b62`,
  and it writes the counts layout (`OutputFormat::Counts`).
- **To:** closure-core `040ca2c` on `optimize`.
- **Status:** unsum's branch `adopt-closure-core-optimize` adopts `c7a196c`
  (unsum `cc3d166` through `6f86c8e` for `f866ebf`, then one commit for the
  rest), builds against it and passes its tests; it is not on master yet.
  `040ca2c` changes no interface; unsum `c699c56` adopts it by updating the
  pinned closure-core in `src/rust/Cargo.lock` (to `2508e15`).
- **Since `f866ebf`:** `beyond_single_peak` also fires when the lowest
  admissible SD is past the largest any single-peaked histogram of the
  actual `n` values can have at any mean, so it is `TRUE` in more small-`n`
  cases: on 1–7 with `n = 5`, mean 4.00 and SD 1.73 (`eb5d4ef`). SPRITE,
  like CLOSURE, refuses `n` above 1,000,000 (`9102500`, section 6). And
  `closure_count_details` (`c7a196c`) gives, without listing samples, the
  number of samples in which each value has each count, over all samples
  and over the single-peaked ones; unsum exposes it as
  `closure_count_details()`, and the cutoffs as `prominence` and
  `prominence_band` in its generators.
- **Since `c7a196c`:** `beyond_single_peak` uses the largest SD of a
  single-peaked histogram of the actual `n` values at every admissible mean,
  computed exactly, instead of Navard, Seaman and Young's `B_μ`, which
  ignores that counts are whole numbers (`040ca2c`). It is `TRUE` in more
  cases: on 1–5 with `n = 30` and mean 4.5, the line is a sample SD of 1.01
  instead of 1.14. Above a size limit (on 7 values, `n` above 528) it falls
  back to `B_μ`.
- **After `040ca2c`:** `f911740`, `68f384d` and `0e79e9a` change no
  interface or result. CLOSURE splits its search differently, which is faster but keeps
  the order of samples. Streaming with `show_progress` prints progress as
  "x of y written (z%)" on stderr, with digits grouped by commas. Without
  `stop_after`, y is the exact number of samples, counted up front with
  `closure_count`; with it, y is the limit, and nothing is counted. Only
  progress output changes, so unsum needs no change.
- **After `0e79e9a`:** the API changes, and unsum's binding needs seven
  edits (section 9); unsum's branch `closure-core-summary-api` (`a69f07f`)
  makes them. Every entry point takes the reported
  statistics as one `Summary`, CLOSURE no longer takes `items` (`cbc8fb6`),
  and `RestrictionsOption::Default` is now `RangeObserved` (`ef88b52`).
  SPRITE runs CLOSURE's input checks, so a mean beyond the scale is no
  longer an error but no samples, and an input SPRITE proves admits no
  sample is marked exhaustive (`83ef07b`). Parquet output is the `parquet`
  feature, on by default (`a8ce8c4`).
- **Line numbers** refer to unsum's master at `9dc590d`.

The earlier migration from closure-core `1fe8f95`, which a previous version of
this guide set out, is done in unsum `6d83a70`. That version is still in the
history: `git show 21d63b9:UNSUM-MIGRATION.md`.

Everything marked *verified* was run. The binding patch in section 3 was
compiled with `cargo check` against `08d8e80`, without warnings; closure-core's
public API is unchanged from there to `f866ebf`. The R changes in section 4
were not run.

---

## Contents

1. [The short version](#1-the-short-version)
2. [Step 1: get the new closure-core](#2-step-1-get-the-new-closure-core)
3. [Step 2: the Rust binding](#3-step-2-the-rust-binding-srcrustsrclibrs)
4. [Step 3: the R code](#4-step-3-the-r-code)
5. [Results that change](#5-results-that-change)
6. [New errors](#6-new-errors)
7. [Multi-item SPRITE samples are rounded to hundredths](#7-multi-item-sprite-samples-are-rounded-to-hundredths)
8. [Commit index](#8-commit-index)
9. [After `0e79e9a`: `Summary`, `RangeObserved`, optional Parquet](#9-after-0e79e9a-summary-rangeobserved-optional-parquet)

---

## 1. The short version

Work through the rows in order. **Blocks** says what happens if the row is
skipped.

| # | What changed in closure-core | Blocks | What to change in unsum | Where |
|---|---|---|---|---|
| 1 | unsum's pin predates all of this | everything | Make sure GitHub's `optimize` has `f866ebf`, then update, re-vendor and rebuild clean | closure-core, then `src/rust/Cargo.lock`, `vendor.tar.xz` |
| 2 | The four entry points take a last `prominence` argument | compile | Pass `None` | `src/rust/src/lib.rs`, the calls at lines 421, 434, 468 and 481 |
| 3 | `modality_summary` has eight new columns: `bar_gap_*`, `second_peak_*`, `edge_drop_*` | the schema check, in memory and on disk | Export them, and expect 26 columns | `src/rust/src/lib.rs` 145, `R/constants.R` 69, `R/utils.R` 327 |
| 3a | `metrics_horns` has two new columns: `single_peak_ceiling`, `beyond_single_peak` | the schema check, on disk at once and in memory once exported | Export them, and expect 11 columns | `src/rust/src/lib.rs` 287, `R/utils.R` 196–210 |
| 4 | Shape classes and SPRITE coverage changed | snapshot tests | Update snapshots and `NEWS.md` (section 5) | `tests/`, `NEWS.md` |
| 5 | New input errors | nothing; they arrive as strings | Mention in `NEWS.md` (section 6) | |
| 5a | `closure_count_details`: per-value counts over all and over single-peaked samples, without listing them (`c7a196c`) | nothing; new function | Export it and wrap it in R | `src/rust/src/lib.rs`, `R/count.R` |
| 6 | Multi-item SPRITE samples are in rounded hundredths | exact statistics at `items` = 3, 6, 7, … | Use the grid's exact values where it matters (section 7) | wherever samples are recomputed |

---

## 2. Step 1: get the new closure-core

unsum already follows `branch = "optimize"`, but Cargo can only fetch what is
on GitHub. The patch in section 3 compiles against `08d8e80`, whose public
API `f866ebf` keeps; before
`490a6c3` there is no `prominence` argument, and before `a248020` and
`7bf2a52` some of the new summary fields are missing. So:

1. In closure-core: check that GitHub's `optimize` contains `f866ebf`
   (`git ls-remote origin optimize`), and `git push origin optimize` if not.
2. In unsum's `src/rust`: `cargo update -p closure-core`, and check that
   `Cargo.lock` now names `f866ebf` or later.
3. Regenerate `src/rust/vendor.tar.xz` and `vendor-config.toml` (e.g.
   `rextendr::vendor_pkgs()`). The offline build in `src/Makevars.in` unpacks
   that tarball, so the old copy would otherwise keep being compiled.
4. `rm -rf src/rust/target/debug`, then `touch src/entrypoint.c`, before
   `devtools::load_all()` or `devtools::test()`. Cargo identifies the
   vendored crate by name and version, always 1.0.0, not by content, so it
   keeps reusing the old build. unsum's `AGENTS.md` has the full sequence.

closure-core's dependencies are unchanged since `5d63b62`.

---

## 3. Step 2: the Rust binding (`src/rust/src/lib.rs`)

Against the new closure-core, the binding fails with four errors
(*verified*):

```
error[E0061]: this function takes 11 arguments but 10 arguments were supplied   (×2, CLOSURE)
error[E0061]: this function takes 13 arguments but 12 arguments were supplied   (×2, SPRITE)
```

This patch fixes them and exports the new columns of `modality_summary` and
`metrics_horns`. *Verified:* it compiles
without warnings.

```diff
@@ -143,6 +143,14 @@
         ("deficit_min".into(), (ms.deficit_min as i32).into()),
         ("deficit_mean".into(), ms.deficit_mean.into()),
         ("deficit_max".into(), (ms.deficit_max as i32).into()),
+        ("bar_gap_min".into(), (ms.bar_gap_min as i32).into()),
+        ("bar_gap_max".into(), (ms.bar_gap_max as i32).into()),
+        ("bar_gap_min_share".into(), ms.bar_gap_min_share.into()),
+        ("bar_gap_max_share".into(), ms.bar_gap_max_share.into()),
+        ("second_peak_min".into(), (ms.second_peak_min as i32).into()),
+        ("second_peak_max".into(), (ms.second_peak_max as i32).into()),
+        ("edge_drop_min".into(), (ms.edge_drop_min as i32).into()),
+        ("edge_drop_max".into(), (ms.edge_drop_max as i32).into()),
     ];
     for class in ShapeClass::all() {
         pairs.push((format!("n_{}", class.as_str()), (ms.n_of(class) as f64).into()));
@@ -284,7 +292,9 @@
         min = rl.metrics_horns.min,
         median = rl.metrics_horns.median,
         max = rl.metrics_horns.max,
-        range = rl.metrics_horns.range
+        range = rl.metrics_horns.range,
+        single_peak_ceiling = rl.metrics_horns.single_peak_ceiling,
+        beyond_single_peak = rl.metrics_horns.beyond_single_peak
     )
     .into();
 
@@ -429,6 +439,7 @@
                 items_val,
                 streaming_config,
                 stop_after,
+                None, // prominence: the default cutoffs
             )
         } else {
             sprite_parallel_streaming(
@@ -444,6 +455,7 @@
                 restrict_min_parsed,
                 streaming_config,
                 stop_after,
+                None, // prominence: the default cutoffs
             )
         };
 
@@ -476,6 +488,7 @@
             items_val,
             None, // No parquet config - just return results in memory
             stop_after,
+            None, // prominence: the default cutoffs
         )
     } else {
         sprite_parallel(
@@ -491,6 +504,7 @@
             restrict_min_parsed,
             None, // No parquet config - just return results in memory
             stop_after,
+            None, // prominence: the default cutoffs
         )
     };
 
```

**The counts must be `as i32`, not `as f64`.** Streaming writes `bar_gap_min`,
`bar_gap_max`, `second_peak_*` and `edge_drop_*` as unsigned integers, which
nanoparquet reads as R integers, and the schema check compares `typeof`
exactly. The `deficit_*` columns already follow this rule.

**`prominence`.** `None` keeps the default cutoffs for the shape
classification: a mode must stand 5% of `n` above its surroundings for the
per-class counts, and the shape queries consider every whole-observation
cutoff from 2% to 10% of `n`. Both are conventions, not derived values. To
expose them to R, build `ProminenceThresholds { primary, band }` from two R
arguments. Every cutoff must be a fraction of `n` above 0 and below 1 (`0.05`,
not `5`); anything else is an `InputValidation` error. A `primary` outside the
band widens the band to reach it.

**What the new columns mean.** Each verdict now comes with the number it
rests on, in observations, as its smallest and largest value over the samples
(0 for the smallest when there are no samples):

- `bar_gap_*`: the gap between a sample's tallest and shortest bar; the
  number behind *flat*. If `bar_gap_max` is 2, every sample's bars lie within
  2 observations of each other. The `_share` columns divide by the average
  bar, `n / k`, and are `NaN` when there are no samples.
- `second_peak_*`: the largest cutoff at which a sample still has two or more
  modes, 0 if it never does; the number behind *multimodal*. If
  `second_peak_min` is 7, every sample's second peak stands at least 7
  observations above its dip, so every sample is multimodal at any cutoff up
  to 7. If `second_peak_max` is 0, no sample has two modes at any cutoff.
- `edge_drop_*`: how far a sample's tallest bar stands above the lowest bar
  between it and an end of the scale, on whichever side that drop is smaller
  (not always the end nearer by position), 0 if it sits at an end; the number
  behind *bell* versus *floor or ceiling effect*. A sample with one mode at a
  cutoff is a bell there if the cutoff is at most its edge drop. If
  `edge_drop_min` is 8, every sample with one mode at a cutoff up to 8 is a
  bell there.

Each is exactly where the class changes, so a reader can weigh these numbers
against `n` without adopting closure-core's cutoffs.

In `metrics_horns`, `single_peak_ceiling` is the highest horns index any
single-peaked histogram on the scale can have, `(2k − 1)² / (9 (k − 1)²)` for
`k` grid values: 0.5625 on 1–5. `beyond_single_peak` is `TRUE` when samples
were found and no single-peaked histogram meets the reported statistics: at
every mean the rounding allows, even the lowest SD it allows is beyond the
largest a single-peaked histogram of `n` values with that mean can have
(computed exactly up to a size limit, and from Navard, Seaman and Young's
`B_μ`, whose maximum over the mean is the ceiling, beyond it). Then every histogram with
these statistics has a dip, so, if they are right, the original data was not
single-peaked. It follows from the reported statistics alone, so it holds for
SPRITE and for runs with `stop_after` too. On an empty result it is `FALSE`:
statistics that contradict each other leave no shape to infer. The test works
in one direction only: `FALSE` does not mean a single-peaked sample exists,
because a single-peaked histogram can be wide enough without having an SD in
the admissible range (at mean
2.5, SD 1.49, `n = 100` on 1–5, all 363 samples have a dip and the flag is
down); `closure_count_details` answers that exactly without listing samples,
and `deficit_min` does in an exhaustive CLOSURE run. It reads the SD as a sample SD, like
everything else: a population SD would set it falsely. On 1–5 the line is a population SD
of 1.5 at means 2.5 and 3.5, and 1.41 at mean 3; at mean 3 and `n = 50`, a
reported SD of 1.44 is flagged. The derivation is in closure-core's
`protocols/horns-and-shapes.qmd`.

---

## 4. Step 3: the R code

`R/constants.R`, line 69: add the eight columns right after `deficit_max`.
`check_component_tibble()` compares names with `identical()`, so the order
must match the binding and the file.

```r
MODALITY_SUMMARY_TYPES <- c(
  list(
    "exhaustive" = "logical",
    "n_scanned" = "double",
    "min_prominence" = "double",
    "deficit_min" = "integer",
    "deficit_mean" = "double",
    "deficit_max" = "integer",
    "bar_gap_min" = "integer",
    "bar_gap_max" = "integer",
    "bar_gap_min_share" = "double",
    "bar_gap_max_share" = "double",
    "second_peak_min" = "integer",
    "second_peak_max" = "integer",
    "edge_drop_min" = "integer",
    "edge_drop_max" = "integer"
  ),
  `names<-`(as.list(rep("double", 6L)), paste0("n_", SHAPE_CLASSES)),
  `names<-`(as.list(rep("double", 6L)), paste0("band_n_", SHAPE_CLASSES))
)
```

`R/utils.R`, line 327: `dims = c(1L, 18L)` becomes `dims = c(1L, 26L)`.

`R/utils.R`, lines 196–210, the `metrics_horns` check: `dims = c(1L, 9L)`
becomes `dims = c(1L, 11L)`, and two types follow `"range" = "double"`:

```r
      "range" = "double",
      "single_peak_ceiling" = "double",
      "beyond_single_peak" = "logical"
```

Streaming writes the two columns already, so without this change, results
read from disk fail the check even before the binding exports them.

Nothing else in R needs to change. `modality_conclusion` and its rebuild from
`modality_summary` work as before.

---

## 5. Results that change

None of these need code in unsum. Some will break snapshot tests, and all of
them belong in `NEWS.md`.

**CLOSURE**

- **Large samples no longer crash R.** The search recursed once per value, so
  from about `n = 20,000` it overflowed its stack and aborted the process.
  Deep branches now run on an explicit stack, from 1,024 values deep; at
  4,096, debug builds still overflowed from about `n = 4000`. (`ae301d4`,
  `80085ce`)
- At large `n` (from about 18,000), samples exactly on an SD bound were
  dropped, because the bounds' fixed float slack no longer covered f64 error
  there. Counts can **rise**. (`72d2f41`)
- A run with `stop_after` that ends below its limit has seen every sample and
  is marked exhaustive, so `modality_conclusion` can be `TRUE`/`FALSE` where it
  was `NA`. (`93cf367`)
- A complete search that finds no sample now says `exhaustive = TRUE` in
  `modality_summary`. `modality_conclusion` stays `NA`: no samples is the
  consistency finding, not a shape one. `modality_prominence` lists the
  cutoffs in observations of the real `n` (2, 5, 10 at `n = 100`), not 1 each.
  (`ce0783d`)
- Wide scales are fast: a scale of 0–600 at `n = 3` took 11 s and 1.7 GB, and
  now takes under a millisecond. (`bc29dec`)
- **`beyond_single_peak` is `FALSE` on an empty result.** It used to be `TRUE`
  whenever the SD was past the single-peak line, even when no sample reached
  that SD at all: a shape claim on statistics that contradict each other,
  and plainly wrong on a two-value scale. Applies to SPRITE too, where an
  empty run leaves open whether samples exist. (`b7e234d`)

**SPRITE**

- **The search walks differently**, so sample sets differ from before, and
  coverage rises. Every shift moves its first value up or down at random,
  which reaches samples behind an exactly restricted value (`4f2b079`); a
  compensating value may move several grid steps
  (`cf5c659`), and one attempt in ten starts from a random fill (`7054029`).
  On fine grids (`items` near 100 on a wide scale), the per-attempt step limit
  now grows with the grid, so high SDs are reached where every attempt used to
  fail (`cbdd3b7`).
- **Acceptance is CLOSURE's integer rule.** A sample is kept when its exact
  integer sum and `n·Σx² − (Σx)²` lie within CLOSURE's bounds, not by comparing
  a float SD. Results differ only for samples sitting on a bound, and on scale
  values in the millions. (`15b08ab`)
- **Small solution spaces take longer and miss fewer samples.** The duplicate
  rate may stop a search only after 5,000 successful draws; tiny cases take
  about 5 ms instead of 0.15 ms. Where draws are expensive, this floor sets the
  run time: mean 3, SD 2, `n = 1000` on 1–5 with tolerances 0.005 and 0.001
  has 23 samples, and SPRITE finds about 21 of them in 4–5 s (it used to find
  none). With tolerances of 0.05 the same mean and SD admit about a million
  samples, so a run without `stop_after` goes on until the duplicate rate or
  the attempt cap ends it. (`33bb164`, `38adc9d`, `7223cc7`)
- **Hopeless totals are skipped.** At a fixed total, `n·Σx² − (Σx)²` moves
  in steps of `2n`, so a narrow SD band misses some totals. SPRITE now draws
  only totals that can reach it; aiming at the others ran each attempt to
  the loop limit, which `cbdd3b7` made `n·k`: mean 5000.01, SD 0.1,
  `n = 1000` on 0–10000 took 25.6 s for 4 samples, now 0.47 s. (`b4929f7`)
- **One attempt cap for both modes.** A search makes at most 20 attempts per
  sample asked for, between 5,000 and 100 million, and 100 million without
  `stop_after`. In memory, a run without `stop_after` used to have no
  practical bound; streaming with `stop_after` used to try up to 100 million
  times. (`533ea9a`)
- **Hopeless SDs return at once with no samples**, including when fixed
  responses (restrictions) rule the SD out, and when the SD is wider than any
  whole-number sample allows (on 1–5 with n = 5 and mean 3.20, anything above
  2.05). (`15d2f6c`, `72bcf94`, `08d8e80`)
- **Near the narrowest possible SD, runs finish in milliseconds.** An attempt
  gives up when no move is left, or when ten shifts in a row bring it no closer
  to the SD. Mean 3, SD 0.08, `n = 300` on 1–5 took 66 s and now takes about
  35 ms. (`abae5c7`, `38adc9d`)
- Memory mode no longer prints warnings to stderr when it stops early.
  (`df52c88`)
- **A mean just past the scale is accepted within its rounding error**, as
  CLOSURE accepts it: 5.004 ± 0.005 on 1–5 finds the sample of all 5s, where
  it used to be an input error. (`bd050ad`)
- Restriction keys are the output grid's own labels. At `items` = 40, 56 and
  80, a value ending in exactly half a hundredth used to need a different key
  from the one it is labelled with in the results. Matters only if
  `restrict_exact` or `restrict_min` is used. (`f2e83a4`)

**Shapes**

- **Near-uniform samples are flat.** A sample is flat when its tallest bar
  exceeds its shortest by less than the cutoff, so `(30, 30, 30, 30, 29)` is
  flat. The tallest bar used to be a mode at every cutoff, so that sample read
  as a floor effect and `(29, 30, 30, 30, 29)` as a bell. `n_flat` and
  `band_n_flat` rise; the one-mode classes fall. On scales with many values and
  a small `n` many more samples are flat. (`f862887`)
- **A single peak reaches a scale end when the bars between are within the
  cutoff of it.** Whether a peak was a bell or a floor effect used to turn on
  the exact position of the tallest bar: at a cutoff of 5,
  `(31, 29, 30, 5, 5)` was a floor effect and `(30, 29, 31, 5, 5)` a bell.
  Both are floor effects now, as is `(19, 21, 2, 2, 6)`. `j_shape_low` and
  `j_shape_high` can become `TRUE` where they were `FALSE`, and
  `n_one_mode_interior` falls: for mean 2.1, SD 1.3, `n = 50` on 1–5, from 3
  to 1. (`d3749b6`)
- Equal lower peaks separated by a dip below the cutoff merge into one mode,
  as tied tallest runs already did: `(8, 7, 8, 2, 20)` has two modes, not
  three, matching its mirror image. (`dc2cf02`)
- The unimodality deficit has the same values and is computed in linear time,
  which matters only on very wide grids. (`9c357f3`)

---

## 6. New errors

All of these arrive in R as the character string the binding returns. unsum
already turns that into `abort_in_export()`.

| Condition | Error | Before |
|---|---|---|
| More than 100,000 scale values (CLOSURE), or grid values `(scale_max − scale_min) · items + 1` (SPRITE) | `InputValidation` | CLOSURE could list billions of seeds; SPRITE spent 40 MB per sample. `count_closure_combinations()` has no such limit. |
| CLOSURE: `n` above 1,000,000 | `InputValidation` | the search asked for memory in proportion to `n`, tens of GB near `i32::MAX`, and aborted R when the allocation failed. `count_closure_combinations()` has no such limit. |
| SPRITE: `n` above 1,000,000 (after the target, `9102500`) | `InputValidation` | each attempt held all `n` values, gigabytes per thread near `i32::MAX`, and could abort R the same way |
| CLOSURE: `scale_min == scale_max` | `InputValidation` | every sample `Flat`, so an exhaustive run "proved" the data not unimodal |
| SPRITE: `items > 100` | `InputValidation` | neighbouring grid values shared a key in hundredths |
| SPRITE: scale values beyond ±21,474,836 | `InputValidation` | panic building the output grid |
| SPRITE: an infinite SD or tolerance | `InputValidation` | an empty result |
| SPRITE: a mean outside the scale by more than its rounding error (5.006 ± 0.005 on 1–5) | `InputValidation`, as before, but 5.004 ± 0.005 now runs. Since `83ef07b` no error: no samples, marked exhaustive (section 9) | any mean outside the scale was an error |
| SPRITE: restrictions fixing more responses than `n`, however large the counts | `InputValidation` | a huge count panicked or tried to allocate terabytes |
| A prominence cutoff not above 0 and below 1 (unsum exposes the cutoffs since adopting `c7a196c`) | `InputValidation` | a cutoff of 5 meant as 5% classified every sample as flat |

---

## 7. Multi-item SPRITE samples are rounded to hundredths

SPRITE reports samples in hundredths of a scale point: `results.sample(i)`
and the `value_hundredths` column of `scale_values.parquet` give 150 for 1.5.
When `items` does not divide 100 (3, 6, 7, 9, …) those are **rounded**: at
`items = 3` the grid value 4/3 is 133. The sample itself met the mean and SD
on the exact values, but statistics recomputed from rounded hundredths can
miss a tight tolerance. (`e030a5b`)

For anything computed from multi-item samples, use the exact values:
`scale_values.parquet`'s `value` column, or `counts.grid().values()` in the
binding, with the per-value counts. For `items` = 1, 2, 4, 5, 10, 20, 25, 50
and 100 the hundredths are exact.

---

## 8. Commit index

Commits since `5d63b62` that affect unsum; the rest are tests, docs, tooling
and refactors.

| Commit | Effect on unsum |
|---|---|
| `490a6c3` | `prominence` argument on the four entry points (3) |
| `f862887` | Near-uniform samples are flat; `bar_gap_*` columns (3, 4, 5) |
| `a248020` | `second_peak_*` and `edge_drop_*` columns (3) |
| `7bf2a52` | `single_peak_ceiling` and `beyond_single_peak` in `metrics_horns` (3) |
| `eb5d4ef` | `beyond_single_peak` also uses the largest SD of a single-peaked histogram at the actual `n` (5) |
| `9102500` | SPRITE refuses `n` above 1,000,000 (6) |
| `c7a196c` | `closure_count_details` (1, row 5a) |
| `040ca2c` | `beyond_single_peak` uses the exact largest single-peaked SD at the actual `n` and mean (3) |
| `ea27622`, `dd9da52` | `beyond_single_peak` uses the bound at the reported mean, proved for every mean (3) |
| `08d8e80` | SPRITE rejects SDs wider than any whole-number sample up front (5) |
| `b7e234d` | `beyond_single_peak` is `FALSE` on an empty result (5) |
| `d3749b6` | A single peak's edge is decided by the bars within the cutoff (5) |
| `dc2cf02` | Equal lower peaks merge (5) |
| `47784a3` | Cutoffs passed as `prominence` must lie strictly between 0 and 1 (6) |
| `ce0783d` | Complete empty runs are exhaustive; real `n` in `modality_prominence` (5) |
| `ae301d4`, `80085ce` | No stack overflow at large `n` (5) |
| `535674b` | CLOSURE lists samples for `n` up to 1,000,000 (6) |
| `bd050ad` | SPRITE accepts a mean past the scale within its rounding error (5, 6) |
| `bc29dec` | Wide CLOSURE scales are fast; at most 100,000 scale values (5, 6) |
| `72d2f41` | Exact bounds at large `n` (5) |
| `93cf367` | Limited runs below their limit are exhaustive (5) |
| `4f2b079`, `cf5c659`, `7054029`, `cbdd3b7` | SPRITE reaches more samples (5) |
| `15b08ab` | SPRITE accepts by CLOSURE's integer rule (5) |
| `33bb164`, `38adc9d`, `abae5c7`, `7223cc7` | SPRITE run times on small and hard cases (5) |
| `b4929f7` | SPRITE skips totals the SD cannot be reached from: wide grids with a narrow SD are fast again (5) |
| `533ea9a` | One SPRITE attempt cap for memory and streaming (5) |
| `15d2f6c`, `72bcf94` | SPRITE returns at once on hopeless SDs (5) |
| `f2e83a4` | SPRITE restriction keys follow the grid labels (5) |
| `4f2b079`, `236c6cc`, `6a1290e`, `67af72f`, `f55bf11` | New input errors (6) |
| `e030a5b` | Multi-item SPRITE hundredths are rounded (7) |
| `df52c88` | No stderr warnings from in-memory SPRITE (5) |
| `03a04da`, `2325170` | f32 inputs keep samples on a bound, and only those; unsum passes f64, so nothing changes |
| `45ca5dd` | `edge_drop` is measured towards the end with the smaller drop, as before; only its description changed |
| `c718a69` | `file_path = ""` means the current directory; unsum always passes a folder |
| `cbc8fb6` | Entry points and counters take one `Summary`; CLOSURE takes no `items` (9) |
| `ef88b52` | `RestrictionsOption::Default` is `RangeObserved`; the default is `Null` (9) |
| `83ef07b` | SPRITE runs CLOSURE's input checks; proven-empty SPRITE results are exhaustive (9) |
| `a8ce8c4` | Parquet output is the default `parquet` feature; nothing to change (9) |

---

## 9. After `0e79e9a`: `Summary`, `RangeObserved`, optional Parquet

Against these commits the binding fails with seven errors, and with the patch
below it compiles without warnings (*verified*: `cargo check` of unsum's
`src/rust` at `2ea3a45`, on branch `closure-core-b83a0e0`, against
closure-core `822d101`). The patch applies there with `git apply`; on other
unsum revisions the line numbers move, but the edits are the same:

- Build one `Summary` from the seven reported values in
  `create_combinations` and pass it to all four entry points. Drop
  `items_val` from the two CLOSURE calls; SPRITE still takes it, right after
  the summary.
- Wrap the seven values in `Summary { .. }` in `count_closure_combinations`
  and `count_closure_details`.
- Map `restrict_min = "default"` to `RestrictionsOption::RangeObserved`. The
  R-side name can stay; unsum's default, `NULL`, is still `Null`.

Results that change:

- An empty SPRITE result is `exhaustive = TRUE` in `modality_summary` when
  SPRITE proved before searching that no sample exists, as for an SD no
  sample on the scale reaches. It used to be `FALSE`, which read as "SPRITE
  may have missed samples". unsum's warning for an empty result can then
  say that the statistics are internally inconsistent, as it does for
  CLOSURE; `a69f07f` does so in memory mode, with a test and a `NEWS.md`
  line.
- SPRITE with a mean beyond the scale by more than its rounding error
  returns no samples instead of an error, and invalid SPRITE input gets
  CLOSURE's error messages. unsum checks the mean against the scale, and
  the other inputs, in R first, so its users see neither.

`a69f07f` passes `devtools::test()` against closure-core `ccafc57`, built
from a local path because these commits are not on GitHub yet (*verified*).

unsum builds closure-core with its default features, so the `parquet`
feature (`a8ce8c4`) changes nothing for it.

```diff
--- a/src/rust/src/lib.rs
+++ b/src/rust/src/lib.rs
@@ -3,6 +3,7 @@
     closure_count, closure_count_details, closure_parallel, closure_parallel_streaming, sprite_parallel,
     sprite_parallel_streaming, FrequencyDist, ModalityCounts, ModalityPairs, OutputFormat,
     ProminenceThresholds, RestrictionsMinimum, RestrictionsOption, ResultListFromMeanSdN, StreamingConfig,
+    Summary,
 };
 /// This is part of unsum, an R package that uses extendr for Rust integration
 use extendr_api::prelude::*;
@@ -243,7 +244,7 @@
     // Check if it's a special string "default"
     if let Some(s) = robj.as_str() {
         if s == "default" {
-            return Ok(RestrictionsOption::Default);
+            return Ok(RestrictionsOption::RangeObserved);
         }
     }
 
@@ -355,7 +356,7 @@
 ) -> Robj {
     // Invalid input is an error, not a count of 0; report it the way
     // `create_combinations()` does.
-    match closure_count(
+    match closure_count(Summary {
         mean,
         sd,
         n,
@@ -363,7 +364,7 @@
         scale_max,
         rounding_error_mean,
         rounding_error_sd,
-    ) {
+    }) {
         Ok(count) => Robj::from(count),
         Err(e) => Robj::from(format!("CLOSURE error: {}", e)),
     }
@@ -383,7 +384,7 @@
     rounding_error_mean: f64,
     rounding_error_sd: f64,
 ) -> Robj {
-    let details = match closure_count_details(
+    let details = match closure_count_details(Summary {
         mean,
         sd,
         n,
@@ -391,7 +392,7 @@
         scale_max,
         rounding_error_mean,
         rounding_error_sd,
-    ) {
+    }) {
         Ok(details) => details,
         Err(e) => return Robj::from(format!("CLOSURE error: {}", e)),
     };
@@ -447,6 +448,15 @@
     prominence_band: Vec<f64>,
 ) -> Robj {
     let technique_upper = technique.to_uppercase();
+    let summary = Summary {
+        mean,
+        sd,
+        n,
+        scale_min,
+        scale_max,
+        rounding_error_mean,
+        rounding_error_sd,
+    };
 
     // The shape cutoffs; closure-core checks that they are fractions of `n`
     let prominence = Some(ProminenceThresholds {
@@ -496,27 +506,14 @@
         // Use streaming mode - writes directly to disk without keeping results in memory
         let result = if technique_upper == "CLOSURE" {
             closure_parallel_streaming(
-                mean,
-                sd,
-                n,
-                scale_min,
-                scale_max,
-                rounding_error_mean,
-                rounding_error_sd,
-                items_val,
+                summary,
                 streaming_config,
                 stop_after,
                 prominence.clone(),
             )
         } else {
             sprite_parallel_streaming(
-                mean,
-                sd,
-                n,
-                scale_min,
-                scale_max,
-                rounding_error_mean,
-                rounding_error_sd,
+                summary,
                 items_val,
                 restrict_exact_parsed,
                 restrict_min_parsed,
@@ -545,27 +542,14 @@
     // Default mode: use parallel without writing to disk
     let results = if technique_upper == "CLOSURE" {
         closure_parallel(
-            mean,
-            sd,
-            n,
-            scale_min,
-            scale_max,
-            rounding_error_mean,
-            rounding_error_sd,
-            items_val,
+            summary,
             None, // No parquet config - just return results in memory
             stop_after,
             prominence.clone(),
         )
     } else {
         sprite_parallel(
-            mean,
-            sd,
-            n,
-            scale_min,
-            scale_max,
-            rounding_error_mean,
-            rounding_error_sd,
+            summary,
             items_val,
             restrict_exact_parsed,
             restrict_min_parsed,
```
