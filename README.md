# CLOSURE: complete listing of original samples of underlying raw evidence

Implements the novel CLOSURE technique for efficiently reconstructing all possible distributions of raw data from summary statistics. It is not about the Rust feature called closure.

The crate is mostly meant to serve as a backend for the R package [unsum](https://lhdjung.github.io/unsum/).

You will likely only need `closure_parallel()`.

Most of the code was written by Claude models, starting from a translation of Python code by Nathanael Larigaldie.

## Example

Enter summary data reported in a paper and call `closure_parallel()`.

```rust
use closure_core::{closure_parallel, Summary};

let summary = Summary {
    mean: 5.0,
    sd: 2.78,
    n: 30,
    scale_min: 1,
    scale_max: 7,
    rounding_error_mean: 0.005,
    rounding_error_sd: 0.005,
};

// No Parquet output, no limit on the number of samples, default shape cutoffs
let results = closure_parallel(summary, None, None, None).unwrap();
println!("{} samples", results.results.len());
```

To count the samples without listing them, call `closure_count(summary)`.

## Features

- `parquet` (default): write results to Parquet files, in memory mode or
  streaming. Without it the crate builds without arrow and parquet and
  returns results in memory only.

#### License

<sup>
Licensed under either of <a href="LICENSE-APACHE">Apache License, Version
2.0</a> or <a href="LICENSE-MIT">MIT license</a> at your option.
</sup>

<br>

<sub>
Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in this crate by you, as defined in the Apache-2.0 license, shall
be dual licensed as above, without any additional terms or conditions.
</sub>