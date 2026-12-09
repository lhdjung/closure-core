use closure_core::{closure_parallel, Summary};
/// Benchmark to demonstrate the performance improvement of stop_after with a larger problem
use std::time::Instant;

fn main() {
    println!("Benchmarking stop_after with a larger problem\n");
    println!("Parameters: mean=3.0, sd=1.0, n=100, scale=[1,5], errors=0.05\n");

    // Benchmark with stop_after = 1
    println!("Testing stop_after = 1 (sequential fast path):");
    let start = Instant::now();
    let result = closure_parallel::<f64, i32>(
        Summary {
            mean: 3.0,
            sd: 1.0,
            n: 100,
            scale_min: 1,
            scale_max: 5,
            rounding_error_mean: 0.05,
            rounding_error_sd: 0.05,
        },
        None,
        Some(1),
        None,
    )
    .unwrap();
    let duration_1 = start.elapsed();
    println!("  Duration: {:?}", duration_1);
    println!("  Samples found: {}", result.results.len());
    println!();

    // Benchmark with stop_after = 10
    println!("Testing stop_after = 10 (sequential fast path):");
    let start = Instant::now();
    let result = closure_parallel::<f64, i32>(
        Summary {
            mean: 3.0,
            sd: 1.0,
            n: 100,
            scale_min: 1,
            scale_max: 5,
            rounding_error_mean: 0.05,
            rounding_error_sd: 0.05,
        },
        None,
        Some(10),
        None,
    )
    .unwrap();
    let duration_10 = start.elapsed();
    println!("  Duration: {:?}", duration_10);
    println!("  Samples found: {}", result.results.len());
    println!();

    // Benchmark with stop_after = 100
    println!("Testing stop_after = 100 (sequential fast path):");
    let start = Instant::now();
    let result = closure_parallel::<f64, i32>(
        Summary {
            mean: 3.0,
            sd: 1.0,
            n: 100,
            scale_min: 1,
            scale_max: 5,
            rounding_error_mean: 0.05,
            rounding_error_sd: 0.05,
        },
        None,
        Some(100),
        None,
    )
    .unwrap();
    let duration_100 = start.elapsed();
    println!("  Duration: {:?}", duration_100);
    println!("  Samples found: {}", result.results.len());
    println!();

    // Benchmark with stop_after = 1000 (parallel path)
    println!("Testing stop_after = 1000 (parallel path):");
    let start = Instant::now();
    let result = closure_parallel::<f64, i32>(
        Summary {
            mean: 3.0,
            sd: 1.0,
            n: 100,
            scale_min: 1,
            scale_max: 5,
            rounding_error_mean: 0.05,
            rounding_error_sd: 0.05,
        },
        None,
        Some(1000),
        None,
    )
    .unwrap();
    let duration_1000 = start.elapsed();
    println!("  Duration: {:?}", duration_1000);
    println!("  Samples found: {}", result.results.len());
    println!();

    // First find out how many samples exist total
    println!("Finding total samples (full parallel search)...");
    let start = Instant::now();
    let result = closure_parallel::<f64, i32>(
        Summary {
            mean: 3.0,
            sd: 1.0,
            n: 100,
            scale_min: 1,
            scale_max: 5,
            rounding_error_mean: 0.05,
            rounding_error_sd: 0.05,
        },
        None,
        None,
        None,
    )
    .unwrap();
    let duration_full = start.elapsed();
    println!("  Duration: {:?}", duration_full);
    println!("  Total samples: {}", result.results.len());
    println!();

    println!("Summary:");
    println!(
        "  stop_after=1 is {:.2}x faster than full search",
        duration_full.as_secs_f64() / duration_1.as_secs_f64()
    );
    println!(
        "  stop_after=10 is {:.2}x faster than full search",
        duration_full.as_secs_f64() / duration_10.as_secs_f64()
    );
    println!(
        "  stop_after=100 is {:.2}x faster than full search",
        duration_full.as_secs_f64() / duration_100.as_secs_f64()
    );
    println!(
        "  stop_after=1000 is {:.2}x faster than full search",
        duration_full.as_secs_f64() / duration_1000.as_secs_f64()
    );
}
