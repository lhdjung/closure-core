#[path = "common/mod.rs"]
mod common;
use common::CASES;

use closure_core::{
    closure_parallel, closure_parallel_streaming, OutputFormat, StreamingConfig, Summary,
};
use std::time::Instant;

fn main() {
    let out_dir = std::env::temp_dir().join("closure_benchmark_streaming");
    std::fs::create_dir_all(&out_dir).unwrap();
    let out_path = format!("{}/", out_dir.to_string_lossy());

    println!("closure_parallel() vs closure_parallel_streaming() — head-to-head benchmark");
    println!("All cases use items=1, batch_size=1000, stop_after=None");
    println!("* = wider rounding tolerance (0.1 instead of 0.05)");
    println!();
    println!(
        "{:<15} {:>10} {:>12} {:>12} {:>10}",
        "Case", "Count", "parallel()", "streaming()", "Overhead"
    );
    println!("{}", "-".repeat(65));

    // Untimed warm-up, so the first case doesn't pay for starting rayon's pool.
    let c = &CASES[0];
    closure_parallel::<f64, i32>(
        Summary {
            mean: c.mean,
            sd: c.sd,
            n: c.n,
            scale_min: c.scale_min,
            scale_max: c.scale_max,
            rounding_error_mean: c.re_mean,
            rounding_error_sd: c.re_sd,
        },
        None,
        None,
        None,
    )
    .unwrap();

    for c in CASES {
        let start = Instant::now();
        let results = closure_parallel::<f64, i32>(
            Summary {
                mean: c.mean,
                sd: c.sd,
                n: c.n,
                scale_min: c.scale_min,
                scale_max: c.scale_max,
                rounding_error_mean: c.re_mean,
                rounding_error_sd: c.re_sd,
            },
            None,
            None,
            None,
        )
        .unwrap();
        let t_parallel = start.elapsed();
        let count = results.results.len();

        let config = StreamingConfig {
            file_path: out_path.clone(),
            batch_size: 1000,
            show_progress: false,
            format: OutputFormat::default(),
        };
        let start = Instant::now();
        closure_parallel_streaming::<f64, i32>(
            Summary {
                mean: c.mean,
                sd: c.sd,
                n: c.n,
                scale_min: c.scale_min,
                scale_max: c.scale_max,
                rounding_error_mean: c.re_mean,
                rounding_error_sd: c.re_sd,
            },
            config,
            None,
            None,
        )
        .unwrap();
        let t_streaming = start.elapsed();

        let overhead = (t_streaming.as_secs_f64() / t_parallel.as_secs_f64() - 1.0) * 100.0;

        println!(
            "{:<15} {:>10} {:>9.3} ms {:>9.3} ms {:>+9.1}%",
            c.label(),
            count,
            t_parallel.as_secs_f64() * 1000.0,
            t_streaming.as_secs_f64() * 1000.0,
            overhead,
        );
    }

    std::fs::remove_dir_all(&out_dir).ok();
}
