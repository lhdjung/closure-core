use closure_core::{sprite_parallel, RestrictionsOption, Summary};

fn main() {
    let result = sprite_parallel(
        Summary {
            mean: 2.2,
            sd: 1.3,
            n: 23,
            scale_min: 1,
            scale_max: 5,
            rounding_error_mean: 0.05,
            rounding_error_sd: 0.05,
        },
        1,
        None,
        RestrictionsOption::Null,
        None,
        Some(5),
        None,
    )
    .unwrap();

    println!("Generated {} distributions", result.results.len());
    // stop_after is an upper bound: SPRITE may stop early with fewer
    assert!(!result.results.is_empty());
}
