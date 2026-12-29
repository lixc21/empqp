//! Self-contained Rust quickstart for `empQP`.
//!
//! Solves a 2-variable, 2-parameter constrained quadratic program offline,
//! verifies the resulting partition, and evaluates sample parameter queries.
//!
//! Run with:
//! ```bash
//! cargo run --release -p empqp-offline --example quickstart
//! ```

use std::process::ExitCode;

use empqp_core::types::{MpqpRaw, SolveSettings, SolveStatus};
use empqp_offline::solve_with_settings;
use empqp_online::{EvalPrecision, ExplicitEvaluator, OnlineSolver};
use empqp_verify::verify_solution;

/// Construct a small strictly convex 2D parametric QP in memory.
fn build_example_qp() -> MpqpRaw {
    MpqpRaw {
        n: 2,
        m: 5,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 1,
        h: vec![
            2.0, 0.3, //
            0.3, 1.8, //
        ],
        f: vec![0.1, -0.1],
        f_th: vec![
            -1.5, 0.2, //
            -0.2, -1.4, //
        ],
        a: vec![
            1.0, 0.0, // z0 <= 0.5
            -1.0, 0.0, // -z0 <= 0.5
            0.0, 1.0, // z1 <= 0.4
            0.0, -1.0, // -z1 <= 0.4
            1.0, 1.0, // z0 + z1 <= 0.65 + 0.1 * theta0
        ],
        b: vec![0.5, 0.5, 0.4, 0.4, 0.65],
        b_th: vec![
            0.0, 0.0, //
            0.0, 0.0, //
            0.0, 0.0, //
            0.0, 0.0, //
            0.1, 0.0, //
        ],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    }
}

fn main() -> ExitCode {
    let raw = build_example_qp();

    // 1. Solve offline into exact piecewise-affine critical regions.
    let sol = solve_with_settings(&raw, &SolveSettings::default());
    if sol.status != SolveStatus::Solved {
        eprintln!("Offline solve did not succeed: {:?}", sol.status);
        return ExitCode::FAILURE;
    }

    // 2. Independently verify KKT optimality, non-overlap, and coverage.
    let report = verify_solution(&raw, &sol);
    if !report.passed {
        eprintln!("Verification failed: {:?}", report.status);
        return ExitCode::FAILURE;
    }

    println!(
        "Solved {} critical regions (verified={}, max KKT residual={:.2e})",
        sol.n_regions, report.passed, report.max_kkt_err
    );

    // 3. Build an explicit evaluator (with direct online fallback) and query sample points.
    let online = match OnlineSolver::from_raw(&raw) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("Failed to initialize online fallback solver: {err}");
            return ExitCode::FAILURE;
        }
    };
    let eval = ExplicitEvaluator::with_online_fallback(sol, online)
        .with_precision(EvalPrecision::AdaptiveEft106);

    for theta in [[0.05, -0.05], [0.85, 0.10], [0.55, 0.75], [-0.90, -0.90]] {
        let out = eval.evaluate(&theta);
        println!(
            "  theta=[{:+.2}, {:+.2}] -> region={:?}, z*=[{:+.4}, {:+.4}]",
            theta[0], theta[1], out.region_idx, out.z[0], out.z[1]
        );
    }

    ExitCode::SUCCESS
}
