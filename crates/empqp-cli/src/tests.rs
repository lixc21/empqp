//! Unit and end-to-end integration tests for `empqp-cli`.
//!
//! # Architectural Role
//! Verifies JSONL serialization helpers, CLI argument parsing, external JSON table loading,
//! remaining wall-clock timeout forwarding into `empqp-verify`, structural presolve pipelines,
//! and 1-thread vs 4-thread benchmark parity.
//!
//! # Core Test Suites
//! - `test_cli_json_escape_and_fmt_f64` & `test_cli_arg_helpers_and_fair_audit_json_wiring`:
//!   Validates string escaping, non-finite float formatting, and `JsonCursor` external table wiring.
//! - `test_cli_verify_respects_remaining_timeout_budget`: Ensures exhausted solve budgets abort verification cleanly.
//! - `test_presolve_symmetry_unused_decomp_bigm_verify_pass`, `test_4t_vs_1t_synthetic_benchmarks_verify_pass`,
//!   and `test_degenerate_synthetic_benchmarks_verify_pass`: End-to-end solve + independent verification suites.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use empqp_codegen_c::{
    generate_c99, CodegenBoundaryPolicy, CodegenIndexMode, CodegenOptions, OhddCodegenConfig,
    ScalarType, DEFAULT_FAST_BST_MAX_NODES, DEFAULT_INLINE_NODE_LIMIT, DEFAULT_LAW_DEDUP_TOL,
};
use empqp_core::io::{crc32_ieee, FLAG_ROW_MAJOR};
use empqp_core::types::{ExplicitSolution, MpqpRaw, SolveSettings, SolveStatus, R_MIN};
use empqp_cuda::CudaPrecision;
use empqp_offline::{solve_with_settings_prof, PhaseStats};
use empqp_online::{EvalPrecision, IndexMemoryReport, IndexMode, StaticWcetBounds, TopKRanking};
use empqp_verify::{
    audit_external_tier_a, build_fair_audit_row, compute_tier_b_distinct_laws, verify_solution,
    AuditStatus, VerifyReport, VerifyStatus,
};

use super::{
    build_settings, build_settings_full, build_verify_cc_args, cmd_bench, cmd_codegen_c,
    cmd_cuda_bench, cmd_eval_exact, cmd_eval_hybrid, cmd_fair_audit, cmd_solve, cmd_verify,
    compute_slice_max_abs_diff, compute_warm_max_diff, evaluate_cuda_pareto_gate, fmt_f64,
    format_codegen_c_jsonl, format_eval_exact_jsonl, format_fair_audit_jsonl, format_jsonl,
    format_sink_jsonl, format_solve_summary_full, format_solve_summary_sink, json_escape,
    load_queries_file_f64, next_arg, normalize_cli_args, parse_bench_args, parse_clip_bounds,
    parse_codegen_boundary_policy, parse_codegen_c_args, parse_codegen_index_mode,
    parse_cuda_bench_args, parse_eval_cert_tree_args, parse_eval_exact_args,
    parse_eval_hybrid_args, parse_external_table_json, parse_f64, parse_max_regions,
    parse_mem_bytes, parse_radius, parse_sink_kind, parse_solve_args, parse_timeout, parse_usize,
    parse_verify_args, resolve_cli_threads, sample_in_domain_queries, verify_batch_kkt_orig,
    verify_with_remaining_budget, BatchKktReport, CodegenCCliArgs, CudaBenchCliArgs, CudaBenchMode,
    EvalExactCliArgs, EvalHybridCliArgs, HybridFallbackMode, JsonCursor, LatencyStatsNs, SinkKind,
    SinkSummary, TierCounts, VerifyCliArgs,
};

#[test]
fn test_cli_json_escape_and_fmt_f64() {
    assert_eq!(json_escape("plain"), "\"plain\"");
    assert_eq!(
        json_escape("a\"b\\c\nd\re\t\u{0007}"),
        "\"a\\\"b\\\\c\\nd\\re\\t\\u0007\""
    );
    assert_eq!(fmt_f64(f64::NAN), "null");
    assert_eq!(fmt_f64(f64::INFINITY), "null");
    assert_eq!(fmt_f64(0.0), "0.0");
    assert_eq!(fmt_f64(-0.0), "0.0");
    assert_eq!(fmt_f64(1.25), "1.250000");
    assert_eq!(fmt_f64(1e-5), "1.000000e-5");
    assert_eq!(fmt_f64(2e7), "2.000000e7");
}

#[test]
fn test_cli_arg_helpers_and_fair_audit_json_wiring() {
    let args = vec![
        "--radius".to_string(),
        "1e-6".to_string(),
        "--threads".to_string(),
        "4".to_string(),
    ];
    let mut idx = 0;
    let r = parse_f64(&next_arg(&args, &mut idx, "--radius").unwrap(), "--radius").unwrap();
    assert!((r - 1e-6).abs() < 1e-18);
    idx += 1;
    let t = parse_usize(
        &next_arg(&args, &mut idx, "--threads").unwrap(),
        "--threads",
    )
    .unwrap();
    assert_eq!(t, 4);
    assert!(next_arg(&args, &mut idx, "--missing").is_err());
    assert!(parse_f64("not_a_float", "--radius").is_err());
    assert!(parse_usize("-5", "--threads").is_err());

    let raw = MpqpRaw {
        n: 1,
        m: 2,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 1,
        h: vec![1.0],
        f: vec![0.0],
        f_th: vec![-1.0],
        a: vec![1.0, -1.0],
        b: vec![0.5, 0.5],
        b_th: vec![0.0, 0.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let (sol, _, _) = solve_with_settings_prof(&raw, &SolveSettings::default());
    assert_eq!(sol.status, SolveStatus::Solved);

    let ext_json = r#"{
        "n": 1,
        "p": 1,
        "thmin": [-1.0],
        "thmax": [1.0],
        "n_eq": 0,
        "extra_ignored": {"nested": [true, false, null, "esc\"str"]},
        "regions": [
            {"a_orig": [-1.0, 1.0], "b_orig": [1.0, -0.5], "f_z": [0.0], "g_z": [-0.5]},
            {"a_orig": [-1.0, 1.0], "b_orig": [0.5, 0.5],  "f_z": [1.0], "g_z": [0.0]},
            {"a_orig": [-1.0, 1.0], "b_orig": [-0.5, 1.0], "f_z": [0.0], "g_z": [0.5]}
        ]
    }"#;
    let ext_tab = parse_external_table_json(ext_json).unwrap();
    assert_eq!(ext_tab.regions.len(), 3);
    let tier_a = audit_external_tier_a(&raw, &sol, &ext_tab);
    assert_eq!(tier_a.strict_status, AuditStatus::Pass);
    let tier_b = compute_tier_b_distinct_laws(&raw, &sol).unwrap();
    assert_eq!(tier_b.n_distinct_laws_gt_1e6, 3);
    let row = build_fair_audit_row("unit_1d", &tier_a, Some(&tier_b), 3, 0.001);
    let line = format_fair_audit_jsonl(&row);
    assert!(line.contains("\"id\":\"unit_1d\""));
    assert!(line.contains("\"strict_status\":\"Pass\""));
    assert!(line.contains("\"n_laws_gt_1e6\":3"));
}

#[test]
fn test_cli_verify_respects_remaining_timeout_budget() {
    let raw = MpqpRaw {
        n: 2,
        m: 4,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 1,
        h: vec![1.0, 0.0, 0.0, 2.0],
        f: vec![0.0, 0.0],
        f_th: vec![-1.0, 0.0, 0.0, -2.0],
        a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b: vec![0.4, 0.4, 0.3, 0.3],
        b_th: vec![0.0; 8],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let (sol, _, _) = solve_with_settings_prof(&raw, &SolveSettings::default());
    assert_eq!(sol.status, SolveStatus::Solved);

    // 1) Ample remaining budget (`timeout = 10.0s`, `wall_s = 0.2s` -> `rem = 9.8s`): MUST pass on 1T & 4T!
    let rep_ok = verify_with_remaining_budget(&raw, &sol, Some(10.0), 0.2, 1);
    assert!(
        rep_ok.passed,
        "ample remaining budget failed: {:?}",
        rep_ok.fail_reasons
    );
    assert_eq!(rep_ok.status, VerifyStatus::Pass);
    let rep_ok_4t = verify_with_remaining_budget(&raw, &sol, Some(10.0), 0.2, 4);
    assert!(
        rep_ok_4t.passed,
        "ample remaining budget 4T failed: {:?}",
        rep_ok_4t.fail_reasons
    );
    assert_eq!(rep_ok_4t.status, VerifyStatus::Pass);

    // 2) Exhausted budget (`timeout = 1.0s`, `wall_s = 1.25s` -> `rem = 0.0s`): MUST NOT turn into
    //    unbounded `None` — must immediately abort with `unresolved_gaps > 0` (`passed == false`)!
    let rep_exp = verify_with_remaining_budget(&raw, &sol, Some(1.0), 1.25, 1);
    assert!(
        !rep_exp.passed,
        "exhausted timeout budget falsely ran unbounded and passed!"
    );
    assert!(rep_exp.unresolved_gaps >= 1);
    assert_eq!(rep_exp.status, VerifyStatus::UnresolvedCoverage);
    assert!(
        rep_exp.elapsed_secs < 0.1,
        "exhausted budget took {:.3}s",
        rep_exp.elapsed_secs
    );
}

fn save_synthetic_mpqpbin(raw: &MpqpRaw, path: &Path) {
    let mut payload = Vec::new();
    let push_f64s = |buf: &mut Vec<u8>, xs: &[f64]| {
        for &v in xs {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    };
    push_f64s(&mut payload, &raw.h);
    push_f64s(&mut payload, &raw.f);
    push_f64s(&mut payload, &raw.f_th);
    push_f64s(&mut payload, &raw.a);
    push_f64s(&mut payload, &raw.b);
    push_f64s(&mut payload, &raw.b_th);
    push_f64s(&mut payload, &raw.thmin);
    push_f64s(&mut payload, &raw.thmax);
    push_f64s(&mut payload, &raw.ath);
    push_f64s(&mut payload, &raw.bth);
    for &idx in &raw.eq {
        payload.extend_from_slice(&idx.to_le_bytes());
    }
    let pad = (8 - (payload.len() % 8)) % 8;
    payload.extend(std::iter::repeat_n(0u8, pad));
    let payload_bytes = payload.len() as u64;
    let meta = raw.meta_json.as_bytes();
    payload.extend_from_slice(meta);
    let crc = crc32_ieee(&payload);

    let mut out = Vec::with_capacity(64 + payload.len());
    out.extend_from_slice(b"MPQPBIN\0");
    out.extend_from_slice(&1u32.to_le_bytes()); // version
    out.extend_from_slice(&(raw.flags | FLAG_ROW_MAJOR).to_le_bytes());
    out.extend_from_slice(&(raw.n as u32).to_le_bytes());
    out.extend_from_slice(&(raw.m as u32).to_le_bytes());
    out.extend_from_slice(&(raw.p as u32).to_le_bytes());
    out.extend_from_slice(&(raw.k_th as u32).to_le_bytes());
    out.extend_from_slice(&(raw.n_eq as u32).to_le_bytes());
    out.extend_from_slice(&(meta.len() as u32).to_le_bytes());
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&64u32.to_le_bytes());
    out.extend_from_slice(&payload_bytes.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes()); // reserved
    assert_eq!(out.len(), 64);
    out.extend_from_slice(&payload);
    fs::write(path, &out).expect("write synthetic mpqpbin");
}

#[test]
fn test_cli_verify_threads_parsing_and_passthrough() {
    let s = |vals: &[&str]| -> Vec<String> { vals.iter().map(|v| (*v).to_string()).collect() };

    // 1) `parse_verify_args`, `parse_bench_args`, `parse_timeout`, and `resolve_cli_threads`.
    assert_eq!(
        parse_verify_args(&s(&["prob.mpqpbin", "sol.empqpsol"])).unwrap(),
        VerifyCliArgs {
            raw_path: "prob.mpqpbin".to_string(),
            sol_path: "sol.empqpsol".to_string(),
            timeout: None,
            threads: 1,
        }
    );
    assert_eq!(
        parse_verify_args(&s(&[
            "prob.mpqpbin",
            "sol.empqpsol",
            "--threads",
            "4",
            "--timeout",
            "12.5"
        ]))
        .unwrap(),
        VerifyCliArgs {
            raw_path: "prob.mpqpbin".to_string(),
            sol_path: "sol.empqpsol".to_string(),
            timeout: Some(12.5),
            threads: 4,
        }
    );
    assert_eq!(
        parse_verify_args(&s(&["--threads", "0", "prob.mpqpbin", "sol.empqpsol"])).unwrap(),
        VerifyCliArgs {
            raw_path: "prob.mpqpbin".to_string(),
            sol_path: "sol.empqpsol".to_string(),
            timeout: None,
            threads: 0,
        }
    );
    assert!(parse_verify_args(&s(&["prob.mpqpbin", "sol.empqpsol", "--threads"])).is_err());
    assert!(parse_verify_args(&s(&["prob.mpqpbin", "sol.empqpsol", "--threads", "-2"])).is_err());
    assert!(parse_verify_args(&s(&["prob.mpqpbin", "sol.empqpsol", "--threads", "abc"])).is_err());
    assert!(parse_verify_args(&s(&["prob.mpqpbin"])).is_err());

    // Non-finite timeouts (`NaN`, `inf`, `-inf`) MUST be rejected explicitly across all subcommands.
    for bad_t in ["NaN", "inf", "-inf"] {
        assert!(parse_timeout(bad_t, "--timeout").is_err());
        assert!(
            parse_verify_args(&s(&["prob.mpqpbin", "sol.empqpsol", "--timeout", bad_t])).is_err()
        );
        assert!(parse_bench_args(&s(&["--files", "a.mpqpbin", "--timeout", bad_t])).is_err());
        assert!(cmd_solve(&s(&["prob.mpqpbin", "--timeout", bad_t])).is_err());
    }
    assert_eq!(parse_timeout("0", "--timeout").unwrap(), None);
    assert_eq!(parse_timeout("5.5", "--timeout").unwrap(), Some(5.5));

    // `parse_bench_args` + `resolve_cli_threads(0)` parity with `VerifyConfig::effective_threads`.
    let bench_parsed = parse_bench_args(&s(&[
        "--files",
        "a.mpqpbin,b.mpqpbin",
        "--threads",
        "0",
        "--timeout",
        "15",
        "--verify",
    ]))
    .unwrap();
    assert_eq!(bench_parsed.files.len(), 2);
    assert_eq!(bench_parsed.threads, 0);
    assert_eq!(bench_parsed.timeout, Some(15.0));
    assert!(bench_parsed.do_verify);
    assert!((1..=64).contains(&resolve_cli_threads(0)));
    assert_eq!(resolve_cli_threads(128), 64);
    assert!((1..=64).contains(&build_settings(R_MIN, Some(10.0), 0).threads));

    // 2) `verify_with_remaining_budget` 1T vs 4T vs auto + `build_settings(..., 0)` + NaN-safe `format_jsonl`.
    let (n, m, p) = (4usize, 8usize, 4usize);
    let (mut h, mut f_th, mut a) = (vec![0.0; n * n], vec![0.0; n * p], vec![0.0; m * n]);
    for j in 0..n {
        h[j * n + j] = 1.0;
        f_th[j * p + j] = -1.0;
        a[(2 * j) * n + j] = 1.0;
        a[(2 * j + 1) * n + j] = -1.0;
    }
    let raw_4d = MpqpRaw {
        n,
        m,
        p,
        k_th: 0,
        n_eq: 0,
        flags: 1,
        h,
        f: vec![0.0; n],
        f_th,
        a,
        b: vec![0.4; m],
        b_th: vec![0.0; m * p],
        thmin: vec![-1.0; p],
        thmax: vec![1.0; p],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    // `--threads 0` auto MUST solve cleanly (never return `InvalidInput`).
    let (sol_auto, _, _) = solve_with_settings_prof(&raw_4d, &build_settings(R_MIN, Some(20.0), 0));
    assert_eq!(sol_auto.status, SolveStatus::Solved);
    assert_eq!(sol_auto.n_regions, 81);

    let (sol_4d, _, _) = solve_with_settings_prof(&raw_4d, &build_settings(R_MIN, Some(20.0), 4));
    assert_eq!(sol_4d.status, SolveStatus::Solved);
    assert_eq!(sol_4d.n_regions, 81);
    let rep_1t = verify_with_remaining_budget(&raw_4d, &sol_4d, Some(20.0), 0.1, 1);
    let rep_4t = verify_with_remaining_budget(&raw_4d, &sol_4d, Some(20.0), 0.1, 4);
    let rep_auto = verify_with_remaining_budget(&raw_4d, &sol_4d, Some(20.0), 0.1, 0);
    assert!(rep_1t.passed && rep_4t.passed && rep_auto.passed);
    assert_eq!(rep_1t.max_kkt_err.to_bits(), rep_4t.max_kkt_err.to_bits());
    assert_eq!(rep_1t.max_kkt_err.to_bits(), rep_auto.max_kkt_err.to_bits());

    // NaN-safe `format_jsonl`: a NaN `rep.max_kkt_err` MUST render as `"max_kkt":null`, never `0.0`.
    let nan_rep = VerifyReport {
        max_kkt_err: f64::NAN,
        ..VerifyReport::default()
    };
    let nan_line = format_jsonl(
        "nan_case",
        &sol_4d,
        &PhaseStats::default(),
        0.1,
        0.01,
        Some(&nan_rep),
    );
    assert!(
        nan_line.contains("\"max_kkt\":null"),
        "NaN max_kkt_err was swallowed in JSONL: {nan_line}"
    );

    // 3) Self-contained synthetic end-to-end `cmd_solve`, `cmd_bench`, and `cmd_verify` (zero suite_root dependency!).
    let pid = std::process::id();
    let tmp_raw = env::temp_dir().join(format!("empqp_cli_synth_4d_{pid}.mpqpbin"));
    let tmp_sol = env::temp_dir().join(format!("empqp_cli_synth_4d_{pid}.empqpsol"));
    let tmp_bench_out = env::temp_dir().join(format!("empqp_cli_synth_4d_{pid}.jsonl"));
    save_synthetic_mpqpbin(&raw_4d, &tmp_raw);
    let raw_str = tmp_raw.to_str().unwrap();
    let sol_str = tmp_sol.to_str().unwrap();
    let bench_out_str = tmp_bench_out.to_str().unwrap();

    for t_str in ["4", "0"] {
        let solve_rc = cmd_solve(&s(&[
            raw_str,
            "--threads",
            t_str,
            "--timeout",
            "30",
            "--verify",
            "--out",
            sol_str,
        ]))
        .unwrap();
        assert_eq!(
            solve_rc,
            ExitCode::SUCCESS,
            "synthetic cmd_solve --threads {t_str} --verify failed"
        );
    }

    for t_str in ["1", "4", "0"] {
        let verify_rc = cmd_verify(&s(&[
            raw_str,
            sol_str,
            "--threads",
            t_str,
            "--timeout",
            "30",
        ]))
        .unwrap();
        assert_eq!(
            verify_rc,
            ExitCode::SUCCESS,
            "synthetic cmd_verify --threads {t_str} failed"
        );
    }

    for t_str in ["4", "0"] {
        let bench_rc = cmd_bench(&s(&[
            "--files",
            raw_str,
            "--threads",
            t_str,
            "--timeout",
            "30",
            "--verify",
            "--out",
            bench_out_str,
        ]))
        .unwrap();
        assert_eq!(
            bench_rc,
            ExitCode::SUCCESS,
            "synthetic cmd_bench --threads {t_str} --verify failed"
        );
        let bench_text = fs::read_to_string(&tmp_bench_out).expect("read bench out jsonl");
        assert!(
            bench_text.contains("\"verify_pass\":true") && bench_text.contains("\"n_cr\":81"),
            "unexpected cmd_bench output for --threads {t_str}: {bench_text}"
        );
    }

    let _ = fs::remove_file(&tmp_raw);
    let _ = fs::remove_file(&tmp_sol);
    let _ = fs::remove_file(&tmp_bench_out);
}

#[test]
fn test_presolve_symmetry_unused_decomp_bigm_verify_pass() {
    let mk = |n, m, p, h, f, f_th, a, b, b_th, thmin, thmax| MpqpRaw {
        n,
        m,
        p,
        k_th: 0,
        n_eq: 0,
        flags: 1,
        h,
        f,
        f_th,
        a,
        b,
        b_th,
        thmin,
        thmax,
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };

    // 1) S_3 x Z_2 Symmetry (|G| = 12, 27 regions)
    let raw_sym = mk(
        3,
        6,
        3,
        vec![2.0, 0.25, 0.25, 0.25, 2.0, 0.25, 0.25, 0.25, 2.0],
        vec![0.0; 3],
        vec![-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0],
        vec![
            1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
            -1.0,
        ],
        vec![0.3; 6],
        vec![0.0; 18],
        vec![-1.0; 3],
        vec![1.0; 3],
    );
    let (sol_sym, ps_sym, _) = solve_with_settings_prof(&raw_sym, &SolveSettings::default());
    assert_eq!(ps_sym.presolve.sym_order, 12);
    assert_eq!(sol_sym.n_regions, 27);
    let rep_sym = verify_solution(&raw_sym, &sol_sym);
    assert!(
        rep_sym.passed,
        "Symmetry failed verify: {:?}",
        rep_sym.fail_reasons
    );

    // 2) Unused parameter elimination (col 1 unused)
    let raw_unused = mk(
        1,
        2,
        3,
        vec![1.0],
        vec![0.0],
        vec![-1.0, 0.0, -0.5],
        vec![1.0, -1.0],
        vec![0.4, 0.4],
        vec![0.0; 6],
        vec![-1.0, -2.0, -1.0],
        vec![1.0, 3.0, 1.0],
    );
    let (sol_unused, ps_unused, _) =
        solve_with_settings_prof(&raw_unused, &SolveSettings::default());
    assert_eq!(ps_unused.presolve.unused_params, 1);
    let rep_unused = verify_solution(&raw_unused, &sol_unused);
    assert!(
        rep_unused.passed,
        "unused-parameter reduction failed verify: {:?}",
        rep_unused.fail_reasons
    );

    // 3) Independent 2-block decomposition (3 x 3 = 9 regions)
    let raw_decomp = mk(
        2,
        4,
        2,
        vec![1.0, 0.0, 0.0, 2.0],
        vec![0.0, 0.0],
        vec![-1.0, 0.0, 0.0, -2.0],
        vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        vec![0.4, 0.4, 0.3, 0.3],
        vec![0.0; 8],
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let (sol_decomp, ps_decomp, _) =
        solve_with_settings_prof(&raw_decomp, &SolveSettings::default());
    assert_eq!(ps_decomp.presolve.decomposed_blocks, 2);
    assert_eq!(sol_decomp.n_regions, 9);
    let rep_decomp = verify_solution(&raw_decomp, &sol_decomp);
    assert!(
        rep_decomp.passed,
        "block decomposition failed verify: {:?}",
        rep_decomp.fail_reasons
    );

    // 4) Certified Big-M + duplicate tight row
    let mut a = vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, 1.0, 0.0, 1.0, 0.0];
    let mut b = vec![0.5, 0.5, 0.5, 0.5, 0.3, 0.3];
    let mut b_th = vec![0.0; 12];
    for k in 0..22 {
        let ang = (k as f64) * 0.29;
        a.push(ang.cos());
        a.push(ang.sin());
        b.push(500.0 + 10.0 * (k as f64));
        b_th.push(0.2);
        b_th.push(-0.1);
    }
    let raw_bm = mk(
        2,
        b.len(),
        2,
        vec![2.0, 0.3, 0.3, 2.0],
        vec![0.1, -0.1],
        vec![-1.5, 0.2, -0.2, -1.5],
        a,
        b,
        b_th,
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
    );
    let (sol_bm, ps_bm, _) = solve_with_settings_prof(&raw_bm, &SolveSettings::default());
    assert!(ps_bm.presolve.bigm_dropped >= 22);
    let rep_bm = verify_solution(&raw_bm, &sol_bm);
    assert!(
        rep_bm.passed,
        "Big-M failed verify: {:?}",
        rep_bm.fail_reasons
    );
}

#[test]
fn test_4t_vs_1t_synthetic_benchmarks_verify_pass() {
    let sorted_sets = |sol: &ExplicitSolution| -> Vec<Vec<u32>> {
        let mut v: Vec<Vec<u32>> = (0..sol.n_regions)
            .map(|r| sol.region_active_set(r).to_vec())
            .collect();
        v.sort();
        v
    };

    // Self-contained synthetic multi-region 4T-vs-1T parity & verification suite.
    let synthetic_cases: Vec<(&str, MpqpRaw)> = vec![
        // 1) Coupled 4D box + oblique inequalities (multi-region symmetric partition).
        ("synth_4d_coupled_oblique", {
            let (n, m, p) = (4usize, 10usize, 4usize);
            let mut h = vec![0.0; n * n];
            let mut f_th = vec![0.0; n * p];
            let mut a = vec![0.0; m * n];
            let mut b = vec![0.45; m];
            for j in 0..n {
                h[j * n + j] = 2.0 + 0.25 * (j as f64);
                if j + 1 < n {
                    h[j * n + (j + 1)] = 0.3;
                    h[(j + 1) * n + j] = 0.3;
                }
                f_th[j * p + j] = -2.0;
                if j + 1 < p {
                    f_th[j * p + (j + 1)] = 0.25;
                }
                a[(2 * j) * n + j] = 1.0;
                a[(2 * j + 1) * n + j] = -1.0;
            }
            // Oblique coupled sum bounds
            a[8 * n] = 1.0;
            a[8 * n + 1] = 1.0;
            a[8 * n + 2] = 0.5;
            b[8] = 0.7;
            a[9 * n] = -1.0;
            a[9 * n + 1] = -1.0;
            a[9 * n + 3] = 0.5;
            b[9] = 0.7;
            MpqpRaw {
                n,
                m,
                p,
                k_th: 0,
                n_eq: 0,
                flags: 1,
                h,
                f: vec![0.0; n],
                f_th,
                a,
                b,
                b_th: vec![0.0; m * p],
                thmin: vec![-1.0; p],
                thmax: vec![1.0; p],
                ath: Vec::new(),
                bth: Vec::new(),
                eq: Vec::new(),
                meta_json: String::new(),
            }
        }),
        // 2) Dense 3D mpQP with equality constraint (`n_eq = 1`) and polyhedral Theta (`k_th = 2`).
        ("synth_3d_eq_poly_theta", {
            let (n, m, p) = (4usize, 9usize, 3usize);
            let h = vec![
                3.0, 0.4, -0.2, 0.1, 0.4, 2.5, 0.3, -0.1, -0.2, 0.3, 2.2, 0.2, 0.1, -0.1, 0.2, 1.8,
            ];
            let f_th = vec![
                -1.8, 0.3, -0.1, 0.2, -1.6, 0.4, -0.2, 0.1, -1.5, 0.1, -0.3, 1.2,
            ];
            let a = vec![
                1.0, 1.0, 0.0, 1.0, // equality row 0
                1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0,
            ];
            let b = vec![0.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.6, 0.6];
            let mut b_th = vec![0.0; m * p];
            b_th[0] = 0.2;
            b_th[1] = -0.15;
            b_th[2] = 0.1;
            MpqpRaw {
                n,
                m,
                p,
                k_th: 2,
                n_eq: 1,
                flags: 1,
                h,
                f: vec![0.05, -0.05, 0.02, -0.03],
                f_th,
                a,
                b,
                b_th,
                thmin: vec![-1.0; p],
                thmax: vec![1.0; p],
                ath: vec![1.0, 1.0, 0.0, -1.0, 0.5, 1.0],
                bth: vec![1.3, 1.4],
                eq: vec![0],
                meta_json: String::new(),
            }
        }),
        // 3) Asymmetric 3D coupled mpQP with parametric RHS (`b_th != 0`).
        ("synth_3d_param_rhs", {
            let (n, m, p) = (3usize, 8usize, 3usize);
            let h = vec![2.4, 0.5, -0.3, 0.5, 2.0, 0.4, -0.3, 0.4, 1.9];
            let f_th = vec![-1.5, 0.4, -0.2, 0.3, -1.4, 0.5, -0.1, 0.2, -1.6];
            let a = vec![
                1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0,
                0.0, -1.0, 1.0, 1.0, 1.0, -1.0, 0.5, -1.0,
            ];
            let b = vec![0.45, 0.4, 0.5, 0.35, 0.45, 0.45, 0.75, 0.7];
            let mut b_th = vec![0.0; m * p];
            b_th[6 * p] = 0.2;
            b_th[6 * p + 1] = -0.15;
            b_th[7 * p + 2] = 0.25;
            MpqpRaw {
                n,
                m,
                p,
                k_th: 0,
                n_eq: 0,
                flags: 1,
                h,
                f: vec![0.1, -0.15, 0.05],
                f_th,
                a,
                b,
                b_th,
                thmin: vec![-1.0; p],
                thmax: vec![1.0; p],
                ath: Vec::new(),
                bth: Vec::new(),
                eq: Vec::new(),
                meta_json: String::new(),
            }
        }),
    ];

    for (name, raw) in &synthetic_cases {
        let (s1, _, _) = solve_with_settings_prof(raw, &build_settings(R_MIN, Some(20.0), 1));
        let (s4, _, _) = solve_with_settings_prof(raw, &build_settings(R_MIN, Some(20.0), 4));
        assert_eq!(s1.status, SolveStatus::Solved, "{name} 1T failed");
        assert_eq!(s4.status, SolveStatus::Solved, "{name} 4T failed");
        assert!(s4.n_regions >= 10, "{name} expected >= 10 regions");
        assert_eq!(
            s1.n_regions, s4.n_regions,
            "{name} n_regions mismatch 1T vs 4T"
        );
        assert_eq!(s4.diagnostics.inward_probes, 0, "{name} inward_probes > 0");
        assert_eq!(
            sorted_sets(&s1),
            sorted_sets(&s4),
            "{name} active-set multiset mismatch 1T vs 4T"
        );
        let rep = verify_solution(raw, &s4);
        assert!(
            rep.passed,
            "{name} 4T failed empqp-verify: {:?}",
            rep.fail_reasons
        );
    }
}

#[test]
fn test_degenerate_synthetic_benchmarks_verify_pass() {
    // Self-contained synthetic degenerate test suite:
    // covers fixed/point/line parameter domains, primal degeneracy (4-facet pyramid),
    // PSD rank-deficient Hessian, pure mpLP (`H = 0`), and scaled duplicate inequalities.
    let synthetic_degen: Vec<(&str, MpqpRaw)> = vec![
        // 1) Point parameter domain (`thmin == thmax`).
        (
            "synth_theta_point",
            MpqpRaw {
                n: 2,
                m: 4,
                p: 2,
                k_th: 0,
                n_eq: 0,
                flags: 1,
                h: vec![2.0, 0.2, 0.2, 1.5],
                f: vec![0.1, -0.2],
                f_th: vec![-1.0, 0.0, 0.0, -1.0],
                a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
                b: vec![0.4, 0.4, 0.4, 0.4],
                b_th: vec![0.0; 8],
                thmin: vec![0.3, -0.5],
                thmax: vec![0.3, -0.5],
                ath: Vec::new(),
                bth: Vec::new(),
                eq: Vec::new(),
                meta_json: String::new(),
            },
        ),
        // 2) Line / fixed-dimension parameter domain (1 fixed dim + 1 active dim).
        (
            "synth_theta_line_fixed_param",
            MpqpRaw {
                n: 2,
                m: 6,
                p: 3,
                k_th: 0,
                n_eq: 0,
                flags: 1,
                h: vec![2.0, 0.3, 0.3, 2.0],
                f: vec![0.0, 0.0],
                f_th: vec![-1.5, 0.2, 0.1, 0.1, -1.2, -0.4],
                a: vec![
                    1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, 1.0, 1.0, -1.0, -1.0,
                ],
                b: vec![0.5, 0.5, 0.5, 0.5, 0.65, 0.65],
                b_th: vec![0.0; 18],
                thmin: vec![-1.0, 0.25, -1.0],
                thmax: vec![1.0, 0.25, -1.0],
                ath: Vec::new(),
                bth: Vec::new(),
                eq: Vec::new(),
                meta_json: String::new(),
            },
        ),
        // 3) Primal-degenerate 4-facet square pyramid (`m = 4 > n = 3` active at apex).
        (
            "synth_primal_degenerate_pyramid",
            MpqpRaw {
                n: 3,
                m: 4,
                p: 3,
                k_th: 0,
                n_eq: 0,
                flags: 1,
                h: vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                f: vec![0.0; 3],
                f_th: vec![-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0],
                a: vec![1.0, 0.0, 1.0, -1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, -1.0, 1.0],
                b: vec![0.0; 4],
                b_th: vec![0.0; 12],
                thmin: vec![-1.0; 3],
                thmax: vec![1.0; 3],
                ath: Vec::new(),
                bth: Vec::new(),
                eq: Vec::new(),
                meta_json: String::new(),
            },
        ),
        // 4) Positive-semidefinite (rank-deficient) mpQP.
        (
            "synth_psd_rank_deficient",
            MpqpRaw {
                n: 2,
                m: 4,
                p: 2,
                k_th: 0,
                n_eq: 0,
                flags: 1,
                h: vec![1.0, 1.0, 1.0, 1.0],
                f: vec![0.2, -0.1],
                f_th: vec![-1.0, 0.3, -0.8, -0.5],
                a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
                b: vec![0.6, 0.6, 0.5, 0.5],
                b_th: vec![0.0; 8],
                thmin: vec![-1.0, -1.0],
                thmax: vec![1.0, 1.0],
                ath: Vec::new(),
                bth: Vec::new(),
                eq: Vec::new(),
                meta_json: String::new(),
            },
        ),
        // 5) Pure mpLP (`H = 0`) with scaled duplicate/redundant inequalities.
        (
            "synth_pure_mplp_redundant",
            MpqpRaw {
                n: 2,
                m: 6,
                p: 2,
                k_th: 0,
                n_eq: 0,
                flags: 1,
                h: vec![0.0; 4],
                f: vec![-1.0, -0.6],
                f_th: vec![0.0; 4],
                a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, 1.0, 1.0, 2.0, 2.0],
                b: vec![0.8, 0.8, 0.8, 0.8, 0.9, 1.8],
                b_th: vec![0.3, 0.0, 0.0, 0.2, 0.0, 0.3, 0.2, 0.0, 0.2, 0.2, 0.4, 0.4],
                thmin: vec![-0.5, -0.5],
                thmax: vec![0.5, 0.5],
                ath: Vec::new(),
                bth: Vec::new(),
                eq: Vec::new(),
                meta_json: String::new(),
            },
        ),
    ];

    for (name, raw) in &synthetic_degen {
        let (sol, _, _) = solve_with_settings_prof(raw, &build_settings(R_MIN, Some(20.0), 1));
        assert_eq!(
            sol.status,
            SolveStatus::Solved,
            "{name} solve status failed"
        );
        assert_eq!(sol.diagnostics.inward_probes, 0, "{name} inward_probes > 0");
        let rep = verify_solution(raw, &sol);
        assert!(
            rep.passed,
            "{name} failed empqp-verify: status={:?} kkt={} inter={} hrep={} ovlp={} gaps={} unres={} reasons={:?}",
            rep.status, rep.kkt_failures, rep.interior_failures, rep.hrep_mismatches,
            rep.overlap_errors, rep.true_gaps, rep.unresolved_gaps, rep.fail_reasons
        );
    }
}

#[test]
fn test_cli_new_flags_sinks_limits_output_options_and_verify() {
    let s = |vals: &[&str]| -> Vec<String> { vals.iter().map(|v| (*v).to_string()).collect() };

    // 1) `parse_mem_bytes`: pure bytes, case-insensitive units, 0 => None, invalid/negative/overflow errors.
    assert_eq!(parse_mem_bytes("0", "--max-mem").unwrap(), None);
    assert_eq!(parse_mem_bytes("0B", "--max-mem").unwrap(), None);
    assert_eq!(parse_mem_bytes("0kb", "--max-mem").unwrap(), None);
    assert_eq!(parse_mem_bytes("0MB", "--max-mem").unwrap(), None);
    assert_eq!(parse_mem_bytes("0GiB", "--max-mem").unwrap(), None);
    assert_eq!(parse_mem_bytes("1024", "--max-mem").unwrap(), Some(1024));
    assert_eq!(parse_mem_bytes("512b", "--max-mem").unwrap(), Some(512));
    assert_eq!(parse_mem_bytes("512B", "--max-mem").unwrap(), Some(512));
    assert_eq!(parse_mem_bytes("4k", "--max-mem").unwrap(), Some(4 * 1024));
    assert_eq!(parse_mem_bytes("4K", "--max-mem").unwrap(), Some(4 * 1024));
    assert_eq!(parse_mem_bytes("4kb", "--max-mem").unwrap(), Some(4 * 1024));
    assert_eq!(parse_mem_bytes("4KB", "--max-mem").unwrap(), Some(4 * 1024));
    assert_eq!(
        parse_mem_bytes("4KiB", "--max-mem").unwrap(),
        Some(4 * 1024)
    );
    assert_eq!(
        parse_mem_bytes("2m", "--max-mem").unwrap(),
        Some(2 * 1024 * 1024)
    );
    assert_eq!(
        parse_mem_bytes("2MB", "--max-mem").unwrap(),
        Some(2 * 1024 * 1024)
    );
    assert_eq!(
        parse_mem_bytes("2mib", "--max-mem").unwrap(),
        Some(2 * 1024 * 1024)
    );
    assert_eq!(
        parse_mem_bytes("1g", "--max-mem").unwrap(),
        Some(1024 * 1024 * 1024)
    );
    assert_eq!(
        parse_mem_bytes("1GB", "--max-mem").unwrap(),
        Some(1024 * 1024 * 1024)
    );
    assert_eq!(
        parse_mem_bytes("1GiB", "--max-mem").unwrap(),
        Some(1024 * 1024 * 1024)
    );
    for bad in [
        "",
        " ",
        "-1",
        "-10MB",
        "1.5GB",
        "12TB",
        "KB",
        "abc",
        "0XYZ",
        "18446744073709551615KB",
        "99999999999999999999999999999",
    ] {
        assert!(
            parse_mem_bytes(bad, "--max-mem").is_err(),
            "parse_mem_bytes must reject '{bad}'"
        );
    }

    // 2) `parse_max_regions` & `parse_sink_kind`.
    assert_eq!(parse_max_regions("0", "--max-regions").unwrap(), None);
    assert_eq!(parse_max_regions("25", "--max-regions").unwrap(), Some(25));
    assert!(parse_max_regions("-3", "--max-regions").is_err());
    assert!(parse_max_regions("abc", "--max-regions").is_err());

    assert_eq!(parse_sink_kind("full", "--sink").unwrap(), SinkKind::Full);
    assert_eq!(parse_sink_kind("count", "--sink").unwrap(), SinkKind::Count);
    assert_eq!(
        parse_sink_kind("boundary", "--sink").unwrap(),
        SinkKind::Boundary
    );
    assert_eq!(
        parse_sink_kind("lipschitz", "--sink").unwrap(),
        SinkKind::Lipschitz
    );
    assert_eq!(parse_sink_kind("COUNT", "--sink").unwrap(), SinkKind::Count);
    assert!(parse_sink_kind("unknown", "--sink").is_err());

    // 3) `parse_solve_args` & `parse_bench_args`: valid combinations + conflict rejections.
    let sa = parse_solve_args(&s(&[
        "p.mpqpbin",
        "--max-mem",
        "64MB",
        "--max-regions",
        "500",
        "--duals",
        "--value-fn",
        "--summary",
        "--output",
        "out.empqpsol",
    ]))
    .unwrap();
    assert_eq!(sa.max_mem, Some(64 * 1024 * 1024));
    assert_eq!(sa.max_regions, Some(500));
    assert_eq!(sa.sink, SinkKind::Full);
    assert!(!sa.no_laws && sa.compute_duals && sa.compute_value_fn && sa.summary);
    assert_eq!(sa.out_path, Some(PathBuf::from("out.empqpsol")));

    // `solve` conflict rejections (and removed `--dedup-laws` flag):
    for bad_args in [
        &["p.mpqpbin", "--sink", "count", "--verify"][..],
        &["p.mpqpbin", "--sink", "boundary", "--verify"][..],
        &["p.mpqpbin", "--sink", "lipschitz", "--verify"][..],
        &["p.mpqpbin", "--sink", "count", "--out", "s.empqpsol"][..],
        &["p.mpqpbin", "--sink", "boundary", "--output", "s.empqpsol"][..],
        &["p.mpqpbin", "--sink", "lipschitz", "--no-laws"][..],
        &["p.mpqpbin", "--no-laws", "--duals"][..],
        &["p.mpqpbin", "--no-laws", "--value-fn"][..],
        &["p.mpqpbin", "--no-laws", "--verify"][..],
        &["p.mpqpbin", "--dedup-laws"][..],
        &["p.mpqpbin", "--sink", "count", "--duals"][..],
        &["p.mpqpbin", "--sink", "boundary", "--value-fn"][..],
    ] {
        assert!(
            parse_solve_args(&s(bad_args)).is_err(),
            "parse_solve_args must reject conflicting args: {bad_args:?}"
        );
    }

    // `bench` accepts `--out`/`--output` for all sinks, and rejects conflicts.
    let ba_bnd = parse_bench_args(&s(&[
        "--files",
        "a.mpqpbin",
        "--sink",
        "boundary",
        "--max-mem",
        "16MB",
        "--max-regions",
        "100",
        "--summary",
        "--output",
        "b.jsonl",
    ]))
    .unwrap();
    assert_eq!(ba_bnd.sink, SinkKind::Boundary);
    assert_eq!(ba_bnd.max_mem, Some(16 * 1024 * 1024));
    assert_eq!(ba_bnd.max_regions, Some(100));
    assert!(ba_bnd.summary);
    assert_eq!(ba_bnd.out_path, Some(PathBuf::from("b.jsonl")));
    for bad_bench in [
        &["--files", "a.mpqpbin", "--sink", "count", "--verify"][..],
        &["--files", "a.mpqpbin", "--sink", "lipschitz", "--no-laws"][..],
        &["--files", "a.mpqpbin", "--no-laws", "--duals"][..],
        &["--files", "a.mpqpbin", "--no-laws", "--value-fn"][..],
        &["--files", "a.mpqpbin", "--no-laws", "--verify"][..],
        &["--files", "a.mpqpbin", "--no-laws", "--dedup-laws"][..],
        &["--files", "a.mpqpbin", "--sink", "count", "--duals"][..],
        &["--files", "a.mpqpbin", "--sink", "count", "--dedup-laws"][..],
        &["--files", "a.mpqpbin", "--sink", "boundary", "--dedup-laws"][..],
    ] {
        assert!(
            parse_bench_args(&s(bad_bench)).is_err(),
            "parse_bench_args must reject conflicting args: {bad_bench:?}"
        );
    }

    // `build_settings_full` law defaults by sink + `decomp_budget` / `strict_radius_cut` forwarding.
    let s_full = build_settings_full(
        R_MIN,
        None,
        1,
        None,
        None,
        128,
        true,
        SinkKind::Full,
        false,
        false,
        false,
    );
    assert!(s_full.output.compute_primal_laws);
    assert_eq!(s_full.decomp_budget, 128);
    assert!(s_full.strict_radius_cut);
    assert!(
        !build_settings_full(
            R_MIN,
            None,
            1,
            None,
            None,
            0,
            false,
            SinkKind::Full,
            true,
            false,
            false
        )
        .output
        .compute_primal_laws
    );
    assert!(
        !build_settings_full(
            R_MIN,
            None,
            1,
            None,
            None,
            0,
            false,
            SinkKind::Count,
            false,
            false,
            false
        )
        .output
        .compute_primal_laws
    );
    assert!(
        !build_settings_full(
            R_MIN,
            None,
            1,
            None,
            None,
            0,
            false,
            SinkKind::Boundary,
            false,
            false,
            false
        )
        .output
        .compute_primal_laws
    );
    assert!(
        build_settings_full(
            R_MIN,
            None,
            1,
            None,
            None,
            0,
            false,
            SinkKind::Lipschitz,
            false,
            false,
            false
        )
        .output
        .compute_primal_laws
    );

    // 4) End-to-end synthetic 4D (81-region) CLI integration tests (sinks, limits, aliases, summary, verify --threads 0).
    let (n, m, p) = (4usize, 8usize, 4usize);
    let (mut h, mut f_th, mut a) = (vec![0.0; n * n], vec![0.0; n * p], vec![0.0; m * n]);
    for j in 0..n {
        h[j * n + j] = 1.0;
        f_th[j * p + j] = -1.0;
        a[(2 * j) * n + j] = 1.0;
        a[(2 * j + 1) * n + j] = -1.0;
    }
    let raw_4d = MpqpRaw {
        n,
        m,
        p,
        k_th: 0,
        n_eq: 0,
        flags: 1,
        h,
        f: vec![0.0; n],
        f_th,
        a,
        b: vec![0.4; m],
        b_th: vec![0.0; m * p],
        thmin: vec![-1.0; p],
        thmax: vec![1.0; p],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let pid = std::process::id();
    let tmp_raw = env::temp_dir().join(format!("empqp_cli_4d_{pid}.mpqpbin"));
    let tmp_sol_aux = env::temp_dir().join(format!("empqp_cli_4d_aux_{pid}.empqpsol"));
    let tmp_sol_nolaw = env::temp_dir().join(format!("empqp_cli_4d_nolaw_{pid}.empqpsol"));
    let tmp_jsonl = env::temp_dir().join(format!("empqp_cli_4d_bench_{pid}.jsonl"));
    let tmp_audit = env::temp_dir().join(format!("empqp_cli_4d_audit_{pid}.jsonl"));
    save_synthetic_mpqpbin(&raw_4d, &tmp_raw);
    let raw_str = tmp_raw.to_str().unwrap();
    let sol_aux_str = tmp_sol_aux.to_str().unwrap();
    let sol_nolaw_str = tmp_sol_nolaw.to_str().unwrap();
    let jsonl_str = tmp_jsonl.to_str().unwrap();
    let audit_str = tmp_audit.to_str().unwrap();

    // `solve` with `--output` alias + `--duals --value-fn --summary --verify`.
    let rc_aux = cmd_solve(&s(&[
        raw_str,
        "--duals",
        "--value-fn",
        "--verify",
        "--summary",
        "--output",
        sol_aux_str,
    ]))
    .unwrap();
    assert_eq!(rc_aux, ExitCode::SUCCESS);
    let sol_aux = ExplicitSolution::load_empqpsol(&tmp_sol_aux).unwrap();
    assert_eq!(sol_aux.n_regions, 81);
    assert!(sol_aux.has_primal_laws());
    let aux = sol_aux.aux.as_ref().expect("aux must be populated");
    assert!(aux.has_duals && aux.has_value_fn);

    // Verify summary formatting helpers.
    let sum_full = format_solve_summary_full("s4d", &sol_aux, 0.05, 0.01, 1, None);
    assert!(
        sum_full.contains("sink=full")
            && sum_full.contains("n_cr=81")
            && sum_full.contains("duals=true")
    );
    let sum_lip = format_solve_summary_sink(
        "s4d",
        &SolveStatus::Solved,
        81,
        &sol_aux.diagnostics,
        0.05,
        0.01,
        1,
        &SinkSummary::Lipschitz {
            max_spectral_norm: 1.0,
            max_frobenius_norm: 2.0,
            max_l1_norm: 1.5,
            max_linf_norm: 1.25,
            worst_region_idx: Some(0),
            worst_cheb_center: vec![0.0, 0.5],
            worst_active_set: vec![1, 3],
        },
    );
    assert!(
        sum_lip.contains("sink=lipschitz")
            && sum_lip.contains("max_l1=1.500000")
            && sum_lip.contains("max_linf=1.250000")
            && sum_lip.contains("worst_region=0")
            && sum_lip.contains("worst_cheb_center=[0.0,0.500000]")
            && sum_lip.contains("worst_active_set=[1,3]"),
        "unexpected lipschitz summary: {sum_lip}"
    );

    // `solve --no-laws --output ...` strips primal laws cleanly.
    let rc_nolaw = cmd_solve(&s(&[raw_str, "--no-laws", "--output", sol_nolaw_str])).unwrap();
    assert_eq!(rc_nolaw, ExitCode::SUCCESS);
    let sol_nolaw = ExplicitSolution::load_empqpsol(&tmp_sol_nolaw).unwrap();
    assert_eq!(sol_nolaw.n_regions, 81);
    assert!(!sol_nolaw.has_primal_laws());

    // `solve` with `--max-regions 5` -> ExitCode::from(1) (`RegionLimitReached`).
    let rc_regcap = cmd_solve(&s(&[raw_str, "--max-regions", "5"])).unwrap();
    assert_eq!(rc_regcap, ExitCode::from(1));

    // `solve` with `--max-mem 1KB` and `--sink boundary --max-mem 2KB` -> ExitCode::from(1) (`MemoryLimitReached`).
    let rc_memcap = cmd_solve(&s(&[raw_str, "--max-mem", "1KB"])).unwrap();
    assert_eq!(rc_memcap, ExitCode::from(1));
    let rc_bndcap = cmd_solve(&s(&[raw_str, "--sink", "boundary", "--max-mem", "2KB"])).unwrap();
    assert_eq!(rc_bndcap, ExitCode::from(1));

    // `solve` across all streaming sinks with `--summary`.
    for sk in ["count", "boundary", "lipschitz"] {
        let rc = cmd_solve(&s(&[raw_str, "--sink", sk, "--summary"])).unwrap();
        assert_eq!(rc, ExitCode::SUCCESS, "cmd_solve --sink {sk} failed");
    }

    // `bench` across `full`, `count`, `boundary`, `lipschitz` via `--output <jsonl>`, verifying exact JSONL schemas.
    let rc_bf = cmd_bench(&s(&[
        "--files",
        raw_str,
        "--sink",
        "full",
        "--summary",
        "--output",
        jsonl_str,
    ]))
    .unwrap();
    assert_eq!(rc_bf, ExitCode::SUCCESS);
    let j_full = fs::read_to_string(&tmp_jsonl).unwrap();
    assert!(j_full.contains("\"status\":\"Solved\"") && j_full.contains("\"n_cr\":81"));
    assert!(
        !j_full.contains("\"sink\":"),
        "full sink JSONL must remain 100% backward compatible without extra sink field: {j_full}"
    );

    let rc_bc = cmd_bench(&s(&[
        "--files",
        raw_str,
        "--sink",
        "count",
        "--summary",
        "--output",
        jsonl_str,
    ]))
    .unwrap();
    assert_eq!(rc_bc, ExitCode::SUCCESS);
    let j_cnt = fs::read_to_string(&tmp_jsonl).unwrap();
    assert!(
        j_cnt.contains("\"sink\":\"count\"")
            && j_cnt.contains("\"total_halfspaces\":")
            && j_cnt.contains("\"min_radius_norm\":")
            && j_cnt.contains("\"max_radius_norm\":")
            && j_cnt.contains("\"n_cr\":81"),
        "unexpected count sink JSONL: {j_cnt}"
    );

    let rc_bb = cmd_bench(&s(&[
        "--files",
        raw_str,
        "--sink",
        "boundary",
        "--summary",
        "--output",
        jsonl_str,
    ]))
    .unwrap();
    assert_eq!(rc_bb, ExitCode::SUCCESS);
    let j_bnd = fs::read_to_string(&tmp_jsonl).unwrap();
    assert!(
        j_bnd.contains("\"sink\":\"boundary\"")
            && j_bnd.contains("\"total_halfspaces\":")
            && j_bnd.contains("\"sink_bytes\":")
            && j_bnd.contains("\"n_cr\":81"),
        "unexpected boundary sink JSONL: {j_bnd}"
    );

    let rc_bl = cmd_bench(&s(&[
        "--files",
        raw_str,
        "--sink",
        "lipschitz",
        "--summary",
        "--output",
        jsonl_str,
    ]))
    .unwrap();
    assert_eq!(rc_bl, ExitCode::SUCCESS);
    let j_lip = fs::read_to_string(&tmp_jsonl).unwrap();
    assert!(
        j_lip.contains("\"sink\":\"lipschitz\"")
            && j_lip.contains("\"max_spectral_norm\":")
            && j_lip.contains("\"max_frobenius_norm\":")
            && j_lip.contains("\"max_l1_norm\":")
            && j_lip.contains("\"max_linf_norm\":")
            && j_lip.contains("\"worst_region_idx\":")
            && j_lip.contains("\"worst_cheb_center\":[")
            && j_lip.contains("\"worst_active_set\":[]")
            && j_lip.contains("\"n_ambig_kept\":0")
            && j_lip.contains("\"n_ambig_thin\":0")
            && j_lip.contains("\"n_cr\":81"),
        "unexpected lipschitz sink JSONL: {j_lip}"
    );

    // `bench` with `--max-regions 7 --sink count --output ...` records `RegionLimitReached` and exits 1.
    let rc_bcap = cmd_bench(&s(&[
        "--files",
        raw_str,
        "--sink",
        "count",
        "--max-regions",
        "7",
        "--output",
        jsonl_str,
    ]))
    .unwrap();
    assert_eq!(rc_bcap, ExitCode::from(1));
    let j_cap = fs::read_to_string(&tmp_jsonl).unwrap();
    assert!(j_cap.contains("\"status\":\"RegionLimitReached\"") && j_cap.contains("\"n_cr\":7"));

    // `fair-audit` supports `--output` alias cleanly.
    let rc_fa = cmd_fair_audit(&s(&[raw_str, sol_aux_str, "--output", audit_str])).unwrap();
    assert_eq!(rc_fa, ExitCode::SUCCESS);
    let j_fa = fs::read_to_string(&tmp_audit).unwrap();
    assert!(j_fa.contains("\"strict_status\":\"Pass\""));

    // `verify --threads 0` exercises fixed `resolve_cli_threads(parsed.threads)` path.
    assert!((1..=64).contains(&resolve_cli_threads(0)));
    let rc_v0 = cmd_verify(&s(&[raw_str, sol_aux_str, "--threads", "0"])).unwrap();
    assert_eq!(rc_v0, ExitCode::SUCCESS);

    let _ = fs::remove_file(&tmp_raw);
    let _ = fs::remove_file(&tmp_sol_aux);
    let _ = fs::remove_file(&tmp_sol_nolaw);
    let _ = fs::remove_file(&tmp_jsonl);
    let _ = fs::remove_file(&tmp_audit);
}

#[test]
fn test_extended_cli_parsing_and_smoke() {
    let s = |vals: &[&str]| -> Vec<String> { vals.iter().map(|v| (*v).to_string()).collect() };

    // 1) `parse_codegen_c_args`
    let cg = parse_codegen_c_args(&s(&[
        "sol.empsol",
        "--out-dir",
        "out_c",
        "--prefix",
        "mpc_ctrl",
        "--scalar",
        "f32",
        "--u-indices",
        "0,2",
    ]))
    .unwrap();
    assert_eq!(
        cg,
        CodegenCCliArgs {
            sol_path: PathBuf::from("sol.empsol"),
            out_dir: PathBuf::from("out_c"),
            prefix: "mpc_ctrl".to_string(),
            scalar: ScalarType::F32,
            storage_scalar: None,
            index_mode: CodegenIndexMode::FastBst,
            boundary_policy: CodegenBoundaryPolicy::Auto,
            ohdd_dual: 0,
            ohdd_dag: false,
            u_indices: Some(vec![0, 2]),
            clip_min: None,
            clip_max: None,
            clip_prune: false,
            law_dedup_tol: DEFAULT_LAW_DEDUP_TOL,
            inline_limit: DEFAULT_INLINE_NODE_LIMIT,
            fast_bst_max_nodes: DEFAULT_FAST_BST_MAX_NODES,
            single_header: false,
            verify_cc: false,
        }
    );
    assert!(parse_codegen_c_args(&s(&["sol.empsol"])).is_err());
    assert!(parse_codegen_c_args(&s(&["--out-dir", "out_c"])).is_err());
    assert!(
        parse_codegen_c_args(&s(&["sol.empsol", "--out-dir", "out_c", "--scalar", "f16"])).is_err()
    );
    assert!(parse_codegen_c_args(&s(&[
        "sol.empsol",
        "--out-dir",
        "out_c",
        "--u-indices",
        "0,,1"
    ]))
    .is_err());

    // 2) `parse_eval_hybrid_args`
    let eh = parse_eval_hybrid_args(&s(&[
        "prob.mpqpbin",
        "sol.empsol",
        "--top-k",
        "16",
        "--ranking",
        "cross-0lp",
        "--queries",
        "250",
    ]))
    .unwrap();
    assert_eq!(
        eh,
        EvalHybridCliArgs {
            raw_path: PathBuf::from("prob.mpqpbin"),
            sol_path: PathBuf::from("sol.empsol"),
            top_k: Some(16),
            ranking: TopKRanking::CrossPolytopeZeroLp,
            queries: 250,
            queries_explicit: true,
            queries_file: None,
            fallback: HybridFallbackMode::Online,
            precision: EvalPrecision::AdaptiveEft106,
            threads: 1,
            out_path: None,
        }
    );
    for (name, expected) in [
        ("cross-exact", TopKRanking::CrossPolytopeExact),
        ("cross-0lp", TopKRanking::CrossPolytopeZeroLp),
        ("cheb-exact", TopKRanking::ExactChebyshevRadius),
        ("stored", TopKRanking::StoredRadius),
    ] {
        let p = parse_eval_hybrid_args(&s(&["a.mpqpbin", "b.empsol", "--ranking", name])).unwrap();
        assert_eq!(p.ranking, expected);
    }
    assert!(parse_eval_hybrid_args(&s(&["only_one.mpqpbin"])).is_err());
    assert!(
        parse_eval_hybrid_args(&s(&["a.mpqpbin", "b.empsol", "--ranking", "invalid"])).is_err()
    );
    assert!(parse_eval_hybrid_args(&s(&["a.mpqpbin", "b.empsol", "--queries", "0"])).is_err());

    // 3) `parse_cuda_bench_args`
    let cb = parse_cuda_bench_args(&s(&[
        "sol.empsol",
        "--precision",
        "f64",
        "--batch",
        "1024",
        "--jacobian",
    ]))
    .unwrap();
    assert_eq!(
        cb,
        CudaBenchCliArgs {
            sol_path: PathBuf::from("sol.empsol"),
            prob_path: None,
            mode: CudaBenchMode::Legacy,
            precision: CudaPrecision::F64,
            batch: 1024,
            streams: 4,
            io_f32: false,
            jacobian: true,
            verify_kkt: false,
        }
    );
    assert_eq!(
        parse_cuda_bench_args(&s(&["sol.empsol"]))
            .unwrap()
            .precision,
        CudaPrecision::MixedF32F64
    );
    assert!(parse_cuda_bench_args(&s(&["sol.empsol", "--precision", "bf16"])).is_err());
    assert!(parse_cuda_bench_args(&s(&["sol.empsol", "--batch", "0"])).is_err());

    // 4) End-to-end smoke execution of `codegen-c`, `eval-hybrid`, and `cuda-bench` on a synthetic 2D problem.
    let raw = MpqpRaw {
        n: 2,
        m: 4,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 1,
        h: vec![2.0, 0.3, 0.3, 1.8],
        f: vec![0.1, -0.1],
        f_th: vec![-1.5, 0.2, -0.2, -1.4],
        a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b: vec![0.5, 0.5, 0.4, 0.4],
        b_th: vec![0.0; 8],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let (sol, _, _) = solve_with_settings_prof(&raw, &SolveSettings::default());
    assert_eq!(sol.status, SolveStatus::Solved);
    assert!(sol.n_regions >= 4);

    let pid = std::process::id();
    let tmp_dir = std::env::temp_dir().join(format!("empqp_cli_extended_smoke_{pid}"));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();
    let raw_path = tmp_dir.join("smoke.mpqpbin");
    let sol_path = tmp_dir.join("smoke.empsol");
    let cg_dir = tmp_dir.join("gen_c");
    save_synthetic_mpqpbin(&raw, &raw_path);
    sol.save_empqpsol(&sol_path).unwrap();

    let raw_str = raw_path.to_str().unwrap();
    let sol_str = sol_path.to_str().unwrap();
    let cg_dir_str = cg_dir.to_str().unwrap();

    // `codegen-c` smoke (f64 projected + f32 full)
    let rc_cg = cmd_codegen_c(&s(&[
        sol_str,
        "--out-dir",
        cg_dir_str,
        "--prefix",
        "smoke_ctrl",
        "--scalar",
        "f64",
        "--u-indices",
        "0",
    ]))
    .unwrap();
    assert_eq!(rc_cg, ExitCode::SUCCESS);
    assert!(cg_dir.join("smoke_ctrl.h").is_file());
    assert!(cg_dir.join("smoke_ctrl.c").is_file());

    // `eval-hybrid` smoke across rankings
    let rc_eh = cmd_eval_hybrid(&s(&[
        raw_str,
        sol_str,
        "--top-k",
        "4",
        "--ranking",
        "cross-exact",
        "--queries",
        "100",
    ]))
    .unwrap();
    assert_eq!(rc_eh, ExitCode::SUCCESS);

    // `cuda-bench` smoke: either succeeds on GPU (`--features cuda`) or cleanly reports `NotBuiltWithCuda`.
    let rc_cb = cmd_cuda_bench(&s(&[
        sol_str,
        "--precision",
        "mixed",
        "--batch",
        "64",
        "--jacobian",
    ]))
    .unwrap();
    if empqp_cuda::is_cuda_available() {
        assert_eq!(rc_cb, ExitCode::SUCCESS);
    } else {
        assert_eq!(rc_cb, ExitCode::from(1));
    }

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_eval_exact_all_modes_amac_mt_queries_file_and_kkt() {
    let s = |vals: &[&str]| -> Vec<String> { vals.iter().map(|v| (*v).to_string()).collect() };

    // 1) `parse_eval_exact_args` valid combinations & error rejections.
    let ee_def = parse_eval_exact_args(&s(&["sol.empsol"])).unwrap();
    assert_eq!(
        ee_def,
        EvalExactCliArgs {
            sol_path: PathBuf::from("sol.empsol"),
            prob_path: None,
            mode: IndexMode::ParetoSlim,
            queries: None,
            queries_file: None,
            threads: 1,
            amac: false,
            verify_kkt: false,
            certify_wcet: None,
            out_path: None,
        }
    );
    let ee_full = parse_eval_exact_args(&s(&[
        "sol.empsol",
        "--prob",
        "prob.mpqpbin",
        "--mode",
        "ultra-slim",
        "--queries",
        "512",
        "--queries-file",
        "q.f64",
        "--threads",
        "4",
        "--amac",
        "--verify-kkt",
        "--out",
        "res.jsonl",
    ]))
    .unwrap();
    assert_eq!(ee_full.mode, IndexMode::UltraSlim);
    assert_eq!(ee_full.prob_path, Some(PathBuf::from("prob.mpqpbin")));
    assert_eq!(ee_full.queries, Some(512));
    assert_eq!(ee_full.queries_file, Some(PathBuf::from("q.f64")));
    assert_eq!(ee_full.threads, 4);
    assert!(ee_full.amac && ee_full.verify_kkt);
    assert_eq!(ee_full.out_path, Some(PathBuf::from("res.jsonl")));

    for (name, exp) in [
        ("pareto-slim", IndexMode::ParetoSlim),
        ("max-speed", IndexMode::MaxSpeed),
        ("tondel", IndexMode::TondelOhdd),
        ("ultra-slim", IndexMode::UltraSlim),
    ] {
        let p = parse_eval_exact_args(&s(&["sol.empsol", "--mode", name])).unwrap();
        assert_eq!(p.mode, exp);
    }
    assert!(parse_eval_exact_args(&s(&[])).is_err());
    assert!(parse_eval_exact_args(&s(&["sol.empsol", "--mode", "bad"])).is_err());
    assert!(parse_eval_exact_args(&s(&["sol.empsol", "--queries", "0"])).is_err());
    assert!(parse_eval_exact_args(&s(&["sol.empsol", "--verify-kkt"])).is_err());

    // 2) Synthetic 4D (81 regions > 64: engages SuperTree, ParetoHotAtlas, KdopBvh, and AMAC).
    let (n, m, p) = (4usize, 8usize, 4usize);
    let (mut h, mut f_th, mut a) = (vec![0.0; n * n], vec![0.0; n * p], vec![0.0; m * n]);
    for j in 0..n {
        h[j * n + j] = 1.0 + 0.25 * (j as f64);
        f_th[j * p + j] = -1.0;
        a[(2 * j) * n + j] = 1.0;
        a[(2 * j + 1) * n + j] = -1.0;
    }
    let raw_4d = MpqpRaw {
        n,
        m,
        p,
        k_th: 0,
        n_eq: 0,
        flags: 1,
        h,
        f: vec![0.0; n],
        f_th,
        a,
        b: vec![0.4; m],
        b_th: vec![0.0; m * p],
        thmin: vec![-1.0; p],
        thmax: vec![1.0; p],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let (sol_4d, _, _) = solve_with_settings_prof(&raw_4d, &SolveSettings::default());
    assert_eq!(sol_4d.status, SolveStatus::Solved);
    assert_eq!(sol_4d.n_regions, 81);

    let pid = std::process::id();
    let tmp_dir = env::temp_dir().join(format!("empqp_cli_eval_exact_{pid}"));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();
    let raw_path = tmp_dir.join("qp4d.mpqpbin");
    let sol_path = tmp_dir.join("qp4d.empsol");
    let out_jsonl = tmp_dir.join("eval_exact.jsonl");
    let qfile_path = tmp_dir.join("queries.f64");
    save_synthetic_mpqpbin(&raw_4d, &raw_path);
    sol_4d.save_empqpsol(&sol_path).unwrap();

    let raw_str = raw_path.to_str().unwrap();
    let sol_str = sol_path.to_str().unwrap();
    let out_str = out_jsonl.to_str().unwrap();
    let qfile_str = qfile_path.to_str().unwrap();

    // End-to-end across all 4 modes with `--amac`, `--verify-kkt`, and `--threads 2`.
    for mode in ["pareto-slim", "max-speed", "tondel", "ultra-slim"] {
        let rc = cmd_eval_exact(&s(&[
            sol_str,
            "--prob",
            raw_str,
            "--mode",
            mode,
            "--queries",
            "256",
            "--threads",
            "2",
            "--amac",
            "--verify-kkt",
            "--out",
            out_str,
        ]))
        .unwrap();
        assert_eq!(rc, ExitCode::SUCCESS, "eval-exact mode={mode} failed");
        let text = fs::read_to_string(&out_jsonl).unwrap();
        for needle in [
            format!("\"mode\":\"{mode}\""),
            "\"n_regions\":81".to_string(),
            "\"queries\":256".to_string(),
            "\"threads\":2".to_string(),
            "\"amac\":true".to_string(),
            "\"verify_kkt\":true".to_string(),
            "\"build_s\":".to_string(),
            "\"total_bytes\":".to_string(),
            "\"super_tree_bytes\":".to_string(),
            "\"hot_hrep_bytes\":".to_string(),
            "\"hot_law_bytes\":".to_string(),
            "\"cold_hrep_i8_bytes\":".to_string(),
            "\"bvh_bytes\":".to_string(),
            "\"ohdd_bytes\":".to_string(),
            "\"active_sets_bytes\":".to_string(),
            "\"mean_ns\":".to_string(),
            "\"p50_ns\":".to_string(),
            "\"p95_ns\":".to_string(),
            "\"p99_ns\":".to_string(),
            "\"p999_ns\":".to_string(),
            "\"max_ns\":".to_string(),
            "\"amac_mean_ns\":".to_string(),
            "\"wall_ms\":".to_string(),
            "\"mqps\":".to_string(),
            "\"tier1_hot\":".to_string(),
            "\"tier1_cold_or_nbr\":".to_string(),
            "\"tier2_bvh\":".to_string(),
            "\"ohdd\":".to_string(),
            "\"miss\":0".to_string(),
            "\"kkt_errors\":0".to_string(),
            "\"max_kkt_res\":".to_string(),
        ] {
            assert!(
                text.contains(&needle),
                "eval-exact mode={mode} JSONL missing {needle}: {text}"
            );
        }
        assert!(
            !text.contains("\"amac_mean_ns\":null"),
            "amac_mean_ns must be populated when --amac is passed: {text}"
        );
    }

    // 3) Raw little-endian f64 `--queries-file` loading & validation.
    let mut raw_qbytes = Vec::with_capacity(64 * p * 8);
    for q in 0..64 {
        for j in 0..p {
            let v = -0.9 + 1.8 * (((q * 7 + j * 13) % 64) as f64) / 63.0;
            raw_qbytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    fs::write(&qfile_path, &raw_qbytes).unwrap();
    let loaded = load_queries_file_f64(&qfile_path, p, None).unwrap();
    assert_eq!(loaded.len(), 64 * p);
    assert!(load_queries_file_f64(&qfile_path, p, Some(65)).is_err());

    let rc_qf = cmd_eval_exact(&s(&[
        sol_str,
        "--prob",
        raw_str,
        "--mode",
        "pareto-slim",
        "--queries-file",
        qfile_str,
        "--queries",
        "32",
        "--verify-kkt",
        "--out",
        out_str,
    ]))
    .unwrap();
    assert_eq!(rc_qf, ExitCode::SUCCESS);
    let qf_text = fs::read_to_string(&out_jsonl).unwrap();
    assert!(qf_text.contains("\"queries\":32") && qf_text.contains("\"kkt_errors\":0"));

    // 4) Polyhedral parameter domain (`k_th > 0`: x + y <= 0.6) rejection sampling + `--verify-kkt`.
    let raw_poly = MpqpRaw {
        n: 2,
        m: 4,
        p: 2,
        k_th: 1,
        n_eq: 0,
        flags: 1,
        h: vec![2.0, 0.2, 0.2, 1.5],
        f: vec![0.0, 0.0],
        f_th: vec![-1.0, 0.0, 0.0, -1.0],
        a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b: vec![0.4, 0.4, 0.4, 0.4],
        b_th: vec![0.0; 8],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: vec![1.0, 1.0],
        bth: vec![0.6],
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let (sol_poly, _, _) = solve_with_settings_prof(&raw_poly, &SolveSettings::default());
    assert_eq!(sol_poly.status, SolveStatus::Solved);
    let poly_raw_path = tmp_dir.join("poly.mpqpbin");
    let poly_sol_path = tmp_dir.join("poly.empsol");
    save_synthetic_mpqpbin(&raw_poly, &poly_raw_path);
    sol_poly.save_empqpsol(&poly_sol_path).unwrap();
    let rc_poly = cmd_eval_exact(&s(&[
        poly_sol_path.to_str().unwrap(),
        "--prob",
        poly_raw_path.to_str().unwrap(),
        "--mode",
        "pareto-slim",
        "--queries",
        "128",
        "--verify-kkt",
        "--out",
        out_str,
    ]))
    .unwrap();
    assert_eq!(rc_poly, ExitCode::SUCCESS);
    let poly_text = fs::read_to_string(&out_jsonl).unwrap();
    assert!(poly_text.contains("\"kkt_errors\":0") && poly_text.contains("\"miss\":0"));

    // 5) Zero-trust KKT failure detection: perturbed `z` MUST fail `verify_batch_kkt_orig` and
    //    mismatched problem data MUST cause `cmd_eval_exact --verify-kkt` to exit non-zero.
    let bad_rep = verify_batch_kkt_orig(
        &raw_poly,
        &sol_poly,
        None,
        &[0.0, 0.0],
        &[0.35, -0.35],
        &[0],
        1e-9,
    );
    assert_eq!(bad_rep.kkt_errors, 1);

    let mut wrong_raw = raw_poly.clone();
    wrong_raw.b = vec![0.05, 0.05, 0.05, 0.05];
    let wrong_raw_path = tmp_dir.join("poly_wrong.mpqpbin");
    save_synthetic_mpqpbin(&wrong_raw, &wrong_raw_path);
    let rc_bad = cmd_eval_exact(&s(&[
        poly_sol_path.to_str().unwrap(),
        "--prob",
        wrong_raw_path.to_str().unwrap(),
        "--mode",
        "tondel",
        "--queries",
        "32",
        "--verify-kkt",
    ]))
    .unwrap();
    assert_eq!(
        rc_bad,
        ExitCode::from(1),
        "mismatched --prob MUST fail --verify-kkt with non-zero exit"
    );

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_codegen_c_tondel_ohdd_and_jsonl() {
    let s = |vals: &[&str]| -> Vec<String> { vals.iter().map(|v| (*v).to_string()).collect() };

    // 1) `parse_codegen_c_args` for `--index`, `--ohdd-dual`, `--ohdd-dag` & rejections.
    let cg_tondel = parse_codegen_c_args(&s(&[
        "sol.empsol",
        "--out-dir",
        "out_ohdd",
        "--prefix",
        "ohdd_ctrl",
        "--scalar",
        "f64",
        "--index",
        "tondel",
        "--ohdd-dual",
        "4",
        "--ohdd-dag",
    ]))
    .unwrap();
    assert_eq!(
        cg_tondel,
        CodegenCCliArgs {
            sol_path: PathBuf::from("sol.empsol"),
            out_dir: PathBuf::from("out_ohdd"),
            prefix: "ohdd_ctrl".to_string(),
            scalar: ScalarType::F64,
            storage_scalar: None,
            index_mode: CodegenIndexMode::TondelOhdd,
            boundary_policy: CodegenBoundaryPolicy::Auto,
            ohdd_dual: 4,
            ohdd_dag: true,
            u_indices: None,
            clip_min: None,
            clip_max: None,
            clip_prune: false,
            law_dedup_tol: DEFAULT_LAW_DEDUP_TOL,
            inline_limit: DEFAULT_INLINE_NODE_LIMIT,
            fast_bst_max_nodes: DEFAULT_FAST_BST_MAX_NODES,
            single_header: false,
            verify_cc: false,
        }
    );
    assert!(parse_codegen_c_args(&s(&[
        "sol.empsol",
        "--out-dir",
        "out",
        "--index",
        "invalid"
    ]))
    .is_err());
    assert!(
        parse_codegen_c_args(&s(&["sol.empsol", "--out-dir", "out", "--ohdd-dual", "4"])).is_err()
    );
    assert!(parse_codegen_c_args(&s(&["sol.empsol", "--out-dir", "out", "--ohdd-dag"])).is_err());
    assert!(parse_codegen_c_args(&s(&[
        "sol.empsol",
        "--out-dir",
        "out",
        "--index",
        "tondel",
        "--ohdd-dual",
        "99"
    ]))
    .is_err());

    // 2) End-to-end `cmd_codegen_c --index tondel` (both `dual=0` and `--ohdd-dual 4 --ohdd-dag`).
    let raw = MpqpRaw {
        n: 2,
        m: 4,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 1,
        h: vec![2.0, 0.3, 0.3, 1.8],
        f: vec![0.1, -0.1],
        f_th: vec![-1.5, 0.2, -0.2, -1.4],
        a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b: vec![0.5, 0.5, 0.4, 0.4],
        b_th: vec![0.0; 8],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let (sol, _, _) = solve_with_settings_prof(&raw, &SolveSettings::default());
    assert_eq!(sol.status, SolveStatus::Solved);

    let pid = std::process::id();
    let tmp_dir = env::temp_dir().join(format!("empqp_cli_codegen_ohdd_{pid}"));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();
    let sol_path = tmp_dir.join("ohdd_test.empsol");
    let out_dir = tmp_dir.join("gen_ohdd");
    sol.save_empqpsol(&sol_path).unwrap();

    let sol_str = sol_path.to_str().unwrap();
    let out_str = out_dir.to_str().unwrap();

    // Default `--index tondel` (`dual=0`, `dag=false`).
    let rc0 = cmd_codegen_c(&s(&[
        sol_str,
        "--out-dir",
        out_str,
        "--prefix",
        "ctrl_zbt",
        "--index",
        "tondel",
    ]))
    .unwrap();
    assert_eq!(rc0, ExitCode::SUCCESS);
    let h0 = fs::read_to_string(out_dir.join("ctrl_zbt.h")).unwrap();
    let c0 = fs::read_to_string(out_dir.join("ctrl_zbt.c")).unwrap();
    assert!(
        h0.contains("CTRL_ZBT_OHDD_N_NODES")
            && h0.contains("CTRL_ZBT_OHDD_MAX_DUAL      ((size_t)0U)")
            && h0.contains("TondelOhdd (Zero-Backtrack)")
            && c0.contains("s_ctrl_zbt_ohdd_nodes")
            && c0.contains("s_ctrl_zbt_ohdd_leaf_offs")
            && c0.contains("s_ctrl_zbt_ohdd_leaf_regs"),
        "unexpected zero-backtrack OHDD C99 emission"
    );

    // `--index tondel --ohdd-dual 4 --ohdd-dag`.
    let rc4 = cmd_codegen_c(&s(&[
        sol_str,
        "--out-dir",
        out_str,
        "--prefix",
        "ctrl_dual4",
        "--scalar",
        "f32",
        "--index",
        "tondel",
        "--ohdd-dual",
        "4",
        "--ohdd-dag",
    ]))
    .unwrap();
    assert_eq!(rc4, ExitCode::SUCCESS);
    let h4 = fs::read_to_string(out_dir.join("ctrl_dual4.h")).unwrap();
    let c4 = fs::read_to_string(out_dir.join("ctrl_dual4.c")).unwrap();
    assert!(
        h4.contains("CTRL_DUAL4_OHDD_N_LEAVES")
            && h4.contains("CTRL_DUAL4_OHDD_MAX_DUAL      ((size_t)4U)")
            && h4.contains("TondelOhdd (Bounded Dual-Branch)")
            && c4.contains("s_ctrl_dual4_ohdd_nodes")
            && c4.contains("s_ctrl_dual4_ohdd_leaf_offs")
            && c4.contains("s_ctrl_dual4_ohdd_leaf_regs"),
        "unexpected dual-4 DAG OHDD C99 emission"
    );

    // Verify JSONL fields directly via `format_codegen_c_jsonl` for `tondel`, `bvh`, and default `fast-bst`.
    let opts_t = CodegenOptions::default()
        .with_prefix("ctrl_dual4")
        .with_scalar(ScalarType::F32)
        .with_index_mode(CodegenIndexMode::TondelOhdd)
        .with_ohdd_config(
            OhddCodegenConfig::default()
                .with_max_dual_branches(4)
                .with_enable_dag(true),
        );
    let gen_t = generate_c99(&sol, &opts_t).unwrap();
    let line_t = format_codegen_c_jsonl(
        "ohdd_test",
        &opts_t,
        &out_dir.join("ctrl_dual4.h"),
        &out_dir.join("ctrl_dual4.c"),
        &gen_t.wcet,
        0.01,
    );
    for needle in [
        "\"index_mode\":\"tondel\"",
        "\"boundary_policy\":\"strict\"",
        "\"storage_scalar\":\"f32\"",
        "\"single_header\":false",
        "\"flash_bytes_total\":",
        "\"flash_bytes_bvh\":0",
        "\"flash_bytes_ohdd\":",
        "\"ohdd_max_depth\":",
        "\"ohdd_n_internal\":",
        "\"ohdd_n_leaves\":",
        "\"ohdd_n_planes\":",
        "\"ohdd_max_leaf_regions\":",
        "\"ohdd_max_leaf_halfspaces\":",
        "\"ohdd_max_dual_branches\":4",
        "\"ohdd_dag_merges\":",
        "\"fast_bst_n_unique_laws\":0",
        "\"fast_bst_is_inlined\":false",
        "\"fast_bst_pruned_saturated\":0",
        "\"worst_case_flops\":",
    ] {
        assert!(
            line_t.contains(needle),
            "codegen-c tondel JSONL missing {needle}: {line_t}"
        );
    }

    let opts_b = CodegenOptions::default().with_index_mode(CodegenIndexMode::Bvh);
    let gen_b = generate_c99(&sol, &opts_b).unwrap();
    let line_b = format_codegen_c_jsonl(
        "ohdd_test",
        &opts_b,
        &out_dir.join("empqp_ctrl.h"),
        &out_dir.join("empqp_ctrl.c"),
        &gen_b.wcet,
        0.01,
    );
    assert!(
        line_b.contains("\"index_mode\":\"bvh\"")
            && line_b.contains("\"boundary_policy\":\"strict\"")
            && line_b.contains("\"storage_scalar\":\"f64\"")
            && line_b.contains("\"single_header\":false")
            && line_b.contains("\"flash_bytes_ohdd\":0")
            && line_b.contains("\"ohdd_max_depth\":0")
            && line_b.contains("\"fast_bst_n_unique_laws\":0"),
        "codegen-c bvh JSONL mismatch: {line_b}"
    );

    let opts_fb = CodegenOptions::default();
    let gen_fb = generate_c99(&sol, &opts_fb).unwrap();
    let line_fb = format_codegen_c_jsonl(
        "ohdd_test",
        &opts_fb,
        &out_dir.join("empqp_ctrl.h"),
        &out_dir.join("empqp_ctrl.c"),
        &gen_fb.wcet,
        0.01,
    );
    assert!(
        line_fb.contains("\"index_mode\":\"fast-bst\"")
            && line_fb.contains("\"boundary_policy\":\"extrapolate\"")
            && line_fb.contains("\"storage_scalar\":\"f64\"")
            && line_fb.contains("\"single_header\":false")
            && line_fb.contains("\"fast_bst_n_unique_laws\":")
            && line_fb.contains("\"fast_bst_is_inlined\":true")
            && line_fb.contains("\"fast_bst_pruned_saturated\":0"),
        "codegen-c default fast-bst JSONL mismatch: {line_fb}"
    );

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_cuda_bench_pareto_slim_parsing_and_fallback() {
    let s = |vals: &[&str]| -> Vec<String> { vals.iter().map(|v| (*v).to_string()).collect() };

    // 1) `parse_cuda_bench_args` for `pareto-slim`, `--prob`, `--streams`, `--io-f32`, `--verify-kkt`.
    let cb_p = parse_cuda_bench_args(&s(&[
        "sol.empsol",
        "--prob",
        "prob.mpqpbin",
        "--mode",
        "pareto-slim",
        "--batch",
        "2048",
        "--streams",
        "4",
        "--io-f32",
        "--verify-kkt",
    ]))
    .unwrap();
    assert_eq!(
        cb_p,
        CudaBenchCliArgs {
            sol_path: PathBuf::from("sol.empsol"),
            prob_path: Some(PathBuf::from("prob.mpqpbin")),
            mode: CudaBenchMode::ParetoSlim,
            precision: CudaPrecision::MixedF32F64,
            batch: 2048,
            streams: 4,
            io_f32: true,
            jacobian: false,
            verify_kkt: true,
        }
    );
    let cb_s1 = parse_cuda_bench_args(&s(&[
        "sol.empsol",
        "--mode",
        "pareto-slim",
        "--streams",
        "1",
    ]))
    .unwrap();
    assert_eq!(cb_s1.mode, CudaBenchMode::ParetoSlim);
    assert_eq!(cb_s1.streams, 1);
    assert!(!cb_s1.io_f32);

    let cb_jac =
        parse_cuda_bench_args(&s(&["sol.empsol", "--mode", "pareto-slim", "--jacobian"])).unwrap();
    assert_eq!(cb_jac.mode, CudaBenchMode::ParetoSlim);
    assert!(cb_jac.jacobian);

    // Invalid flags & conflicts:
    for bad in [
        &["sol.empsol", "--mode", "unknown"][..],
        &["sol.empsol", "--streams", "2"][..],
        &["sol.empsol", "--streams", "0"][..],
        &["sol.empsol", "--verify-kkt"][..],
        &["sol.empsol", "--io-f32"][..],
        &[
            "sol.empsol",
            "--mode",
            "pareto-slim",
            "--streams",
            "1",
            "--io-f32",
        ][..],
    ] {
        assert!(
            parse_cuda_bench_args(&s(bad)).is_err(),
            "parse_cuda_bench_args must reject {bad:?}"
        );
    }

    // 2) End-to-end `cmd_cuda_bench --mode pareto-slim` (packs `ExactSearchIndex` -> `PackedCudaTable`,
    //    then cleanly reports `NotBuiltWithCuda` on non-CUDA builds or succeeds on CUDA builds).
    let raw = MpqpRaw {
        n: 2,
        m: 4,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 1,
        h: vec![2.0, 0.3, 0.3, 1.8],
        f: vec![0.1, -0.1],
        f_th: vec![-1.5, 0.2, -0.2, -1.4],
        a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b: vec![0.5, 0.5, 0.4, 0.4],
        b_th: vec![0.0; 8],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let (sol, _, _) = solve_with_settings_prof(&raw, &SolveSettings::default());
    assert_eq!(sol.status, SolveStatus::Solved);

    let pid = std::process::id();
    let tmp_dir = env::temp_dir().join(format!("empqp_cli_cuda_pareto_{pid}"));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();
    let raw_path = tmp_dir.join("p.mpqpbin");
    let sol_path = tmp_dir.join("p.empsol");
    save_synthetic_mpqpbin(&raw, &raw_path);
    sol.save_empqpsol(&sol_path).unwrap();

    let raw_str = raw_path.to_str().unwrap();
    let sol_str = sol_path.to_str().unwrap();

    for cmd_args in [
        s(&[
            sol_str,
            "--mode",
            "pareto-slim",
            "--batch",
            "64",
            "--streams",
            "1",
        ]),
        s(&[
            sol_str,
            "--prob",
            raw_str,
            "--mode",
            "pareto-slim",
            "--batch",
            "64",
            "--streams",
            "4",
            "--verify-kkt",
        ]),
        s(&[
            sol_str,
            "--prob",
            raw_str,
            "--mode",
            "pareto-slim",
            "--batch",
            "64",
            "--streams",
            "4",
            "--io-f32",
            "--verify-kkt",
        ]),
    ] {
        let rc = cmd_cuda_bench(&cmd_args).unwrap();
        if empqp_cuda::is_cuda_available() {
            assert_eq!(rc, ExitCode::SUCCESS, "cuda-bench failed for {cmd_args:?}");
        } else {
            assert_eq!(
                rc,
                ExitCode::from(1),
                "non-CUDA cuda-bench must gracefully exit(1) for {cmd_args:?}"
            );
        }
    }

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_load_queries_file_f64_negative_and_nonfinite_cases() {
    let pid = std::process::id();
    let tmp_dir = env::temp_dir().join(format!("empqp_cli_qfile_{pid}"));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();

    // 1) Empty file -> Err.
    let empty_path = tmp_dir.join("empty.f64");
    fs::write(&empty_path, []).unwrap();
    assert!(
        load_queries_file_f64(&empty_path, 2, None).is_err(),
        "empty queries file must be rejected"
    );

    // 2) Misaligned byte lengths (not a multiple of p * 8) -> Err.
    let mis_path = tmp_dir.join("misaligned.f64");
    fs::write(&mis_path, [0u8; 12]).unwrap();
    assert!(
        load_queries_file_f64(&mis_path, 2, None).is_err(),
        "12-byte file for p=2 must be rejected"
    );
    fs::write(&mis_path, [0u8; 24]).unwrap();
    assert!(
        load_queries_file_f64(&mis_path, 2, None).is_err(),
        "24-byte file for p=2 must be rejected"
    );

    // 3) Valid 2-query file (`p = 2`) with `p == 0` and `max_queries == Some(0)` -> Err.
    let valid_path = tmp_dir.join("valid.f64");
    let mut valid_bytes = Vec::new();
    for v in [0.1f64, -0.2, 0.3, -0.4] {
        valid_bytes.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(&valid_path, &valid_bytes).unwrap();
    assert!(
        load_queries_file_f64(&valid_path, 0, None).is_err(),
        "p == 0 must be rejected"
    );
    assert!(
        load_queries_file_f64(&valid_path, 2, Some(0)).is_err(),
        "max_queries == Some(0) must be rejected"
    );
    assert_eq!(
        load_queries_file_f64(&valid_path, 2, Some(1)).unwrap(),
        vec![0.1, -0.2]
    );

    // 4) Non-finite values (`NaN`, `+Inf`, `-Inf`) rejected with file path, query index, coord index.
    for (name, bad_val) in [
        ("nan", f64::NAN),
        ("pos_inf", f64::INFINITY),
        ("neg_inf", f64::NEG_INFINITY),
    ] {
        let bad_path = tmp_dir.join(format!("bad_{name}.f64"));
        let mut bytes = Vec::new();
        for v in [0.1f64, 0.2, 0.3, bad_val] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        fs::write(&bad_path, &bytes).unwrap();
        let err = load_queries_file_f64(&bad_path, 2, None)
            .expect_err(&format!("{name} must be rejected"));
        assert!(
            err.contains(&bad_path.display().to_string())
                && err.contains("query 1")
                && err.contains("coord 1"),
            "unexpected non-finite error message for {name}: {err}"
        );
    }

    // 5) Overflow-checked query count arithmetic in `sample_in_domain_queries`.
    let raw = MpqpRaw {
        n: 1,
        m: 2,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 1,
        h: vec![1.0],
        f: vec![0.0],
        f_th: vec![-1.0, 0.0],
        a: vec![1.0, -1.0],
        b: vec![0.5, 0.5],
        b_th: vec![0.0; 4],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let (sol, _, _) = solve_with_settings_prof(&raw, &SolveSettings::default());
    assert!(
        sample_in_domain_queries(&sol, Some(&raw), usize::MAX, 1).is_err(),
        "overflowing n_queries * p must return Err cleanly"
    );

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_verify_batch_kkt_orig_miss_classification() {
    let raw = MpqpRaw {
        n: 2,
        m: 4,
        p: 2,
        k_th: 1,
        n_eq: 0,
        flags: 1,
        h: vec![2.0, 0.2, 0.2, 1.5],
        f: vec![0.0, 0.0],
        f_th: vec![-1.0, 0.0, 0.0, -1.0],
        a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b: vec![0.4, 0.4, 0.4, 0.4],
        b_th: vec![0.0; 8],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: vec![1.0, 1.0],
        bth: vec![0.6],
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let (sol, _, _) = solve_with_settings_prof(&raw, &SolveSettings::default());
    assert_eq!(sol.status, SolveStatus::Solved);

    // 1) False miss on an in-domain feasible point -> `kkt_errors == 1`, `max_kkt_res == INFINITY`.
    let false_miss = verify_batch_kkt_orig(
        &raw,
        &sol,
        None,
        &[0.0, 0.0],
        &[0.0, 0.0],
        &[u32::MAX],
        1e-9,
    );
    assert_eq!(false_miss.kkt_errors, 1);
    assert_eq!(false_miss.max_kkt_res, f64::INFINITY);
    assert_eq!(false_miss.ood_misses, 0);
    assert_eq!(false_miss.infeasible_misses, 0);
    assert_eq!(false_miss.checked_hits, 0);

    // 2) Box OOD miss -> `kkt_errors == 0`, `ood_misses == 1`.
    let box_ood = verify_batch_kkt_orig(
        &raw,
        &sol,
        None,
        &[2.0, 0.0],
        &[0.0, 0.0],
        &[u32::MAX],
        1e-9,
    );
    assert_eq!(box_ood.kkt_errors, 0);
    assert_eq!(box_ood.ood_misses, 1);
    assert_eq!(box_ood.infeasible_misses, 0);
    assert_eq!(box_ood.checked_hits, 0);

    // 3) Polyhedral `A_th theta <= b_th` OOD miss (`0.8 + 0.8 = 1.6 > 0.6`) -> `kkt_errors == 0`, `ood_misses == 1`.
    let poly_ood = verify_batch_kkt_orig(
        &raw,
        &sol,
        None,
        &[0.8, 0.8],
        &[0.0, 0.0],
        &[u32::MAX],
        1e-9,
    );
    assert_eq!(poly_ood.kkt_errors, 0);
    assert_eq!(poly_ood.ood_misses, 1);
    assert_eq!(poly_ood.infeasible_misses, 0);
    assert_eq!(poly_ood.checked_hits, 0);

    // 4) Non-finite `z` on a reported hit -> `kkt_errors == 1`, `max_kkt_res == INFINITY`.
    let nan_hit =
        verify_batch_kkt_orig(&raw, &sol, None, &[0.0, 0.0], &[f64::NAN, 0.0], &[0], 1e-9);
    assert_eq!(nan_hit.kkt_errors, 1);
    assert_eq!(nan_hit.max_kkt_res, f64::INFINITY);
    assert_eq!(nan_hit.checked_hits, 1);
}

#[test]
fn test_eval_exact_queries_lt_threads_and_jsonl_escaping() {
    let s = |vals: &[&str]| -> Vec<String> { vals.iter().map(|v| (*v).to_string()).collect() };

    // 1) `eval-exact` with `n_q = 2 < threads = 8` (both scalar-MT and AMAC-MT paths).
    let raw = MpqpRaw {
        n: 2,
        m: 4,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 1,
        h: vec![2.0, 0.2, 0.2, 1.5],
        f: vec![0.0, 0.0],
        f_th: vec![-1.0, 0.0, 0.0, -1.0],
        a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b: vec![0.4, 0.4, 0.4, 0.4],
        b_th: vec![0.0; 8],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let (sol, _, _) = solve_with_settings_prof(&raw, &SolveSettings::default());
    assert_eq!(sol.status, SolveStatus::Solved);

    let pid = std::process::id();
    let tmp_dir = env::temp_dir().join(format!("empqp_cli_small_q_mt_{pid}"));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();
    let raw_path = tmp_dir.join("p.mpqpbin");
    let sol_path = tmp_dir.join("p.empsol");
    let out_jsonl = tmp_dir.join("out.jsonl");
    save_synthetic_mpqpbin(&raw, &raw_path);
    sol.save_empqpsol(&sol_path).unwrap();

    for use_amac in [false, true] {
        let mut argv = s(&[
            sol_path.to_str().unwrap(),
            "--prob",
            raw_path.to_str().unwrap(),
            "--mode",
            "pareto-slim",
            "--queries",
            "2",
            "--threads",
            "8",
            "--verify-kkt",
            "--out",
            out_jsonl.to_str().unwrap(),
        ]);
        if use_amac {
            argv.push("--amac".to_string());
        }
        let rc = cmd_eval_exact(&argv).unwrap();
        assert_eq!(rc, ExitCode::SUCCESS);
        let text = fs::read_to_string(&out_jsonl).unwrap();
        assert!(
            text.contains("\"queries\":2")
                && text.contains("\"threads\":8")
                && text.contains("\"miss\":0")
                && text.contains("\"kkt_errors\":0"),
            "unexpected eval-exact output (amac={use_amac}): {text}"
        );
    }

    // 2) `format_eval_exact_jsonl` special-character escaping + `NaN`/`Inf` -> `null`.
    let mem = IndexMemoryReport {
        bytes_per_region: f64::INFINITY,
        ..IndexMemoryReport::default()
    };
    let wcet = StaticWcetBounds::default();
    let lat = LatencyStatsNs {
        mean_ns: f64::NEG_INFINITY,
        p50_ns: f64::NAN,
        p95_ns: 12.5,
        p99_ns: 20.0,
        p999_ns: 30.0,
        max_ns: f64::INFINITY,
    };
    let kkt = BatchKktReport {
        kkt_errors: 1,
        max_kkt_res: f64::INFINITY,
        ..BatchKktReport::default()
    };
    let line = format_eval_exact_jsonl(
        "id\"q\\s\n\r\t\u{0007}",
        IndexMode::ParetoSlim,
        2,
        8,
        true,
        true,
        f64::NAN,
        &mem,
        &wcet,
        &lat,
        Some(f64::NAN),
        f64::INFINITY,
        f64::NAN,
        &TierCounts::default(),
        Some(&kkt),
        None,
    );
    for needle in [
        "\"id\":\"id\\\"q\\\\s\\n\\r\\t\\u0007\"",
        "\"build_s\":null",
        "\"bytes_per_region\":null",
        "\"mean_ns\":null",
        "\"p50_ns\":null",
        "\"max_ns\":null",
        "\"amac_mean_ns\":null",
        "\"wall_ms\":null",
        "\"mqps\":null",
        "\"kkt_errors\":1",
        "\"max_kkt_res\":null",
        "\"cert_s\":null",
        "\"cert_max_total_flops\":null",
        "\"cert_witness_hrep_survivors\":null",
    ] {
        assert!(
            line.contains(needle),
            "format_eval_exact_jsonl missing {needle}: {line}"
        );
    }
    assert!(
        !line.contains("NaN") && !line.contains("inf") && !line.contains("Inf"),
        "non-finite float leaked into JSONL: {line}"
    );

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[derive(Clone, Debug, PartialEq)]
enum FlatJsonVal {
    Null,
    Bool(bool),
    Str(String),
    Num(String),
}

fn parse_flat_jsonl_object(
    src: &str,
) -> Result<std::collections::HashMap<String, FlatJsonVal>, String> {
    let trimmed = src.trim();
    if trimmed.contains('\n') || trimmed.contains('\r') {
        return Err("expected single-line JSONL object".to_string());
    }
    let mut cur = super::JsonCursor::new(trimmed);
    cur.expect_byte(b'{')?;
    let mut map = std::collections::HashMap::new();
    if cur.peek() == Some(b'}') {
        cur.expect_byte(b'}')?;
        if cur.peek().is_some() {
            return Err("trailing characters after JSON object".to_string());
        }
        return Ok(map);
    }
    loop {
        let key = cur.parse_string()?;
        cur.expect_byte(b':')?;
        let val = match cur.peek() {
            Some(b'"') => FlatJsonVal::Str(cur.parse_string()?),
            Some(b't') => {
                cur.skip_value()?;
                FlatJsonVal::Bool(true)
            }
            Some(b'f') => {
                cur.skip_value()?;
                FlatJsonVal::Bool(false)
            }
            Some(b'n') => {
                cur.skip_value()?;
                FlatJsonVal::Null
            }
            Some(_) => {
                let raw = cur.parse_number_str()?.to_string();
                let parsed = raw
                    .parse::<f64>()
                    .map_err(|_| format!("invalid JSON number '{raw}' for key '{key}'"))?;
                if !parsed.is_finite() {
                    return Err(format!("non-finite JSON number '{raw}' for key '{key}'"));
                }
                FlatJsonVal::Num(raw)
            }
            None => return Err(format!("unexpected EOF reading value for '{key}'")),
        };
        if map.insert(key.clone(), val).is_some() {
            return Err(format!("duplicate JSON key '{key}'"));
        }
        match cur.peek() {
            Some(b',') => {
                cur.expect_byte(b',')?;
            }
            Some(b'}') => {
                cur.expect_byte(b'}')?;
                break;
            }
            _ => return Err(format!("expected ',' or '}}' after key '{key}'")),
        }
    }
    if cur.peek().is_some() {
        return Err("trailing tokens after JSON object".to_string());
    }
    Ok(map)
}

#[test]
fn test_wcet_certify_eval_exact_max_speed_and_tondel_ohdd() {
    let s = |vals: &[&str]| -> Vec<String> { vals.iter().map(|v| (*v).to_string()).collect() };

    // 1) CLI flag parsing for `--certify-wcet <max_splits>` (including `0`) and error rejections.
    let p_zero = parse_eval_exact_args(&s(&["sol.empsol", "--certify-wcet", "0"])).unwrap();
    assert_eq!(p_zero.certify_wcet, Some(0));
    let p_20k = parse_eval_exact_args(&s(&["sol.empsol", "--certify-wcet", "20000"])).unwrap();
    assert_eq!(p_20k.certify_wcet, Some(20_000));
    for bad in [
        &["sol.empsol", "--certify-wcet"][..],
        &["sol.empsol", "--certify-wcet", "-1"][..],
        &["sol.empsol", "--certify-wcet", "abc"][..],
    ] {
        assert!(
            parse_eval_exact_args(&s(bad)).is_err(),
            "parse_eval_exact_args must reject {bad:?}"
        );
    }

    // 2) Synthetic 4D 81-region QP (`<= 256`: `MaxSpeed` skips `SuperTree` and serves directly
    //    via the 2-level 8-way `KdopBvh`; `TondelOhdd` builds OHDD).
    let (n, m, p) = (4usize, 8usize, 4usize);
    let (mut h, mut f_th, mut a) = (vec![0.0; n * n], vec![0.0; n * p], vec![0.0; m * n]);
    for j in 0..n {
        h[j * n + j] = 1.0 + 0.25 * (j as f64);
        f_th[j * p + j] = -1.0;
        a[(2 * j) * n + j] = 1.0;
        a[(2 * j + 1) * n + j] = -1.0;
    }
    let raw_4d = MpqpRaw {
        n,
        m,
        p,
        k_th: 0,
        n_eq: 0,
        flags: 1,
        h,
        f: vec![0.0; n],
        f_th,
        a,
        b: vec![0.4; m],
        b_th: vec![0.0; m * p],
        thmin: vec![-1.0; p],
        thmax: vec![1.0; p],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let (sol_4d, _, _) = solve_with_settings_prof(&raw_4d, &SolveSettings::default());
    assert_eq!(sol_4d.status, SolveStatus::Solved);
    assert_eq!(sol_4d.n_regions, 81);

    let pid = std::process::id();
    let tmp_dir = env::temp_dir().join(format!("empqp_cli_certify_wcet_{pid}"));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();
    let raw_path = tmp_dir.join("qp4d.mpqpbin");
    let sol_path = tmp_dir.join("qp4d.empsol");
    let out_jsonl = tmp_dir.join("out.jsonl");
    save_synthetic_mpqpbin(&raw_4d, &raw_path);
    sol_4d.save_empqpsol(&sol_path).unwrap();

    let raw_str = raw_path.to_str().unwrap();
    let sol_str = sol_path.to_str().unwrap();
    let out_str = out_jsonl.to_str().unwrap();

    const CERT_KEYS: [&str; 16] = [
        "cert_s",
        "cert_splits_done",
        "cert_active_cells",
        "cert_max_supernode_hops",
        "cert_max_t1_cands",
        "cert_max_bvh_nodes",
        "cert_max_bvh_leaves",
        "cert_max_bvh_cands",
        "cert_max_exact_hrep_survivors",
        "cert_max_ohdd_depth",
        "cert_max_ohdd_leaf_regions",
        "cert_max_total_flops",
        "cert_witness_bvh_nodes",
        "cert_witness_bvh_leaves",
        "cert_witness_bvh_cands",
        "cert_witness_hrep_survivors",
    ];

    let get_u64 = |obj: &std::collections::HashMap<String, FlatJsonVal>, key: &str| -> u64 {
        match obj.get(key) {
            Some(FlatJsonVal::Num(raw)) => raw
                .parse::<u64>()
                .unwrap_or_else(|e| panic!("key '{key}' expected integer, got '{raw}': {e}")),
            other => panic!("key '{key}' expected number, got {other:?}"),
        }
    };
    let get_f64 = |obj: &std::collections::HashMap<String, FlatJsonVal>, key: &str| -> f64 {
        match obj.get(key) {
            Some(FlatJsonVal::Num(raw)) => raw
                .parse::<f64>()
                .unwrap_or_else(|e| panic!("key '{key}' expected float, got '{raw}': {e}")),
            other => panic!("key '{key}' expected number, got {other:?}"),
        }
    };

    // 3) Omitting `--certify-wcet` emits `null` for all 16 `cert_*` fields (backward-compatible JSONL).
    let rc_off = cmd_eval_exact(&s(&[
        sol_str,
        "--prob",
        raw_str,
        "--mode",
        "max-speed",
        "--queries",
        "64",
        "--out",
        out_str,
    ]))
    .unwrap();
    assert_eq!(rc_off, ExitCode::SUCCESS);
    let obj_off = parse_flat_jsonl_object(&fs::read_to_string(&out_jsonl).unwrap()).unwrap();
    for key in CERT_KEYS {
        assert_eq!(
            obj_off.get(key),
            Some(&FlatJsonVal::Null),
            "expected {key}=null when --certify-wcet is omitted"
        );
    }

    // 4) Zero-split root bound (`--certify-wcet 0`) on `MaxSpeed`.
    let rc_zero = cmd_eval_exact(&s(&[
        sol_str,
        "--prob",
        raw_str,
        "--mode",
        "max-speed",
        "--queries",
        "64",
        "--certify-wcet",
        "0",
        "--out",
        out_str,
    ]))
    .unwrap();
    assert_eq!(rc_zero, ExitCode::SUCCESS);
    let obj_zero = parse_flat_jsonl_object(&fs::read_to_string(&out_jsonl).unwrap()).unwrap();
    assert_eq!(get_u64(&obj_zero, "cert_splits_done"), 0);
    assert_eq!(get_u64(&obj_zero, "cert_active_cells"), 1);
    let root_flops = get_u64(&obj_zero, "cert_max_total_flops");
    assert!(root_flops > 0);
    assert!(
        get_u64(&obj_zero, "cert_witness_bvh_nodes") <= get_u64(&obj_zero, "cert_max_bvh_nodes")
    );
    assert!(
        get_u64(&obj_zero, "cert_witness_bvh_leaves") <= get_u64(&obj_zero, "cert_max_bvh_leaves")
    );
    assert!(
        get_u64(&obj_zero, "cert_witness_bvh_cands") <= get_u64(&obj_zero, "cert_max_bvh_cands")
    );
    assert!(
        get_u64(&obj_zero, "cert_witness_hrep_survivors")
            <= get_u64(&obj_zero, "cert_max_exact_hrep_survivors")
    );

    // 5) `--certify-wcet 200` on `MaxSpeed` and `TondelOhdd`: valid JSONL + witness <= certified max.
    for mode in ["max-speed", "tondel"] {
        let rc = cmd_eval_exact(&s(&[
            sol_str,
            "--prob",
            raw_str,
            "--mode",
            mode,
            "--queries",
            "64",
            "--verify-kkt",
            "--certify-wcet",
            "200",
            "--out",
            out_str,
        ]))
        .unwrap();
        assert_eq!(
            rc,
            ExitCode::SUCCESS,
            "eval-exact --certify-wcet failed for {mode}"
        );
        let raw_line = fs::read_to_string(&out_jsonl).unwrap();
        let obj = parse_flat_jsonl_object(&raw_line)
            .unwrap_or_else(|e| panic!("invalid JSONL for {mode}: {e}\n{raw_line}"));
        assert_eq!(obj.get("mode"), Some(&FlatJsonVal::Str(mode.to_string())));
        assert_eq!(get_u64(&obj, "kkt_errors"), 0);

        for key in CERT_KEYS {
            assert!(
                matches!(obj.get(key), Some(FlatJsonVal::Num(_))),
                "mode={mode}: expected numeric {key}, got {:?}",
                obj.get(key)
            );
        }

        let cert_s = get_f64(&obj, "cert_s");
        assert!(cert_s.is_finite() && cert_s >= 0.0);
        let splits_done = get_u64(&obj, "cert_splits_done");
        let active_cells = get_u64(&obj, "cert_active_cells");
        let max_nodes = get_u64(&obj, "cert_max_bvh_nodes");
        let max_leaves = get_u64(&obj, "cert_max_bvh_leaves");
        let max_cands = get_u64(&obj, "cert_max_bvh_cands");
        let max_exact = get_u64(&obj, "cert_max_exact_hrep_survivors");
        let max_ohdd_depth = get_u64(&obj, "cert_max_ohdd_depth");
        let max_ohdd_leaf = get_u64(&obj, "cert_max_ohdd_leaf_regions");
        let max_flops = get_u64(&obj, "cert_max_total_flops");
        let wit_nodes = get_u64(&obj, "cert_witness_bvh_nodes");
        let wit_leaves = get_u64(&obj, "cert_witness_bvh_leaves");
        let wit_cands = get_u64(&obj, "cert_witness_bvh_cands");
        let wit_exact = get_u64(&obj, "cert_witness_hrep_survivors");

        assert!(splits_done <= 200);
        assert!(active_cells >= 1);
        assert!(max_flops > 0);
        assert!(
            wit_nodes <= max_nodes,
            "{mode}: wit_nodes {wit_nodes} > max_nodes {max_nodes}"
        );
        assert!(
            wit_leaves <= max_leaves,
            "{mode}: wit_leaves {wit_leaves} > max_leaves {max_leaves}"
        );
        assert!(
            wit_cands <= max_cands,
            "{mode}: wit_cands {wit_cands} > max_cands {max_cands}"
        );
        assert!(
            wit_exact <= max_exact,
            "{mode}: wit_exact {wit_exact} > max_exact {max_exact}"
        );
        assert!(
            max_exact <= max_cands,
            "{mode}: max_exact {max_exact} > max_cands {max_cands}"
        );

        if mode == "max-speed" {
            assert_eq!(max_ohdd_depth, 0);
            assert_eq!(max_ohdd_leaf, 0);
            assert!(max_nodes > 0 && max_leaves > 0 && max_cands > 0);
            assert_eq!(get_u64(&obj, "super_tree_max_depth"), 0);
            assert_eq!(get_u64(&obj, "cert_max_supernode_hops"), 0);
            assert!(
                max_flops <= root_flops,
                "B&B splits must not worsen root flop bound ({max_flops} > {root_flops})"
            );
        } else {
            assert!(max_ohdd_depth > 0 && max_ohdd_leaf > 0);
            assert_eq!(max_ohdd_depth, get_u64(&obj, "ohdd_max_depth"));
            assert_eq!(max_ohdd_leaf, get_u64(&obj, "ohdd_max_leaf_size"));
            assert_eq!(get_u64(&obj, "cert_max_supernode_hops"), 0);
            assert_eq!(get_u64(&obj, "cert_max_t1_cands"), 0);
        }
    }

    // 6) Lightweight 6D independent-block QP (`3^6 = 729 > 256` regions, solved via block
    //    decomposition in milliseconds): verifies `MaxSpeed` activates Tier-1 `SuperTree` and
    //    produces `super_tree_max_depth > 0`, `cert_max_supernode_hops > 0`, `cert_max_t1_cands > 0`.
    let (n6, m6, p6) = (6usize, 12usize, 6usize);
    let (mut h6, mut f_th6, mut a6) = (vec![0.0; n6 * n6], vec![0.0; n6 * p6], vec![0.0; m6 * n6]);
    for j in 0..n6 {
        h6[j * n6 + j] = 1.0 + 0.1 * (j as f64);
        f_th6[j * p6 + j] = -1.0;
        a6[(2 * j) * n6 + j] = 1.0;
        a6[(2 * j + 1) * n6 + j] = -1.0;
    }
    let raw_6d = MpqpRaw {
        n: n6,
        m: m6,
        p: p6,
        k_th: 0,
        n_eq: 0,
        flags: 1,
        h: h6,
        f: vec![0.0; n6],
        f_th: f_th6,
        a: a6,
        b: vec![0.4; m6],
        b_th: vec![0.0; m6 * p6],
        thmin: vec![-1.0; p6],
        thmax: vec![1.0; p6],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let (sol_6d, _, _) = solve_with_settings_prof(&raw_6d, &SolveSettings::default());
    assert_eq!(sol_6d.status, SolveStatus::Solved);
    assert_eq!(sol_6d.n_regions, 729);
    let raw6_path = tmp_dir.join("qp6d.mpqpbin");
    let sol6_path = tmp_dir.join("qp6d.empsol");
    save_synthetic_mpqpbin(&raw_6d, &raw6_path);
    sol_6d.save_empqpsol(&sol6_path).unwrap();
    let rc6 = cmd_eval_exact(&s(&[
        sol6_path.to_str().unwrap(),
        "--prob",
        raw6_path.to_str().unwrap(),
        "--mode",
        "max-speed",
        "--queries",
        "32",
        "--verify-kkt",
        "--certify-wcet",
        "64",
        "--out",
        out_str,
    ]))
    .unwrap();
    assert_eq!(rc6, ExitCode::SUCCESS);
    let obj6 = parse_flat_jsonl_object(&fs::read_to_string(&out_jsonl).unwrap()).unwrap();
    assert_eq!(get_u64(&obj6, "n_regions"), 729);
    assert_eq!(get_u64(&obj6, "kkt_errors"), 0);
    assert!(
        get_u64(&obj6, "super_tree_max_depth") > 0,
        "expected SuperTree active for 729-region MaxSpeed"
    );
    assert!(
        get_u64(&obj6, "cert_max_supernode_hops") > 0,
        "expected cert_max_supernode_hops > 0 for 729-region MaxSpeed"
    );
    assert!(
        get_u64(&obj6, "cert_max_t1_cands") > 0,
        "expected cert_max_t1_cands > 0 for 729-region MaxSpeed"
    );
    assert!(get_u64(&obj6, "cert_max_total_flops") > 0);

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_cli_contract_flags_exit_codes_json_utf8_and_sampling() {
    let s = |vals: &[&str]| -> Vec<String> { vals.iter().map(|v| (*v).to_string()).collect() };

    // 1) `parse_timeout` rejects negative, non-finite, and overflow values cleanly.
    for bad_t in [
        "-5", "-0.001", "NaN", "inf", "-inf", "1e13", "1e20", "1e308",
    ] {
        assert!(
            parse_timeout(bad_t, "--timeout").is_err(),
            "parse_timeout must reject '{bad_t}'"
        );
    }
    assert_eq!(parse_timeout("0", "--timeout").unwrap(), None);
    assert_eq!(parse_timeout("12.5", "--timeout").unwrap(), Some(12.5));

    // 2) `parse_radius` rejects `< R_MIN_FLOOR` (1e-10) and non-finite early in `solve` & `bench`.
    for bad_r in ["-1e-7", "0", "1e-11", "NaN", "inf", "-inf"] {
        assert!(
            parse_radius(bad_r, "--radius").is_err(),
            "parse_radius must reject '{bad_r}'"
        );
        assert!(parse_solve_args(&s(&["p.mpqpbin", "--radius", bad_r])).is_err());
        assert!(parse_bench_args(&s(&["--files", "p.mpqpbin", "--radius", bad_r])).is_err());
    }
    assert!((parse_radius("1e-10", "--radius").unwrap() - 1e-10).abs() <= 1e-20);
    assert!((parse_radius("1e-7", "--radius").unwrap() - 1e-7).abs() <= 1e-18);
    assert!((parse_radius("1e-5", "--radius").unwrap() - 1e-5).abs() <= 1e-18);

    // 3) Every subcommand handles `-h` / `--help` and exits 0 cleanly.
    for flag in ["-h", "--help"] {
        assert_eq!(cmd_solve(&s(&[flag])).unwrap(), ExitCode::SUCCESS);
        assert_eq!(cmd_bench(&s(&[flag])).unwrap(), ExitCode::SUCCESS);
        assert_eq!(cmd_verify(&s(&[flag])).unwrap(), ExitCode::SUCCESS);
        assert_eq!(cmd_fair_audit(&s(&[flag])).unwrap(), ExitCode::SUCCESS);
        assert_eq!(cmd_codegen_c(&s(&[flag])).unwrap(), ExitCode::SUCCESS);
        assert_eq!(cmd_eval_exact(&s(&[flag])).unwrap(), ExitCode::SUCCESS);
        assert_eq!(cmd_eval_hybrid(&s(&[flag])).unwrap(), ExitCode::SUCCESS);
        assert_eq!(cmd_cuda_bench(&s(&[flag])).unwrap(), ExitCode::SUCCESS);
    }

    // 4) `JsonCursor`: preserves multi-byte UTF-8 + surrogate pairs & enforces depth cap (`64`).
    let utf8_json = r#""你好世界-αβγ-café-\uD83D\uDE80""#;
    let mut cur = JsonCursor::new(utf8_json);
    assert_eq!(cur.parse_string().unwrap(), "你好世界-αβγ-café-🚀");

    let mut deep_json = String::new();
    for _ in 0..80 {
        deep_json.push('[');
    }
    deep_json.push('0');
    for _ in 0..80 {
        deep_json.push(']');
    }
    let mut deep_cur = JsonCursor::new(&deep_json);
    assert!(
        deep_cur.skip_value().is_err(),
        "deeply nested JSON (> 64) must return Err instead of recursing unboundedly"
    );

    // 5) `sample_in_domain_queries` returns `Err` on empty solution with restrictive polytope.
    let raw_infeas_poly = MpqpRaw {
        n: 1,
        m: 2,
        p: 2,
        k_th: 1,
        n_eq: 0,
        flags: 1,
        h: vec![1.0],
        f: vec![0.0],
        f_th: vec![-1.0, 0.0],
        a: vec![1.0, -1.0],
        b: vec![0.5, 0.5],
        b_th: vec![0.0; 4],
        thmin: vec![0.0, 0.0],
        thmax: vec![1.0, 1.0],
        ath: vec![1.0, 1.0],
        bth: vec![-1.0], // x + y <= -1 impossible on [0, 1]^2
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let empty_sol = ExplicitSolution {
        status: SolveStatus::Infeasible,
        problem_class: empqp_core::types::ProblemClass::StrictConvexQp,
        min_norm_radius: R_MIN,
        n: 1,
        m: 2,
        p: 2,
        n_regions: 0,
        theta_center: vec![0.5, 0.5],
        theta_scale: vec![0.5, 0.5],
        region_halfspace_offsets: vec![0],
        a_reg: Vec::new(),
        b_reg: Vec::new(),
        cheb_centers: Vec::new(),
        cheb_radii_norm: Vec::new(),
        region_flags: Vec::new(),
        f_z: Vec::new(),
        g_z: Vec::new(),
        active_offsets: vec![0],
        active_indices: Vec::new(),
        aux: None,
        diagnostics: Default::default(),
    };
    assert!(
        sample_in_domain_queries(&empty_sol, Some(&raw_infeas_poly), 8, 42).is_err(),
        "empty solution with unsatisfiable polyhedral domain must fail cleanly"
    );

    // 6) Synthetic problem for end-to-end CLI checks (`solve`, `bench`, `fair-audit`, `codegen-c`,
    //    `eval-exact`, `eval-hybrid`).
    let raw_2d = MpqpRaw {
        n: 2,
        m: 4,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 1,
        h: vec![2.0, 0.2, 0.2, 1.8],
        f: vec![0.0, 0.0],
        f_th: vec![-1.2, 0.1, -0.1, -1.2],
        a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b: vec![0.4, 0.4, 0.4, 0.4],
        b_th: vec![0.0; 8],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let raw_1d = MpqpRaw {
        n: 1,
        m: 2,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 1,
        h: vec![1.0],
        f: vec![0.0],
        f_th: vec![-1.0],
        a: vec![1.0, -1.0],
        b: vec![0.5, 0.5],
        b_th: vec![0.0, 0.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };

    let pid = std::process::id();
    let tmp_dir = env::temp_dir().join(format!("empqp_cli_contract_hardening_{pid}"));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();
    let raw2_path = tmp_dir.join("p2.mpqpbin");
    let raw1_path = tmp_dir.join("p1.mpqpbin");
    save_synthetic_mpqpbin(&raw_2d, &raw2_path);
    save_synthetic_mpqpbin(&raw_1d, &raw1_path);
    let raw2_str = raw2_path.to_str().unwrap();
    let raw1_str = raw1_path.to_str().unwrap();

    // `cmd_solve --out`: creates nested parent dir on `Solved`, refuses to write on `RegionLimitReached`.
    let nested_ok = tmp_dir.join("nested_a/nested_b/sol_ok.empqpsol");
    let rc_ok = cmd_solve(&s(&[raw2_str, "--out", nested_ok.to_str().unwrap()])).unwrap();
    assert_eq!(rc_ok, ExitCode::SUCCESS);
    assert!(nested_ok.is_file());

    let nested_cap = tmp_dir.join("nested_cap/sol_cap.empqpsol");
    let rc_cap = cmd_solve(&s(&[
        raw2_str,
        "--max-regions",
        "1",
        "--out",
        nested_cap.to_str().unwrap(),
    ]))
    .unwrap();
    assert_eq!(rc_cap, ExitCode::from(1));
    assert!(
        !nested_cap.exists(),
        "cmd_solve must not write --out file when solve did not reach Solved"
    );

    // `cmd_bench`: non-zero exit on missing file (`LoadError`).
    let missing_path = tmp_dir.join("does_not_exist.mpqpbin");
    let rc_miss = cmd_bench(&s(&["--files", missing_path.to_str().unwrap()])).unwrap();
    assert_eq!(rc_miss, ExitCode::from(1));

    // `cmd_fair_audit`: skips Tier-B when `--tier-b` is omitted, runs it when requested.
    let audit_no_b = tmp_dir.join("audit_no_b.jsonl");
    let audit_with_b = tmp_dir.join("audit_with_b.jsonl");
    let rc_fa0 = cmd_fair_audit(&s(&[
        raw2_str,
        nested_ok.to_str().unwrap(),
        "--out",
        audit_no_b.to_str().unwrap(),
    ]))
    .unwrap();
    assert_eq!(rc_fa0, ExitCode::SUCCESS);
    let txt_no_b = fs::read_to_string(&audit_no_b).unwrap();
    assert!(
        txt_no_b.contains("\"n_laws_gt_1e6\":null"),
        "fair-audit without --tier-b must not run Tier-B: {txt_no_b}"
    );

    let rc_fa1 = cmd_fair_audit(&s(&[
        raw2_str,
        nested_ok.to_str().unwrap(),
        "--tier-b",
        "--out",
        audit_with_b.to_str().unwrap(),
    ]))
    .unwrap();
    assert_eq!(rc_fa1, ExitCode::SUCCESS);
    let txt_with_b = fs::read_to_string(&audit_with_b).unwrap();
    assert!(
        !txt_with_b.contains("\"n_laws_gt_1e6\":null"),
        "fair-audit with --tier-b must populate n_laws_gt_1e6: {txt_with_b}"
    );

    // `codegen-c`: `--precision` alias and `--verify-cc` flag parsing.
    let cg_prec = parse_codegen_c_args(&s(&[
        nested_ok.to_str().unwrap(),
        "--out-dir",
        tmp_dir.join("cg_prec").to_str().unwrap(),
        "--precision",
        "f32",
        "--verify-cc",
    ]))
    .unwrap();
    assert_eq!(cg_prec.scalar, ScalarType::F32);
    assert!(cg_prec.verify_cc);

    // `eval-exact`: `--thetas` & `--n-queries` aliases.
    let ee_alias = parse_eval_exact_args(&s(&[
        nested_ok.to_str().unwrap(),
        "--thetas",
        "q.f64",
        "--n-queries",
        "12",
    ]))
    .unwrap();
    assert_eq!(ee_alias.queries_file, Some(PathBuf::from("q.f64")));
    assert_eq!(ee_alias.queries, Some(12));

    // `eval-hybrid`: dim mismatch rejected, plus `--thetas`, `--fallback`, `--precision`, `--threads`, `--out`.
    let err_dim = cmd_eval_hybrid(&s(&[raw1_str, nested_ok.to_str().unwrap()])).unwrap_err();
    assert!(
        err_dim.contains("dimension mismatch"),
        "expected dim mismatch error, got: {err_dim}"
    );

    let thetas_path = tmp_dir.join("thetas.f64");
    let mut tb = Vec::new();
    for q in 0..32 {
        let x = -0.8 + 1.6 * (q as f64) / 31.0;
        let y = 0.7 - 1.4 * (q as f64) / 31.0;
        tb.extend_from_slice(&x.to_le_bytes());
        tb.extend_from_slice(&y.to_le_bytes());
    }
    fs::write(&thetas_path, &tb).unwrap();

    for (fb, prec) in [
        ("online", "adaptive"),
        ("explicit", "fast53"),
        ("nearest", "exact"),
    ] {
        let out_h = tmp_dir.join(format!("hyb_out/hyb_{fb}.jsonl"));
        let rc_h = cmd_eval_hybrid(&s(&[
            raw2_str,
            nested_ok.to_str().unwrap(),
            "--top-k",
            "4",
            "--thetas",
            thetas_path.to_str().unwrap(),
            "--fallback",
            fb,
            "--precision",
            prec,
            "--threads",
            "2",
            "--out",
            out_h.to_str().unwrap(),
        ]))
        .unwrap();
        assert_eq!(rc_h, ExitCode::SUCCESS, "eval-hybrid {fb}/{prec} failed");
        let htxt = fs::read_to_string(&out_h).unwrap();
        let hobj = parse_flat_jsonl_object(&htxt).unwrap();
        assert_eq!(
            hobj.get("fallback"),
            Some(&FlatJsonVal::Str(fb.to_string()))
        );
        assert_eq!(
            hobj.get("precision"),
            Some(&FlatJsonVal::Str(prec.to_string()))
        );
        assert_eq!(
            hobj.get("queries"),
            Some(&FlatJsonVal::Num("32".to_string()))
        );
        assert_eq!(
            hobj.get("threads"),
            Some(&FlatJsonVal::Num("2".to_string()))
        );
    }

    // `eval-hybrid --fallback explicit --top-k 1` with mixed in-domain hits, in-domain
    // misses, and truly out-of-domain queries must count misses in `misses` (not `out_of_domain`)
    // and satisfy `explicit_hits + misses + out_of_domain + infeasible == queries`.
    let mixed_thetas_path = tmp_dir.join("mixed_thetas.f64");
    let mut mtb = Vec::new();
    // 16 in-domain queries spanning [-0.9, 0.9]^2 plus 2 strictly out-of-domain queries [5.0, 5.0].
    for q in 0..16 {
        let x = -0.9 + 1.8 * ((q % 4) as f64) / 3.0;
        let y = -0.9 + 1.8 * ((q / 4) as f64) / 3.0;
        mtb.extend_from_slice(&x.to_le_bytes());
        mtb.extend_from_slice(&y.to_le_bytes());
    }
    for _ in 0..2 {
        mtb.extend_from_slice(&5.0f64.to_le_bytes());
        mtb.extend_from_slice(&5.0f64.to_le_bytes());
    }
    fs::write(&mixed_thetas_path, &mtb).unwrap();
    let out_exp = tmp_dir.join("hyb_out/hyb_explicit_miss_check.jsonl");
    let rc_exp = cmd_eval_hybrid(&s(&[
        raw2_str,
        nested_ok.to_str().unwrap(),
        "--top-k",
        "1",
        "--thetas",
        mixed_thetas_path.to_str().unwrap(),
        "--fallback",
        "explicit",
        "--out",
        out_exp.to_str().unwrap(),
    ]))
    .unwrap();
    assert_eq!(rc_exp, ExitCode::SUCCESS);
    let etxt = fs::read_to_string(&out_exp).unwrap();
    let eobj = parse_flat_jsonl_object(&etxt).unwrap();
    let get_u = |k: &str| match eobj.get(k) {
        Some(FlatJsonVal::Num(s)) => s.parse::<usize>().expect("parse usize"),
        other => panic!("expected numeric field {k}, got {other:?} in {etxt}"),
    };
    let e_hits = get_u("explicit_hits");
    let e_misses = get_u("misses");
    let e_ood = get_u("out_of_domain");
    let e_infeas = get_u("infeasible");
    assert_eq!(get_u("queries"), 18);
    assert_eq!(
        e_ood, 2,
        "only strictly out-of-domain points belong in out_of_domain: {etxt}"
    );
    assert_eq!(
        e_infeas, 0,
        "explicit-only misses must not inflate infeasible: {etxt}"
    );
    assert!(
        e_misses > 0,
        "top-k=1 explicit-only must report in-domain misses > 0: {etxt}"
    );
    assert_eq!(
        e_hits + e_misses + e_ood + e_infeas,
        18,
        "counts must partition queries exactly: {etxt}"
    );

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_verify_cc_args_cross_compiler_and_cuda_warm_gate() {
    use empqp_cuda::REGION_NONE;
    use std::ffi::OsStr;

    let to_strs = |xs: &[std::ffi::OsString]| -> Vec<String> {
        xs.iter()
            .map(|s| s.to_string_lossy().into_owned())
            .collect()
    };

    // 1. GCC / Clang (POSIX): MUST NOT emit `--` (GNU gcc 11.4 rejects `--`),
    //    MUST prefix relative `-` paths with `./` (via Path::new(".").join), and MUST enable
    //    `-Wdouble-promotion` when compute OR storage scalar is `F32`.
    let gcc_normal = to_strs(&build_verify_cc_args(
        "gcc",
        Path::new("out/ctrl.c"),
        ScalarType::F64,
        None,
    ));
    assert!(!gcc_normal.iter().any(|a| a == "--"));
    assert!(!gcc_normal.iter().any(|a| a == "-Wdouble-promotion"));
    assert_eq!(gcc_normal.last().map(String::as_str), Some("out/ctrl.c"));

    let gcc_f64_store_f64 = to_strs(&build_verify_cc_args(
        "gcc",
        Path::new("out/ctrl.c"),
        ScalarType::F64,
        Some(ScalarType::F64),
    ));
    assert!(!gcc_f64_store_f64.iter().any(|a| a == "-Wdouble-promotion"));

    let gcc_mixed = to_strs(&build_verify_cc_args(
        "gcc",
        Path::new("out/ctrl.c"),
        ScalarType::F64,
        Some(ScalarType::F32),
    ));
    assert!(gcc_mixed.iter().any(|a| a == "-Wdouble-promotion"));

    let clang_dash = build_verify_cc_args("clang", Path::new("-dash.c"), ScalarType::F32, None);
    assert!(!clang_dash.iter().any(|a| a == OsStr::new("--")));
    assert!(clang_dash
        .iter()
        .any(|a| a == OsStr::new("-Wdouble-promotion")));
    assert_eq!(
        clang_dash.last().map(Path::new),
        Some(Path::new(".").join("-dash.c").as_path())
    );

    let gcc_abs = to_strs(&build_verify_cc_args(
        "/usr/bin/gcc",
        Path::new("/tmp/out/ctrl.c"),
        ScalarType::F64,
        None,
    ));
    assert!(!gcc_abs.iter().any(|a| a == "--"));
    assert_eq!(gcc_abs.last().map(String::as_str), Some("/tmp/out/ctrl.c"));

    // 2. MSVC `cl` and `clang-cl`: MUST bind source path with `/Tc<path>`, resolve leading `-`
    //    or `/` paths without dropping `.`, and never emit POSIX flags or `--`.
    for cc in ["cl", "CL.EXE", "clang-cl", r"C:\LLVM\bin\clang-cl.exe"] {
        let args_dash = to_strs(&build_verify_cc_args(
            cc,
            Path::new("-evil.c"),
            ScalarType::F64,
            None,
        ));
        assert!(!args_dash.iter().any(|a| a == "--" || a == "-std=c99"));
        assert!(args_dash.starts_with(&[
            "/nologo".to_string(),
            "/W4".to_string(),
            "/WX".to_string(),
            "/Zs".to_string(),
        ]));
        let last = args_dash.last().unwrap();
        assert!(
            last.starts_with("/Tc") && last != "/Tc-evil.c" && last.ends_with("-evil.c"),
            "{cc}: expected resolved /Tc path for -evil.c, got {last}"
        );

        let args_slash = to_strs(&build_verify_cc_args(
            cc,
            Path::new("/drive_rel/ctrl.c"),
            ScalarType::F32,
            Some(ScalarType::F32),
        ));
        assert_eq!(args_slash.len(), 5);
        let last_s = args_slash.last().unwrap();
        assert!(
            last_s.starts_with("/Tc") && last_s.ends_with("ctrl.c"),
            "{cc}: expected bound /Tc path for /drive_rel/ctrl.c, got {last_s}"
        );
    }

    // 3. End-to-end `codegen-c --verify-cc` real compiler check (including a leading-`-` subdir!).
    if detect_test_cc().is_some() {
        let raw = MpqpRaw {
            n: 1,
            m: 2,
            p: 1,
            k_th: 0,
            n_eq: 0,
            flags: 1,
            h: vec![1.0],
            f: vec![0.0],
            f_th: vec![-1.0],
            a: vec![1.0, -1.0],
            b: vec![0.5, 0.5],
            b_th: vec![0.0, 0.0],
            thmin: vec![-1.0],
            thmax: vec![1.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let (sol, _, _) = solve_with_settings_prof(&raw, &SolveSettings::default());
        let pid = std::process::id();
        let base_dir = env::temp_dir().join(format!("empqp_verify_cc_{pid}"));
        let _ = fs::remove_dir_all(&base_dir);
        fs::create_dir_all(&base_dir).unwrap();
        let sol_path = base_dir.join("unit.empqpsol");
        sol.save_empqpsol(&sol_path).unwrap();
        let out_dir = base_dir.join("-dash_out");
        let s = |vals: &[&str]| -> Vec<String> { vals.iter().map(|v| (*v).to_string()).collect() };
        let rc = cmd_codegen_c(&s(&[
            sol_path.to_str().unwrap(),
            "--out-dir",
            out_dir.to_str().unwrap(),
            "--prefix",
            "verify_cc_test",
            "--verify-cc",
        ]))
        .expect("cmd_codegen_c --verify-cc must succeed under real gcc");
        assert_eq!(rc, ExitCode::SUCCESS);
        let _ = fs::remove_dir_all(&base_dir);
    }

    // 4. CUDA warm-start max-diff & gate verification.
    let d_warm = compute_warm_max_diff(&[1.0, 2.0], &[0], &[1.0, 2.0 + 1e-10], &[0], 2);
    assert!((d_warm - 1e-10).abs() < 1e-15, "unexpected d_warm={d_warm}");
    assert!(compute_warm_max_diff(&[1.0, 2.0], &[0], &[1.0, f64::NAN], &[0], 2).is_infinite());
    assert!(compute_warm_max_diff(&[1.0, 2.0], &[0], &[0.0, 0.0], &[REGION_NONE], 2).is_infinite());

    let ok_kkt = BatchKktReport {
        max_kkt_res: 1e-12,
        kkt_errors: 0,
        ..BatchKktReport::default()
    };
    let bad_kkt = BatchKktReport {
        max_kkt_res: 1e-3,
        kkt_errors: 2,
        ..BatchKktReport::default()
    };
    assert_eq!(
        evaluate_cuda_pareto_gate(Some(ok_kkt), Some(ok_kkt), Some(1e-11), 1e-8, 0),
        ("Ok", false)
    );
    assert_eq!(
        evaluate_cuda_pareto_gate(Some(ok_kkt), Some(bad_kkt), Some(0.0), 1e-8, 0),
        ("KktFail", true)
    );
    assert_eq!(
        evaluate_cuda_pareto_gate(Some(ok_kkt), Some(ok_kkt), Some(1e-5), 1e-8, 0),
        ("WarmDiffFail", true)
    );
    assert_eq!(
        evaluate_cuda_pareto_gate(None, None, Some(f64::NAN), 1e-8, 0),
        ("WarmDiffFail", true)
    );
    assert_eq!(
        evaluate_cuda_pareto_gate(Some(ok_kkt), Some(ok_kkt), Some(0.0), 1e-8, 1),
        ("CpuMismatch", true)
    );
}

#[test]
fn test_verify_cc_response_file_guard_and_slice_max_diff_nan_handling() {
    let to_strs = |v: &[std::ffi::OsString]| -> Vec<String> {
        v.iter().map(|x| x.to_string_lossy().into_owned()).collect()
    };

    // Relative paths beginning with `@` must be prefixed with `./` for GCC/Clang so the driver
    // cannot interpret them as response files.
    for cc in ["gcc", "clang", "cc"] {
        let args_at = to_strs(&build_verify_cc_args(
            cc,
            Path::new("@response.c"),
            ScalarType::F64,
            None,
        ));
        let last = args_at.last().unwrap();
        assert!(
            last.starts_with("./@") || last.starts_with(".\\@"),
            "{cc}: expected ./@ guard for relative @response.c, got {last}"
        );
        let args_dash = to_strs(&build_verify_cc_args(
            cc,
            Path::new("-flag.c"),
            ScalarType::F32,
            None,
        ));
        let last_d = args_dash.last().unwrap();
        assert!(
            last_d.starts_with("./-") || last_d.starts_with(".\\-"),
            "{cc}: expected ./- guard for relative -flag.c, got {last_d}"
        );
    }

    // `compute_slice_max_abs_diff` must never swallow NaN or Infinity into 0.0.
    let d_ok = compute_slice_max_abs_diff(&[1.0, -2.5], &[1.0, -2.5 + 1e-9]);
    assert!((d_ok - 1e-9).abs() < 1e-15);
    assert!(compute_slice_max_abs_diff(&[1.0, f64::NAN], &[1.0, 2.0]).is_infinite());
    assert!(compute_slice_max_abs_diff(&[f64::NAN, 1.0], &[1.0, 1.0]).is_infinite());
    assert!(compute_slice_max_abs_diff(&[1.0, f64::INFINITY], &[1.0, 1.0]).is_infinite());
    assert!(compute_slice_max_abs_diff(&[1.0], &[1.0, 2.0]).is_infinite());
}

#[test]
fn test_fallible_alloc_and_json_nonfinite_rejection() {
    use super::{try_vec_filled, try_vec_with_capacity};

    // Enormous capacity requests must return Err gracefully without aborting the process.
    assert!(try_vec_with_capacity::<f64>(usize::MAX / 16, "huge_cap").is_err());
    assert!(try_vec_filled::<f64>(usize::MAX / 16, 0.0, "huge_fill").is_err());

    // Overflowing JSON floats (`1e999` / `-1e999`) must be rejected rather than parsed as Inf.
    let inf_json =
        r#"{"n":1,"p":1,"regions":[{"a_orig":[1e999],"b_orig":[1.0],"f_z":[0.0],"g_z":[0.0]}]}"#;
    let ninf_json =
        r#"{"n":1,"p":1,"regions":[{"a_orig":[-1e999],"b_orig":[1.0],"f_z":[0.0],"g_z":[0.0]}]}"#;
    assert!(parse_external_table_json(inf_json).is_err());
    assert!(parse_external_table_json(ninf_json).is_err());
}

#[cfg(unix)]
#[test]
fn test_collect_mpqpbin_breaks_symlink_cycles() {
    use std::os::unix::fs::symlink;

    let root = env::temp_dir().join(format!("empqp_cli_symlink_cycle_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();
    let sample = root.join("ok.mpqpbin");
    fs::write(&sample, b"placeholder").unwrap();
    symlink(&root, root.join("loop_a")).unwrap();
    symlink(&root, root.join("loop_b")).unwrap();

    let mut found = Vec::new();
    super::collect_mpqpbin(&root, &mut found).expect("symlink cycle must be skipped cleanly");
    assert_eq!(found.len(), 1);
    assert_eq!(
        found[0].file_name().and_then(|s| s.to_str()),
        Some("ok.mpqpbin")
    );
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_oom_guards_for_malformed_empsol_and_huge_iters() {
    use empqp_core::types::{ProblemClass, SolveDiagnostics};

    use super::{external_table_from_solution, probe_index_workspace_alloc};

    // 1. Workspace preflight rejects huge n/m, overflow copy counts, and huge extra buffers.
    assert!(probe_index_workspace_alloc(u32::MAX as usize, 4, 2, 1, 0, "huge_n").is_err());
    assert!(probe_index_workspace_alloc(2, u32::MAX as usize, 2, 1, 0, "huge_m").is_err());
    assert!(probe_index_workspace_alloc(1024, 1024, 16, usize::MAX, 0, "ovf_copies").is_err());
    assert!(probe_index_workspace_alloc(2, 4, 2, 1, usize::MAX / 2, "huge_extra").is_err());
    assert!(probe_index_workspace_alloc(16, 64, 4, 4, 4096, "normal").is_ok());

    // 2. 120 B valid-CRC32 .empqpsol with n = u32::MAX, n_regions = 0 into `cmd_eval_exact`
    //    must return Err cleanly (never SIGABRT on workspace or z_tmp allocation).
    let pid = std::process::id();
    let sol_zero_huge_n = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: u32::MAX as usize,
        m: 4,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0, 0.0],
        theta_scale: vec![1.0, 1.0],
        n_regions: 0,
        region_halfspace_offsets: vec![0],
        a_reg: Vec::new(),
        b_reg: Vec::new(),
        cheb_centers: Vec::new(),
        cheb_radii_norm: Vec::new(),
        region_flags: Vec::new(),
        active_offsets: vec![0],
        active_indices: Vec::new(),
        f_z: Vec::new(),
        g_z: Vec::new(),
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    let tmp_huge_n = env::temp_dir().join(format!("empqp_cli_huge_n_{pid}.empqpsol"));
    sol_zero_huge_n
        .save_empqpsol(&tmp_huge_n)
        .expect("serialize 0-region huge-n sol");
    let s = |xs: &[&str]| -> Vec<String> { xs.iter().map(|v| (*v).to_string()).collect() };
    let huge_n_str = tmp_huge_n.to_str().unwrap();
    assert!(
        cmd_eval_exact(&s(&[huge_n_str, "--queries", "1", "--threads", "2"])).is_err(),
        "eval-exact on 0-region n=u32::MAX .empqpsol must return Err cleanly"
    );
    assert!(
        cmd_eval_exact(&s(&[
            huge_n_str,
            "--queries",
            "1",
            "--threads",
            "2",
            "--amac"
        ]))
        .is_err(),
        "eval-exact --amac on 0-region n=u32::MAX .empqpsol must return Err cleanly"
    );

    // 3. 200 B valid-CRC32 --no-laws .empqpsol with n = u32::MAX, n_regions = 1 into
    //    `external_table_from_solution` and `cmd_fair_audit` must never SIGABRT.
    let sol_nolaws_huge_n = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: u32::MAX as usize,
        m: 4,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0, 0.0],
        theta_scale: vec![1.0, 1.0],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 4],
        a_reg: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b_reg: vec![1.0; 4],
        cheb_centers: vec![0.0, 0.0],
        cheb_radii_norm: vec![1.0],
        region_flags: vec![0],
        active_offsets: vec![0, 0],
        active_indices: Vec::new(),
        f_z: Vec::new(),
        g_z: Vec::new(),
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    assert!(
        external_table_from_solution(&sol_nolaws_huge_n).is_err(),
        "external_table_from_solution on no-laws n=u32::MAX must return Err cleanly"
    );
    let tmp_raw = env::temp_dir().join(format!("empqp_cli_fair_raw_{pid}.mpqpbin"));
    let tmp_sol = env::temp_dir().join(format!("empqp_cli_fair_sol_{pid}.empqpsol"));
    let tmp_ext = env::temp_dir().join(format!("empqp_cli_fair_ext_{pid}.empqpsol"));
    let raw_small = MpqpRaw {
        n: 1,
        m: 2,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 1,
        h: vec![2.0],
        f: vec![0.0],
        f_th: vec![-1.0],
        a: vec![1.0, -1.0],
        b: vec![0.5, 0.5],
        b_th: vec![0.0, 0.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    save_synthetic_mpqpbin(&raw_small, &tmp_raw);
    let (sol_small, _, _) = solve_with_settings_prof(&raw_small, &SolveSettings::default());
    sol_small.save_empqpsol(&tmp_sol).unwrap();
    sol_nolaws_huge_n.save_empqpsol(&tmp_ext).unwrap();
    let fair_err = cmd_fair_audit(&s(&[
        tmp_raw.to_str().unwrap(),
        tmp_sol.to_str().unwrap(),
        tmp_ext.to_str().unwrap(),
    ]))
    .expect_err("fair-audit on dim-mismatched huge-n external sol must reject without OOM");
    assert!(
        fair_err.contains("dimension mismatch"),
        "expected dimension mismatch error, got: {fair_err}"
    );

    // 4. `cuda-bench --iters 100000000000` must fail cleanly without OOM abort.
    assert!(
        cmd_cuda_bench(&s(&[
            tmp_sol.to_str().unwrap(),
            "--batch",
            "16",
            "--iters",
            "100000000000"
        ]))
        .is_err(),
        "cuda-bench with huge --iters must return Err cleanly"
    );

    // 5. `eval-hybrid --fallback explicit|nearest --threads 2` smoke check via parallel_into path.
    for fb in ["explicit", "nearest"] {
        let rc = cmd_eval_hybrid(&s(&[
            tmp_raw.to_str().unwrap(),
            tmp_sol.to_str().unwrap(),
            "--fallback",
            fb,
            "--queries",
            "32",
            "--threads",
            "2",
        ]))
        .expect("eval-hybrid explicit/nearest multithreaded path");
        assert_eq!(rc, ExitCode::SUCCESS);
    }

    let _ = fs::remove_file(&tmp_huge_n);
    let _ = fs::remove_file(&tmp_raw);
    let _ = fs::remove_file(&tmp_sol);
    let _ = fs::remove_file(&tmp_ext);
}

#[test]
fn test_cli_v101_strict_radius_cut_lip_rows_and_jsonl() {
    use empqp_core::types::SolveDiagnostics;

    let s = |vals: &[&str]| -> Vec<String> { vals.iter().map(|v| (*v).to_string()).collect() };

    // 1) Parsing `--strict-radius-cut` and `--lip-rows` in `solve` & `bench`, plus rejections.
    let sa_def = parse_solve_args(&s(&["p.mpqpbin"])).unwrap();
    assert!(!sa_def.strict_radius_cut);
    assert_eq!(sa_def.lip_rows, None);

    let sa_lip = parse_solve_args(&s(&[
        "p.mpqpbin",
        "--strict-radius-cut",
        "--sink",
        "lipschitz",
        "--lip-rows",
        "0,2",
    ]))
    .unwrap();
    assert!(sa_lip.strict_radius_cut);
    assert_eq!(sa_lip.sink, SinkKind::Lipschitz);
    assert_eq!(sa_lip.lip_rows, Some(vec![0, 2]));

    let ba_lip = parse_bench_args(&s(&[
        "--files",
        "p.mpqpbin",
        "--strict-radius-cut",
        "--sink",
        "lipschitz",
        "--lip-rows",
        "1",
    ]))
    .unwrap();
    assert!(ba_lip.strict_radius_cut);
    assert_eq!(ba_lip.sink, SinkKind::Lipschitz);
    assert_eq!(ba_lip.lip_rows, Some(vec![1]));

    // `--lip-rows` MUST be rejected for non-lipschitz sinks, duplicates, and malformed lists.
    for bad_solve in [
        &["p.mpqpbin", "--lip-rows", "0"][..],
        &["p.mpqpbin", "--sink", "full", "--lip-rows", "0"][..],
        &["p.mpqpbin", "--sink", "count", "--lip-rows", "0"][..],
        &["p.mpqpbin", "--sink", "boundary", "--lip-rows", "0"][..],
        &["p.mpqpbin", "--sink", "lipschitz", "--lip-rows", ""][..],
        &["p.mpqpbin", "--sink", "lipschitz", "--lip-rows", "0,,1"][..],
        &["p.mpqpbin", "--sink", "lipschitz", "--lip-rows", "0,0"][..],
        &["p.mpqpbin", "--sink", "lipschitz", "--lip-rows", "1,0,1"][..],
        &["p.mpqpbin", "--sink", "lipschitz", "--lip-rows", "-1"][..],
        &["p.mpqpbin", "--sink", "lipschitz", "--lip-rows", "abc"][..],
    ] {
        assert!(
            parse_solve_args(&s(bad_solve)).is_err(),
            "parse_solve_args must reject {bad_solve:?}"
        );
    }
    let err_dup = parse_solve_args(&s(&[
        "p.mpqpbin",
        "--sink",
        "lipschitz",
        "--lip-rows",
        "0,0",
    ]))
    .expect_err("duplicate --lip-rows must be rejected");
    assert!(
        err_dup.contains("duplicate index 0"),
        "unexpected duplicate error: {err_dup}"
    );
    for bad_bench in [
        &["--files", "p.mpqpbin", "--lip-rows", "0"][..],
        &["--files", "p.mpqpbin", "--sink", "count", "--lip-rows", "0"][..],
        &[
            "--files",
            "p.mpqpbin",
            "--sink",
            "boundary",
            "--lip-rows",
            "0",
        ][..],
        &[
            "--files",
            "p.mpqpbin",
            "--sink",
            "lipschitz",
            "--lip-rows",
            "0,0",
        ][..],
    ] {
        assert!(
            parse_bench_args(&s(bad_bench)).is_err(),
            "parse_bench_args must reject {bad_bench:?}"
        );
    }

    // 2) `n_ambig_kept` / `n_ambig_thin` + empty vs populated witness formatting in JSONL helpers.
    let mut diag = SolveDiagnostics {
        n_ambiguous_radius_kept: 3,
        n_ambiguous_radius_thin: 2,
        ..SolveDiagnostics::default()
    };
    let line_empty_lip = format_sink_jsonl(
        "empty_lip",
        &SolveStatus::Solved,
        0,
        &diag,
        &PhaseStats::default(),
        0.02,
        0.005,
        &SinkSummary::Lipschitz {
            max_spectral_norm: 0.0,
            max_frobenius_norm: 0.0,
            max_l1_norm: 0.0,
            max_linf_norm: 0.0,
            worst_region_idx: None,
            worst_cheb_center: Vec::new(),
            worst_active_set: Vec::new(),
        },
    );
    for needle in [
        "\"n_ambig_kept\":3",
        "\"n_ambig_thin\":2",
        "\"max_l1_norm\":0.0",
        "\"max_linf_norm\":0.0",
        "\"worst_region_idx\":null",
        "\"worst_cheb_center\":null",
        "\"worst_active_set\":null",
    ] {
        assert!(
            line_empty_lip.contains(needle),
            "empty lipschitz JSONL missing {needle}: {line_empty_lip}"
        );
    }
    let line_pop_lip = format_sink_jsonl(
        "pop_lip",
        &SolveStatus::Solved,
        4,
        &diag,
        &PhaseStats::default(),
        0.02,
        0.005,
        &SinkSummary::Lipschitz {
            max_spectral_norm: 3.0,
            max_frobenius_norm: 3.25,
            max_l1_norm: 3.0,
            max_linf_norm: 3.5,
            worst_region_idx: Some(2),
            worst_cheb_center: vec![-0.25, 0.5],
            worst_active_set: vec![0, 3],
        },
    );
    for needle in [
        "\"n_ambig_kept\":3",
        "\"n_ambig_thin\":2",
        "\"max_l1_norm\":3.000000",
        "\"max_linf_norm\":3.500000",
        "\"worst_region_idx\":2",
        "\"worst_cheb_center\":[-0.250000,0.500000]",
        "\"worst_active_set\":[0,3]",
    ] {
        assert!(
            line_pop_lip.contains(needle),
            "populated lipschitz JSONL missing {needle}: {line_pop_lip}"
        );
    }

    let sum_no_wit = format_solve_summary_sink(
        "empty_lip",
        &SolveStatus::Solved,
        0,
        &diag,
        0.02,
        0.005,
        1,
        &SinkSummary::Lipschitz {
            max_spectral_norm: 0.0,
            max_frobenius_norm: 0.0,
            max_l1_norm: 0.0,
            max_linf_norm: 0.0,
            worst_region_idx: None,
            worst_cheb_center: Vec::new(),
            worst_active_set: Vec::new(),
        },
    );
    assert!(
        sum_no_wit.contains("worst_cheb_center=none worst_active_set=none"),
        "expected none for empty witness summary: {sum_no_wit}"
    );
    let sum_uncon_wit = format_solve_summary_sink(
        "uncon_lip",
        &SolveStatus::Solved,
        3,
        &diag,
        0.02,
        0.005,
        1,
        &SinkSummary::Lipschitz {
            max_spectral_norm: 1.0,
            max_frobenius_norm: 1.0,
            max_l1_norm: 1.0,
            max_linf_norm: 1.0,
            worst_region_idx: Some(0),
            worst_cheb_center: vec![0.0],
            worst_active_set: Vec::new(),
        },
    );
    assert!(
        sum_uncon_wit.contains("worst_cheb_center=[0.0] worst_active_set=[]"),
        "expected [] for unconstrained witness summary: {sum_uncon_wit}"
    );

    // 3) End-to-end synthetic problems:
    //    (a) 2-output problem with distinct row slopes (`row 0` slope = 0.5, `row 1` slope = 3.0)
    //        verifying `--lip-rows 0` reduces `max_spectral_norm` from 3.0 to 0.5, unconstrained
    //        worst region serializes `"worst_active_set":[]`, out-of-bounds `--lip-rows` errors in
    //        `solve`, and heterogeneous multi-file `bench` records `InvalidInput` without aborting
    //        subsequent valid files.
    //    (b) Parametric-RHS inequality problem where active inequality row 0 yields a strictly
    //        larger slope (`5.0` vs unconstrained `1.0`), guaranteeing a non-empty JSON integer
    //        array `[0]` for `worst_active_set` and non-empty float array for `worst_cheb_center`.
    let raw_1var = MpqpRaw {
        n: 1,
        m: 2,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 1,
        h: vec![1.0],
        f: vec![0.0],
        f_th: vec![-1.0],
        a: vec![1.0, -1.0],
        b: vec![0.5, 0.5],
        b_th: vec![0.0, 0.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let raw_two_slopes = MpqpRaw {
        n: 2,
        m: 4,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 1,
        h: vec![1.0, 0.0, 0.0, 1.0],
        f: vec![0.0, 0.0],
        f_th: vec![-0.5, 0.0, 0.0, -3.0],
        a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b: vec![0.3, 0.3, 1.5, 1.5],
        b_th: vec![0.0; 8],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let raw_ineq_active = MpqpRaw {
        n: 2,
        m: 4,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 1,
        h: vec![1.0, 0.0, 0.0, 1.0],
        f: vec![0.0, 0.0],
        f_th: vec![-1.0, -0.25],
        a: vec![
            1.0,
            0.0, // row 0: z0 <= 0.1 + 5.0 * theta -> active on theta < -0.025 (slope 5.0!)
            -1.0, 0.0, 0.0, 1.0, 0.0, -1.0,
        ],
        b: vec![0.1, 5.0, 0.5, 0.5],
        b_th: vec![5.0, 0.0, 0.0, 0.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };

    // Check `format_jsonl` includes `n_ambig_kept` / `n_ambig_thin`.
    let (mut sol_dbg, pstats_dbg, prep_dbg) =
        solve_with_settings_prof(&raw_two_slopes, &SolveSettings::default());
    diag.n_ambiguous_radius_kept = 4;
    diag.n_ambiguous_radius_thin = 1;
    sol_dbg.diagnostics.n_ambiguous_radius_kept = diag.n_ambiguous_radius_kept;
    sol_dbg.diagnostics.n_ambiguous_radius_thin = diag.n_ambiguous_radius_thin;
    let full_line = format_jsonl("dbg", &sol_dbg, &pstats_dbg, 0.05, prep_dbg, None);
    assert!(
        full_line.contains("\"n_ambig_kept\":4,\"n_ambig_thin\":1"),
        "format_jsonl missing n_ambig counters: {full_line}"
    );

    let pid = std::process::id();
    let tmp_dir = env::temp_dir().join(format!("empqp_cli_v101_lip_{pid}"));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();
    let p_1var = tmp_dir.join("one_var.mpqpbin");
    let p_two = tmp_dir.join("two_slopes.mpqpbin");
    let p_ineq = tmp_dir.join("ineq_active.mpqpbin");
    let p_missing = tmp_dir.join("missing.mpqpbin");
    let out_jsonl = tmp_dir.join("out.jsonl");
    save_synthetic_mpqpbin(&raw_1var, &p_1var);
    save_synthetic_mpqpbin(&raw_two_slopes, &p_two);
    save_synthetic_mpqpbin(&raw_ineq_active, &p_ineq);

    let p_1var_s = p_1var.to_str().unwrap();
    let p_two_s = p_two.to_str().unwrap();
    let p_ineq_s = p_ineq.to_str().unwrap();
    let out_s = out_jsonl.to_str().unwrap();

    // `--strict-radius-cut` works end-to-end on clean synthetic problem.
    assert_eq!(
        cmd_solve(&s(&[p_two_s, "--strict-radius-cut"])).unwrap(),
        ExitCode::SUCCESS
    );

    // Out-of-bounds `--lip-rows` fails immediately in `solve`.
    let err_oob_solve = cmd_solve(&s(&[p_two_s, "--sink", "lipschitz", "--lip-rows", "0,5"]))
        .expect_err("out-of-bounds --lip-rows must fail in cmd_solve");
    assert!(
        err_oob_solve.contains("out-of-bounds"),
        "unexpected OOB error: {err_oob_solve}"
    );

    // Heterogeneous multi-file `bench`: `p_1var` (n=1, OOB for `--lip-rows 1`) emits an
    // `InvalidInput` JSONL row and does NOT abort `p_two` (n=2, valid for `--lip-rows 1`).
    let hetero_files = format!("{p_1var_s},{p_two_s}");
    let rc_hetero = cmd_bench(&s(&[
        "--files",
        &hetero_files,
        "--sink",
        "lipschitz",
        "--lip-rows",
        "1",
        "--output",
        out_s,
    ]))
    .unwrap();
    assert_eq!(rc_hetero, ExitCode::from(1));
    let hetero_lines: Vec<String> = fs::read_to_string(&out_jsonl)
        .unwrap()
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(
        hetero_lines.len(),
        2,
        "heterogeneous bench must emit rows for all files: {hetero_lines:?}"
    );
    assert!(
        hetero_lines[0].contains("\"id\":\"one_var\"")
            && hetero_lines[0].contains("\"status\":\"InvalidInput\"")
            && hetero_lines[0].contains("\"sink\":\"lipschitz\"")
            && hetero_lines[0].contains("\"n_ambig_kept\":0,\"n_ambig_thin\":0"),
        "unexpected OOB bench row: {}",
        hetero_lines[0]
    );
    assert!(
        hetero_lines[1].contains("\"id\":\"two_slopes\"")
            && hetero_lines[1].contains("\"status\":\"Solved\"")
            && hetero_lines[1].contains("\"max_spectral_norm\":3.000000")
            && hetero_lines[1].contains("\"worst_active_set\":[]"),
        "subsequent valid bench row failed: {}",
        hetero_lines[1]
    );

    // Compare full Lipschitz vs `--lip-rows 0` via `cmd_bench --output`.
    assert_eq!(
        cmd_bench(&s(&[
            "--files",
            p_two_s,
            "--sink",
            "lipschitz",
            "--output",
            out_s,
        ]))
        .unwrap(),
        ExitCode::SUCCESS
    );
    let lip_full = fs::read_to_string(&out_jsonl).unwrap();
    assert!(
        lip_full.contains("\"max_spectral_norm\":3.000000")
            && lip_full.contains("\"max_l1_norm\":3.000000")
            && lip_full.contains("\"max_linf_norm\":3.000000")
            && lip_full.contains("\"worst_cheb_center\":[")
            && lip_full.contains("\"worst_active_set\":[]")
            && lip_full.contains("\"n_ambig_kept\":0,\"n_ambig_thin\":0"),
        "unexpected full lipschitz JSONL: {lip_full}"
    );

    assert_eq!(
        cmd_bench(&s(&[
            "--files",
            p_two_s,
            "--sink",
            "lipschitz",
            "--lip-rows",
            "0",
            "--output",
            out_s,
        ]))
        .unwrap(),
        ExitCode::SUCCESS
    );
    let lip_row0 = fs::read_to_string(&out_jsonl).unwrap();
    assert!(
        lip_row0.contains("\"max_spectral_norm\":0.500000")
            && lip_row0.contains("\"max_frobenius_norm\":0.500000")
            && lip_row0.contains("\"max_l1_norm\":0.500000")
            && lip_row0.contains("\"max_linf_norm\":0.500000")
            && lip_row0.contains("\"worst_cheb_center\":[")
            && lip_row0.contains("\"worst_active_set\":[]"),
        "unexpected row-0 lipschitz JSONL: {lip_row0}"
    );

    // Active-inequality problem -> non-empty `worst_active_set` integer array `[0]` with slope `5.0`!
    assert_eq!(
        cmd_bench(&s(&[
            "--files",
            p_ineq_s,
            "--sink",
            "lipschitz",
            "--lip-rows",
            "0",
            "--strict-radius-cut",
            "--output",
            out_s,
        ]))
        .unwrap(),
        ExitCode::SUCCESS
    );
    let lip_ineq = fs::read_to_string(&out_jsonl).unwrap();
    assert!(
        lip_ineq.contains("\"max_spectral_norm\":5.000000")
            && lip_ineq.contains("\"max_l1_norm\":5.000000")
            && lip_ineq.contains("\"max_linf_norm\":5.000000")
            && lip_ineq.contains("\"worst_active_set\":[0]")
            && lip_ineq.contains("\"worst_cheb_center\":[-0.512500]")
            && lip_ineq.contains("\"n_ambig_kept\":0,\"n_ambig_thin\":0"),
        "unexpected ineq-active lipschitz JSONL: {lip_ineq}"
    );

    // `LoadError` fallback JSONL row includes `n_ambig_kept` / `n_ambig_thin`.
    let rc_miss = cmd_bench(&s(&[
        "--files",
        p_missing.to_str().unwrap(),
        "--output",
        out_s,
    ]))
    .unwrap();
    assert_eq!(rc_miss, ExitCode::from(1));
    let load_err_line = fs::read_to_string(&out_jsonl).unwrap();
    assert!(
        load_err_line.contains("\"status\":\"LoadError\"")
            && load_err_line.contains("\"n_ambig_kept\":0,\"n_ambig_thin\":0"),
        "LoadError JSONL missing n_ambig counters: {load_err_line}"
    );

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_codegen_c_v101_fast_bst_flags_errors_and_e2e() {
    let s = |vals: &[&str]| -> Vec<String> { vals.iter().map(|v| (*v).to_string()).collect() };

    // 1) Index mode, boundary policy, and clip-bound helper parsing (aliases & rejections).
    for (tok, exp) in [
        ("fast-bst", CodegenIndexMode::FastBst),
        ("fast_bst", CodegenIndexMode::FastBst),
        ("fastbst", CodegenIndexMode::FastBst),
        ("fast", CodegenIndexMode::FastBst),
        ("FAST-BST", CodegenIndexMode::FastBst),
        ("tondel", CodegenIndexMode::TondelOhdd),
        ("tondel-ohdd", CodegenIndexMode::TondelOhdd),
        ("tondel_ohdd", CodegenIndexMode::TondelOhdd),
        ("ohdd", CodegenIndexMode::TondelOhdd),
        ("bvh", CodegenIndexMode::Bvh),
    ] {
        assert_eq!(parse_codegen_index_mode(tok, "--index").unwrap(), exp);
    }
    assert!(parse_codegen_index_mode("kdop", "--index").is_err());

    for (tok, exp) in [
        ("auto", CodegenBoundaryPolicy::Auto),
        ("strict", CodegenBoundaryPolicy::Strict),
        ("extrapolate", CodegenBoundaryPolicy::Extrapolate),
        ("clamp", CodegenBoundaryPolicy::ClampDomain),
        ("clamp-domain", CodegenBoundaryPolicy::ClampDomain),
        ("clamp_domain", CodegenBoundaryPolicy::ClampDomain),
        ("CLAMP", CodegenBoundaryPolicy::ClampDomain),
    ] {
        assert_eq!(
            parse_codegen_boundary_policy(tok, "--boundary").unwrap(),
            exp
        );
    }
    assert!(parse_codegen_boundary_policy("project", "--boundary").is_err());

    assert_eq!(
        parse_clip_bounds("-inf, -1.5, -Infinity", "--clip-min").unwrap(),
        vec![f64::NEG_INFINITY, -1.5, f64::NEG_INFINITY]
    );
    assert_eq!(
        parse_clip_bounds("inf, 2.5, Infinity", "--clip-max").unwrap(),
        vec![f64::INFINITY, 2.5, f64::INFINITY]
    );
    for bad_clip in ["", "0,,1", "NaN", "1.0,nan", "abc"] {
        assert!(
            parse_clip_bounds(bad_clip, "--clip-min").is_err(),
            "parse_clip_bounds must reject '{bad_clip}'"
        );
    }

    // 2) Full flag parsing in `parse_codegen_c_args` + parse-time rejections.
    let parsed_all = parse_codegen_c_args(&s(&[
        "sol.empqpsol",
        "--out-dir",
        "out_fb",
        "--prefix",
        "fb_ctrl",
        "--scalar",
        "f64",
        "--storage-scalar",
        "f32",
        "--index",
        "fast",
        "--boundary",
        "clamp-domain",
        "--u-indices",
        "0",
        "--clip-min",
        "-inf",
        "--clip-max",
        "0.5",
        "--clip-prune",
        "--law-dedup-tol",
        "1e-8",
        "--inline-limit",
        "0",
        "--fast-bst-max-nodes",
        "4096",
        "--single-header",
        "--verify-cc",
    ]))
    .unwrap();
    assert_eq!(parsed_all.index_mode, CodegenIndexMode::FastBst);
    assert_eq!(parsed_all.scalar, ScalarType::F64);
    assert_eq!(parsed_all.storage_scalar, Some(ScalarType::F32));
    assert_eq!(
        parsed_all.boundary_policy,
        CodegenBoundaryPolicy::ClampDomain
    );
    assert_eq!(parsed_all.u_indices, Some(vec![0]));
    assert_eq!(parsed_all.clip_min, Some(vec![f64::NEG_INFINITY]));
    assert_eq!(parsed_all.clip_max, Some(vec![0.5]));
    assert!(parsed_all.clip_prune);
    assert!((parsed_all.law_dedup_tol - 1e-8).abs() <= 1e-18);
    assert_eq!(parsed_all.inline_limit, 0);
    assert_eq!(parsed_all.fast_bst_max_nodes, 4096);
    assert!(parsed_all.single_header);
    assert!(parsed_all.verify_cc);

    for bad_cg in [
        &["sol.empsol", "--out-dir", "o", "--storage-scalar", "f16"][..],
        &["sol.empsol", "--out-dir", "o", "--boundary", "bogus"][..],
        &["sol.empsol", "--out-dir", "o", "--u-indices", "0,0"][..],
        &["sol.empsol", "--out-dir", "o", "--clip-min", "NaN"][..],
        &["sol.empsol", "--out-dir", "o", "--clip-max", "nan"][..],
        &["sol.empsol", "--out-dir", "o", "--law-dedup-tol", "-1e-6"][..],
        &["sol.empsol", "--out-dir", "o", "--law-dedup-tol", "inf"][..],
        &["sol.empsol", "--out-dir", "o", "--law-dedup-tol", "NaN"][..],
        &["sol.empsol", "--out-dir", "o", "--inline-limit", "-1"][..],
        &["sol.empsol", "--out-dir", "o", "--fast-bst-max-nodes", "0"][..],
        // Explicit `--ohdd-dual 0` rejected for non-tondel modes:
        &["sol.empsol", "--out-dir", "o", "--ohdd-dual", "0"][..],
        &[
            "sol.empsol",
            "--out-dir",
            "o",
            "--index",
            "bvh",
            "--ohdd-dual",
            "0",
        ][..],
        // Explicit FastBst-only flags rejected for `bvh` and `tondel`:
        &[
            "sol.empsol",
            "--out-dir",
            "o",
            "--index",
            "bvh",
            "--law-dedup-tol",
            "1e-8",
        ][..],
        &[
            "sol.empsol",
            "--out-dir",
            "o",
            "--index",
            "bvh",
            "--inline-limit",
            "0",
        ][..],
        &[
            "sol.empsol",
            "--out-dir",
            "o",
            "--index",
            "tondel",
            "--fast-bst-max-nodes",
            "1024",
        ][..],
    ] {
        assert!(
            parse_codegen_c_args(&s(bad_cg)).is_err(),
            "parse_codegen_c_args must reject {bad_cg:?}"
        );
    }

    // `--law-dedup-tol -0.0` normalizes cleanly to `+0.0`, and `--index tondel --ohdd-dual 0` is valid.
    let parsed_neg0 = parse_codegen_c_args(&s(&[
        "sol.empsol",
        "--out-dir",
        "o",
        "--law-dedup-tol",
        "-0.0",
    ]))
    .unwrap();
    assert_eq!(parsed_neg0.law_dedup_tol.to_bits(), 0.0f64.to_bits());
    let parsed_ohdd0 = parse_codegen_c_args(&s(&[
        "sol.empsol",
        "--out-dir",
        "o",
        "--index",
        "tondel",
        "--ohdd-dual",
        "0",
    ]))
    .unwrap();
    assert_eq!(parsed_ohdd0.index_mode, CodegenIndexMode::TondelOhdd);
    assert_eq!(parsed_ohdd0.ohdd_dual, 0);

    // 3) End-to-end synthetic 1D saturating problem (`z* = clamp(theta, -0.5, 0.5)`, 3 regions):
    //    linear interior law extrapolates identically across both saturated outer regions!
    let raw_1d = MpqpRaw {
        n: 1,
        m: 2,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 1,
        h: vec![1.0],
        f: vec![0.0],
        f_th: vec![-1.0],
        a: vec![1.0, -1.0],
        b: vec![0.5, 0.5],
        b_th: vec![0.0, 0.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let (sol_1d, _, _) = solve_with_settings_prof(&raw_1d, &SolveSettings::default());
    assert_eq!(sol_1d.status, SolveStatus::Solved);
    assert_eq!(sol_1d.n_regions, 3);

    let pid = std::process::id();
    let tmp_dir = env::temp_dir().join(format!("empqp_cli_v101_codegen_{pid}"));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();
    let sol_path = tmp_dir.join("sat1d.empqpsol");
    sol_1d.save_empqpsol(&sol_path).unwrap();
    let sol_s = sol_path.to_str().unwrap();
    let out_dir = tmp_dir.join("gen");
    let out_s = out_dir.to_str().unwrap();

    // Invalid cross-flag combinations passed through from `empqp-codegen-c`:
    let err_strict = cmd_codegen_c(&s(&[
        sol_s,
        "--out-dir",
        out_s,
        "--index",
        "fast-bst",
        "--boundary",
        "strict",
    ]))
    .expect_err("fast-bst + strict must fail");
    assert!(
        err_strict.contains("FastBst") && err_strict.contains("Strict"),
        "unexpected fast-bst+strict error: {err_strict}"
    );

    let err_store = cmd_codegen_c(&s(&[
        sol_s,
        "--out-dir",
        out_s,
        "--scalar",
        "f32",
        "--storage-scalar",
        "f64",
    ]))
    .expect_err("scalar f32 + storage-scalar f64 must fail");
    assert!(
        err_store.contains("storage_scalar"),
        "unexpected storage_scalar error: {err_store}"
    );

    assert!(
        cmd_codegen_c(&s(&[sol_s, "--out-dir", out_s, "--clip-prune"])).is_err(),
        "--clip-prune without finite clip bounds must fail"
    );
    assert!(
        cmd_codegen_c(&s(&[
            sol_s,
            "--out-dir",
            out_s,
            "--index",
            "bvh",
            "--clip-min",
            "-0.5",
            "--clip-max",
            "0.5",
            "--clip-prune",
        ]))
        .is_err(),
        "--clip-prune with --index bvh must fail"
    );
    assert!(
        cmd_codegen_c(&s(&[sol_s, "--out-dir", out_s, "--clip-min", "inf"])).is_err(),
        "--clip-min inf must fail validation"
    );
    assert!(
        cmd_codegen_c(&s(&[sol_s, "--out-dir", out_s, "--clip-max", "-inf"])).is_err(),
        "--clip-max -inf must fail validation"
    );

    // End-to-end FastBst variants:
    // (a) Default FastBst (extrapolate, inlined)
    assert_eq!(
        cmd_codegen_c(&s(&[sol_s, "--out-dir", out_s, "--prefix", "fb_def"])).unwrap(),
        ExitCode::SUCCESS
    );
    let h_def = fs::read_to_string(out_dir.join("fb_def.h")).unwrap();
    assert!(h_def.contains("Index: FastBst (Inline Branch DAG, Boundary: Extrapolate)"));

    // (b) FastBst with `--boundary clamp --storage-scalar f32 --inline-limit 0` (table loop)
    assert_eq!(
        cmd_codegen_c(&s(&[
            sol_s,
            "--out-dir",
            out_s,
            "--prefix",
            "fb_clamp_tbl",
            "--boundary",
            "clamp",
            "--storage-scalar",
            "f32",
            "--inline-limit",
            "0",
        ]))
        .unwrap(),
        ExitCode::SUCCESS
    );
    let h_tbl = fs::read_to_string(out_dir.join("fb_clamp_tbl.h")).unwrap();
    assert!(
        h_tbl.contains("Store: float")
            && h_tbl.contains("Index: FastBst (Compact Table DAG, Boundary: ClampDomain)"),
        "unexpected clamp table header: {h_tbl}"
    );

    // (c) FastBst with `--clip-min -0.5 --clip-max 0.5 --clip-prune --single-header`
    assert_eq!(
        cmd_codegen_c(&s(&[
            sol_s,
            "--out-dir",
            out_s,
            "--prefix",
            "fb_pruned_sh",
            "--clip-min",
            "-0.5",
            "--clip-max",
            "0.5",
            "--clip-prune",
            "--single-header",
        ]))
        .unwrap(),
        ExitCode::SUCCESS
    );
    let h_sh = fs::read_to_string(out_dir.join("fb_pruned_sh.h")).unwrap();
    let c_sh = fs::read_to_string(out_dir.join("fb_pruned_sh.c")).unwrap();
    assert!(
        h_sh.contains("#ifdef FB_PRUNED_SH_IMPLEMENTATION")
            && h_sh.contains("Unique Laws: 1")
            && h_sh.contains("Pruned Sat: 2"),
        "unexpected single-header pruned .h"
    );
    assert!(
        c_sh.contains("#define FB_PRUNED_SH_IMPLEMENTATION")
            && c_sh.contains("#include \"fb_pruned_sh.h\""),
        "unexpected single-header wrapper .c: {c_sh}"
    );

    // Verify `format_codegen_c_jsonl` on pruned single-header mixed-storage FastBst!
    let opts_sh = CodegenOptions::default()
        .with_prefix("fb_pruned_sh")
        .with_scalar(ScalarType::F64)
        .with_storage_scalar(ScalarType::F32)
        .with_boundary_policy(CodegenBoundaryPolicy::ClampDomain)
        .with_output_clip(vec![f64::NEG_INFINITY], vec![0.5])
        .with_clip_prune_saturated(true)
        .with_single_header(true);
    let gen_sh = generate_c99(&sol_1d, &opts_sh).unwrap();
    let line_sh = format_codegen_c_jsonl(
        "sat1d",
        &opts_sh,
        &out_dir.join("fb_pruned_sh.h"),
        &out_dir.join("fb_pruned_sh.c"),
        &gen_sh.wcet,
        0.002,
    );
    let obj_sh = parse_flat_jsonl_object(&line_sh)
        .unwrap_or_else(|e| panic!("invalid codegen-c JSONL: {e}\n{line_sh}"));
    assert_eq!(
        obj_sh.get("index_mode"),
        Some(&FlatJsonVal::Str("fast-bst".to_string()))
    );
    assert_eq!(
        obj_sh.get("boundary_policy"),
        Some(&FlatJsonVal::Str("clamp".to_string()))
    );
    assert_eq!(
        obj_sh.get("storage_scalar"),
        Some(&FlatJsonVal::Str("f32".to_string()))
    );
    assert_eq!(obj_sh.get("single_header"), Some(&FlatJsonVal::Bool(true)));
    assert_eq!(
        obj_sh.get("fast_bst_n_unique_laws"),
        Some(&FlatJsonVal::Num("2".to_string()))
    );
    assert_eq!(
        obj_sh.get("fast_bst_is_inlined"),
        Some(&FlatJsonVal::Bool(true))
    );
    assert_eq!(
        obj_sh.get("fast_bst_pruned_saturated"),
        Some(&FlatJsonVal::Num("1".to_string()))
    );

    // (d) Live `--verify-cc` check: honors `env::var("CC")` first (matching `verify_generated_c99`),
    //     falling back to `gcc`/`clang` on PATH.
    if let Some(_cc) = detect_test_cc() {
        for (pfx, extra) in [
            ("vcc_fb_def", vec!["--boundary", "extrapolate"]),
            (
                "vcc_fb_mix_inline_sh",
                vec![
                    "--scalar",
                    "f64",
                    "--storage-scalar",
                    "f32",
                    "--single-header",
                ],
            ),
            (
                "vcc_fb_mix_tbl_sh",
                vec![
                    "--scalar",
                    "f64",
                    "--storage-scalar",
                    "f32",
                    "--boundary",
                    "clamp",
                    "--inline-limit",
                    "0",
                    "--single-header",
                ],
            ),
            (
                "vcc_fb_sh",
                vec![
                    "--clip-min",
                    "-0.5",
                    "--clip-max",
                    "0.5",
                    "--clip-prune",
                    "--single-header",
                ],
            ),
            ("vcc_fb_f32", vec!["--scalar", "f32", "--single-header"]),
        ] {
            let mut argv = s(&[sol_s, "--out-dir", out_s, "--prefix", pfx, "--verify-cc"]);
            argv.extend(extra.into_iter().map(str::to_string));
            let rc = cmd_codegen_c(&argv)
                .unwrap_or_else(|e| panic!("cmd_codegen_c --verify-cc failed for {pfx}: {e}"));
            assert_eq!(rc, ExitCode::SUCCESS);
        }
    }

    let _ = fs::remove_dir_all(&tmp_dir);
}

fn detect_test_cc() -> Option<String> {
    let mut candidates: Vec<String> = Vec::new();
    if let Ok(cc_env) = env::var("CC") {
        let t = cc_env.trim();
        if !t.is_empty() {
            candidates.push(t.to_string());
        }
    }
    for name in ["gcc", "clang"] {
        if !candidates.iter().any(|c| c == name) {
            candidates.push(name.to_string());
        }
    }
    candidates.into_iter().find(|cc| {
        std::process::Command::new(cc)
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
    })
}

#[test]
fn test_cli_round1_infeasible_verify_equals_flags_and_hybrid_max_kkt() {
    let s = |vals: &[&str]| -> Vec<String> { vals.iter().map(|v| (*v).to_string()).collect() };

    // 1) `normalize_cli_args` and `--flag=value` syntax across all subcommands.
    assert_eq!(
        normalize_cli_args(&s(&[
            "pos=file.mpqpbin",
            "--radius=1e-6",
            "--clip-min=-1",
            "--out=dir/a=b.empqpsol",
            "--=untouched",
            "--",
            "--after=sep",
        ])),
        s(&[
            "pos=file.mpqpbin",
            "--radius",
            "1e-6",
            "--clip-min",
            "-1",
            "--out",
            "dir/a=b.empqpsol",
            "--=untouched",
            "--",
            "--after=sep",
        ])
    );

    let sa = parse_solve_args(&s(&[
        "prob.mpqpbin",
        "--radius=1e-6",
        "--timeout=15",
        "--threads=2",
        "--max-regions=100",
        "--out=foo.empqpsol",
    ]))
    .unwrap();
    assert!((sa.radius - 1e-6).abs() <= 1e-18);
    assert_eq!(sa.timeout, Some(15.0));
    assert_eq!(sa.threads, 2);
    assert_eq!(sa.max_regions, Some(100));
    assert_eq!(sa.out_path, Some(PathBuf::from("foo.empqpsol")));

    let ba = parse_bench_args(&s(&[
        "--files=a.mpqpbin,b.mpqpbin",
        "--radius=1e-6",
        "--sink=lipschitz",
        "--lip-rows=0",
        "--output=bench.jsonl",
    ]))
    .unwrap();
    assert_eq!(ba.files.len(), 2);
    assert!((ba.radius - 1e-6).abs() <= 1e-18);
    assert_eq!(ba.sink, SinkKind::Lipschitz);
    assert_eq!(ba.lip_rows, Some(vec![0]));
    assert_eq!(ba.out_path, Some(PathBuf::from("bench.jsonl")));

    let va = parse_verify_args(&s(&[
        "prob.mpqpbin",
        "sol.empqpsol",
        "--timeout=10",
        "--threads=2",
    ]))
    .unwrap();
    assert_eq!(va.timeout, Some(10.0));
    assert_eq!(va.threads, 2);

    let cg = parse_codegen_c_args(&s(&[
        "sol.empsol",
        "--out-dir=out_c",
        "--prefix=ctrl",
        "--scalar=f64",
        "--storage-scalar=f32",
        "--index=fast-bst",
        "--boundary=clamp",
        "--clip-min=-1",
        "--clip-max=1",
        "--law-dedup-tol=1e-8",
        "--inline-limit=0",
        "--fast-bst-max-nodes=2048",
    ]))
    .unwrap();
    assert_eq!(cg.out_dir, PathBuf::from("out_c"));
    assert_eq!(cg.prefix, "ctrl");
    assert_eq!(cg.storage_scalar, Some(ScalarType::F32));
    assert_eq!(cg.boundary_policy, CodegenBoundaryPolicy::ClampDomain);
    assert_eq!(cg.clip_min, Some(vec![-1.0]));
    assert_eq!(cg.clip_max, Some(vec![1.0]));
    assert_eq!(cg.inline_limit, 0);
    assert_eq!(cg.fast_bst_max_nodes, 2048);

    let ee = parse_eval_exact_args(&s(&[
        "sol.empsol",
        "--prob=p.mpqpbin",
        "--mode=tondel",
        "--queries=64",
        "--threads=2",
        "--certify-wcet=10",
        "--out=e.jsonl",
    ]))
    .unwrap();
    assert_eq!(ee.prob_path, Some(PathBuf::from("p.mpqpbin")));
    assert_eq!(ee.mode, IndexMode::TondelOhdd);
    assert_eq!(ee.queries, Some(64));
    assert_eq!(ee.certify_wcet, Some(10));
    assert_eq!(ee.out_path, Some(PathBuf::from("e.jsonl")));

    let ct = parse_eval_cert_tree_args(&s(&[
        "p.mpqpbin",
        "--max-iters=4",
        "--max-leaves=128",
        "--max-depth=6",
        "--max-mem-mb=8",
        "--queries=32",
        "--out=c.jsonl",
    ]))
    .unwrap();
    assert_eq!(ct.max_iters, 4);
    assert_eq!(ct.max_leaves, 128);
    assert_eq!(ct.max_depth, 6);
    assert_eq!(ct.max_memory_bytes, 8 * 1024 * 1024);
    assert_eq!(ct.queries, Some(32));
    assert_eq!(ct.out_path, Some(PathBuf::from("c.jsonl")));

    let eh = parse_eval_hybrid_args(&s(&[
        "p.mpqpbin",
        "s.empsol",
        "--top-k=4",
        "--ranking=cross-0lp",
        "--queries=64",
        "--fallback=nearest",
        "--precision=fast53",
        "--out=h.jsonl",
    ]))
    .unwrap();
    assert_eq!(eh.top_k, Some(4));
    assert_eq!(eh.ranking, TopKRanking::CrossPolytopeZeroLp);
    assert_eq!(eh.queries, 64);
    assert_eq!(eh.fallback, HybridFallbackMode::NearestRegion);
    assert_eq!(eh.precision, EvalPrecision::Fast53);
    assert_eq!(eh.out_path, Some(PathBuf::from("h.jsonl")));

    let cb = parse_cuda_bench_args(&s(&[
        "s.empsol",
        "--prob=p.mpqpbin",
        "--mode=pareto-slim",
        "--precision=f64",
        "--batch=256",
        "--streams=1",
    ]))
    .unwrap();
    assert_eq!(cb.prob_path, Some(PathBuf::from("p.mpqpbin")));
    assert_eq!(cb.mode, CudaBenchMode::ParetoSlim);
    assert_eq!(cb.precision, CudaPrecision::F64);
    assert_eq!(cb.batch, 256);
    assert_eq!(cb.streams, 1);

    // 2) `solve --verify` and `bench --verify` skip verification on non-`Solved` solutions
    //    (Infeasible and RegionLimitReached) -> exit code 1 (NOT 2), `verify_pass: null`.
    let raw_infeas = MpqpRaw {
        n: 1,
        m: 2,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 1,
        h: vec![1.0],
        f: vec![0.0],
        f_th: vec![-1.0],
        a: vec![1.0, -1.0],
        b: vec![-1.0, -1.0], // z <= -1 AND z >= 1 -> globally infeasible!
        b_th: vec![0.0, 0.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let raw_2d = MpqpRaw {
        n: 2,
        m: 4,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 1,
        h: vec![2.0, 0.2, 0.2, 1.8],
        f: vec![0.0, 0.0],
        f_th: vec![-1.2, 0.1, -0.1, -1.2],
        a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b: vec![0.4, 0.4, 0.4, 0.4],
        b_th: vec![0.0; 8],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };

    let pid = std::process::id();
    let tmp_dir = env::temp_dir().join(format!("empqp_cli_round1_fixes_{pid}"));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();
    let infeas_path = tmp_dir.join("infeas.mpqpbin");
    let feas_path = tmp_dir.join("feas2d.mpqpbin");
    let feas_sol_path = tmp_dir.join("feas2d.empqpsol");
    let bench_jsonl = tmp_dir.join("bench.jsonl");
    let audit_jsonl = tmp_dir.join("audit.jsonl");
    save_synthetic_mpqpbin(&raw_infeas, &infeas_path);
    save_synthetic_mpqpbin(&raw_2d, &feas_path);

    let infeas_s = infeas_path.to_str().unwrap();
    let feas_s = feas_path.to_str().unwrap();
    let feas_sol_s = feas_sol_path.to_str().unwrap();
    let bench_s = bench_jsonl.to_str().unwrap();

    // `solve --verify` on Infeasible -> ExitCode::from(1), NOT ExitCode::from(2).
    assert_eq!(
        cmd_solve(&s(&[infeas_s, "--verify"])).unwrap(),
        ExitCode::from(1)
    );
    // `solve --max-regions=1 --verify` on multi-region feasible -> RegionLimitReached -> ExitCode::from(1).
    assert_eq!(
        cmd_solve(&s(&[feas_s, "--max-regions=1", "--verify"])).unwrap(),
        ExitCode::from(1)
    );
    // `solve` with `--out=...` on feasible -> Solved -> ExitCode::SUCCESS.
    assert_eq!(
        cmd_solve(&s(&[feas_s, "--verify", &format!("--out={feas_sol_s}")])).unwrap(),
        ExitCode::SUCCESS
    );

    // `bench --verify` on `[infeas, feas]` -> ExitCode::from(1) (no bogus verify failure!);
    // infeasible row has `verify_pass: null`, feasible row has `verify_pass: true`.
    let rc_b = cmd_bench(&s(&[
        &format!("--files={infeas_s},{feas_s}"),
        "--verify",
        &format!("--out={bench_s}"),
    ]))
    .unwrap();
    assert_eq!(rc_b, ExitCode::from(1));
    let blines: Vec<String> = fs::read_to_string(&bench_jsonl)
        .unwrap()
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(blines.len(), 2);
    let b0 = parse_flat_jsonl_object(&blines[0]).unwrap();
    let b1 = parse_flat_jsonl_object(&blines[1]).unwrap();
    assert_eq!(
        b0.get("status"),
        Some(&FlatJsonVal::Str("Infeasible".to_string()))
    );
    assert_eq!(b0.get("verify_pass"), Some(&FlatJsonVal::Null));
    assert_eq!(
        b1.get("status"),
        Some(&FlatJsonVal::Str("Solved".to_string()))
    );
    assert_eq!(b1.get("verify_pass"), Some(&FlatJsonVal::Bool(true)));

    // `bench --max-regions=1 --verify` -> RegionLimitReached with `verify_pass: null` & ExitCode::from(1).
    let rc_bcap = cmd_bench(&s(&[
        &format!("--files={feas_s}"),
        "--max-regions=1",
        "--verify",
        &format!("--out={bench_s}"),
    ]))
    .unwrap();
    assert_eq!(rc_bcap, ExitCode::from(1));
    let bcap = parse_flat_jsonl_object(&fs::read_to_string(&bench_jsonl).unwrap()).unwrap();
    assert_eq!(
        bcap.get("status"),
        Some(&FlatJsonVal::Str("RegionLimitReached".to_string()))
    );
    assert_eq!(bcap.get("verify_pass"), Some(&FlatJsonVal::Null));

    // `fair-audit` with `--out=...` works cleanly.
    assert_eq!(
        cmd_fair_audit(&s(&[
            feas_s,
            feas_sol_s,
            &format!("--out={}", audit_jsonl.to_str().unwrap()),
        ]))
        .unwrap(),
        ExitCode::SUCCESS
    );
    assert!(audit_jsonl.is_file());

    // 3) `eval-hybrid` emits `"max_kkt": null` whenever KKT is NOT computed (`--fallback=nearest`,
    //    `--fallback=explicit`, or `--fallback=online` with 100% explicit hits), and numeric
    //    `max_kkt` when online fallback actually runs (`--top-k=1 --fallback=online`).
    for (tag, top_k, fb, expect_null_kkt) in [
        ("nearest", "1", "nearest", true),
        ("explicit", "1", "explicit", true),
        ("online_full_hit", "100", "online", true),
        ("online_fallback", "1", "online", false),
    ] {
        let out_h = tmp_dir.join(format!("hyb_{tag}.jsonl"));
        let rc_h = cmd_eval_hybrid(&s(&[
            feas_s,
            feas_sol_s,
            &format!("--top-k={top_k}"),
            &format!("--fallback={fb}"),
            "--queries=64",
            &format!("--out={}", out_h.to_str().unwrap()),
        ]))
        .unwrap();
        assert_eq!(rc_h, ExitCode::SUCCESS, "eval-hybrid {tag} failed");
        let htxt = fs::read_to_string(&out_h).unwrap();
        let hobj = parse_flat_jsonl_object(&htxt).unwrap();
        if expect_null_kkt {
            assert_eq!(
                hobj.get("max_kkt"),
                Some(&FlatJsonVal::Null),
                "eval-hybrid {tag} must emit max_kkt=null when KKT is not computed: {htxt}"
            );
        } else {
            assert!(
                matches!(hobj.get("max_kkt"), Some(FlatJsonVal::Num(_))),
                "eval-hybrid {tag} expected numeric max_kkt when online fallback ran: {htxt}"
            );
        }
    }

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_cli_round2_nearest_fallback_ranking_aliases_and_fair_audit() {
    let s = |vals: &[&str]| -> Vec<String> { vals.iter().map(|v| (*v).to_string()).collect() };

    // 1) R2-D2: All 7 `--ranking` aliases (CLI + Python canonical names) parse cleanly.
    for (name, expected) in [
        ("cross-exact", TopKRanking::CrossPolytopeExact),
        ("cross-0lp", TopKRanking::CrossPolytopeZeroLp),
        ("cross-zero-lp", TopKRanking::CrossPolytopeZeroLp),
        ("cheb-exact", TopKRanking::ExactChebyshevRadius),
        ("exact-cheb", TopKRanking::ExactChebyshevRadius),
        ("stored", TopKRanking::StoredRadius),
        ("stored-radius", TopKRanking::StoredRadius),
    ] {
        let parsed = parse_eval_hybrid_args(&s(&[
            "p.mpqpbin",
            "s.empqpsol",
            &format!("--ranking={name}"),
        ]))
        .unwrap_or_else(|e| panic!("--ranking={name} must parse cleanly: {e}"));
        assert_eq!(parsed.ranking, expected, "ranking alias '{name}' mismatch");
    }
    assert!(parse_eval_hybrid_args(&s(&["p.mpqpbin", "s.empqpsol", "--ranking=bogus"])).is_err());

    // 2) R2-D1: `eval-hybrid --fallback nearest` MUST NOT invoke online QP solver:
    //    - With `--top-k=0` (and mixed in-domain + OOD queries): `explicit_hits=0`, `nearest_hits=0`,
    //      `warm_starts=0`, `cold_fallbacks=0`, `infeasible=0`, `misses=n_in_domain`, `out_of_domain=n_ood`, `max_kkt=null`.
    //    - With `--top-k=1`: `explicit_hits + nearest_hits == n_in_domain`, `warm_starts=0`,
    //      `cold_fallbacks=0`, `infeasible=0`, `misses=0`, `out_of_domain=n_ood`, `max_kkt=null`.
    let raw_2d = MpqpRaw {
        n: 2,
        m: 4,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 1,
        h: vec![2.0, 0.2, 0.2, 1.8],
        f: vec![0.0, 0.0],
        f_th: vec![-1.2, 0.1, -0.1, -1.2],
        a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b: vec![0.4, 0.4, 0.4, 0.4],
        b_th: vec![0.0; 8],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let (sol_2d, _, _) = solve_with_settings_prof(&raw_2d, &SolveSettings::default());
    assert_eq!(sol_2d.status, SolveStatus::Solved);
    assert!(sol_2d.n_regions >= 4);

    let pid = std::process::id();
    let tmp_dir = env::temp_dir().join(format!("empqp_cli_r2_fixes_{pid}"));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();
    let p2_path = tmp_dir.join("p2.mpqpbin");
    let s2_path = tmp_dir.join("s2.empqpsol");
    let q_path = tmp_dir.join("queries.f64");
    save_synthetic_mpqpbin(&raw_2d, &p2_path);
    sol_2d.save_empqpsol(&s2_path).unwrap();

    // 16 in-domain points in [-0.9, 0.9]^2 + 2 strictly out-of-domain points [5.0, 5.0].
    let mut qb = Vec::new();
    for q in 0..16 {
        let x = -0.9 + 1.8 * ((q % 4) as f64) / 3.0;
        let y = -0.9 + 1.8 * ((q / 4) as f64) / 3.0;
        qb.extend_from_slice(&x.to_le_bytes());
        qb.extend_from_slice(&y.to_le_bytes());
    }
    for _ in 0..2 {
        qb.extend_from_slice(&5.0f64.to_le_bytes());
        qb.extend_from_slice(&5.0f64.to_le_bytes());
    }
    fs::write(&q_path, &qb).unwrap();

    let p2_s = p2_path.to_str().unwrap();
    let s2_s = s2_path.to_str().unwrap();
    let q_s = q_path.to_str().unwrap();

    let get_u = |obj: &std::collections::HashMap<String, FlatJsonVal>, k: &str| -> usize {
        match obj.get(k) {
            Some(FlatJsonVal::Num(v)) => v.parse::<usize>().expect("parse usize"),
            other => panic!("expected numeric {k}, got {other:?}"),
        }
    };

    // Case 2a: `--top-k=0 --fallback=nearest`
    let out_k0 = tmp_dir.join("nearest_k0.jsonl");
    assert_eq!(
        cmd_eval_hybrid(&s(&[
            p2_s,
            s2_s,
            "--top-k=0",
            "--fallback=nearest",
            &format!("--queries-file={q_s}"),
            &format!("--out={}", out_k0.to_str().unwrap()),
        ]))
        .unwrap(),
        ExitCode::SUCCESS
    );
    let txt_k0 = fs::read_to_string(&out_k0).unwrap();
    let obj_k0 = parse_flat_jsonl_object(&txt_k0).unwrap();
    assert_eq!(get_u(&obj_k0, "explicit_hits"), 0);
    assert_eq!(get_u(&obj_k0, "nearest_hits"), 0);
    assert_eq!(get_u(&obj_k0, "warm_starts"), 0);
    assert_eq!(get_u(&obj_k0, "cold_fallbacks"), 0);
    assert_eq!(get_u(&obj_k0, "infeasible"), 0);
    assert_eq!(get_u(&obj_k0, "misses"), 16);
    assert_eq!(get_u(&obj_k0, "out_of_domain"), 2);
    assert_eq!(obj_k0.get("max_kkt"), Some(&FlatJsonVal::Null));

    // Case 2b: `--top-k=1 --fallback=nearest`
    let out_k1 = tmp_dir.join("nearest_k1.jsonl");
    assert_eq!(
        cmd_eval_hybrid(&s(&[
            p2_s,
            s2_s,
            "--top-k=1",
            "--fallback=nearest",
            "--ranking=exact-cheb",
            &format!("--queries-file={q_s}"),
            &format!("--out={}", out_k1.to_str().unwrap()),
        ]))
        .unwrap(),
        ExitCode::SUCCESS
    );
    let txt_k1 = fs::read_to_string(&out_k1).unwrap();
    let obj_k1 = parse_flat_jsonl_object(&txt_k1).unwrap();
    assert_eq!(get_u(&obj_k1, "warm_starts"), 0);
    assert_eq!(get_u(&obj_k1, "cold_fallbacks"), 0);
    assert_eq!(get_u(&obj_k1, "infeasible"), 0);
    assert_eq!(get_u(&obj_k1, "misses"), 0);
    assert_eq!(get_u(&obj_k1, "out_of_domain"), 2);
    assert!(get_u(&obj_k1, "nearest_hits") > 0);
    assert_eq!(
        get_u(&obj_k1, "explicit_hits") + get_u(&obj_k1, "nearest_hits"),
        16,
        "explicit_hits + nearest_hits must cover all 16 in-domain queries: {txt_k1}"
    );
    assert_eq!(obj_k1.get("max_kkt"), Some(&FlatJsonVal::Null));

    // 3) R2-D3: `fair-audit` consistency with FFI/Python & exit codes:
    //    (a) `--no-laws` `emp_sol` rejected even when `ext_sol` IS provided!
    //    (b) Mismatched-dim `ext_sol` / `ext.json` / `emp_sol` rejected with clear error!
    //    (c) `--tier-b` on mpLP safely skips Tier-B (`n_laws_gt_1e6: null`, exit 0 on Pass),
    //        and `AuditStatus::Unknown` / `AuditStatus::Fail` exit with code `1` (not `2`).
    let raw_lp = MpqpRaw {
        n: 2,
        m: 5,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 1,
        h: vec![0.0; 4],
        f: vec![0.0, 0.0],
        f_th: vec![-1.0, 0.0, 0.0, -1.0],
        a: vec![1.0, 1.0, 2.0, 1.0, 1.0, 2.0, -1.0, 0.0, 0.0, -1.0],
        b: vec![2.0, 3.0, 3.0, 0.0, 0.0],
        b_th: vec![0.0; 10],
        thmin: vec![-2.0, -2.0],
        thmax: vec![2.0, 2.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let (sol_lp, _, _) = solve_with_settings_prof(&raw_lp, &SolveSettings::default());
    assert_eq!(sol_lp.status, SolveStatus::Solved);
    let mut nolaw_cfg = SolveSettings::default();
    nolaw_cfg.output.compute_primal_laws = false;
    let (sol_lp_nl, _, _) = solve_with_settings_prof(&raw_lp, &nolaw_cfg);
    assert_eq!(sol_lp_nl.status, SolveStatus::Solved);
    assert!(!sol_lp_nl.has_primal_laws());

    let raw_1d = MpqpRaw {
        n: 1,
        m: 2,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 1,
        h: vec![1.0],
        f: vec![0.0],
        f_th: vec![-1.0],
        a: vec![1.0, -1.0],
        b: vec![0.5, 0.5],
        b_th: vec![0.0, 0.0],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let (sol_1d, _, _) = solve_with_settings_prof(&raw_1d, &SolveSettings::default());

    let lp_p = tmp_dir.join("lp.mpqpbin");
    let lp_s = tmp_dir.join("lp.empqpsol");
    let lp_nl_s = tmp_dir.join("lp_nl.empqpsol");
    let s1_p = tmp_dir.join("s1.empqpsol");
    let bad_json_p = tmp_dir.join("bad_dim.json");
    let fa_out = tmp_dir.join("fa.jsonl");
    save_synthetic_mpqpbin(&raw_lp, &lp_p);
    sol_lp.save_empqpsol(&lp_s).unwrap();
    sol_lp_nl.save_empqpsol(&lp_nl_s).unwrap();
    sol_1d.save_empqpsol(&s1_p).unwrap();
    fs::write(&bad_json_p, r#"{"n": 1, "p": 1, "regions": []}"#).unwrap();

    // (a) `--no-laws` reference solution rejected even when valid external solution is supplied!
    let err_nl = cmd_fair_audit(&s(&[
        lp_p.to_str().unwrap(),
        lp_nl_s.to_str().unwrap(),
        lp_s.to_str().unwrap(),
    ]))
    .expect_err("fair-audit with --no-laws emp_sol must return Err");
    assert!(
        err_nl.contains("primal laws") || err_nl.contains("--no-laws"),
        "unexpected --no-laws error: {err_nl}"
    );

    // (b) Mismatched external `.empqpsol`, mismatched external `.json`, and mismatched `emp_sol` all return Err!
    let err_ext_sol = cmd_fair_audit(&s(&[
        lp_p.to_str().unwrap(),
        lp_s.to_str().unwrap(),
        s1_p.to_str().unwrap(),
    ]))
    .expect_err("dim-mismatched ext_sol must return Err");
    assert!(err_ext_sol.contains("dimension mismatch"));

    let err_ext_json = cmd_fair_audit(&s(&[
        lp_p.to_str().unwrap(),
        lp_s.to_str().unwrap(),
        bad_json_p.to_str().unwrap(),
    ]))
    .expect_err("dim-mismatched ext.json must return Err");
    assert!(err_ext_json.contains("dimension mismatch"));

    let err_emp_dim = cmd_fair_audit(&s(&[lp_p.to_str().unwrap(), s1_p.to_str().unwrap()]))
        .expect_err("dim-mismatched emp_sol must return Err");
    assert!(err_emp_dim.contains("dimension mismatch"));

    // (c) `--tier-b` on mpLP safely skips Tier-B (`n_laws_gt_1e6: null`, Pass -> exit 0).
    let rc_lp_tb = cmd_fair_audit(&s(&[
        lp_p.to_str().unwrap(),
        lp_s.to_str().unwrap(),
        "--tier-b",
        &format!("--out={}", fa_out.to_str().unwrap()),
    ]))
    .unwrap();
    assert_eq!(rc_lp_tb, ExitCode::SUCCESS);
    let fa_lp_obj = parse_flat_jsonl_object(&fs::read_to_string(&fa_out).unwrap()).unwrap();
    assert_eq!(
        fa_lp_obj.get("strict_status"),
        Some(&FlatJsonVal::Str("Pass".to_string()))
    );
    assert_eq!(fa_lp_obj.get("n_laws_gt_1e6"), Some(&FlatJsonVal::Null));

    // (c') Non-Solved `emp_sol` (e.g. RegionLimitReached with 0 or partial regions) -> `Unknown`
    //      must return exit code `1` (audit non-pass), NOT `2` (reserved for arg/IO errors).
    let mut cap_cfg = SolveSettings::default();
    cap_cfg.limits.max_regions = Some(1);
    let (sol_cap, _, _) = solve_with_settings_prof(&raw_2d, &cap_cfg);
    assert_eq!(sol_cap.status, SolveStatus::RegionLimitReached);
    let cap_sol_p = tmp_dir.join("cap.empqpsol");
    sol_cap.save_empqpsol(&cap_sol_p).unwrap();
    let rc_unk = cmd_fair_audit(&s(&[
        p2_s,
        cap_sol_p.to_str().unwrap(),
        s2_s,
        &format!("--out={}", fa_out.to_str().unwrap()),
    ]))
    .unwrap();
    assert_eq!(rc_unk, ExitCode::from(1));
    let fa_unk_obj = parse_flat_jsonl_object(&fs::read_to_string(&fa_out).unwrap()).unwrap();
    assert_eq!(
        fa_unk_obj.get("strict_status"),
        Some(&FlatJsonVal::Str("Unknown".to_string()))
    );

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_cli_round3_gth_nearest_p50_p99_load_err_and_cert_infeas() {
    let s = |vals: &[&str]| -> Vec<String> { vals.iter().map(|v| (*v).to_string()).collect() };
    let pid = std::process::id();
    let tmp_dir = env::temp_dir().join(format!("empqp_cli_r3_fixes_{pid}"));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();

    // 1) `eval-hybrid --fallback nearest --top-k 1` MUST reject `G_th`-violating queries
    //    as `out_of_domain` (NOT `nearest_hits`), and `--queries 2` must keep `p50_us <= p99_us`!
    // 2D problem with polytopic cut `theta_0 + theta_1 <= 0.5` (`ath` stored transposed [p, k_th]).
    let raw_gth = MpqpRaw {
        n: 2,
        m: 4,
        p: 2,
        k_th: 1,
        n_eq: 0,
        flags: 0x01,
        h: vec![2.0, 0.0, 0.0, 2.0],
        f: vec![0.0, 0.0],
        f_th: vec![-2.0, 0.0, 0.0, -2.0],
        a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b: vec![0.5, 0.5, 0.5, 0.5],
        b_th: vec![0.0; 8],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: vec![1.0, 1.0], // theta_0 + theta_1 <= 0.5
        bth: vec![0.5],
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let (sol_gth, _, _) = solve_with_settings_prof(&raw_gth, &SolveSettings::default());
    assert_eq!(sol_gth.status, SolveStatus::Solved);
    let p_gth = tmp_dir.join("gth.mpqpbin");
    let s_gth = tmp_dir.join("gth.empqpsol");
    let q_gth = tmp_dir.join("q_gth.f64");
    let out_gth = tmp_dir.join("eh_gth.jsonl");
    save_synthetic_mpqpbin(&raw_gth, &p_gth);
    sol_gth.save_empqpsol(&s_gth).unwrap();
    // 2 queries: one strictly inside G_th (0, 0), one inside box [-1,1]^2 but violating G_th (0.9, 0.9)!
    let mut q_bytes = Vec::new();
    for v in [0.0f64, 0.0, 0.9, 0.9] {
        q_bytes.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(&q_gth, &q_bytes).unwrap();
    let rc_eh = cmd_eval_hybrid(&s(&[
        p_gth.to_str().unwrap(),
        s_gth.to_str().unwrap(),
        "--top-k=1",
        "--fallback=nearest",
        &format!("--thetas={}", q_gth.to_str().unwrap()),
        &format!("--out={}", out_gth.to_str().unwrap()),
    ]))
    .unwrap();
    assert_eq!(rc_eh, ExitCode::SUCCESS);
    let eh_txt = fs::read_to_string(&out_gth).unwrap();
    let eh_obj = parse_flat_jsonl_object(&eh_txt).unwrap();
    let get_u = |obj: &std::collections::HashMap<String, FlatJsonVal>, k: &str| match obj.get(k) {
        Some(FlatJsonVal::Num(v)) => v.parse::<u64>().unwrap(),
        other => panic!("expected number for {k}, got {other:?}"),
    };
    let get_f = |obj: &std::collections::HashMap<String, FlatJsonVal>, k: &str| match obj.get(k) {
        Some(FlatJsonVal::Num(v)) => v.parse::<f64>().unwrap(),
        other => panic!("expected number for {k}, got {other:?}"),
    };
    assert_eq!(
        get_u(&eh_obj, "out_of_domain"),
        1,
        "G_th-violating point must be out_of_domain: {eh_txt}"
    );
    assert_eq!(
        get_u(&eh_obj, "explicit_hits") + get_u(&eh_obj, "nearest_hits"),
        1,
        "only the 1 in-G_th point should hit explicit/nearest: {eh_txt}"
    );
    assert!(
        get_f(&eh_obj, "p50_us") <= get_f(&eh_obj, "p99_us"),
        "p50_us must not exceed p99_us for queries=2: {eh_txt}"
    );

    // 2) `bench --verify` on a missing file (`LoadError`) must emit `"verify_pass": null`.
    let out_bench = tmp_dir.join("bench_load_err.jsonl");
    let missing_file = tmp_dir.join("does_not_exist.mpqpbin");
    let rc_b = cmd_bench(&s(&[
        "--files",
        missing_file.to_str().unwrap(),
        "--verify",
        &format!("--out={}", out_bench.to_str().unwrap()),
    ]))
    .unwrap();
    assert_eq!(rc_b, ExitCode::from(1));
    let b_obj = parse_flat_jsonl_object(&fs::read_to_string(&out_bench).unwrap()).unwrap();
    assert_eq!(
        b_obj.get("status"),
        Some(&FlatJsonVal::Str("LoadError".to_string()))
    );
    assert_eq!(b_obj.get("verify_pass"), Some(&FlatJsonVal::Null));

    // 3) `eval-cert-tree --verify-kkt` on an uncertified leaf with infeasible queries:
    //    must count them in `infeasible_count`, NOT `kkt_errors`, and exit 0!
    let raw_inf = MpqpRaw {
        n: 1,
        m: 2,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0x01,
        h: vec![2.0],
        f: vec![0.0],
        f_th: vec![-2.0],
        a: vec![1.0, -1.0],
        b: vec![0.2, 0.0],
        b_th: vec![0.0, -1.0], // z <= 0.2 and z >= theta -> infeasible when theta > 0.2
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    };
    let p_inf = tmp_dir.join("cert_inf.mpqpbin");
    let q_inf = tmp_dir.join("q_inf.f64");
    let out_ct = tmp_dir.join("ct_inf.jsonl");
    save_synthetic_mpqpbin(&raw_inf, &p_inf);
    let mut qi_bytes = Vec::new();
    for v in [-0.5f64, 0.0, 0.6, 0.9] {
        qi_bytes.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(&q_inf, &qi_bytes).unwrap();
    let rc_ct = crate::cmd_eval_cert_tree(&s(&[
        p_inf.to_str().unwrap(),
        "--max-iters=0",
        "--max-depth=0",
        "--max-leaves=1",
        &format!("--thetas={}", q_inf.to_str().unwrap()),
        "--verify-kkt",
        &format!("--out={}", out_ct.to_str().unwrap()),
    ]))
    .unwrap();
    assert_eq!(rc_ct, ExitCode::SUCCESS);
    let ct_txt = fs::read_to_string(&out_ct).unwrap();
    let ct_obj = parse_flat_jsonl_object(&ct_txt).unwrap();
    assert_eq!(
        get_u(&ct_obj, "kkt_errors"),
        0,
        "infeasible fallback must not count as kkt_errors: {ct_txt}"
    );
    assert_eq!(
        get_u(&ct_obj, "infeasible_count"),
        2,
        "expected 2 infeasible queries: {ct_txt}"
    );

    let _ = fs::remove_dir_all(&tmp_dir);
}
