//! Built-in zero-cost phase cycle profiler and candidate-pruning telemetry (`#[cfg(feature = "prof")]`).
//!
//! # Architectural Boundary
//! Measures per-phase CPU timestamp counter cycles (`_rdtsc` / `cntvct_el0`) with automatic nested
//! child-cycle subtraction (so `ExpNeighbors`, `ThinTrav`, `RayRescue`, and fallback `ExpKkt` record
//! strictly exclusive self-cycles and bucket shares plus `Other` sum cleanly to `100%`) and counts
//! candidate-pruning events. When Cargo feature `prof` is disabled, [`PhaseProfiler`] and
//! [`CycleStamp`] compile down to zero-sized no-ops with zero runtime overhead.
//!
//! # Primary Types & Entry Points
//! - [`PhaseBucket`] & [`PruneCounter`]: Cycle phase categories and candidate-pruning event counters.
//! - [`PhaseStats`]: Aggregated cycle counts, call counts, pruning counters, and presolve metadata.
//! - [`PhaseProfiler`]: Zero-cost profiling recorder (`start`, `stop`, `inc_counter`, `add_counter`).

#[cfg(feature = "prof")]
use std::cell::Cell;

use crate::presolve::PresolveMeta;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum MinrepSubBucket {
    Screen = 0,
    Dedup = 1,
    InitPrep = 2,
    Tangency = 3,
    ColdInit = 4,
    Maximize = 5,
    CertRed = 6,
    WitnessRay = 7,
    Repair = 8,
    ConePoly = 9,
    ConeDom = 10,
    F64Fb = 11,
    FillExp = 12,
}

impl MinrepSubBucket {
    pub const COUNT: usize = 13;
    pub const NAMES: [&'static str; Self::COUNT] = [
        "mr_screen",
        "mr_dedup",
        "mr_init",
        "mr_tang",
        "mr_cold",
        "mr_max",
        "mr_cert",
        "mr_wit",
        "mr_rep",
        "mr_cpoly",
        "mr_cdom",
        "mr_f64fb",
        "mr_fill",
    ];
}

#[cfg(feature = "prof")]
struct MrSubTls {
    cyc: [Cell<u64>; MinrepSubBucket::COUNT],
    calls: [Cell<u64>; MinrepSubBucket::COUNT],
    t1_box_skips: Cell<u64>,
}

#[cfg(feature = "prof")]
thread_local! {
    static MR_SUB_TLS: MrSubTls = const {
        MrSubTls {
            cyc: [const { Cell::new(0) }; MinrepSubBucket::COUNT],
            calls: [const { Cell::new(0) }; MinrepSubBucket::COUNT],
            t1_box_skips: Cell::new(0),
        }
    };
}

#[inline(always)]
pub(crate) fn mr_prof_start() -> u64 {
    #[cfg(feature = "prof")]
    {
        read_cycles()
    }
    #[cfg(not(feature = "prof"))]
    {
        0
    }
}

#[inline(always)]
pub(crate) fn mr_prof_stop(b: MinrepSubBucket, t0: u64) {
    #[cfg(feature = "prof")]
    {
        let dt = read_cycles().saturating_sub(t0);
        let idx = b as usize;
        MR_SUB_TLS.with(|tls| {
            tls.cyc[idx].set(tls.cyc[idx].get().saturating_add(dt));
            tls.calls[idx].set(tls.calls[idx].get().saturating_add(1));
        });
    }
    #[cfg(not(feature = "prof"))]
    {
        let _ = (b, t0);
    }
}

#[cfg(feature = "prof")]
fn mr_prof_reset_tls() {
    MR_SUB_TLS.with(|tls| {
        for i in 0..MinrepSubBucket::COUNT {
            tls.cyc[i].set(0);
            tls.calls[i].set(0);
        }
        tls.t1_box_skips.set(0);
    });
}

#[cfg(feature = "prof")]
fn mr_prof_drain_tls_into(
    cyc: &mut [u64; MinrepSubBucket::COUNT],
    calls: &mut [u64; MinrepSubBucket::COUNT],
    t1_box_skips: &mut u64,
) {
    MR_SUB_TLS.with(|tls| {
        for i in 0..MinrepSubBucket::COUNT {
            let dc = tls.cyc[i].replace(0);
            let dn = tls.calls[i].replace(0);
            if dc > 0 {
                cyc[i] = cyc[i].saturating_add(dc);
            }
            if dn > 0 {
                calls[i] = calls[i].saturating_add(dn);
            }
        }
        let dt = tls.t1_box_skips.replace(0);
        if dt > 0 {
            *t1_box_skips = t1_box_skips.saturating_add(dt);
        }
    });
}

#[cfg(feature = "prof")]
fn mr_prof_format_summary(
    cyc: [u64; MinrepSubBucket::COUNT],
    calls: [u64; MinrepSubBucket::COUNT],
) -> Option<String> {
    let mut sum = 0u64;
    for i in 0..MinrepSubBucket::COUNT {
        if i != MinrepSubBucket::Tangency as usize {
            sum = sum.saturating_add(cyc[i]);
        }
    }
    if sum == 0 {
        return None;
    }
    let mut out = Vec::new();
    for i in 0..MinrepSubBucket::COUNT {
        if calls[i] > 0 {
            out.push(format!(
                "{}={:.1}%({})",
                MinrepSubBucket::NAMES[i],
                100.0 * (cyc[i] as f64) / (sum as f64),
                calls[i]
            ));
        }
    }
    Some(format!("MINREP[{}]", out.join(" ")))
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum PhaseBucket {
    ChkKkt = 0,
    ChkLp = 1,
    ChkQrEft = 2,
    ExpKkt = 3,
    ExpMinrep = 4,
    ExpLaw = 5,
    ExpEmit = 6,
    RayRescue = 7,
    ThinTrav = 8,
    ExpNeighbors = 9,
    ChkChord = 10,
}

impl PhaseBucket {
    pub const COUNT: usize = 11;
    pub const ALL: [PhaseBucket; Self::COUNT] = [
        Self::ChkKkt,
        Self::ChkLp,
        Self::ChkQrEft,
        Self::ExpKkt,
        Self::ExpMinrep,
        Self::ExpLaw,
        Self::ExpEmit,
        Self::RayRescue,
        Self::ThinTrav,
        Self::ExpNeighbors,
        Self::ChkChord,
    ];

    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::ChkKkt => "chk_kkt",
            Self::ChkLp => "chk_lp",
            Self::ChkQrEft => "chk_qr_eft",
            Self::ExpKkt => "exp_kkt",
            Self::ExpMinrep => "exp_minrep",
            Self::ExpLaw => "exp_law",
            Self::ExpEmit => "exp_emit",
            Self::RayRescue => "ray_rescue",
            Self::ThinTrav => "thin_trav",
            Self::ExpNeighbors => "exp_neighbors",
            Self::ChkChord => "chk_chord",
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum PruneCounter {
    ChordWitnessAccept = 0,
    LazyCutInfeas = 1,
    LazyCutRegion = 2,
    Rank1Hit = 3,
    Rank1Licq = 4,
    PrimalSignPruned = 5,
    SparseFarkasPruned = 6,
    LicqCircuit = 7,
    Tier1MgsQr = 8,
    FarkasClausePrune = 9,
    FarkasClauseLearn = 10,
    FarkasMuKill = 11,
    Tier1BoxSkip = 12,
}

impl PruneCounter {
    pub const COUNT: usize = 13;
    pub const ALL: [PruneCounter; Self::COUNT] = [
        Self::ChordWitnessAccept,
        Self::LazyCutInfeas,
        Self::LazyCutRegion,
        Self::Rank1Hit,
        Self::Rank1Licq,
        Self::PrimalSignPruned,
        Self::SparseFarkasPruned,
        Self::LicqCircuit,
        Self::Tier1MgsQr,
        Self::FarkasClausePrune,
        Self::FarkasClauseLearn,
        Self::FarkasMuKill,
        Self::Tier1BoxSkip,
    ];

    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::ChordWitnessAccept => "chord_acc",
            Self::LazyCutInfeas => "lazy_inf",
            Self::LazyCutRegion => "lazy_reg",
            Self::Rank1Hit => "rank1_hit",
            Self::Rank1Licq => "rank1_licq",
            Self::PrimalSignPruned => "sign_pruned",
            Self::SparseFarkasPruned => "farkas_pruned",
            Self::LicqCircuit => "licq_circ",
            Self::Tier1MgsQr => "mgs_qr",
            Self::FarkasClausePrune => "farkas_clause_prune",
            Self::FarkasClauseLearn => "farkas_clause_learn",
            Self::FarkasMuKill => "farkas_mu_kill",
            Self::Tier1BoxSkip => "t1_box_skip",
        }
    }
}

#[inline(always)]
pub(crate) fn add_prof_t1_box_skips(n: u64) {
    #[cfg(feature = "prof")]
    if n > 0 {
        MR_SUB_TLS.with(|tls| {
            tls.t1_box_skips
                .set(tls.t1_box_skips.get().saturating_add(n));
        });
    }
    #[cfg(not(feature = "prof"))]
    let _ = n;
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PhaseStats {
    pub cycles: [u64; PhaseBucket::COUNT],
    pub calls: [u64; PhaseBucket::COUNT],
    pub prune_counts: [u64; PruneCounter::COUNT],
    pub presolve: PresolveMeta,
    pub total_solve_cycles: u64,
    #[cfg(feature = "prof")]
    pub mr_sub_cyc: [u64; MinrepSubBucket::COUNT],
    #[cfg(feature = "prof")]
    pub mr_sub_calls: [u64; MinrepSubBucket::COUNT],
}

impl PhaseStats {
    #[inline]
    pub fn total_cycles(&self) -> u64 {
        self.cycles.iter().copied().fold(0u64, u64::saturating_add)
    }

    pub fn merge(&mut self, other: &PhaseStats) {
        for i in 0..PhaseBucket::COUNT {
            self.cycles[i] = self.cycles[i].saturating_add(other.cycles[i]);
            self.calls[i] = self.calls[i].saturating_add(other.calls[i]);
        }
        for i in 0..PruneCounter::COUNT {
            self.prune_counts[i] = self.prune_counts[i].saturating_add(other.prune_counts[i]);
        }
        self.total_solve_cycles = self
            .total_solve_cycles
            .saturating_add(other.total_solve_cycles);
        #[cfg(feature = "prof")]
        for i in 0..MinrepSubBucket::COUNT {
            self.mr_sub_cyc[i] = self.mr_sub_cyc[i].saturating_add(other.mr_sub_cyc[i]);
            self.mr_sub_calls[i] = self.mr_sub_calls[i].saturating_add(other.mr_sub_calls[i]);
        }
    }

    pub fn format_compact(&self) -> String {
        let bucket_sum = self.total_cycles();
        let denom = self.total_solve_cycles.max(bucket_sum);
        let mut parts = Vec::new();
        if denom > 0 {
            for b in PhaseBucket::ALL {
                let idx = b as usize;
                let c = self.cycles[idx];
                let n = self.calls[idx];
                if c > 0 || n > 0 {
                    parts.push(format!(
                        "{}={:.1}%({})",
                        b.name(),
                        100.0 * (c as f64) / (denom as f64),
                        n
                    ));
                }
            }
            let other_cycles = denom.saturating_sub(bucket_sum);
            let other_pct = 100.0 * (other_cycles as f64) / (denom as f64);
            parts.push(format!("Other={other_pct:.1}%"));
            for counter in PruneCounter::ALL {
                let v = self.prune_counts[counter as usize];
                if v > 0 {
                    parts.push(format!("{}={}", counter.name(), v));
                }
            }
        }
        if self.presolve.sym_order > 1 {
            parts.push(format!("sym={}", self.presolve.sym_order));
        }
        if self.presolve.bigm_dropped > 0 {
            parts.push(format!("bigm={}", self.presolve.bigm_dropped));
        }
        if self.presolve.decomposed_blocks > 1 {
            parts.push(format!("decomp_blk={}", self.presolve.decomposed_blocks));
        }
        if self.presolve.unused_params > 0 {
            parts.push(format!("unused_param={}", self.presolve.unused_params));
        }
        #[cfg(feature = "prof")]
        if let Some(mr_str) = mr_prof_format_summary(self.mr_sub_cyc, self.mr_sub_calls) {
            parts.push(mr_str);
        }
        parts.join(" ")
    }
}

#[cfg(feature = "prof")]
#[inline(always)]
pub fn read_cycles() -> u64 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::x86_64::_rdtsc()
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let v: u64;
        core::arch::asm!("mrs {}, cntvct_el0", out(reg) v, options(nomem, nostack, preserves_flags));
        v
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        0
    }
}

#[cfg(feature = "prof")]
#[derive(Copy, Clone, Debug, Default)]
pub struct CycleStamp {
    tsc: u64,
    child_base: u64,
}
#[cfg(not(feature = "prof"))]
pub type CycleStamp = ();

#[derive(Clone, Debug, Default)]
pub struct PhaseProfiler {
    #[cfg(feature = "prof")]
    stats: PhaseStats,
    #[cfg(feature = "prof")]
    recorded_cycles: u64,
}

impl PhaseProfiler {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline(always)]
    pub fn start(&self) -> CycleStamp {
        #[cfg(feature = "prof")]
        {
            CycleStamp {
                tsc: read_cycles(),
                child_base: self.recorded_cycles,
            }
        }
    }

    #[inline(always)]
    pub fn stop(&mut self, bucket: PhaseBucket, start_stamp: CycleStamp) {
        #[cfg(feature = "prof")]
        {
            let elapsed = read_cycles().saturating_sub(start_stamp.tsc);
            let child_dt = self.recorded_cycles.saturating_sub(start_stamp.child_base);
            let self_dt = elapsed.saturating_sub(child_dt);
            let idx = bucket as usize;
            self.stats.cycles[idx] = self.stats.cycles[idx].saturating_add(self_dt);
            self.stats.calls[idx] = self.stats.calls[idx].saturating_add(1);
            self.recorded_cycles = self.recorded_cycles.saturating_add(self_dt);
        }
        #[cfg(not(feature = "prof"))]
        {
            let _ = (bucket, start_stamp);
        }
    }

    #[inline(always)]
    pub fn inc_counter(&mut self, c: PruneCounter) {
        #[cfg(feature = "prof")]
        {
            self.stats.prune_counts[c as usize] =
                self.stats.prune_counts[c as usize].saturating_add(1);
        }
        #[cfg(not(feature = "prof"))]
        {
            let _ = c;
        }
    }

    #[inline(always)]
    pub fn add_counter(&mut self, c: PruneCounter, delta: u64) {
        #[cfg(feature = "prof")]
        {
            self.stats.prune_counts[c as usize] =
                self.stats.prune_counts[c as usize].saturating_add(delta);
        }
        #[cfg(not(feature = "prof"))]
        {
            let _ = (c, delta);
        }
    }

    #[inline(always)]
    pub fn start_solve(&self) -> CycleStamp {
        #[cfg(feature = "prof")]
        mr_prof_reset_tls();
        self.start()
    }

    #[inline(always)]
    pub fn stop_solve(&mut self, start_stamp: CycleStamp) {
        #[cfg(feature = "prof")]
        {
            let elapsed = read_cycles().saturating_sub(start_stamp.tsc);
            self.stats.total_solve_cycles = self.stats.total_solve_cycles.saturating_add(elapsed);
            mr_prof_drain_tls_into(
                &mut self.stats.mr_sub_cyc,
                &mut self.stats.mr_sub_calls,
                &mut self.stats.prune_counts[PruneCounter::Tier1BoxSkip as usize],
            );
        }
        #[cfg(not(feature = "prof"))]
        {
            let _ = start_stamp;
        }
    }

    #[inline]
    pub fn stats(&self) -> PhaseStats {
        #[cfg(feature = "prof")]
        {
            self.stats.clone()
        }
        #[cfg(not(feature = "prof"))]
        {
            PhaseStats::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_phase_stats_format_compact_and_merge() {
        let empty = PhaseStats::default();
        assert_eq!(empty.format_compact(), "");

        let mut s1 = PhaseStats::default();
        s1.cycles[PhaseBucket::ChkKkt as usize] = 300;
        s1.calls[PhaseBucket::ChkKkt as usize] = 10;
        s1.cycles[PhaseBucket::ExpNeighbors as usize] = 500;
        s1.calls[PhaseBucket::ExpNeighbors as usize] = 5;
        s1.total_solve_cycles = 1000;

        let formatted = s1.format_compact();
        assert!(formatted.contains("chk_kkt=30.0%(10)"), "{formatted}");
        assert!(formatted.contains("exp_neighbors=50.0%(5)"), "{formatted}");
        assert!(formatted.contains("Other=20.0%"), "{formatted}");

        // Fallback when `total_solve_cycles == 0` uses `bucket_sum` as denominator and reports `Other=0.0%`.
        let mut s_no_outer = s1.clone();
        s_no_outer.total_solve_cycles = 0;
        let fmt_no_outer = s_no_outer.format_compact();
        assert!(fmt_no_outer.contains("chk_kkt=37.5%(10)"), "{fmt_no_outer}");
        assert!(
            fmt_no_outer.contains("exp_neighbors=62.5%(5)"),
            "{fmt_no_outer}"
        );
        assert!(fmt_no_outer.contains("Other=0.0%"), "{fmt_no_outer}");

        // Merge saturates `total_solve_cycles`.
        let s2 = PhaseStats {
            total_solve_cycles: u64::MAX - 10,
            ..PhaseStats::default()
        };
        s1.merge(&s2);
        assert_eq!(s1.total_solve_cycles, u64::MAX);
    }

    #[cfg(feature = "prof")]
    #[test]
    fn test_profiler_exp_neighbors_exclusive_and_total_solve_cycles() {
        let mut prof = PhaseProfiler::new();
        let t_solve = prof.start_solve();
        let t_nbr = prof.start();
        let t_kkt = prof.start();
        let mut acc = 0u64;
        for i in 0..10_000u64 {
            acc = acc.wrapping_add(i.wrapping_mul(3));
        }
        std::hint::black_box(acc);
        prof.stop(PhaseBucket::ChkKkt, t_kkt);
        prof.stop(PhaseBucket::ExpNeighbors, t_nbr);
        prof.stop_solve(t_solve);

        let st = prof.stats();
        assert_eq!(st.calls[PhaseBucket::ChkKkt as usize], 1);
        assert_eq!(st.calls[PhaseBucket::ExpNeighbors as usize], 1);
        assert!(st.total_solve_cycles >= st.total_cycles());
        let s = st.format_compact();
        assert!(s.contains("exp_neighbors="), "{s}");
        assert!(s.contains("Other="), "{s}");
    }

    #[cfg(feature = "prof")]
    #[test]
    fn test_profiler_nested_exp_neighbors_chk_chord_chk_kkt_exclusive() {
        let mut prof = PhaseProfiler::new();
        let t_solve = prof.start_solve();
        let t_nbr = prof.start();
        let mut acc = 0u64;
        for i in 0..2_000u64 {
            acc = acc.wrapping_add(i.wrapping_mul(5));
        }
        let t_chord = prof.start();
        for i in 0..4_000u64 {
            acc = acc.wrapping_add(i.wrapping_mul(7));
        }
        let t_kkt = prof.start();
        for i in 0..6_000u64 {
            acc = acc.wrapping_add(i.wrapping_mul(11));
        }
        std::hint::black_box(acc);
        prof.stop(PhaseBucket::ChkKkt, t_kkt);
        prof.stop(PhaseBucket::ChkChord, t_chord);
        prof.stop(PhaseBucket::ExpNeighbors, t_nbr);
        prof.stop_solve(t_solve);

        let st = prof.stats();
        assert_eq!(st.calls[PhaseBucket::ChkKkt as usize], 1);
        assert_eq!(st.calls[PhaseBucket::ChkChord as usize], 1);
        assert_eq!(st.calls[PhaseBucket::ExpNeighbors as usize], 1);
        let bucket_sum = st.total_cycles();
        let denom = st.total_solve_cycles.max(bucket_sum);
        assert!(st.total_solve_cycles >= bucket_sum);
        let other = denom.saturating_sub(bucket_sum);
        let sum_pct = 100.0 * ((bucket_sum + other) as f64) / (denom as f64);
        assert!((sum_pct - 100.0).abs() < 1e-12, "sum_pct={sum_pct}");
        let s = st.format_compact();
        assert!(s.contains("chk_chord="), "{s}");
        assert!(s.contains("chk_kkt="), "{s}");
        assert!(s.contains("exp_neighbors="), "{s}");
        assert!(s.contains("Other="), "{s}");
    }

    #[cfg(feature = "prof")]
    #[test]
    fn test_mr_sub_tls_isolation_and_pure_format_compact() {
        use crate::kkt::RowKind;
        use crate::minrep::{compute_minrep_recenter_batch_unit_ws, MinrepWorkspace};

        // 1. Run real minrep outside any `PhaseProfiler` solve window so `MR_SUB_TLS` is populated.
        let mut ws = MinrepWorkspace::new();
        let a_rows: [f64; 18] = [
            1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
            -1.0,
        ];
        let b_rhs: [f64; 6] = [1.0; 6];
        let kinds: [RowKind; 6] = [RowKind::DomainPoly(0); 6];
        let center: [f64; 3] = [0.0; 3];
        let _ = compute_minrep_recenter_batch_unit_ws(
            &mut ws, &a_rows, &b_rhs, &kinds, 6, 3, &center, 1.0, false, false, true, None, None,
            None, None,
        );
        assert_eq!(ws.batch.len(), 6);

        // 2. `PhaseStats::default().format_compact()` MUST be pure (no TLS drain) and return "".
        assert_eq!(PhaseStats::default().format_compact(), "");
        assert_eq!(PhaseStats::default().format_compact(), "");

        // 3. Starting a new solve MUST reset stale TLS counters so zero pollution leaks in.
        let mut prof = PhaseProfiler::new();
        let t_solve = prof.start_solve();
        prof.stop_solve(t_solve);
        let st_clean = prof.stats();
        assert_eq!(st_clean.mr_sub_calls, [0u64; MinrepSubBucket::COUNT]);
        assert_eq!(st_clean.mr_sub_cyc, [0u64; MinrepSubBucket::COUNT]);
        assert!(
            !st_clean.format_compact().contains("MINREP["),
            "unexpected stale MINREP summary: {}",
            st_clean.format_compact()
        );

        // 4. Running minrep inside `start_solve()..stop_solve()` records cleanly into `PhaseStats`.
        let mut prof2 = PhaseProfiler::new();
        let t_solve2 = prof2.start_solve();
        let _ = compute_minrep_recenter_batch_unit_ws(
            &mut ws, &a_rows, &b_rhs, &kinds, 6, 3, &center, 1.0, false, false, true, None, None,
            None, None,
        );
        assert_eq!(ws.batch.len(), 6);
        prof2.stop_solve(t_solve2);
        let st_rec = prof2.stats();
        assert!(st_rec.mr_sub_calls.iter().any(|&c| c > 0));
        assert!(
            st_rec.format_compact().contains("MINREP["),
            "expected MINREP summary inside solve: {}",
            st_rec.format_compact()
        );
    }
}
