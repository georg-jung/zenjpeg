//! AC coefficient trellis quantization.
//!
//! Core Viterbi dynamic programming for optimal rate-distortion quantization
//! of the 63 AC coefficients in each 8x8 DCT block.
//!
//! Ported from mozjpeg jcdctmgr.c:937-1379.
//!
//! The DP evaluates up to four predecessors per SIMD step. Each lane adds the
//! cost terms in the scalar order and keeps its own first minimum, and the
//! lanes are reduced to the first minimum in `(predecessor, candidate)` order,
//! so the output is bit-identical to the scalar DP on every SIMD tier.

use super::compat::TrellisConfig;
use crate::foundation::consts::{DCT_BLOCK_SIZE, JPEG_NATURAL_ORDER};
use archmage::prelude::*;
use magetypes::simd::generic::f32x4 as GenericF32x4;

use super::rate::RateTable;

/// Number of bits needed to represent the absolute value of a coefficient.
///
/// Returns 0 for value 0, otherwise the position of the highest set bit.
/// Equivalent to mozjpeg's `jpeg_nbits`.
#[inline]
pub(crate) fn jpeg_nbits(val: i16) -> u8 {
    let abs = val.unsigned_abs();
    if abs == 0 {
        0
    } else {
        16 - abs.leading_zeros() as u8
    }
}

/// Perform trellis quantization on a single 8x8 block.
///
/// This is the core rate-distortion optimization algorithm matching mozjpeg.
///
/// # Arguments
/// * `src` - Raw DCT coefficients (scaled by 8, before any division)
/// * `quantized` - Output buffer for quantized coefficients
/// * `qtable` - Quantization table values
/// * `ac_table` - Rate table for AC coefficients (for rate estimation)
/// * `config` - Trellis configuration
///
/// Builds the per-table data on every call; the encoder builds it once and
/// calls `trellis_quantize_block_prepared`.
#[allow(dead_code)] // public with `__test-utils`; exercised by tests + trellis_mozjpeg_comparison
pub fn trellis_quantize_block(
    src: &[i32; DCT_BLOCK_SIZE],
    quantized: &mut [i16; DCT_BLOCK_SIZE],
    qtable: &[u16; DCT_BLOCK_SIZE],
    ac_table: &RateTable,
    config: &TrellisConfig,
) {
    // max_coef_bits = data_precision + 2 = 8 + 2 = 10 for 8-bit baseline JPEG.
    const BASELINE_MAX_DC_VAL: i32 = (1 << 10) - 1; // 1023
    trellis_quantize_block_prepared(
        src,
        quantized,
        &TrellisQuantTable::new(qtable),
        &AcRateLut::new(ac_table),
        LambdaScales::new(config),
        config,
        BASELINE_MAX_DC_VAL,
    );
}

/// A quantization table with the trellis distortion weights `1 / q²`.
#[derive(Clone, Debug)]
pub(crate) struct TrellisQuantTable {
    values: [u16; DCT_BLOCK_SIZE],
    weights: [f32; DCT_BLOCK_SIZE],
}

impl TrellisQuantTable {
    pub(crate) fn new(values: &[u16; DCT_BLOCK_SIZE]) -> Self {
        // Per-coefficient lambda weights: 1/q^2.
        // Note: C mozjpeg has CSF weights but mode=1 is hardcoded, which always
        // uses flat weights.
        let weights = values.map(|q| {
            let q = q as f32;
            1.0 / (q * q)
        });
        Self {
            values: *values,
            weights,
        }
    }
}

/// AC rates laid out for the vectorized DP.
///
/// `rev[k][63 - zero_run]` is the rate (Huffman code length + value bits +
/// ZRL codes) of candidate `k` (value bits `k + 1`) after `zero_run` zeros,
/// or +inf where the scalar DP skips the transition (no code assigned).
/// Reversed so the index `64 - i + j` grows with the predecessor position
/// `j`. Index 0 (a run of 63 zeros) never occurs and stays +inf. Rates are
/// small integers, so they are exact in f32.
#[derive(Clone, Debug)]
pub(crate) struct AcRateLut {
    rev: [[f32; DCT_BLOCK_SIZE]; 10],
    eob: f32,
}

impl AcRateLut {
    pub(crate) fn new(ac_table: &RateTable) -> Self {
        let (_, zrl_size) = ac_table.get_code(0xF0);
        let mut rev = [[f32::INFINITY; DCT_BLOCK_SIZE]; 10];
        for (k, row) in rev.iter_mut().enumerate() {
            let bits = (k + 1) as u8;
            for zero_run in 0..63usize {
                if zero_run >= 16 && zrl_size == 0 {
                    continue;
                }
                let (_, code_size) = ac_table.get_code(((zero_run as u8 & 15) << 4) | bits);
                if code_size == 0 {
                    continue;
                }
                let rate = code_size as usize + bits as usize + (zero_run / 16) * zrl_size as usize;
                row[63 - zero_run] = rate as f32;
            }
        }
        let (_, eob_size) = ac_table.get_code(0x00);
        Self {
            rev,
            eob: eob_size as f32,
        }
    }
}

/// The block-independent part of mozjpeg's lambda: `2^scale1` and `2^scale2`
/// in `lambda = 2^scale1 / (2^scale2 + norm)`, or `2^(scale1 - 12)` when
/// `lambda_log_scale2 <= 0`. Computed once per encode (per block only when AQ
/// coupling changes `lambda_log_scale1`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct LambdaScales {
    scale1: f32,
    scale2: Option<f32>,
}

impl LambdaScales {
    pub(crate) fn new(config: &TrellisConfig) -> Self {
        if config.lambda_log_scale2 > 0.0 {
            Self {
                scale1: 2.0_f32.powf(config.lambda_log_scale1),
                scale2: Some(2.0_f32.powf(config.lambda_log_scale2)),
            }
        } else {
            Self {
                scale1: 2.0_f32.powf(config.lambda_log_scale1 - 12.0),
                scale2: None,
            }
        }
    }
}

/// Internal AC trellis entry point with prebuilt per-table data and a
/// configurable DC clamp.
///
/// Baseline 8-bit YCbCr/grayscale clamps DC to `1023` (10-bit magnitude), while
/// XYB uses SOF1 (extended sequential/progressive) whose scaled dynamic range
/// requires up to 14-bit DC magnitudes (`16383`). AC coefficients remain
/// clamped to `1023` to fit standard 10-bit JPEG AC size categories.
pub(crate) fn trellis_quantize_block_prepared(
    src: &[i32; DCT_BLOCK_SIZE],
    quantized: &mut [i16; DCT_BLOCK_SIZE],
    qtable: &TrellisQuantTable,
    lut: &AcRateLut,
    lambda: LambdaScales,
    config: &TrellisConfig,
    max_dc_val: i32,
) {
    incant!(quantize_block_impl(
        src, quantized, qtable, lut, lambda, config, max_dc_val
    ));
}

#[magetypes(v3, neon, wasm128, scalar)]
#[inline(always)]
fn quantize_block_impl(
    token: Token,
    src: &[i32; DCT_BLOCK_SIZE],
    quantized: &mut [i16; DCT_BLOCK_SIZE],
    qtable: &TrellisQuantTable,
    lut: &AcRateLut,
    lambda: LambdaScales,
    config: &TrellisConfig,
    max_dc_val: i32,
) {
    #[allow(non_camel_case_types)]
    type f32x4 = GenericF32x4<Token>;

    let weights = &qtable.weights;
    let qtable = &qtable.values;

    // Quantize DC coefficient (simple rounding - DC trellis is optional).
    // Unsigned, like the AC quotients below, so saturated input cannot overflow.
    {
        let x = src[0].unsigned_abs();
        let sign = if src[0] < 0 { -1i16 } else { 1i16 };
        let q = 8 * qtable[0] as u32;
        let qval = ((x + q / 2) / q).min(max_dc_val as u32);
        quantized[0] = (qval as i16) * sign;
    }

    // Rounded quotients in zigzag order, divided once and clamped to the
    // 10-bit AC range. Unsigned, so saturated DCT input cannot overflow.
    let mut qvals = [0u16; DCT_BLOCK_SIZE];
    let mut nonzero_count = 0i32;
    for i in 1..DCT_BLOCK_SIZE {
        let z = JPEG_NATURAL_ORDER[i] as usize;
        let x = src[z].unsigned_abs();
        let q = 8 * qtable[z] as u32;
        qvals[i] = ((x + q / 2) / q).min(1023) as u16;
        nonzero_count += i32::from(qvals[i] > 0);
    }
    if nonzero_count == 0 {
        // Every AC coefficient rounds to zero, so the DP can only pick zeros.
        quantized[1..].fill(0);
        return;
    }

    // ===== Speed Optimization: Adaptive Search Limiting =====
    //
    // Trellis quantization has O(n²) complexity due to the predecessor search.
    // For high-entropy blocks (many non-zero coefficients at high quality),
    // this becomes slow. We detect such blocks and limit the search.
    let (max_lookback, max_candidates) = config.speed_mode.get_limits(nonzero_count);

    // Calculate lambda using mozjpeg's formula
    // lambda = 2^scale1 * lambda_base / (2^scale2 + norm)
    // In mode 1, lambda_base = 1.0
    let lambda = match lambda.scale2 {
        Some(scale2) => {
            // Block norm from AC coefficients (for adaptive lambda)
            let mut norm: f32 = 0.0;
            for i in 1..DCT_BLOCK_SIZE {
                let c = src[i] as f32;
                norm += c * c;
            }
            norm /= 63.0;
            lambda.scale1 / (scale2 + norm)
        }
        None => lambda.scale1,
    };

    // Running sum of the distortion of zeroing coefficients 1..=i.
    let mut zero_dist_sum = 0.0f32;
    let mut run_start = [0u8; DCT_BLOCK_SIZE];
    // Valid predecessors as structure-of-arrays slots, ascending by position:
    // position, zero-distortion sum and accumulated cost. Slot 0 is j = 0
    // (after DC) with sum and cost 0.0, exactly the scalar DP's values for
    // j = 0. Padded by one vector so a load at any slot stays in bounds;
    // unused slots have position u8::MAX.
    let mut slot_pos = [u8::MAX; DCT_BLOCK_SIZE + 4];
    slot_pos[0] = 0;
    let mut slot_zd = [0.0f32; DCT_BLOCK_SIZE + 4];
    let mut slot_cost = [0.0f32; DCT_BLOCK_SIZE + 4];
    let mut n_slots = 1usize;
    let mut first_slot = 0usize;
    let lane_offset = f32x4::from_array_t(token, [0.0, 16.0, 32.0, 48.0]);

    // Process AC coefficients in zigzag order (positions 1 to 63)
    for i in 1..DCT_BLOCK_SIZE {
        let z = JPEG_NATURAL_ORDER[i] as usize;
        let x = src[z].unsigned_abs();
        let sign = if src[z] < 0 { -1i16 } else { 1i16 };
        let q = 8 * qtable[z] as i32;

        // Distortion from zeroing this coefficient
        let zero_dist_prev = zero_dist_sum;
        zero_dist_sum += (x as f32).powi(2) * lambda * weights[z];

        let qval = qvals[i] as i32;
        if qval == 0 {
            // Coefficient rounds to zero - no choice needed
            quantized[z] = 0;
            run_start[i] = (i - 1) as u8;
            continue;
        }

        // Candidates are: 1, 3, 7, 15, ..., (2^k - 1), and the rounded value
        let num_candidates = (jpeg_nbits(qval as i16) as usize).min(max_candidates);
        let mut cand_val = [0i32; 10];
        let mut cand_dist = [0.0f32; 10];
        for k in 0..num_candidates {
            let candidate_val = if k < num_candidates - 1 {
                (2 << k) - 1
            } else {
                qval
            };
            // Distortion: squared error between dequantized and original
            let delta = i64::from(candidate_val * q) - i64::from(x);
            cand_val[k] = candidate_val;
            cand_dist[k] = (delta as f32).powi(2) * lambda * weights[z];
        }

        // Limit lookback for high-entropy blocks (speed optimization).
        // Positions ascend and j_start only grows, so a cursor suffices.
        let j_start = i.saturating_sub(max_lookback);
        while first_slot < n_slots && (slot_pos[first_slot] as usize) < j_start {
            first_slot += 1;
        }

        // Four predecessors per step (see the module docs).
        let rate_base = DCT_BLOCK_SIZE - i; // rate_base + j == 63 - (i - 1 - j)
        let zd_prev = f32x4::splat_t(token, zero_dist_prev);
        let mut best = f32x4::splat_t(token, f32::MAX);
        let mut best_ak = f32x4::zero_t(token);
        let mut a = first_slot;
        while a < n_slots {
            let zero_run_dist = zd_prev - f32x4::from_slice_t(token, &slot_zd[a..]);
            let prev_cost = f32x4::from_slice_t(token, &slot_cost[a..]);
            // Unused lanes (position u8::MAX) read index 0: rate +inf.
            let idx: [usize; 4] = core::array::from_fn(|l| {
                let j = rate_base + slot_pos[a + l] as usize;
                if j < DCT_BLOCK_SIZE { j } else { 0 }
            });
            // Lane l holds slot a + l; candidate k is index (a + l) * 16 + k.
            let ak_base = lane_offset + f32x4::splat_t(token, (a * 16) as f32);
            for k in 0..num_candidates {
                let row = &lut.rev[k];
                let r = idx.map(|j| row[j]);
                let rate = f32x4::from_array_t(token, r);
                let cost =
                    ((rate + f32x4::splat_t(token, cand_dist[k])) + zero_run_dist) + prev_cost;
                let better = cost.simd_lt(best);
                best = f32x4::blend(better, cost, best);
                best_ak = f32x4::blend(better, ak_base + f32x4::splat_t(token, k as f32), best_ak);
            }
            a += 4;
        }

        // First minimum across lanes in (slot, candidate) order.
        let costs = best.to_array();
        let aks = best_ak.to_array();
        let (mut best_cost, mut best_index) = (f32::MAX, 0.0);
        for l in 0..4 {
            if (costs[l], aks[l]) < (best_cost, best_index) {
                (best_cost, best_index) = (costs[l], aks[l]);
            }
        }

        if best_cost < f32::MAX {
            let ak = best_index as usize;
            let (slot, k) = (ak / 16, ak % 16);
            quantized[z] = (cand_val[k] as i16) * sign;
            run_start[i] = slot_pos[slot];
        }
        // else: no transition beat f32::MAX; like the scalar DP, leave
        // quantized[z] and run_start[i] untouched.
        if quantized[z] != 0 {
            slot_pos[n_slots] = i as u8;
            slot_zd[n_slots] = zero_dist_sum;
            slot_cost[n_slots] = best_cost;
            n_slots += 1;
        }
    }

    // Find optimal ending point (last non-zero coefficient)
    let eob_cost = lut.eob;
    let mut best_cost = zero_dist_sum + eob_cost;
    let mut last_coeff_idx = 0;
    for s in 1..n_slots {
        let i = slot_pos[s] as usize;
        // Cost if this is the last non-zero coefficient
        let tail_zero_dist = zero_dist_sum - slot_zd[s];
        let mut cost = slot_cost[s] + tail_zero_dist;
        if i < DCT_BLOCK_SIZE - 1 {
            cost += eob_cost;
        }
        if cost < best_cost {
            best_cost = cost;
            last_coeff_idx = i;
        }
    }

    // Zero out coefficients after optimal ending and those in runs
    let mut i = DCT_BLOCK_SIZE - 1;
    while i >= 1 {
        while i > last_coeff_idx {
            let z = JPEG_NATURAL_ORDER[i] as usize;
            quantized[z] = 0;
            i -= 1;
        }
        if i >= 1 {
            last_coeff_idx = run_start[i] as usize;
            i -= 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::trellis::TrellisSpeedMode;

    fn create_ac_table() -> RateTable {
        RateTable::standard_luma_ac()
    }

    fn create_qtable() -> [u16; DCT_BLOCK_SIZE] {
        // Standard JPEG luminance quantization table
        #[rustfmt::skip]
        let table: [u16; 64] = [
            16, 11, 10, 16,  24,  40,  51,  61,
            12, 12, 14, 19,  26,  58,  60,  55,
            14, 13, 16, 24,  40,  57,  69,  56,
            14, 17, 22, 29,  51,  87,  80,  62,
            18, 22, 37, 56,  68, 109, 103,  77,
            24, 35, 55, 64,  81, 104, 113,  92,
            49, 64, 78, 87, 103, 121, 120, 101,
            72, 92, 95, 98, 112, 100, 103,  99,
        ];
        table
    }

    #[test]
    fn test_trellis_quantize_zero_block() {
        let ac_table = create_ac_table();
        let qtable = create_qtable();
        let config = TrellisConfig::default();

        let src = [0i32; DCT_BLOCK_SIZE];
        let mut quantized = [0i16; DCT_BLOCK_SIZE];

        trellis_quantize_block(&src, &mut quantized, &qtable, &ac_table, &config);

        for &q in quantized.iter() {
            assert_eq!(q, 0);
        }
    }

    #[test]
    fn test_trellis_quantize_dc_only() {
        let ac_table = create_ac_table();
        let qtable = create_qtable();
        let config = TrellisConfig::default();

        let mut src = [0i32; DCT_BLOCK_SIZE];
        src[0] = 1000 * 8; // DC only (raw DCT, scaled by 8)

        let mut quantized = [0i16; DCT_BLOCK_SIZE];
        trellis_quantize_block(&src, &mut quantized, &qtable, &ac_table, &config);

        assert!(quantized[0] > 0);
        for i in 1..DCT_BLOCK_SIZE {
            assert_eq!(quantized[i], 0);
        }
    }

    #[test]
    fn test_trellis_preserves_large_coefficients() {
        let ac_table = create_ac_table();
        let qtable = create_qtable();
        let config = TrellisConfig::default();

        let mut src = [0i32; DCT_BLOCK_SIZE];
        src[0] = 500 * 8;
        src[1] = 200 * 8;

        let mut quantized = [0i16; DCT_BLOCK_SIZE];
        trellis_quantize_block(&src, &mut quantized, &qtable, &ac_table, &config);

        assert!(quantized[0] != 0);
    }

    #[test]
    fn test_trellis_negative_coefficients() {
        let ac_table = create_ac_table();
        let qtable = create_qtable();
        let config = TrellisConfig::default();

        let mut src = [0i32; DCT_BLOCK_SIZE];
        src[0] = -1000 * 8;
        src[1] = -200 * 8;

        let mut quantized = [0i16; DCT_BLOCK_SIZE];
        trellis_quantize_block(&src, &mut quantized, &qtable, &ac_table, &config);

        assert!(quantized[0] < 0);
    }

    #[test]
    fn test_speed_modes() {
        let ac_table = create_ac_table();
        let qtable = create_qtable();

        // Create a high-entropy block
        let mut src = [0i32; DCT_BLOCK_SIZE];
        for (i, s) in src.iter_mut().enumerate() {
            *s = ((i as i32 + 1) * 50) * 8;
        }

        // Test with different speed modes
        for mode in [
            TrellisSpeedMode::Thorough,
            TrellisSpeedMode::Adaptive,
            TrellisSpeedMode::Level(5),
            TrellisSpeedMode::Level(10),
        ] {
            let config = TrellisConfig::default().speed_mode(mode);
            let mut quantized = [0i16; DCT_BLOCK_SIZE];
            trellis_quantize_block(&src, &mut quantized, &qtable, &ac_table, &config);
            // Should not panic and should produce valid output
            assert!(
                quantized[0] != 0,
                "DC should be non-zero for mode {:?}",
                mode
            );
        }
    }

    #[test]
    fn test_jpeg_nbits() {
        assert_eq!(jpeg_nbits(0), 0);
        assert_eq!(jpeg_nbits(1), 1);
        assert_eq!(jpeg_nbits(-1), 1);
        assert_eq!(jpeg_nbits(2), 2);
        assert_eq!(jpeg_nbits(3), 2);
        assert_eq!(jpeg_nbits(4), 3);
        assert_eq!(jpeg_nbits(7), 3);
        assert_eq!(jpeg_nbits(8), 4);
        assert_eq!(jpeg_nbits(255), 8);
        assert_eq!(jpeg_nbits(1023), 10);
    }

    // ---- Equivalence with the scalar implementation (zenjpeg v0.9.1) ----

    /// The scalar DP as of zenjpeg v0.9.1, kept verbatim as the reference:
    /// the vectorized DP must produce identical output.
    fn reference_quantize(
        src: &[i32; DCT_BLOCK_SIZE],
        quantized: &mut [i16; DCT_BLOCK_SIZE],
        qtable: &[u16; DCT_BLOCK_SIZE],
        ac_table: &RateTable,
        config: &TrellisConfig,
        max_dc_val: i32,
    ) {
        // Calculate per-coefficient lambda weights: 1/q^2
        // Note: C mozjpeg has CSF weights but mode=1 is hardcoded, which always
        // uses flat weights.
        let mut lambda_tbl = [0.0f32; DCT_BLOCK_SIZE];
        for i in 0..DCT_BLOCK_SIZE {
            let q = qtable[i] as f32;
            lambda_tbl[i] = 1.0 / (q * q);
        }

        // Calculate block norm from AC coefficients (for adaptive lambda)
        let mut norm: f32 = 0.0;
        for i in 1..DCT_BLOCK_SIZE {
            let c = src[i] as f32;
            norm += c * c;
        }
        norm /= 63.0;

        // Calculate lambda using mozjpeg's formula
        // lambda = 2^scale1 * lambda_base / (2^scale2 + norm)
        // In mode 1, lambda_base = 1.0
        let lambda = if config.lambda_log_scale2 > 0.0 {
            let scale1 = 2.0_f32.powf(config.lambda_log_scale1);
            let scale2 = 2.0_f32.powf(config.lambda_log_scale2);
            scale1 / (scale2 + norm)
        } else {
            2.0_f32.powf(config.lambda_log_scale1 - 12.0)
        };

        // State for dynamic programming
        let mut accumulated_zero_dist = [0.0f32; DCT_BLOCK_SIZE];
        let mut accumulated_cost = [0.0f32; DCT_BLOCK_SIZE];
        let mut run_start = [0usize; DCT_BLOCK_SIZE];

        // Quantize DC coefficient (simple rounding - DC trellis is optional)
        {
            let x = src[0].abs();
            let sign = if src[0] < 0 { -1i16 } else { 1i16 };
            let q = 8 * qtable[0] as i32;
            let qval = ((x + q / 2) / q).min(max_dc_val);
            quantized[0] = (qval as i16) * sign;
        }

        // Initialize state
        accumulated_zero_dist[0] = 0.0;
        accumulated_cost[0] = 0.0;

        // ===== Speed Optimization: Adaptive Search Limiting =====
        //
        // Trellis quantization has O(n²) complexity due to the predecessor search.
        // For high-entropy blocks (many non-zero coefficients at high quality),
        // this becomes slow. We detect such blocks and limit the search.
        //
        // Only significant for Q80-100 on noisy images; at lower quality most
        // blocks have few non-zero coefficients anyway.
        let (max_lookback, max_candidates) = {
            let mut nonzero_count = 0i32;
            for i in 1..DCT_BLOCK_SIZE {
                let z = JPEG_NATURAL_ORDER[i] as usize;
                let x = src[z].abs();
                let q = 8 * qtable[z] as i32;
                if (x + q / 2) / q > 0 {
                    nonzero_count += 1;
                }
            }
            config.speed_mode.get_limits(nonzero_count)
        };

        // Process AC coefficients in zigzag order (positions 1 to 63)
        for i in 1..DCT_BLOCK_SIZE {
            let z = JPEG_NATURAL_ORDER[i] as usize;
            let x = src[z].abs();
            let sign = if src[z] < 0 { -1i16 } else { 1i16 };
            let q = 8 * qtable[z] as i32;

            // Distortion from zeroing this coefficient
            let zero_dist = (x as f32).powi(2) * lambda * lambda_tbl[z];
            accumulated_zero_dist[i] = zero_dist + accumulated_zero_dist[i - 1];

            // Quantized value with rounding
            let qval = (x + q / 2) / q;

            if qval == 0 {
                // Coefficient rounds to zero - no choice needed
                quantized[z] = 0;
                accumulated_cost[i] = f32::MAX;
                run_start[i] = i - 1;
                continue;
            }

            // Clamp to valid range (10 bits for 8-bit JPEG)
            let qval = qval.min(1023);

            // Generate candidate quantized values
            // Candidates are: 1, 3, 7, 15, ..., (2^k - 1), and the rounded value
            let num_candidates = (jpeg_nbits(qval as i16) as usize).min(max_candidates);
            let mut candidates = [(0i32, 0u8, 0.0f32); 16]; // (value, bits, distortion)

            for k in 0..num_candidates {
                let candidate_val = if k < num_candidates - 1 {
                    (2 << k) - 1 // 1, 3, 7, 15, ...
                } else {
                    qval
                };
                // Distortion: squared error between dequantized and original
                let delta = candidate_val * q - x;
                let dist = (delta as f32).powi(2) * lambda * lambda_tbl[z];
                candidates[k] = (candidate_val, (k + 1) as u8, dist);
            }

            // Find optimal choice using dynamic programming
            accumulated_cost[i] = f32::MAX;

            // Try starting a run from each valid previous position
            // Limit lookback for high-entropy blocks (speed optimization)
            let j_start = i.saturating_sub(max_lookback);
            for j in j_start..i {
                let zz = JPEG_NATURAL_ORDER[j] as usize;
                // j=0 is always valid (after DC), otherwise need non-zero coef
                if j != 0 && quantized[zz] == 0 {
                    continue;
                }

                let zero_run = i - 1 - j;

                // Cost of ZRL codes for runs >= 16
                let zrl_cost = if zero_run >= 16 {
                    let (_, zrl_size) = ac_table.get_code(0xF0);
                    if zrl_size == 0 {
                        continue;
                    }
                    (zero_run / 16) * zrl_size as usize
                } else {
                    0
                };

                let run_mod_16 = zero_run & 15;

                // Try each candidate value
                for k in 0..num_candidates {
                    let (candidate_val, candidate_bits, candidate_dist) = candidates[k];

                    // Huffman symbol: (run << 4) | size
                    let symbol = ((run_mod_16 as u8) << 4) | candidate_bits;
                    let (_, code_size) = ac_table.get_code(symbol);
                    if code_size == 0 {
                        continue;
                    }

                    // Rate = Huffman code + value bits + ZRL codes
                    let rate = code_size as usize + candidate_bits as usize + zrl_cost;

                    // Cost = rate + distortion of this coef + distortion of zeros in run
                    let zero_run_dist = accumulated_zero_dist[i - 1] - accumulated_zero_dist[j];
                    let prev_cost = if j == 0 { 0.0 } else { accumulated_cost[j] };
                    let cost = rate as f32 + candidate_dist + zero_run_dist + prev_cost;

                    if cost < accumulated_cost[i] {
                        quantized[z] = (candidate_val as i16) * sign;
                        accumulated_cost[i] = cost;
                        run_start[i] = j;
                    }
                }
            }
        }

        // Find optimal ending point (last non-zero coefficient)
        let eob_cost = {
            let (_, eob_size) = ac_table.get_code(0x00);
            eob_size as f32
        };

        let mut best_cost = accumulated_zero_dist[DCT_BLOCK_SIZE - 1] + eob_cost;
        let mut last_coeff_idx = 0;

        for i in 1..DCT_BLOCK_SIZE {
            let z = JPEG_NATURAL_ORDER[i] as usize;
            if quantized[z] != 0 {
                // Cost if this is the last non-zero coefficient
                let tail_zero_dist =
                    accumulated_zero_dist[DCT_BLOCK_SIZE - 1] - accumulated_zero_dist[i];
                let mut cost = accumulated_cost[i] + tail_zero_dist;
                if i < DCT_BLOCK_SIZE - 1 {
                    cost += eob_cost;
                }

                if cost < best_cost {
                    best_cost = cost;
                    last_coeff_idx = i;
                }
            }
        }

        // Zero out coefficients after optimal ending and those in runs
        let mut i = DCT_BLOCK_SIZE - 1;
        while i >= 1 {
            while i > last_coeff_idx {
                let z = JPEG_NATURAL_ORDER[i] as usize;
                quantized[z] = 0;
                i -= 1;
            }
            if i >= 1 {
                last_coeff_idx = run_start[i];
                i -= 1;
            }
        }
    }

    struct XorShift(u64);
    impl XorShift {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    /// Mix of sparsity levels and magnitudes, like real DCT blocks (scaled by
    /// 8, before division), including all-zero AC.
    fn random_block(rng: &mut XorShift) -> [i32; DCT_BLOCK_SIZE] {
        let density = rng.below(65);
        let scale = [16u64, 128, 1024, 8192][rng.below(4) as usize];
        let mut b = [0i32; DCT_BLOCK_SIZE];
        for (i, v) in b.iter_mut().enumerate() {
            if i == 0 || rng.below(64) < density {
                let mag = (rng.below(scale) / (1 + i as u64 / 8)) as i32;
                *v = if rng.below(2) == 0 { mag } else { -mag };
            }
        }
        b
    }

    /// Codes only for runs 0..=3 and sizes 1..=4, no ZRL: most transitions
    /// have rate +inf, and some coefficients have no transition at all.
    fn sparse_rate_table() -> RateTable {
        let mut values = vec![0x00u8]; // EOB
        for run in 0..4u8 {
            for size in 1..=4u8 {
                values.push((run << 4) | size);
            }
        }
        let mut bits = [0u8; 16];
        bits[4] = values.len() as u8; // every code 5 bits long
        RateTable::from_bits_values(&bits, &values)
    }

    fn custom(lookback: u8, candidates: u8) -> TrellisConfig {
        TrellisConfig::default().speed_mode(TrellisSpeedMode::Custom {
            tier1_threshold: 63,
            tier1_lookback: 63,
            tier1_candidates: 16,
            tier2_threshold: 0,
            tier2_lookback: lookback,
            tier2_candidates: candidates,
        })
    }

    /// Checks `n` random blocks against the reference across quantization
    /// tables, rate tables (standard and sparse), speed modes, lambda scales,
    /// DC limits and stale output contents.
    fn check_random_blocks(seed: u64, n: usize) {
        let mut rng = XorShift(seed);
        let base = create_qtable();
        let qtables: Vec<[u16; DCT_BLOCK_SIZE]> = [1u16, 2, 3, 5, 8]
            .iter()
            .map(|&d| base.map(|q| (q / d).max(1)))
            .chain(std::iter::once([1u16; DCT_BLOCK_SIZE]))
            .collect();
        let mut configs = vec![
            TrellisConfig::default(),
            TrellisConfig::default().speed_mode(TrellisSpeedMode::Thorough),
            TrellisConfig::default().lambda_scales(14.0, 0.0),
            TrellisConfig::default().lambda_scales(13.0, 15.5),
            // lambda = inf (NaN costs) and lambda = 0 (pure-rate ties).
            TrellisConfig::default().lambda_scales(200.0, 0.0),
            TrellisConfig::default().lambda_scales(-200.0, 0.0),
        ];
        for level in [0u8, 3, 7, 10] {
            configs.push(TrellisConfig::default().speed_mode(TrellisSpeedMode::Level(level)));
        }
        // Lookback 0/1 and tails of 1..3 predecessors; 0 or 1 candidates.
        for (lookback, candidates) in [(0, 16), (1, 16), (2, 1), (3, 2), (5, 16), (6, 3), (7, 0)] {
            configs.push(custom(lookback, candidates));
        }
        let tables = [
            RateTable::standard_luma_ac(),
            RateTable::standard_chroma_ac(),
            sparse_rate_table(),
        ];
        for round in 0..n {
            let qt = &qtables[rng.below(qtables.len() as u64) as usize];
            let cfg = &configs[rng.below(configs.len() as u64) as usize];
            let rt = &tables[rng.below(tables.len() as u64) as usize];
            let src = random_block(&mut rng);
            let max_dc = if round % 7 == 0 { 16383 } else { 1023 };
            // Same stale starting contents for both outputs.
            let stale: [i16; DCT_BLOCK_SIZE] = core::array::from_fn(|_| rng.below(5) as i16 - 2);
            let (mut a, mut b) = (stale, stale);
            let (tq, lut) = (TrellisQuantTable::new(qt), AcRateLut::new(rt));
            let lambda = LambdaScales::new(cfg);
            trellis_quantize_block_prepared(&src, &mut a, &tq, &lut, lambda, cfg, max_dc);
            reference_quantize(&src, &mut b, qt, rt, cfg, max_dc);
            assert_eq!(a, b, "round {round}: block {src:?}");
        }
    }

    #[test]
    fn matches_reference_on_random_blocks() {
        check_random_blocks(0x9E37_79B9_7F4A_7C15, 4000);
    }

    /// Every SIMD tier available here (and scalar) matches the reference.
    #[test]
    fn matches_reference_on_every_simd_tier() {
        use archmage::testing::{CompileTimePolicy, for_each_token_permutation};
        let report = for_each_token_permutation(CompileTimePolicy::Warn, |_| {
            check_random_blocks(0x2545_F491_4F6C_DD1D, 500);
            check_exact_ties(500);
        });
        eprintln!("AC trellis dispatch parity: {report}");
    }

    /// With dyadic quantization steps, lambda and coefficients, every cost is
    /// exact, so many predecessors and candidates tie, also across SIMD
    /// lanes. The scalar DP keeps the first minimum in (predecessor,
    /// candidate) order; so must every lane and the lane reduction.
    fn check_exact_ties(n: usize) {
        let mut rng = XorShift(0xD1B5_4A32_D192_ED03);
        let qtables = [
            [1u16; DCT_BLOCK_SIZE],
            [2u16; DCT_BLOCK_SIZE],
            [4u16; DCT_BLOCK_SIZE],
        ];
        let tables = [
            RateTable::standard_luma_ac(),
            RateTable::standard_chroma_ac(),
        ];
        for round in 0..n {
            let qt = &qtables[rng.below(3) as usize];
            // lambda = 2^(scale1 - 12), a power of two.
            let scale1 = 12.0 - rng.below(9) as f32;
            // Lookback limits shift which slot sits in lane 0.
            let thorough = TrellisConfig::default().speed_mode(TrellisSpeedMode::Thorough);
            let cfg = [thorough, custom(5, 16), custom(6, 3)][rng.below(3) as usize]
                .lambda_scales(scale1, 0.0);
            let rt = &tables[rng.below(2) as usize];
            let density = rng.below(65);
            // Up to 6 candidates (rounded values up to 32).
            let span = [9u64, 33, 129][rng.below(3) as usize];
            let src: [i32; DCT_BLOCK_SIZE] = core::array::from_fn(|i| {
                if i == 0 || rng.below(64) < density {
                    (rng.below(span) as i32 - span as i32 / 2) * 4 * qt[0] as i32
                } else {
                    0
                }
            });
            let (mut a, mut b) = ([0i16; DCT_BLOCK_SIZE], [0i16; DCT_BLOCK_SIZE]);
            trellis_quantize_block(&src, &mut a, qt, rt, &cfg);
            reference_quantize(&src, &mut b, qt, rt, &cfg, 1023);
            assert_eq!(a, b, "round {round}: block {src:?}");
        }
    }

    #[test]
    fn exact_ties_match_reference() {
        check_exact_ties(2000);
    }

    /// Coefficients rounding to 1023 or more are clamped like the reference;
    /// saturated input (as from `dct_f32_to_i32` on non-finite pixels, which
    /// would overflow the reference's i32 arithmetic) does not panic, for
    /// either DC limit.
    #[test]
    fn large_and_saturated_coefficients() {
        let qtable = create_qtable().map(|q| (q / 8).max(1));
        let config = TrellisConfig::default();
        let rt = RateTable::standard_luma_ac();
        for v in [8 * 1023, 8 * 1024 + 5, 8 * 4000, -8 * 70_000, 1 << 26] {
            let mut src = [0i32; DCT_BLOCK_SIZE];
            for (n, z) in [1usize, 8, 9, 27, 63].into_iter().enumerate() {
                src[z] = v * qtable[z] as i32 / (1 + n as i32);
            }
            let (mut a, mut b) = ([0i16; DCT_BLOCK_SIZE], [0i16; DCT_BLOCK_SIZE]);
            trellis_quantize_block(&src, &mut a, &qtable, &rt, &config);
            reference_quantize(&src, &mut b, &qtable, &rt, &config, 1023);
            assert_eq!(a, b, "v = {v}");
        }
        let (tq, lut) = (TrellisQuantTable::new(&qtable), AcRateLut::new(&rt));
        for v in [i32::MAX, i32::MIN, i32::MIN + 1] {
            let mut src = [v; DCT_BLOCK_SIZE];
            src[9] = 100;
            for max_dc in [1023, 16383] {
                let mut out = [0i16; DCT_BLOCK_SIZE];
                let lambda = LambdaScales::new(&config);
                trellis_quantize_block_prepared(&src, &mut out, &tq, &lut, lambda, &config, max_dc);
                assert_eq!(out[0].unsigned_abs(), max_dc as u16, "v = {v}");
                assert!(out[1..].iter().all(|c| c.unsigned_abs() <= 1023), "v = {v}");
            }
        }
    }

    /// A coefficient with no codeable transition keeps the scalar DP's
    /// fallback (cost f32::MAX, never chosen), so it ends up zero.
    #[test]
    fn uncodeable_coefficient_is_zeroed() {
        let qtable = [1u16; DCT_BLOCK_SIZE];
        let config = TrellisConfig::default().speed_mode(TrellisSpeedMode::Thorough);
        let mut src = [0i32; DCT_BLOCK_SIZE];
        // Zigzag position 10 after nine zeros: the sparse table has no code
        // for run 9 and no ZRL.
        src[JPEG_NATURAL_ORDER[10] as usize] = 8 * 3;
        let stale = [5i16; DCT_BLOCK_SIZE];
        let (mut a, mut b) = (stale, stale);
        trellis_quantize_block(&src, &mut a, &qtable, &sparse_rate_table(), &config);
        reference_quantize(&src, &mut b, &qtable, &sparse_rate_table(), &config, 1023);
        assert_eq!(a, b);
        assert_eq!(a, [0i16; DCT_BLOCK_SIZE]);
    }
}
