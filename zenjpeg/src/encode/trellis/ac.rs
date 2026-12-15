//! AC coefficient trellis quantization.
//!
//! Core Viterbi dynamic programming for optimal rate-distortion quantization
//! of the 63 AC coefficients in each 8x8 DCT block.
//!
//! Ported from mozjpeg jcdctmgr.c:937-1379.

use super::compat::TrellisConfig;
use crate::foundation::consts::{DCT_BLOCK_SIZE, JPEG_NATURAL_ORDER};
use wide::f32x4;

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
#[allow(clippy::needless_range_loop)]
pub fn trellis_quantize_block(
    src: &[i32; DCT_BLOCK_SIZE],
    quantized: &mut [i16; DCT_BLOCK_SIZE],
    qtable: &[u16; DCT_BLOCK_SIZE],
    ac_table: &RateTable,
    config: &TrellisConfig,
) {
    // max_coef_bits = data_precision + 2 = 8 + 2 = 10 for 8-bit baseline JPEG.
    const BASELINE_MAX_DC_VAL: i32 = (1 << 10) - 1; // 1023
    trellis_quantize_block_with_max_dc(
        src,
        quantized,
        qtable,
        ac_table,
        config,
        BASELINE_MAX_DC_VAL,
    );
}

/// Internal AC trellis entry point with configurable DC clamp.
///
/// Baseline 8-bit YCbCr/grayscale clamps DC to `1023` (10-bit magnitude), while
/// XYB uses SOF1 (extended sequential/progressive) whose scaled dynamic range
/// requires up to 14-bit DC magnitudes (`16383`). AC coefficients remain
/// clamped to `1023` to fit standard 10-bit JPEG AC size categories.
/// Per-qtable and per-config constants, cached across blocks (bit-exact:
/// identical computations, done once instead of per block).
struct Cache {
    qtable: [u16; DCT_BLOCK_SIZE],
    lambda_tbl: [f32; DCT_BLOCK_SIZE],
    scales: (f32, f32),
    pow: (f32, f32, f32),
}

/// Rates indexed for the vectorized DP: `rev[k][63 - zero_run]` is the exact
/// rate (Huffman code length + value bits + ZRL codes) of coding candidate
/// `k` (value bits `k + 1`) after a run of `zero_run` zeros, or +inf where
/// the original skips the transition (no code assigned). Index 0 is unused.
struct RateLut {
    sizes: [u8; 256],
    rev: [[f32; DCT_BLOCK_SIZE]; 10],
}

impl RateLut {
    fn new(ac_table: &RateTable) -> Self {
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
                // Exact: rate <= 16 + 10 + 3 * 16.
                row[63 - zero_run] = rate as f32;
            }
        }
        Self {
            sizes: *ac_table.sizes(),
            rev,
        }
    }
}

std::thread_local! {
    static RATE_LUTS: core::cell::RefCell<alloc::vec::Vec<RateLut>> = const { core::cell::RefCell::new(alloc::vec::Vec::new()) };
}

std::thread_local! {
    static CACHE: core::cell::RefCell<Option<Cache>> = const { core::cell::RefCell::new(None) };
}

#[allow(clippy::needless_range_loop)]
pub(crate) fn trellis_quantize_block_with_max_dc(
    src: &[i32; DCT_BLOCK_SIZE],
    quantized: &mut [i16; DCT_BLOCK_SIZE],
    qtable: &[u16; DCT_BLOCK_SIZE],
    ac_table: &RateTable,
    config: &TrellisConfig,
    max_dc_val: i32,
) {
    CACHE.with(|cell| {
        let mut slot = cell.borrow_mut();
        let scales = (config.lambda_log_scale1, config.lambda_log_scale2);
        let stale = match slot.as_ref() {
            Some(c) => {
                c.qtable != *qtable
                    || c.scales.0.to_bits() != scales.0.to_bits()
                    || c.scales.1.to_bits() != scales.1.to_bits()
            }
            None => true,
        };
        if stale {
            let mut lambda_tbl = [0.0f32; DCT_BLOCK_SIZE];
            for i in 0..DCT_BLOCK_SIZE {
                let q = qtable[i] as f32;
                lambda_tbl[i] = 1.0 / (q * q);
            }
            let pow = (
                2.0_f32.powf(config.lambda_log_scale1),
                2.0_f32.powf(config.lambda_log_scale2),
                2.0_f32.powf(config.lambda_log_scale1 - 12.0),
            );
            *slot = Some(Cache {
                qtable: *qtable,
                lambda_tbl,
                scales,
                pow,
            });
        }
        let c = slot.as_ref().unwrap();
        RATE_LUTS.with(|luts| {
            let mut luts = luts.borrow_mut();
            let idx = match luts.iter().position(|l| l.sizes == *ac_table.sizes()) {
                Some(i) => i,
                None => {
                    // Few distinct tables per encode (luma/chroma); keep it bounded.
                    if luts.len() >= 8 {
                        luts.remove(0);
                    }
                    luts.push(RateLut::new(ac_table));
                    luts.len() - 1
                }
            };
            quantize(
                src,
                quantized,
                qtable,
                ac_table,
                config,
                max_dc_val,
                &c.lambda_tbl,
                c.pow,
                &luts[idx],
            );
        });
    });
}

#[allow(clippy::needless_range_loop, clippy::too_many_arguments)]
#[inline]
fn quantize(
    src: &[i32; DCT_BLOCK_SIZE],
    quantized: &mut [i16; DCT_BLOCK_SIZE],
    qtable: &[u16; DCT_BLOCK_SIZE],
    ac_table: &RateTable,
    config: &TrellisConfig,
    max_dc_val: i32,
    lambda_tbl: &[f32; DCT_BLOCK_SIZE],
    pow: (f32, f32, f32),
    lut: &RateLut,
) {
    // Calculate block norm from AC coefficients (for adaptive lambda)
    let mut norm: f32 = 0.0;
    for i in 1..DCT_BLOCK_SIZE {
        let c = src[i] as f32;
        norm += c * c;
    }
    norm /= 63.0;

    let lambda = if config.lambda_log_scale2 > 0.0 {
        pow.0 / (pow.1 + norm)
    } else {
        pow.2
    };

    // DC: simple rounding.
    {
        let x = src[0].abs();
        let sign = if src[0] < 0 { -1i16 } else { 1i16 };
        let q = 8 * qtable[0] as i32;
        let qval = ((x + q / 2) / q).min(max_dc_val);
        quantized[0] = (qval as i16) * sign;
    }

    // One pass in zigzag order: magnitudes, steps and rounded quotients,
    // computed once (the original divided twice).
    let mut xs = [0i32; DCT_BLOCK_SIZE];
    let mut qs = [0i32; DCT_BLOCK_SIZE];
    let mut qvals = [0i32; DCT_BLOCK_SIZE];
    let mut nonzero_count = 0i32;
    for i in 1..DCT_BLOCK_SIZE {
        let z = JPEG_NATURAL_ORDER[i] as usize;
        let x = src[z].abs();
        let q = 8 * qtable[z] as i32;
        let qval = (x + q / 2) / q;
        xs[i] = x;
        qs[i] = q;
        qvals[i] = qval;
        nonzero_count += i32::from(qval > 0);
    }
    if nonzero_count == 0 {
        // Every AC coefficient rounds to zero: the DP can only choose zeros.
        for i in 1..DCT_BLOCK_SIZE {
            quantized[JPEG_NATURAL_ORDER[i] as usize] = 0;
        }
        return;
    }
    let (max_lookback, max_candidates) = config.speed_mode.get_limits(nonzero_count);

    let mut accumulated_zero_dist = [0.0f32; DCT_BLOCK_SIZE];
    let mut accumulated_cost = [0.0f32; DCT_BLOCK_SIZE];
    let mut run_start = [0usize; DCT_BLOCK_SIZE];
    // Valid predecessors as structure-of-arrays slots, ascending by position.
    // Slot 0 is j = 0 (after DC): zero distance 0.0 and cost 0.0, exactly what
    // the scalar DP uses for j = 0. Padded to a multiple of the vector width.
    let mut slot_pos = [0u8; DCT_BLOCK_SIZE + 4];
    let mut slot_zd = [0.0f32; DCT_BLOCK_SIZE + 4];
    let mut slot_cost = [0.0f32; DCT_BLOCK_SIZE + 4];
    let mut n_slots = 1usize;
    let mut first_slot = 0usize;
    let lane_offset = f32x4::from([0.0, 16.0, 32.0, 48.0]);

    for i in 1..DCT_BLOCK_SIZE {
        let z = JPEG_NATURAL_ORDER[i] as usize;
        let x = xs[i];
        let sign = if src[z] < 0 { -1i16 } else { 1i16 };
        let q = qs[i];

        let zero_dist = (x as f32).powi(2) * lambda * lambda_tbl[z];
        accumulated_zero_dist[i] = zero_dist + accumulated_zero_dist[i - 1];

        let qval = qvals[i];
        if qval == 0 {
            quantized[z] = 0;
            accumulated_cost[i] = f32::MAX;
            run_start[i] = i - 1;
            continue;
        }
        let qval = qval.min(1023);

        let num_candidates = (jpeg_nbits(qval as i16) as usize).min(max_candidates);
        let mut cand_val = [0i32; 10];
        let mut cand_dist = [0.0f32; 10];
        for k in 0..num_candidates {
            let candidate_val = if k < num_candidates - 1 {
                (2 << k) - 1
            } else {
                qval
            };
            let delta = candidate_val * q - x;
            cand_val[k] = candidate_val;
            cand_dist[k] = (delta as f32).powi(2) * lambda * lambda_tbl[z];
        }

        // Predecessors j >= j_start (positions are ascending; j_start only grows).
        let j_start = i.saturating_sub(max_lookback);
        while first_slot < n_slots && (slot_pos[first_slot] as usize) < j_start {
            first_slot += 1;
        }

        // Vectorized over 4 predecessors at a time. Each lane keeps its own
        // first minimum (strict <, visiting its predecessors ascending and
        // candidates ascending), which with the final reduction below gives
        // exactly the scalar DP's first minimum in (j, k) order. Per lane the
        // cost is evaluated in the scalar order ((rate + dist) + zero_run_dist)
        // + prev_cost, so values are bit-identical.
        let base = DCT_BLOCK_SIZE - i; // base + j == 63 - (i - 1 - j)
        let zd_prev = f32x4::splat(accumulated_zero_dist[i - 1]);
        let mut best = f32x4::splat(f32::MAX);
        let mut best_ak = f32x4::splat(0.0);
        let mut a = first_slot;
        while a < n_slots {
            let lanes = (n_slots - a).min(4);
            let zrd = zd_prev - f32x4::from(<[f32; 4]>::try_from(&slot_zd[a..a + 4]).unwrap());
            let prev = f32x4::from(<[f32; 4]>::try_from(&slot_cost[a..a + 4]).unwrap());
            let mut idx = [0usize; 4];
            for l in 0..4 {
                idx[l] = base + slot_pos[a + l] as usize;
            }
            let ak_base = lane_offset + f32x4::splat((a * 16) as f32);
            for k in 0..num_candidates {
                let row = &lut.rev[k];
                let mut r = [f32::INFINITY; 4];
                for l in 0..lanes {
                    r[l] = row[idx[l]];
                }
                let cost = ((f32x4::from(r) + f32x4::splat(cand_dist[k])) + zrd) + prev;
                let better = cost.simd_lt(best);
                best = better.select(cost, best);
                best_ak = better.select(ak_base + f32x4::splat(k as f32), best_ak);
            }
            a += 4;
        }
        let costs = best.to_array();
        let aks = best_ak.to_array();
        let mut best_cost = f32::MAX;
        let mut best_index = f32::MAX;
        for l in 0..4 {
            if costs[l] < best_cost
                || (costs[l] == best_cost && costs[l] < f32::MAX && aks[l] < best_index)
            {
                best_cost = costs[l];
                best_index = aks[l];
            }
        }

        accumulated_cost[i] = best_cost;
        if best_cost < f32::MAX {
            let ak = best_index as usize;
            let (slot, k) = (ak / 16, ak % 16);
            quantized[z] = (cand_val[k] as i16) * sign;
            run_start[i] = slot_pos[slot] as usize;
        }
        // else: no transition improved on f32::MAX; like the scalar DP, leave
        // quantized[z] and run_start[i] untouched.
        if quantized[z] != 0 {
            slot_pos[n_slots] = i as u8;
            slot_zd[n_slots] = accumulated_zero_dist[i];
            slot_cost[n_slots] = accumulated_cost[i];
            n_slots += 1;
        }
    }

    let eob_cost = {
        let (_, eob_size) = ac_table.get_code(0x00);
        eob_size as f32
    };
    let mut best_cost = accumulated_zero_dist[DCT_BLOCK_SIZE - 1] + eob_cost;
    let mut last_coeff_idx = 0;
    for &i in &slot_pos[1..n_slots] {
        let i = i as usize;
        let tail_zero_dist = accumulated_zero_dist[DCT_BLOCK_SIZE - 1] - accumulated_zero_dist[i];
        let mut cost = accumulated_cost[i] + tail_zero_dist;
        if i < DCT_BLOCK_SIZE - 1 {
            cost += eob_cost;
        }
        if cost < best_cost {
            best_cost = cost;
            last_coeff_idx = i;
        }
    }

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

    // ---- Equivalence with the original (pre-optimization) implementation ----

    /// The implementation before the scalar cleanup, kept verbatim as the
    /// reference: the optimized version must produce identical output.
    #[allow(clippy::needless_range_loop)]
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

    fn random_block(rng: &mut XorShift) -> [i32; DCT_BLOCK_SIZE] {
        // Mix of sparsity levels and magnitudes, like real DCT blocks
        // (scaled by 8, before division), including all-zero AC.
        let density = rng.below(65);
        let scale = [16i64, 128, 1024, 8192][rng.below(4) as usize];
        let mut b = [0i32; DCT_BLOCK_SIZE];
        for (i, v) in b.iter_mut().enumerate() {
            if i == 0 || rng.below(64) < density {
                let mag = rng.below(scale as u64) as i64 / (1 + i as i64 / 8);
                *v = if rng.below(2) == 0 {
                    mag as i32
                } else {
                    -(mag as i32)
                };
            }
        }
        b
    }

    #[test]
    fn optimized_matches_reference_on_random_blocks() {
        let mut rng = XorShift(0x9E37_79B9_7F4A_7C15);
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
        ];
        for level in [0u8, 3, 7, 10] {
            configs.push(TrellisConfig::default().speed_mode(TrellisSpeedMode::Level(level)));
        }
        let tables = [
            RateTable::standard_luma_ac(),
            RateTable::standard_chroma_ac(),
        ];
        for round in 0..20_000 {
            // Change tables/configs between calls to exercise cache invalidation.
            let qt = &qtables[rng.below(qtables.len() as u64) as usize];
            let cfg = &configs[rng.below(configs.len() as u64) as usize];
            let rt = &tables[rng.below(2) as usize];
            let src = random_block(&mut rng);
            let max_dc = if round % 7 == 0 { 16383 } else { 1023 };
            // Same (stale) starting contents for both outputs.
            let garbage: [i16; DCT_BLOCK_SIZE] = core::array::from_fn(|_| rng.below(5) as i16 - 2);
            let (mut a, mut b) = (garbage, garbage);
            trellis_quantize_block_with_max_dc(&src, &mut a, qt, rt, cfg, max_dc);
            reference_quantize(&src, &mut b, qt, rt, cfg, max_dc);
            assert_eq!(a, b, "round {round}: block {src:?}");
        }
    }
}
