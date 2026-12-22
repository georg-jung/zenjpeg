//! DC coefficient trellis optimization.
//!
//! Optimizes DC coefficients across multiple blocks using dynamic programming.
//! DC trellis explores multiple candidate values for each block's DC coefficient
//! and finds the optimal path that minimizes rate + distortion.
//!
//! Ported from mozjpeg jcdctmgr.c DC trellis optimization.

use crate::foundation::consts::DCT_BLOCK_SIZE;
use archmage::prelude::*;
use magetypes::simd::generic::f32x4 as GenericF32x4;

use super::ac::jpeg_nbits;
use super::rate::RateTable;

/// Maximum number of DC trellis candidates
const DC_TRELLIS_MAX_CANDIDATES: usize = 9;

/// Calculate number of DC trellis candidates based on quantization value.
/// Higher qualities (smaller quant values) can tolerate more candidates.
fn get_num_dc_trellis_candidates(dc_quantval: u16) -> usize {
    let candidates = (2 + 60 / dc_quantval as usize) | 1; // Force odd
    candidates.min(DC_TRELLIS_MAX_CANDIDATES)
}

/// Optimize DC coefficients across multiple blocks using dynamic programming.
///
/// DC trellis explores multiple candidate values for each block's DC coefficient
/// and uses DP to find the optimal path that minimizes rate + distortion.
///
/// # Arguments
/// * `raw_dct_blocks` - Raw DCT coefficients for all blocks (scaled by 8)
/// * `quantized_blocks` - Output quantized blocks (DC values will be updated)
/// * `dc_quantval` - DC quantization value
/// * `dc_table` - Rate table for DC coefficients
/// * `last_dc` - Previous DC value for differential encoding
/// * `lambda_log_scale1` - Lambda scale parameter 1
/// * `lambda_log_scale2` - Lambda scale parameter 2
///
/// # Returns
/// The final DC value (for next component's last_dc)
pub fn dc_trellis_optimize(
    raw_dct_blocks: &[[i32; DCT_BLOCK_SIZE]],
    quantized_blocks: &mut [[i16; DCT_BLOCK_SIZE]],
    dc_quantval: u16,
    dc_table: &RateTable,
    last_dc: i16,
    lambda_log_scale1: f32,
    lambda_log_scale2: f32,
) -> i16 {
    let indices: Vec<usize> = (0..raw_dct_blocks.len()).collect();
    dc_trellis_optimize_indexed(
        raw_dct_blocks,
        quantized_blocks,
        &indices,
        dc_quantval,
        dc_table,
        last_dc,
        lambda_log_scale1,
        lambda_log_scale2,
        0.0,
        None,
    )
}

/// DC trellis optimization with explicit block indices.
///
/// This allows processing blocks in any order (e.g., row order for proper
/// C mozjpeg parity) while they may be stored in a different order.
///
/// # Arguments
/// * `raw_dct_blocks` - All raw DCT blocks (may be in any storage order)
/// * `quantized_blocks` - All quantized blocks (same storage order as raw_dct_blocks)
/// * `indices` - Indices into the block arrays specifying processing order
/// * `delta_dc_weight` - Weight for vertical DC gradient consideration (0.0 = disabled)
/// * `above_row_data` - Raw and quantized DC values from the row above
/// * Other arguments same as `dc_trellis_optimize`
#[allow(clippy::too_many_arguments)]
#[allow(clippy::needless_range_loop)]
pub fn dc_trellis_optimize_indexed(
    raw_dct_blocks: &[[i32; DCT_BLOCK_SIZE]],
    quantized_blocks: &mut [[i16; DCT_BLOCK_SIZE]],
    indices: &[usize],
    dc_quantval: u16,
    dc_table: &RateTable,
    last_dc: i16,
    lambda_log_scale1: f32,
    lambda_log_scale2: f32,
    delta_dc_weight: f32,
    above_row_data: Option<(&[i32], &[i16])>,
) -> i16 {
    let num_blocks = indices.len();
    if num_blocks == 0 {
        return last_dc;
    }

    let num_candidates = get_num_dc_trellis_candidates(dc_quantval);
    let q = 8 * dc_quantval as i32;

    // Lambda weight for DC coefficient: 1/q^2
    let lambda_dc_weight = 1.0 / (dc_quantval as f32 * dc_quantval as f32);

    // Storage for DP
    let mut accumulated_dc_cost = vec![vec![0.0f32; num_blocks]; num_candidates];
    let mut dc_cost_backtrack = vec![vec![0usize; num_blocks]; num_candidates];
    let mut dc_candidate = vec![vec![0i16; num_blocks]; num_candidates];

    for bi in 0..num_blocks {
        let block_idx = indices[bi];
        let raw_dc = raw_dct_blocks[block_idx][0];
        let x = raw_dc.abs();
        let sign = if raw_dc < 0 { -1i16 } else { 1i16 };

        // Calculate lambda for this block
        let mut norm: f32 = 0.0;
        for i in 1..DCT_BLOCK_SIZE {
            let c = raw_dct_blocks[block_idx][i] as f32;
            norm += c * c;
        }
        norm /= 63.0;

        let lambda = if lambda_log_scale2 > 0.0 {
            let scale1 = 2.0_f32.powf(lambda_log_scale1);
            let scale2 = 2.0_f32.powf(lambda_log_scale2);
            scale1 / (scale2 + norm)
        } else {
            2.0_f32.powf(lambda_log_scale1 - 12.0)
        };
        let lambda_dc = lambda * lambda_dc_weight;

        // Rounded quantized value
        let qval = (x + q / 2) / q;

        // Generate candidates centered around qval
        let half_candidates = (num_candidates / 2) as i32;

        for k in 0..num_candidates {
            let candidate_offset = k as i32 - half_candidates;
            let mut candidate_val = qval + candidate_offset;

            // Clamp to valid range (10 bits for 8-bit JPEG)
            candidate_val = candidate_val.clamp(-(1 << 10) + 1, (1 << 10) - 1);

            // Distortion from this candidate
            let delta = candidate_val * q - x;
            let mut candidate_dist = (delta as f32).powi(2) * lambda_dc;

            // Store the signed candidate value
            dc_candidate[k][bi] = (candidate_val as i16) * sign;

            // Take into account DC differences with row above
            if delta_dc_weight > 0.0
                && let Some((raw_dc_above, quantized_dc_above)) = above_row_data
            {
                let dc_above_orig = raw_dc_above[bi];
                let dc_above_recon = quantized_dc_above[bi] as i32 * q;
                let dc_orig = raw_dct_blocks[block_idx][0];
                let dc_recon = dc_candidate[k][bi] as i32 * q;
                let vdelta = (dc_above_orig - dc_orig) - (dc_above_recon - dc_recon);
                let vertical_dist = (vdelta as f32).powi(2) * lambda_dc;
                candidate_dist += delta_dc_weight * (vertical_dist - candidate_dist);
            }

            if bi == 0 {
                // First block: cost is based on difference from last_dc
                let dc_delta = dc_candidate[k][bi] - last_dc;
                let bits = jpeg_nbits(dc_delta);
                let (_, code_size) = dc_table.get_code(bits);
                let rate = if code_size > 0 {
                    bits as usize + code_size as usize
                } else {
                    bits as usize * 2 + 1
                };
                accumulated_dc_cost[k][0] = rate as f32 + candidate_dist;
                dc_cost_backtrack[k][0] = 0;
            } else {
                // Subsequent blocks: try all previous candidates
                let mut best_cost = f32::MAX;
                let mut best_prev = 0;

                for l in 0..num_candidates {
                    let dc_delta = dc_candidate[k][bi] - dc_candidate[l][bi - 1];
                    let bits = jpeg_nbits(dc_delta);
                    let (_, code_size) = dc_table.get_code(bits);
                    let rate = if code_size > 0 {
                        bits as usize + code_size as usize
                    } else {
                        bits as usize * 2 + 1
                    };
                    let cost = rate as f32 + candidate_dist + accumulated_dc_cost[l][bi - 1];

                    if cost < best_cost {
                        best_cost = cost;
                        best_prev = l;
                    }
                }

                accumulated_dc_cost[k][bi] = best_cost;
                dc_cost_backtrack[k][bi] = best_prev;
            }
        }
    }

    // Find the best final candidate
    let mut best_final = 0;
    for k in 1..num_candidates {
        if accumulated_dc_cost[k][num_blocks - 1] < accumulated_dc_cost[best_final][num_blocks - 1]
        {
            best_final = k;
        }
    }

    // Backtrack to assign optimal DC values
    let mut k = best_final;
    for bi in (0..num_blocks).rev() {
        let block_idx = indices[bi];
        quantized_blocks[block_idx][0] = dc_candidate[k][bi];
        if bi > 0 {
            k = dc_cost_backtrack[k][bi];
        }
    }

    dc_candidate[best_final][num_blocks - 1]
}

/// Reusable flat DP scratch buffers for zero-copy row-by-row DC trellis.
pub(crate) struct DcTrellisScratch {
    backtrack: Vec<[u8; DC_TRELLIS_MAX_CANDIDATES]>,
    candidate: Vec<[i16; DC_TRELLIS_MAX_CANDIDATES]>,
}

impl DcTrellisScratch {
    pub(crate) fn new() -> Self {
        Self {
            backtrack: Vec::new(),
            candidate: Vec::new(),
        }
    }

    fn ensure_len(&mut self, len: usize) -> crate::error::Result<()> {
        fn grow<T: Copy + Default>(
            v: &mut Vec<T>,
            len: usize,
            what: &'static str,
        ) -> crate::error::Result<()> {
            if v.len() < len {
                v.try_reserve_exact(len - v.len()).map_err(|_| {
                    crate::error::Error::allocation_failed(len * core::mem::size_of::<T>(), what)
                })?;
                v.resize(len, T::default());
            }
            Ok(())
        }
        grow(&mut self.backtrack, len, "dc trellis backtrack")?;
        grow(&mut self.candidate, len, "dc trellis cand")
    }
}

/// Zero-copy DC trellis optimization over one contiguous row of quantized blocks.
///
/// Directly updates `blocks_row[bi][0]` in-place (DC sits at index 0 in both
/// zigzag and natural order), eliminating the 384 B/block full-image raw+natural
/// copy previously allocated in `strip::dc_trellis_channel_row_by_row`.
///
/// Uses `norm = 0.0` (`lambda = 2^scale1 / 2^scale2`) intentionally: empirical
/// evaluation across YCbCr 4:2:0, 4:4:4, and XYB showed that substituting real
/// AC block norm into DC trellis reduces `lambda_dc` on edges and regresses
/// Butteraugli p3 (+1.05% on 4:4:4, +2.11% on XYB).
#[allow(clippy::too_many_arguments)]
pub(crate) fn dc_trellis_optimize_row_direct(
    dc_raw_row: &[i32],
    blocks_row: &mut [[i16; DCT_BLOCK_SIZE]],
    dc_quantval: u16,
    dc_table: &RateTable,
    last_dc: i16,
    lambda_log_scale1: f32,
    lambda_log_scale2: f32,
    delta_dc_weight: f32,
    above_row_data: Option<(&[i32], &[i16])>,
    max_dc_val: i32,
    scratch: &mut DcTrellisScratch,
) -> crate::error::Result<i16> {
    let num_blocks = blocks_row.len().min(dc_raw_row.len());
    if num_blocks == 0 {
        return Ok(last_dc);
    }

    scratch.ensure_len(num_blocks)?;
    let params = DcRowParams::new(
        dc_quantval,
        dc_table,
        last_dc,
        (lambda_log_scale1, lambda_log_scale2),
        delta_dc_weight,
        above_row_data,
        max_dc_val,
    );
    Ok(incant!(dc_row_impl(
        &dc_raw_row[..num_blocks],
        &mut blocks_row[..num_blocks],
        &params,
        &mut scratch.candidate[..num_blocks],
        &mut scratch.backtrack[..num_blocks]
    )))
}

/// Everything `dc_row_impl` needs that is constant along a row.
struct DcRowParams<'a> {
    /// Quantization step at the raw DC scale.
    q: i32,
    num_candidates: usize,
    lambda_dc: f32,
    rate_by_bits: [f32; 16],
    last_dc: i16,
    max_dc_val: i32,
    delta_dc_weight: f32,
    above_row_data: Option<(&'a [i32], &'a [i16])>,
}

impl<'a> DcRowParams<'a> {
    fn new(
        dc_quantval: u16,
        dc_table: &RateTable,
        last_dc: i16,
        (lambda_log_scale1, lambda_log_scale2): (f32, f32),
        delta_dc_weight: f32,
        above_row_data: Option<(&'a [i32], &'a [i16])>,
        max_dc_val: i32,
    ) -> Self {
        let lambda_dc_weight = 1.0 / (dc_quantval as f32 * dc_quantval as f32);
        // Constant per-row lambda (norm = 0.0; see `dc_trellis_optimize_row_direct`).
        let lambda = if lambda_log_scale2 > 0.0 {
            let scale1 = 2.0_f32.powf(lambda_log_scale1);
            let scale2 = 2.0_f32.powf(lambda_log_scale2);
            scale1 / scale2
        } else {
            2.0_f32.powf(lambda_log_scale1 - 12.0)
        };

        // Precompute DC bit-category -> total bit cost (Huffman length + category value bits).
        let mut rate_by_bits = [0.0f32; 16];
        for bits in 0..16u8 {
            let (_, code_size) = dc_table.get_code(bits);
            let rate = if code_size > 0 {
                bits as usize + code_size as usize
            } else {
                bits as usize * 2 + 1
            };
            rate_by_bits[bits as usize] = rate as f32;
        }

        Self {
            q: 8 * i32::from(dc_quantval),
            num_candidates: get_num_dc_trellis_candidates(dc_quantval),
            lambda_dc: lambda * lambda_dc_weight,
            rate_by_bits,
            last_dc,
            max_dc_val,
            delta_dc_weight,
            above_row_data,
        }
    }
}

/// Candidates rounded up to whole vectors.
const DC_LANES: usize = DC_TRELLIS_MAX_CANDIDATES.next_multiple_of(4);

/// The Viterbi recursion of [`dc_trellis_optimize_row_direct`], four
/// candidates of the current block per step.
///
/// The candidates of a block are consecutive integers `sign * (qval + k -
/// half)`, so for candidate `k` and predecessor `l` the DC difference only
/// depends on `k - l` (or on `k + l`, when the signs differ): `2n - 1` rates
/// cover all `n * n` transitions, and those of one `l` are contiguous in `k`.
/// Predecessors are visited in ascending order and replaced only by a strictly
/// smaller cost, so ties resolve to the first one as in the scalar DP.
#[magetypes(v3, neon, wasm128, scalar)]
#[inline(always)]
fn dc_row_impl(
    token: Token,
    dc_raw_row: &[i32],
    blocks_row: &mut [[i16; DCT_BLOCK_SIZE]],
    p: &DcRowParams<'_>,
    candidate: &mut [[i16; DC_TRELLIS_MAX_CANDIDATES]],
    backtrack: &mut [[u8; DC_TRELLIS_MAX_CANDIDATES]],
) -> i16 {
    #[allow(non_camel_case_types)]
    type f32x4 = GenericF32x4<Token>;

    let n = p.num_candidates.min(DC_TRELLIS_MAX_CANDIDATES);
    let half_candidates = (n / 2) as i32;
    let rate = |a: i16, b: i16| p.rate_by_bits[jpeg_nbits(a.wrapping_sub(b)) as usize];

    let mut costs = [0.0f32; DC_LANES];
    // The previous block's candidates: their sign, and whether they are
    // consecutive (none was clamped).
    let mut prev_sign = 1i16;
    let mut prev_consecutive = false;

    for (bi, &raw_dc) in dc_raw_row.iter().enumerate() {
        let x = raw_dc.abs();
        let sign = if raw_dc < 0 { -1i16 } else { 1i16 };
        let qval = (x + p.q / 2) / p.q;
        let consecutive = qval.unsigned_abs() + half_candidates as u32 <= p.max_dc_val as u32;

        let mut cand = [0i16; DC_TRELLIS_MAX_CANDIDATES];
        let mut dist = [0.0f32; DC_LANES];
        for k in 0..DC_TRELLIS_MAX_CANDIDATES {
            let candidate_val =
                (qval + (k as i32 - half_candidates)).clamp(-p.max_dc_val, p.max_dc_val);
            let delta = candidate_val.wrapping_mul(p.q).wrapping_sub(x);
            dist[k] = (delta as f32).powi(2) * p.lambda_dc;
            cand[k] = (candidate_val as i16) * sign;
        }
        if p.delta_dc_weight > 0.0
            && let Some((raw_dc_above, quantized_dc_above)) = p.above_row_data
        {
            let dc_above_orig = raw_dc_above[bi];
            let dc_above_recon = i32::from(quantized_dc_above[bi]) * p.q;
            for (dist, &cand) in dist.iter_mut().zip(&cand[..n]) {
                let dc_recon = i32::from(cand) * p.q;
                let vdelta = (dc_above_orig - raw_dc) - (dc_above_recon - dc_recon);
                let vertical_dist = (vdelta as f32).powi(2) * p.lambda_dc;
                *dist += p.delta_dc_weight * (vertical_dist - *dist);
            }
        }

        let mut best = [f32::MAX; DC_LANES];
        let mut best_prev = [0u8; DC_TRELLIS_MAX_CANDIDATES];
        if bi == 0 {
            for k in 0..n {
                best[k] = rate(cand[k], p.last_dc);
            }
        } else if consecutive && prev_consecutive {
            let prev = &candidate[bi - 1];
            // rates[start(l) + k] is the rate of the step from l to k.
            let mut rates = [0.0f32; 2 * DC_LANES];
            let same_sign = sign == prev_sign;
            if same_sign {
                // k - l from -(n - 1) to n - 1.
                for (m, r) in rates[..n - 1].iter_mut().enumerate() {
                    *r = rate(cand[0], prev[n - 1 - m]);
                }
                for k in 0..n {
                    rates[n - 1 + k] = rate(cand[k], prev[0]);
                }
            } else {
                // k + l from 0 to 2 * (n - 1).
                for k in 0..n {
                    rates[k] = rate(cand[k], prev[0]);
                }
                for l in 1..n {
                    rates[n - 1 + l] = rate(cand[n - 1], prev[l]);
                }
            }
            for v in 0..n.div_ceil(4) {
                let mut best_v = f32x4::splat_t(token, f32::MAX);
                let mut best_l = f32x4::zero_t(token);
                for l in 0..n {
                    let start = if same_sign { n - 1 - l } else { l };
                    let cost = f32x4::from_slice_t(token, &rates[start + 4 * v..])
                        + f32x4::splat_t(token, costs[l]);
                    let better = cost.simd_lt(best_v);
                    best_v = f32x4::blend(better, cost, best_v);
                    best_l = f32x4::blend(better, f32x4::splat_t(token, l as f32), best_l);
                }
                best[4 * v..4 * v + 4].copy_from_slice(&best_v.to_array());
                for (b, l) in best_prev[4 * v..].iter_mut().zip(best_l.to_array()) {
                    *b = l as u8;
                }
            }
        } else {
            let prev = &candidate[bi - 1];
            for k in 0..n {
                for l in 0..n {
                    let cost = rate(cand[k], prev[l]) + costs[l];
                    if cost < best[k] {
                        best[k] = cost;
                        best_prev[k] = l as u8;
                    }
                }
            }
        }

        for k in 0..DC_LANES {
            costs[k] = best[k] + dist[k];
        }
        candidate[bi] = cand;
        backtrack[bi] = best_prev;
        prev_sign = sign;
        prev_consecutive = consecutive;
    }

    let mut k = 0;
    for i in 1..n {
        if costs[i] < costs[k] {
            k = i;
        }
    }
    let last_dc = candidate[candidate.len() - 1][k];
    for bi in (0..blocks_row.len()).rev() {
        blocks_row[bi][0] = candidate[bi][k];
        k = backtrack[bi][k] as usize;
    }
    last_dc
}

/// Quantize a block with simple rounding (no trellis optimization).
///
/// Used when trellis is disabled.
/// Note: Input should be raw DCT output (scaled by 8).
pub fn simple_quantize_block(
    src: &[i32; DCT_BLOCK_SIZE],
    quantized: &mut [i16; DCT_BLOCK_SIZE],
    qtable: &[u16; DCT_BLOCK_SIZE],
) {
    const MAX_COEF_VAL: i32 = (1 << 10) - 1; // 1023
    for i in 0..DCT_BLOCK_SIZE {
        let x = src[i];
        let q = 8 * qtable[i] as i32;
        let sign = if x < 0 { -1 } else { 1 };
        let qval = ((x.abs() + q / 2) / q).min(MAX_COEF_VAL);
        quantized[i] = (sign * qval) as i16;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scratch_reports_failed_allocations() {
        let len = usize::MAX / core::mem::size_of::<[i16; DC_TRELLIS_MAX_CANDIDATES]>();
        assert!(DcTrellisScratch::new().ensure_len(len).is_err());
    }

    fn create_dc_table() -> RateTable {
        RateTable::standard_luma_dc()
    }

    fn create_qtable() -> [u16; DCT_BLOCK_SIZE] {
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
    fn test_simple_quantize_block() {
        let qtable = create_qtable();
        let mut src = [0i32; DCT_BLOCK_SIZE];
        src[0] = 1000 * 8;
        src[1] = 100 * 8;

        let mut quantized = [0i16; DCT_BLOCK_SIZE];
        simple_quantize_block(&src, &mut quantized, &qtable);

        assert_eq!(quantized[0], 63); // 1000 / 16 = 62.5 -> 63
        assert!(quantized[1] > 0);
    }

    #[test]
    fn test_simple_quantize_negative() {
        let qtable = create_qtable();
        let mut src = [0i32; DCT_BLOCK_SIZE];
        src[0] = -1000 * 8;
        src[1] = -100 * 8;

        let mut quantized = [0i16; DCT_BLOCK_SIZE];
        simple_quantize_block(&src, &mut quantized, &qtable);

        assert!(quantized[0] < 0);
        assert!(quantized[1] < 0);
    }

    #[test]
    fn test_dc_trellis_single_block() {
        let dc_table = create_dc_table();
        let qtable = create_qtable();

        let mut raw = [[0i32; DCT_BLOCK_SIZE]; 1];
        raw[0][0] = 500 * 8 * qtable[0] as i32; // Scale appropriately
        let mut quantized = [[0i16; DCT_BLOCK_SIZE]; 1];
        simple_quantize_block(&raw[0], &mut quantized[0], &qtable);

        let last_dc =
            dc_trellis_optimize(&raw, &mut quantized, qtable[0], &dc_table, 0, 14.75, 16.5);

        // Should produce a valid DC value
        assert!(quantized[0][0].unsigned_abs() <= 1023);
        let _ = last_dc;
    }

    #[test]
    fn test_dc_trellis_chain() {
        let dc_table = create_dc_table();
        let qtable = create_qtable();

        let num_blocks = 8;
        let mut raw = vec![[0i32; DCT_BLOCK_SIZE]; num_blocks];
        for (i, block) in raw.iter_mut().enumerate() {
            block[0] = ((i as i32 + 1) * 200) * 8;
            block[1] = 50 * 8;
        }

        let mut quantized = vec![[0i16; DCT_BLOCK_SIZE]; num_blocks];
        for (i, block) in raw.iter().enumerate() {
            simple_quantize_block(block, &mut quantized[i], &qtable);
        }

        let last_dc =
            dc_trellis_optimize(&raw, &mut quantized, qtable[0], &dc_table, 0, 14.75, 16.5);

        // All DC values should be valid
        for block in &quantized {
            assert!(block[0].unsigned_abs() <= 1023);
        }
        let _ = last_dc;
    }

    #[test]
    fn test_dc_trellis_empty_blocks() {
        let dc_table = create_dc_table();
        let raw: &[[i32; DCT_BLOCK_SIZE]] = &[];
        let quantized: &mut [[i16; DCT_BLOCK_SIZE]] = &mut [];

        let last_dc = dc_trellis_optimize(raw, quantized, 16, &dc_table, 42, 14.75, 16.5);
        assert_eq!(last_dc, 42); // Should return input last_dc
    }

    #[test]
    fn test_delta_dc_weight_zero_matches_baseline() {
        let dc_table = create_dc_table();
        let qtable = create_qtable();
        let dc_quantval = qtable[0];
        let num_cols = 4;

        let mut raw_blocks = Vec::new();
        for row in 0..2 {
            for col in 0..num_cols {
                let mut block = [0i32; DCT_BLOCK_SIZE];
                block[0] = ((row * num_cols + col) as i32 * 300 + 100) * 8;
                raw_blocks.push(block);
            }
        }

        // Baseline with weight=0.0 and fake above data
        let mut quantized_baseline = vec![[0i16; DCT_BLOCK_SIZE]; raw_blocks.len()];
        for (i, block) in raw_blocks.iter().enumerate() {
            simple_quantize_block(block, &mut quantized_baseline[i], &qtable);
        }
        let indices_row0: Vec<usize> = (0..num_cols).collect();
        let indices_row1: Vec<usize> = (num_cols..2 * num_cols).collect();

        let last_dc = dc_trellis_optimize_indexed(
            &raw_blocks,
            &mut quantized_baseline,
            &indices_row0,
            dc_quantval,
            &dc_table,
            0,
            14.75,
            16.0,
            0.0,
            None,
        );
        let fake_above_raw = vec![999i32; num_cols];
        let fake_above_quant = vec![99i16; num_cols];
        dc_trellis_optimize_indexed(
            &raw_blocks,
            &mut quantized_baseline,
            &indices_row1,
            dc_quantval,
            &dc_table,
            last_dc,
            14.75,
            16.0,
            0.0,
            Some((&fake_above_raw, &fake_above_quant)),
        );

        // Comparison with None above data
        let mut quantized_no_above = vec![[0i16; DCT_BLOCK_SIZE]; raw_blocks.len()];
        for (i, block) in raw_blocks.iter().enumerate() {
            simple_quantize_block(block, &mut quantized_no_above[i], &qtable);
        }
        let last_dc2 = dc_trellis_optimize_indexed(
            &raw_blocks,
            &mut quantized_no_above,
            &indices_row0,
            dc_quantval,
            &dc_table,
            0,
            14.75,
            16.0,
            0.0,
            None,
        );
        dc_trellis_optimize_indexed(
            &raw_blocks,
            &mut quantized_no_above,
            &indices_row1,
            dc_quantval,
            &dc_table,
            last_dc2,
            14.75,
            16.0,
            0.0,
            None,
        );

        for i in 0..raw_blocks.len() {
            assert_eq!(
                quantized_baseline[i], quantized_no_above[i],
                "Block {} differs with delta_dc_weight=0.0",
                i
            );
        }
    }

    #[test]
    fn test_get_num_dc_trellis_candidates() {
        // High quality (small quant) = more candidates
        assert!(get_num_dc_trellis_candidates(1) >= 5);
        // Low quality (large quant) = fewer candidates
        assert!(get_num_dc_trellis_candidates(100) >= 2);
        // Never exceeds max
        assert!(get_num_dc_trellis_candidates(1) <= DC_TRELLIS_MAX_CANDIDATES);
        // Always odd
        for q in [1, 2, 4, 8, 16, 32, 64, 128] {
            let n = get_num_dc_trellis_candidates(q);
            assert_eq!(n % 2, 1, "Candidates should be odd for q={}", q);
        }
    }

    #[test]
    fn test_dc_trellis_row_direct_matches_indexed_and_preserves_ac() {
        let dc_table = create_dc_table();
        let dc_quantval = 16u16;
        let blocks_w = 12usize;
        let blocks_h = 4usize;
        let n = blocks_w * blocks_h;

        let mut dc_raw = Vec::with_capacity(n);
        let mut raw_blocks = Vec::with_capacity(n);
        let mut blocks_ref = Vec::with_capacity(n);
        let mut blocks_direct = Vec::with_capacity(n);

        for i in 0..n {
            let dc = (((i as i32 * 317) % 1900) - 950) * 8;
            dc_raw.push(dc);
            let mut rb = [0i32; DCT_BLOCK_SIZE];
            rb[0] = dc;
            raw_blocks.push(rb);

            let mut blk = [0i16; DCT_BLOCK_SIZE];
            for k in 1..DCT_BLOCK_SIZE {
                blk[k] = ((i + k) % 17) as i16 - 8;
            }
            blocks_ref.push(blk);
            blocks_direct.push(blk);
        }

        for delta_w in [0.0f32, 0.5f32] {
            let mut ref_b = blocks_ref.clone();
            let mut dir_b = blocks_direct.clone();

            let mut last_ref = 0i16;
            let mut last_dir = 0i16;
            let mut above_raw_ref = vec![0i32; blocks_w];
            let mut above_q_ref = vec![0i16; blocks_w];
            let mut above_raw_dir = vec![0i32; blocks_w];
            let mut above_q_dir = vec![0i16; blocks_w];
            let mut scratch = DcTrellisScratch::new();

            for row in 0..blocks_h {
                let s = row * blocks_w;
                let e = s + blocks_w;
                let indices: Vec<usize> = (s..e).collect();
                let above_ref = (delta_w > 0.0 && row > 0)
                    .then_some((above_raw_ref.as_slice(), above_q_ref.as_slice()));
                let above_dir = (delta_w > 0.0 && row > 0)
                    .then_some((above_raw_dir.as_slice(), above_q_dir.as_slice()));

                last_ref = dc_trellis_optimize_indexed(
                    &raw_blocks,
                    &mut ref_b,
                    &indices,
                    dc_quantval,
                    &dc_table,
                    last_ref,
                    14.75,
                    16.5,
                    delta_w,
                    above_ref,
                );
                last_dir = dc_trellis_optimize_row_direct(
                    &dc_raw[s..e],
                    &mut dir_b[s..e],
                    dc_quantval,
                    &dc_table,
                    last_dir,
                    14.75,
                    16.5,
                    delta_w,
                    above_dir,
                    1023,
                    &mut scratch,
                )
                .unwrap();

                assert_eq!(last_ref, last_dir, "last_dc mismatch delta_w={delta_w}");
                for col in 0..blocks_w {
                    above_raw_ref[col] = dc_raw[s + col];
                    above_q_ref[col] = ref_b[s + col][0];
                    above_raw_dir[col] = dc_raw[s + col];
                    above_q_dir[col] = dir_b[s + col][0];
                }
            }
            assert_eq!(ref_b, dir_b, "blocks mismatch delta_w={delta_w}");
        }
    }

    #[test]
    fn test_dc_trellis_row_direct_allows_xyb_extended_dc() {
        let dc_table = create_dc_table();
        let dc_quantval = 1u16;
        // Raw DC corresponding to quantized level 2048 (> baseline 1023 clamp).
        let dc_raw = [2048 * 8, -2048 * 8];
        let mut blocks = [[0i16; DCT_BLOCK_SIZE]; 2];
        let mut scratch = DcTrellisScratch::new();
        dc_trellis_optimize_row_direct(
            &dc_raw,
            &mut blocks,
            dc_quantval,
            &dc_table,
            0,
            14.75,
            16.5,
            0.0,
            None,
            16383,
            &mut scratch,
        )
        .unwrap();
        assert!(
            blocks[0][0] > 2000,
            "XYB DC should not clamp to 1023, got {}",
            blocks[0][0]
        );
        assert!(
            blocks[1][0] < -2000,
            "Negative XYB DC should not clamp to -1023, got {}",
            blocks[1][0]
        );
    }

    /// The scalar DP that `dc_row_impl` replaced, as the reference.
    #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    fn scalar_row(
        dc_raw_row: &[i32],
        blocks_row: &mut [[i16; DCT_BLOCK_SIZE]],
        dc_quantval: u16,
        dc_table: &RateTable,
        last_dc: i16,
        lambda_log_scale1: f32,
        lambda_log_scale2: f32,
        delta_dc_weight: f32,
        above_row_data: Option<(&[i32], &[i16])>,
        max_dc_val: i32,
    ) -> i16 {
        let num_blocks = blocks_row.len().min(dc_raw_row.len());
        if num_blocks == 0 {
            return last_dc;
        }

        let num_candidates = get_num_dc_trellis_candidates(dc_quantval);
        let q = 8 * dc_quantval as i32;
        let lambda_dc_weight = 1.0 / (dc_quantval as f32 * dc_quantval as f32);

        // Constant per-row lambda (norm = 0.0; see doc comment above).
        let lambda = if lambda_log_scale2 > 0.0 {
            let scale1 = 2.0_f32.powf(lambda_log_scale1);
            let scale2 = 2.0_f32.powf(lambda_log_scale2);
            scale1 / scale2
        } else {
            2.0_f32.powf(lambda_log_scale1 - 12.0)
        };
        let lambda_dc = lambda * lambda_dc_weight;

        let mut acc_cost = vec![0.0f32; num_candidates * num_blocks];
        let mut backtrack = vec![0usize; num_candidates * num_blocks];
        let mut candidate = vec![0i16; num_candidates * num_blocks];

        let half_candidates = (num_candidates / 2) as i32;
        let min_dc_val = -max_dc_val;

        // Precompute DC bit-category -> total bit cost (Huffman length + category value bits).
        let mut rate_by_bits = [0.0f32; 16];
        for bits in 0..16u8 {
            let (_, code_size) = dc_table.get_code(bits);
            let rate = if code_size > 0 {
                bits as usize + code_size as usize
            } else {
                bits as usize * 2 + 1
            };
            rate_by_bits[bits as usize] = rate as f32;
        }

        // Store candidate/acc_cost in [bi * num_candidates + k] order so the inner `l`
        // loop reads contiguous prev_cand / prev_cost entries for `bi - 1`.
        for bi in 0..num_blocks {
            let raw_dc = dc_raw_row[bi];
            let x = raw_dc.abs();
            let sign = if raw_dc < 0 { -1i16 } else { 1i16 };
            let qval = (x + q / 2) / q;
            let row_base = bi * num_candidates;
            let prev_base = row_base.wrapping_sub(num_candidates);

            for k in 0..num_candidates {
                let candidate_offset = k as i32 - half_candidates;
                let candidate_val = (qval + candidate_offset).clamp(min_dc_val, max_dc_val);
                let delta = candidate_val * q - x;
                let mut candidate_dist = (delta as f32).powi(2) * lambda_dc;

                let cand_signed = (candidate_val as i16) * sign;
                let idx = row_base + k;
                candidate[idx] = cand_signed;

                if delta_dc_weight > 0.0
                    && let Some((raw_dc_above, quantized_dc_above)) = above_row_data
                {
                    let dc_above_orig = raw_dc_above[bi];
                    let dc_above_recon = quantized_dc_above[bi] as i32 * q;
                    let dc_recon = cand_signed as i32 * q;
                    let vdelta = (dc_above_orig - raw_dc) - (dc_above_recon - dc_recon);
                    let vertical_dist = (vdelta as f32).powi(2) * lambda_dc;
                    candidate_dist += delta_dc_weight * (vertical_dist - candidate_dist);
                }

                if bi == 0 {
                    let dc_delta = cand_signed.wrapping_sub(last_dc);
                    let bits = jpeg_nbits(dc_delta) as usize;
                    acc_cost[idx] = rate_by_bits[bits] + candidate_dist;
                    backtrack[idx] = 0;
                } else {
                    let mut best_cost = f32::MAX;
                    let mut best_prev = 0;
                    let prev_cands = &candidate[prev_base..prev_base + num_candidates];
                    let prev_costs = &acc_cost[prev_base..prev_base + num_candidates];

                    for l in 0..num_candidates {
                        let dc_delta = cand_signed.wrapping_sub(prev_cands[l]);
                        let bits = jpeg_nbits(dc_delta) as usize;
                        let cost = rate_by_bits[bits] + prev_costs[l];
                        if cost < best_cost {
                            best_cost = cost;
                            best_prev = l;
                        }
                    }

                    acc_cost[idx] = best_cost + candidate_dist;
                    backtrack[idx] = best_prev;
                }
            }
        }

        let last_base = (num_blocks - 1) * num_candidates;
        let mut best_final = 0;
        for k in 1..num_candidates {
            if acc_cost[last_base + k] < acc_cost[last_base + best_final] {
                best_final = k;
            }
        }

        let mut k = best_final;
        for bi in (0..num_blocks).rev() {
            let idx = bi * num_candidates + k;
            blocks_row[bi][0] = candidate[idx];
            if bi > 0 {
                k = backtrack[idx];
            }
        }

        candidate[last_base + best_final]
    }

    /// The dispatched tier and the scalar tier (called directly, without
    /// toggling SIMD process-wide) decide like the scalar DP on random rows:
    /// smooth and jumpy DC, sign changes, clamped candidates, every candidate count, vertical
    /// weights, dyadic lambdas (exact cost ties) and missing rate codes.
    #[test]
    fn row_direct_matches_scalar() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut below = |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % n
        };
        let mut few_codes = [0u8; 16];
        few_codes[2] = 4;
        let tables = [
            RateTable::standard_luma_dc(),
            RateTable::standard_chroma_dc(),
            RateTable::from_bits_values(&few_codes, &[0, 1, 2, 3]),
        ];
        let mut scratch = DcTrellisScratch::new();
        for round in 0..4000 {
            let quant = [1u16, 2, 3, 5, 8, 10, 12, 16, 20, 40, 61, 255][below(12) as usize];
            let max_dc = [1023, 1023, 16383, 6][below(4) as usize];
            let limit = [3u64, 40, 1100, 1100 * u64::from(quant)][below(4) as usize] * 8;
            let step = [4u64, 64, 2 * limit][below(3) as usize].max(2);
            let (scale1, scale2) = [(14.75, 16.5), (12.0, 0.0), (9.0, 0.0)][below(3) as usize];
            let mut dc = 0i64;
            let mut row = |len: usize| -> Vec<i32> {
                (0..len)
                    .map(|_| {
                        dc += below(step) as i64 - step as i64 / 2;
                        dc = dc.clamp(-(limit as i64), limit as i64);
                        // Dyadic rounds: multiples of half a quantization step.
                        let unit = if scale2 == 0.0 {
                            4 * i64::from(quant)
                        } else {
                            1
                        };
                        (dc / unit * unit) as i32
                    })
                    .collect()
            };
            let len = 1 + round % 37;
            let (raw, above_raw) = (row(len), row(len));
            let above_q: Vec<i16> = above_raw
                .iter()
                .map(|v| (v / (8 * i32::from(quant))) as i16)
                .collect();
            let weight = if round % 4 == 0 { 0.5 } else { 0.0 };
            let above = (round % 8 == 0).then_some((above_raw.as_slice(), above_q.as_slice()));
            let last_dc = (below(41) as i16) - 20;
            let table = &tables[below(3) as usize];
            let (mut want, mut got) = (vec![[7i16; 64]; len], vec![[7i16; 64]; len]);
            let want_dc = scalar_row(
                &raw, &mut want, quant, table, last_dc, scale1, scale2, weight, above, max_dc,
            );
            let got_dc = dc_trellis_optimize_row_direct(
                &raw,
                &mut got,
                quant,
                table,
                last_dc,
                scale1,
                scale2,
                weight,
                above,
                max_dc,
                &mut scratch,
            )
            .unwrap();
            assert_eq!(
                (got_dc, &got),
                (want_dc, &want),
                "round {round}, quant {quant}"
            );
            got.fill([7; 64]);
            let got_dc = dc_row_impl_scalar(
                archmage::ScalarToken,
                &raw,
                &mut got,
                &DcRowParams::new(
                    quant,
                    table,
                    last_dc,
                    (scale1, scale2),
                    weight,
                    above,
                    max_dc,
                ),
                &mut scratch.candidate[..len],
                &mut scratch.backtrack[..len],
            );
            assert_eq!(
                (got_dc, &got),
                (want_dc, &want),
                "scalar tier: round {round}, quant {quant}"
            );
        }
    }
}
