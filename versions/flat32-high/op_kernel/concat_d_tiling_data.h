/*!
 * \file concat_d_tiling_data.h
 * \brief Tiling data definition of the ConcatD operator.
 *
 * ConcatD concatenates N dynamic input tensors along axis concat_dim.
 * Let rank be the input rank and axis the normalized concat dim. The output
 * can be described as rows:
 *   outerCount     = product of dims before axis (number of output rows)
 *   inputRowBytes  = dims[i][axis] * innerDims * dtypeSize
 *   outputRowBytes = sum(inputRowBytes)
 * Row r of the output is [input0 row r | input1 row r | ... | inputN-1 row r],
 * so the kernel only performs data movement and is independent of the dtype.
 *
 * The struct is copied from GM into the kernel on every launch, so it is kept
 * within a single 64B cache line; outputRowBytes is recomputed in the kernel.
 */

#ifndef _CONCATD_TILING_DATA_H_
#define _CONCATD_TILING_DATA_H_

#include <cstdint>

namespace concatd {
// Maximum number of input tensors, must be the same in host tiling and kernel.
// 12 = (64B cache line - 16B header) / 4B per row size.
constexpr uint32_t MAX_INPUTS = 12U;
// Range of the UB transfer granularity in bytes.
constexpr uint32_t MIN_TILE_BYTES = 1024U;
constexpr uint32_t MAX_TILE_BYTES = 64U * 1024U;
constexpr uint32_t DEFAULT_TILE_BYTES = 8U * 1024U;

// tileBytes occupies the low 24 bits, the effective rank the high 8 bits.
// Packing them keeps the whole tiling struct in one 64B cache line.
constexpr uint32_t TILE_BYTES_MASK = 0x00FFFFFFU;
constexpr uint32_t RANK_SHIFT = 24U;
} // namespace concatd

struct ConcatDTilingData {
    uint32_t tensorNum = 0;             // number of dynamic input tensors
    uint32_t tileBytesAndRank = 8192;   // low 24 bits: tile bytes, high 8 bits: rank
    uint64_t outerCount = 1;            // number of output rows
    uint32_t inputRowBytes[concatd::MAX_INPUTS] = {0};  // bytes of one row per input
};

static_assert(sizeof(ConcatDTilingData) == 64U, "ConcatD tiling data must fit one 64B cache line");
#endif
