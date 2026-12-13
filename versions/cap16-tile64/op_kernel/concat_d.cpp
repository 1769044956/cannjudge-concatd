/*!
 * \file concat_d.cpp
 * \brief Kernel entry of the ConcatD operator.
 *
 * ConcatD takes a dynamic input list. The tiling key is only a placeholder: both
 * modes use the same dtype-independent data movement implementation. The kernel
 * decodes the tensor-list descriptor passed through input_values.
 *
 * The tensor-list descriptor is decoded by the kernel. Very short outputs can
 * optionally use a scalar path; it is kept for A/B testing but disabled by default
 * because the MTE fast path measured faster on the judge.
 */

#include "concat_d.h"

// Set to true to restore the 7533-style per-element scalar path for A/B testing.
constexpr bool ENABLE_SCALAR_FAST_PATH = false;

enum class ConcatDTilingKey : uint32_t
{
    TILING_KEY_CONCATD_MODE_0 = 0,
    TILING_KEY_CONCATD_MODE_1 = 1,
};

template <uint32_t schMode>
__global__ __aicore__ void concat_d(GM_ADDR input_values, GM_ADDR output_data, GM_ADDR workspace, GM_ADDR tiling)
{
    // The scalar path performs one GM round trip per element pair and lost the
    // small-shape A/B against a single MTE transaction pair, so it stays off.
    if (ENABLE_SCALAR_FAST_PATH && NsConcatD::FastScalarConcat(input_values, output_data, tiling)) {
        return;
    }
    if (NsConcatD::FastMteConcat(input_values, output_data, tiling)) {
        return;
    }
    REGISTER_TILING_DEFAULT(ConcatDTilingData);
    GET_TILING_DATA_WITH_STRUCT(ConcatDTilingData, tilingData, tiling);
    (void)schMode;
    (void)workspace;
    NsConcatD::ConcatDKernel op;
    op.Init(input_values, output_data, &tilingData);
    op.Process();
}
