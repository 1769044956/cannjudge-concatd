/*!
 * \file concat_d_tiling.cpp
 * \brief Tiling implementation of the ConcatD operator.
 *
 * Steps:
 *   1. parse the dynamic input number, the input shapes and the concat_dim attr;
 *   2. derive outerCount / per-input row bytes / output row bytes;
 *   3. choose the multi-core split (blockDim) and the UB transfer granularity;
 *   4. select the tiling key by data type and save the tiling data.
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/concat_d_tiling_data.h"
#include "../op_kernel/concat_d_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;

namespace {
constexpr size_t WS_SYS_SIZE = 0U;
constexpr size_t MAX_INPUT_NUM = static_cast<size_t>(concatd::MAX_INPUTS);
constexpr size_t MAX_RANK = 8U;
constexpr uint64_t BLOCK_ALIGN = 32U;
constexpr uint64_t MIN_TILE_BYTES = static_cast<uint64_t>(concatd::MIN_TILE_BYTES);
constexpr uint64_t MAX_TILE_BYTES = static_cast<uint64_t>(concatd::MAX_TILE_BYTES);
constexpr uint64_t UB_RESERVE_BYTES = 8U * 1024U;
constexpr uint64_t ALL_CORE_THRESHOLD_BYTES = 32U * 1024U;
constexpr uint64_t BYTES_PER_CORE = 8192U;
constexpr uint64_t SINGLE_CORE_BYTES = 8192U;
constexpr uint64_t SMALL_SHAPE_BYTES = 4096U;

uint32_t ElementBytes(ge::DataType dtype)
{
    switch (dtype) {
        case ge::DT_BOOL:
        case ge::DT_INT8:
        case ge::DT_UINT8:
            return 1U;
        case ge::DT_FLOAT16:
        case ge::DT_BF16:
        case ge::DT_INT16:
        case ge::DT_UINT16:
            return 2U;
        case ge::DT_FLOAT:
        case ge::DT_INT32:
        case ge::DT_UINT32:
            return 4U;
        case ge::DT_DOUBLE:
        case ge::DT_INT64:
        case ge::DT_UINT64:
            return 8U;
        default:
            return 0U;
    }
}
} // namespace

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum is invalid"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0U, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ConcatDTilingFunc(gert::TilingContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetAttrs());
    const int64_t* concatDimPtr = context->GetAttrs()->GetAttrPointer<int64_t>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, concatDimPtr);

    const int64_t inputNum = context->GetComputeNodeInputNum();
    OP_CHECK_IF(inputNum <= 0 || static_cast<size_t>(inputNum) > MAX_INPUT_NUM,
                OP_LOGE(context, "input tensor num is invalid"), return ge::GRAPH_FAILED);

    const gert::StorageShape* firstShape = context->GetDynamicInputShape(0, 0);
    OP_CHECK_NULL_WITH_CONTEXT(context, firstShape);
    const auto* firstDesc = context->GetDynamicInputDesc(0, 0);
    OP_CHECK_NULL_WITH_CONTEXT(context, firstDesc);
    const uint32_t dtypeSize = ElementBytes(firstDesc->GetDataType());
    OP_CHECK_IF(dtypeSize == 0U, OP_LOGE(context, "unsupported input data type"), return ge::GRAPH_FAILED);

    const gert::Shape& firstStorage = firstShape->GetStorageShape();
    const size_t rank = firstStorage.GetDimNum();
    const bool isScalar = (rank == 0U);
    const size_t effectiveRank = isScalar ? 1U : rank;
    OP_CHECK_IF(effectiveRank > MAX_RANK, OP_LOGE(context, "input rank is too large"), return ge::GRAPH_FAILED);

    int64_t concatDim = *concatDimPtr;
    if (concatDim < 0) {
        concatDim += static_cast<int64_t>(effectiveRank);
    }
    OP_CHECK_IF(concatDim < 0 || concatDim >= static_cast<int64_t>(effectiveRank),
                OP_LOGE(context, "concat_dim is out of range"), return ge::GRAPH_FAILED);
    const size_t axis = static_cast<size_t>(concatDim);

    int64_t firstDims[MAX_RANK] = {0};
    for (size_t i = 0U; i < effectiveRank; ++i) {
        const int64_t value = isScalar ? 1 : firstStorage.GetDim(i);
        OP_CHECK_IF(value < 0, OP_LOGE(context, "input shape is invalid"), return ge::GRAPH_FAILED);
        firstDims[i] = value;
    }

    uint64_t outer = 1U;
    uint64_t inner = 1U;
    for (size_t i = 0U; i < effectiveRank; ++i) {
        if (i < axis) {
            outer *= static_cast<uint64_t>(firstDims[i]);
        } else if (i > axis) {
            inner *= static_cast<uint64_t>(firstDims[i]);
        }
    }

    uint64_t inputRowBytes[MAX_INPUT_NUM] = {0};
    uint64_t outputRowBytes = 0U;
    for (int64_t index = 0; index < inputNum; ++index) {
        const gert::StorageShape* shape = context->GetDynamicInputShape(0, static_cast<size_t>(index));
        OP_CHECK_NULL_WITH_CONTEXT(context, shape);
        const gert::Shape& storage = shape->GetStorageShape();
        int64_t axisDim = 1;
        if (!isScalar) {
            OP_CHECK_IF(storage.GetDimNum() != rank, OP_LOGE(context, "input ranks are inconsistent"),
                        return ge::GRAPH_FAILED);
            for (size_t i = 0U; i < rank; ++i) {
                const int64_t value = storage.GetDim(i);
                OP_CHECK_IF(value < 0, OP_LOGE(context, "input shape is invalid"), return ge::GRAPH_FAILED);
                if (i != axis) {
                    OP_CHECK_IF(value != firstDims[i], OP_LOGE(context, "input shapes mismatch except concat_dim"),
                                return ge::GRAPH_FAILED);
                }
            }
            axisDim = storage.GetDim(axis);
        }
        const uint64_t rowBytes = static_cast<uint64_t>(axisDim) * inner * static_cast<uint64_t>(dtypeSize);
        inputRowBytes[static_cast<size_t>(index)] = rowBytes;
        outputRowBytes += rowBytes;
    }

    // Platform limits are constant for a process, cache them to keep the tiling path short.
    static uint64_t cachedUbSize = 0U;
    static int64_t cachedCoreNum = 0;
    if ((cachedUbSize == 0U) || (cachedCoreNum <= 0)) {
        OP_CHECK_IF(GetPlatformInfo(context, cachedUbSize, cachedCoreNum) != ge::GRAPH_SUCCESS,
                    OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);
    }
    const uint64_t ubSize = cachedUbSize;
    const int64_t coreNum = cachedCoreNum;
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetWorkspaceSize error"),
                return ge::GRAPH_FAILED);

    const uint64_t totalBytes = outer * outputRowBytes;
    uint32_t blockDim = static_cast<uint32_t>(coreNum);
    if (totalBytes <= SINGLE_CORE_BYTES) {
        blockDim = 1U;
    } else if (totalBytes < ALL_CORE_THRESHOLD_BYTES) {
        uint64_t cores = (totalBytes + BYTES_PER_CORE - 1U) / BYTES_PER_CORE;
        if (cores < 1U) {
            cores = 1U;
        }
        if (cores < static_cast<uint64_t>(blockDim)) {
            blockDim = static_cast<uint32_t>(cores);
        }
    }
    if (blockDim == 0U) {
        blockDim = 1U;
    }

    const uint64_t usableUb = (ubSize > UB_RESERVE_BYTES) ? (ubSize - UB_RESERVE_BYTES) : ubSize;
    uint64_t tileBytes = usableUb / 2U;
    if (tileBytes > MAX_TILE_BYTES) {
        tileBytes = MAX_TILE_BYTES;
    }
    if (tileBytes < MIN_TILE_BYTES) {
        tileBytes = MIN_TILE_BYTES;
    }
    tileBytes = (tileBytes / BLOCK_ALIGN) * BLOCK_ALIGN;
    if (tileBytes == 0U) {
        tileBytes = MIN_TILE_BYTES;
    }

    ConcatDTilingData* tiling = context->GetTilingData<ConcatDTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->tensorNum = static_cast<uint32_t>(inputNum);
    tiling->outerCount = outer;
    uint64_t rowBytesLimit = 0U;
    for (size_t i = 0U; i < MAX_INPUT_NUM; ++i) {
        const uint64_t rowBytes = (i < static_cast<size_t>(inputNum)) ? inputRowBytes[i] : 0U;
        OP_CHECK_IF(rowBytes > 0xFFFFFFFFULL, OP_LOGE(context, "input row bytes overflow"), return ge::GRAPH_FAILED);
        tiling->inputRowBytes[i] = static_cast<uint32_t>(rowBytes);
        rowBytesLimit += rowBytes;
    }
    // Keep the UB buffer just large enough for short shapes so that the buffer setup
    // stays cheap, but leave the configured value for streamed row copies.
    if (rowBytesLimit <= SMALL_SHAPE_BYTES) {
        uint64_t smallTile = ((rowBytesLimit + static_cast<uint64_t>(inputNum) * BLOCK_ALIGN + BLOCK_ALIGN) /
                              BLOCK_ALIGN) * BLOCK_ALIGN;
        if (smallTile < MIN_TILE_BYTES) {
            smallTile = MIN_TILE_BYTES;
        }
        if (smallTile < tileBytes) {
            tileBytes = smallTile;
        }
    }
    // tileBytes and rank share one word so that the whole tiling block stays at 64B.
    tiling->tileBytesAndRank = (static_cast<uint32_t>(tileBytes) & concatd::TILE_BYTES_MASK) |
                               (static_cast<uint32_t>(effectiveRank) << concatd::RANK_SHIFT);

    const ge::DataType dtype = firstDesc->GetDataType();
    const uint64_t tilingKey = (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16) ?
                                   GET_TPL_TILING_KEY(CONCATD_TPL_SCH_MODE_0) :
                                   GET_TPL_TILING_KEY(CONCATD_TPL_SCH_MODE_1);
    context->SetTilingKey(tilingKey);
    if (blockDim > 16U) {
        blockDim = 16U;
    }
    context->SetBlockDim(blockDim);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForConcatD([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ConcatDCompileInfo {};

IMPL_OP_OPTILING(ConcatD).Tiling(ConcatDTilingFunc).TilingParse<ConcatDCompileInfo>(TilingParseForConcatD);

} // namespace optiling
