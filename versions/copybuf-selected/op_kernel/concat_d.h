/*!
 * \file concat_d.h
 * \brief Kernel implementation of the ConcatD operator.
 *
 * ConcatD takes a dynamic input list. The kernel entry receives input_values
 * pointing to a tensor-list descriptor in GM:
 *     head[0]           : dataPtrOffset, byte offset from head to the addr array
 *     head[1..]         : per-tensor [dim | count] and shape words
 *     head[off/8 + i]   : GM data address of tensor i
 * The descriptor offset is normally derived from (tensorNum, rank) carried by the
 * packed tiling metadata; head[0] is only a fallback in the general kernel.
 *
 * The operator concatenates its inputs along axis, so the output can be seen as
 * rows and the whole computation degenerates into GM->UB->GM data movement that
 * is independent of the data type. Three schedules are used:
 *   - whole-output schedule (short shapes, one core): all segments are gathered
 *     into UB and then written out, so a single MTE2->MTE3 sync covers them all
 *     and no queue is set up at all;
 *   - flat range schedule: a core owns a byte range of a contiguous output;
 *   - row schedule (large shapes): rows are split among the cores and MTE2/MTE3
 *     are kept busy through double buffering, using plain DataCopy when the rows
 *     and their destination stride are all 32B aligned.
 */

#ifndef CONCATD_H
#define CONCATD_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "concat_d_tiling_data.h"
#include "concat_d_tiling_key.h"

namespace NsConcatD {

using namespace AscendC;

constexpr uint32_t QUEUE_DEPTH = 2U;
constexpr uint32_t BLOCK_ALIGN = 32U;
constexpr uint32_t MAX_BLOCK_COUNT = 4095U;
// Outputs up to this size are copied with scalar accesses instead of MTE.
constexpr uint32_t SCALAR_MAX_BYTES = 256U;
constexpr uint32_t UB_FAST_BASE = 8U * 1024U;
constexpr uint64_t FAST_MTE_MAX_BYTES = 8U * 1024U;
// Kept as a compile-time switch so the aligned row schedule can be A/B tested
// without touching the rest of the kernel.
constexpr bool ENABLE_ALIGNED_ROWS = true;

// Ultra-short outputs (single core, single row, a few small segments) are moved
// with plain scalar GM accesses: no tiling struct copy, no TPipe/UB, no MTE and
// no flag. Everything needed is read straight from the tiling GM buffer and the
// tensor-list descriptor. Returns false when the fast path does not apply.
__aicore__ inline bool FastScalarConcat(GM_ADDR inputValues, GM_ADDR outputData, GM_ADDR tilingGm)
{
    if (GetBlockNum() != 1U) {
        return false;
    }
    __gm__ uint32_t* tiling = reinterpret_cast<__gm__ uint32_t*>(tilingGm);
    __gm__ uint64_t* head = reinterpret_cast<__gm__ uint64_t*>(inputValues);
    // Issue the independent GM loads together: the tiling word and the descriptor
    // header live in different buffers, so reading them back to back hides one
    // memory latency instead of paying both in sequence.
    const uint32_t tensorNum = tiling[0];
    const uint32_t tileMeta = tiling[1];
    const uint32_t rank = tileMeta >> concatd::RANK_SHIFT;
    const uint64_t outerCount = *reinterpret_cast<__gm__ uint64_t*>(tiling + 2);
    // The descriptor layout is deterministic, so the address table offset can be derived
    // from (count, rank): this removes one dependent GM load from the critical path.
    const uint64_t dataPtrOffset = sizeof(uint64_t) + static_cast<uint64_t>(tensorNum) *
                                                          (1U + static_cast<uint64_t>(rank)) * sizeof(uint64_t);
    if ((tensorNum == 0U) || (tensorNum > concatd::MAX_INPUTS)) {
        return false;
    }
    if (outerCount != 1U) {
        return false;
    }
    uint64_t totalBytes = 0U;
    bool wide = true;
    for (uint32_t i = 0U; i < tensorNum; ++i) {
        const uint32_t rowBytes = tiling[4U + i];
        if ((rowBytes & 3U) != 0U) {
            return false;
        }
        if ((rowBytes & 7U) != 0U) {
            wide = false;
        }
        totalBytes += rowBytes;
    }
    if ((totalBytes == 0U) || (totalBytes > SCALAR_MAX_BYTES) ||
        ((reinterpret_cast<uint64_t>(outputData) & 7U) != 0U)) {
        return false;
    }
    if ((dataPtrOffset < sizeof(uint64_t)) || ((dataPtrOffset % sizeof(uint64_t)) != 0U) || (dataPtrOffset > 8192U)) {
        return false;
    }
    __gm__ uint64_t* addrTable = head + dataPtrOffset / sizeof(uint64_t);
    for (uint32_t i = 0U; i < tensorNum; ++i) {
        const uint64_t alignMask = wide ? 7U : 3U;
        if ((addrTable[i] & alignMask) != 0U) {
            return false;
        }
    }
    if (wide) {
        __gm__ uint64_t* dst = reinterpret_cast<__gm__ uint64_t*>(outputData);
        uint32_t written = 0U;
        for (uint32_t i = 0U; i < tensorNum; ++i) {
            __gm__ uint64_t* src = reinterpret_cast<__gm__ uint64_t*>(addrTable[i]);
            const uint32_t count = tiling[4U + i] >> 3;
            for (uint32_t k = 0U; k < count; ++k) {
                dst[written + k] = src[k];
            }
            written += count;
        }
        return true;
    }
    __gm__ uint32_t* dst = reinterpret_cast<__gm__ uint32_t*>(outputData);
    uint32_t written = 0U;
    for (uint32_t i = 0U; i < tensorNum; ++i) {
        __gm__ uint32_t* src = reinterpret_cast<__gm__ uint32_t*>(addrTable[i]);
        const uint32_t count = tiling[4U + i] >> 2;
        for (uint32_t k = 0U; k < count; ++k) {
            dst[written + k] = src[k];
        }
        written += count;
    }
    return true;
}
// Short/medium outputs are moved with MTE over a raw UB window: no TPipe, no
// queues, no tiling struct copy, one sync flag. The window starts at a non-zero
// UB offset so it cannot overlap runtime/stack areas.
__aicore__ inline bool FastMteConcat(GM_ADDR inputValues, GM_ADDR outputData, GM_ADDR tilingGm)
{
    if (GetBlockNum() != 1U) {
        return false;
    }
    __gm__ uint32_t* tiling = reinterpret_cast<__gm__ uint32_t*>(tilingGm);
    __gm__ uint64_t* head = reinterpret_cast<__gm__ uint64_t*>(inputValues);
    // Same trick as the scalar path: issue the tiling word, the outer count and the
    // descriptor header as one independent group of loads.
    const uint32_t tensorNum = tiling[0];
    const uint32_t tileMeta = tiling[1];
    const uint32_t rank = tileMeta >> concatd::RANK_SHIFT;
    const uint64_t outerCount = *reinterpret_cast<__gm__ uint64_t*>(tiling + 2);
    // The descriptor layout is deterministic, so the address table offset can be derived
    // from (count, rank): this removes one dependent GM load from the critical path.
    const uint64_t dataPtrOffset = sizeof(uint64_t) + static_cast<uint64_t>(tensorNum) *
                                                          (1U + static_cast<uint64_t>(rank)) * sizeof(uint64_t);
    if ((tensorNum == 0U) || (tensorNum > concatd::MAX_INPUTS)) {
        return false;
    }
    if (outerCount != 1U) {
        return false;
    }
    uint32_t rowBytes[concatd::MAX_INPUTS];
    uint64_t totalBytes = 0U;
    for (uint32_t i = 0U; i < tensorNum; ++i) {
        rowBytes[i] = tiling[4U + i];
        totalBytes += rowBytes[i];
    }
    if ((totalBytes == 0U) || (totalBytes > FAST_MTE_MAX_BYTES)) {
        return false;
    }
    if ((dataPtrOffset < sizeof(uint64_t)) || ((dataPtrOffset % sizeof(uint64_t)) != 0U) || (dataPtrOffset > 8192U)) {
        return false;
    }
    __gm__ uint64_t* addrTable = head + dataPtrOffset / sizeof(uint64_t);

    // Packed packing is only legal when every segment length is a multiple of the
    // 32B UB block, because DataCopyPad requires a 32B aligned UB destination.
    bool packed = true;
    for (uint32_t i = 0U; i < tensorNum; ++i) {
        if ((rowBytes[i] & (BLOCK_ALIGN - 1U)) != 0U) {
            packed = false;
            break;
        }
    }
    if (packed) {
        LocalTensor<uint8_t> buffer(TPosition::VECCALC, UB_FAST_BASE, static_cast<uint32_t>(FAST_MTE_MAX_BYTES));
        // Fully aligned case: every segment, every address and the output are 32B
        // multiples, so the plain DataCopy (contiguous burst) can be used instead of
        // DataCopyPad, which skips the pad bookkeeping on every transaction.
        bool alignedAll = ((reinterpret_cast<uint64_t>(outputData) & (BLOCK_ALIGN - 1U)) == 0U);
        for (uint32_t i = 0U; alignedAll && (i < tensorNum); ++i) {
            alignedAll = ((addrTable[i] & (BLOCK_ALIGN - 1U)) == 0U);
        }
        if (alignedAll) {
            uint32_t offset = 0U;
            for (uint32_t i = 0U; i < tensorNum; ++i) {
                const uint32_t bytes = rowBytes[i];
                if (bytes > 0U) {
                    GlobalTensor<uint32_t> srcGm;
                    srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(addrTable[i]), bytes / sizeof(uint32_t));
                    LocalTensor<uint32_t> dstLocal = buffer[offset].template ReinterpretCast<uint32_t>();
                    DataCopy(dstLocal, srcGm, bytes / sizeof(uint32_t));
                }
                offset += bytes;
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);

            GlobalTensor<uint32_t> dstGm;
            dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(outputData), static_cast<uint32_t>(totalBytes) / sizeof(uint32_t));
            LocalTensor<uint32_t> srcLocal = buffer.template ReinterpretCast<uint32_t>();
            DataCopy(dstGm, srcLocal, static_cast<uint32_t>(totalBytes) / sizeof(uint32_t));
            return true;
        }
        uint32_t offset = 0U;
        for (uint32_t i = 0U; i < tensorNum; ++i) {
            const uint32_t bytes = rowBytes[i];
            if (bytes > 0U) {
                GlobalTensor<uint8_t> srcGm;
                srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(addrTable[i]), bytes);
                const DataCopyExtParams params{1U, bytes, 0U, 0U, 0U};
                const DataCopyPadExtParams<uint8_t> padParams{false, 0U, 0U, 0U};
                DataCopyPad(buffer[offset], srcGm, params, padParams);
            }
            offset += bytes;
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);

        GlobalTensor<uint8_t> dstGm;
        dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(outputData), static_cast<uint32_t>(totalBytes));
        const DataCopyExtParams outParams{1U, static_cast<uint32_t>(totalBytes), 0U, 0U, 0U};
        DataCopyPad(dstGm, buffer, outParams);
        return true;
    }

    // Narrow dtypes (int8/uint8) can have arbitrary byte counts: place every segment
    // on its own 32B aligned UB slot and write the segments out one by one.
    LocalTensor<uint8_t> buffer(TPosition::VECCALC, UB_FAST_BASE,
                                static_cast<uint32_t>(FAST_MTE_MAX_BYTES) + concatd::MAX_INPUTS * BLOCK_ALIGN);
    uint32_t slots[concatd::MAX_INPUTS];
    uint32_t ubOffset = 0U;
    for (uint32_t i = 0U; i < tensorNum; ++i) {
        slots[i] = ubOffset;
        ubOffset += ((rowBytes[i] + (BLOCK_ALIGN - 1U)) / BLOCK_ALIGN) * BLOCK_ALIGN;
    }
    for (uint32_t i = 0U; i < tensorNum; ++i) {
        const uint32_t bytes = rowBytes[i];
        if (bytes > 0U) {
            GlobalTensor<uint8_t> srcGm;
            srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(addrTable[i]), bytes);
            const DataCopyExtParams params{1U, bytes, 0U, 0U, 0U};
            const DataCopyPadExtParams<uint8_t> padParams{false, 0U, 0U, 0U};
            DataCopyPad(buffer[slots[i]], srcGm, params, padParams);
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);

    __gm__ uint8_t* dst = reinterpret_cast<__gm__ uint8_t*>(outputData);
    for (uint32_t i = 0U; i < tensorNum; ++i) {
        const uint32_t bytes = rowBytes[i];
        if (bytes > 0U) {
            GlobalTensor<uint8_t> dstGm;
            dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(dst), bytes);
            const DataCopyExtParams outParams{1U, bytes, 0U, 0U, 0U};
            DataCopyPad(dstGm, buffer[slots[i]], outParams);
        }
        dst += bytes;
    }
    return true;
}
class ConcatDKernel {
public:
    __aicore__ inline ConcatDKernel() {}

    __aicore__ inline void Init(GM_ADDR inputValues, GM_ADDR outputData, const ConcatDTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline uint64_t AlignUp32(uint64_t value) const
    {
        return (value + (BLOCK_ALIGN - 1U)) & ~static_cast<uint64_t>(BLOCK_ALIGN - 1U);
    }

    __aicore__ inline __gm__ uint8_t* InputAddress(uint32_t index) const
    {
        return reinterpret_cast<__gm__ uint8_t*>(addrTable_[index]);
    }

    __aicore__ inline uint64_t InputRowBytes(uint32_t index) const
    {
        return static_cast<uint64_t>(tiling_->inputRowBytes[index]);
    }

    __aicore__ inline void CopyBytesSeq(__gm__ uint8_t* src, __gm__ uint8_t* dst, uint64_t bytes);
    __aicore__ inline void CopyAlignedBytes(__gm__ uint8_t* src, __gm__ uint8_t* dst, uint32_t bytes);
    template <typename T>
    __aicore__ inline void CopyPadType(__gm__ uint8_t* src, __gm__ uint8_t* dst, uint32_t bytes);

    __aicore__ inline void ProcessWholeOutput();
    __aicore__ inline void ScalarCopy();
    __aicore__ inline void ProcessFlatRange(uint64_t begin, uint64_t end);
    __aicore__ inline void ProcessRows(uint64_t rowBegin, uint64_t rowEnd);
    __aicore__ inline void ProcessRowsAligned(__gm__ uint8_t* srcBase, uint64_t prefix, uint64_t rowBegin,
                                              uint64_t rowEnd, uint32_t rowBytes, uint32_t rowsPerBatch,
                                              uint32_t dstStrideBytes);
    __aicore__ inline void GatherRowsAligned(__gm__ uint8_t* src, uint32_t totalBytes);
    __aicore__ inline void ScatterRowsAligned(LocalTensor<uint8_t> buffer, __gm__ uint8_t* dst, uint32_t rowBytes,
                                              uint32_t rows, uint32_t dstStrideBytes);
    template <typename T>
    __aicore__ inline void ProcessRowsTyped(__gm__ uint8_t* srcBase, uint64_t prefix, uint64_t rowBegin,
                                            uint64_t rowEnd, uint32_t rowBytes, uint32_t rowsPerBatch,
                                            uint32_t dstStrideBytes);
    template <typename T>
    __aicore__ inline void GatherRows(__gm__ uint8_t* src, uint32_t rowBytes, uint32_t rows);
    template <typename T>
    __aicore__ inline void ScatterRows(LocalTensor<T> buffer, __gm__ uint8_t* dst, uint32_t rowBytes, uint32_t rows,
                                       uint32_t dstStrideBytes);

private:
    TPipe pipe_;
    TBuf<TPosition::VECCALC> flatBuf_;
    TQueBind<TPosition::VECIN, TPosition::VECOUT, QUEUE_DEPTH> copyQueue_;
    const ConcatDTilingData* tiling_ = nullptr;
    __gm__ uint64_t* addrTable_ = nullptr;
    __gm__ uint8_t* output_ = nullptr;
    uint32_t blockIndex_ = 0U;
    uint32_t blockNumber_ = 1U;
    uint64_t outputRowBytes_ = 0U;
    uint32_t tileBytes_ = concatd::DEFAULT_TILE_BYTES;
    bool wholeOutput_ = false;
    bool scalarFast_ = false;
};

__aicore__ inline void ConcatDKernel::Init(GM_ADDR inputValues, GM_ADDR outputData,
                                           const ConcatDTilingData* tilingData)
{
    tiling_ = tilingData;
    output_ = reinterpret_cast<__gm__ uint8_t*>(outputData);
    blockIndex_ = static_cast<uint32_t>(GetBlockIdx());
    blockNumber_ = static_cast<uint32_t>(GetBlockNum());
    if (blockNumber_ == 0U) {
        blockNumber_ = 1U;
    }
    if (blockIndex_ >= blockNumber_) {
        blockIndex_ = 0U;
    }

    const uint32_t tensorNum = tilingData->tensorNum;
    outputRowBytes_ = 0U;
    if (tensorNum <= concatd::MAX_INPUTS) {
        for (uint32_t i = 0U; i < tensorNum; ++i) {
            outputRowBytes_ += static_cast<uint64_t>(tilingData->inputRowBytes[i]);
        }
    }

    // Decode the tensor-list descriptor. The layout is deterministic, so prefer the
    // offset derived from the packed tiling metadata: it avoids a dependent GM read
    // of head[0] on the general path as well. head[0] remains a defensive fallback.
    __gm__ uint64_t* head = reinterpret_cast<__gm__ uint64_t*>(inputValues);
    const uint64_t maxOffset = 8U + 128U * 9U * sizeof(uint64_t);
    const uint64_t rankFromTiling = static_cast<uint64_t>(tilingData->tileBytesAndRank >> concatd::RANK_SHIFT);
    uint64_t dataPtrOffset = sizeof(uint64_t) + static_cast<uint64_t>(tensorNum) *
                                                   (1U + rankFromTiling) * sizeof(uint64_t);
    if ((dataPtrOffset < sizeof(uint64_t)) || ((dataPtrOffset % sizeof(uint64_t)) != 0U) ||
        (dataPtrOffset > maxOffset)) {
        dataPtrOffset = head[0];
        if ((dataPtrOffset < sizeof(uint64_t)) || ((dataPtrOffset % sizeof(uint64_t)) != 0U) ||
            (dataPtrOffset > maxOffset)) {
            dataPtrOffset = sizeof(uint64_t);
        }
    }
    addrTable_ = head + dataPtrOffset / sizeof(uint64_t);

    uint32_t tileBytes = tilingData->tileBytesAndRank & concatd::TILE_BYTES_MASK;
    if (tileBytes < concatd::MIN_TILE_BYTES || tileBytes > concatd::MAX_TILE_BYTES) {
        tileBytes = concatd::DEFAULT_TILE_BYTES;
    }
    tileBytes_ = static_cast<uint32_t>(AlignUp32(tileBytes));
    if (tileBytes_ > concatd::MAX_TILE_BYTES) {
        tileBytes_ = concatd::DEFAULT_TILE_BYTES;
    }

    // Decide up front whether the whole output fits into one UB buffer on this core,
    // so only the buffer that is really used gets set up.
    if ((tensorNum > 0U) && (tensorNum <= concatd::MAX_INPUTS) && (tilingData->outerCount == 1U) &&
        (blockNumber_ == 1U)) {
        uint64_t ubNeed = 0U;
        for (uint32_t i = 0U; (i < tensorNum) && (ubNeed <= static_cast<uint64_t>(tileBytes_)); ++i) {
            ubNeed += AlignUp32(tilingData->inputRowBytes[i]);
        }
        wholeOutput_ = (ubNeed <= static_cast<uint64_t>(tileBytes_));
    }
    // Very short outputs are moved with plain scalar accesses: that skips the whole
    // UB/MTE setup (four MTE transactions plus one flag) on the smallest shapes.
    if ((tilingData->outerCount == 1U) && (blockNumber_ == 1U) && (outputRowBytes_ > 0U) &&
        (outputRowBytes_ <= SCALAR_MAX_BYTES) && ((reinterpret_cast<uint64_t>(output_) & 3U) == 0U)) {
        bool ok = true;
        for (uint32_t i = 0U; (i < tensorNum) && ok; ++i) {
            ok = ((tilingData->inputRowBytes[i] & 3U) == 0U) &&
                 ((reinterpret_cast<uint64_t>(addrTable_[i]) & 3U) == 0U);
        }
        scalarFast_ = ok;
    }
    if (scalarFast_) {
        return;
    }
    if (wholeOutput_) {
        pipe_.InitBuffer(flatBuf_, tileBytes_);
    } else {
        pipe_.InitBuffer(copyQueue_, static_cast<uint8_t>(QUEUE_DEPTH), tileBytes_);
    }
}
__aicore__ inline void ConcatDKernel::Process()
{
    if (tiling_ == nullptr || output_ == nullptr || addrTable_ == nullptr) {
        return;
    }
    const uint32_t tensorNum = tiling_->tensorNum;
    if (tensorNum == 0U || tensorNum > concatd::MAX_INPUTS) {
        return;
    }
    const uint64_t outerCount = tiling_->outerCount;
    const uint64_t outputRowBytes = outputRowBytes_;
    if (outerCount == 0U || outputRowBytes == 0U) {
        return;
    }
    const uint64_t totalBytes = outerCount * outputRowBytes;
    if (totalBytes == 0U) {
        return;
    }
    if (scalarFast_) {
        ScalarCopy();
        return;
    }
    if (wholeOutput_) {
        ProcessWholeOutput();
        return;
    }

    if (outerCount == 1U || outerCount < static_cast<uint64_t>(blockNumber_)) {
        uint64_t begin = 0U;
        uint64_t end = totalBytes;
        if (outerCount == 1U) {
            begin = (totalBytes * static_cast<uint64_t>(blockIndex_)) / blockNumber_;
            end = (totalBytes * static_cast<uint64_t>(blockIndex_ + 1U)) / blockNumber_;
            begin = (begin / BLOCK_ALIGN) * BLOCK_ALIGN;
            if (blockIndex_ + 1U < blockNumber_) {
                end = (end / BLOCK_ALIGN) * BLOCK_ALIGN;
            } else {
                end = totalBytes;
            }
        } else {
            const uint64_t perCore = (totalBytes + blockNumber_ - 1U) / blockNumber_;
            begin = static_cast<uint64_t>(blockIndex_) * perCore;
            end = begin + perCore;
        }
        if (begin >= totalBytes) {
            return;
        }
        if (end > totalBytes) {
            end = totalBytes;
        }
        if (end > begin) {
            ProcessFlatRange(begin, end);
        }
    } else {
        const uint64_t perCore = (outerCount + blockNumber_ - 1U) / blockNumber_;
        const uint64_t begin = static_cast<uint64_t>(blockIndex_) * perCore;
        if (begin >= outerCount) {
            return;
        }
        uint64_t end = begin + perCore;
        if (end > outerCount) {
            end = outerCount;
        }
        ProcessRows(begin, end);
    }
}

// Scalar copy for very short outputs: no UB, no MTE transactions, no flag.
__aicore__ inline void ConcatDKernel::ScalarCopy()
{
    const uint32_t tensorNum = tiling_->tensorNum;
    uint32_t elementOffset = 0U;
    for (uint32_t i = 0U; i < tensorNum; ++i) {
        const uint32_t elements = tiling_->inputRowBytes[i] >> 2;
        if (elements > 0U) {
            GlobalTensor<uint32_t> srcGm;
            srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(InputAddress(i)), elements);
            GlobalTensor<uint32_t> dstGm;
            dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(output_) + elementOffset, elements);
            for (uint32_t k = 0U; k < elements; ++k) {
                dstGm.SetValue(k, srcGm.GetValue(k));
            }
        }
        elementOffset += elements;
    }
}
// Gather every segment into UB (32B aligned slots), sync once through an
// MTE2->MTE3 flag, then write the segments out in order.
__aicore__ inline void ConcatDKernel::ProcessWholeOutput()
{
    const uint32_t tensorNum = tiling_->tensorNum;
    uint32_t slots[concatd::MAX_INPUTS];
    uint64_t ubOffset = 0U;
    for (uint32_t i = 0U; i < tensorNum; ++i) {
        slots[i] = static_cast<uint32_t>(ubOffset);
        ubOffset += AlignUp32(InputRowBytes(i));
    }

    LocalTensor<uint8_t> buffer = flatBuf_.Get<uint8_t>();
    for (uint32_t i = 0U; i < tensorNum; ++i) {
        const uint32_t rowBytes = static_cast<uint32_t>(InputRowBytes(i));
        if (rowBytes == 0U) {
            continue;
        }
        GlobalTensor<uint8_t> srcGm;
        srcGm.SetGlobalBuffer(InputAddress(i), rowBytes);
        const DataCopyExtParams params{1U, rowBytes, 0U, 0U, 0U};
        const DataCopyPadExtParams<uint8_t> padParams{false, 0U, 0U, 0U};
        DataCopyPad(buffer[slots[i]], srcGm, params, padParams);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);

    __gm__ uint8_t* dst = output_;
    for (uint32_t i = 0U; i < tensorNum; ++i) {
        const uint32_t rowBytes = static_cast<uint32_t>(InputRowBytes(i));
        if (rowBytes == 0U) {
            continue;
        }
        GlobalTensor<uint8_t> dstGm;
        dstGm.SetGlobalBuffer(dst, rowBytes);
        const DataCopyExtParams params{1U, rowBytes, 0U, 0U, 0U};
        DataCopyPad(dstGm, buffer[slots[i]], params);
        dst += rowBytes;
    }
}
__aicore__ inline void ConcatDKernel::ProcessFlatRange(uint64_t begin, uint64_t end)
{
    const uint64_t outputRowBytes = outputRowBytes_;
    const uint32_t tensorNum = tiling_->tensorNum;
    uint64_t row = begin / outputRowBytes;
    uint64_t column = begin - row * outputRowBytes;
    uint64_t prefix = 0U;
    uint32_t index = 0U;
    while (index < tensorNum) {
        const uint64_t rowBytes = InputRowBytes(index);
        if (column < prefix + rowBytes) {
            break;
        }
        prefix += rowBytes;
        ++index;
    }
    uint64_t position = begin;
    while ((position < end) && (index < tensorNum)) {
        const uint64_t rowBytes = InputRowBytes(index);
        uint64_t segmentEnd = prefix + rowBytes;
        if (segmentEnd > outputRowBytes) {
            segmentEnd = outputRowBytes;
        }
        uint64_t length = end - position;
        const uint64_t segmentRemain = segmentEnd - column;
        if (length > segmentRemain) {
            length = segmentRemain;
        }
        __gm__ uint8_t* src = InputAddress(index) + row * rowBytes + (column - prefix);
        CopyBytesSeq(src, output_ + position, length);
        position += length;
        column += length;
        if (column >= segmentEnd) {
            if (segmentEnd < outputRowBytes) {
                prefix = segmentEnd;
                ++index;
            } else {
                ++row;
                column = 0U;
                prefix = 0U;
                index = 0U;
            }
        }
    }
}
__aicore__ inline void ConcatDKernel::ProcessRows(uint64_t rowBegin, uint64_t rowEnd)
{
    const uint64_t outputRowBytes = outputRowBytes_;
    uint64_t prefix = 0U;
    for (uint32_t index = 0U; index < tiling_->tensorNum; ++index) {
        const uint32_t rowBytes = static_cast<uint32_t>(InputRowBytes(index));
        if (rowBytes > 0U) {
            __gm__ uint8_t* srcBase = InputAddress(index);
            const uint64_t dstStride = outputRowBytes - rowBytes;
            if (rowBytes == outputRowBytes) {
                CopyBytesSeq(srcBase + rowBegin * rowBytes, output_ + rowBegin * outputRowBytes,
                             (rowEnd - rowBegin) * rowBytes);
            } else if ((dstStride <= 0xFFFFFFFFULL) && (AlignUp32(rowBytes) <= static_cast<uint64_t>(tileBytes_))) {
                const uint64_t ubRowBytes = AlignUp32(rowBytes);
                uint32_t rowsPerBatch = static_cast<uint32_t>(tileBytes_) / static_cast<uint32_t>(ubRowBytes);
                if (rowsPerBatch == 0U) {
                    rowsPerBatch = 1U;
                }
                if (rowsPerBatch > MAX_BLOCK_COUNT) {
                    rowsPerBatch = MAX_BLOCK_COUNT;
                }
                const uint64_t addrBits = reinterpret_cast<uint64_t>(srcBase) |
                                          reinterpret_cast<uint64_t>(output_ + prefix);
                const bool alignedRows = ENABLE_ALIGNED_ROWS &&
                    ((rowBytes & (BLOCK_ALIGN - 1U)) == 0U) && ((dstStride & (BLOCK_ALIGN - 1U)) == 0U) &&
                    ((reinterpret_cast<uint64_t>(srcBase) & (BLOCK_ALIGN - 1U)) == 0U) &&
                    ((reinterpret_cast<uint64_t>(output_ + prefix) & (BLOCK_ALIGN - 1U)) == 0U) &&
                    ((rowBytes / BLOCK_ALIGN) <= 0xFFFFU) && ((dstStride / BLOCK_ALIGN) <= 0xFFFFU);
                if (alignedRows) {
                    ProcessRowsAligned(srcBase, prefix, rowBegin, rowEnd, rowBytes, rowsPerBatch,
                                       static_cast<uint32_t>(dstStride));
                } else if (((rowBytes & 1U) == 0U) && ((addrBits & 1U) == 0U)) {
                    ProcessRowsTyped<uint16_t>(srcBase, prefix, rowBegin, rowEnd, rowBytes, rowsPerBatch,
                                               static_cast<uint32_t>(dstStride));
                } else {
                    ProcessRowsTyped<uint8_t>(srcBase, prefix, rowBegin, rowEnd, rowBytes, rowsPerBatch,
                                              static_cast<uint32_t>(dstStride));
                }
            } else {
                for (uint64_t row = rowBegin; row < rowEnd; ++row) {
                    CopyBytesSeq(srcBase + row * rowBytes, output_ + row * outputRowBytes + prefix, rowBytes);
                }
            }
        }
        prefix += rowBytes;
    }
}

template <typename T>
__aicore__ inline void ConcatDKernel::GatherRows(__gm__ uint8_t* src, uint32_t rowBytes, uint32_t rows)
{
    GlobalTensor<T> srcGm;
    srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(src), (static_cast<uint64_t>(rows) * rowBytes) / sizeof(T));
    LocalTensor<T> buffer = copyQueue_.AllocTensor<T>();
    const DataCopyExtParams inParams{static_cast<uint16_t>(rows), rowBytes, 0U, 0U, 0U};
    const DataCopyPadExtParams<T> padParams{false, 0U, 0U, 0U};
    DataCopyPad(buffer, srcGm, inParams, padParams);
    copyQueue_.EnQue(buffer);
}

template <typename T>
__aicore__ inline void ConcatDKernel::ScatterRows(LocalTensor<T> buffer, __gm__ uint8_t* dst, uint32_t rowBytes,
                                                  uint32_t rows, uint32_t dstStrideBytes)
{
    GlobalTensor<T> dstGm;
    const uint64_t dstSpan =
        static_cast<uint64_t>(rows - 1U) * (static_cast<uint64_t>(rowBytes) + static_cast<uint64_t>(dstStrideBytes)) +
        rowBytes;
    dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dst), dstSpan / sizeof(T));
    const DataCopyExtParams outParams{static_cast<uint16_t>(rows), rowBytes, 0U, dstStrideBytes, 0U};
    DataCopyPad(dstGm, buffer, outParams);
}

// Double buffered row pipeline: MTE2 of the next batch overlaps MTE3 of the previous one.
template <typename T>
__aicore__ inline void ConcatDKernel::ProcessRowsTyped(__gm__ uint8_t* srcBase, uint64_t prefix, uint64_t rowBegin,
                                                       uint64_t rowEnd, uint32_t rowBytes, uint32_t rowsPerBatch,
                                                       uint32_t dstStrideBytes)
{
    const uint64_t outputRowBytes = outputRowBytes_;
    uint64_t row = rowBegin;
    uint64_t remain = rowEnd - row;
    uint32_t rows = static_cast<uint32_t>(remain < rowsPerBatch ? remain : rowsPerBatch);
    GatherRows<T>(srcBase + row * rowBytes, rowBytes, rows);
    uint64_t prevRow = row;
    uint32_t prevRows = rows;
    row += rows;

    while (row < rowEnd) {
        remain = rowEnd - row;
        rows = static_cast<uint32_t>(remain < rowsPerBatch ? remain : rowsPerBatch);
        GatherRows<T>(srcBase + row * rowBytes, rowBytes, rows);
        LocalTensor<T> previous = copyQueue_.DeQue<T>();
        ScatterRows<T>(previous, output_ + prevRow * outputRowBytes + prefix, rowBytes, prevRows, dstStrideBytes);
        copyQueue_.FreeTensor(previous);
        prevRow = row;
        prevRows = rows;
        row += rows;
    }

    LocalTensor<T> last = copyQueue_.DeQue<T>();
    ScatterRows<T>(last, output_ + prevRow * outputRowBytes + prefix, rowBytes, prevRows, dstStrideBytes);
    copyQueue_.FreeTensor(last);
}

// Aligned variant of the row pipeline: both rows and the destination stride are
// 32B multiples, so plain DataCopy can be used for the contiguous gather and a
// strided DataCopy for the scatter, avoiding the DataCopyPad bookkeeping.
__aicore__ inline void ConcatDKernel::GatherRowsAligned(__gm__ uint8_t* src, uint32_t totalBytes)
{
    GlobalTensor<uint8_t> srcGm;
    srcGm.SetGlobalBuffer(src, totalBytes);
    LocalTensor<uint8_t> buffer = copyQueue_.AllocTensor<uint8_t>();
    DataCopy(buffer, srcGm, totalBytes);
    copyQueue_.EnQue(buffer);
}

__aicore__ inline void ConcatDKernel::ScatterRowsAligned(LocalTensor<uint8_t> buffer, __gm__ uint8_t* dst,
                                                         uint32_t rowBytes, uint32_t rows,
                                                         uint32_t dstStrideBytes)
{
    GlobalTensor<uint8_t> dstGm;
    const uint64_t dstSpan =
        static_cast<uint64_t>(rows - 1U) * (static_cast<uint64_t>(rowBytes) + static_cast<uint64_t>(dstStrideBytes)) +
        rowBytes;
    dstGm.SetGlobalBuffer(dst, dstSpan);
    // DataCopyParams blockLen/srcStride/dstStride are all in 32B units here.
    const DataCopyParams outParams{static_cast<uint16_t>(rows),
                                   static_cast<uint16_t>(rowBytes / BLOCK_ALIGN),
                                   0U,
                                   static_cast<uint16_t>(dstStrideBytes / BLOCK_ALIGN)};
    DataCopy(dstGm, buffer, outParams);
}

__aicore__ inline void ConcatDKernel::ProcessRowsAligned(__gm__ uint8_t* srcBase, uint64_t prefix, uint64_t rowBegin,
                                                         uint64_t rowEnd, uint32_t rowBytes, uint32_t rowsPerBatch,
                                                         uint32_t dstStrideBytes)
{
    const uint64_t outputRowBytes = outputRowBytes_;
    uint64_t row = rowBegin;
    uint64_t remain = rowEnd - row;
    uint32_t rows = static_cast<uint32_t>(remain < rowsPerBatch ? remain : rowsPerBatch);
    GatherRowsAligned(srcBase + row * rowBytes, rows * rowBytes);
    uint64_t prevRow = row;
    uint32_t prevRows = rows;
    row += rows;

    while (row < rowEnd) {
        remain = rowEnd - row;
        rows = static_cast<uint32_t>(remain < rowsPerBatch ? remain : rowsPerBatch);
        GatherRowsAligned(srcBase + row * rowBytes, rows * rowBytes);
        LocalTensor<uint8_t> previous = copyQueue_.DeQue<uint8_t>();
        ScatterRowsAligned(previous, output_ + prevRow * outputRowBytes + prefix, rowBytes, prevRows, dstStrideBytes);
        copyQueue_.FreeTensor(previous);
        prevRow = row;
        prevRows = rows;
        row += rows;
    }

    LocalTensor<uint8_t> last = copyQueue_.DeQue<uint8_t>();
    ScatterRowsAligned(last, output_ + prevRow * outputRowBytes + prefix, rowBytes, prevRows, dstStrideBytes);
    copyQueue_.FreeTensor(last);
}

__aicore__ inline void ConcatDKernel::CopyBytesSeq(__gm__ uint8_t* src, __gm__ uint8_t* dst, uint64_t bytes)
{
    if (bytes == 0U) {
        return;
    }
    const uint64_t addrBits = reinterpret_cast<uint64_t>(src) | reinterpret_cast<uint64_t>(dst);
    // Long 32B-aligned ranges use the two queue buffers as a real MTE2/MTE3 pipeline.
    // The previous implementation did Alloc -> load -> EnQue -> DeQue -> store -> Free
    // for every tile, so the second buffer never overlapped the previous store.
    if (((addrBits & (BLOCK_ALIGN - 1U)) == 0U) && (bytes > static_cast<uint64_t>(tileBytes_))) {
        const uint64_t alignedBytes = (bytes / BLOCK_ALIGN) * BLOCK_ALIGN;
        if (alignedBytes > 0U) {
            uint32_t prevChunk = static_cast<uint32_t>(
                alignedBytes > static_cast<uint64_t>(tileBytes_) ? static_cast<uint64_t>(tileBytes_) : alignedBytes);
            {
                GlobalTensor<uint32_t> srcGm;
                srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(src), prevChunk / sizeof(uint32_t));
                LocalTensor<uint32_t> first = copyQueue_.AllocTensor<uint32_t>();
                DataCopy(first, srcGm, prevChunk / sizeof(uint32_t));
                copyQueue_.EnQue(first);
            }
            uint64_t prevOffset = 0U;
            uint64_t offset = prevChunk;
            while (offset < alignedBytes) {
                const uint64_t remain = alignedBytes - offset;
                const uint32_t curChunk = static_cast<uint32_t>(
                    remain > static_cast<uint64_t>(tileBytes_) ? static_cast<uint64_t>(tileBytes_) : remain);
                {
                    GlobalTensor<uint32_t> srcGm;
                    srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(src + offset),
                                          curChunk / sizeof(uint32_t));
                    LocalTensor<uint32_t> next = copyQueue_.AllocTensor<uint32_t>();
                    DataCopy(next, srcGm, curChunk / sizeof(uint32_t));
                    copyQueue_.EnQue(next);
                }
                LocalTensor<uint32_t> previous = copyQueue_.DeQue<uint32_t>();
                GlobalTensor<uint32_t> dstGm;
                dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(dst + prevOffset),
                                      prevChunk / sizeof(uint32_t));
                DataCopy(dstGm, previous, prevChunk / sizeof(uint32_t));
                copyQueue_.FreeTensor(previous);
                prevOffset = offset;
                prevChunk = curChunk;
                offset += curChunk;
            }
            LocalTensor<uint32_t> last = copyQueue_.DeQue<uint32_t>();
            GlobalTensor<uint32_t> lastGm;
            lastGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(dst + prevOffset),
                                   prevChunk / sizeof(uint32_t));
            DataCopy(lastGm, last, prevChunk / sizeof(uint32_t));
            copyQueue_.FreeTensor(last);
            src += alignedBytes;
            dst += alignedBytes;
            bytes -= alignedBytes;
        }
    }
    // Tail / unaligned path: unchanged from the baseline implementation.
    while (bytes > 0U) {
        uint32_t chunk = static_cast<uint32_t>(bytes > static_cast<uint64_t>(tileBytes_) ?
                                                   static_cast<uint64_t>(tileBytes_) :
                                                   bytes);
        const uint64_t curAddrBits = reinterpret_cast<uint64_t>(src) | reinterpret_cast<uint64_t>(dst);
        if (((curAddrBits & (BLOCK_ALIGN - 1U)) == 0U) && ((chunk & (BLOCK_ALIGN - 1U)) == 0U)) {
            CopyAlignedBytes(src, dst, chunk);
        } else if (((curAddrBits & 1U) == 0U) && ((chunk & 1U) == 0U)) {
            CopyPadType<uint16_t>(src, dst, chunk);
        } else {
            CopyPadType<uint8_t>(src, dst, chunk);
        }
        src += chunk;
        dst += chunk;
        bytes -= chunk;
    }
}

__aicore__ inline void ConcatDKernel::CopyAlignedBytes(__gm__ uint8_t* src, __gm__ uint8_t* dst, uint32_t bytes)
{
    const uint32_t elements = bytes / sizeof(uint32_t);
    if (elements == 0U) {
        return;
    }
    GlobalTensor<uint32_t> srcGm;
    GlobalTensor<uint32_t> dstGm;
    srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(src), elements);
    dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(dst), elements);
    LocalTensor<uint32_t> buffer = copyQueue_.AllocTensor<uint32_t>();
    DataCopy(buffer, srcGm, elements);
    copyQueue_.EnQue(buffer);
    buffer = copyQueue_.DeQue<uint32_t>();
    DataCopy(dstGm, buffer, elements);
    copyQueue_.FreeTensor(buffer);
}

template <typename T>
__aicore__ inline void ConcatDKernel::CopyPadType(__gm__ uint8_t* src, __gm__ uint8_t* dst, uint32_t bytes)
{
    const uint32_t elements = bytes / sizeof(T);
    if (elements == 0U) {
        return;
    }
    GlobalTensor<T> srcGm;
    GlobalTensor<T> dstGm;
    srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(src), elements);
    dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dst), elements);
    LocalTensor<T> buffer = copyQueue_.AllocTensor<T>();
    const DataCopyExtParams params{1U, bytes, 0U, 0U, 0U};
    const DataCopyPadExtParams<T> padParams{false, 0U, 0U, 0U};
    DataCopyPad(buffer, srcGm, params, padParams);
    copyQueue_.EnQue(buffer);
    buffer = copyQueue_.DeQue<T>();
    DataCopyPad(dstGm, buffer, params);
    copyQueue_.FreeTensor(buffer);
}

} // namespace NsConcatD
#endif // CONCATD_H
