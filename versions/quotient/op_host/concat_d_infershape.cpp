/*!
 * \file concat_d_infershape.cpp
 * \brief Shape inference of the ConcatD operator.
 *
 * The output shape equals the shape of input 0 except on concat_dim, where it is
 * the sum of the lengths of all inputs along that dimension.
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

namespace {
constexpr size_t CONCAT_D_MAX_RANK = 8U;
} // namespace

static ge::graphStatus InferShapeConcatD(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const int64_t* concatDimPtr = attrs->GetAttrPointer<int64_t>(0);
    if (concatDimPtr == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const int64_t inputNum = context->GetComputeNodeInputNum();
    if (inputNum <= 0) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape* outputShape = context->GetOutputShape(0);
    if (outputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* firstShape = context->GetDynamicInputShape(0, 0);
    if (firstShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const size_t rank = firstShape->GetDimNum();
    if (rank == 0U) {
        // A 0-dim input is handled as a length-1 1-D input, output shape is [inputNum].
        outputShape->SetDimNum(1U);
        outputShape->SetDim(0U, inputNum);
        return ge::GRAPH_SUCCESS;
    }
    if (rank > CONCAT_D_MAX_RANK) {
        return ge::GRAPH_FAILED;
    }

    int64_t axis = *concatDimPtr;
    if (axis < 0) {
        axis += static_cast<int64_t>(rank);
    }
    if (axis < 0 || axis >= static_cast<int64_t>(rank)) {
        return ge::GRAPH_FAILED;
    }

    *outputShape = *firstShape;
    int64_t axisTotal = 0;
    for (int64_t index = 0; index < inputNum; ++index) {
        const gert::Shape* shape = context->GetDynamicInputShape(0, static_cast<size_t>(index));
        if (shape == nullptr || shape->GetDimNum() != rank) {
            return ge::GRAPH_FAILED;
        }
        for (size_t i = 0U; i < rank; ++i) {
            if (i != static_cast<size_t>(axis) && shape->GetDim(i) != firstShape->GetDim(i)) {
                return ge::GRAPH_FAILED;
            }
        }
        axisTotal += shape->GetDim(static_cast<size_t>(axis));
    }
    outputShape->SetDim(static_cast<size_t>(axis), axisTotal);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ConcatD).InferShape(InferShapeConcatD);

} // namespace ops
