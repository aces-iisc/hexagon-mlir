//===-- DecomposeHexKLMatmulPass.cpp - Decompose hexkl.matmul to micro ops ===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//
//
// Patterns to decompose hexkl::MatmulOp into hexkl micro HMX operations.
// This pass implements the tiling strategy from hexkl_matmul_f16f16_f32.
//
//===----------------------------------------------------------------------===//

#include "hexagon/Conversion/LinalgToLLVM/Common.h"
#include "hexagon/Dialect/HexKL/IR/HexKLDialect.h"
#include "hexagon/Dialect/HexagonMem/IR/HexagonMemDialect.h"
#include "hexagon/Transforms/Transforms.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "decompose-hexkl-matmul"

#define DBGS() (llvm::dbgs() << '[' << DEBUG_TYPE << "] ")
#define DBG(X) LLVM_DEBUG(DBGS() << X << "\\n")

using namespace mlir;
using namespace hexagon;

#define GEN_PASS_DEF_DECOMPOSEHEXKLMATMUL
#include "hexagon/Transforms/Passes.h.inc"

namespace {

struct DecomposeHexKLMatmul final : public OpRewritePattern<hexkl::MatmulOp> {
  DecomposeHexKLMatmul(MLIRContext *ctx) : OpRewritePattern(ctx) {}

  LogicalResult matchAndRewrite(hexkl::MatmulOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value lhs = op.getLhs();
    Value rhs = op.getRhs();
    Value result = op.getOuts();

    auto lhsType = cast<MemRefType>(lhs.getType());
    auto rhsType = cast<MemRefType>(rhs.getType());
    auto resultType = cast<MemRefType>(result.getType());

    // Validate rank (must be 2D)
    ArrayRef<int64_t> lhsShape = lhsType.getShape();
    ArrayRef<int64_t> rhsShape = rhsType.getShape();
    ArrayRef<int64_t> resultShape = resultType.getShape();

    if (lhsShape.size() != 2 || rhsShape.size() != 2 ||
        resultShape.size() != 2) {
      return rewriter.notifyMatchFailure(op, "only 2D matmul supported");
    }

    // TODO: reject non-f32 outputs. The op allows f16 outs, but every tile is
    // written with copy_f16_to_f32_submatrix, which would overrun an f16
    // buffer.
    // TODO: guard empty shapes (M, N or K == 0). K == 0 makes kTilesBytes 0
    // and the nTiles division below divides by zero.

    // Validate static shape compatibility if available
    if (lhsType.hasStaticShape() && rhsType.hasStaticShape() &&
        resultType.hasStaticShape()) {
      int64_t M = lhsShape[0];
      int64_t K_lhs = lhsShape[1];
      int64_t K_rhs = rhsShape[0];
      int64_t N = rhsShape[1];
      int64_t M_out = resultShape[0];
      int64_t N_out = resultShape[1];

      // Validate dimensions match: lhs(M×K) × rhs(K×N) = result(M×N)
      if (K_lhs != K_rhs) {
        return rewriter.notifyMatchFailure(
            op, "inner dimensions mismatch: lhs K != rhs K");
      }
      if (M != M_out || N != N_out) {
        return rewriter.notifyMatchFailure(op, "output dimensions mismatch");
      }
    }

    // Create constants
    auto i32Ty = rewriter.getI32Type();

    Value idx0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
    Value idx1 = arith::ConstantIndexOp::create(rewriter, loc, 1);
    Value idx32 = arith::ConstantIndexOp::create(rewriter, loc, 32);
    Value idx31 = arith::ConstantIndexOp::create(rewriter, loc, 31);

    Value i32_0 = arith::ConstantIntOp::create(rewriter, loc, i32Ty, 0);
    Value i32_32 = arith::ConstantIntOp::create(rewriter, loc, i32Ty, 32);
    Value i32_2048 = arith::ConstantIntOp::create(rewriter, loc, i32Ty, 2048);
    Value idx2048 = arith::ConstantIndexOp::create(rewriter, loc, 2048);

    // Get dimensions dynamically
    Value dimM = memref::DimOp::create(rewriter, loc, lhs, idx0);
    Value dimK = memref::DimOp::create(rewriter, loc, lhs, idx1);
    Value dimN = memref::DimOp::create(rewriter, loc, rhs, idx1);

    Value M = arith::IndexCastOp::create(rewriter, loc, i32Ty, dimM);
    Value K = arith::IndexCastOp::create(rewriter, loc, i32Ty, dimK);
    Value N = arith::IndexCastOp::create(rewriter, loc, i32Ty, dimN);

    // Calculate numKTiles = (k + 31) / 32
    Value kPlus31 = arith::AddIOp::create(rewriter, loc, dimK, idx31);
    Value kTiles = arith::DivUIOp::create(rewriter, loc, kPlus31, idx32);
    Value kTilesI32 = arith::IndexCastOp::create(rewriter, loc, i32Ty, kTiles);

    // VTCM layout, in 2048-byte slots
    // (k = numKTiles, n = k + numKTiles * numNTiles):
    //   [0, k)   activation tiles
    //   [k, n)   weight tiles
    //   n        accumulator readback / scratch
    //   n + 1    flat out
    //   n + 2..  HMX config (kHmxConfigBytes, placed at the end by
    //            setup_acc_read)
    // hexkl_micro_hmx_config_size() returns 0x4000 in HexKL 1.0.0-beta2 (v75).
    // TODO: check the runtime config size against this reservation (e.g. in
    // the setup_acc_read lowering) so a HexKL upgrade can't silently overlap
    // the config with data.
    constexpr int64_t kHmxConfigBytes = 16384;
    Value tailSlots = arith::ConstantIndexOp::create(
        rewriter, loc, 2 + kHmxConfigBytes / 2048);
    Value fixedSlots = arith::AddIOp::create(rewriter, loc, kTiles, tailSlots);

    Value vtcmFixedBytes =
        arith::MulIOp::create(rewriter, loc, fixedSlots, idx2048);
    Value vtcmTotalBytes =
        arith::ConstantIndexOp::create(rewriter, loc, vtcmSizeInBytes);
    // TODO: this is unsigned; if the fixed slots alone exceed the VTCM size it
    // wraps and nTiles becomes all of N. Clamp at 0 (or fail the match).
    Value vtcmAvailBudget =
        arith::SubIOp::create(rewriter, loc, vtcmTotalBytes, vtcmFixedBytes);

    Value kTilesBytes = arith::MulIOp::create(rewriter, loc, kTiles, idx2048);
    Value nTiles = arith::MinUIOp::create(
        rewriter, loc,
        arith::DivUIOp::create(rewriter, loc, vtcmAvailBudget, kTilesBytes),
        arith::CeilDivUIOp::create(rewriter, loc, dimN, idx32));
    Value nTilesI32 = arith::IndexCastOp::create(rewriter, loc, i32Ty, nTiles);

    Value wtSlots = arith::MulIOp::create(rewriter, loc, kTiles, nTiles);
    Value allocSlots =
        arith::AddIOp::create(rewriter, loc, fixedSlots, wtSlots);
    Value vtcmBytes = arith::MulIOp::create(rewriter, loc, allocSlots, idx2048);

    // Manual VTCM alloc; tag for bufferization and dealloc after outer loop.
    auto vtcmType =
        MemRefType::get({ShapedType::kDynamic}, rewriter.getI8Type(),
                        MemRefLayoutAttrInterface{},
                        IntegerAttr::get(rewriter.getI32Type(), 1));
    auto vtcmAlloc =
        hexagonmem::AllocOp::create(rewriter, loc, vtcmType, vtcmBytes);
    vtcmAlloc->setAttr("bufferization.manual_deallocation",
                       rewriter.getUnitAttr());
    Value vtcm = vtcmAlloc.getResult();

    // Setup HMX accumulator
    hexkl::MicroHMXSetupAccReadF16Op::create(rewriter, loc, vtcm);

    // Loop-invariant offsets (see layout above)
    Value wOff = arith::MulIOp::create(rewriter, loc, kTilesI32, i32_2048);
    Value nTilesPlus1 = arith::AddIOp::create(
        rewriter, loc, nTilesI32,
        arith::ConstantIntOp::create(rewriter, loc, i32Ty, 1));
    Value scrOff = arith::MulIOp::create(rewriter, loc, nTilesPlus1, wOff);
    Value accOff = scrOff;
    Value flatOff = arith::AddIOp::create(rewriter, loc, scrOff, i32_2048);

    // Weight tile (j, kt) lives at wOff + (j * kTiles + kt) * 2048.
    auto wtTileOff = [&](OpBuilder &b, Location l, Value jIdx, Value ktIdx) {
      Value j = arith::IndexCastOp::create(b, l, i32Ty, jIdx);
      Value kt = arith::IndexCastOp::create(b, l, i32Ty, ktIdx);
      Value slot = arith::AddIOp::create(
          b, l, arith::MulIOp::create(b, l, j, kTilesI32), kt);
      return arith::AddIOp::create(b, l, wOff,
                                   arith::MulIOp::create(b, l, slot, i32_2048))
          .getResult();
    };

    // TODO: fall back to the original lowering if nTiles == 0. Today a zero
    // nTiles (one B strip doesn't fit, K > ~40k) makes blockCols 0, so the
    // outer loop below never advances. At minimum floor nTiles at 1.
    Value blockCols = arith::MulIOp::create(rewriter, loc, nTiles, idx32);

    // Outer loop: one resident B block (nTiles N-tiles) per iteration.
    auto outerFor = scf::ForOp::create(
        rewriter, loc, idx0, dimN, blockCols, ValueRange{},
        [&](OpBuilder &b, Location loc, Value blockCol, ValueRange) {
          // First N-tile of this block and its tile count (last may be
          // partial).
          Value firstNTile = arith::DivUIOp::create(b, loc, blockCol, idx32);
          Value tilesLeft = arith::CeilDivUIOp::create(
              b, loc, arith::SubIOp::create(b, loc, dimN, blockCol), idx32);
          Value blockNTiles = arith::MinUIOp::create(b, loc, nTiles, tilesLeft);

          // Load the B weight
          scf::ForOp::create(
              b, loc, idx0, blockNTiles, idx1, ValueRange{},
              [&](OpBuilder &bj, Location loc, Value j, ValueRange) {
                Value colTile = arith::IndexCastOp::create(
                    bj, loc, i32Ty,
                    arith::AddIOp::create(bj, loc, firstNTile, j));
                scf::ForOp::create(
                    bj, loc, idx0, kTiles, idx1, ValueRange{},
                    [&](OpBuilder &bk, Location loc, Value ktIdx, ValueRange) {
                      Value kt =
                          arith::IndexCastOp::create(bk, loc, i32Ty, ktIdx);
                      hexkl::MicroHMXRmToWhF16Op::create(
                          bk, loc, vtcm, wtTileOff(bk, loc, j, ktIdx), rhs, kt,
                          colTile, N);
                      scf::YieldOp::create(bk, loc);
                    });
                scf::YieldOp::create(bj, loc);
              });

          // Every row strip of A activation
          scf::ForOp::create(
              b, loc, idx0, dimM, idx32, ValueRange{},
              [&](OpBuilder &br, Location loc, Value row, ValueRange) {
                Value rowI32 = arith::IndexCastOp::create(br, loc, i32Ty, row);
                Value rowTile = arith::DivUIOp::create(br, loc, rowI32, i32_32);

                // Load the A strip
                scf::ForOp::create(
                    br, loc, idx0, kTiles, idx1, ValueRange{},
                    [&](OpBuilder &bk, Location loc, Value ktIdx, ValueRange) {
                      Value kt =
                          arith::IndexCastOp::create(bk, loc, i32Ty, ktIdx);
                      hexkl::MicroHMXCopySubmatrixToF16Op::create(
                          bk, loc, vtcm, scrOff, lhs, rowTile, kt, M, K);
                      Value actOff =
                          arith::MulIOp::create(bk, loc, kt, i32_2048);
                      hexkl::MicroHMXRmToAhF16Op::create(bk, loc, vtcm, actOff,
                                                         scrOff);
                      scf::YieldOp::create(bk, loc);
                    });

                // One C tile per N-tile of the block
                scf::ForOp::create(
                    br, loc, idx0, blockNTiles, idx1, ValueRange{},
                    [&](OpBuilder &bj, Location loc, Value j, ValueRange) {
                      Value colTile = arith::IndexCastOp::create(
                          bj, loc, i32Ty,
                          arith::AddIOp::create(bj, loc, firstNTile, j));

                      hexkl::MicroHMXAccClearF16Op::create(bj, loc);
                      scf::ForOp::create(
                          bj, loc, idx0, kTiles, idx1, ValueRange{},
                          [&](OpBuilder &bk, Location loc, Value ktIdx,
                              ValueRange) {
                            Value kt = arith::IndexCastOp::create(bk, loc,
                                                                  i32Ty, ktIdx);
                            Value actOff =
                                arith::MulIOp::create(bk, loc, kt, i32_2048);
                            hexkl::MicroHMXMmF16Op::create(
                                bk, loc, vtcm, actOff,
                                wtTileOff(bk, loc, j, ktIdx));
                            scf::YieldOp::create(bk, loc);
                          });

                      hexkl::MicroHMXAccReadF16Op::create(bj, loc, vtcm,
                                                          accOff);
                      hexkl::MicroHMXAhToRmF16Op::create(bj, loc, vtcm, flatOff,
                                                         accOff);
                      hexkl::MicroHMXCopyF16ToF32SubmatrixOp::create(
                          bj, loc, vtcm, flatOff, result, rowTile, colTile, M,
                          N);
                      scf::YieldOp::create(bj, loc);
                    });

                scf::YieldOp::create(br, loc);
              });

          scf::YieldOp::create(b, loc);
        });

    // Explicitly deallocate VTCM buffer to avoid relying on ConvertToHexagonmem
    // rewriting of generic memref.dealloc for dynamic VTCM types.
    rewriter.setInsertionPointAfter(outerFor);
    hexagonmem::DeallocOp::create(rewriter, loc, vtcm);

    rewriter.eraseOp(op);
    return success();
  }
};

void populateDecomposeHexKLMatmulPatterns(RewritePatternSet &patterns) {
  patterns.add<DecomposeHexKLMatmul>(patterns.getContext());
}

struct DecomposeHexKLMatmulPass
    : public ::impl::DecomposeHexKLMatmulBase<DecomposeHexKLMatmulPass> {
  void getDependentDialects(DialectRegistry &registry) const override {
    registry
        .insert<hexkl::HexKLDialect, hexagonmem::HexagonMemDialect,
                arith::ArithDialect, scf::SCFDialect, memref::MemRefDialect>();
  }

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    populateDecomposeHexKLMatmulPatterns(patterns);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns)))) {
      return signalPassFailure();
    }
  }
};

} // namespace

std::unique_ptr<InterfacePass<mlir::FunctionOpInterface>>
hexagon::createDecomposeHexKLMatmulPass() {
  return std::make_unique<DecomposeHexKLMatmulPass>();
}
