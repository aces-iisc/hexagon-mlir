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

constexpr int64_t kMaxDma2DField = 0xFFFF;

constexpr bool kBViaAhShuffle = true;

static bool isDmaCompatible(MemRefType t) {
  if (isInVTCMAddressSpace(t))
    return false;

  SmallVector<int64_t> strides;
  int64_t offset;
  if (failed(t.getStridesAndOffset(strides, offset)))
    return false;
  if (strides[1] != 1 || ShapedType::isDynamic(strides[0]))
    return false;
  int64_t elemBytes = t.getElementTypeBitWidth() / 8;
  return strides[0] * elemBytes <= kMaxDma2DField;
}

static Value createDdrTileView(OpBuilder &b, Location loc, Value mem, Value row,
                               Value col) {
  SmallVector<OpFoldResult> offsets{row, col};
  SmallVector<OpFoldResult> sizes(2, b.getIndexAttr(32));
  SmallVector<OpFoldResult> strides(2, b.getIndexAttr(1));
  return memref::SubViewOp::create(b, loc, mem, offsets, sizes, strides);
}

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
    // (k = numKTiles, n = k + numKTiles * numNTiles, r = k if A is DMA'd
    // else 0):
    //   [0, k)       activation tiles
    //   [k, n)       weight tiles
    //   [n, n + r)   raw tiles: 2D DMA targets, one dense row-major 32x32
    //                tile per K tile (only when A or B can be DMA'd). Used
    //                for one B column at a time while converting a B block,
    //                then for the A strip; the two phases never overlap.
    //   n + r        accumulator readback / scratch
    //   n + r + 1    flat out
    //   n + r + 2..  HMX config (kHmxConfigBytes, placed at the end by
    //                setup_acc_read)
    // hexkl_micro_hmx_config_size() returns 0x4000 in HexKL 1.0.0-beta2 (v75).
    // TODO: check the runtime config size against this reservation (e.g. in
    // the setup_acc_read lowering) so a HexKL upgrade can't silently overlap
    // the config with data.
    constexpr int64_t kHmxConfigBytes = 16384;
    Value tailSlots = arith::ConstantIndexOp::create(
        rewriter, loc, 2 + kHmxConfigBytes / 2048);
    // Full A tiles are fetched by 2D DMA into the raw A region; edge tiles
    // fall back to copy_submatrix_to_f16
    bool aDma = isDmaCompatible(lhsType);
    // Full B tiles are fetched by 2D DMA into the raw region and converted
    // with HVX rm_to_ah; edge tiles fall back to scalar rm_to_wh
    bool bDma = kBViaAhShuffle && rhsType.getElementType().isF16() &&
                isDmaCompatible(rhsType);
    Value rawSlots = (aDma || bDma) ? kTiles : idx0;
    Value fixedSlots = arith::AddIOp::create(
        rewriter, loc, arith::AddIOp::create(rewriter, loc, kTiles, rawSlots),
        tailSlots);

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
    // Raw A region starts at slot n = k + k * nTiles.
    Value rawBaseSlot = arith::AddIOp::create(
        rewriter, loc, kTiles,
        arith::MulIOp::create(rewriter, loc, kTiles, nTiles));
    Value scrSlot = arith::AddIOp::create(rewriter, loc, rawBaseSlot, rawSlots);
    Value scrOff = arith::MulIOp::create(
        rewriter, loc,
        arith::IndexCastOp::create(rewriter, loc, i32Ty, scrSlot), i32_2048);
    Value accOff = scrOff;
    Value flatOff = arith::AddIOp::create(rewriter, loc, scrOff, i32_2048);

    // Weight tile (j, kt) lives at wOff + (j * kTiles + kt) * 2048
    auto wtTileOff = [&](OpBuilder &b, Location l, Value jIdx, Value ktIdx) {
      Value j = arith::IndexCastOp::create(b, l, i32Ty, jIdx);
      Value kt = arith::IndexCastOp::create(b, l, i32Ty, ktIdx);
      Value slot = arith::AddIOp::create(
          b, l, arith::MulIOp::create(b, l, j, kTilesI32), kt);
      return arith::AddIOp::create(b, l, wOff,
                                   arith::MulIOp::create(b, l, slot, i32_2048))
          .getResult();
    };

    Value aTag, lhsRowStride, aDmaOk;
    Value rhsRowStride, bDmaOk;
    Value kFull = arith::DivUIOp::create(rewriter, loc, dimK, idx32);
    auto rawTileType = MemRefType::get(
        {32, 32}, lhsType.getElementType(), MemRefLayoutAttrInterface{},
        IntegerAttr::get(rewriter.getI32Type(), 1));
    auto rawBTileType = MemRefType::get(
        {32, 32}, rhsType.getElementType(), MemRefLayoutAttrInterface{},
        IntegerAttr::get(rewriter.getI32Type(), 1));
    auto rowStrideFits = [&](Value operand, MemRefType t, Value &rowStride) {
      rowStride =
          memref::ExtractStridedMetadataOp::create(rewriter, loc, operand)
              .getStrides()[0];
      Value strideBytes = arith::MulIOp::create(
          rewriter, loc, rowStride,
          arith::ConstantIndexOp::create(rewriter, loc,
                                         t.getElementTypeBitWidth() / 8));
      return arith::CmpIOp::create(
                 rewriter, loc, arith::CmpIPredicate::ule, strideBytes,
                 arith::ConstantIndexOp::create(rewriter, loc, kMaxDma2DField))
          .getResult();
    };
    if (aDma || bDma)
      aTag = memref::AllocaOp::create(
          rewriter, loc,
          MemRefType::get({ShapedType::kDynamic}, rewriter.getI32Type()),
          ValueRange{kTiles});
    if (aDma)
      aDmaOk = rowStrideFits(lhs, lhsType, lhsRowStride);
    if (bDma)
      bDmaOk = rowStrideFits(rhs, rhsType, rhsRowStride);
    // Byte offset (index) of raw A tile kt
    auto rawTileByteOff = [&](OpBuilder &b, Location l, Value ktIdx) {
      return arith::MulIOp::create(
                 b, l, arith::AddIOp::create(b, l, rawBaseSlot, ktIdx), idx2048)
          .getResult();
    };

    bool outF16 = resultType.getElementType().isF16();
    bool cDma = outF16 && isDmaCompatible(resultType);
    Value cTag, resRowStride, cDmaOk;
    if (cDma) {
      cTag = memref::AllocaOp::create(
          rewriter, loc, MemRefType::get({}, rewriter.getI32Type()));
      resRowStride =
          memref::ExtractStridedMetadataOp::create(rewriter, loc, result)
              .getStrides()[0];
      Value strideBytes = arith::MulIOp::create(
          rewriter, loc, resRowStride,
          arith::ConstantIndexOp::create(rewriter, loc, 2));
      cDmaOk = arith::CmpIOp::create(
          rewriter, loc, arith::CmpIPredicate::ule, strideBytes,
          arith::ConstantIndexOp::create(rewriter, loc, kMaxDma2DField));
    }
    auto flatTileType = MemRefType::get(
        {32, 32}, rewriter.getF16Type(), MemRefLayoutAttrInterface{},
        IntegerAttr::get(rewriter.getI32Type(), 1));
    Value flatByte = arith::MulIOp::create(
        rewriter, loc, arith::AddIOp::create(rewriter, loc, scrSlot, idx1),
        idx2048);

    // TODO: fall back to the original lowering if nTiles == 0. Today a zero
    // nTiles (one B strip doesn't fit, K > ~40k) makes blockCols 0, so the
    // outer loop below never advances. At minimum floor nTiles at 1.
    Value blockCols = arith::MulIOp::create(rewriter, loc, nTiles, idx32);

    // Outer loop: one resident B block (nTiles N-tiles) per iteration
    auto outerFor = scf::ForOp::create(
        rewriter, loc, idx0, dimN, blockCols, ValueRange{},
        [&](OpBuilder &b, Location loc, Value blockCol, ValueRange) {
          // First N-tile of this block and its tile count
          Value firstNTile = arith::DivUIOp::create(b, loc, blockCol, idx32);
          Value tilesLeft = arith::CeilDivUIOp::create(
              b, loc, arith::SubIOp::create(b, loc, dimN, blockCol), idx32);
          Value blockNTiles = arith::MinUIOp::create(b, loc, nTiles, tilesLeft);

          auto scalarBTile = [&](OpBuilder &bk, Location l, Value j,
                                 Value ktIdx) {
            Value colTile = arith::IndexCastOp::create(
                bk, l, i32Ty, arith::AddIOp::create(bk, l, firstNTile, j));
            Value kt = arith::IndexCastOp::create(bk, l, i32Ty, ktIdx);
            hexkl::MicroHMXRmToWhF16Op::create(
                bk, l, vtcm, wtTileOff(bk, l, j, ktIdx), rhs, kt, colTile, N);
          };

          if (bDma) {
            scf::ForOp::create(
                b, loc, idx0, blockNTiles, idx1, ValueRange{},
                [&](OpBuilder &bj, Location loc, Value j, ValueRange) {
                  Value col = arith::MulIOp::create(
                      bj, loc, arith::AddIOp::create(bj, loc, firstNTile, j),
                      idx32);
                  Value colDma = arith::AndIOp::create(
                      bj, loc,
                      arith::CmpIOp::create(
                          bj, loc, arith::CmpIPredicate::ule,
                          arith::AddIOp::create(bj, loc, col, idx32), dimN),
                      bDmaOk);

                  scf::IfOp::create(
                      bj, loc, colDma, [&](OpBuilder &bi, Location loc) {
                        scf::ForOp::create(
                            bi, loc, idx0, kFull, idx1, ValueRange{},
                            [&](OpBuilder &bk, Location loc, Value ktIdx,
                                ValueRange) {
                              Value krow =
                                  arith::MulIOp::create(bk, loc, ktIdx, idx32);
                              Value dst = memref::ViewOp::create(
                                  bk, loc, rawBTileType, vtcm,
                                  rawTileByteOff(bk, loc, ktIdx), ValueRange{});
                              memref::DmaStartOp::create(
                                  bk, loc,
                                  createDdrTileView(bk, loc, rhs, krow, col),
                                  ValueRange{idx0, idx0}, dst,
                                  ValueRange{idx0, idx0},
                                  arith::ConstantIndexOp::create(bk, loc,
                                                                 32 * 32),
                                  aTag, ValueRange{ktIdx}, rhsRowStride, idx32);
                              scf::YieldOp::create(bk, loc);
                            });
                        scf::YieldOp::create(bi, loc);
                      });

                  scf::ForOp::create(
                      bj, loc, idx0, kTiles, idx1, ValueRange{},
                      [&](OpBuilder &bk, Location loc, Value ktIdx,
                          ValueRange) {
                        Value useDma = arith::AndIOp::create(
                            bk, loc, colDma,
                            arith::CmpIOp::create(bk, loc,
                                                  arith::CmpIPredicate::ult,
                                                  ktIdx, kFull));
                        scf::IfOp::create(
                            bk, loc, useDma,
                            [&](OpBuilder &bt, Location loc) {
                              memref::DmaWaitOp::create(
                                  bt, loc, aTag, ValueRange{ktIdx}, idx1);
                              Value raw = arith::IndexCastOp::create(
                                  bt, loc, i32Ty,
                                  rawTileByteOff(bt, loc, ktIdx));
                              hexkl::MicroHMXRmToAhF16Op::create(
                                  bt, loc, vtcm, wtTileOff(bt, loc, j, ktIdx),
                                  raw);
                              scf::YieldOp::create(bt, loc);
                            },
                            [&](OpBuilder &be, Location loc) {
                              scalarBTile(be, loc, j, ktIdx);
                              scf::YieldOp::create(be, loc);
                            });
                        scf::YieldOp::create(bk, loc);
                      });
                  scf::YieldOp::create(bj, loc);
                });
          } else {
            scf::ForOp::create(
                b, loc, idx0, blockNTiles, idx1, ValueRange{},
                [&](OpBuilder &bj, Location loc, Value j, ValueRange) {
                  scf::ForOp::create(bj, loc, idx0, kTiles, idx1, ValueRange{},
                                     [&](OpBuilder &bk, Location loc,
                                         Value ktIdx, ValueRange) {
                                       scalarBTile(bk, loc, j, ktIdx);
                                       scf::YieldOp::create(bk, loc);
                                     });
                  scf::YieldOp::create(bj, loc);
                });
          }

          // Every row strip of A activation
          scf::ForOp::create(
              b, loc, idx0, dimM, idx32, ValueRange{},
              [&](OpBuilder &br, Location loc, Value row, ValueRange) {
                Value rowI32 = arith::IndexCastOp::create(br, loc, i32Ty, row);
                Value rowTile = arith::DivUIOp::create(br, loc, rowI32, i32_32);

                // Epilogue path for one A tile: DDR -> scratch with zero
                // padding, then scratch -> activation layout.
                auto copyATile = [&](OpBuilder &bk, Location l, Value kt) {
                  hexkl::MicroHMXCopySubmatrixToF16Op::create(
                      bk, l, vtcm, scrOff, lhs, rowTile, kt, M, K);
                  hexkl::MicroHMXRmToAhF16Op::create(
                      bk, l, vtcm, arith::MulIOp::create(bk, l, kt, i32_2048),
                      scrOff);
                };

                if (!aDma) {
                  scf::ForOp::create(br, loc, idx0, kTiles, idx1, ValueRange{},
                                     [&](OpBuilder &bk, Location loc,
                                         Value ktIdx, ValueRange) {
                                       copyATile(bk, loc,
                                                 arith::IndexCastOp::create(
                                                     bk, loc, i32Ty, ktIdx));
                                       scf::YieldOp::create(bk, loc);
                                     });
                } else {
                  // Full 32-row strip and stride fits: DMA every full K tile
                  Value rowEnd = arith::AddIOp::create(br, loc, row, idx32);
                  Value stripDma = arith::AndIOp::create(
                      br, loc,
                      arith::CmpIOp::create(br, loc, arith::CmpIPredicate::ule,
                                            rowEnd, dimM),
                      aDmaOk);

                  // Issue all full-tile DMAs for the strip first
                  scf::IfOp::create(
                      br, loc, stripDma, [&](OpBuilder &bi, Location loc) {
                        scf::ForOp::create(
                            bi, loc, idx0, kFull, idx1, ValueRange{},
                            [&](OpBuilder &bk, Location loc, Value ktIdx,
                                ValueRange) {
                              Value col =
                                  arith::MulIOp::create(bk, loc, ktIdx, idx32);
                              Value dst = memref::ViewOp::create(
                                  bk, loc, rawTileType, vtcm,
                                  rawTileByteOff(bk, loc, ktIdx), ValueRange{});
                              memref::DmaStartOp::create(
                                  bk, loc,
                                  createDdrTileView(bk, loc, lhs, row, col),
                                  ValueRange{idx0, idx0}, dst,
                                  ValueRange{idx0, idx0},
                                  arith::ConstantIndexOp::create(bk, loc,
                                                                 32 * 32),
                                  aTag, ValueRange{ktIdx}, lhsRowStride, idx32);
                              scf::YieldOp::create(bk, loc);
                            });
                        scf::YieldOp::create(bi, loc);
                      });

                  // Convert each K tile
                  scf::ForOp::create(
                      br, loc, idx0, kTiles, idx1, ValueRange{},
                      [&](OpBuilder &bk, Location loc, Value ktIdx,
                          ValueRange) {
                        Value kt =
                            arith::IndexCastOp::create(bk, loc, i32Ty, ktIdx);
                        Value useDma = arith::AndIOp::create(
                            bk, loc, stripDma,
                            arith::CmpIOp::create(bk, loc,
                                                  arith::CmpIPredicate::ult,
                                                  ktIdx, kFull));
                        scf::IfOp::create(
                            bk, loc, useDma,
                            [&](OpBuilder &bt, Location loc) {
                              memref::DmaWaitOp::create(
                                  bt, loc, aTag, ValueRange{ktIdx}, idx1);
                              Value raw = arith::IndexCastOp::create(
                                  bt, loc, i32Ty,
                                  rawTileByteOff(bt, loc, ktIdx));
                              hexkl::MicroHMXRmToAhF16Op::create(
                                  bt, loc, vtcm,
                                  arith::MulIOp::create(bt, loc, kt, i32_2048),
                                  raw);
                              scf::YieldOp::create(bt, loc);
                            },
                            [&](OpBuilder &be, Location loc) {
                              copyATile(be, loc, kt);
                              scf::YieldOp::create(be, loc);
                            });
                        scf::YieldOp::create(bk, loc);
                      });
                }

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
                      if (outF16) {
                        Value col = arith::MulIOp::create(
                            bj, loc,
                            arith::AddIOp::create(bj, loc, firstNTile, j),
                            idx32);
                        Value flat =
                            memref::ViewOp::create(bj, loc, flatTileType, vtcm,
                                                   flatByte, ValueRange{});
                        Value rows = arith::MinUIOp::create(
                            bj, loc, idx32,
                            arith::SubIOp::create(bj, loc, dimM, row));
                        Value cols = arith::MinUIOp::create(
                            bj, loc, idx32,
                            arith::SubIOp::create(bj, loc, dimN, col));

                        if (!cDma) {
                          // fallback
                          scf::ForOp::create(
                              bj, loc, idx0, rows, idx1, ValueRange{},
                              [&](OpBuilder &br, Location l, Value r,
                                  ValueRange) {
                                scf::ForOp::create(
                                    br, l, idx0, cols, idx1, ValueRange{},
                                    [&](OpBuilder &bc, Location l, Value c,
                                        ValueRange) {
                                      Value v = memref::LoadOp::create(
                                          bc, l, flat, ValueRange{r, c});
                                      memref::StoreOp::create(
                                          bc, l, v, result,
                                          ValueRange{arith::AddIOp::create(
                                                         bc, l, row, r),
                                                     arith::AddIOp::create(
                                                         bc, l, col, c)});
                                      scf::YieldOp::create(bc, l);
                                    });
                                scf::YieldOp::create(br, l);
                              });
                          scf::YieldOp::create(bj, loc);
                          return;
                        }

                        Value full = arith::AndIOp::create(
                            bj, loc,
                            arith::AndIOp::create(
                                bj, loc,
                                arith::CmpIOp::create(bj, loc,
                                                      arith::CmpIPredicate::eq,
                                                      rows, idx32),
                                arith::CmpIOp::create(bj, loc,
                                                      arith::CmpIPredicate::eq,
                                                      cols, idx32)),
                            cDmaOk);
                        scf::IfOp::create(
                            bj, loc, full,
                            [&](OpBuilder &bt, Location l) {
                              memref::DmaStartOp::create(
                                  bt, l, flat, ValueRange{idx0, idx0},
                                  createDdrTileView(bt, l, result, row, col),
                                  ValueRange{idx0, idx0},
                                  arith::ConstantIndexOp::create(bt, l,
                                                                 32 * 32),
                                  cTag, ValueRange{}, resRowStride, idx32);
                              memref::DmaWaitOp::create(bt, l, cTag,
                                                        ValueRange{}, idx1);
                              scf::YieldOp::create(bt, l);
                            },
                            [&](OpBuilder &be, Location l) {
                              // Edge tile: one contiguous 1D DMA per valid row
                              scf::ForOp::create(
                                  be, l, idx0, rows, idx1, ValueRange{},
                                  [&](OpBuilder &br, Location l, Value r,
                                      ValueRange) {
                                    memref::DmaStartOp::create(
                                        br, l, flat, ValueRange{r, idx0},
                                        result,
                                        ValueRange{arith::AddIOp::create(
                                                       br, l, row, r),
                                                   col},
                                        cols, cTag, ValueRange{});
                                    memref::DmaWaitOp::create(
                                        br, l, cTag, ValueRange{}, idx1);
                                    scf::YieldOp::create(br, l);
                                  });
                              scf::YieldOp::create(be, l);
                            });

                      } else {
                        // fallback to f16 to f32 copy
                        hexkl::MicroHMXCopyF16ToF32SubmatrixOp::create(
                            bj, loc, vtcm, flatOff, result, rowTile, colTile, M,
                            N);
                      }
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
