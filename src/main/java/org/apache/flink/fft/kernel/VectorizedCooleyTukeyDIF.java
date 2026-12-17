package org.apache.flink.fft.vector;

import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorSpecies;
import jdk.incubator.vector.VectorShuffle;
import jdk.incubator.vector.VectorMask;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;

public final class VectorizedCooleyTukeyDIF {
    private static final VectorSpecies<Float> SPECIES = FloatVector.SPECIES_512;
    private static final int N = 1024;
    private static final int LANES = SPECIES.length(); // 16 lanes for AVX-512

    private final MemorySegment vLutReal;
    private final MemorySegment vLutImag;
    private final int[] stageOffsets;

    // Precomputed shuffles for tail stages to eliminate heap transitions entirely
    private final VectorShuffle<Float> shuffleStride8;
    private final VectorShuffle<Float> shuffleStride4;
    private final VectorShuffle<Float> shuffleStride2;
    private final VectorShuffle<Float> shuffleStride1;

    // Precomputed masks for tail stages to fix the indexVector compilation bug
    private final VectorMask<Float> maskStride8;
    private final VectorMask<Float> maskStride4;
    private final VectorMask<Float> maskStride2;
    private final VectorMask<Float> maskStride1;

    // Pre-aligned vector twiddles for the tail stages to fix the lane-mapping bug
    private final FloatVector[] tailTwiddlesReal = new FloatVector[4]; // index 0=stage6(8), 1=stage7(4), etc.
    private final FloatVector[] tailTwiddlesImag = new FloatVector[4];

    public VectorizedCooleyTukeyDIF(Arena arena) {
        this.vLutReal = arena.allocate((long) 10 * N * Float.BYTES, 64);
        this.vLutImag = arena.allocate((long) 10 * N * Float.BYTES, 64);
        this.stageOffsets = new int[10];

        // Initialize butterfly shuffles
        this.shuffleStride8 = VectorShuffle.fromOp(SPECIES, i -> i ^ 8);
        this.shuffleStride4 = VectorShuffle.fromOp(SPECIES, i -> i ^ 4);
        this.shuffleStride2 = VectorShuffle.fromOp(SPECIES, i -> i ^ 2);
        this.shuffleStride1 = VectorShuffle.fromOp(SPECIES, i -> i ^ 1);

        // Precompute the boolean mask arrays for tail stages
        boolean[] b8 = new boolean[LANES];
        boolean[] b4 = new boolean[LANES];
        boolean[] b2 = new boolean[LANES];
        boolean[] b1 = new boolean[LANES];
        for (int i = 0; i < LANES; i++) {
            b8[i] = (i & 8) != 0;
            b4[i] = (i & 4) != 0;
            b2[i] = (i & 2) != 0;
            b1[i] = (i & 1) != 0;
        }
        this.maskStride8 = VectorMask.fromArray(SPECIES, b8, 0);
        this.maskStride4 = VectorMask.fromArray(SPECIES, b4, 0);
        this.maskStride2 = VectorMask.fromArray(SPECIES, b2, 0);
        this.maskStride1 = VectorMask.fromArray(SPECIES, b1, 0);

        precomputeLUT();
        precomputeTailVectors();
    }

    private void precomputeLUT() {
        int idx = 0;
        for (int stage = 0; stage < 10; stage++) {
            int stride = 512 >> stage;
            stageOffsets[stage] = idx;
            for (int i = 0; i < stride; i++) {
                double angle = -2.0 * Math.PI * i / (stride << 1);
                vLutReal.setAtIndex(ValueLayout.JAVA_FLOAT, idx + i, (float) Math.cos(angle));
                vLutImag.setAtIndex(ValueLayout.JAVA_FLOAT, idx + i, (float) Math.sin(angle));
            }
            idx += stride;
        }
    }

    private void precomputeTailVectors() {
        int[] tailStrides = { 8, 4, 2, 1 };
        for (int t = 0; t < 4; t++) {
            int stride = tailStrides[t];
            int stage = 6 + t;
            int offset = stageOffsets[stage];

            float[] rArr = new float[LANES];
            float[] iArr = new float[LANES];

            for (int lane = 0; lane < LANES; lane++) {
                int twiddleIdx = lane % stride;
                rArr[lane] = vLutReal.getAtIndex(ValueLayout.JAVA_FLOAT, offset + twiddleIdx);
                iArr[lane] = vLutImag.getAtIndex(ValueLayout.JAVA_FLOAT, offset + twiddleIdx);
            }
            tailTwiddlesReal[t] = FloatVector.fromArray(SPECIES, rArr, 0);
            tailTwiddlesImag[t] = FloatVector.fromArray(SPECIES, iArr, 0);
        }
    }

    public void transform(MemorySegment rSeg, MemorySegment iSeg) {
        ByteOrder nativeOrder = ByteOrder.nativeOrder();

        // =========================================================================
        // PART 1: MACRO STAGES (Stride >= 16)
        // =========================================================================
        int stage = 0;
        for (; stage < 10; stage++) {
            int stride = 512 >> stage;
            if (stride < LANES)
                break;

            int blocks = 1 << stage;
            int offset = stageOffsets[stage];

            for (int b = 0; b < blocks; b++) {
                int start = b * (stride << 1);
                for (int i = 0; i < stride; i += LANES) {
                    long topOffset = (long) (start + i) * Float.BYTES;
                    long botOffset = (long) (start + i + stride) * Float.BYTES;

                    FloatVector vrTop = FloatVector.fromMemorySegment(SPECIES, rSeg, topOffset, nativeOrder);
                    FloatVector viTop = FloatVector.fromMemorySegment(SPECIES, iSeg, topOffset, nativeOrder);
                    FloatVector vrBot = FloatVector.fromMemorySegment(SPECIES, rSeg, botOffset, nativeOrder);
                    FloatVector viBot = FloatVector.fromMemorySegment(SPECIES, iSeg, botOffset, nativeOrder);

                    long twiddleOffset = (long) (offset + i) * Float.BYTES;
                    FloatVector vwr = FloatVector.fromMemorySegment(SPECIES, vLutReal, twiddleOffset, nativeOrder);
                    FloatVector vwi = FloatVector.fromMemorySegment(SPECIES, vLutImag, twiddleOffset, nativeOrder);

                    FloatVector vrTopNew = vrTop.add(vrBot);
                    FloatVector viTopNew = viTop.add(viBot);
                    FloatVector vrBotDiff = vrTop.sub(vrBot);
                    FloatVector viBotDiff = viTop.sub(viBot);

                    vrTopNew.intoMemorySegment(rSeg, topOffset, nativeOrder);
                    viTopNew.intoMemorySegment(iSeg, topOffset, nativeOrder);

                    FloatVector rotR = vrBotDiff.mul(vwr).sub(viBotDiff.mul(vwi));
                    FloatVector rotI = vrBotDiff.mul(vwi).add(viBotDiff.mul(vwr));

                    rotR.intoMemorySegment(rSeg, botOffset, nativeOrder);
                    rotI.intoMemorySegment(iSeg, botOffset, nativeOrder);
                }
            }
        }

        // =========================================================================
        // PART 2: INTRA-VECTOR SHUFFLE TAIL STAGES (Stride < 16)
        // =========================================================================
        for (; stage < 10; stage++) {
            int stride = 512 >> stage;
            int tailIdx = stage - 6;

            VectorShuffle<Float> currentShuffle = switch (stride) {
                case 8 -> shuffleStride8;
                case 4 -> shuffleStride4;
                case 2 -> shuffleStride2;
                case 1 -> shuffleStride1;
                default -> throw new IllegalStateException("Unexpected stride: " + stride);
            };

            // Select the precomputed mask instead of calculating it via nonexistent API
            // symbols
            VectorMask<Float> mask = switch (stride) {
                case 8 -> maskStride8;
                case 4 -> maskStride4;
                case 2 -> maskStride2;
                case 1 -> maskStride1;
                default -> throw new IllegalStateException("Unexpected stride: " + stride);
            };

            FloatVector vwr = tailTwiddlesReal[tailIdx];
            FloatVector vwi = tailTwiddlesImag[tailIdx];

            for (int i = 0; i < N; i += LANES) {
                long byteOffset = (long) i * Float.BYTES;

                FloatVector vr = FloatVector.fromMemorySegment(SPECIES, rSeg, byteOffset, nativeOrder);
                FloatVector vi = FloatVector.fromMemorySegment(SPECIES, iSeg, byteOffset, nativeOrder);

                FloatVector vrPartner = vr.rearrange(currentShuffle);
                FloatVector viPartner = vi.rearrange(currentShuffle);

                FloatVector vrNew = vr.add(vrPartner).blend(vrPartner.sub(vr), mask);
                FloatVector viNew = vi.add(viPartner).blend(viPartner.sub(vi), mask);

                // Apply the pre-aligned lane twiddles
                FloatVector rotR = vrNew.mul(vwr).sub(viNew.mul(vwi));
                FloatVector rotI = vrNew.mul(vwi).add(viNew.mul(vwr));

                vrNew = vrNew.blend(rotR, mask);
                viNew = viNew.blend(rotI, mask);

                vrNew.intoMemorySegment(rSeg, byteOffset, nativeOrder);
                viNew.intoMemorySegment(iSeg, byteOffset, nativeOrder);
            }
        }

        // =========================================================================
        // PART 3: IN-PLACE SEGMENT BIT REVERSAL
        // =========================================================================
        for (int i = 0; i < N; i++) {
            int target = Integer.reverse(i) >>> (32 - 10);
            if (i < target) {
                float tempR = rSeg.getAtIndex(ValueLayout.JAVA_FLOAT, i);
                float tempI = iSeg.getAtIndex(ValueLayout.JAVA_FLOAT, i);

                rSeg.setAtIndex(ValueLayout.JAVA_FLOAT, i, rSeg.getAtIndex(ValueLayout.JAVA_FLOAT, target));
                iSeg.setAtIndex(ValueLayout.JAVA_FLOAT, i, iSeg.getAtIndex(ValueLayout.JAVA_FLOAT, target));

                rSeg.setAtIndex(ValueLayout.JAVA_FLOAT, target, tempR);
                iSeg.setAtIndex(ValueLayout.JAVA_FLOAT, target, tempI);
            }
        }
    }
}
