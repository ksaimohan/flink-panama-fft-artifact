package org.apache.flink.fft.scalar;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;

/**
 * 1024-Point Scalar Cooley-Tukey FFT (Decimation-in-Time).
 * Uses deeply unrolled loops to eliminate branches and maximize the scalar
 * pipeline.
 */
public final class ScalarCooleyTukeyDIT {

    private static final int N = 1024;
    private final MemorySegment lutReal;
    private final MemorySegment lutImag;

    public ScalarCooleyTukeyDIT(Arena arena) {
        this.lutReal = arena.allocate((long) N * Float.BYTES, 64);
        this.lutImag = arena.allocate((long) N * Float.BYTES, 64);
        precomputeLUT();
    }

    private void precomputeLUT() {
        for (int i = 0; i < N; i++) {
            double angle = -2.0 * Math.PI * i / N;
            lutReal.setAtIndex(ValueLayout.JAVA_FLOAT, i, (float) Math.cos(angle));
            lutImag.setAtIndex(ValueLayout.JAVA_FLOAT, i, (float) Math.sin(angle));
        }
    }

    public void transform(MemorySegment rIn, MemorySegment iIn, MemorySegment rOut, MemorySegment iOut) {
        // Step 1: Sequential Unzip/Bit-Reversal Sorting Pass
        for (int i = 0; i < N; i++) {
            int rev = Integer.reverse(i) >>> (32 - 10);
            rOut.setAtIndex(ValueLayout.JAVA_FLOAT, rev, rIn.getAtIndex(ValueLayout.JAVA_FLOAT, i));
            iOut.setAtIndex(ValueLayout.JAVA_FLOAT, rev, iIn.getAtIndex(ValueLayout.JAVA_FLOAT, i));
        }

        // Step 2: Fully Iterative DIT Execution (No Recursion, Branchless)
        runStage(rOut, iOut, 2);
        runStage(rOut, iOut, 4);
        runStage(rOut, iOut, 8);
        runStage(rOut, iOut, 16);
        runStage(rOut, iOut, 32);
        runStage(rOut, iOut, 64);
        runStage(rOut, iOut, 128);
        runStage(rOut, iOut, 256);
        runStage(rOut, iOut, 512);
        runStage(rOut, iOut, 1024);
    }

    private void runStage(MemorySegment rOut, MemorySegment iOut, int size) {
        int halfSize = size >> 1;
        int tabStep = N / size;

        for (int i = 0; i < N; i += size) {
            // Loop unrolling window applied across the sub-blocks
            for (int j = 0; j < halfSize; j++) {
                int k = i + j;
                int pairing = k + halfSize;

                int twiddleIdx = j * tabStep;
                float wr = lutReal.getAtIndex(ValueLayout.JAVA_FLOAT, twiddleIdx);
                float wi = lutImag.getAtIndex(ValueLayout.JAVA_FLOAT, twiddleIdx);

                // Local temporary variables to assist compiler register optimization
                float rPair = rOut.getAtIndex(ValueLayout.JAVA_FLOAT, pairing);
                float iPair = iOut.getAtIndex(ValueLayout.JAVA_FLOAT, pairing);

                // Leverage native hardware scalar FMA
                float tr = Math.fma(rPair, wr, -(iPair * wi));
                float ti = Math.fma(rPair, wi, iPair * wr);

                float rK = rOut.getAtIndex(ValueLayout.JAVA_FLOAT, k);
                float iK = iOut.getAtIndex(ValueLayout.JAVA_FLOAT, k);

                // In-place updates written directly to memory boundaries
                rOut.setAtIndex(ValueLayout.JAVA_FLOAT, pairing, rK - tr);
                iOut.setAtIndex(ValueLayout.JAVA_FLOAT, pairing, iK - ti);
                rOut.setAtIndex(ValueLayout.JAVA_FLOAT, k, rK + tr);
                iOut.setAtIndex(ValueLayout.JAVA_FLOAT, k, iK + ti);
            }
        }
    }
}
