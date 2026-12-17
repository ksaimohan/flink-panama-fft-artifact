package org.apache.flink.fft.benchmark;

import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorMask;
import jdk.incubator.vector.VectorShuffle;
import jdk.incubator.vector.VectorSpecies;
import org.apache.flink.fft.scalar.ScalarCooleyTukeyDIT;
import org.apache.flink.fft.vector.VectorizedCooleyTukeyDIF;
import org.openjdk.jmh.annotations.*;
import org.openjdk.jmh.infra.Blackhole;
import org.openjdk.jmh.runner.Runner;
import org.openjdk.jmh.runner.options.Options;
import org.openjdk.jmh.runner.options.OptionsBuilder;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.util.Random;
import java.util.concurrent.TimeUnit;

@BenchmarkMode(Mode.Throughput)
@OutputTimeUnit(TimeUnit.MICROSECONDS)
@Warmup(iterations = 5, time = 1, timeUnit = TimeUnit.SECONDS)
@Measurement(iterations = 10, time = 1, timeUnit = TimeUnit.SECONDS)
@Fork(value = 1, jvmArgsAppend = {
        "--add-modules=jdk.incubator.vector",
        "--add-opens=java.base/java.nio=ALL-UNNAMED",
        "-XX:+UnlockDiagnosticVMOptions",
        "-XX:+UseSuperWord",
        "-Xms16g", "-Xmx16g",
        "-XX:CompileThreshold=100"
})
@State(Scope.Thread)
public class FftAblationBenchmark {
    private static final int N = 1024;
    private static final VectorSpecies<Float> SPECIES = FloatVector.SPECIES_512;
    private static final int LANES = SPECIES.length(); // 16

    private Arena arena;
    private long byteSize;

    // Off-heap buffers
    private MemorySegment pristineRealSeg, pristineImagSeg;
    private MemorySegment workRealSeg, workImagSeg;
    private MemorySegment outRealSeg, outImagSeg;
    private MemorySegment interleavedSeg; // [R0, I0, R1, I1, ...] = 2048 floats

    // On-heap buffers
    private float[] pristineRealArr, pristineImagArr;
    private float[] workRealArr, workImagArr;

    // Precomputed LUTs
    private float[][] stageTwidRealArr, stageTwidImagArr;
    private MemorySegment vLutReal, vLutImag;
    private int[] stageOffsets;

    // Tail shuffles/masks/twiddles for On-Heap Panama
    private VectorShuffle<Float> shuf8, shuf4, shuf2, shuf1;
    private VectorMask<Float> mask8, mask4, mask2, mask1;
    private FloatVector[] tailTwidR = new FloatVector[4];
    private FloatVector[] tailTwidI = new FloatVector[4];

    // Existing kernels
    private ScalarCooleyTukeyDIT scalarDIT;
    private VectorizedCooleyTukeyDIF vectorizedOffHeapDIF;

    @Setup(Level.Trial)
    public void setup() {
        this.arena = Arena.ofConfined();
        this.byteSize = (long) N * Float.BYTES;

        this.scalarDIT = new ScalarCooleyTukeyDIT(arena);
        this.vectorizedOffHeapDIF = new VectorizedCooleyTukeyDIF(arena);

        this.pristineRealSeg = arena.allocate(byteSize, 64);
        this.pristineImagSeg = arena.allocate(byteSize, 64);
        this.workRealSeg = arena.allocate(byteSize, 64);
        this.workImagSeg = arena.allocate(byteSize, 64);
        this.outRealSeg = arena.allocate(byteSize, 64);
        this.outImagSeg = arena.allocate(byteSize, 64);
        this.interleavedSeg = arena.allocate(byteSize * 2, 64);

        this.pristineRealArr = new float[N];
        this.pristineImagArr = new float[N];
        this.workRealArr = new float[N];
        this.workImagArr = new float[N];

        Random rand = new Random(42);
        for (int i = 0; i < N; i++) {
            float r = rand.nextFloat();
            float im = rand.nextFloat();
            pristineRealSeg.setAtIndex(ValueLayout.JAVA_FLOAT, i, r);
            pristineImagSeg.setAtIndex(ValueLayout.JAVA_FLOAT, i, im);
            pristineRealArr[i] = r;
            pristineImagArr[i] = im;
        }

        // Precompute DIF LUTs for on-heap & scalar DIF ablations
        this.stageTwidRealArr = new float[10][];
        this.stageTwidImagArr = new float[10][];
        this.vLutReal = arena.allocate(10L * N * Float.BYTES, 64);
        this.vLutImag = arena.allocate(10L * N * Float.BYTES, 64);
        this.stageOffsets = new int[10];

        int idx = 0;
        for (int stage = 0; stage < 10; stage++) {
            int stride = 512 >> stage;
            stageOffsets[stage] = idx;
            stageTwidRealArr[stage] = new float[stride];
            stageTwidImagArr[stage] = new float[stride];
            for (int i = 0; i < stride; i++) {
                double angle = -2.0 * Math.PI * i / (stride << 1);
                float wr = (float) Math.cos(angle);
                float wi = (float) Math.sin(angle);
                stageTwidRealArr[stage][i] = wr;
                stageTwidImagArr[stage][i] = wi;
                vLutReal.setAtIndex(ValueLayout.JAVA_FLOAT, idx + i, wr);
                vLutImag.setAtIndex(ValueLayout.JAVA_FLOAT, idx + i, wi);
            }
            idx += stride;
        }

        this.shuf8 = VectorShuffle.fromOp(SPECIES, i -> i ^ 8);
        this.shuf4 = VectorShuffle.fromOp(SPECIES, i -> i ^ 4);
        this.shuf2 = VectorShuffle.fromOp(SPECIES, i -> i ^ 2);
        this.shuf1 = VectorShuffle.fromOp(SPECIES, i -> i ^ 1);

        boolean[] b8 = new boolean[LANES], b4 = new boolean[LANES], b2 = new boolean[LANES], b1 = new boolean[LANES];
        for (int i = 0; i < LANES; i++) {
            b8[i] = (i & 8) != 0; b4[i] = (i & 4) != 0; b2[i] = (i & 2) != 0; b1[i] = (i & 1) != 0;
        }
        this.mask8 = VectorMask.fromArray(SPECIES, b8, 0);
        this.mask4 = VectorMask.fromArray(SPECIES, b4, 0);
        this.mask2 = VectorMask.fromArray(SPECIES, b2, 0);
        this.mask1 = VectorMask.fromArray(SPECIES, b1, 0);

        int[] tailStrides = {8, 4, 2, 1};
        for (int t = 0; t < 4; t++) {
            int stride = tailStrides[t];
            int stage = 6 + t;
            float[] rA = new float[LANES], iA = new float[LANES];
            for (int lane = 0; lane < LANES; lane++) {
                rA[lane] = stageTwidRealArr[stage][lane % stride];
                iA[lane] = stageTwidImagArr[stage][lane % stride];
            }
            tailTwidR[t] = FloatVector.fromArray(SPECIES, rA, 0);
            tailTwidI[t] = FloatVector.fromArray(SPECIES, iA, 0);
        }
    }

    @Setup(Level.Invocation)
    public void resetBuffers() {
        MemorySegment.copy(pristineRealSeg, 0, workRealSeg, 0, byteSize);
        MemorySegment.copy(pristineImagSeg, 0, workImagSeg, 0, byteSize);
        System.arraycopy(pristineRealArr, 0, workRealArr, 0, N);
        System.arraycopy(pristineImagArr, 0, workImagArr, 0, N);
    }

    @TearDown(Level.Trial)
    public void tearDown() {
        if (arena != null) arena.close();
    }

    // 1. Baseline: Scalar DIT Off-Heap (Stage-Unrolled)
    @Benchmark
    public void ablation1_ScalarDIT_OffHeap(Blackhole bh) {
        scalarDIT.transform(workRealSeg, workImagSeg, outRealSeg, outImagSeg);
        bh.consume(outRealSeg);
    }

    // 2. Algorithmic Layout Isolation: Scalar DIF Off-Heap (No SIMD)
    @Benchmark
    public void ablation2_ScalarDIF_OffHeap(Blackhole bh) {
        for (int stage = 0; stage < 10; stage++) {
            int stride = 512 >> stage;
            int blocks = 1 << stage;
            float[] wrArr = stageTwidRealArr[stage];
            float[] wiArr = stageTwidImagArr[stage];
            for (int b = 0; b < blocks; b++) {
                int start = b * (stride << 1);
                for (int i = 0; i < stride; i++) {
                    int top = start + i;
                    int bot = top + stride;
                    float rT = workRealSeg.getAtIndex(ValueLayout.JAVA_FLOAT, top);
                    float iT = workImagSeg.getAtIndex(ValueLayout.JAVA_FLOAT, top);
                    float rB = workRealSeg.getAtIndex(ValueLayout.JAVA_FLOAT, bot);
                    float iB = workImagSeg.getAtIndex(ValueLayout.JAVA_FLOAT, bot);

                    workRealSeg.setAtIndex(ValueLayout.JAVA_FLOAT, top, rT + rB);
                    workImagSeg.setAtIndex(ValueLayout.JAVA_FLOAT, top, iT + iB);

                    float dr = rT - rB;
                    float di = iT - iB;
                    float wr = wrArr[i];
                    float wi = wiArr[i];
                    workRealSeg.setAtIndex(ValueLayout.JAVA_FLOAT, bot, Math.fma(dr, wr, -(di * wi)));
                    workImagSeg.setAtIndex(ValueLayout.JAVA_FLOAT, bot, Math.fma(dr, wi, di * wr));
                }
            }
        }
        bitReverseOffHeap(workRealSeg, workImagSeg);
        bh.consume(workRealSeg);
    }

    // 3. HotSpot Auto-Vectorization (-XX:+UseSuperWord) on On-Heap float[]
    @Benchmark
    public void ablation3_SuperWordDIF_OnHeap(Blackhole bh) {
        for (int stage = 0; stage < 10; stage++) {
            int stride = 512 >> stage;
            int blocks = 1 << stage;
            float[] wrArr = stageTwidRealArr[stage];
            float[] wiArr = stageTwidImagArr[stage];
            for (int b = 0; b < blocks; b++) {
                int start = b * (stride << 1);
                // Unit-stride inner loop eligible for C2 SuperWord auto-vectorization
                for (int i = 0; i < stride; i++) {
                    int top = start + i;
                    int bot = top + stride;
                    float rT = workRealArr[top];
                    float iT = workImagArr[top];
                    float rB = workRealArr[bot];
                    float iB = workImagArr[bot];

                    workRealArr[top] = rT + rB;
                    workImagArr[top] = iT + iB;

                    float dr = rT - rB;
                    float di = iT - iB;
                    float wr = wrArr[i];
                    float wi = wiArr[i];
                    workRealArr[bot] = dr * wr - di * wi;
                    workImagArr[bot] = dr * wi + di * wr;
                }
            }
        }
        for (int i = 0; i < N; i++) {
            int target = Integer.reverse(i) >>> 22;
            if (i < target) {
		float tr = workRealArr[i]; workRealArr[i] = workRealArr[target]; workRealArr[target] = tr;
		float ti = workImagArr[i]; workImagArr[i] = workImagArr[target]; workImagArr[target] = ti;
	    }
	}
	bh.consume(workRealArr);
    }
    // 4. Explicit Panama AVX-512 on Managed Heap float[] (FloatVector.fromArray)
    @Benchmark
    public void ablation4_PanamaAVX512_OnHeap(Blackhole bh) {
	int stage = 0;
	for (; stage < 6; stage++) {
	    int stride = 512 >> stage;
	    int blocks = 1 << stage;
	    float[] wrArr = stageTwidRealArr[stage];
            float[] wiArr = stageTwidImagArr[stage];
            for (int b = 0; b < blocks; b++) {
		int start = b * (stride << 1);
		for (int i = 0; i < stride; i += LANES) {
                    int top = start + i;
		    int bot = top + stride;
		    FloatVector vrT = FloatVector.fromArray(SPECIES, workRealArr, top);
		    FloatVector viT = FloatVector.fromArray(SPECIES, workImagArr, top);
                    FloatVector vrB = FloatVector.fromArray(SPECIES, workRealArr, bot);
                    FloatVector viB = FloatVector.fromArray(SPECIES, workImagArr, bot);
                    FloatVector vwr = FloatVector.fromArray(SPECIES, wrArr, i);
                    FloatVector vwi = FloatVector.fromArray(SPECIES, wiArr, i);
                    vrT.add(vrB).intoArray(workRealArr, top);
                    viT.add(viB).intoArray(workImagArr, top);
                    FloatVector dr = vrT.sub(vrB);
                    FloatVector di = viT.sub(viB);
                    dr.mul(vwr).sub(di.mul(vwi)).intoArray(workRealArr, bot);
                    dr.mul(vwi).add(di.mul(vwr)).intoArray(workImagArr, bot);
                }
            }
        }
        for (; stage < 10; stage++) {
            int stride = 512 >> stage;
            int tIdx = stage - 6;
            VectorShuffle shuf = switch (stride) { case 8 -> shuf8; case 4 -> shuf4; case 2 -> shuf2; default -> shuf1; };
            VectorMask mask = switch (stride) { case 8 -> mask8; case 4 -> mask4; case 2 -> mask2; default -> mask1; };
            FloatVector vwr = tailTwidR[tIdx];
            FloatVector vwi = tailTwidI[tIdx];
            for (int i = 0; i < N; i += LANES) {
                FloatVector vr = FloatVector.fromArray(SPECIES, workRealArr, i);
                FloatVector vi = FloatVector.fromArray(SPECIES, workImagArr, i);
                FloatVector vrP = vr.rearrange(shuf);
                FloatVector viP = vi.rearrange(shuf);
                FloatVector vrN = vr.add(vrP).blend(vrP.sub(vr), mask);
                FloatVector viN = vi.add(viP).blend(viP.sub(vi), mask);
                FloatVector rotR = vrN.mul(vwr).sub(viN.mul(vwi));
                FloatVector rotI = vrN.mul(vwi).add(viN.mul(vwr));
                vrN.blend(rotR, mask).intoArray(workRealArr, i);
                viN.blend(rotI, mask).intoArray(workImagArr, i);
            }
        }
        for (int i = 0; i < N; i++) {
            int target = Integer.reverse(i) >>> 22;
            if (i < target) {
                float tr = workRealArr[i]; workRealArr[i] = workRealArr[target]; workRealArr[target] = tr;
                float ti = workImagArr[i]; workImagArr[i] = workImagArr[target]; workImagArr[target] = ti;
            }
        }
        bh.consume(workRealArr);
    }
    // 5. Split-Planar vs. Interleaved Memory Layout Off-Heap (De-interleave Tax)
    @Benchmark
    public void ablation5_PanamaAVX512_OffHeap_Interleaved(Blackhole bh) {
        // Pack split inputs into interleaved [R0,I0,R1,I1...] layout, unpack to split-planar, run kernel, repack
        for (int i = 0; i < N; i++) {
            interleavedSeg.setAtIndex(ValueLayout.JAVA_FLOAT, 2L * i, workRealSeg.getAtIndex(ValueLayout.JAVA_FLOAT, i));
            interleavedSeg.setAtIndex(ValueLayout.JAVA_FLOAT, 2L * i + 1, workImagSeg.getAtIndex(ValueLayout.JAVA_FLOAT, i));
        }
        for (int i = 0; i < N; i++) {
            workRealSeg.setAtIndex(ValueLayout.JAVA_FLOAT, i, interleavedSeg.getAtIndex(ValueLayout.JAVA_FLOAT, 2L * i));
            workImagSeg.setAtIndex(ValueLayout.JAVA_FLOAT, i, interleavedSeg.getAtIndex(ValueLayout.JAVA_FLOAT, 2L * i + 1));
        }
        vectorizedOffHeapDIF.transform(workRealSeg, workImagSeg);
        for (int i = 0; i < N; i++) {
            interleavedSeg.setAtIndex(ValueLayout.JAVA_FLOAT, 2L * i, workRealSeg.getAtIndex(ValueLayout.JAVA_FLOAT, i));
            interleavedSeg.setAtIndex(ValueLayout.JAVA_FLOAT, 2L * i + 1, workImagSeg.getAtIndex(ValueLayout.JAVA_FLOAT, i));
        }
        bh.consume(interleavedSeg);
    }
    // 6. Full Proposed Kernel: Panama AVX-512 Off-Heap Split-Planar
    @Benchmark
    public void ablation6_PanamaAVX512_OffHeap_SplitPlanar(Blackhole bh) {
        vectorizedOffHeapDIF.transform(workRealSeg, workImagSeg);
        bh.consume(workRealSeg);
    }
    // 7. Loop Unrolling Isolation: Rolled Stage Loop vs. Unrolled Stage Calls (Scalar DIT)
    @Benchmark
    public void ablation7_ScalarDIT_RolledLoop(Blackhole bh) {
        // Identical to ScalarCooleyTukeyDIT.transform(), except outer stage progression uses a rolled loop
        for (int i = 0; i < N; i++) {
            int rev = Integer.reverse(i) >>> 22;
            outRealSeg.setAtIndex(ValueLayout.JAVA_FLOAT, rev, workRealSeg.getAtIndex(ValueLayout.JAVA_FLOAT, i));
            outImagSeg.setAtIndex(ValueLayout.JAVA_FLOAT, rev, workImagSeg.getAtIndex(ValueLayout.JAVA_FLOAT, i));
        }
        for (int size = 2; size <= N; size <<= 1) {
            int halfSize = size >> 1;
            int tabStep = N / size;
            for (int i = 0; i < N; i += size) {
                for (int j = 0; j < halfSize; j++) {
                    int k = i + j;
                    int pairing = k + halfSize;
                    int twiddleIdx = j * tabStep;
                    double angle = -2.0 * Math.PI * twiddleIdx / N;
                    float wr = (float) Math.cos(angle);
                    float wi = (float) Math.sin(angle);
                    float rPair = outRealSeg.getAtIndex(ValueLayout.JAVA_FLOAT, pairing);
                    float iPair = outImagSeg.getAtIndex(ValueLayout.JAVA_FLOAT, pairing);
                    float tr = Math.fma(rPair, wr, -(iPair * wi));
                    float ti = Math.fma(rPair, wi, iPair * wr);
                    float rK = outRealSeg.getAtIndex(ValueLayout.JAVA_FLOAT, k);
                    float iK = outImagSeg.getAtIndex(ValueLayout.JAVA_FLOAT, k);
                    outRealSeg.setAtIndex(ValueLayout.JAVA_FLOAT, pairing, rK - tr);
                    outImagSeg.setAtIndex(ValueLayout.JAVA_FLOAT, pairing, iK - ti);
                    outRealSeg.setAtIndex(ValueLayout.JAVA_FLOAT, k, rK + tr);
                    outImagSeg.setAtIndex(ValueLayout.JAVA_FLOAT, k, iK + ti);
                }
            }
        }
        bh.consume(outRealSeg);
    }

    private static void bitReverseOffHeap(MemorySegment rSeg, MemorySegment iSeg) {
    for (int i = 0; i < N; i++) {
        int target = Integer.reverse(i) >>> 22;
        if (i < target) {
            float tr = rSeg.getAtIndex(ValueLayout.JAVA_FLOAT, i);
            float ti = iSeg.getAtIndex(ValueLayout.JAVA_FLOAT, i);
            rSeg.setAtIndex(ValueLayout.JAVA_FLOAT, i, rSeg.getAtIndex(ValueLayout.JAVA_FLOAT, target));
            iSeg.setAtIndex(ValueLayout.JAVA_FLOAT, i, iSeg.getAtIndex(ValueLayout.JAVA_FLOAT, target));
            rSeg.setAtIndex(ValueLayout.JAVA_FLOAT, target, tr);
            iSeg.setAtIndex(ValueLayout.JAVA_FLOAT, target, ti);
        }
    }
}
public static void main(String[] args) throws Exception {
    Options opt = new OptionsBuilder()
        .include(FftAblationBenchmark.class.getSimpleName())
        .build();
    new Runner(opt).run();
    }
}