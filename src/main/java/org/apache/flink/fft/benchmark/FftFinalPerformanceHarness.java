package org.apache.flink.fft.benchmark;

import org.openjdk.jmh.annotations.*;
import org.openjdk.jmh.infra.Blackhole;
import org.apache.flink.fft.vector.VectorizedCooleyTukeyDIF;
import org.apache.flink.fft.scalar.ScalarCooleyTukeyDIT;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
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
public class FftFinalPerformanceHarness {
    private static final int N = 1024;

    private Arena arena;
    private MemorySegment vecRealSeg;
    private MemorySegment vecImagSeg;
    private MemorySegment outRealSeg;
    private MemorySegment outImagSeg;

    private MemorySegment pristineRealSeg;
    private MemorySegment pristineImagSeg;
    private long byteSize;

    private ScalarCooleyTukeyDIT scalarCooleyTukey;
    private VectorizedCooleyTukeyDIF vecCooleyTukey;

    @Setup(Level.Trial)
    public void setupHarness() {
        this.arena = Arena.ofConfined();

        this.scalarCooleyTukey = new ScalarCooleyTukeyDIT(arena);
        this.vecCooleyTukey = new VectorizedCooleyTukeyDIF(arena);

        this.byteSize = (long) N * Float.BYTES;
        this.vecRealSeg = alignedAllocation(byteSize);
        this.vecImagSeg = alignedAllocation(byteSize);
        this.outRealSeg = alignedAllocation(byteSize);
        this.outImagSeg = alignedAllocation(byteSize);
        this.pristineRealSeg = alignedAllocation(byteSize);
        this.pristineImagSeg = alignedAllocation(byteSize);

        Random rand = new Random(42);
        for (int i = 0; i < N; i++) {
            pristineRealSeg.setAtIndex(ValueLayout.JAVA_FLOAT, i, rand.nextFloat());
            pristineImagSeg.setAtIndex(ValueLayout.JAVA_FLOAT, i, rand.nextFloat());
        }
    }

    @Setup(Level.Invocation)
    public void prepareWorkspace() {
        // Safe out-of-loop reset stops elements from escalating to NaN values
        MemorySegment.copy(pristineRealSeg, 0, vecRealSeg, 0, byteSize);
        MemorySegment.copy(pristineImagSeg, 0, vecImagSeg, 0, byteSize);
    }

    @TearDown(Level.Trial)
    public void tearDownHarness() {
        if (arena != null) {
            arena.close();
        }
    }

    @Benchmark
    public void benchmark1_ScalarCooleyTukeyDIT(Blackhole bh) {
        scalarCooleyTukey.transform(vecRealSeg, vecImagSeg, outRealSeg, outImagSeg);
        bh.consume(outRealSeg);
        bh.consume(outImagSeg);
    }

    @Benchmark
    public void benchmark2_VectorizedCooleyTukeyDIF(Blackhole bh) {
        vecCooleyTukey.transform(vecRealSeg, vecImagSeg);
        bh.consume(vecRealSeg);
        bh.consume(vecImagSeg);
    }

    private MemorySegment alignedAllocation(long bytes) {
        long alignment = 64;
        MemorySegment raw = arena.allocate(bytes + alignment, alignment);
        long addr = raw.address();
        long alignedAddr = (addr + alignment - 1) & ~(alignment - 1);
        return raw.asSlice(alignedAddr - addr, bytes);
    }

    public static void runCorrectnessVerification() {
        System.out.println("=================================================================");
        System.out.println("  VERIFYING COOLEY-TUKEY FFT ALGORITHMS (N=1024)                 ");
        System.out.println("=================================================================\n");

        try (Arena verifyArena = Arena.ofConfined()) {
            long byteSize = (long) N * Float.BYTES;

            MemorySegment rIn = verifyArena.allocate(byteSize, 64);
            MemorySegment iIn = verifyArena.allocate(byteSize, 64);
            MemorySegment rOut = verifyArena.allocate(byteSize, 64);
            MemorySegment iOut = verifyArena.allocate(byteSize, 64);

            ScalarCooleyTukeyDIT scCooley = new ScalarCooleyTukeyDIT(verifyArena);
            VectorizedCooleyTukeyDIF vecCooley = new VectorizedCooleyTukeyDIF(verifyArena);

            resetInputBuffers(rIn, iIn);
            scCooley.transform(rIn, iIn, rOut, iOut);
            printResultsSummary("1. Scalar Cooley-Tukey DIT", rOut, iOut);

            resetInputBuffers(rIn, iIn);
            vecCooley.transform(rIn, iIn);
            printResultsSummary("2. Vectorized Cooley-Tukey DIF", rIn, iIn);
        }
    }

    private static void resetInputBuffers(MemorySegment rIn, MemorySegment iIn) {
        for (int i = 0; i < N; i++) {
            rIn.setAtIndex(ValueLayout.JAVA_FLOAT, i, (float) (i + 1));
            iIn.setAtIndex(ValueLayout.JAVA_FLOAT, i, 0.0f);
        }
    }

    private static void printResultsSummary(String label, MemorySegment rSeg, MemorySegment iSeg) {
        System.out.println("-----------------------------------------------------------------");
        System.out.println(" ALGORITHM OUTPUT: " + label);
        System.out.println("-----------------------------------------------------------------");
        for (int i = 0; i < 4; i++) {
            float re = rSeg.getAtIndex(ValueLayout.JAVA_FLOAT, i);
            float im = iSeg.getAtIndex(ValueLayout.JAVA_FLOAT, i);
            System.out.printf("  Index [%4d]: %14.4f + %14.4fi%n", i, re, im);
        }
        System.out.println("  ...\n");
    }

    public static void main(String[] args) throws Exception {
        if (args.length > 0 && "verify".equalsIgnoreCase(args[0])) {
            runCorrectnessVerification();
        } else {

            // Run the standard JMH runner internally
            org.openjdk.jmh.results.format.ResultFormatType formatType = org.openjdk.jmh.results.format.ResultFormatType.TEXT;
            org.openjdk.jmh.runner.options.Options opt = new org.openjdk.jmh.runner.options.OptionsBuilder()
                    .include(FftFinalPerformanceHarness.class.getSimpleName())
                    .build();

            System.out.println("🚀 Running Standalone Pipeline [JMH BENCHMARK] in THROUGHPUT Mode...");
            java.util.Collection<org.openjdk.jmh.results.RunResult> results = new org.openjdk.jmh.runner.Runner(opt)
                    .run();

            System.out.println("\n=================================================================");
            System.out.println("📊 STANDARDIZED STANDALONE PERFORMANCE RESULTS (allresult0)");
            System.out.println("=================================================================");

            for (org.openjdk.jmh.results.RunResult result : results) {
                String benchmarkName = result.getParams().getBenchmark();
                // Extract simple short name
                String shortName = benchmarkName.substring(benchmarkName.lastIndexOf('.') + 1);

                // JMH gives score in ops/us as configured by @OutputTimeUnit
                double opsPerMicrosecond = result.getPrimaryResult().getScore();
                // Conversion: ops/us * 1,000,000 = frames/sec (since 1 op processes 1 frame
                // size N=1024)
                double framesPerSec = opsPerMicrosecond * 1_000_000.0;

                System.out.printf("📊 %s Throughput: %,.2f frames/sec%n", shortName, framesPerSec);
            }
            System.out.println("🏁 Standalone benchmark iteration runs completed cleanly.\n");

        }
    }
}
