package org.apache.flink.fft.pipeline;

import org.apache.flink.api.common.state.ListState;
import org.apache.flink.api.common.state.ListStateDescriptor;
import org.apache.flink.runtime.state.FunctionInitializationContext;
import org.apache.flink.runtime.state.FunctionSnapshotContext;
import org.apache.flink.streaming.api.CheckpointingMode;
import org.apache.flink.streaming.api.checkpoint.CheckpointedFunction;
import org.apache.flink.streaming.api.watermark.Watermark;
import java.time.Duration;
import org.apache.flink.api.common.eventtime.WatermarkStrategy;
import org.apache.flink.api.common.serialization.AbstractDeserializationSchema;
import org.apache.flink.configuration.Configuration;
import org.apache.flink.connector.kafka.source.KafkaSource;
import org.apache.flink.connector.kafka.source.enumerator.initializer.OffsetsInitializer;
import org.apache.flink.streaming.api.datastream.DataStream;
import org.apache.flink.streaming.api.environment.StreamExecutionEnvironment;
import org.apache.flink.streaming.api.functions.source.SourceFunction;
import org.apache.flink.streaming.api.operators.AbstractStreamOperator;
import org.apache.flink.streaming.api.operators.OneInputStreamOperator;
import org.apache.flink.streaming.runtime.streamrecord.StreamRecord;
import org.apache.flink.fft.scalar.ScalarCooleyTukeyDIT;
import org.apache.flink.fft.vector.VectorizedCooleyTukeyDIF;
import org.apache.flink.api.common.functions.RichMapFunction;
import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Random;

/**
 * Consolidated High-Performance Streaming Driver for SIGMOD 2027 Evaluation.
 * Core Modes: UDF vs INLINE across SYNTHETIC vs KAFKA topologies.
 */
public class LocalFlinkFftDriver {

    public static void main(String[] args) throws Exception {
        // Parse Configuration Parameters uniformly
        String engineMode = (args.length > 0) ? args[0].toLowerCase() : "udf"; // "udf" or "inline"
        String dataSource = (args.length > 1) ? args[1].toLowerCase() : "synthetic"; // "synthetic" or "kafka"
        String profileMode = (args.length > 2) ? args[2].toLowerCase() : "throughput"; // "throughput", "verify",
                                                                                       // "perf", "vtune"

        // Enforce Uniform Evaluation Frame Boundaries
        // long frameLimit = "verify".equals(profileMode) ? 2_000_000L : 1_000_000L;

	long frameLimit = (args.length > 3) ? Long.parseLong(args[3])
        	: ("verify".equals(profileMode) ? 2_000_000L : 1_000_000L);

        Configuration flinkConf = new Configuration();
        flinkConf.setBoolean("execution.checkpointing.checkpoints-after-tasks-finish.enabled", true);
        final StreamExecutionEnvironment env = StreamExecutionEnvironment.getExecutionEnvironment(flinkConf);

        env.setParallelism(1); // Enforce microarchitectural isolation boundaries

        System.out.printf("🚀 Running Pipeline [%s + %s] in %s Mode (Limit: %,d frames)...%n",
                engineMode.toUpperCase(), dataSource.toUpperCase(), profileMode.toUpperCase(), frameLimit);

        // =========================================================================
        // CORE BRANCH 1: HIGH-LEVEL UDF PIPELINE
        // =========================================================================
        if ("udf".equals(engineMode)) {
            DataStream<float[]> audioStream;

            if ("synthetic".equals(dataSource)) {
                audioStream = "verify".equals(profileMode)
                        ? env.addSource(new DeterministicAudioSource(frameLimit))
                        : env.addSource(new ProfilingAudioSource(frameLimit));
            } else {
                KafkaSource<float[]> kafkaSource = KafkaSource.<float[]>builder()
                        .setBootstrapServers("localhost:9092")
                        .setTopics("librespeech-audio-stream")
                        .setGroupId("flink-udf-production-group")
                        .setStartingOffsets(OffsetsInitializer.earliest())
                        .setValueOnlyDeserializer(new FlinkUdfAudioDeserializer())
                        .build();

                audioStream = env.fromSource(kafkaSource, WatermarkStrategy.noWatermarks(), "Kafka-UDF-Source");
            }

            // Execute Math Compute and Route to Unified Throughput Tracker
            DataStream<float[]> spectralStream = audioStream.map(new VectorizedFftMapFunction());

            if ("verify".equals(profileMode)) {
                spectralStream.map(new VerificationTrackerMap(frameLimit));
            }

            spectralStream.map(new UnifiedThroughputTrackerMap(frameLimit, "UDF-" + dataSource.toUpperCase()))
                    .addSink(new org.apache.flink.streaming.api.functions.sink.SinkFunction<float[]>() {
                    });

        // =========================================================================
        // CORE BRANCH 2: LOW-LEVEL ZERO-COPY INLINE OPERATOR PIPELINE
        // =========================================================================
        } else if ("inline".equals(engineMode)) {            
	     if ("synthetic".equals(dataSource)) {
                if ("checkpoint".equals(profileMode)) {
                    env.enableCheckpointing(500, CheckpointingMode.EXACTLY_ONCE);
                    env.getCheckpointConfig().setMinPauseBetweenCheckpoints(100); 
                    env.getCheckpointConfig().setCheckpointStorage("file:///tmp/flink-fft-checkpoints");                   
                                        
                    DataStream<float[]> audioStream = env.addSource(new ProfilingAudioSource(frameLimit, true))
                            .assignTimestampsAndWatermarks(
                                WatermarkStrategy.<float[]>forBoundedOutOfOrderness(Duration.ofMillis(10))
                                    .withTimestampAssigner((frame, ts) -> System.currentTimeMillis()));

                    DataStream<float[]> spectralStream = audioStream.transform(
                        "AVX512-Stateful-Checkpointed-Inline-Operator",
                        org.apache.flink.api.common.typeinfo.PrimitiveArrayTypeInfo.FLOAT_PRIMITIVE_ARRAY_TYPE_INFO,
                        new CheckpointedVectorizedInlineOperator(frameLimit));

                    spectralStream.addSink(new org.apache.flink.streaming.api.functions.sink.SinkFunction<float[]>() {});
                } else {
		    DataStream<float[]> audioStream = "verify".equals(profileMode)
                        ? env.addSource(new DeterministicAudioSource(frameLimit))
                        : env.addSource(new ProfilingAudioSource(frameLimit));

                    DataStream<float[]> spectralStream = audioStream.transform(
                        "AVX512-Synthetic-Inline-Operator",
                        org.apache.flink.api.common.typeinfo.PrimitiveArrayTypeInfo.FLOAT_PRIMITIVE_ARRAY_TYPE_INFO,
                        new VectorizedFftSyntheticInlineOperator(frameLimit, "verify".equals(profileMode)));

                    spectralStream.addSink(new org.apache.flink.streaming.api.functions.sink.SinkFunction<float[]>() {
                    });
                }
            } else { // Kafka Distributed Data Source
                KafkaSource<byte[]> kafkaSource = KafkaSource.<byte[]>builder()
                        .setBootstrapServers("localhost:9092")
                        .setTopics("librespeech-audio-stream")
                        .setGroupId("flink-inline-operator-group")
                        .setStartingOffsets(OffsetsInitializer.earliest())
                        .setValueOnlyDeserializer(new PassThroughByteDeserializer())
                        .build();

                DataStream<byte[]> rawByteStream = env.fromSource(kafkaSource, WatermarkStrategy.noWatermarks(),
                        "Kafka-Raw-Byte-Source");

                DataStream<float[]> spectralStream = rawByteStream.transform(
                        "AVX512-ZeroCopy-Kafka-Inline-Operator",
                        org.apache.flink.api.common.typeinfo.PrimitiveArrayTypeInfo.FLOAT_PRIMITIVE_ARRAY_TYPE_INFO,
                        new VectorizedFftKafkaInlineOperator(frameLimit, "verify".equals(profileMode)));

                spectralStream.addSink(new org.apache.flink.streaming.api.functions.sink.SinkFunction<float[]>() {
                });
            }
        // =========================================================================
        // CORE BRANCH 3: SCALAR BASELINE UDF PIPELINE (Table 4 Row 1)
        // =========================================================================
        } else if ("scalar".equals(engineMode)) {
            DataStream<float[]> audioStream;

            if ("synthetic".equals(dataSource) && "checkpoint".equals(profileMode)) {
                env.enableCheckpointing(500, CheckpointingMode.EXACTLY_ONCE);
                env.getCheckpointConfig().setMinPauseBetweenCheckpoints(100);
                env.getCheckpointConfig().setCheckpointStorage("file:///tmp/flink-fft-checkpoints");

                audioStream = env.addSource(new ProfilingAudioSource(frameLimit, true))
                        .assignTimestampsAndWatermarks(
                            WatermarkStrategy.<float[]>forBoundedOutOfOrderness(Duration.ofMillis(10))
                                .withTimestampAssigner((frame, ts) -> System.currentTimeMillis()));

                DataStream<float[]> spectralStream = audioStream.transform(
                    "Scalar-Stateful-Checkpointed-Inline-Operator",
                    org.apache.flink.api.common.typeinfo.PrimitiveArrayTypeInfo.FLOAT_PRIMITIVE_ARRAY_TYPE_INFO,
                    new CheckpointedScalarInlineOperator(frameLimit));

                spectralStream.addSink(new org.apache.flink.streaming.api.functions.sink.SinkFunction<float[]>() {});
                env.execute("Flink-AVX512-Consolidated-Topology");
                return;
            }

            if ("synthetic".equals(dataSource)) {
                audioStream = "verify".equals(profileMode)
                        ? env.addSource(new DeterministicAudioSource(frameLimit))
                        : env.addSource(new ProfilingAudioSource(frameLimit));
            } else {
                KafkaSource<float[]> kafkaSource = KafkaSource.<float[]>builder()
                        .setBootstrapServers("localhost:9092")
                        .setTopics("librespeech-audio-stream")
                        .setGroupId("flink-scalar-baseline-group")
                        .setStartingOffsets(OffsetsInitializer.earliest())
                        .setValueOnlyDeserializer(new FlinkUdfAudioDeserializer())
                        .build();

                audioStream = env.fromSource(kafkaSource, WatermarkStrategy.noWatermarks(), "Kafka-Scalar-Source");
            }

            DataStream<float[]> spectralStream = audioStream.map(new ScalarFftMapFunction());

            if ("verify".equals(profileMode)) {
                spectralStream.map(new VerificationTrackerMap(frameLimit));
            }

            spectralStream.map(new UnifiedThroughputTrackerMap(frameLimit, "SCALAR-" + dataSource.toUpperCase()))
                    .addSink(new org.apache.flink.streaming.api.functions.sink.SinkFunction<float[]>() {
                    });
		} else {
            throw new IllegalArgumentException("Unknown engine mode. Use 'udf' or 'inline'.");
        }

        env.execute("Flink-AVX512-Consolidated-Topology");
    }

    // =========================================================================
    // REUSABLE DATA SOURCES & DESERIALIZATION INFRASTRUCTURE
    // =========================================================================

    private static class DeterministicAudioSource implements SourceFunction<float[]> {
        private final long limit;
        private volatile boolean running = true;

        public DeterministicAudioSource(long limit) {
            this.limit = limit;
        }

        @Override
        public void run(SourceContext<float[]> ctx) throws Exception {
            long counter = 0;
            float[] frame = new float[1024];
            for (int i = 0; i < 1024; i++) {
                frame[i] = (float) (i + 1);
            }
            while (running && counter < limit) {
                ctx.collect(frame);
                counter++;
            }
        }

        @Override
        public void cancel() {
            this.running = false;
        }
    }

    private static class ProfilingAudioSource implements SourceFunction<float[]>, CheckpointedFunction {
        private final long limit;
        private final boolean checkpointMode;
        private volatile boolean running = true;
        private transient ListState<Long> countState;
        private long count = 0;

        public ProfilingAudioSource(long limit) {
            this(limit, false);
        }

	public ProfilingAudioSource(long limit, boolean checkpointMode) {
            this.limit = limit;
            this.checkpointMode = checkpointMode;
        }

        @Override
        public void snapshotState(FunctionSnapshotContext context) throws Exception {
            countState.clear();
            countState.add(count);
        }

        @Override
        public void initializeState(FunctionInitializationContext context) throws Exception {
            this.countState = context.getOperatorStateStore()
                    .getListState(new ListStateDescriptor<>("source-offset", Long.class));
            if (context.isRestored()) {
                for (Long saved : countState.get()) {
                    this.count = saved;
                }
            }
        }

        @Override
        public void run(SourceContext<float[]> ctx) throws Exception {
            Random rand = new Random(42);
            float[] frame = new float[1024];
            while (running && count < limit) {
                for (int i = 0; i < 1024; i++) {
                    frame[i] = rand.nextFloat();
                }
		synchronized (ctx.getCheckpointLock()) {
            	    ctx.collect(frame);
                    count++;
                }
                if (checkpointMode && (count % 1_000) == 0) {
                    Thread.sleep(2); // Releases checkpointLock long enough for Flink's barrier thread to acquire it
                }
            }
            if (checkpointMode) {
                Thread.sleep(2000); // Keeps source task RUNNING across 4+ checkpoint intervals
            }
        }

        @Override
        public void cancel() {
            this.running = false;
        }
    }

    private static class FlinkUdfAudioDeserializer extends AbstractDeserializationSchema<float[]> {
        @Override
        public float[] deserialize(byte[] message) throws IOException {
            if (message == null || message.length == 0)
                return new float[1024];
            float[] audioFrame = new float[message.length / Float.BYTES];
            ByteBuffer.wrap(message).order(ByteOrder.nativeOrder()).asFloatBuffer().get(audioFrame);
            return audioFrame;
        }
    }

    private static class PassThroughByteDeserializer extends AbstractDeserializationSchema<byte[]> {
        @Override
        public byte[] deserialize(byte[] message) throws IOException {
            return message;
        }
    }

    // =========================================================================
    // REUSABLE TRANSFORMATION WRAPPERS (UDF COMPUTE MODES)
    // =========================================================================

    private static class VectorizedFftMapFunction extends RichMapFunction<float[], float[]> {
        private transient Arena operatorArena;
        private transient VectorizedCooleyTukeyDIF vectorFftKernel;
        private transient MemorySegment rWorkspace;
        private transient MemorySegment iWorkspace;
        private transient long bufferByteSize;

        @Override
        public void open(Configuration parameters) throws Exception {
            this.operatorArena = Arena.ofShared();
            this.vectorFftKernel = new VectorizedCooleyTukeyDIF(operatorArena);
            this.bufferByteSize = 1024L * Float.BYTES;
            this.rWorkspace = operatorArena.allocate(bufferByteSize, 64);
            this.iWorkspace = operatorArena.allocate(bufferByteSize, 64);
        }

        @Override

        public float[] map(float[] incomingRealSignals) throws Exception {
            MemorySegment.copy(MemorySegment.ofArray(incomingRealSignals), 0, rWorkspace, 0, bufferByteSize);
            iWorkspace.fill((byte) 0);
            vectorFftKernel.transform(rWorkspace, iWorkspace);
            float[] outputFrequencies = new float[1024];
            MemorySegment.copy(rWorkspace, 0, MemorySegment.ofArray(outputFrequencies), 0, bufferByteSize);
            return outputFrequencies;
        }

        @Override
        public void close() throws Exception {
            if (operatorArena != null)
                operatorArena.close();
        }
    }
	
	private static class ScalarFftMapFunction extends RichMapFunction<float[], float[]> {
        private transient Arena operatorArena;
        private transient ScalarCooleyTukeyDIT scalarFftKernel;
        private transient MemorySegment rInWorkspace;
        private transient MemorySegment iInWorkspace;
        private transient MemorySegment rOutWorkspace;
        private transient MemorySegment iOutWorkspace;
        private transient long bufferByteSize;

        @Override
        public void open(Configuration parameters) throws Exception {
            this.operatorArena = Arena.ofShared();
            this.scalarFftKernel = new ScalarCooleyTukeyDIT(operatorArena);
            this.bufferByteSize = 1024L * Float.BYTES;
            this.rInWorkspace = operatorArena.allocate(bufferByteSize, 64);
            this.iInWorkspace = operatorArena.allocate(bufferByteSize, 64);
            this.rOutWorkspace = operatorArena.allocate(bufferByteSize, 64);
            this.iOutWorkspace = operatorArena.allocate(bufferByteSize, 64);
        }

        @Override
        public float[] map(float[] incomingRealSignals) throws Exception {
            MemorySegment.copy(MemorySegment.ofArray(incomingRealSignals), 0, rInWorkspace, 0, bufferByteSize);
            iInWorkspace.fill((byte) 0);
            scalarFftKernel.transform(rInWorkspace, iInWorkspace, rOutWorkspace, iOutWorkspace);
            float[] outputFrequencies = new float[1024];
            MemorySegment.copy(rOutWorkspace, 0, MemorySegment.ofArray(outputFrequencies), 0, bufferByteSize);
            return outputFrequencies;
        }

        @Override
        public void close() throws Exception {
            if (operatorArena != null)
                operatorArena.close();
        }
    }

    // =========================================================================
    // CUSTOM INLINE OPERATOR ENGINE IMPLEMENTATIONS
    // =========================================================================
    private static class VectorizedFftSyntheticInlineOperator extends AbstractStreamOperator<float[]>
            implements OneInputStreamOperator<float[], float[]> {
        private final long trackingLimit;
        private final boolean isVerifyMode;
        private transient Arena operatorArena;
        private transient VectorizedCooleyTukeyDIF vectorFftKernel;
        private transient MemorySegment rWorkspace;
        private transient MemorySegment iWorkspace;
        private transient long bufferByteSize;
        private transient long totalProcessed;
        private transient long startExecutionTime;

        public VectorizedFftSyntheticInlineOperator(long trackingLimit, boolean isVerifyMode) {
            this.trackingLimit = trackingLimit;
            this.isVerifyMode = isVerifyMode;
        }

        @Override
        public void open() throws Exception {
            super.open();
            this.operatorArena = Arena.ofShared();
            this.vectorFftKernel = new VectorizedCooleyTukeyDIF(operatorArena);
            this.bufferByteSize = 1024L * Float.BYTES;
            this.rWorkspace = operatorArena.allocate(bufferByteSize, 64);
            this.iWorkspace = operatorArena.allocate(bufferByteSize, 64);
            this.totalProcessed = 0;
            this.startExecutionTime = System.currentTimeMillis();
        }

        @Override
        public void processElement(StreamRecord<float[]> element) throws Exception {
            float[] incomingRealSignals = element.getValue();
            totalProcessed++;
            MemorySegment.copy(MemorySegment.ofArray(incomingRealSignals), 0, rWorkspace, 0, bufferByteSize);
            iWorkspace.fill((byte) 0);
            vectorFftKernel.transform(rWorkspace, iWorkspace);
            float[] outputFrequencies = new float[1024];
            MemorySegment.copy(rWorkspace, 0, MemorySegment.ofArray(outputFrequencies), 0, bufferByteSize);
            if (isVerifyMode && totalProcessed <= 5) {
                System.out.printf("✨ [Verify INLINE-SYNTH Frame %d] Index 0: %.4f, Index 1: %.4f%n",
                        totalProcessed, outputFrequencies[0], outputFrequencies[1]);
            }
            output.collect(new StreamRecord<>(outputFrequencies));
            if (totalProcessed % 50_000 == 0) {
                long elapsed = System.currentTimeMillis() - startExecutionTime;
                double opsPerSec = (totalProcessed / (elapsed / 1000.0));
                System.out.printf("📊 INLINE-SYNTHETIC Throughput: %,.2f frames/sec (Total frames processed: %,d)%n",
                        opsPerSec, totalProcessed);
            }
            if (totalProcessed >= trackingLimit) {
                System.out.printf("🏁 Target frame limit reached (%,d). Exiting process cleanly...%n", trackingLimit);
                System.exit(0);
            }
        }

        @Override
        public void close() throws Exception {
            if (operatorArena != null)
                operatorArena.close();
            super.close();
        }
    }

    private static class VectorizedFftKafkaInlineOperator extends AbstractStreamOperator<float[]>
            implements OneInputStreamOperator<byte[], float[]> {
        private final long trackingLimit;
        private final boolean isVerifyMode;
        private transient Arena operatorArena;
        private transient VectorizedCooleyTukeyDIF vectorFftKernel;
        private transient MemorySegment rWorkspace;
        private transient MemorySegment iWorkspace;
        private transient long bufferByteSize;
        private transient long totalProcessed;
        private transient long startExecutionTime;

        public VectorizedFftKafkaInlineOperator(long trackingLimit, boolean isVerifyMode) {
            this.trackingLimit = trackingLimit;
            this.isVerifyMode = isVerifyMode;
        }

        @Override
        public void open() throws Exception {
            super.open();
            this.operatorArena = Arena.ofShared();
            this.vectorFftKernel = new VectorizedCooleyTukeyDIF(operatorArena);
            this.bufferByteSize = 1024L * Float.BYTES;
            this.rWorkspace = operatorArena.allocate(bufferByteSize, 64);
            this.iWorkspace = operatorArena.allocate(bufferByteSize, 64);
            this.totalProcessed = 0;
            this.startExecutionTime = System.currentTimeMillis();
        }

        @Override
        public void processElement(StreamRecord<byte[]> element) throws Exception {
            byte[] rawBytes = element.getValue();
            if (rawBytes == null || rawBytes.length == 0)
                return;
            totalProcessed++;
            // ZERO-COPY CONVERSION: Directly into the off-heap AVX segment register
            // alignment
            MemorySegment.copy(MemorySegment.ofArray(rawBytes), 0, rWorkspace, 0,
                    Math.min(rawBytes.length, bufferByteSize));
            iWorkspace.fill((byte) 0);
            vectorFftKernel.transform(rWorkspace, iWorkspace);
            float[] outputFrequencies = new float[1024];
            MemorySegment.copy(rWorkspace, 0, MemorySegment.ofArray(outputFrequencies), 0, bufferByteSize);
            if (isVerifyMode && totalProcessed <= 5) {
                System.out.printf("✨ [Verify INLINE-KAFKA Frame %d] Index 0: %.4f, Index 1: %.4f%n",
                        totalProcessed, outputFrequencies[0], outputFrequencies[1]);
            }
            output.collect(new StreamRecord<>(outputFrequencies));
            if (totalProcessed % 50_000 == 0) {
                long elapsed = System.currentTimeMillis() - startExecutionTime;
                double opsPerSec = (totalProcessed / (elapsed / 1000.0));
                System.out.printf("📊 INLINE-KAFKA Throughput: %,.2f frames/sec (Total frames processed: %,d)%n",
                        opsPerSec, totalProcessed);
            }
            if (totalProcessed >= trackingLimit) {
                double elapsedSec = (System.currentTimeMillis() - startExecutionTime) / 1000.0;
                System.out.printf("🏁 Target frame limit reached (%,d) in %.3f seconds (%.2f frames/sec). Exiting...%n",
                        trackingLimit, elapsedSec, totalProcessed / elapsedSec);
                System.exit(0);
            }
        }

        @Override
        public void close() throws Exception {
            if (operatorArena != null)
                operatorArena.close();
            super.close();
        }
    }

    // =========================================================================
    // UNIFIED TRACKING MODULES (UDF COMPUTE ROADS)
    // =========================================================================
    private static class UnifiedThroughputTrackerMap extends RichMapFunction<float[], float[]> {
        private final long trackingLimit;
        private final String label;
        private transient long totalProcessed;
        private transient long startExecutionTime;

        public UnifiedThroughputTrackerMap(long trackingLimit, String label) {
            this.trackingLimit = trackingLimit;
            this.label = label;
        }

        @Override
        public void open(Configuration parameters) {
            this.totalProcessed = 0;
            this.startExecutionTime = System.currentTimeMillis();
        }

        @Override
        public float[] map(float[] value) {
            totalProcessed++;
            if (totalProcessed % 50_000 == 0) {
                long elapsed = System.currentTimeMillis() - startExecutionTime;
                double opsPerSec = (totalProcessed / (elapsed / 1000.0));
                System.out.printf("📊 %s Throughput: %,.2f frames/sec (Total frames processed: %,d)%n", label,
                        opsPerSec, totalProcessed);
            }
            if (totalProcessed >= trackingLimit) {
                double elapsedSec = (System.currentTimeMillis() - startExecutionTime) / 1000.0;
                System.out.printf("🏁 Target frame limit reached (%,d) in %.3f seconds (%.2f frames/sec). Exiting...%n",
                        trackingLimit, elapsedSec, totalProcessed / elapsedSec);
                System.exit(0);
            }
            return value;
        }
    }

    private static class VerificationTrackerMap extends RichMapFunction<float[], float[]> {
        private final long trackingLimit;
        private transient long totalProcessed;

        public VerificationTrackerMap(long trackingLimit) {
            this.trackingLimit = trackingLimit;
        }

        @Override
        public void open(Configuration parameters) {
            this.totalProcessed = 0;
        }

        @Override
        public float[] map(float[] outputFrequencies) {
            totalProcessed++;
            if (totalProcessed <= 5) {
                System.out.printf("✨ [Verify UDF Frame %d] Index 0: %.4f, Index 1: %.4f%n",
                        totalProcessed, outputFrequencies[0], outputFrequencies[1]);
            }
            return outputFrequencies;
        }
    }

    private static class CheckpointedVectorizedInlineOperator extends AbstractStreamOperator<float[]>
        implements OneInputStreamOperator<float[], float[]> {
        private final long trackingLimit;
        private transient Arena operatorArena;
        private transient VectorizedCooleyTukeyDIF vectorFftKernel;
        private transient MemorySegment rWorkspace;
        private transient MemorySegment iWorkspace;
        private transient long bufferByteSize;
        private transient long totalProcessed;
        private transient long watermarksProcessed;
        private transient long checkpointsCompleted;
        private transient long startExecutionTime;
        private transient ListState<byte[]> activeWindowState;

        public CheckpointedVectorizedInlineOperator(long trackingLimit) {
            this.trackingLimit = trackingLimit;
        }

        @Override
        public void open() throws Exception {
            super.open();
            this.operatorArena = Arena.ofShared();
            this.vectorFftKernel = new VectorizedCooleyTukeyDIF(operatorArena);
            this.bufferByteSize = 1024L * Float.BYTES; // 4,096 B active window (vs. 81,920 B static LUTs)
            this.rWorkspace = operatorArena.allocate(bufferByteSize, 64);
            this.iWorkspace = operatorArena.allocate(bufferByteSize, 64);
            this.totalProcessed = 0;
            this.watermarksProcessed = 0;
            this.checkpointsCompleted = 0;
            this.startExecutionTime = System.currentTimeMillis();
        }

        @Override
        public void initializeState(org.apache.flink.runtime.state.StateInitializationContext context) throws Exception {
            super.initializeState(context);
            ListStateDescriptor<byte[]> descriptor =
                new ListStateDescriptor<>("active-offheap-window-4kb", byte[].class);
            this.activeWindowState = context.getOperatorStateStore().getListState(descriptor);
            if (context.isRestored() && rWorkspace != null) {
                for (byte[] saved : activeWindowState.get()) {
                    MemorySegment.copy(MemorySegment.ofArray(saved), 0, rWorkspace, 0, bufferByteSize);
                }
            }
        }

        @Override
        public void snapshotState(org.apache.flink.runtime.state.StateSnapshotContext context) throws Exception {
            super.snapshotState(context);
            if (activeWindowState != null && rWorkspace != null) {
                activeWindowState.clear();
                byte[] activeBufferSnapshot = new byte[(int) bufferByteSize];
                MemorySegment.copy(rWorkspace, 0, MemorySegment.ofArray(activeBufferSnapshot), 0, bufferByteSize);
                activeWindowState.add(activeBufferSnapshot);
            }
            checkpointsCompleted++;
        }


        @Override
        public void processWatermark(Watermark mark) throws Exception {
            this.watermarksProcessed++;
            super.processWatermark(mark);
        }

        @Override
        public void processElement(StreamRecord<float[]> element) throws Exception {
            float[] incoming = element.getValue();
            totalProcessed++;
            MemorySegment.copy(MemorySegment.ofArray(incoming), 0, rWorkspace, 0, bufferByteSize);
            iWorkspace.fill((byte) 0);
            vectorFftKernel.transform(rWorkspace, iWorkspace);
            float[] out = new float[1024];
            MemorySegment.copy(rWorkspace, 0, MemorySegment.ofArray(out), 0, bufferByteSize);
            output.collect(new StreamRecord<>(out));

	    if (totalProcessed % 50_000 == 0) {
                long elapsed = System.currentTimeMillis() - startExecutionTime;
                double opsPerSec = (totalProcessed / (elapsed / 1000.0));
                System.out.printf("📊 CHECKPOINT-INLINE Throughput: %,.2f frames/sec (Total frames processed: %,d | Checkpoints: %d | Watermarks: %d)%n",
                opsPerSec, totalProcessed, checkpointsCompleted, watermarksProcessed);
            }

        }

        @Override
        public void close() throws Exception {
            double elapsedSec = (System.currentTimeMillis() - startExecutionTime) / 1000.0;
            long fullStateBytes = bufferByteSize + (2L * 10L * 1024L * Float.BYTES); // 4,096 + 81,920 = 86,016 B
            double stateReductionPct = 100.0 * (1.0 - ((double) bufferByteSize / fullStateBytes));
            System.out.printf("🏁 [CHECKPOINT-RUNTIME] Frames: %,d | Time: %.3f s | Throughput: %,.2f F/s | " +
                    "Checkpoints: %d | Watermarks: %d | Snapshot Size: %d B vs %d B (%.1f%% reduction)%n",
                    totalProcessed, elapsedSec, totalProcessed / elapsedSec,
                    checkpointsCompleted, watermarksProcessed, bufferByteSize, fullStateBytes, stateReductionPct);
            if (operatorArena != null) operatorArena.close();
            super.close();
        }
    }

    private static class CheckpointedScalarInlineOperator extends AbstractStreamOperator<float[]>
        implements OneInputStreamOperator<float[], float[]> {
        private final long trackingLimit;
        private transient Arena operatorArena;
        private transient ScalarCooleyTukeyDIT scalarFftKernel;
        private transient MemorySegment rInWorkspace;
        private transient MemorySegment iInWorkspace;
        private transient MemorySegment rOutWorkspace;
        private transient MemorySegment iOutWorkspace;
        private transient long bufferByteSize;
        private transient long totalProcessed;
        private transient long watermarksProcessed;
        private transient long checkpointsCompleted;
        private transient long startExecutionTime;
        private transient ListState<byte[]> activeWindowState;

        public CheckpointedScalarInlineOperator(long trackingLimit) {
            this.trackingLimit = trackingLimit;
        }

        @Override
        public void open() throws Exception {
            super.open();
            this.operatorArena = Arena.ofShared();
            this.scalarFftKernel = new ScalarCooleyTukeyDIT(operatorArena);
            this.bufferByteSize = 1024L * Float.BYTES; // 4,096 B active window (vs. 8,192 B scalar LUTs = 12,288 B)
            this.rInWorkspace = operatorArena.allocate(bufferByteSize, 64);
            this.iInWorkspace = operatorArena.allocate(bufferByteSize, 64);
            this.rOutWorkspace = operatorArena.allocate(bufferByteSize, 64);
            this.iOutWorkspace = operatorArena.allocate(bufferByteSize, 64);
            this.totalProcessed = 0;
            this.watermarksProcessed = 0;
            this.checkpointsCompleted = 0;
            this.startExecutionTime = System.currentTimeMillis();
        }

        @Override
        public void initializeState(org.apache.flink.runtime.state.StateInitializationContext context) throws Exception {
            super.initializeState(context);
            ListStateDescriptor<byte[]> descriptor =
                new ListStateDescriptor<>("scalar-active-offheap-window-4kb", byte[].class);
            this.activeWindowState = context.getOperatorStateStore().getListState(descriptor);
            if (context.isRestored() && rInWorkspace != null) {
                for (byte[] saved : activeWindowState.get()) {
                    MemorySegment.copy(MemorySegment.ofArray(saved), 0, rInWorkspace, 0, bufferByteSize);
                }
            }
        }

        @Override
        public void snapshotState(org.apache.flink.runtime.state.StateSnapshotContext context) throws Exception {
            super.snapshotState(context);
            if (activeWindowState != null && rInWorkspace != null) {
                activeWindowState.clear();
                byte[] activeBufferSnapshot = new byte[(int) bufferByteSize];
                MemorySegment.copy(rInWorkspace, 0, MemorySegment.ofArray(activeBufferSnapshot), 0, bufferByteSize);
                activeWindowState.add(activeBufferSnapshot);
            }
            checkpointsCompleted++;
        }

        @Override
        public void processWatermark(Watermark mark) throws Exception {
            this.watermarksProcessed++;
            super.processWatermark(mark);
        }

        @Override
        public void processElement(StreamRecord<float[]> element) throws Exception {
            float[] incoming = element.getValue();
            totalProcessed++;
            MemorySegment.copy(MemorySegment.ofArray(incoming), 0, rInWorkspace, 0, bufferByteSize);
            iInWorkspace.fill((byte) 0);
            scalarFftKernel.transform(rInWorkspace, iInWorkspace, rOutWorkspace, iOutWorkspace);
            float[] out = new float[1024];
            MemorySegment.copy(rOutWorkspace, 0, MemorySegment.ofArray(out), 0, bufferByteSize);
            output.collect(new StreamRecord<>(out));

            if (totalProcessed % 50_000 == 0) {
                long elapsed = System.currentTimeMillis() - startExecutionTime;
                double opsPerSec = (totalProcessed / (elapsed / 1000.0));
                System.out.printf("📊 CHECKPOINT-SCALAR Throughput: %,.2f frames/sec (Total frames processed: %,d | Checkpoints: %d | Watermarks: %d)%n",
                        opsPerSec, totalProcessed, checkpointsCompleted, watermarksProcessed);
            }
        }

        @Override
        public void close() throws Exception {
            double elapsedSec = (System.currentTimeMillis() - startExecutionTime) / 1000.0;
            long fullStateBytes = bufferByteSize + (2L * 1024L * Float.BYTES); // 4,096 + 8,192 = 12,288 B
            double stateReductionPct = 100.0 * (1.0 - ((double) bufferByteSize / fullStateBytes));
            System.out.printf("🏁 [CHECKPOINT-SCALAR-RUNTIME] Frames: %,d | Time: %.3f s | Throughput: %,.2f F/s | " +
                    "Checkpoints: %d | Watermarks: %d | Snapshot Size: %d B vs %d B (%.1f%% reduction)%n",
                    totalProcessed, elapsedSec, totalProcessed / elapsedSec,
                    checkpointsCompleted, watermarksProcessed, bufferByteSize, fullStateBytes, stateReductionPct);
            if (operatorArena != null) operatorArena.close();
            super.close();
        }
    }
}
