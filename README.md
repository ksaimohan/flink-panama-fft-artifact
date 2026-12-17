# Accelerating Stream-Based Spectral Analytics: Leveraging Project Panama and AVX-512 for High-Throughput FFT Pipelines in Apache Flink

This repository contains the complete source code, Maven build configuration, execution and Kafka infrastructure command scripts, and raw telemetry logs (JMH, Linux `perf`, Intel VTune Profiler 2026.4, Unified GC Logging, and Java Flight Recorder) for our SIGMOD 2027 submission.

---

## 1. Repository Layout

```text
.
├── pom.xml                                  # Maven build configuration (OpenJDK 25, Flink 1.20, JMH 1.37)
├── README.md                                # Reproduction guide and file-to-table index
├── src/
│   ├── main/java/org/apache/flink/fft/
│   │   ├── kernel/
│   │   │   ├── ScalarCooleyTukeyDIT.java        # Stage-unrolled scalar radix-2 DIT baseline (Math.fma, off-heap)
│   │   │   └── VectorizedCooleyTukeyDIF.java    # Split-planar 64B-aligned AVX-512 radix-2 DIF kernel (Panama Vector API)
│   │   ├── benchmark/
│   │   │   ├── FftFinalPerformanceHarness.java  # Tier 1 standalone JMH harness (Scalar DIT vs. Vectorized DIF, N=1024)
│   │   │   └── FftAblationBenchmark.java        # Tier 1 controlled 7-benchmark pairwise JMH ablation suite
│   │   └── pipeline/
│   │       └── LocalFlinkFftDriver.java         # Tier 2 Apache Flink topology driver (scalar/udf/inline, checkpointing)
│   └── scripts/
│       └── librespeech_producer.py              # Streams 16 kHz mono PCM LibriSpeech frames (1,024 samples = 4,096 B) to Kafka
├── commands/                                # Exact CLI commands used for infrastructure setup & every experiment
│   ├── kafka_zookeeper_start.sh                 # Starts Apache ZooKeeper coordination server
│   ├── kafka_broker_start.sh                    # Starts Apache Kafka broker on localhost:9092
│   ├── kafka_topic_create.sh                    # Creates single-partition topic `librespeech-audio-stream`
│   ├── kafka_topic_delete.sh                    # Deletes topic `librespeech-audio-stream` between clean runs
│   ├── allcmd0                                  # Standalone JMH throughput, perfnorm, and VTune uarch-exploration
│   ├── allcmd1, allcmd2                         # Flink Vectorized UDF (synthetic & Kafka) throughput, perf, and VTune
│   ├── allcmd3, allcmd4                         # Flink Vectorized Inline (synthetic & Kafka) throughput, perf, and VTune
│   ├── allcmdscalar1of3 .. 3of3                 # Flink Scalar UDF (synthetic & Kafka) throughput and VTune
│   ├── flink_ablationcmd                        # Standalone 7-way pairwise JMH ablation benchmark command
│   ├── flink_checkpointcmd, flink_scalar_checkpointcmd  # Stateful EXACTLY_ONCE checkpointing & watermark commands
│   ├── flink_catchupcmd_1, _3, _5               # 30-second Kafka backlog pre-population & OS page-cache drain commands
│   ├── flink_gccmd_0, _2, _4                    # Unified GC Logging (-Xlog:gc*) & JFR recording commands (Scalar/UDF/Inline)
│   └── script_gc_0, script_gc_1                 # awk/jfr summary aggregation scripts
└── results/                                 # Raw unedited output logs corresponding to Paper Tables 3–7
    ├── allresult0                               # Standalone JMH + perfnorm + VTune telemetry (Table 3, Fig. 7a)
    ├── flink_ablationresult                     # 7-way pairwise JMH ablation throughput scores (Table 4)
    ├── allresultsscalar1of3 .. 3of3             # Flink Scalar UDF throughput & VTune reports (Table 5, Fig. 7b)
    ├── allresult1, allresult2                   # Flink Vectorized UDF throughput & VTune reports (Table 5, Fig. 7b)
    ├── allresult3, allresult4                   # Flink Vectorized Inline throughput, perf & VTune reports (Table 5, Fig. 7b)
    ├── scalar_gc.log, udf_gc.log, inline_gc.log # Raw HotSpot G1 Unified GC logs (1,000,000 frames, Table 6)
    ├── scalar_gc.jfr, udf_gc.jfr, inline_gc.jfr # Raw Java Flight Recorder recordings (1,000,000 frames, Table 6)
    ├── report_gc_0, report_gc_1                 # Aggregated GC & JFR pause/reclamation tables (Table 6)
    ├── flink_catchupresult_1, _3, _5            # 30-second Kafka backlog catch-up logs (28,786 frames, Table 6)
    └── flink_checkpointresult, flink_scalar_checkpointresult # Stateful EXACTLY_ONCE checkpointing logs (Table 7)
```

---

## 2. Software & Hardware Requirements

* **OS & Hardware:** Bare-metal Linux (Ubuntu 26.04.1 LTS), x86-64 CPU with **AVX-512** support (`avx512f`, `avx512vl`, `avx512bw`), 24 GB DDR4-3200 DRAM, 8 MB L3 cache.
* **Java Runtime:** **OpenJDK 25** (with `--add-modules=jdk.incubator.vector` and `--add-opens=java.base/java.nio=ALL-UNNAMED`).
* **Build Tool:** Apache Maven 3.9+ (builds shaded `target/benchmarks.jar` via `pom.xml`).
* **Profiling Tools (Optional):** Linux `perf` (`perf_event_paranoid <= 1`), Intel VTune Profiler 2026.4 (`uarch-exploration`), and `jfr` (bundled with OpenJDK 25).
* **Distributed Broker (For `kafka` Data Source):** Apache Kafka 3.7.0 (ZooKeeper mode) running on `localhost:9092` (topic `librespeech-audio-stream`, 1 partition, replication factor 1) and Python 3.10+ with `numpy`, `scipy`, and `kafka-python` for `librespeech_producer.py`.

---

## 3. Building the Artifact

```bash
mvn clean package -DskipTests
```
This produces `target/benchmarks.jar` containing both the standalone JMH microbenchmarks and `LocalFlinkFftDriver`.

---

## 4. Reproducing Paper Results (Tables 3–7 & Figures 7a–7b)

### A. Standalone Microarchitectural Telemetry (Table 3 & Figure 7a)
Runs `FftFinalPerformanceHarness` (`N=1024`, 5 warmup iterations, 10 measurement iterations of 1 s each) with JMH `-prof perfnorm` and Intel VTune `uarch-exploration`:
```bash
# Numerical equivalence check (Scalar DIT vs. Vectorized DIF)
java --add-modules=jdk.incubator.vector --add-opens=java.base/java.nio=ALL-UNNAMED \
     -cp target/benchmarks.jar org.apache.flink.fft.benchmark.FftFinalPerformanceHarness verify

# Throughput, Linux perfnorm, and VTune profiling (see commands/allcmd0 -> results/allresult0)
bash commands/allcmd0
```

### B. Controlled 5-Factor Pairwise Ablation Study (Table 4)
Runs `FftAblationBenchmark` across all seven controlled configurations (`ablation1`–`ablation7`):
```bash
# See commands/flink_ablationcmd -> results/flink_ablationresult
java --add-modules=jdk.incubator.vector --add-opens=java.base/java.nio=ALL-UNNAMED \
     -cp target/benchmarks.jar org.apache.flink.fft.benchmark.FftAblationBenchmark
```

### C. End-to-End Apache Flink Streaming Topologies (Table 5 & Figure 7b)
`LocalFlinkFftDriver` accepts three positional arguments: `<engineMode> <dataSource> <profileMode>`, where:
* `engineMode`: `scalar`, `udf`, or `inline`
* `dataSource`: `synthetic` or `kafka`
* `profileMode`: `verify`, `throughput`, `perf`, `vtune`, or `checkpoint`

```bash
# 1. Synthetic in-memory stream (1,000,000 frames, N=1024)
java --add-modules=jdk.incubator.vector --add-opens=java.base/java.nio=ALL-UNNAMED \
     -Xms16g -Xmx16g -cp target/benchmarks.jar \
     org.apache.flink.fft.pipeline.LocalFlinkFftDriver scalar synthetic throughput
java --add-modules=jdk.incubator.vector --add-opens=java.base/java.nio=ALL-UNNAMED \
     -Xms16g -Xmx16g -cp target/benchmarks.jar \
     org.apache.flink.fft.pipeline.LocalFlinkFftDriver udf synthetic throughput
java --add-modules=jdk.incubator.vector --add-opens=java.base/java.nio=ALL-UNNAMED \
     -Xms16g -Xmx16g -cp target/benchmarks.jar \
     org.apache.flink.fft.pipeline.LocalFlinkFftDriver inline synthetic throughput

# 2. Initialize Apache Kafka 3.7.0 & Topic Lifecycle (from Kafka installation root)
bin/zookeeper-server-start.sh config/zookeeper.properties &     # commands/kafka_zookeeper_start.sh
bin/kafka-server-start.sh config/server.properties &            # commands/kafka_broker_start.sh
bin/kafka-topics.sh --create --bootstrap-server localhost:9092 \
    --topic librespeech-audio-stream --partitions 1 --replication-factor 1  # commands/kafka_topic_create.sh

# Reset topic between runs (optional):
# bin/kafka-topics.sh --bootstrap-server localhost:9092 --delete --topic librespeech-audio-stream  # commands/kafka_topic_delete.sh

# 3. Distributed LibriSpeech Kafka ingestion (start producer before each Flink consumer mode)
python3 src/scripts/librespeech_producer.py
java --add-modules=jdk.incubator.vector --add-opens=java.base/java.nio=ALL-UNNAMED \
     -Xms16g -Xmx16g -cp target/benchmarks.jar \
     org.apache.flink.fft.pipeline.LocalFlinkFftDriver scalar kafka throughput
java --add-modules=jdk.incubator.vector --add-opens=java.base/java.nio=ALL-UNNAMED \
     -Xms16g -Xmx16g -cp target/benchmarks.jar \
     org.apache.flink.fft.pipeline.LocalFlinkFftDriver udf kafka throughput
java --add-modules=jdk.incubator.vector --add-opens=java.base/java.nio=ALL-UNNAMED \
     -Xms16g -Xmx16g -cp target/benchmarks.jar \
     org.apache.flink.fft.pipeline.LocalFlinkFftDriver inline kafka throughput
```

### D. JVM Memory Telemetry & 30-Second Kafka Backlog Catch-Up (Table 6)
```bash
# Unified GC Logging (-Xlog:gc*) and Java Flight Recorder (JFR) over 1,000,000 frames
bash commands/flink_gccmd_0        # Scalar UDF
bash commands/flink_gccmd_2        # Vectorized UDF
bash commands/flink_gccmd_4        # Vectorized Inline

# Aggregate GC log and JFR summary metrics (produces results/report_gc_0 and results/report_gc_1)
bash commands/script_gc_0 > results/report_gc_0
bash commands/script_gc_1 > results/report_gc_1

# 30-second Kafka pre-buffering (28,786 frames) & OS page-cache backlog drain
bash commands/flink_catchupcmd_1   # Vectorized UDF
bash commands/flink_catchupcmd_3   # Vectorized Inline
Use code with caution.
bash commands/flink_catchupcmd_5   # Scalar UDF
```

E. Stateful EXACTLY_ONCE Checkpointing & Event-Time Watermarks (Table 7)

Evaluates CheckpointedVectorizedInlineOperator and CheckpointedScalarInlineOperator with 500 ms EXACTLY_ONCE barriers, 200 ms bounded out-of-orderness watermarks, and 4,096 B ListState<byte[]> window snapshots (excluding 81,920 B static twiddle LUTs):
```bash

See commands/flink_checkpointcmd & commands/flink_scalar_checkpointcmd

java --add-modules=jdk.incubator.vector --add-opens=java.base/java.nio=ALL-UNNAMED 
-Xms16g -Xmx16g -cp target/benchmarks.jar 
org.apache.flink.fft.pipeline.LocalFlinkFftDriver inline synthetic checkpoint
java --add-modules=jdk.incubator.vector --add-opens=java.base/java.nio=ALL-UNNAMED 
-Xms16g -Xmx16g -cp target/benchmarks.jar 
org.apache.flink.fft.pipeline.LocalFlinkFftDriver scalar synthetic checkpoint
```