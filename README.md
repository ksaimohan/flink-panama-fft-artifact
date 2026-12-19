# Accelerating Stream-Based Spectral Analytics: Leveraging Project Panama and AVX-512 for High-Throughput FFT Pipelines in Apache Flink

This repository contains the complete source code, Maven build configuration, execution and Kafka infrastructure command scripts, and raw telemetry logs (JMH, Linux `perf`, Intel VTune Profiler 2026.4, Unified GC Logging, and Java Flight Recorder) for our SIGMOD 2027 submission.

---

## 1. Repository Layout

    .
    ├── pom.xml                                  # Maven build configuration (OpenJDK 25, Flink 1.20, JMH 1.37)
    ├── README.md                                # Reproduction guide and file-to-table index
    ├── src/
    │   ├── main/java/org/apache/flink/fft/
    │   │   ├── scalar/
    │   │   │   └── ScalarCooleyTukeyDIT.java        # Stage-unrolled scalar radix-2 DIT baseline (Math.fma, off-heap)
    │   │   ├── vector/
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
    │   ├── flink_standalonecmd                      # Standalone JMH throughput & perfnorm wrapper
    │   ├── flink_end2endcmd_scalar_synthetic        # Flink Scalar UDF (synthetic) throughput wrapper
    │   ├── flink_end2endcmd_scalar_kafka            # Flink Scalar UDF (Kafka) throughput wrapper
    │   ├── flink_end2endcmd_udf_synthetic           # Flink Vectorized UDF (synthetic) throughput & perf wrapper
    │   ├── flink_end2endcmd_udf_kafka               # Flink Vectorized UDF (Kafka) throughput & perf wrapper
    │   ├── flink_end2endcmd_inline_synthetic        # Flink Vectorized Inline (synthetic) throughput & perf wrapper
    │   ├── flink_end2endcmd_inline_kafka            # Flink Vectorized Inline (Kafka) throughput & perf wrapper
    │   ├── flink_vtunecmd_standalone                # Intel VTune uarch-exploration command for standalone JMH harness
    │   ├── flink_vtunecmd_scalar_synthetic          # Intel VTune uarch-exploration command for Flink Scalar UDF (synthetic)
    │   ├── flink_vtunecmd_scalar_kafka              # Intel VTune uarch-exploration command for Flink Scalar UDF (Kafka)
    │   ├── flink_vtunecmd_udf_synthetic             # Intel VTune uarch-exploration command for Flink Vectorized UDF (synthetic)
    │   ├── flink_vtunecmd_udf_kafka                 # Intel VTune uarch-exploration command for Flink Vectorized UDF (Kafka)
    │   ├── flink_vtunecmd_inline_synthetic          # Intel VTune uarch-exploration command for Flink Vectorized Inline (synthetic)
    │   ├── flink_vtunecmd_inline_kafka              # Intel VTune uarch-exploration command for Flink Vectorized Inline (Kafka)
    │   ├── flink_ablationcmd                        # Standalone 7-way pairwise JMH ablation benchmark command
    │   ├── flink_checkpointcmd_inline_synthetic     # Stateful EXACTLY_ONCE checkpointing & watermark command (Vectorized Inline)
    │   ├── flink_checkpointcmd_scalar_synthetic     # Stateful EXACTLY_ONCE checkpointing & watermark command (Scalar Inline)
    │   ├── flink_catchupcmd_udf_kafka               # 30-second Kafka backlog pre-population & OS page-cache drain (Vectorized UDF)
    │   ├── flink_catchupcmd_inline_kafka           # 30-second Kafka backlog pre-population & OS page-cache drain (Vectorized Inline)
    │   ├── flink_catchupcmd_scalar_kafka            # 30-second Kafka backlog pre-population & OS page-cache drain (Scalar UDF)
    │   ├── flink_gccmd_scalar_synthetic             # Unified GC Logging (-Xlog:gc*) & JFR recording command (Scalar UDF)
    │   ├── flink_gccmd_udf_synthetic                # Unified GC Logging (-Xlog:gc*) & JFR recording command (Vectorized UDF)
    │   ├── flink_gccmd_inline_synthetic             # Unified GC Logging (-Xlog:gc*) & JFR recording command (Vectorized Inline)
    │   └── script_gc_0, script_gc_1                 # awk/jfr summary aggregation scripts
    └── results/                                 # Raw unedited output logs corresponding to Paper Tables 3–7
        ├── flink_standaloneresult                   # Standalone JMH + perfnorm + VTune telemetry (Table 3, Fig. 7a)
        ├── flink_ablationresult                     # 7-way pairwise JMH ablation throughput scores (Table 4)
        ├── flink_end2endresult_scalar_synthetic     # Flink Scalar UDF (synthetic) throughput & VTune report (Table 5, Fig. 7b)
        ├── flink_end2endresult_scalar_kafka         # Flink Scalar UDF (Kafka) throughput & VTune report (Table 5, Fig. 7b)
        ├── flink_end2endresult_udf_synthetic        # Flink Vectorized UDF (synthetic) throughput & VTune report (Table 5, Fig. 7b)
        ├── flink_end2endresult_udf_kafka            # Flink Vectorized UDF (Kafka) throughput & VTune report (Table 5, Fig. 7b)
        ├── flink_end2endresult_inline_synthetic# Flink Vectorized Inline (synthetic) throughput,perf& VTune report (Table 5, Fig. 7b)
        ├── flink_end2endresult_inline_kafka      # Flink Vectorized Inline (Kafka) throughput, perf & VTune report (Table 5, Fig. 7b)
        ├── scalar_gc.log, udf_gc.log, inline_gc.log # Raw HotSpot G1 Unified GC logs (1,000,000 frames, Table 6)
        ├── scalar_gc.jfr, udf_gc.jfr, inline_gc.jfr # Raw Java Flight Recorder recordings (1,000,000 frames, Table 6)
        ├── report_gc_0, report_gc_1                 # Aggregated GC & JFR pause/reclamation tables (Table 6)
        ├── flink_catchupresult_udf_kafka            # 30-second Kafka backlog catch-up log: Vectorized UDF (28,786 frames, Table 6)
        ├── flink_catchupresult_inline_kafka        # 30-second Kafka backlog catch-up log: Vectorized Inline (28,786 frames, Table 6)
        ├── flink_catchupresult_scalar_kafka         # 30-second Kafka backlog catch-up log: Scalar UDF (28,786 frames, Table 6)
        ├── flink_checkpointresult_inline_synthetic  # Stateful EXACTLY_ONCE checkpointing log: Vectorized Inline (Table 7)
        └── flink_checkpointresult_scalar_synthetic  # Stateful EXACTLY_ONCE checkpointing log: Scalar Inline (Table 7)

---

## 2. Software & Hardware Requirements

* **OS & Hardware:** Bare-metal Linux (Ubuntu 26.04.1 LTS), x86-64 CPU with **AVX-512** support (`avx512f`, `avx512vl`, `avx512bw`), 24 GB DDR4-3200 DRAM, 8 MB L3 cache.
* **Java Runtime:** **OpenJDK 25** (with `--add-modules=jdk.incubator.vector` and `--add-opens=java.base/java.nio=ALL-UNNAMED`).
* **Build Tool:** Apache Maven 3.9+ (builds shaded `target/benchmarks.jar` via `pom.xml`).
* **Profiling Tools (Optional):** Linux `perf` (`perf_event_paranoid <= 1`), Intel VTune Profiler 2026.4 (`uarch-exploration` via `/opt/intel/oneapi/setvars.sh`), and `jfr` (bundled with OpenJDK 25).
* **Distributed Broker (For `kafka` Data Source):** Apache Kafka 3.7.0 (ZooKeeper mode) running on `localhost:9092` (topic `librespeech-audio-stream`, 1 partition, replication factor 1) and Python 3.10+ with `numpy`, `scipy`, and `kafka-python` for `librespeech_producer.py`.

---

## 3. Building the Artifact

    mvn clean package -DskipTests

This produces `target/benchmarks.jar` containing both the standalone JMH microbenchmarks and `LocalFlinkFftDriver`.

---

## 4. Reproducing Paper Results (Tables 3–7 & Figures 7a–7b)

### A. Standalone Microarchitectural Telemetry (Table 3 & Figure 7a)
Runs `FftFinalPerformanceHarness` (`N=1024`, 5 warmup iterations, 10 measurement iterations of 1 s each) with JMH `-prof perfnorm` and Intel VTune `uarch-exploration` (via `commands/flink_vtunecmd_standalone`):

    # 1. Numerical equivalence check (Scalar DIT vs. Vectorized DIF)
    java --add-modules=jdk.incubator.vector --add-opens=java.base/java.nio=ALL-UNNAMED \
         -cp target/benchmarks.jar org.apache.flink.fft.benchmark.FftFinalPerformanceHarness verify

    # 2. Full throughput, Linux perfnorm, and VTune profiling (see commands/flink_standalonecmd -> results/flink_standaloneresult)
    bash commands/flink_standalonecmd

    # 3. Standalone Intel VTune uarch-exploration collection only (outputs to ./vtune_fft_standalone_results)
    sudo bash -c "source /opt/intel/oneapi/setvars.sh && PATH=\$PATH:\$(dirname \$(which java)) bash commands/flink_vtunecmd_standalone"

### B. Controlled 5-Factor Pairwise Ablation Study (Table 4)
Runs `FftAblationBenchmark` across all seven controlled configurations (`ablation1`–`ablation7`):

    # See commands/flink_ablationcmd -> results/flink_ablationresult
    java --add-modules=jdk.incubator.vector --add-opens=java.base/java.nio=ALL-UNNAMED \
         -cp target/benchmarks.jar org.apache.flink.fft.benchmark.FftAblationBenchmark

### C. End-to-End Apache Flink Streaming Topologies (Table 5 & Figure 7b)
`LocalFlinkFftDriver` accepts three positional arguments: `<engineMode> <dataSource> <profileMode>`, where:
* `engineMode`: `scalar`, `udf`, or `inline`
* `dataSource`: `synthetic` or `kafka`
Use code with caution.
• profileMode: verify, throughput, perf, vtune, or checkpoint
Each commands/flink_end2endcmd_{scalar,udf,inline}_{synthetic,kafka} wrapper runs throughput, numerical verification, perf stat, and delegates Intel VTune uarch-exploration collection to its corresponding commands/flink_vtunecmd_{scalar,udf,inline}_{synthetic,kafka} script (which writes results to ./vtune_fft_<mode>_<source>_results).
# 1. Synthetic in-memory stream (1,000,000 frames, N=1024)
# See commands/flink_end2endcmd_{scalar,udf,inline}synthetic -> results/flink_end2endresult{scalar,udf,inline}_synthetic
java --add-modules=jdk.incubator.vector --add-opens=java.base/java.nio=ALL-UNNAMED 
-Xms16g -Xmx16g -cp target/benchmarks.jar 
org.apache.flink.fft.pipeline.LocalFlinkFftDriver scalar synthetic throughput
java --add-modules=jdk.incubator.vector --add-opens=java.base/java.nio=ALL-UNNAMED 
-Xms16g -Xmx16g -cp target/benchmarks.jar 
org.apache.flink.fft.pipeline.LocalFlinkFftDriver udf synthetic throughput
java --add-modules=jdk.incubator.vector --add-opens=java.base/java.nio=ALL-UNNAMED 
-Xms16g -Xmx16g -cp target/benchmarks.jar 
org.apache.flink.fft.pipeline.LocalFlinkFftDriver inline synthetic throughput
# 2. Initialize Apache Kafka 3.7.0 & Topic Lifecycle (from Kafka installation root)
bin/zookeeper-server-start.sh config/zookeeper.properties &     # commands/kafka_zookeeper_start.sh
bin/kafka-server-start.sh config/server.properties &            # commands/kafka_broker_start.sh
bin/kafka-topics.sh --create --bootstrap-server localhost:9092 
--topic librespeech-audio-stream --partitions 1 --replication-factor 1  # commands/kafka_topic_create.sh
# Reset topic between runs (optional):
# bin/kafka-topics.sh --bootstrap-server localhost:9092 --delete --topic librespeech-audio-stream  # commands/kafka_topic_delete.sh
# 3. Distributed LibriSpeech Kafka ingestion (start producer before each Flink consumer mode)
# See commands/flink_end2endcmd_{scalar,udf,inline}kafka -> results/flink_end2endresult{scalar,udf,inline}_kafka
python3 src/scripts/librespeech_producer.py
java --add-modules=jdk.incubator.vector --add-opens=java.base/java.nio=ALL-UNNAMED 
-Xms16g -Xmx16g -cp target/benchmarks.jar 
org.apache.flink.fft.pipeline.LocalFlinkFftDriver scalar kafka throughput
java --add-modules=jdk.incubator.vector --add-opens=java.base/java.nio=ALL-UNNAMED 
-Xms16g -Xmx16g -cp target/benchmarks.jar 
org.apache.flink.fft.pipeline.LocalFlinkFftDriver udf kafka throughput
java --add-modules=jdk.incubator.vector --add-opens=java.base/java.nio=ALL-UNNAMED 
-Xms16g -Xmx16g -cp target/benchmarks.jar 
org.apache.flink.fft.pipeline.LocalFlinkFftDriver inline kafka throughput
# 4. Standalone Intel VTune uarch-exploration runs (optional; also invoked by flink_end2endcmd_*)
sudo bash -c "source /opt/intel/oneapi/setvars.sh && PATH=$PATH:$(dirname $(which java)) bash commands/flink_vtunecmd_scalar_synthetic"
sudo bash -c "source /opt/intel/oneapi/setvars.sh && PATH=$PATH:$(dirname $(which java)) bash commands/flink_vtunecmd_udf_synthetic"
sudo bash -c "source /opt/intel/oneapi/setvars.sh && PATH=$PATH:$(dirname $(which java)) bash commands/flink_vtunecmd_inline_synthetic"
sudo bash -c "source /opt/intel/oneapi/setvars.sh && PATH=$PATH:$(dirname $(which java)) bash commands/flink_vtunecmd_scalar_kafka"
sudo bash -c "source /opt/intel/oneapi/setvars.sh && PATH=$PATH:$(dirname $(which java)) bash commands/flink_vtunecmd_udf_kafka"
sudo bash -c "source /opt/intel/oneapi/setvars.sh && PATH=$PATH:$(dirname $(which java)) bash commands/flink_vtunecmd_inline_kafka"

D. JVM Memory Telemetry & 30-Second Kafka Backlog Catch-Up (Table 6)

# Unified GC Logging (-Xlog:gc*) and Java Flight Recorder (JFR) over 1,000,000 frames
bash commands/flink_gccmd_scalar_synthetic   # Scalar UDF
bash commands/flink_gccmd_udf_synthetic      # Vectorized UDF
bash commands/flink_gccmd_inline_synthetic   # Vectorized Inline
# Aggregate GC log and JFR summary metrics (produces results/report_gc_0 and results/report_gc_1)
bash commands/script_gc_0 > results/report_gc_0
bash commands/script_gc_1 > results/report_gc_1
# 30-second Kafka pre-buffering (28,786 frames) & OS page-cache backlog drain
bash commands/flink_catchupcmd_udf_kafka     # Vectorized UDF
bash commands/flink_catchupcmd_inline_kafka  # Vectorized Inline
bash commands/flink_catchupcmd_scalar_kafka  # Scalar UDF

E. Stateful EXACTLY_ONCE Checkpointing & Event-Time Watermarks (Table 7)

Evaluates CheckpointedVectorizedInlineOperator and CheckpointedScalarInlineOperator with 500 ms EXACTLY_ONCE barriers, 200 ms bounded out-of-orderness watermarks, and 4,096 B ListState<byte[]> window snapshots (excluding 81,920 B static twiddle LUTs):
# See commands/flink_checkpointcmd_inline_synthetic -> results/flink_checkpointresult_inline_synthetic
java --add-modules=jdk.incubator.vector --add-opens=java.base/java.nio=ALL-UNNAMED 
-Xms16g -Xmx16g -cp target/benchmarks.jar 
org.apache.flink.fft.pipeline.LocalFlinkFftDriver inline synthetic checkpoint
# See commands/flink_checkpointcmd_scalar_synthetic -> results/flink_checkpointresult_scalar_synthetic
java --add-modules=jdk.incubator.vector --add-opens=java.base/java.nio=ALL-UNNAMED 
-Xms16g -Xmx16g -cp target/benchmarks.jar 
org.apache.flink.fft.pipeline.LocalFlinkFftDriver scalar synthetic checkpoint

