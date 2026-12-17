import time
import numpy as np
import scipy.io.wavfile as wav
from kafka import KafkaProducer


def stream_audio(file_path):
    # Connect to the localized active Kafka broker
    BOOTSTRAP_SERVERS = ["localhost:9092"]
    TOPIC_NAME = "librespeech-audio-stream"  # FIX: Match Flink's expected topic

    # producer = KafkaProducer(bootstrap_servers=BOOTSTRAP_SERVERS)

    producer = KafkaProducer(
        bootstrap_servers=BOOTSTRAP_SERVERS,
        linger_ms=20,  # Wait up to 20ms to batch messages together
        batch_size=65536,  # Increase batch size to 64KB
        compression_type="gzip",  # Reduce network payload size
    )

    # Read the audio frame metadata
    sample_rate, data = wav.read(file_path)

    # Force transformation to single-channel 32-bit float normalized between -1.0 and 1.0
    if data.dtype != np.float32:
        data = data.astype(np.float32) / 32768.0

    frame_size = 1024
    print(
        f"🚀 Broadcasting looped audio stream from {file_path} into Kafka ({sample_rate}Hz)..."
    )

    # Infinite loop to keep streaming the same file until Flink reaches its frame limit
    while True:
        for i in range(0, len(data) - frame_size, frame_size):
            chunk = data[i : i + frame_size]
            byte_payload = chunk.tobytes()

            # Dispatch to correct Kafka topic
            producer.send(TOPIC_NAME, byte_payload)

            # Replicate real-world speaker capturing rate (1024 / 16000 = 0.064 sec)
            # time.sleep(frame_size / sample_rate)

        # CRITICAL FIX: Force backpressure by draining the internal memory buffer
        # before restarting the loop sequence
        print("⏳ Draining producer memory buffer to Kafka...")
        producer.flush()
        print("🔄 Audio file completed. Restarting loop sequence...")


if __name__ == "__main__":
    stream_audio("/path/to/flink-fft-benchmarks/librispeech/sample.wav")
