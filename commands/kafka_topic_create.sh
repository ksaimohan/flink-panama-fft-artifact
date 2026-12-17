bin/kafka-topics.sh --create --bootstrap-server localhost:9092 \
    --topic librespeech-audio-stream \
    --partitions 1 \
    --replication-factor 1
