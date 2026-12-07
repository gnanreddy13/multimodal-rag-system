import json

import boto3
import psycopg
from confluent_kafka import Consumer

from detect import detect_type

s3 = boto3.client(
    "s3",
    endpoint_url="http://localhost:9000",
    aws_access_key_id="raguser",
    aws_secret_access_key="ragpassword123",
    region_name="us-east-1",
)

consumer = Consumer(
    {
        "bootstrap.servers": "localhost:9092",
        "group.id": "workers",
        "auto.offset.reset": "earliest",
        "enable.auto.commit": False,
    }
)
consumer.subscribe(["file-upload"])

conn = psycopg.connect("host=localhost port=5432 dbname=rag user=rag password=rag")

try:
    while True:
        msg = consumer.poll(1)
        if msg is None:
            continue

        if msg.error() is not None:
            print("error:", msg.error())
            continue
        else:
            raw = msg.value()
            if raw is None:
                continue

            text = raw.decode("utf-8")
            event = json.loads(text)

            try:
                obj = s3.get_object(Bucket=event["bucket"], Key=event["key"])
                file_bytes = obj["Body"].read()
            except s3.exceptions.NoSuchKey:
                print(f"{event['key']} doesnt exist")
                consumer.commit(message=msg)
                continue

            detected = detect_type(file_bytes)

            cur = conn.execute(
                "INSERT INTO files (file_id, bucket, key, content_type) "
                "VALUES (%s, %s, %s, %s) ON CONFLICT (file_id) DO NOTHING",
                (
                    event["file_id"],
                    event["bucket"],
                    event["key"],
                    detected,
                ),
            )

            print("found file id:", event["file_id"], "and its key:", event["key"])
            conn.commit()
            consumer.commit(message=msg)

except KeyboardInterrupt:
    print("\nstopping...")

finally:
    consumer.close()
    conn.close()
