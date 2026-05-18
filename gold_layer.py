from pyspark.sql import SparkSession
from pyspark.sql.functions import col, length, split, size


def gold_layer(silver_path: str, gold_path: str):
    spark = SparkSession.builder.getOrCreate()
    df = spark.read.parquet(silver_path)

    gold = (
        df.withColumn("review_length", length(col("review_text_clean")))
        .withColumn("word_count", size(split(col("review_text_clean"), "\\s+")))
        .select(
            "review_text_clean",
            "review_title",
            "review_length",
            "word_count",
            "country",
            "rating_num",
            "sentiment_label",
        )
    )

    gold.write.mode("overwrite").partitionBy("sentiment_label").parquet(gold_path)
    return gold
