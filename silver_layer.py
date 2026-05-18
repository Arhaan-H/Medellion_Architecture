from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    regexp_extract,
    trim,
    lower,
    to_timestamp,
    to_date,
    when,
    regexp_replace,
)


def silver_layer(bronze_path: str, silver_path: str):
    spark = SparkSession.builder.getOrCreate()
    df = spark.read.parquet(bronze_path)

    cleaned = (
        df.withColumn("reviewer_name", trim(col("Reviewer Name")))
        .withColumn("profile_link", trim(col("Profile Link")))
        .withColumn("country", trim(lower(col("Country"))))
        .withColumn(
            "review_count",
            regexp_extract(col("Review Count"), r"(\d+)", 1).cast("int"),
        )
        .withColumn(
            "rating_num",
            regexp_extract(col("Rating"), r"(\d+)", 1).cast("int"),
        )
        .withColumn(
            "review_date",
            to_timestamp(col("Review Date"), "yyyy-MM-dd'T'HH:mm:ss.SSS'Z'"),
        )
        .withColumn(
            "experience_date",
            to_date(col("Date of Experience"), "dd-MMM-yy"),
        )
        .withColumn("review_title", trim(col("Review Title")))
        .withColumn("review_text", trim(col("Review Text")))
        .withColumn(
            "review_text_clean",
            lower(regexp_replace(col("Review Text"), "[\r\n]+", " ")),
        )
        .withColumn(
            "sentiment_label",
            when(col("rating_num") >= 4, 1)
            .when(col("rating_num") <= 2, 0)
            .otherwise(None),
        )
    )

    silver = (
        cleaned.filter(col("review_text").isNotNull() & (col("review_text") != ""))
        .filter(col("sentiment_label").isNotNull())
        .select(
            "reviewer_name",
            "profile_link",
            "country",
            "review_count",
            "rating_num",
            "review_date",
            "experience_date",
            "review_title",
            "review_text",
            "review_text_clean",
            "sentiment_label",
        )
    )

    silver.write.mode("overwrite").parquet(silver_path)
    return silver
