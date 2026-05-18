from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType


def bronze_layer(spark: SparkSession, input_csv: str, bronze_path: str):
    schema = StructType([
        StructField("Reviewer Name", StringType(), True),
        StructField("Profile Link", StringType(), True),
        StructField("Country", StringType(), True),
        StructField("Review Count", StringType(), True),
        StructField("Review Date", StringType(), True),
        StructField("Rating", StringType(), True),
        StructField("Review Title", StringType(), True),
        StructField("Review Text", StringType(), True),
        StructField("Date of Experience", StringType(), True),
    ])

    df = (
        spark.read
        .option("header", True)
        .option("escape", '"')
        .option("multiLine", True)
        .schema(schema)
        .csv(input_csv)
    )

    df.write.mode("overwrite").parquet(bronze_path)
    return df
