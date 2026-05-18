from pyspark.sql import SparkSession

from bronze_layer import bronze_layer
from gold_layer import gold_layer
from ml_pipeline import ml_pipeline
from silver_layer import silver_layer


def build_spark_session(app_name: str = "AmazonReviewsETL"):
    return (
        SparkSession.builder
        .appName(app_name)
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.driver.memory", "2g")
        .getOrCreate()
    )


def main():
    import argparse

    parser = argparse.ArgumentParser(description="PySpark Bronze/Silver/Gold pipeline for Amazon Reviews")
    parser.add_argument(
        "--input",
        default="Amazon_Reviews.csv",
        help="Path to the raw Amazon_Reviews.csv file",
    )
    parser.add_argument(
        "--output",
        default="./output",
        help="Base output directory for bronze/silver/gold data",
    )
    parser.add_argument(
        "--model",
        default="./output/model",
        help="Directory to save the trained ML model",
    )
    args = parser.parse_args()

    spark = build_spark_session()
    bronze_path = f"{args.output}/bronze"
    silver_path = f"{args.output}/silver"
    gold_path = f"{args.output}/gold"

    print("Starting Bronze layer...")
    bronze_layer(spark, args.input, bronze_path)
    print("Bronze layer complete.")

    print("Starting Silver layer...")
    silver_layer(bronze_path, silver_path)
    print("Silver layer complete.")

    print("Starting Gold layer...")
    gold_layer(silver_path, gold_path)
    print("Gold layer complete.")

    print("Starting ML pipeline...")
    ml_pipeline(gold_path, model_path=args.model)
    print("ML pipeline complete.")

    spark.stop()


if __name__ == "__main__":
    main()
