from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    Tokenizer,
    StopWordsRemover,
    HashingTF,
    IDF,
    VectorAssembler,
)
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator


def ml_pipeline(gold_path: str, model_path: str = None):
    spark = SparkSession.builder.getOrCreate()
    df = spark.read.parquet(gold_path)

    tokenizer = Tokenizer(inputCol="review_text_clean", outputCol="words")
    remover = StopWordsRemover(inputCol="words", outputCol="filtered_words")
    hashing_tf = HashingTF(inputCol="filtered_words", outputCol="raw_features", numFeatures=20000)
    idf = IDF(inputCol="raw_features", outputCol="tfidf_features")
    assembler = VectorAssembler(
        inputCols=["tfidf_features", "review_length", "word_count"],
        outputCol="features",
    )
    lr = LogisticRegression(featuresCol="features", labelCol="sentiment_label", maxIter=20)

    pipeline = Pipeline(stages=[tokenizer, remover, hashing_tf, idf, assembler, lr])

    train, test = df.randomSplit([0.8, 0.2], seed=42)
    model = pipeline.fit(train)
    predictions = model.transform(test)

    binary_eval = BinaryClassificationEvaluator(
        labelCol="sentiment_label", rawPredictionCol="rawPrediction", metricName="areaUnderROC"
    )
    multi_eval = MulticlassClassificationEvaluator(
        labelCol="sentiment_label",
        predictionCol="prediction",
        metricName="accuracy",
    )

    roc_auc = binary_eval.evaluate(predictions)
    accuracy = multi_eval.evaluate(predictions)
    print(f"Test accuracy: {accuracy:.4f}")
    print(f"Test AUC: {roc_auc:.4f}")

    if model_path:
        model.write().overwrite().save(model_path)
        print(f"Model saved to {model_path}")

    return model, predictions
