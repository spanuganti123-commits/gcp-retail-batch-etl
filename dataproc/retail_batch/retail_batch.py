
import argparse

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    trim,
    to_date,
    year,
    month,
    round as spark_round
)
from pyspark.sql.types import (
    StructType,
    StructField,
    StringType
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--input", required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--dataset", required=True)

    args = parser.parse_args()

    spark = (
        SparkSession.builder
        .appName("Retail-Sales-Batch-ETL")
        .getOrCreate()
    )

    # 1. Define the incoming CSV schema.
    schema = StructType([
        StructField("order_id", StringType(), True),
        StructField("order_date", StringType(), True),
        StructField("customer_id", StringType(), True),
        StructField("city", StringType(), True),
        StructField("category", StringType(), True),
        StructField("product", StringType(), True),
        StructField("quantity", StringType(), True),
        StructField("unit_price", StringType(), True),
        StructField("payment_method", StringType(), True)
    ])

    # 2. Read source CSV into ONE DataFrame.
    df = (
        spark.read
        .option("header", True)
        .schema(schema)
        .csv(args.input)
    )

    print("Source record count:", df.count())

    # 3. Clean whitespace and convert data types.
    df = (
        df
        .withColumn("order_id", trim(col("order_id")))
        .withColumn("customer_id", trim(col("customer_id")))
        .withColumn("order_date", to_date(col("order_date"), "yyyy-MM-dd"))
        .withColumn("quantity", col("quantity").cast("integer"))
        .withColumn("unit_price", col("unit_price").cast("decimal(12,2)"))
    )

    # 4. Remove invalid records.
    df = df.dropna(
        subset=[
            "order_id",
            "order_date",
            "customer_id",
            "quantity",
            "unit_price"
        ]
    )

    df = df.filter(
        (col("order_id") != "") &
        (col("customer_id") != "") &
        (col("quantity") > 0) &
        (col("unit_price") > 0)
    )

    # 5. Remove duplicate orders.
    df = df.dropDuplicates(["order_id"])

    print("Clean record count:", df.count())

    # 6. Apply business transformations.
    df = (
        df
        .withColumn(
            "total_amount",
            spark_round(
                col("quantity") * col("unit_price"),
                2
            )
        )
        .withColumn("order_year", year(col("order_date")))
        .withColumn("order_month", month(col("order_date")))
    )

    # 7. Write directly to the pre-created BigQuery table.
    destination = f"{args.project}.{args.dataset}.raw_orders"

    (
        df.write
        .format("bigquery")
        .option("writeMethod", "direct")
        .mode("append")
        .save(destination)
    )

    print("Data successfully written to:", destination)

    spark.stop()


if __name__ == "__main__":
    main()
