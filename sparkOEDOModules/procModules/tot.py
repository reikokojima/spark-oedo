from pyspark.sql import DataFrame
from pyspark.sql.functions import col, row_number
from pyspark.sql.window import Window
from sparkOEDOModules.procModules import constants

def Tot(dataFrame: "DataFrame") -> DataFrame:
    """
    Generating timing charge data from ToT
    dataFrame: Input data frame with event ID, cat, id, value, edge columns
    return: dataframe with id, charge, timing data. Leading hits (edge=0)
        without a trailing hit (edge=1) retain their timing with null charge.
    """
    # Separate DataFrames for edge=1 and edge=0
    df_edge_1 = dataFrame.filter(col("edge") == 0).select(constants.ID_COLNAME, "cat", "id", "value")
    df_edge_0 = dataFrame.filter(col("edge") == 1).select(col(constants.ID_COLNAME).alias("event_id0"), col("cat").alias("cat0"), col("id").alias("id0"), col("value").alias("value0"))

    # Keep leading hits without a trailing hit; subtraction leaves charge null.
    # Matched edges must still have a positive time difference.
    df_joined = df_edge_1.join(df_edge_0,on=[df_edge_1["id"] == df_edge_0["id0"],df_edge_1["cat"] == df_edge_0["cat0"],df_edge_1[constants.ID_COLNAME] == df_edge_0["event_id0"],],how="left",) \
                         .withColumn("charge", col("value0") - col("value")) \
                         .filter(col("value0").isNull() | (col("charge") > 0))

    # Use a window function to find the smallest positive difference per (event_id, id, value)
    window_spec = Window.partitionBy(constants.ID_COLNAME, "cat", "id", "value").orderBy("charge")
    df_result = df_joined.withColumn("rank", row_number().over(window_spec)).filter(col("rank") == 1).drop("rank") \
                         .select(constants.ID_COLNAME, "cat", "id", "charge", col("value").alias("timing"))

    return df_result
