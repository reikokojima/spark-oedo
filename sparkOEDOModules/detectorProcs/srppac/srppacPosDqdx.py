from pyspark.sql import functions as F
from pyspark.sql import Column, DataFrame
from typing import Callable
from pyspark.sql.window import Window
from sparkOEDOModules.procModules import constants

def srppacPosDqdx(dataFrame: DataFrame, c0UDF: Callable[[Column],Column], max_hit: int, center: float, stripWidth: float, detOffset: float = 0, turned: bool = False):
    """
    Calculate position from SRPPAC raw data

    Parameters
    ----------
    dataFrame: input dataframe that contains event_id, id, charge, timing
    c0UDF: udf function for conversion table
    max_hit: Maximum number of hits allowed per event
    center: Center strip position
    stripWidth: strip width of the PPAC
    detOffset: Offset of the detector position (default: 0)
    turned: A flag for flipping the axis (default: False)

    Returns
    -------
    DataFrame with event ID, position and converted charge ratio
    """
    pairs = peak_pairs(dataFrame, max_hit, [constants.ID_COLNAME])
    pairs = pairs.withColumn("c0c1_conv", c0UDF(F.col("c0c1")))
    pos = position_column(
        F.col("id0"), F.col("id1"), F.col("c0c1_conv"), center, stripWidth, detOffset, turned
    )
    return pairs.select(constants.ID_COLNAME, pos.alias("pos"), "c0c1_conv")


def peak_pairs(hits: DataFrame, max_hit: int, group_columns: list[str]) -> DataFrame:
    """Select the two largest charges per group and require adjacent strips."""
    window = Window.partitionBy(*group_columns).orderBy(F.desc("charge"))
    ranked = hits.withColumn("rank", F.row_number().over(window))

    # Count all hits, including those with a missing trailing edge.
    pairs = ranked.groupBy(*group_columns).agg(
        F.max(F.when(F.col("rank") == 1, F.col("charge"))).alias("c0"),
        F.max(F.when(F.col("rank") == 2, F.col("charge"))).alias("c1"),
        F.max(F.when(F.col("rank") == 1, F.col("id"))).alias("id0"),
        F.max(F.when(F.col("rank") == 2, F.col("id"))).alias("id1"),
        F.max("rank").alias("hit_count"),
    )
    pairs = pairs.filter(
        (F.col("hit_count") <= max_hit) & (F.abs(F.col("id0") - F.col("id1")) == 1)
    )
    c0, c1 = F.col("c0"), F.col("c1")
    return pairs.withColumn("c0c1", (c0 - c1) / (c0 + c1))


def position_column(
    id0: Column, id1: Column, converted: Column, center: float,
    strip_width: float, offset: float, turned: bool,
) -> Column:
    """Interpolate from the highest-charge strip towards its neighbour."""
    direction = F.when(id0 < id1, 1).otherwise(-1)
    strip = id0 - center + (1 - converted) * direction * 0.5
    position = strip * strip_width - offset
    return -position if turned else position
