from pyspark.sql import functions as F
from pyspark.sql import Column, DataFrame
from typing import Callable
from sparkOEDOModules.procModules import constants

def mwdcdt2dl(dataFrame: DataFrame, c0UDF: Callable[[Column],Column], cellsize: float):
    """
    Calculate position from MWDC raw data

    Parameters
    ----------
    dataFrame: input dataframe that contains event_id, id, charge, timing
    c0UDF: udf function for conversion table
    cellsize: Cell size of each plane

    Returns
    -------
    Dataframe with event ID, hit id position and drift length
    """
    df_dl = dataFrame.withColumn("dl", c0UDF(F.col("timing"))*F.lit(cellsize)/2)

    # Select the desired columns along with the new "pos" column
    df_final = df_dl.select(constants.ID_COLNAME, "dl")

    return df_final
