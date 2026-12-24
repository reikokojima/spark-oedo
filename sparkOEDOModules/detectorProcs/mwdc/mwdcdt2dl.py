from pyspark.sql import functions as F
from pyspark.sql import Column, DataFrame
from typing import Callable
from sparkOEDOModules.procModules import constants


def drift_length_column(timing: Column, converter: Callable[[Column], Column], cellsize: float) -> Column:
    """Convert drift time to distance in mm for one measurement plane."""
    return converter(timing) * F.lit(cellsize) / 2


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
    dl = drift_length_column(F.col("timing"), c0UDF, cellsize)
    return dataFrame.select(constants.ID_COLNAME, dl.alias("dl"))
