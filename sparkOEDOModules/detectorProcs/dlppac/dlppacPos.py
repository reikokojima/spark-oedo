"""Position reconstruction from DLPPAC timing differences."""

from typing import NamedTuple

from pyspark.sql import Column, DataFrame, Row
from pyspark.sql import functions as F

from sparkOEDOModules.procModules import constants


class AxisColumns(NamedTuple):
    signal: str
    coordinate: str
    complete: Column
    difference: Column
    total: Column
    position: Column

    def columns(self, prefix: str = "") -> tuple[Column, Column, Column]:
        axis = self.signal.upper()
        return (
            self.difference.alias(f"{prefix}dT{axis}"),
            self.total.alias(f"{prefix}T{axis}sum"),
            self.position.alias(f"{prefix}Get{self.coordinate}"),
        )


def position_columns(ppac: str, param: Row) -> tuple[AxisColumns, AxisColumns]:
    """Calibrate signal pairs in ns, then apply coordinate corrections in mm."""
    def calibrated_axis(signal: str, index: int) -> AxisColumns:
        first = F.col(f"{ppac}{signal}1_timing")
        second = F.col(f"{ppac}{signal}2_timing")
        difference = first - second + param.delay_offset[index] - param.line_offset[index]

        return AxisColumns(
            signal=signal,
            coordinate=signal.upper(),
            complete=first.isNotNull() & second.isNotNull(),
            difference=difference,
            total=first + second,
            position=difference * param.ns2mm[index] * 0.5,
        )

    x = calibrated_axis("x", 0)
    y = calibrated_axis("y", 1)
    # Keep dTX/dTY and the timing sums named after their original signals.
    if param.exchange:
        x, y = y._replace(coordinate="X"), x._replace(coordinate="Y")
    if param.reflectx:
        x = x._replace(position=-x.position)
    x = x._replace(position=x.position - param.xy_offset[0])
    y = y._replace(position=y.position - param.xy_offset[1])
    return x, y


def dlppacPos(
    df_x1: DataFrame,
    df_x2: DataFrame,
    df_y1: DataFrame,
    df_y2: DataFrame,
    prm_df: DataFrame,
    ppac: str,
) -> tuple[DataFrame, DataFrame]:
    """Return X and Y data frames for one DLPPAC detector.

    Each input contains the event ID, timing and charge for one signal.
    Process() selects the earliest (rank-1) hit per event and signal first.
    Parameters are selected from prm_df by the detector name in ppac.
    Signal columns are prefixed with ppac; position columns are GetX/GetY.
    An axis requires both of its timing signals. With exchange enabled,
    the Y timing pair supplies GetX and the X timing pair supplies GetY.
    Output offsets are subtracted after axis exchange and X reflection.
    """
    parameters = prm_df.filter(F.col("name") == ppac).select(
        "ns2mm", "delay_offset", "line_offset","xy_offset", "exchange", "reflectx", "geometry"
    ).collect()
    if len(parameters) != 1:
        raise ValueError(
            f"Expected one geometry parameter row for {ppac!r}, got {len(parameters)}"
        )
    param = parameters[0]

    def rename_signal(frame: DataFrame, signal: str) -> DataFrame:
        return frame.select(
            constants.ID_COLNAME,
            F.col("timing").alias(f"{ppac}{signal}_timing"),
            F.col("charge").alias(f"{ppac}{signal}_charge"),
        )

    df_x1 = rename_signal(df_x1, "x1")
    df_x2 = rename_signal(df_x2, "x2")
    df_y1 = rename_signal(df_y1, "y1")
    df_y2 = rename_signal(df_y2, "y2")

    pairs = {
        "x": df_x1.join(df_x2, on=[constants.ID_COLNAME], how="inner"),
        "y": df_y1.join(df_y2, on=[constants.ID_COLNAME], how="inner"),
    }
    x, y = position_columns(ppac, param)
    return (
        pairs[x.signal].select("*", *x.columns()),
        pairs[y.signal].select("*", *y.columns()),
    )
