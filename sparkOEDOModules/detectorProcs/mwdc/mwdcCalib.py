"""Generate MWDC drift time to distance calibration curves.

Input: RIDF segment Parquet (event_number, dev, fp, det, mod, binary data),
or the decoded segdata/hits format accepted by srppacMain.py.
Raw RIDF files and block_data Parquet must first be converted to segments.

Run from the repository root with the spark-oedo environment active::

    python -m sparkOEDOModules.detectorProcs.mwdc.mwdcCalib \
        --input /path/to/run_segdata.parquet

CSV curves are saved under constants.PRMFILE_PATH/mwdc.
Use --output to also save all curves as a Parquet dataset with columns mwdc, x, y.
Configure the Scala decoder JAR in the environment before starting Spark.
"""
from pathlib import Path

import numpy as np
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from sparkOEDOModules.procModules import tref, manipulation, mapper, calibrator, constants
from sparkOEDOModules.detectorProcs.mwdc.mwdcMain import DecodeRawData

Calib_NAMES = ["dca1x", "dca1u", "dca1y", "dca2x", "dca2u", "dca2y"]


def _earliest_timings(hits: DataFrame) -> DataFrame:
    """Select the earliest valid hit and its ToT per event and plane."""
    event = constants.ID_COLNAME
    # 最初の立上りに対し、同じワイヤーで直後の立下りを探す。
    # idがnullのときはtot.Totの等値結合と同様に立下りを対応させない。
    trailing = (F.col("edge") == 1) & F.col("id").isNotNull()
    wires = hits.groupBy(event, "cat", "id").agg(
        F.min(F.when(F.col("edge") == 0, F.col("value"))).alias("timing"),
        F.collect_list(F.when(trailing, F.col("value"))).alias("trailing"),
    )
    next_edge = F.array_min(F.filter("trailing", lambda t: t > F.col("timing")))
    # 立下りなしはcharge=nullで残す。立下りがすべて立上り以前なら無効。
    pulses = wires.withColumn("charge", next_edge - F.col("timing")).filter(
        F.col("timing").isNotNull()
        & ((F.size("trailing") == 0) | F.col("charge").isNotNull())
    )
    # mwdcMainと同様、最早時刻が一致した場合は大きい電荷を優先する。
    priority = F.struct(-F.col("timing"), F.col("charge"))
    return pulses.groupBy(event, "cat").agg(
        F.min("timing").alias("timing"),
        F.max_by("charge", priority).alias("charge"),
    )


def _timing_histograms(hits: DataFrame, bin_x: np.ndarray) -> dict[str, np.ndarray]:
    """Collect at most 400 bins and one out-of-range count per plane."""
    bin_count = len(bin_x) - 1
    timing = F.col("timing")
    index = F.floor((timing - float(bin_x[0])) / float(bin_x[1] - bin_x[0])).cast("int")
    # 範囲外はnullビンにまとめ、ヒットなしの面と範囲外のみの面を区別する。
    bin_number = F.when(
        timing.between(float(bin_x[0]), float(bin_x[-1])),
        F.least(index, F.lit(bin_count - 1)),
    )
    counts = hits.select("cat", bin_number.alias("bin")).groupBy("cat", "bin").count()
    histograms = {}
    for row in counts.collect():
        if row.cat not in histograms:
            histograms[row.cat] = np.zeros(bin_count, dtype=np.float64)
        if row.bin is not None:
            histograms[row.cat][row.bin] = row["count"]
    return histograms


def _write_curve(
    mwdc: str, bin_x: np.ndarray, hx_contents: np.ndarray,
) -> list[tuple[float, float]]:
    """Write the trimmed cumulative histogram to CSV and return its points."""
    total = hx_contents.sum()
    if total <= 0:
        raise ValueError(
            f"No valid timing values in [{bin_x[0]}, {bin_x[-1]}] for {mwdc}"
        )

    tx = (bin_x[:-1] + bin_x[1:]) / 2.0
    histy_x = np.cumsum(hx_contents) / total
    tolerance = 1e-3
    begin_x = int(np.searchsorted(histy_x, tolerance))
    end_x = int(np.searchsorted(histy_x, 1.0 - tolerance))
    tx = tx[begin_x:end_x + 1]
    histy_x = histy_x[begin_x:end_x + 1]
    rows = [(float(x), float(y)) for x, y in zip(tx, histy_x)]
    filename = Path(constants.PRMFILE_PATH) / "mwdc" / f"dt2dl_{mwdc}.csv"
    filename.parent.mkdir(parents=True, exist_ok=True)
    with filename.open("w") as outfile:
        outfile.write("x,y\n")
        for x, y in rows:
            outfile.write(f"{x:.5f},{y:.8f}\n")

    return rows


def make_dt2dl(
    spark: SparkSession,
    dataFrame: DataFrame,
    mwdc: str,
    range: list[float],
) -> DataFrame:
    """Write a single plane's calibration CSV and return its x, y columns."""
    bin_x = np.linspace(range[0], range[1], 401)
    histograms = _timing_histograms(dataFrame.withColumn("cat", F.lit(mwdc)), bin_x)
    rows = _write_curve(mwdc, bin_x, histograms.get(mwdc, np.zeros(len(bin_x) - 1)))
    return spark.createDataFrame(rows, schema="x double, y double")


def main(argv: list[str] | DataFrame, *, cache_timings: bool = True) -> DataFrame:
    """Write calibration curves and return event ID, cat, timing and charge.

    In notebooks use calibrate(raw_df). main(raw_df) and main(["--input", path]) also work.
    Timings are cached by default to reuse the same jittered values. Call
    timings.unpersist() after use and stop any session you started here.
    """
    if isinstance(argv, DataFrame):
        return calibrate(argv, cache_timings=cache_timings)

    import argparse
    from sparkOEDOModules.procModules import gpu

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True,
                        help='input Parquet path, or a file stem under constants.DATA_PATH')
    parser.add_argument('--output', help='optional Parquet output for all calibration curves')
    parser.add_argument('--partitions', help='number of partitions', nargs='?', const=1, type=int)
    parser.add_argument('--limit', help='limit the number of events to process', type=int)
    gpu.add_arguments(parser)
    args = parser.parse_args(argv)
    if args.partitions is not None and args.partitions < 1:
        parser.error('--partitions must be positive')
    input_name = args.input.rstrip('/')
    if not input_name:
        parser.error('--input must not be empty')
    if input_name.endswith('.parquet') or '/' in input_name:
        input_path = input_name
    else:
        input_path = constants.DATA_PATH.rstrip('/') + '/' + input_name + '.parquet'
    if args.output is not None and input_path == args.output.rstrip('/'):
        parser.error('--output must differ from --input')

    builder = SparkSession.builder.appName('MWDCCalibration')
    if constants.SERVER_TYPE != 'aws':
        builder = (builder.master(constants.MASTER)
                   .config('spark.driver.memory', '20g')
                   .config('spark.executor.memory', '20g'))
    try:
        builder = gpu.configure(builder, args)
    except ValueError as exc:
        parser.error(str(exc))
    existing_session = SparkSession.getActiveSession()
    spark = builder.getOrCreate()
    try:
        raw_df = spark.read.parquet(input_path)
        if args.limit is not None:
            raw_df = raw_df.limit(args.limit)
        return calibrate(
            raw_df, cache_timings=cache_timings, partitions=args.partitions, output=args.output,
        )
    except BaseException:
        if existing_session is None:
            spark.stop()
        raise


def calibrate(
    raw_df: DataFrame,
    *,
    cache_timings: bool = True,
    partitions: int | None = None,
    output: str | None = None,
) -> DataFrame:
    """Write curves and return event ID, cat, timing and charge for each hit.

    The charge is the selected hit's time over threshold in ns, or null
    when there is no trailing edge.

    This entry point never reads command-line arguments. Call df.unpersist()
    after using the returned DataFrame when cache_timings is enabled.
    """
    spark = raw_df.sparkSession
    timings = None
    try:
        # マップにあるセグメントだけをデコードする。Trefに必要な別geoも残す。
        mapping_df = mapper.ReadMapCSV(spark, 'mwdc.csv', Calib_NAMES).filter(
            F.col("cat").isin(Calib_NAMES)
        )
        keys = ["dev", "fp", "det"]
        segments = mapping_df.select(*(F.col(k).cast("int").alias(k) for k in keys))
        if "segdata" not in raw_df.columns and set(keys).issubset(raw_df.columns):
            raw_df = raw_df.join(F.broadcast(segments), keys, "left_semi")
        if partitions is not None:
            raw_df = raw_df.repartition(partitions)
        exploded_df = DecodeRawData(spark, raw_df)
        if "segdata" in raw_df.columns:
            exploded_df = exploded_df.join(F.broadcast(segments), keys, "left_semi")

        id_col = constants.ID_COLNAME
        hits = mapper.Map(exploded_df, mapping_df, [
            id_col, "cat", "value", "id", "edge", "dev", "fp", "det", "geo",
        ])
        tref_df = tref.Tref(exploded_df, tref.ReadCSV(spark))
        # SHARAQ18の重複Tref対策。geo=1の最大時刻に最も近いgeo=0の時刻を残す。
        fe10 = (F.col("dev") == 11) & (F.col("fp") == 10) & (F.col("det") == 31)
        target = fe10 & (F.col("geo") == 0)
        reference = fe10 & (F.col("geo") == 1)
        ref_time = F.max(F.when(reference, F.col("value"))).over(Window.partitionBy(id_col))
        tref_df = tref_df.withColumn("_ref_value", ref_time)
        rank_window = Window.partitionBy(id_col, "dev", "fp", "det", "geo").orderBy(
            F.abs(F.col("value") - F.col("_ref_value")).asc_nulls_last(), F.col("value").asc(),
        )
        keep = (~target) | F.col("_ref_value").isNull() | (F.col("_rank") == 1)
        filtered_df = (tref_df.withColumn("_rank", F.row_number().over(rank_window))
                       .filter(keep).drop("_ref_value", "_rank"))
        hits = tref.SubtractTref(hits, filtered_df)
        hits = manipulation.Validate(hits, [-100000, 100000])
        earliest = _earliest_timings(hits)
        timings = calibrator.ToFloat(earliest, "timing", 0, 0.09765627)
        timings = calibrator.ToFloat(timings, "charge", 0, 0.09765627)
        if cache_timings:
            timings = timings.cache()

        bin_x = np.linspace(-1675, -1475, 401)
        histograms = _timing_histograms(timings, bin_x)
        if not histograms:
            raise ValueError('No MWDC hits available for calibration')

        curves = []
        for mwdc in Calib_NAMES:
            if mwdc not in histograms:
                print(f'Skipping {mwdc}: no hits')
                continue
            rows = _write_curve(mwdc, bin_x, histograms[mwdc])
            print(f'Created calibration curve for {mwdc}')
            if output is not None:
                curves.extend((mwdc, x, y) for x, y in rows)
        if output is not None:
            result = spark.createDataFrame(curves, "mwdc string, x double, y double")
            result.coalesce(1).write.parquet(output)
            print(f'Saved calibration curves to {output}')

        return timings
    except BaseException:
        if cache_timings and timings is not None:
            timings.unpersist()
        raise


if __name__ == '__main__':
    import sys

    timings = main(sys.argv[1:], cache_timings=False)
    timings.sparkSession.stop()
