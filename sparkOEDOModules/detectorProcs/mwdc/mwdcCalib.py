"""Generate MWDC  drift time to distance calibration curves.

Input: RIDF segment Parquet (event_number, dev, fp, det, mod, binary data),
or the decoded segdata/hits format accepted by srppacMain.py.
Raw RIDF files and block_data Parquet must first be converted to segments.

Run from the repository root with the spark-oedo environment active::

    python -m sparkOEDOModules.detectorProcs.mwdc.mwdcCalib \
        --input /path/to/run_segdata.parquet

CSV curves are saved under constants.PRMFILE_PATH/mwdc.
Use --output to also save all curves as a Parquet dataset with detector and plane.
Configure the Scala decoder JAR in the environment before starting Spark.
"""
from pathlib import Path

import numpy as np
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from sparkOEDOModules.procModules import tref, manipulation, mapper, tot, calibrator, constants
from sparkOEDOModules.detectorProcs.srppac.srppacMain import DecodeRawData

Calib_NAMES = ["dca1x","dca1u","dca1y","dca2x","dca2u","dca2y"]

def make_dt2dl(
    spark: SparkSession,
    dataFrame: DataFrame,
    mwdc: str,
    range: list[float],
) -> DataFrame:

    """Create an MWDC calibration curve from charge-ranked hits.

    Uses the cumulative timing histogram.
    Returns a Spark DataFrame with drift time ``x`` and correction ``y``.
    The curve includes the endpoints (0, 0) and (1, 1).
    The same columns are saved to ``prm/mwdc/cal_mwdc_{det}_dt2dl.csv``.
    """
    # Aggregate in Spark so only the 400 bin counts are collected locally.
    bin_x = np.linspace(range[0], range[1], 401)
    bin_count = len(bin_x) - 1
    histogram = (
        dataFrame.filter(F.col("timing").between(float(bin_x[0]), float(bin_x[-1])))
        .withColumn(
            "bin",
            F.least(
                F.floor(
                    (F.col("timing") - float(bin_x[0]))
                    / float(bin_x[1] - bin_x[0])
                ).cast("int"),
                F.lit(bin_count - 1),
            ),
        )
        .groupBy("bin")
        .count()
    )
    hx_contents = np.zeros(bin_count, dtype=np.float64)
    for row in histogram.collect():
        hx_contents[row["bin"]] = row["count"]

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
    result = dataFrame.sparkSession.createDataFrame(
        rows, schema="x double, y double"
    )
    filename = Path(constants.PRMFILE_PATH) / "mwdc" / f"dt2dl_{mwdc}.csv"
    filename.parent.mkdir(parents=True, exist_ok=True)
    with filename.open("w") as outfile:
        outfile.write("x,y\n")
        for x, y in rows:
            outfile.write(f"{x:.5f},{y:.8f}\n")

    return result


def main():
    import argparse
    from sparkOEDOModules.procModules import gpu

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True,
                        help='input Parquet path, or a file stem under constants.DATA_PATH')
    parser.add_argument('--output', help='optional Parquet output for all calibration curves')
    parser.add_argument('--partitions', help='number of partitions', nargs='?', const=1, type=int)
    parser.add_argument('--limit', help='limit the number of events to process', type=int)
    gpu.add_arguments(parser)
    args = parser.parse_args()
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
    spark = builder.getOrCreate()
    df = None
    try:
        raw_df = spark.read.parquet(input_path)
        if args.limit is not None:
            raw_df = raw_df.limit(args.limit)
        if args.partitions is not None:
            raw_df = raw_df.repartition(args.partitions)
        exploded_df = DecodeRawData(spark, raw_df)
        # Calibration creation only needs channel maps, not existing curve CSVs.
        mapping_df = mapper.ReadMapCSV(spark, 'mwdc.csv', Calib_NAMES)
        tref_mapping_df = tref.ReadCSV(spark)
        df = mapper.Map(exploded_df, mapping_df, [constants.ID_COLNAME,"cat","value","id","edge","dev","fp","det","geo"])
        tref_df = tref.Tref(exploded_df, tref_mapping_df)
        ################## for sharaq 18, double entries are generated for the same event and same channel. To remove the double entries, we will use the following logic:
        id_col = constants.ID_COLNAME
        target = ((F.col("dev") == 11)& (F.col("fp") == 10)& (F.col("det") == 31)& (F.col("geo") == 0))
        reference = ((F.col("dev") == 11)& (F.col("fp") == 10)& (F.col("det") == 31)& (F.col("geo") == 1))
        event_window = Window.partitionBy(id_col)
        new_tref_df = tref_df.withColumn("_ref_value",F.max(F.when(reference, F.col("value"))).over(event_window),)
        # 同じイベント・同じチャンネル内で、基準値との差が小さい順に番号を付ける
        rank_window = (
             Window.partitionBy(id_col, "dev", "fp", "det", "geo")
            .orderBy(F.abs(F.col("value") - F.col("_ref_value"))
                     .asc_nulls_last(),F.col("value").asc(),))
        filtered_df = (new_tref_df.withColumn("_rank", F.row_number().over(rank_window))
                       .filter((~target)| F.col("_ref_value").isNull()| (F.col("_rank") == 1)).drop("_ref_value", "_rank"))
        ################################################################################
        df = tref.SubtractTref(df,filtered_df) # Tref subtraction
        df = manipulation.Validate(df,[-100000,100000])
        df = tot.Tot(df)
        ## Keep the earliest hit per event and signal before joining detector data.
        ## Rank before ToFloat adds random jitter to the measured timing.
        hit_window = Window.partitionBy(constants.ID_COLNAME, "cat").orderBy(
            F.col("timing").asc_nulls_last(), F.col("charge").desc_nulls_last(),
            F.col("id").asc_nulls_last(),
        )
        df = df.withColumn("rank", F.row_number().over(hit_window))
        df = df.filter(F.col("rank") == 1).drop("rank")
        ##############################################################################
        df = calibrator.ToFloat(df,"charge", 0, 0.09765627)
        df = calibrator.ToFloat(df,"timing", 0, 0.09765627).cache()
        curves = None
        curve_count = 0
        for mwdc in Calib_NAMES:
            plane_df = df.filter(F.col('cat') == mwdc)
            if plane_df.isEmpty():
                print(f'Skipping {mwdc}: no hits')
                continue
            curve = make_dt2dl(spark,plane_df, mwdc, range=[-1675, -1475])
            curve_count += 1
            print(f'Created calibration curve for {mwdc}')
            if args.output is not None:
                curve = (curve.withColumn('mwdc', F.lit(mwdc))
                         .select('mwdc'))
                curves = curve if curves is None else curves.unionByName(curve)
        if curve_count == 0:
            raise ValueError('No MWDC hits available for calibration')
        if args.output is not None:
            curves.write.parquet(args.output)
            print(f'Saved calibration curves to {args.output}')

    finally:
        if df is not None:
            df.unpersist()
        spark.stop()


if __name__ == '__main__':
    main()
