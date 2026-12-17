"""Generate SRPPAC charge-ratio calibration curves.

Input: RIDF segment Parquet (event_number, dev, fp, det, mod, binary data),
or the decoded segdata/hits format accepted by srppacMain.py.
Raw RIDF files and block_data Parquet must first be converted to segments.

Run from the repository root with the spark-oedo environment active::

    python -m sparkOEDOModules.detectorProcs.srppac.srppacCalib \
        --input /path/to/run_segdata.parquet

CSV curves are saved under constants.PRMFILE_PATH/srppac.
Use --output to also save all curves as a Parquet dataset with detector and plane.
Configure the Scala decoder JAR in the environment before starting Spark.
"""
from pathlib import Path

import numpy as np
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from sparkOEDOModules.procModules import tref, manipulation, mapper, tot, calibrator, constants
from sparkOEDOModules.detectorProcs.srppac.srppacMain import DecodeRawData

Calib_NAMES = ["sr91","sr92","src1","src2","sr11","sr12"]

def make_dqdx(
    spark: SparkSession,
    dataFrame: DataFrame,
    ppac: str,
    plane: str,
    max_hit: int = 8,
) -> DataFrame:

    """Create an SRPPAC calibration curve from charge-ranked hits.

    Uses the cumulative charge-ratio histogram for adjacent strips.
    Returns a Spark DataFrame with charge ratio ``x`` and correction ``y``.
    The curve includes the endpoints (0, 0) and (1, 1).
    The same columns are saved to ``prm/srppac/cal_{ppac}{plane}c0.csv``.
    """
    window_spec = Window.partitionBy(constants.ID_COLNAME).orderBy(
        F.desc("charge"), F.asc("id")
    )
    ranked = dataFrame.withColumn("rank", F.row_number().over(window_spec))
    df_hitid = ranked.groupBy(constants.ID_COLNAME).agg(
        *[
            F.max(F.when(F.col("rank") == rank, F.col(column))).alias(alias)
            for rank in range(1, 3)
            for column, alias in (("charge", f"c{rank - 1}"), ("id", f"id{rank - 1}"))
        ],
        F.max("rank").alias("rank"),
    ).filter(F.col("rank") <= max_hit)


    df_hitid = df_hitid.filter(
        (F.abs(F.col("id0") - F.col("id1")) == 1)
        & ((F.col("c0") + F.col("c1")) > 0)
    ).withColumn(
        "c0c1", (F.col("c0") - F.col("c1")) / (F.col("c0") + F.col("c1"))
    )

    # Aggregate in Spark so only the 400 bin counts are collected locally.
    bin_x = np.linspace(0.0, 0.4, 401)
    bin_count = len(bin_x) - 1
    histogram = (
        df_hitid.filter(F.col("c0c1").between(float(bin_x[0]), float(bin_x[-1])))
        .withColumn(
            "bin",
            F.least(
                F.floor(F.col("c0c1") / float(bin_x[1] - bin_x[0])).cast("int"),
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
        raise ValueError(f"No valid charge ratios in [0, 0.4] for {ppac}{plane}")

    tx = (bin_x[:-1] + bin_x[1:]) / 2.0
    histy_x = np.cumsum(hx_contents) / total
    tolerance = 1e-3
    begin_x = int(np.searchsorted(histy_x, tolerance))
    end_x = int(np.searchsorted(histy_x, 1.0 - tolerance))
    tx = tx[begin_x:end_x + 1]
    histy_x = histy_x[begin_x:end_x + 1]
    rows = [(float(x), float(y)) for x, y in zip(tx, histy_x)]
    if rows[0] != (0.0, 0.0):
        rows.insert(0, (0.0, 0.0))
    if rows[-1] != (1.0, 1.0):
        rows.append((1.0, 1.0))
    result = dataFrame.sparkSession.createDataFrame(
        rows, schema="x double, y double"
    )
    filename = Path(constants.PRMFILE_PATH) / "srppac" / f"dqdx_{ppac}{plane}.csv"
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
    parser.add_argument('--max-hit', type=int, default=8,
                        help='maximum hits per event (default: 8)')
    gpu.add_arguments(parser)
    args = parser.parse_args()
    if args.partitions is not None and args.partitions < 1:
        parser.error('--partitions must be positive')
    if args.max_hit < 2:
        parser.error('--max-hit must be at least 2')

    input_name = args.input.rstrip('/')
    if not input_name:
        parser.error('--input must not be empty')
    if input_name.endswith('.parquet') or '/' in input_name:
        input_path = input_name
    else:
        input_path = constants.DATA_PATH.rstrip('/') + '/' + input_name + '.parquet'
    if args.output is not None and input_path == args.output.rstrip('/'):
        parser.error('--output must differ from --input')

    builder = SparkSession.builder.appName('SRPPACCalibration')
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
        mapping_df = mapper.ReadMapCSV(spark, 'srppac.csv', Calib_NAMES)
        tref_mapping_df = tref.ReadCSV(spark)
        df = mapper.Map(exploded_df, mapping_df, [constants.ID_COLNAME,"cat","value","id","edge","dev","fp","det","geo"])
        tref_df = tref.Tref(exploded_df, tref_mapping_df)
        df = tref.SubtractTref(df,tref_df) # Tref subtraction
        df = manipulation.Validate(df,[-100000,100000])
        # Flip edge for cathode signals (trailingComesFirst=True)
        df = df.withColumn("edge", F.when(F.col("cat").endswith("a"), F.col("edge")).otherwise(1-F.col("edge")))
        df = tot.Tot(df)
        df = calibrator.ToFloat(df,"charge", 0, 0.09765627)
        df = calibrator.ToFloat(df,"timing", 0, 0.09765627).cache()
        curves = None
        curve_count = 0
        for ppac in Calib_NAMES:
            for plane in ('x', 'y'):
                plane_df = df.filter(F.col('cat') == ppac + plane)
                if plane_df.isEmpty():
                    print(f'Skipping {ppac}{plane}: no hits')
                    continue
                curve = make_dqdx(spark,
                    plane_df, ppac, plane,
                    max_hit=args.max_hit,
                )
                curve_count += 1
                print(f'Created calibration curve for {ppac}{plane}')
                if args.output is not None:
                    curve = (curve.withColumn('ppac', F.lit(ppac))
                             .withColumn('plane', F.lit(plane))
                             .select('ppac', 'plane', 'x', 'y'))
                    curves = curve if curves is None else curves.unionByName(curve)
        if curve_count == 0:
            raise ValueError('No SRPPAC x/y hits available for calibration')
        if args.output is not None:
            curves.write.parquet(args.output)
            print(f'Saved calibration curves to {args.output}')

    finally:
        if df is not None:
            df.unpersist()
        spark.stop()


if __name__ == '__main__':
    main()
