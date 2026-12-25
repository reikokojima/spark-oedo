"""Generate SRPPAC charge-ratio calibration curves.

Input: RIDF segment Parquet (event_number, dev, fp, det, mod, binary data),
or the decoded segdata/hits format accepted by srppacMain.py.
Raw RIDF files and block_data Parquet must first be converted to segments.

Run from the repository root with the spark-oedo environment active::

    python -m sparkOEDOModules.detectorProcs.srppac.srppacCalib \
        --input /path/to/run_segdata.parquet

In a notebook, use df = calibrate(raw_df) to get one peak hit per event and
category. Release the cached result with df.unpersist() when finished.

CSV curves are saved under constants.PRMFILE_PATH/srppac.
Use --output to also save all curves as a Parquet dataset with detector and plane.
Configure the Scala decoder JAR in the environment before starting Spark.
"""
from pathlib import Path

import numpy as np
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from sparkOEDOModules.procModules import tref, manipulation, mapper, calibrator, constants
from sparkOEDOModules.detectorProcs.srppac.srppacMain import DecodeRawData

Calib_NAMES = ["sr91", "sr92", "src1", "src2", "sr11", "sr12"]
PLANES = [name + axis for name in Calib_NAMES for axis in ("x", "y")]
BIN_EDGES = np.linspace(0.0, 0.4, 401)


def _pulses(hits: DataFrame) -> DataFrame:
    """Pair each distinct leading edge with the next trailing edge on its strip."""
    event = constants.ID_COLNAME
    # カソードの極性はアノードと逆。後段の電荷順位も同じ分割を使う。
    leading_edge = F.when(F.col("cat").endswith("a"), 0).otherwise(1)
    edges = hits.filter(F.col("edge").isin(0, 1)).select(
        event, "cat", "id", "value", (F.col("edge") == leading_edge).alias("leading"),
    ).repartition(event, "cat")

    # 時刻の降順で、それまでの立下りの最小値が直後の立下りとなる。
    # 同時刻は立上りを先に処理し、時間差ゼロのペアと重複した立上りを除く。
    strip = Window.partitionBy(event, "cat", "id").orderBy(F.desc("value"), F.desc("leading"))
    trailing = F.when(~F.col("leading") & F.col("id").isNotNull(), F.col("value"))
    ordered = edges.select(
        "*",
        F.lag("value").over(strip).alias("previous"),
        F.min(trailing).over(strip.rowsBetween(Window.unboundedPreceding, 0)).alias("next_edge"),
        F.max(trailing).over(
            strip.rowsBetween(Window.unboundedPreceding, Window.unboundedFollowing)
        ).alias("last_edge"),
    )
    # tot.Totと同様、立下り自体がなければcharge=nullとして残す。
    valid = (
        F.col("leading")
        & (F.col("previous").isNull() | (F.col("previous") != F.col("value")))
        & (F.col("next_edge").isNotNull() | F.col("last_edge").isNull())
    )
    return ordered.filter(valid).select(
        event, "cat", "id", F.col("value").alias("timing"),
        (F.col("next_edge") - F.col("value")).alias("charge"),
    )


def _peak_hits(hits: DataFrame, max_hit: int) -> DataFrame:
    """Keep the highest-charge hit and compute one charge ratio per event/category."""
    event = constants.ID_COLNAME
    ranked = Window.partitionBy(event, "cat").orderBy(
        F.col("charge").desc_nulls_last(), F.col("id").asc(), F.col("timing").asc(),
    )
    # 電荷欠損も含め、先頭からmax_hit+1件目があれば比の計算対象外。
    peaks = hits.select(
        "*",
        F.row_number().over(ranked).alias("rank"),
        F.lead("id").over(ranked).alias("id1"),
        F.lead("charge").over(ranked).alias("c1"),
        F.lead(F.lit(True), max_hit, False).over(ranked).alias("too_many"),
    ).filter(F.col("rank") == 1)
    c0, c1 = F.col("charge"), F.col("c1")
    valid = (
        ~F.col("cat").endswith("a")
        & ~F.col("too_many")
        & (F.abs(F.col("id") - F.col("id1")) == 1)
        & (c0 + c1 > 0)
    )
    ratio = F.when(valid, (c0 - c1) / (c0 + c1))
    return peaks.select(event, "cat", "timing", "charge", ratio.alias("c0c1"))


def _ratio_histograms(peaks: DataFrame) -> dict[str, np.ndarray]:
    """Aggregate all planes in one Spark action, including the upper endpoint."""
    ratio = F.col("c0c1")
    n_bins = len(BIN_EDGES) - 1
    index = F.floor(ratio / float(BIN_EDGES[1])).cast("int")
    # nullビンで「ヒットはあるが有効な比がない面」を空の面と区別する。
    bin_number = F.when(
        ratio.between(0.0, float(BIN_EDGES[-1])), F.least(index, F.lit(n_bins - 1))
    )
    counts = peaks.select("cat", bin_number.alias("bin")).groupBy("cat", "bin").count()
    histograms = {}
    for row in counts.collect():
        if row.cat not in histograms:
            histograms[row.cat] = np.zeros(n_bins, dtype=np.float64)
        if row.bin is not None:
            histograms[row.cat][row.bin] = row["count"]
    return histograms


def _write_curve(ppac: str, plane: str, hx_contents: np.ndarray) -> list[tuple[float, float]]:
    """Save one cumulative charge-ratio curve and return the unrounded points."""
    bin_x = BIN_EDGES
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
    filename = Path(constants.PRMFILE_PATH) / "srppac" / f"dqdx_{ppac}{plane}.csv"
    filename.parent.mkdir(parents=True, exist_ok=True)
    with filename.open("w") as outfile:
        outfile.write("x,y\n")
        for x, y in rows:
            outfile.write(f"{x:.5f},{y:.8f}\n")

    return rows


def make_dqdx(
    spark: SparkSession,
    dataFrame: DataFrame,
    ppac: str,
    plane: str,
    max_hit: int = 8,
) -> DataFrame:
    """Write a single plane's calibration CSV from hits and return its x, y points."""
    name = ppac + plane
    hits = dataFrame.withColumn("cat", F.lit(name))
    if "timing" not in hits.columns:
        hits = hits.withColumn("timing", F.lit(None).cast("double"))
    histograms = _ratio_histograms(_peak_hits(hits, max_hit))
    rows = _write_curve(ppac, plane, histograms.get(name, np.zeros(len(BIN_EDGES) - 1)))
    return spark.createDataFrame(rows, schema="x double, y double")


def main(argv: list[str] | DataFrame, *, cache_timings: bool = True) -> DataFrame:
    """Run from main(raw_df) or main(["--input", path]) and return peak hits."""
    if isinstance(argv, DataFrame):
        return calibrate(argv, cache_timings=cache_timings)

    import argparse
    from sparkOEDOModules.procModules import gpu

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True,
                        help='input Parquet path, or a file stem under constants.DATA_PATH')
    parser.add_argument('--output', help='optional Parquet output for all calibration curves')
    parser.add_argument('--partitions', help='number of partitions', nargs='?', const=1, type=int)
    parser.add_argument('--limit', help='limit input rows before decoding', type=int)
    parser.add_argument('--max-hit', type=int, default=8,
                        help='maximum hits per event (default: 8)')
    gpu.add_arguments(parser)
    args = parser.parse_args(argv)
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
    existing_session = SparkSession.getActiveSession()
    spark = builder.getOrCreate()
    try:
        raw_df = spark.read.parquet(input_path)
        if args.limit is not None:
            raw_df = raw_df.limit(args.limit)
        return calibrate(
            raw_df, max_hit=args.max_hit, cache_timings=cache_timings,
            partitions=args.partitions, output=args.output,
        )
    except BaseException:
        if existing_session is None:
            spark.stop()
        raise


def calibrate(
    raw_df: DataFrame,
    *,
    max_hit: int = 8,
    cache_timings: bool = True,
    partitions: int | None = None,
    output: str | None = None,
) -> DataFrame:
    """Write X/Y curves and return event ID, cat, timing, charge and c0c1.

    Each event/category keeps its largest charge and corresponding timing (ns).
    Charge is ToT in ns. Anodes and invalid cathode pairs have a null ratio.
    Call df.unpersist() after using the cached result.
    """
    if max_hit < 2:
        raise ValueError("max_hit must be at least 2")
    if partitions is not None and partitions < 1:
        raise ValueError("partitions must be positive")
    spark = raw_df.sparkSession
    mapping = mapper.ReadMapCSV(spark, "srppac.csv", Calib_NAMES).filter(
        F.col("cat").isin(PLANES + [name + "a" for name in Calib_NAMES])
    )
    # 対象セグメントを先に絞り、他の検出器のデコードと再分配を省く。
    keys = ["dev", "fp", "det"]
    segments = mapping.select(*(F.col(k).cast("int").alias(k) for k in keys))
    if "segdata" not in raw_df.columns and set(keys).issubset(raw_df.columns):
        raw_df = raw_df.join(F.broadcast(segments), keys, "left_semi")
    if partitions is not None:
        raw_df = raw_df.repartition(partitions)
    decoded = DecodeRawData(spark, raw_df)
    if "segdata" in raw_df.columns:
        decoded = decoded.join(F.broadcast(segments), keys, "left_semi")

    hits = mapper.Map(decoded, mapping, [
        constants.ID_COLNAME, "cat", "value", "id", "edge", "dev", "fp", "det", "geo",
    ])
    references = tref.Tref(decoded, tref.ReadCSV(spark))
    hits = tref.SubtractTref(hits, references)
    hits = manipulation.Validate(hits, [-100000, 100000])
    pulses = _pulses(hits)
    pulses = calibrator.ToFloat(pulses, "charge", 0, 0.09765627)
    pulses = calibrator.ToFloat(pulses, "timing", 0, 0.09765627)
    peaks = _peak_hits(pulses, max_hit)
    if cache_timings:
        peaks = peaks.cache()
    try:
        histograms = _ratio_histograms(peaks.filter(F.col("cat").isin(PLANES)))
        if not histograms:
            raise ValueError("No SRPPAC x/y hits available for calibration")

        curves = []
        for name in PLANES:
            if name not in histograms:
                print(f"Skipping {name}: no hits")
                continue
            ppac, plane = name[:-1], name[-1]
            rows = _write_curve(ppac, plane, histograms[name])
            print(f"Created calibration curve for {name}")
            if output is not None:
                curves.extend((ppac, plane, x, y) for x, y in rows)
        if output is not None:
            result = spark.createDataFrame(curves, "ppac string, plane string, x double, y double")
            result.coalesce(1).write.parquet(output)
            print(f"Saved calibration curves to {output}")
        return peaks
    except BaseException:
        if cache_timings:
            peaks.unpersist()
        raise


if __name__ == '__main__':
    import sys

    peaks = main(sys.argv[1:], cache_timings=False)
    peaks.sparkSession.stop()
