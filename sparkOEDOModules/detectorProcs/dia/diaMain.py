"""Diamond processor with V1290 decoding and grouped hit arrays.

Input: RIDF segment Parquet (event_number, dev, fp, det, mod, binary data),
or decoded segdata/hits Parquet. Convert raw RIDF or block_data first.

Run from the repository root with the spark-oedo environment active::

    python -m sparkOEDOModules.detectorProcs.dia.diaMain_test \
        --input optics0034_segdata --full

Configure the Scala decoder JAR in the environment before starting Spark.
In notebooks, call ReleaseCache() after the final action on the result.
The default output suffix is _dia_test.parquet.
"""


from pyspark import StorageLevel
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import BinaryType
from sparkOEDOModules.procModules import tref, manipulation, mapper, tot, calibrator, constants
from sparkOEDOModules.detectorProcs.dia import twoSidedPlastic

DETECTOR_NAMES = ["dia3"]
#DETECTOR_NAMES = ["dia3","dias2"]

mapping_df = None
tref_mapping_df = None
_persisted: list[DataFrame] = []


def LoadCSVFiles(spark: SparkSession):
    """
    Load CSV Files to DataFrames. This function should be called once before calling Process()

    Parameters
    ----------
    spark: SparkSession
    """
    global mapping_df, tref_mapping_df
    if mapping_df is None:
        new_mapping = mapper.ReadMapCSV(spark, "dia3pad.csv", DETECTOR_NAMES)
        new_tref = tref.ReadCSV(spark)
        mapping_df, tref_mapping_df = new_mapping, new_tref


def DecodeRawData(spark: SparkSession, rawDF: DataFrame) -> DataFrame:
    """Decode V1290 segments (mod == 25) into flat hits for Process().

    Other module types are excluded before decoding. Already decoded
    segdata/hits input is handled by mapper.ExplodeRawData().
    """
    if constants.ID_COLNAME not in rawDF.columns:
        raise ValueError(f"Input is missing event ID column: {constants.ID_COLNAME}")
    if "segdata" in rawDF.columns:
        return mapper.ExplodeRawData(rawDF)

    required = {"dev", "fp", "det", "mod", "data"}
    missing = required - set(rawDF.columns)
    if missing:
        raise ValueError(
            f"Input is missing segment columns: {sorted(missing)}. "
            "Provide RIDF segment Parquet or decoded segdata/hits Parquet."
        )
    if not isinstance(rawDF.schema["data"].dataType, BinaryType):
        raise ValueError("The segment data column must have BinaryType.")

    try:
        decoder = getattr(getattr(spark._jvm.decoders, "V1290Decoder$"), "MODULE$")
        decoder.registerUDF(spark._jsparkSession)
    except Exception as exc:
        raise RuntimeError(
            "Cannot register decoders.V1290Decoder. Ensure the Scala decoder JAR "
            "is available in Spark's startup configuration."
        ) from exc

    segments = rawDF.filter((F.col("mod") == 25))
    return segments.withColumn(
        "_dia_hit", F.explode(F.expr("decode_v1290_segdata(data)"))
    ).select(
        constants.ID_COLNAME, "dev", "fp", "det",
        F.col("_dia_hit.geo").alias("geo"),
        F.col("_dia_hit.channel").alias("ch"),
        F.col("_dia_hit.measurement").alias("value"),
        F.col("_dia_hit.edge").alias("edge"),
    )


def ReleaseCache() -> None:
    """Process() の結果を使い終わったら、保存した中間データを解放する。"""
    while _persisted:
        _persisted.pop().unpersist(blocking=True)


def _pad_channels(mapping):
    """1パッド・1参照の場合だけ、イベントを直接集約できる。"""
    if len(DETECTOR_NAMES) != 1 or len(mapping) != 1:
        return None
    pad = mapping[0]
    if pad.cat != DETECTOR_NAMES[0] + "pad" or pad.id is None:
        return None

    keys = ("dev", "fp", "det", "geo")
    refs = tref_mapping_df
    for key in keys:
        refs = refs.filter(F.col(key).cast("int") == pad[key])
    channels = refs.select(F.col("ch").cast("int").alias("ch")).take(2)
    if len(channels) == 1:
        return pad, channels[0].ch
    return None


def _pad_pulses(raw: DataFrame, pad, ref_channel: int) -> DataFrame:
    """パッド1チャンネルの場合は、参照時刻と両エッジを同じ走査で集める。"""
    event = constants.ID_COLNAME
    module = (
        F.col(event).isNotNull()
        & (F.col("dev") == pad.dev) & (F.col("fp") == pad.fp)
        & (F.col("det") == pad.det) & (F.col("geo") == pad.geo)
    )

    def samples(channel, edge):
        matches = module & (F.col("ch") == channel) & (F.col("edge") == edge)
        return F.collect_list(F.when(matches, F.col("value")))

    events = raw.groupBy(event).agg(
        samples(ref_channel, 0).alias("refs"),
        samples(pad.ch, 0).alias("leading"),
        samples(pad.ch, 1).alias("trailing"),
    )

    def corrected(edge):
        # 通常版の参照時刻との結合に合わせて、全ての組み合わせを補正する。
        times = F.flatten(F.transform(
            "refs", lambda ref: F.transform(edge, lambda value: value - ref)
        ))
        return F.filter(times, lambda t: (t > -200000) & (t < 200000))

    # 同一時刻の立ち上がりをまとめ、信号のないイベントも残す。
    leading = F.array_distinct(corrected("leading"))
    pulses = events.select(
        event, F.explode_outer(leading).alias("timing"), corrected("trailing").alias("ends")
    )

    # tot.Tot と同じく、直後の立ち下がりを選択する。立ち下がりが全く
    # なければ時刻だけ残し、立ち下がりが全て前にある場合はヒットを無効にする。
    timing = F.col("timing")
    next_end = F.array_min(F.filter("ends", lambda end: end > timing))
    valid = (F.size("ends") == 0) | next_end.isNotNull()
    return pulses.select(
        event, F.lit(pad.cat).alias("cat"), F.lit(pad.id).alias("id"),
        F.when(valid, timing).alias("timing"), (next_end - timing).alias("charge"),
    )


def _strip_detectors(categories: set[str]) -> list[str]:
    """左右両方のストリップがある検出器を設定順に返す。"""
    return [
        det for det in DETECTOR_NAMES
        if det + "stripL" in categories and det + "stripR" in categories
    ]


def _aggregate_signals(
    hits: DataFrame, strips: list[str], full: bool, required: str | None,
) -> DataFrame:
    """パッドと左右のヒット配列を全検出器について一度に集約する。"""
    event = constants.ID_COLNAME
    hit = F.struct("id", "timing", "charge")
    aggregates = []
    output = [F.col(event)]
    for det in DETECTOR_NAMES:
        signals = ("pad", "stripL", "stripR") if full and det in strips else ("pad",)
        for signal in signals:
            category = det + signal
            matches = (F.col("cat") == category) & F.col("timing").isNotNull()

            # 分割によって配列順が変わらないよう、ヒット単位でID・時刻順に整列する。
            selected = F.when(matches, hit)
            aggregates.append(F.sort_array(F.collect_list(selected)).alias(category))

            # 信号なしは null、立ち上がりだけなら charge は空配列。
            values = F.col(category)
            metrics = ("timing", "charge") if signal == "pad" else ("id", "timing", "charge")
            for metric in metrics:
                items = F.array_compact(values[metric])
                if det != required:
                    items = F.when(F.size(values) > 0, items)
                output.append(items.alias(f"{category}_{metric}"))

    grouped = hits.groupBy(event).agg(*aggregates)
    if required is not None:
        grouped = grouped.filter(F.size(F.col(required + "pad")) > 0)
    return grouped.select(*output)


def Process(rawDF: DataFrame, full: bool, require: str | None) -> DataFrame:
    """Build pad arrays and optional strip coincidences, as in diaMain.Process().

    Short output with require needs a pad and, if both strip sides are present
    in the run, a matched strip. Full output preserves every event.
    """
    if mapping_df is None:
        raise ValueError("Call LoadCSVFiles() before calling Process()")

    event = constants.ID_COLNAME
    if not DETECTOR_NAMES:
        return rawDF.select(event).distinct()
    required = require if not full and require in DETECTOR_NAMES else None

    # mapper.Map と同じ整数型にそろえる。取得するのは小さなマップだけ。
    channel_columns = ("id", "dev", "fp", "det", "geo", "ch")
    mapping = mapping_df.select("cat", *[F.col(c).cast("int").alias(c) for c in channel_columns]).collect()
    pad_channels = _pad_channels(mapping)

    cached = []
    try:
        if pad_channels is not None:
            pulses = _pad_pulses(rawDF, *pad_channels)
        else:
            reference = tref.Tref(rawDF, tref_mapping_df)
            hits = mapper.Map(rawDF, mapping_df, [
                event, "cat", "value", "id", "edge", "dev", "fp", "det", "geo",
            ])
            hits = tref.SubtractTref(hits, reference)
            hits = manipulation.Validate(hits, [-200000, 200000])

            # ToTの立ち上がり・立ち下がりで同じ参照時刻補正を再利用する。
            hits = hits.select(event, "cat", "id", "value", "edge").persist(StorageLevel.MEMORY_AND_DISK)
            cached.append(hits)
            pulses = tot.Tot(hits)

        pulses = calibrator.ToFloat(pulses, "charge", 0, 0.0244140625)
        pulses = calibrator.ToFloat(pulses, "timing", 0, 0.0244140625)

        strips = []
        if _strip_detectors({row.cat for row in mapping}):
            # 通常版と同じく、実際に両側にヒットがある検出器だけを出力する。
            pulses = pulses.persist(StorageLevel.MEMORY_AND_DISK)
            cached.append(pulses)
            active = pulses.select("cat").distinct().collect()
            strips = _strip_detectors({row.cat for row in active})

        signals = _aggregate_signals(pulses, strips, full, required)
        if pad_channels is not None:
            # explode_outer で全イベントを保持したので、イベント表への再結合は不要。
            return signals

        events = rawDF.select(event).distinct()
        result = events.join(signals, event, "inner" if required is not None else "left")

        # 左右の対応付けはイベントとストリップIDの組ごとに行う。
        output = [event]
        for det in DETECTOR_NAMES:
            output.extend([det + "pad_timing", det + "pad_charge"])
            if det not in strips:
                continue

            prefix = det + "strip"
            left = pulses.filter(F.col("cat") == prefix + "L")
            right = pulses.filter(F.col("cat") == prefix + "R")
            pairs = twoSidedPlastic.twoSidedPlastic(left, right, prefix, (-100, 100))
            if full:
                for side in ("L", "R"):
                    output.extend(f"{prefix}{side}_{metric}" for metric in ("id", "timing", "charge"))
            else:
                pairs = pairs.select(event, prefix + "_id", prefix + "_tdiff",
                                     prefix + "_tavg", prefix + "_qsqsum")
            result = result.join(pairs, event, "inner" if det == required else "left")
            output.extend(name for name in pairs.columns if name != event)
        result = result.select(*output)
    except Exception:
        for frame in reversed(cached):
            frame.unpersist(blocking=True)
        raise

    _persisted.extend(cached)
    return result


def main():
    from sparkOEDOModules.procModules import gpu
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True,
                        help='input Parquet path, or a file stem under constants.DATA_PATH')
    parser.add_argument('--output', help='output Parquet path (default: input stem + _dia_test.parquet)')
    parser.add_argument('--partitions', help='number of partitions', nargs='?', const=1, type=int)
    parser.add_argument('--full', help='output full time charge data', action='store_true')
    parser.add_argument('--require', help='required detector name. Rows without this detector will be deleted in reduced output')
    parser.add_argument('--limit', help='limit input rows before decoding', type=int)
    gpu.add_arguments(parser)
    args = parser.parse_args()
    if args.partitions is not None and args.partitions < 1:
        parser.error('--partitions must be positive')

    if args.input.rstrip('/').endswith('.parquet'):
        input_path = args.input.rstrip('/')
    else:
        input_path = constants.DATA_PATH.rstrip('/') + '/' + args.input + '.parquet'
    output_path = args.output or input_path[:-len('.parquet')] + '_dia_test.parquet'
    if input_path.rstrip('/') == output_path.rstrip('/'):
        parser.error('--output must differ from --input')

    builder = SparkSession.builder.appName('DIADecodeTest')
    if constants.SERVER_TYPE != 'aws':
        builder = (builder.master(constants.MASTER)
                   .config('spark.driver.memory', '20g')
                   .config('spark.executor.memory', '20g'))
    try:
        builder = gpu.configure(builder, args)
    except ValueError as exc:
        parser.error(str(exc))

    spark = builder.getOrCreate()
    try:
        raw_df = spark.read.parquet(input_path)
        if args.limit is not None:
            raw_df = raw_df.limit(args.limit)
        if args.partitions is not None:
            raw_df = raw_df.repartition(args.partitions)
        exploded_df = DecodeRawData(spark, raw_df)
        LoadCSVFiles(spark)
        detector_df = Process(exploded_df, args.full, args.require)
        detector_df.write.mode('overwrite').parquet(output_path)
    finally:
        try:
            ReleaseCache()
        finally:
            spark.stop()


if __name__ == '__main__':
    main()
