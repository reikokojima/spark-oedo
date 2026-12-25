"""MWDC reconstruction with event-level aggregation across all six planes.

Run from the repository root with the spark-oedo environment active::

    python -m sparkOEDOModules.detectorProcs.mwdc.mwdcMain_test --input /path/to/optics0105_segdata.parquet

Both V1190 segment Parquet and decoded segdata/hits Parquet are supported.
The default output suffix is _mwdc_test.parquet. In notebooks, call
ReleaseCache() after writing or collecting the Process() or Tracking() result.
"""

from pyspark import StorageLevel
from pyspark.sql.types import BinaryType
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window

from sparkOEDOModules.procModules import (
    calibrator, constants, manipulation, mapper, monotoneTableConverter, tot, track, tref,
)
from sparkOEDOModules.detectorProcs.mwdc import mwdcdt2dl, mwdcFindLR

DETECTOR_NAMES = ["dca1x", "dca1u", "dca1y", "dca2x", "dca2u", "dca2y"]
PLANE_NAMES = ["dca"]  # FE10

mapping_df = None
tref_mapping_df = None
prm_df = None
udf_dict = {}
_persisted: list[DataFrame] = []


def LoadCSVFiles(spark: SparkSession):
    global mapping_df, tref_mapping_df, udf_dict
    if mapping_df is None:
        # 全ファイルの読み込みに成功してから設定を反映する。
        new_mapping = mapper.ReadMapCSV(spark, 'mwdc.csv', DETECTOR_NAMES)
        new_tref = tref.ReadCSV(spark)
        new_udfs = {}
        for det in DETECTOR_NAMES:
            new_udfs[det] = monotoneTableConverter.getConverterUDF(
                spark, 'mwdc/dt2dl_' + det + '.csv'
            )
        mapping_df, tref_mapping_df, udf_dict = new_mapping, new_tref, new_udfs


def DecodeRawData(spark: SparkSession, rawDF: DataFrame) -> DataFrame:
    """Return flat hits for Process().
    V1190 segments (mod == 24) are decoded with the existing Scala UDF.
    Other module types are excluded before decoding. The segment metadata
    is retained; channel/measurement become ch/value for mapper and tref.
    Already decoded segdata is handled by the original ExplodeRawData().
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
        decoder = getattr(getattr(spark._jvm.decoders, "V1190Decoder$"), "MODULE$")
        decoder.registerUDF(spark._jsparkSession)
    except Exception as exc:
        raise RuntimeError(
            "Cannot register decoders.V1190Decoder. Ensure the Scala decoder JAR "
            "is available in Spark's startup configuration."
        ) from exc

    segments = rawDF.filter(F.col("mod") == 24)
    return segments.withColumn(
        "_mwdc_hit", F.explode(F.expr("decode_v1190_segdata(data)"))
    ).select(
        constants.ID_COLNAME, "dev", "fp", "det",
        F.col("_mwdc_hit.geo").alias("geo"),
        F.col("_mwdc_hit.channel").alias("ch"),
        F.col("_mwdc_hit.measurement").alias("value"),
        F.col("_mwdc_hit.edge").alias("edge"),
    )

def GetGeometryParams(spark: SparkSession) -> DataFrame:
    """Return one geometry row per MWDC.

    nwire, cellsize, angle and central_wire_id follow plane_config order:
    x, u, y. nwire contains integers; all other numeric arrays contain
    doubles. Cell sizes, offsets and geometry coordinates are in mm;
    wire angles are in degrees. Wire IDs and central_wire_id are zero-based.
    offset is the detector position correction [xoffset, yoffset].
    geometry is [xz, yz, z], where xz and yz are the X/Y plane Z
    offsets relative to the detector reference position z.
    """
    global prm_df
    detprm = [
        ["dca1", ["x", "u", "y"],
         [[24, 9.0, 0.0, 12.1], [24, 9.0, 30.0, 12.5], [16, 9.0, 90.0, 8.5]],
         [0.0, 0.0], [9.0, -9.0, -1268.97]],
        ["dca2", ["x", "u", "y"],
         [[24, 9.0, 0.0, 12.1], [24, 9.0, 30.0, 12.5], [16, 9.0, 90.0, 8.5]],
         [0.0, 0.0], [9.0, -9.0, 1268.32]],
    ]
    rows = []
    for name, plane_config, planes, offset, geometry in detprm:
        nwire, cellsize, angle, central_wire_id = zip(*planes)
        rows.append([
            name,
            plane_config,
            [int(value) for value in nwire],
            [float(value) for value in cellsize],
            [float(value) for value in angle],
            [float(value) for value in central_wire_id],
            [float(value) for value in offset],
            [float(value) for value in geometry],
        ])

    prm_df = spark.createDataFrame(
        rows,
        "name string, plane_config array<string>, nwire array<int>, "
        "cellsize array<double>, angle array<double>, "
        "central_wire_id array<double>, offset array<double>, "
        "geometry array<double>",
    )
    return prm_df


def ReleaseCache() -> None:
    """Process() の結果を使い終わったら、保存した中間データを解放する。"""
    while _persisted:
        _persisted.pop().unpersist(blocking=True)


def Process(rawDF: DataFrame, full: bool, require: str | None) -> DataFrame:
    """Return the same position, SSR and wire ID columns as mwdcMain.Process().

    As in the original, full and require are accepted for compatibility.
    Call ReleaseCache() after the last action on the result or its tracks.
    """
    if mapping_df is None:
        print("Call LoadCSVFiles() before calling Process()")
        return
    if prm_df is None:
        print("Call GetGeometryParams() before calling Process()")
        return

    event = constants.ID_COLNAME
    events = rawDF.select(event).distinct()
    references = tref.Tref(rawDF, tref_mapping_df)
    hits = mapper.Map(rawDF, mapping_df, [
        event, "cat", "value", "id", "edge", "dev", "fp", "det", "geo",
    ])

    # SHARAQ18の重複Tref対策。geo=1の最大時刻に最も近いgeo=0の時刻を残す。
    fe10 = (F.col("dev") == 11) & (F.col("fp") == 10) & (F.col("det") == 31)
    target = fe10 & (F.col("geo") == 0)
    reference = fe10 & (F.col("geo") == 1)
    reference_time = F.max(F.when(reference, F.col("value"))).over(Window.partitionBy(event))
    references = references.withColumn("_ref_value", reference_time)

    distance = F.abs(F.col("value") - F.col("_ref_value"))
    ref_window = Window.partitionBy(event, "dev", "fp", "det", "geo").orderBy(
        distance.asc_nulls_last(), F.col("value").asc(),
    )
    references = references.withColumn("_rank", F.row_number().over(ref_window))
    keep = (~target) | F.col("_ref_value").isNull() | (F.col("_rank") == 1)
    references = references.filter(keep).drop("_ref_value", "_rank")

    # ToTの両エッジで同じ参照時刻補正を使う。必要な列だけを保存する。
    hits = tref.SubtractTref(hits, references)
    hits = manipulation.Validate(hits, [-17000, -14000])
    hits = hits.select(event, "cat", "id", "value", "edge").persist(StorageLevel.MEMORY_AND_DISK)
    try:
        # 乱数を加える前に各面の最早ヒットを選ぶ。同時なら電荷の大きい順、ID順。
        pulses = tot.Tot(hits)
        hit_window = Window.partitionBy(event, "cat").orderBy(
            F.col("timing").asc_nulls_last(),
            F.col("charge").desc_nulls_last(),
            F.col("id").asc_nulls_last(),
        )
        pulses = pulses.withColumn("rank", F.row_number().over(hit_window))
        earliest = pulses.filter(F.col("rank") == 1)
        earliest = calibrator.ToFloat(earliest, "timing", 0, 0.09765627)

        # 各面には最大1ヒット。6面のワイヤーIDと時刻を一度に1イベント1行にする。
        signal_columns = []
        for plane in DETECTOR_NAMES:
            matches = F.col("cat") == plane
            wire = F.when(matches, F.col("id"))
            timing = F.when(matches, F.col("timing"))
            signal_columns.append(F.max(wire).alias(plane + "_id"))
            signal_columns.append(F.max(timing).alias(plane + "_timing"))
        signals = earliest.groupBy(event).agg(*signal_columns)

        # 面ごとの変換表を同じ行に適用し、ドリフト長とIDの再結合を省く。
        plane_columns = []
        for plane in DETECTOR_NAMES:
            timing = F.col(plane + "_timing")
            dl = mwdcdt2dl.drift_length_column(timing, udf_dict[plane], cellsize=9.0)
            plane_columns.append(F.col(plane + "_id"))
            plane_columns.append(F.when(timing.isNotNull(), dl).alias(plane + "_dl"))
        measurements = signals.select(event, *plane_columns)

        # ヒットのないイベントも残す。FindTrackは入力のワイヤーIDも保持する。
        data = events.join(measurements, event, "left")
        fitted = mwdcFindLR.FindTrack(data, prm_df, ssr_max=float("inf"))
        positions = [name for name in fitted.columns if name.endswith(("GetX", "GetY", "SSR"))]
        wire_ids = [plane + "_id" for plane in DETECTOR_NAMES if plane.endswith(("x", "y"))]

        # Trackingと最終出力の両方で使うため、左右8通りのフィット結果を保存する。
        result = fitted.select(event, *positions, *wire_ids).persist(StorageLevel.MEMORY_AND_DISK)
    except Exception:
        hits.unpersist(blocking=True)
        raise

    _persisted.extend([hits, result])
    return result


def _detectors_by_plane(columns: list[str]) -> dict[str, set[str]]:
    """位置の列名から各焦点面の検出器名を取り出す。例として dca1GetX は dca の dca1。"""
    detectors = {}
    for plane in PLANE_NAMES:
        plane_columns = [name for name in columns if name.startswith(plane)]
        x_names = {name.removesuffix("GetX") for name in plane_columns if name.endswith("GetX")}
        y_names = {name.removesuffix("GetY") for name in plane_columns if name.endswith("GetY")}

        if not x_names and not y_names:
            continue
        if x_names != y_names:
            raise ValueError(f"Plane {plane!r} must have matching GetX/GetY detector columns")
        if len(x_names) not in (2, 4):
            raise ValueError(f"Plane {plane!r} requires 2 or 4 GetX columns; found {len(x_names)}")

        detectors[plane] = x_names

    return detectors


def Tracking(final_df: DataFrame, prm_df: DataFrame) -> DataFrame:
    """各焦点面の z=0 での位置 (x0, y0) [mm] と角度 (a0, b0) [mrad] をイベントごとに求める。

    2台の面では両点から外挿し、4台の面ではX・Yそれぞれ2点以上で直線をフィットする。
    必要な点数に満たない場合は、その面の4列を null にしてイベントを残す。
    """
    if prm_df is None:
        raise ValueError("Call GetGeometryParams() or pass prm_df before Tracking()")

    input_columns = final_df.columns
    detectors_by_plane = _detectors_by_plane(input_columns)
    if not detectors_by_plane:
        return final_df

    event = constants.ID_COLNAME
    if event not in input_columns:
        raise ValueError(f"Input is missing event ID column: {event}")

    # 1. 全焦点面の幾何パラメータを一度だけ読み込む。
    detector_names = set().union(*detectors_by_plane.values())
    geometry = (
        prm_df.filter(F.col("name").isin(sorted(detector_names)))
        .select("name", "geometry")
        .collect()
    )

    # 2. 焦点面ごとに、検出器の台数に応じて飛跡の計算式を組み立てる。
    intermediate_columns = {}
    track_columns = []
    for plane, detectors in detectors_by_plane.items():
        parameters = [row for row in geometry if row.name in detectors]

        if len(detectors) == 2:
            valid, track_values = track.track_2point_columns(parameters, position_prefix="Get")
        else:
            # 4点フィットでは、切片と傾きに共通の和を一時列にして再利用する。
            sums = track.track_4point_sums(parameters, position_prefix="Get")
            sum_columns = {}
            for key, expression in sums.items():
                column_name = f"__mwdc_{plane}_{key}"
                while column_name in input_columns:
                    column_name += "_"
                intermediate_columns[column_name] = expression
                sum_columns[key] = F.col(column_name)

            valid, track_values = track.track_4point_columns(sum_columns)

        # dca1 または dca2 の位置が欠損した場合もイベント自体は残す。
        accepted = F.col(event).isNotNull() & valid
        for name, value in track_values.items():
            track_columns.append(F.when(accepted, value).alias(plane + name))

    # 3. 1イベント1行のまま、位置・SSR・ワイヤーIDに飛跡を追加する。
    if intermediate_columns:
        final_df = final_df.withColumns(intermediate_columns)

    data_columns = [name for name in input_columns if name != event]
    return final_df.select(event, *data_columns, *track_columns)


def main():
    import argparse
    from sparkOEDOModules.procModules import gpu

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True,
                        help='input Parquet path, or a file stem under constants.DATA_PATH')
    parser.add_argument('--output', help='output Parquet path (default: input stem + _mwdc_test.parquet)')
    parser.add_argument('--partitions', help='number of partitions', nargs='?', const=1, type=int)
    parser.add_argument('--full', help='accepted for compatibility; MWDC output is fixed', action='store_true')
    parser.add_argument('--require', help='accepted for compatibility; no detector filter is applied')
    parser.add_argument('--limit', help='limit input rows before decoding', type=int)
    gpu.add_arguments(parser)
    args = parser.parse_args()
    if args.partitions is not None and args.partitions < 1:
        parser.error('--partitions must be positive')

    if args.input.rstrip('/').endswith('.parquet'):
        input_path = args.input.rstrip('/')
    else:
        input_path = constants.DATA_PATH.rstrip('/') + '/' + args.input + '.parquet'
    output_path = args.output or input_path[:-len('.parquet')] + '_mwdc_test.parquet'
    if input_path.rstrip('/') == output_path.rstrip('/'):
        parser.error('--output must differ from --input')

    builder = SparkSession.builder.appName('MWDCDecodeTest')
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

        LoadCSVFiles(spark)
        exploded_df = DecodeRawData(spark, raw_df)
        GetGeometryParams(spark)
        detector_df = Process(exploded_df, args.full, args.require)
        result_df = Tracking(detector_df, prm_df)
        result_df.write.mode("overwrite").parquet(output_path)
    finally:
        try:
            ReleaseCache()
        finally:
            spark.stop()


if __name__ == '__main__':
    main()
