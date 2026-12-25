"""DLPPAC processor using conditional aggregation and persisted calibrated hits.

Input: RIDF segment Parquet (event_number, dev, fp, det, mod, binary data),
or the decoded segdata/hits format accepted by dlppacMain.py.
Raw RIDF files and block_data Parquet must first be converted to segments.

Run from the repository root with the spark-oedo environment active::

    python -m sparkOEDOModules.detectorProcs.dlppac.dlppacMain \
        --input /path/to/run_segdata(.parquet) --full

Configure the Scala decoder JAR in the environment before starting Spark.
The default output suffix is _dlppac_test.parquet for comparison with the original.

When importing this module, call ReleaseCache() after all actions on Process()
results (including Tracking() and writes) have finished. Process() is lazy; its
calibrated hits stay persisted until ReleaseCache() or SparkSession.stop().
"""


from pyspark import StorageLevel
from pyspark.sql.types import BinaryType
from pyspark.sql import Column, DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from sparkOEDOModules.detectorProcs.dlppac import dlppacPos
from sparkOEDOModules.procModules import tref, manipulation, mapper, tot, calibrator, constants, track

# ReadMapCSV matches category prefixes, including all signals of each PPAC.
#DETECTOR_NAMES = ["f31A", "f31B", "f32A", "f32B","f41","f51A", "f51B", "f52A", "f52B","f61","fe81"]
#DETECTOR_NAMES = ["f61","fe71","fe72","fe81"]
DETECTOR_NAMES = ["f31A", "f31B", "f32A", "f32B","f41","f51A", "f51B", "f52A", "f52B"]
PLANE_NAMES=["f3","f5"]

mapping_df = None
tref_mapping_df = None
prm_df = None
_persisted_hits: list[DataFrame] = []

def LoadCSVFiles(spark: SparkSession):
    """
    Load CSV Files to DataFrames. This function should be called once before calling Process()

    Parameters
    ----------
    spark: SparkSession
    """
    global mapping_df, tref_mapping_df
    if mapping_df is None:
        # 全ファイルの読み込みに成功してから設定を反映する。
        new_mapping = mapper.ReadMapCSV(spark, 'dlppac.csv', DETECTOR_NAMES)
        new_tref = tref.ReadCSV(spark)
        mapping_df, tref_mapping_df = new_mapping, new_tref



def DecodeRawData(spark: SparkSession, rawDF: DataFrame) -> DataFrame:
    """Return flat hits in the format used by Process().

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
        "_dlppac_hit", F.explode(F.expr("decode_v1190_segdata(data)"))
    ).select(
        constants.ID_COLNAME, "dev", "fp", "det",
        F.col("_dlppac_hit.geo").alias("geo"),
        F.col("_dlppac_hit.channel").alias("ch"),
        F.col("_dlppac_hit.measurement").alias("value"),
        F.col("_dlppac_hit.edge").alias("edge"),
    )

def GetGeometryParams(spark: SparkSession) -> DataFrame:
    """
    Get geometry and calibration parameters for a given detector

    Parameters
    ----------
    spark: SparkSession

    Returns
    -------
    DataFrame containing geometry and calibration parameters.
    Numeric arrays are converted to double, including integer input values.
    "name" should start with "PLANE_NAMES".
    """
    global prm_df
    columns=["name","ns2mm","delay_offset","line_offset","xy_offset","exchange","reflectx","geometry"]

    detprm = [
        #prm/dlppac/dlppac.prm.sakura01.yaml
        ["f31A",[1.218,-1.248],[0.6,-1.04],[0.0,0.0],[1.05,0.0], 0, 1,[-4.3, 4.3,-14.4]],
        ["f31B",[1.244,-1.221],[0.55,-0.59],[0.0,0.0],[0.57,0.0], 0, 1,[4.3,-4.3, 14.4]],
        ["f32A",[1.226,-1.234],[1.4,-0.53],[0.0,0.0], [1.98,0.0], 0, 1,[-4.3,4.3, 875.6]],
        ["f32B",[1.225,-1.224],[1.04,-0.93],[0.0,0.0],[1.76,0.0], 0, 1,[4.3,-4.3, 904.4]],
        ["f41", [1.242,1.223], [0.95,0.17],[0.0,0.0], [-3.12,0.0],0, 0,[-4.3,4.3, 100.8]],
        ["f51A",[1.228,-1.23], [0.95,-0.35],[0.0,0.0],[0.0,0.0],  0, 1,[-4.3, 4.3,-414.4]],
        ["f51B",[1.231,-1.243],[1.18,-0.41],[0.0,0.0],[0.0,0.0],  0, 1,[4.3,-4.3,-385.6]],
        ["f52A",[1.214,-1.221],[1.37,-0.58],[0.0,0.0],[-0.15,0.0],0, 1,[-4.3, 4.3, 235.6]],
        ["f52B",[1.22,-1.23],  [1.52,-0.33],[0.0,0.0],[0.0,0.0],  0, 1,[4.3,-4.3, 264.4]],
        ["f61", [1.22,-1.219],[0.92,-0.62], [0.0,0.0],[-0.63,0.0],0, 0,[0.0,0.0,85.6]],
        ["fe71",[1.24,1.242], [0.92,1.58],[-9.119,2.9301],[0.0,0.0],0, 0,[-4.3,4.3,182.8]],
        ["fe72",[1.257,1.257],[0.05,0.04],[4.02,0.661],[0.87,0.0],  0, 0,[-4.3,4.3,502.8]],
        ["fe81",[1.226,1.221],[0.75,0.63],[0.21,2.17], [0.0,0.0],   0, 0,[-4.3,4.3,-880.85]]
        ]

    detprm = [
        [[float(value) for value in values] if isinstance(values, (list, tuple)) else values
         for values in row]
        for row in detprm
    ]
    prm_df = spark.createDataFrame(detprm, columns)
    return prm_df

def ReleaseCache() -> None:
    """Release hits saved by Process(); call after the final action, not before."""
    while _persisted_hits:
        _persisted_hits.pop().unpersist(blocking=True)


def _aggregate_signals(hits: DataFrame, full: bool) -> DataFrame:
    """各信号の値を f31Ax1_timing などの列に展開し、1イベント1行にまとめる。"""
    columns = []
    for ppac in DETECTOR_NAMES:
        for signal in ("a", "x1", "x2", "y1", "y2"):
            category = ppac + signal
            matches = F.col("cat") == category

            # 最早ヒットを選択済みなので、各列で max の対象になる値は最大1個。
            timing = F.when(matches, F.col("timing"))
            columns.append(F.max(timing).alias(category + "_timing"))

            # 短縮出力で必要な電荷はアノード分のみ。
            if full or signal == "a":
                charge = F.when(matches, F.col("charge"))
                columns.append(F.max(charge).alias(category + "_charge"))

    return hits.groupBy(constants.ID_COLNAME).agg(*columns)


def _full_output_columns(
    ppac: str, x: dlppacPos.AxisColumns, y: dlppacPos.AxisColumns
) -> list[Column]:
    """アノードと各軸を独立に出力し、信号が片側しかない軸は欠損扱いにする。"""
    columns = [F.col(ppac + "a_timing"), F.col(ppac + "a_charge")]
    for axis in (x, y):
        # XY交換時も、時間と電荷には元の信号名を使う。
        prefix = ppac + axis.signal
        for suffix in ("1_timing", "1_charge", "2_timing", "2_charge"):
            name = prefix + suffix
            columns.append(F.when(axis.complete, F.col(name)).alias(name))

        columns.extend(axis.columns(ppac))  # 時間差、時間和、位置

    return columns


def _short_output_columns(
    ppac: str, x: dlppacPos.AxisColumns, y: dlppacPos.AxisColumns
) -> list[Column]:
    """X位置が求まらない場合は、その検出器のY位置とアノードも欠損扱いにする。"""
    has_x = x.position.isNotNull()
    timing = ppac + "a_timing"
    charge = ppac + "a_charge"
    return [
        x.position.alias(ppac + "GetX"),
        F.when(has_x, y.position).alias(ppac + "GetY"),
        F.when(has_x, F.col(timing)).alias(timing),
        F.when(has_x, F.col(charge)).alias(charge),
    ]


def Process(rawDF: DataFrame, full: bool, require: str) -> DataFrame:
    """Reconstruct positions with one event aggregation and one event-table join.

    Earliest-hit selection, calibration, output column order and missing-signal
    behavior match dlppacMain.Process(). In short output, an absent GetX masks
    that detector's GetY and anode data; require filters on GetX. Full output
    keeps axes independently and ignores require, as the original does.

    Calibrated hits use MEMORY_AND_DISK storage. After consuming the returned
    lazy DataFrame, call ReleaseCache() to free those cached intermediates.
    """
    if mapping_df is None:
        print("Call LoadCSVFiles() before calling Process()")
        return
    if prm_df is None:
        print("Call GetGeometryParams() before calling Process()")
        return

    events = rawDF.select(constants.ID_COLNAME).dropDuplicates([constants.ID_COLNAME])
    if not DETECTOR_NAMES:
        return events

    # Fetch the small parameter table once; all event calculations stay in Spark SQL.
    parameter_rows = prm_df.filter(F.col("name").isin(DETECTOR_NAMES)).select(
        "name", "ns2mm", "delay_offset", "line_offset", "xy_offset", "exchange", "reflectx"
    ).collect()
    parameters = {}
    for ppac in DETECTOR_NAMES:
        matches = [row for row in parameter_rows if row.name == ppac]
        if len(matches) != 1:
            raise ValueError(
                f"Expected one geometry parameter row for {ppac!r}, got {len(matches)}"
            )
        parameters[ppac] = matches[0]

    tref_df = tref.Tref(rawDF, tref_mapping_df)
    df = mapper.Map(rawDF, mapping_df, [
        constants.ID_COLNAME, "cat", "value", "id", "edge", "dev", "fp", "det", "geo"
    ])
    df = tref.SubtractTref(df, tref_df)
    df = manipulation.Validate(df, [-100000, 100000])
    df = tot.Tot(df)
    hit_window = Window.partitionBy(constants.ID_COLNAME, "cat").orderBy(
        F.col("timing").asc_nulls_last(), F.col("charge").desc_nulls_last(),
        F.col("id").asc_nulls_last(),
    )
    df = df.withColumn("rank", F.row_number().over(hit_window))
    df = df.filter(F.col("rank") == 1).drop("rank")
    ch2ns = 0.09765627
    df = calibrator.ToFloat(df, "charge", 0, ch2ns)
    df = calibrator.ToFloat(df, "timing", 0, ch2ns)
    calibrated_hits = df.select(constants.ID_COLNAME, "cat", "timing", "charge").persist(
        StorageLevel.MEMORY_AND_DISK
    )

    try:
        # 有効な信号がないイベントも残すため、全イベントを基準に結合する。
        signals = _aggregate_signals(calibrated_hits, full)
        event_data = events.join(signals, on=constants.ID_COLNAME, how="left")

        output_columns = [F.col(constants.ID_COLNAME)]
        for ppac in DETECTOR_NAMES:
            x, y = dlppacPos.position_columns(ppac, parameters[ppac])
            if full:
                output_columns.extend(_full_output_columns(ppac, x, y))
            else:
                output_columns.extend(_short_output_columns(ppac, x, y))

        result = event_data.select(*output_columns)
        if not full and require in DETECTOR_NAMES:
            result = result.filter(F.col(require + "GetX").isNotNull())

    except Exception:
        calibrated_hits.unpersist(blocking=True)
        raise

    # Sparkは遅延実行するため、正常時は書き込み後に ReleaseCache() で解放する。
    _persisted_hits.append(calibrated_hits)
    return result


def _detectors_by_plane(columns: list[str]) -> dict[str, set[str]]:
    """位置の列名から各焦点面の検出器名を取り出す。例として f31AGetX は f3 の f31A。"""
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


def Tracking(dlppac_df: DataFrame, prm_df: DataFrame) -> DataFrame:
    """各焦点面の z=0 での位置 (x0, y0) と角度 (a0, b0) をイベントごとに求める。

    4台の面ではX・Yそれぞれ3点以上で直線をフィットし、2台の面では両点から外挿する。
    必要な点数に満たない場合は、その面の4列を null にしてイベントを残す。
    """
    if prm_df is None:
        raise ValueError("Call GetGeometryParams() or pass prm_df before Tracking()")

    input_columns = dlppac_df.columns
    detectors_by_plane = _detectors_by_plane(input_columns)
    #detectors_by_plane = {"f3": {"f31A", "f31B", "f32A", "f32B"},"f5": {"f51A", "f51B", "f52A", "f52B"}}
    if not detectors_by_plane:
        return dlppac_df

    event = constants.ID_COLNAME
    if event not in input_columns:
        raise ValueError(f"Input is missing event ID column: {event}")

    # 1. 全焦点面の幾何パラメータを一度だけ読み込む。
    detector_names = set().union(*detectors_by_plane.values())
    #detector_names = {"f31A", "f31B", "f32A", "f32B","f51A", "f51B", "f52A", "f52B"}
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
                column_name = f"__dlppac_{plane}_{key}"
                intermediate_columns[column_name] = expression
                sum_columns[key] = F.col(column_name)

            valid, track_values = track.track_4point_columns(sum_columns)

        # 例として f3 の x0 は f3x0 として出力する。
        accepted = F.col(event).isNotNull() & valid
        for name, value in track_values.items():
            track_columns.append(F.when(accepted, value).alias(plane + name))

    # 3. 1イベント1行のまま、入力列と飛跡だけを出力する。
    if intermediate_columns:
        dlppac_df = dlppac_df.withColumns(intermediate_columns)

    data_columns = [name for name in input_columns if name != event]
    return dlppac_df.select(event, *data_columns, *track_columns)


def main():
    from sparkOEDOModules.procModules import gpu
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True,
                        help='input Parquet path, or a file stem under constants.DATA_PATH')
    parser.add_argument('--output', help='output Parquet path (default: input stem + _dlppac_test.parquet)')
    parser.add_argument('--partitions', help='number of partitions', nargs='?', const=1, type=int)
    parser.add_argument('--full', help='output full time charge data', action='store_true')
    parser.add_argument('--require', help='required ppac name. Rows without this ppac column will be deleted')
    parser.add_argument('--limit', help='limit the number of events to process', type=int)
    gpu.add_arguments(parser)
    args = parser.parse_args()
    if args.partitions is not None and args.partitions < 1:
        parser.error('--partitions must be positive')

    if args.input.rstrip('/').endswith('.parquet'):
        input_path = args.input.rstrip('/')
    else:
        input_path = constants.DATA_PATH.rstrip('/') + '/' + args.input + '.parquet'
    output_path = args.output or input_path[:-len('.parquet')] + '_dlppac_test.parquet'
    if input_path.rstrip('/') == output_path.rstrip('/'):
        parser.error('--output must differ from --input')

    builder = SparkSession.builder.appName('DLPPACDecodeTest')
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
        GetGeometryParams(spark)
        dlppac_df = Process(exploded_df, args.full, args.require)
        result_df=Tracking(dlppac_df,prm_df)
        result_df.write.mode('overwrite').parquet(output_path)
    finally:
        try:
            ReleaseCache()
        finally:
            spark.stop()


if __name__ == '__main__':
    main()
