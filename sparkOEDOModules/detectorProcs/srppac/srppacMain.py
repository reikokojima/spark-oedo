"""SRPPAC processor with grouped hit arrays and shared position reconstruction.

Input: RIDF segment Parquet (event_number, dev, fp, det, mod, binary data),
or decoded segdata/hits Parquet.
Raw RIDF files and block_data Parquet must first be converted to segments.

Run from the repository root with the spark-oedo environment active::

    python -m sparkOEDOModules.detectorProcs.srppac.srppacMain_test \
        --input /path/to/run_segdata.parquet --full

Configure the Scala decoder JAR in the environment before starting Spark.
The default output suffix is _srppac_test.parquet. In notebooks, call
ReleaseCache() after the final action on the result of Process() or Tracking().
"""
from pyspark import StorageLevel
from pyspark.sql import Column, DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import BinaryType
from sparkOEDOModules.procModules import (
    calibrator, constants, manipulation, mapper, monotoneTableConverter, tot, track, tref,
)
from sparkOEDOModules.detectorProcs.srppac import srppacPosDqdx

DETECTOR_NAMES = ["sr91","sr92","src1","src2","sr11","sr12"] # all detectors in the SRPPAC system
PLANE_NAMES=["sr9","src","sr1"] # tracking planes. sr9: sr91+sr92, src: src1+src2, sr1: sr11+sr12

mapping_df = None
tref_mapping_df = None
udf_dict = {}
prm_df = None
_persisted: list[DataFrame] = []


def LoadCSVFiles(spark: SparkSession):
    """
    Load CSV Files to DataFrames. This function should be called once before calling Process()

    Parameters
    ----------
    spark: SparkSession
    """
    global mapping_df, tref_mapping_df, udf_dict
    if mapping_df is None:
        # 全ファイルの読み込みに成功してから設定を反映する。
        new_mapping = mapper.ReadMapCSV(spark, 'srppac.csv', DETECTOR_NAMES)
        new_tref = tref.ReadCSV(spark)
        new_udfs = {}
        for det in DETECTOR_NAMES:
            new_udfs[det + '_xc0'] = monotoneTableConverter.getConverterUDF(
                spark, 'srppac/dqdx_' + det + 'x.csv')
            new_udfs[det + '_yc0'] = monotoneTableConverter.getConverterUDF(
                spark, 'srppac/dqdx_' + det + 'y.csv')
        mapping_df, tref_mapping_df, udf_dict = new_mapping, new_tref, new_udfs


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
        "_srppac_hit", F.explode(F.expr("decode_v1190_segdata(data)"))
    ).select(
        constants.ID_COLNAME, "dev", "fp", "det",
        F.col("_srppac_hit.geo").alias("geo"),
        F.col("_srppac_hit.channel").alias("ch"),
        F.col("_srppac_hit.measurement").alias("value"),
        F.col("_srppac_hit.edge").alias("edge"),
    )


def GetGeometryParams(spark: SparkSession) -> DataFrame:
    """
    Get geometry and calibration parameters for a given detector

    Parameters
    ----------
    spark: SparkSession

    Returns
    -------
    DataFrame containing position offset(x,y) and geometry(xz,yz,z) parameters.
    Both arrays are converted to double, including integer input values.
    "name" should start with "PLANE_NAMES".
    """
    global prm_df
    columns = ["name", "offset", "geometry"]

    detprm = [
        ["sr91", [0.0, 0.0],  [-4.3, 4.3,   122.5]],
        ["sr92", [0.0, 0.0],  [-4.3, 4.3,   541.0]],
        ["src1", [50.0, 0.0], [-4.3, 4.3, -1962.0]],
        ["src2", [50.0, 0.0], [-4.3, 4.3, -1462.0]],
        ["sr11", [0.0, 0.0],  [-4.3, 4.3,  -560.8]],
        ["sr12", [0.0, 0.0],  [-4.3, 4.3,  -210.8]],
    ]

    detprm = [
        [[float(value) for value in values] if isinstance(values, (list, tuple)) else values
         for values in row]
        for row in detprm
    ]
    prm_df = spark.createDataFrame(detprm, columns)
    return prm_df


def ReleaseCache() -> None:
    """Process() の結果を使い終わったら、保存した中間データを解放する。"""
    while _persisted:
        _persisted.pop().unpersist(blocking=True)


def _aggregate_signals(hits: DataFrame, full: bool) -> DataFrame:
    """全検出器のヒット配列をイベント単位でまとめて作る。"""
    signals = ("a", "x", "y") if full else ("a",)
    if not full:
        hits = hits.filter(F.col("cat").endswith("a"))

    # ID・時刻・電荷の対応を保ったまま、集約後に各配列をID・時刻順に並べる。
    hit = F.struct("id", "timing", "charge")
    columns = []
    for ppac in DETECTOR_NAMES:
        for signal in signals:
            category = ppac + signal
            selected = F.when(F.col("cat") == category, hit)
            columns.append(F.sort_array(F.collect_list(selected)).alias(category))

    return hits.groupBy(constants.ID_COLNAME).agg(*columns)


def _signal_columns(category: str, *, valid: Column | None = None) -> list[Column]:
    """信号がなければ null、電荷だけが全て欠損なら charge は空配列にする。"""
    hits = F.col(category)
    has_hits = F.size(hits) > 0
    if valid is not None:
        has_hits = has_hits & valid

    # 通常版の collect_list と同じく、各項目の null は配列から除く。
    metrics = ("timing", "charge") if category.endswith("a") else ("id", "timing", "charge")
    columns = []
    for metric in metrics:
        values = F.array_compact(hits[metric])
        columns.append(F.when(has_hits, values).alias(f"{category}_{metric}"))
    return columns


def _full_output_columns(ppac: str) -> list[Column]:
    columns = _signal_columns(ppac + "a")
    for axis in ("x", "y"):
        columns.extend(_signal_columns(ppac + axis))
        columns.append(F.col(ppac + axis + "_pos"))
    return columns


def _short_output_columns(ppac: str) -> list[Column]:
    # 通常版と同じく、Xが求まらない検出器はYとアノードも欠損扱いにする。
    x = F.col(ppac + "x_pos")
    y = F.col(ppac + "y_pos")
    has_x = x.isNotNull()
    columns = [x, F.when(has_x, y).alias(ppac + "y_pos")]
    columns.extend(_signal_columns(ppac + "a", valid=has_x))
    return columns


def Process(rawDF: DataFrame, full: bool, require: str | None) -> DataFrame:
    """Build one row per event. Call ReleaseCache() after the final Spark action."""
    if mapping_df is None:
        print("Call LoadCSVFiles() before calling Process()")
        return
    if prm_df is None:
        print("Call GetGeometryParams() before calling Process()")
        return

    events = rawDF.select(constants.ID_COLNAME).distinct()
    if not DETECTOR_NAMES:
        return events
    offsets = {row.name: row.offset for row in prm_df.select("name", "offset").collect()}

    # チャンネルを割り当て、参照時刻を引いて有効範囲内のヒットを選ぶ。
    reference = tref.Tref(rawDF, tref_mapping_df)
    hits = mapper.Map(rawDF, mapping_df, [
        constants.ID_COLNAME, "cat", "value", "id", "edge", "dev", "fp", "det", "geo",
    ])
    hits = tref.SubtractTref(hits, reference)
    hits = manipulation.Validate(hits, [-100000, 100000])

    # カソードはアノードとエッジの極性が逆。
    anode = F.col("cat").endswith("a")
    hits = hits.withColumn("edge", F.when(anode, F.col("edge")).otherwise(1 - F.col("edge")))
    hits = tot.Tot(hits)
    hits = calibrator.ToFloat(hits, "charge", 0, 0.09765627)
    hits = calibrator.ToFloat(hits, "timing", 0, 0.09765627)

    # ヒットは配列と位置計算で、位置は出力と各測定面のTrackingで再利用する。
    hits = hits.persist(StorageLevel.MEMORY_AND_DISK)
    cached = [hits]
    try:
        signals = _aggregate_signals(hits, full)

        # 全検出器のカソードから、イベント・軸ごとに電荷上位の隣接ペアを選ぶ。
        # 各軸の設定は (オフセットの添字, 中心ストリップID, ストリップ幅)。
        axes = {"x": (0, 46.5, 2.55), "y": (1, 28.5, 2.58)}
        cathodes = hits.filter(~F.col("cat").endswith("a"))
        pairs = srppacPosDqdx.peak_pairs(cathodes, 8, [constants.ID_COLNAME, "cat"])

        # 各イベントの各軸には有効なペアが最大1組。変換表を適用する前に横持ちにする。
        pair = F.struct("id0", "id1", "c0c1")
        pair_columns = []
        for ppac in DETECTOR_NAMES:
            for axis in axes:
                category = ppac + axis
                selected = F.when(F.col("cat") == category, pair)
                pair_columns.append(F.first(selected, ignorenulls=True).alias(category))
        wide = pairs.groupBy(constants.ID_COLNAME).agg(*pair_columns)

        # 各軸の変換表で電荷比を補正し、位置を求める。
        position_columns = []
        for ppac in DETECTOR_NAMES:
            for axis, (index, center, width) in axes.items():
                category = ppac + axis
                peak = F.col(category)
                convert = udf_dict[f"{ppac}_{axis}c0"]
                position = srppacPosDqdx.position_column(
                    peak.id0, peak.id1, convert(peak.c0c1), center, width,
                    offsets[ppac][index], turned=True,
                )
                position_columns.append(position.alias(category + "_pos"))

        positions = wide.select(constants.ID_COLNAME, *position_columns)
        positions = positions.persist(StorageLevel.MEMORY_AND_DISK)
        cached.append(positions)

        # 有効な信号がないイベントも残す。
        data = events.join(signals, constants.ID_COLNAME, "left")
        data = data.join(positions, constants.ID_COLNAME, "left")
        if not full and require in DETECTOR_NAMES:
            data = data.filter(F.col(require + "x_pos").isNotNull())

        output = [F.col(constants.ID_COLNAME)]
        for ppac in DETECTOR_NAMES:
            if full:
                output.extend(_full_output_columns(ppac))
            else:
                output.extend(_short_output_columns(ppac))
        result = data.select(*output)
    except Exception:
        for frame in reversed(cached):
            frame.unpersist(blocking=True)
        raise

    _persisted.extend(cached)
    return result


def _detectors_by_plane(columns: list[str]) -> dict[str, set[str]]:
    """位置の列名から各測定面の検出器名を取り出す。例として sr91x_pos は sr9 の sr91。"""
    detectors = {}
    for plane in PLANE_NAMES:
        plane_columns = [name for name in columns if name.startswith(plane)]
        x_names = {name.removesuffix("x_pos") for name in plane_columns if name.endswith("x_pos")}
        y_names = {name.removesuffix("y_pos") for name in plane_columns if name.endswith("y_pos")}

        if not x_names and not y_names:
            continue
        if x_names != y_names:
            raise ValueError(f"Plane {plane!r} must have matching x_pos/y_pos detector columns")
        if len(x_names) not in (2, 4):
            raise ValueError(f"Plane {plane!r} requires 2 or 4 x_pos columns; found {len(x_names)}")

        detectors[plane] = x_names

    return detectors


def Tracking(srppac_df: DataFrame, prm_df: DataFrame) -> DataFrame:
    """各測定面の z=0 での位置 (x0, y0) と角度 (a0, b0) をイベントごとに求める。

    2台の面では両点から外挿し、4台の面ではX・Yそれぞれ3点以上で直線をフィットする。
    必要な点数に満たない場合は、その面の4列を null にしてイベントを残す。
    """
    if prm_df is None:
        raise ValueError("Call GetGeometryParams() or pass prm_df before Tracking()")

    input_columns = srppac_df.columns
    detectors_by_plane = _detectors_by_plane(input_columns)
    if not detectors_by_plane:
        return srppac_df

    event = constants.ID_COLNAME
    if event not in input_columns:
        raise ValueError(f"Input is missing event ID column: {event}")

    # 1. 全測定面の幾何パラメータを一度だけ読み込む。
    detector_names = set().union(*detectors_by_plane.values())
    geometry = (
        prm_df.filter(F.col("name").isin(sorted(detector_names)))
        .select("name", "geometry")
        .collect()
    )

    # track.py が扱う X, Y の列名にそろえる。元の x_pos, y_pos は出力用に残す。
    positions = {}
    for name in detector_names:
        positions[name + "__track_X"] = F.col(name + "x_pos")
        positions[name + "__track_Y"] = F.col(name + "y_pos")
    data = srppac_df.withColumns(positions)

    # 2. 測定面ごとに、検出器の台数に応じて飛跡の計算式を組み立てる。
    intermediate_columns = {}
    track_columns = []
    for plane, detectors in detectors_by_plane.items():
        parameters = [row for row in geometry if row.name in detectors]

        if len(detectors) == 2:
            valid, track_values = track.track_2point_columns(parameters, position_prefix="__track_")
        else:
            # 4点フィットでは、切片と傾きに共通の和を一時列にして再利用する。
            sums = track.track_4point_sums(parameters, position_prefix="__track_")
            sum_columns = {}
            for key, expression in sums.items():
                column_name = f"__srppac_{plane}_{key}"
                intermediate_columns[column_name] = expression
                sum_columns[key] = F.col(column_name)

            valid, track_values = track.track_4point_columns(sum_columns)

        accepted = F.col(event).isNotNull() & valid
        for name, value in track_values.items():
            track_columns.append(F.when(accepted, value).alias(plane + name))

    # 3. Process() は1イベント1行なので、結合せずに元の行に飛跡を追加する。
    if intermediate_columns:
        data = data.withColumns(intermediate_columns)

    data_columns = [name for name in input_columns if name != event]
    return data.select(event, *data_columns, *track_columns)


def main():
    import argparse
    from sparkOEDOModules.procModules import gpu

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True,
                        help='input Parquet path, or a file stem under constants.DATA_PATH')
    parser.add_argument('--output', help='output Parquet path (default: input stem + _srppac_test.parquet)')
    parser.add_argument('--partitions', help='number of partitions', nargs='?', const=1, type=int)
    parser.add_argument('--full', help='output full time charge data', action='store_true')
    parser.add_argument('--require', help='require a valid X position for this PPAC in short output')
    parser.add_argument('--limit', help='limit input rows before decoding', type=int)
    gpu.add_arguments(parser)
    args = parser.parse_args()
    if args.partitions is not None and args.partitions < 1:
        parser.error('--partitions must be positive')

    if args.input.rstrip('/').endswith('.parquet'):
        input_path = args.input.rstrip('/')
    else:
        input_path = constants.DATA_PATH.rstrip('/') + '/' + args.input + '.parquet'
    output_path = args.output or input_path[:-len('.parquet')] + '_srppac_test.parquet'
    if input_path.rstrip('/') == output_path.rstrip('/'):
        parser.error('--output must differ from --input')

    builder = SparkSession.builder.appName('SRPPACDecodeTest')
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
        srppac_df = Process(exploded_df, args.full, args.require)
        result_df = Tracking(srppac_df, prm_df)
        result_df.write.mode('overwrite').parquet(output_path)
    finally:
        try:
            ReleaseCache()
        finally:
            spark.stop()


if __name__ == '__main__':
    main()
