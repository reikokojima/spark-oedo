from pyspark.sql.types import BinaryType
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window

from sparkOEDOModules.procModules import tref, manipulation, mapper, tot, calibrator, constants, monotoneTableConverter,track
from sparkOEDOModules.detectorProcs.mwdc import mwdcdt2dl, mwdcFindLR

DETECTOR_NAMES = ["dca1x","dca1u","dca1y","dca2x","dca2u","dca2y"]
PLANE_NAMES=["dca"] #dca:FE10 

mapping_df=None
tref_mapping_df=None
udf_dict={}

def LoadCSVFiles(spark: SparkSession):
    global mapping_df, tref_mapping_df, udf_dict
    if mapping_df is None:
        # 全ファイルの読み込みに成功してから設定を反映する。
        new_mapping = mapper.ReadMapCSV(spark, 'mwdc.csv', DETECTOR_NAMES)
        new_tref = tref.ReadCSV(spark)
        new_udfs = {}
        for det in DETECTOR_NAMES:
            new_udfs[det] = monotoneTableConverter.getConverterUDF(
                    spark, 'mwdc/dt2dl_' + det + '.csv')
            mapping_df, tref_mapping_df, udf_dict = new_mapping, new_tref, new_udfs


def DecodeRawData(spark: SparkSession, rawDF: DataFrame) -> DataFrame:
    """"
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



def Process(rawDF: DataFrame, full: bool, require: str) -> DataFrame:
    """
    Main processor function for mwdc detectors

    Parameters
    ----------
    rawDF: Input rawdata DataFrame
    full: Flag for full outputs
    require: Only include rows with column "require" is not null

    Returns
    -------
    Output DataFrame
    """

    if mapping_df == None:
        print("Call LoadCSVFiles() before calling Process()")
        return
    
    if prm_df == None:
        print("Call GetGeometryParams() before calling Process()")
        return

    # Map tref channels first
    tref_df = tref.Tref(rawDF, tref_mapping_df)
    # Generate timecharge dataframes
    df = mapper.Map(rawDF, mapping_df, [constants.ID_COLNAME,"cat","value","id","edge","dev","fp","det","geo"])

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
    #####################################################################################

    df = tref.SubtractTref(df,filtered_df) # Tref subtraction
    df = manipulation.Validate(df,[-17000,-14000])
         # Flip edge for cathode signals (trailingComesFirst=True)
    #df = df.withColumn("edge", F.when(F.col("cat").endswith("a"), F.col("edge")).otherwise(1-F.col("edge")))
    df = tot.Tot(df)

    ######################################################################
    ## Keep the earliest hit per event and signal before joining detector data.
    ## Rank before ToFloat adds random jitter to the measured timing.
    hit_window = Window.partitionBy(constants.ID_COLNAME, "cat").orderBy(
        F.col("timing").asc_nulls_last(), F.col("charge").desc_nulls_last(),
        F.col("id").asc_nulls_last(),
    )
    df = df.withColumn("rank", F.row_number().over(hit_window))
    df = df.filter(F.col("rank") == 1).drop("rank")
    ######################################################################
    df = calibrator.ToFloat(df,"charge", 0, 0.09765627)
    df = calibrator.ToFloat(df,"timing", 0, 0.09765627)
    mwdc_df = rawDF.select(constants.ID_COLNAME).dropDuplicates([constants.ID_COLNAME])

    for det in DETECTOR_NAMES:
        det_df = df.filter(F.col("cat") == det)
        dl_df=mwdcdt2dl.mwdcdt2dl(det_df,udf_dict[det],9.0)
        dl_df=dl_df.withColumnRenamed("dl", det+"_dl")
        det_df=det_df.withColumnRenamed("id", det+"_id")
        #.withColumnRenamed("charge", det+"_charge").withColumnRenamed("timing", det+"_timing")
        dl_df=dl_df.join(det_df, constants.ID_COLNAME, how="left").select(constants.ID_COLNAME, det+"_id", det+"_dl")
        mwdc_df = mwdc_df.join(dl_df, constants.ID_COLNAME, how="left")
    ##################### Find positions from id and dl values ############### 
    ssr_max = float("inf")
    final_df = mwdcFindLR.FindTrack(mwdc_df, prm_df, ssr_max)
    plane_names = [row["name"] for row in prm_df.select("name").collect()]
    final_df = final_df.select(
        constants.ID_COLNAME,
        *[F.col(plane_name + column)
          for plane_name in plane_names for column in ("GetX", "GetY", "SSR")],
    )
    temp_df=mwdc_df.select(constants.ID_COLNAME,"dca1x_id","dca1y_id","dca2x_id","dca2y_id")
    final_df=final_df.join(temp_df,constants.ID_COLNAME,how="left")
    return final_df

def Tracking(final_df: DataFrame, prm_df: DataFrame) -> DataFrame:
    """Add track parameters for each prefix in PLANE_NAMES.
    Parameters
    ----------
    dlppac_df: Input DataFrame containing "GetX","GetY" columns
    prm_df : geometry DataFrame for tracking or extrapolation

    Returns
    -------
    Output DataFrame containing reconstructed "x0","y0","a0","b0" at z=0
    and mean anode timing as <plane>_timing. Planes with at least three
    detectors require three non-null timings; smaller planes require one.
    Timing is null when too few timings are available or tracking rejects the event.

    """
    if prm_df is None:
        raise ValueError("Call GetGeometryParams() or pass prm_df before Tracking()")
    
    result_df = final_df
    for plane in PLANE_NAMES:
        position_columns = [
            column for column in final_df.columns
            if column.startswith(plane) and column.endswith(("GetX", "GetY"))
        ]
        if not position_columns:
            continue
        # delete last 4 charactors if column name ends with "GetX" and "GetY"
        x_names = {column[:-4] for column in position_columns if column.endswith("GetX")}
        y_names = {column[:-4] for column in position_columns if column.endswith("GetY")}
        if x_names != y_names:
            raise ValueError(f"Plane {plane!r} must have matching GetX/GetY detector columns")
        if len(x_names) == 4: # 4points tracking
            track_function = track.track_4points
        elif len(x_names) == 2: # 2point extrapolation
            track_function = track.track_2points
        else:
            raise ValueError(f"Plane {plane!r} requires 2 or 4 GetX columns; found {len(x_names)}")

        # track.py expects <detector>X/Y rather than <detector>GetX/GetY.
        detector_df = final_df.select(
            constants.ID_COLNAME,
            *[F.col(column).alias(column[:-4] + column[-1]) for column in position_columns],
        )
        plane_geom_df = prm_df.filter(F.col("name").isin(sorted(x_names)))
        track_df = track_function(detector_df, plane_geom_df).select(
            constants.ID_COLNAME,
            *[F.col(column).alias(plane + column) for column in ("x0", "y0", "a0", "b0")],
        )
        result_df = result_df.join(track_df, on=[constants.ID_COLNAME], how="left")
    return result_df



def main():
    import argparse
    from sparkOEDOModules.procModules import gpu

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True,
                        help='input Parquet path, or a file stem under constants.DATA_PATH')
    parser.add_argument('--output', help='output Parquet path (default: input stem + _srppac.parquet)')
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
    output_path = args.output or input_path[:-len('.parquet')] + '_mwdc.parquet'
    if input_path.rstrip('/') == output_path.rstrip('/'):
        parser.error('--output must differ from --input')

    builder = SparkSession.builder.appName('MWDCDecode')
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
        exploded_df = mapper.ExplodeRawData(raw_df)
        GetGeometryParams(spark)
        detector_df = Process(exploded_df, args.full, args.require)
        result_df=Tracking(detector_df,prm_df)
        #detector_df.write.mode("overwrite").parquet(output_path)
    finally:
        spark.stop()

if __name__ == '__main__':
    main()
