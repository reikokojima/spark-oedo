"""DLPPAC processor with V1190 segment decoding.

Input: RIDF segment Parquet (event_number, dev, fp, det, mod, binary data),
or the decoded segdata/hits format accepted by dlppacMain.py.
Raw RIDF files and block_data Parquet must first be converted to segments.

Run from the repository root with the spark-oedo environment active::

    python -m sparkOEDOModules.detectorProcs.dlppac.dlppacMain \
        --input /path/to/run_segdata(.parquet) --full

Configure the Scala decoder JAR in the environment before starting Spark.
"""


from pyspark.sql.types import BinaryType
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from sparkOEDOModules.procModules import tref, manipulation, mapper, tot, calibrator, constants, track
from sparkOEDOModules.detectorProcs.dlppac import dlppacPos

# ReadMapCSV matches category prefixes, including all signals of each PPAC.
#DETECTOR_NAMES = ["f31A", "f31B", "f32A", "f32B","f41","f51A", "f51B", "f52A", "f52B","f61","fe71","fe72","fe81"]
DETECTOR_NAMES = ["f61","fe71","fe72","fe81"]
#DETECTOR_NAMES = ["f31A", "f31B", "f32A", "f32B","f41","f51A", "f51B", "f52A", "f52B"]
PLANE_NAMES=["f3","f5"]

mapping_df = None
tref_mapping_df = None
prm_df = None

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
        ["f31A",[0.1218,-0.1248],[0.6,-1.04],[0.0,0.0],[1.05,0.0], 0, 0,[-4.3, 4.3,-14.4]],
        ["f31B",[0.1244,-0.1221],[0.55,-0.59],[0.0,0.0],[0.57,0.0], 0, 0,[ 4.3,-4.3, 14.4]],
        ["f32A",[0.1226,-0.1234],[1.4,-0.53],[0.0,0.0], [1.98,0.0], 0, 0,[-4.3, 4.3, 875.6]],
        ["f32B",[0.1225,-0.1224],[1.04,-0.93],[0.0,0.0],[1.76,0.0], 0, 0,[ 4.3,-4.3, 904.4]],
        ["f41", [0.1242,0.1223], [0.95,0.17],[0.0,0.0], [-3.12,0.0],0, 0,[ 4.3,-4.3, 100.8]],
        ["f51A",[0.1228,-0.123], [0.95,-0.35],[0.0,0.0],[0.0,0.0],  0, 1,[-4.3, 4.3,-414.4]],
        ["f51B",[0.1231,-0.1243],[1.18,-0.41],[0.0,0.0],[0.0,0.0],  0, 1,[ 4.3,-4.3,-385.6]],
        ["f52A",[0.1214,-0.1221],[1.37,-0.58],[0.0,0.0],[-0.15,0.0],0, 1,[-4.3, 4.3, 235.6]],
        ["f52B",[0.122,-0.123],  [1.52,-0.33],[0.0,0.0],[0.0,0.0],  0, 1,[ 4.3,-4.3, 264.4]],
        ["f61", [0.122,-0.1219],[0.92,-0.62], [0.0,0.0],[-0.63,0.0],0, 0,[-4.3,4.3,85.6]],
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

def Process(rawDF: DataFrame, full: bool, require: str) -> DataFrame:
    """
    Main processor function for DLPPAC detectors

    Parameters
    ----------
    rawDF: Input rawdata DataFrame
    full: Flag for full outputs
    require: Only include rows with column "require" is not null

    Returns
    -------
    Output DataFrame containing reconstructed GetX/GetY positions and anode timing/charge.
    Pass this DataFrame to Tracking() to add track parameters.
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
    df = tref.SubtractTref(df,tref_df)                 # Tref subtraction
    df = manipulation.Validate(df,[-100000,100000])    # Timing validation
    df = tot.Tot(df)
    # Keep the earliest hit per event and signal before joining detector data.
    # Rank before ToFloat adds random jitter to the measured timing.
    hit_window = Window.partitionBy(constants.ID_COLNAME, "cat").orderBy(
        F.col("timing").asc_nulls_last(), F.col("charge").desc_nulls_last(),
        F.col("id").asc_nulls_last(),
    )
    df = df.withColumn("rank", F.row_number().over(hit_window))
    df = df.filter(F.col("rank") == 1).drop("rank")
    ch2ns=0.09765627
    df = calibrator.ToFloat(df,"charge", 0, ch2ns)
    df = calibrator.ToFloat(df,"timing", 0, ch2ns)
    dlppac_df = rawDF.select(constants.ID_COLNAME).dropDuplicates([constants.ID_COLNAME])

    for ppac in DETECTOR_NAMES:
        df_a  = df.filter(F.col("cat") == ppac+"a")
        df_x1 = df.filter(F.col("cat") == ppac+"x1")
        df_x2 = df.filter(F.col("cat") == ppac+"x2")
        df_y1 = df.filter(F.col("cat") == ppac+"y1")
        df_y2 = df.filter(F.col("cat") == ppac+"y2")

        df_a = df_a.select(
            constants.ID_COLNAME,
            F.col("timing").alias(ppac+"a_timing"),
            F.col("charge").alias(ppac+"a_charge"),
        )
        pos_x, pos_y = dlppacPos.dlppacPos(
            df_x1, df_x2, df_y1, df_y2, prm_df, ppac
        )
        # Keep reconstructed columns unique across detectors, including exchanged axes.
        for column in ("GetX", "GetY", "dTX", "dTY", "TXsum", "TYsum"):
            pos_x = pos_x.withColumnRenamed(column, ppac+column)
            pos_y = pos_y.withColumnRenamed(column, ppac+column)

        if full:
            # Full output
            dlppac_df = dlppac_df.join(df_a, on=[constants.ID_COLNAME], how="left")
            dlppac_df = dlppac_df.join(pos_x, on=[constants.ID_COLNAME], how="left")
            dlppac_df = dlppac_df.join(pos_y, on=[constants.ID_COLNAME], how="left")
        else:
            # Short output
            pos_x = pos_x.filter(F.col(ppac+"GetX").isNotNull())
            result_df = pos_x.join(pos_y, on=[constants.ID_COLNAME], how="left")
            result_df = result_df.select(
                        constants.ID_COLNAME,
                        *[f"{ppac}{axis}" for axis in ("GetX", "GetY")],
                    )
            result_df = result_df.join(df_a, on=[constants.ID_COLNAME], how="left")
            if ppac == require:
                dlppac_df = dlppac_df.join(result_df, on=[constants.ID_COLNAME], how="inner")
            else:
                dlppac_df = dlppac_df.join(result_df, on=[constants.ID_COLNAME], how="left")
    return dlppac_df

def Tracking(dlppac_df: DataFrame, prm_df: DataFrame) -> DataFrame:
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
    
    result_df = dlppac_df
    for plane in PLANE_NAMES:
        position_columns = [
            column for column in dlppac_df.columns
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
        detector_df = dlppac_df.select(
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
    from sparkOEDOModules.procModules import gpu
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True,
                        help='input Parquet path, or a file stem under constants.DATA_PATH')
    parser.add_argument('--output', help='output Parquet path (default: input stem + _dlppac.parquet)')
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
    output_path = args.output or input_path[:-len('.parquet')] + '_dlppac.parquet'
    if input_path.rstrip('/') == output_path.rstrip('/'):
        parser.error('--output must differ from --input')

    builder = SparkSession.builder.appName('DLPPACDecode')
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
#        result_df=Tracking(dlppac_df,prm_df)
        dlppac_df.write.mode('overwrite').parquet(output_path)
    finally:
        spark.stop()


if __name__ == '__main__':
    main()
