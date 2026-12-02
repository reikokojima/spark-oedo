"""Optional RAPIDS configuration for a fresh, local Spark session."""
import os
from pathlib import Path

from pyspark import SparkContext

from sparkOEDOModules.procModules import constants


RAPIDS_VERSION = "26.10.0"
DEFAULT_JAR = (
    Path.home() / ".cache" / "spark-oedo" / "rapids"
    / f"rapids-4-spark_2.13-{RAPIDS_VERSION}-cuda13.jar"
)


def add_arguments(parser):
    parser.add_argument(
        "--gpu", action="store_true",
        help="accelerate supported Spark SQL operations with NVIDIA RAPIDS (local mode)",
    )
    parser.add_argument(
        "--gpu-jar", help="RAPIDS JAR path (default: SPARK_RAPIDS_PLUGIN_JAR or user cache)",
    )
    parser.add_argument(
        "--gpu-explain", action="store_true",
        help="report GPU operations and CPU fallbacks (requires --gpu)",
    )


def configure(builder, args):
    """Put RAPIDS on the driver classpath before the local JVM starts.

    The local executor shares the driver JVM. Keeping spark.jars untouched
    preserves the project's Scala decoder JAR from spark-defaults.conf.
    """
    if not args.gpu:
        if args.gpu_jar or args.gpu_explain:
            raise ValueError("--gpu-jar and --gpu-explain require --gpu")
        return builder
    if constants.SERVER_TYPE != "local" or not constants.MASTER.startswith("local"):
        raise ValueError("--gpu currently supports SERVER_TYPE = 'local' only")
    if SparkContext._gateway is not None:
        raise ValueError("--gpu requires a fresh Python process before Spark starts")

    jar = Path(
        args.gpu_jar or os.environ.get("SPARK_RAPIDS_PLUGIN_JAR") or DEFAULT_JAR
    ).expanduser().resolve()
    if not jar.is_file():
        raise ValueError(
            f"RAPIDS JAR not found: {jar}. See the SRPPAC GPU setup in README.md."
        )
    return (
        builder.config("spark.driver.extraClassPath", str(jar))
        .config("spark.plugins", "com.nvidia.spark.SQLPlugin")
        .config("spark.kryo.registrator", "com.nvidia.spark.rapids.GpuKryoRegistrator")
        .config("spark.rapids.sql.enabled", "true")
        .config("spark.rapids.sql.concurrentGpuTasks", "2")
        .config("spark.rapids.sql.batchSizeBytes", str(256 * 1024 * 1024))
        .config("spark.rapids.sql.explain", "ALL" if args.gpu_explain else "NONE")
    )
