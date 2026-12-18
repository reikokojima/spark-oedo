"""Reconstruct MWDC positions with the three-plane, zero-slope model."""

import math

import numpy as np
from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def FindTrack(
    mwdc_df: DataFrame, prm_df: DataFrame, ssr_max: float = math.inf,
) -> DataFrame:
    """Append <name>GetX/GetY, SSR, LR and Residual for each MWDC.

    Input columns are <name><plane>_id and <name><plane>_dl (mm), with one
    selected hit per plane. Parameters come from mwdcMain.GetGeometryParams().
    nwire, cellsize, angle and central_wire_id follow plane_config order.
    Wire IDs and central_wire_id use the same, zero-based numbering as the
    mapping CSV; no +1 is applied. Each plane measures, in mm:
        u = cellsize * (id - central_wire_id) + LR * dl
    offset=[xoffset, yoffset] is added to the fitted X/Y positions, in mm.
    geometry=[xz, yz, z] contains the X/Y plane Z offsets and detector
    reference Z. It does not enter this two-parameter fit: x(z)=X and
    y(z)=Y, with both slopes fixed to zero.

    Try all eight LR patterns (-1/+1), fit u = X*cos(angle)+Y*sin(angle),
    and choose the smallest unweighted SSR (mm^2). Ties prefer the lower
    bit mask, as in the C++ loop. LR/Residual arrays follow plane_config.
    Preserve input rows/columns. Missing or invalid hits give null outputs;
    SSR >= ssr_max gives null positions/LR/residuals but retains the best SSR.
    Only the small parameter table is collected; event data stays in Spark.
    """
    ssr_max = float(ssr_max)
    if math.isnan(ssr_max) or ssr_max <= 0:
        raise ValueError("ssr_max must be positive")
    parameters = prm_df.collect()
    names = [row.name for row in parameters]
    if not names or any(not name for name in names) or len(set(names)) != len(names):
        raise ValueError("prm_df must contain distinct, nonempty MWDC names")

    result = mwdc_df
    for param in parameters:
        name, planes = param.name, param.plane_config
        if not planes or len(planes) != 3 or len(set(planes)) != 3:
            raise ValueError(f"{name}: exactly three distinct planes are required")
        for field in ("nwire", "cellsize", "angle", "central_wire_id"):
            values = param[field]
            if values is None or len(values) != 3:
                raise ValueError(f"{name}: {field} must contain three entries")
        for field, size, layout in (
            ("offset", 2, "[xoffset, yoffset]"),
            ("geometry", 3, "[xz, yz, z]"),
        ):
            values = param[field]
            if (values is None or len(values) != size or
                    any(value is None or not math.isfinite(value) for value in values)):
                raise ValueError(f"{name}: {field} must contain {size} finite values {layout}")
        for i in range(3):
            values = [param[field][i] for field in
                      ("nwire", "cellsize", "angle", "central_wire_id")]
            if any(value is None or not math.isfinite(value) for value in values):
                raise ValueError(f"{name}: plane parameters must be finite")
            if param.nwire[i] <= 0 or param.cellsize[i] <= 0:
                raise ValueError(f"{name}: nwire and cellsize must be positive")

        required = {f"{name}{plane}_{suffix}" for plane in planes for suffix in ("id", "dl")}
        missing = required - set(mwdc_df.columns)
        if missing:
            raise ValueError(f"{name}: missing input columns: {sorted(missing)}")

        angles = np.deg2rad(param.angle)
        h = np.column_stack((np.cos(angles), np.sin(angles)))
        if np.linalg.matrix_rank(h) < 2:
            raise ValueError(f"{name}: singular plane configuration")
        # G = (H^T H)^-1 H^T; SVD avoids explicitly forming the inverse.
        g = np.linalg.pinv(h)

        def finite(value):
            return value.isNotNull() & (~F.isnan(value)) & (F.abs(value) < F.lit(math.inf))

        valid = F.lit(True)
        bases, distances = [], []
        for i, plane in enumerate(planes):
            wire = F.col(f"{name}{plane}_id").cast("double")
            dl = F.col(f"{name}{plane}_dl").cast("double")
            valid = (valid & finite(wire) & (wire == F.floor(wire)) &
                     (wire >= 0) & (wire < param.nwire[i]) & finite(dl) & (dl >= 0))
            bases.append((wire - param.central_wire_id[i]) * param.cellsize[i])
            distances.append(dl)

        # Use Spark expressions for all event calculations, without a Python UDF.
        # Pick a temporary name that cannot overwrite an input column.
        temporary = "_mwdc_candidates"
        while temporary in result.columns:
            temporary += "_"

        def make_positions(mask):
            signs = [F.when(mask.bitwiseAND(1 << i) != 0, 1).otherwise(-1) for i in range(3)]
            return F.struct(
                mask.alias("mask"), F.array(*signs).alias("lr"),
                F.array(*[bases[i] + signs[i] * distances[i] for i in range(3)]).alias("pos"),
            )

        result = result.withColumn(
            temporary, F.transform(F.sequence(F.lit(0), F.lit(7)), make_positions),
        )

        def fit(candidate):
            xy = [sum(candidate.pos[i] * float(g[j, i]) for i in range(3)) for j in range(2)]
            return F.struct(
                candidate.mask.alias("mask"), candidate.lr.alias("lr"),
                candidate.pos.alias("pos"), xy[0].alias("x"), xy[1].alias("y"),
            )

        result = result.withColumn(temporary, F.transform(F.col(temporary), fit))

        def score(candidate):
            residuals = [candidate.pos[i] - float(h[i, 0]) * candidate.x -
                         float(h[i, 1]) * candidate.y for i in range(3)]
            return F.struct(
                sum(r * r for r in residuals).alias("ssr"),
                candidate.mask.alias("mask"), candidate.x.alias("x"), candidate.y.alias("y"),
                candidate.lr.alias("lr"), F.array(*residuals).alias("residual"),
            )

        result = result.withColumn(
            temporary, F.when(valid, F.array_min(F.transform(F.col(temporary), score))),
        )
        best = F.col(temporary)
        accepted = best.ssr < F.lit(ssr_max)
        result = result.select(
            "*", F.when(accepted, best.x + float(param.offset[0])).alias(name + "GetX"),
            F.when(accepted, best.y + float(param.offset[1])).alias(name + "GetY"),
            best.ssr.alias(name + "SSR"),
            F.when(accepted, best.lr).alias(name + "LR"),
            F.when(accepted, best.residual).alias(name + "Residual"),
        ).drop(temporary)
    return result
