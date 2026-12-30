"""Application-only ASCII/binary PCD reader for saved-result visualization."""
import numpy as np


def read_pcd(path, validate_attributes=False):
    """Read PCD as Float32 interleaved x,y,z,intensity,has_intensity."""
    header = {}
    with path.open("rb") as stream:
        for _ in range(64):
            raw = stream.readline(4097)
            if not raw or len(raw) > 4096:
                raise ValueError(f"Invalid/truncated PCD header: {path}")
            line = raw.decode("ascii").strip().split()
            if not line or line[0].startswith("#"):
                continue
            key, values = line[0], line[1:]
            if key in header:
                raise ValueError(f"Duplicate PCD header field {key}: {path}")
            header[key] = values
            if key == "DATA":
                break
        else:
            raise ValueError(f"Missing PCD DATA line: {path}")
        payload = stream.read(200_000_001)
        if len(payload) > 200_000_000:
            raise ValueError(f"PCD payload exceeds tool limit: {path}")

    def item(key):
        value = header.get(key, [])
        if len(value) != 1:
            raise ValueError(f"Invalid PCD {key}: {path}")
        return value[0]

    mode = item("DATA")
    if mode not in ("ascii", "binary"):
        raise ValueError(f"Unsupported PCD DATA {mode!r}; need ascii/binary: {path}")
    count = int(item("POINTS"))
    if not 0 <= count <= 2_000_000 or int(item("WIDTH")) * int(item("HEIGHT")) != count:
        raise ValueError(f"Invalid PCD point count/dimensions: {path}")
    names = header.get("FIELDS", [])
    sizes = header.get("SIZE", [])
    kinds = header.get("TYPE", [])
    counts = header.get("COUNT", ["1"] * len(names))
    if not 3 <= len(names) <= 32 or not (len(names) == len(sizes) == len(kinds) == len(counts)):
        raise ValueError(f"Invalid PCD field declaration: {path}")
    if len(set(names)) != len(names) or any(int(c) != 1 for c in counts):
        raise ValueError(f"Duplicate/non-scalar PCD fields: {path}")

    kind_map = {("F", "4"): "<f4", ("F", "8"): "<f8",
                ("U", "1"): "u1", ("U", "2"): "<u2", ("U", "4"): "<u4",
                ("I", "1"): "i1", ("I", "2"): "<i2", ("I", "4"): "<i4"}
    try:
        fields = np.dtype([(name, kind_map[(kind, size)])
                           for name, kind, size in zip(names, kinds, sizes)])
    except KeyError as exc:
        raise ValueError(f"Unsupported PCD scalar {exc}: {path}") from exc
    for axis in ("x", "y", "z"):
        if axis not in names or fields[axis] != np.dtype("<f4"):
            raise ValueError(f"PCD {axis} must be Float32: {path}")
    for name in ("intensity", "has_intensity"):
        if name in names and fields[name] not in (np.dtype("<f4"), np.dtype("u1")):
            raise ValueError(f"Unsupported PCD {name} type: {path}")
    if "has_intensity" in names and "intensity" not in names:
        raise ValueError(f"PCD has_intensity without intensity: {path}")

    if mode == "binary":
        if len(payload) != count * fields.itemsize:
            raise ValueError(f"PCD binary length mismatch: {path}")
        records = np.frombuffer(payload, dtype=fields, count=count)
        get = lambda name: records[name].astype(np.float32)
    else:
        values = np.asarray(payload.split(), dtype=np.float64)
        if values.size != count * len(names):
            raise ValueError(f"PCD ascii length mismatch: {path}")
        values = values.reshape(count, len(names))
        get = lambda name: values[:, names.index(name)].astype(np.float32)

    out = np.zeros((count, 5), dtype="<f4")
    for axis, name in enumerate(("x", "y", "z")):
        out[:, axis] = get(name)
    if "intensity" in names:
        out[:, 3] = get("intensity")
        out[:, 4] = get("has_intensity") if "has_intensity" in names else 1.0
    # Organized PCD clouds may contain NaN XYZ placeholders for missing returns.
    # The SDK requires finite input points. Remove only these invalid records, keeping
    # every remaining point's original order, coordinates, intensity and flag.
    finite_xyz = np.isfinite(out[:, :3]).all(axis=1)
    dropped = int(np.count_nonzero(~finite_xyz))
    if dropped:
        print(f"PCD {path.name}: skipped {dropped}/{count} non-finite XYZ points")
        out = out[finite_xyz].copy()
    if validate_attributes and not np.isfinite(out[:, 3]).all():
        raise ValueError(f"PCD has non-finite intensity at valid XYZ points: {path}")
    if validate_attributes and not np.logical_or(out[:, 4] == 0, out[:, 4] == 1).all():
        raise ValueError(f"PCD has non-binary has_intensity at valid XYZ points: {path}")
    return out
