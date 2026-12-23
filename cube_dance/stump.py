"""Stumpy, placed on the dancefloor: a small GLB reader plus the placement from
``stage.toml``. Built by ``tools/stumpy`` from a photo."""

from __future__ import annotations

import io
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import CubeConfig
from .stage import STUMP_MODEL, load_stage

_DTYPE = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


# GLB node prefixes shared with the browser. Negative selects the photographed
# trunk's pigment mask. Bare timber, ropes and unpainted fittings default to zero.
UV_RESPONSE = {
    "trunk": -1., "eye_": .86, "tooth_": .50, "brow_": .31, "mouth": .65,
    "maze_panel": .5, "cone": .42, "float_0": .72, "float_1": .72,
    "pennant_": .6, "ribbon": .8, "flower": .7, "card_face": .48,
    "plaque": .46, "pink_object": .78,
}


@dataclass
class Batch:
    """Triangles that share one image (or, with no image, one plain colour each)."""

    image: np.ndarray | None   # (h, w, 3) uint8
    positions: np.ndarray      # (n, 3) float32, world axes once placed
    normals: np.ndarray
    uvs: np.ndarray
    colors: np.ndarray         # sRGB, white where there is an image
    names: tuple[str, ...]
    response: np.ndarray       # UV response per vertex, retained across material batching


def load_image(data: bytes) -> np.ndarray:
    from PIL import Image  # comes with moderngl-window; the web engine never gets here

    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


def read_glb(path: str | Path = STUMP_MODEL) -> list[Batch]:
    """Read the untransformed, uncompressed meshes that ``tools/stumpy/build.py`` writes."""
    raw = Path(path).read_bytes()
    n = struct.unpack_from("<I", raw, 12)[0]
    doc, blob = json.loads(raw[20:20 + n]), raw[28 + n:]

    def view(i):
        v = doc["bufferViews"][i]
        return blob[v.get("byteOffset", 0):v.get("byteOffset", 0) + v["byteLength"]]

    def accessor(i):
        a = doc["accessors"][i]
        w = _WIDTH[a["type"]]
        return np.frombuffer(view(a["bufferView"]), _DTYPE[a["componentType"]], a["count"] * w,
                             a.get("byteOffset", 0)).reshape(a["count"], w)

    groups: dict[int | None, list] = {}
    for node in doc["nodes"]:
        if "mesh" not in node:
            continue
        if {"translation", "rotation", "scale", "matrix"} & set(node):
            raise ValueError(f"{node.get('name')}: apply transforms before exporting")
        for prim in doc["meshes"][node["mesh"]]["primitives"]:
            pbr = doc["materials"][prim["material"]].get("pbrMetallicRoughness", {})
            tex = pbr.get("baseColorTexture")
            src = doc["textures"][tex["index"]]["source"] if tex else None
            idx, att = accessor(prim["indices"])[:, 0], prim["attributes"]
            lin = np.array(pbr.get("baseColorFactor", [1, 1, 1, 1])[:3])
            col = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)
            uv = accessor(att["TEXCOORD_0"])[idx] if tex else np.zeros((len(idx), 2))
            groups.setdefault(src, []).append((accessor(att["POSITION"])[idx], accessor(att["NORMAL"])[idx], uv,
                                               np.tile(col, (len(idx), 1)), node["name"]))
    out = []
    for src, items in groups.items():
        img = None
        if src is not None:
            img = load_image(view(doc["images"][src]["bufferView"]))
        p, nrm, uv, col = (np.concatenate([it[k] for it in items]).astype(np.float32) for k in range(4))
        names = tuple(it[4] for it in items)
        weights = [next((w for prefix, w in UV_RESPONSE.items() if name.startswith(prefix)), 0.)
                   for name in names]
        response = np.repeat(weights, [len(it[0]) for it in items]).astype("f4")
        out.append(Batch(img, p, nrm, uv, col, names, response))
    return out


def stump_frame(stage):
    (px, pz), (fx, fz) = stage.stump["position"], stage.stump["faces"]
    a, k = math.atan2(fx - px, fz - pz), float(stage.stump.get("scale", 1.0))
    rot = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    here = float(stage.hill.height(px, pz))
    return np.array([px,here,pz]),rot,k


def load_stump(cfg: CubeConfig | None = None) -> list[Batch]:
    """Stumpy standing on the hill, or an empty list if there is no ``[stump]``."""
    stage = load_stage(cfg)
    if not stage.stump:
        return []
    origin, rot, k = stump_frame(stage)
    here = origin[1]
    batches = read_glb()
    for b in batches:
        p = b.positions @ rot.T * k
        world = p + origin
        # The feet follow the slope; anything above 0.8 m stays plumb.
        follow = np.clip(1 - p[:, 1] / 0.8, 0, 1)
        world[:, 1] += follow * (stage.hill.height(world[:, 0], world[:, 2]) - here)
        b.positions, b.normals = world.astype(np.float32), (b.normals @ rot.T).astype(np.float32)
    return batches
