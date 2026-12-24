import base64
import hashlib
import json
import os

import numpy as np
import pytest

from cube_dance.set_times import DATES, FILE, H, W, art, placement, raster, structure, unlock
from cube_dance.stage import load_stage


def test_board_on_hill_and_front_facing():
    stage = load_stage()
    b = placement(stage)
    frame, paper = structure(stage)
    assert frame.shape[1] == 9
    assert paper.shape == (6, 5)
    assert np.isfinite(frame).all()
    assert b["y"] == pytest.approx(stage.hill.height(b["x"], b["z"]))
    assert frame[:, 1].min() < b["y"] < frame[:, 1].max()
    p = paper[:, :3]
    normal = np.cross(p[1]-p[0], p[2]-p[0])
    assert np.dot(normal[[0, 2]], stage.board["faces"] - p[0, [0, 2]]) > 0
    assert p[0, 1] < p[2, 1] and paper[0, 4] > paper[2, 4]


def test_notice_has_no_slots_until_open():
    locked = json.dumps(art())
    assert all(date in locked for date in DATES)
    days = [[["00:30", "Sample set"]]*n for n in (9, 17, 12)]
    assert json.dumps(art(days)).count("Sample set") == 38
    assert sum(op[0] == "tilt" for op in art(days)) == 3 + 38  # dates and individual cards
    assert "Sample set" not in locked
    assert raster(days).shape == (H, W, 3)
    assert set(json.loads(FILE.read_text(encoding="utf-8"))) == {"salt", "iv", "ciphertext"}


def test_native_unlock(tmp_path):
    aes = pytest.importorskip("cryptography.hazmat.primitives.ciphers.aead")
    salt, iv = os.urandom(16), os.urandom(12)
    key = hashlib.pbkdf2_hmac("sha256", b"test-only", salt, 600000, 32)
    raw = b'[[["00:30","Sample set"]],[],[]]'
    data = aes.AESGCM(key).encrypt(iv, raw, b"cube-set-times-v1")
    path = tmp_path / "example.json"
    path.write_text(json.dumps({k: base64.b64encode(v).decode()
                                for k, v in dict(salt=salt, iv=iv, ciphertext=data).items()}))
    assert unlock("test-only", path)[0][0] == ("00:30", "Sample set")
    with pytest.raises(ValueError):
        unlock("incorrect", path)
