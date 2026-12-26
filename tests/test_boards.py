"""The extra LED boards: where they stand, and light a slow WiFi link can carry."""

import numpy as np
import pytest

from cube_dance.boards import COLS, GAP, ROWS, BoardLook, board_mesh, load_boards
from cube_dance.config import CubeConfig
from cube_dance.deadwood import deadwood
from cube_dance.hardware.model import build_hardware_model
from cube_dance.stage import load_stage
from cube_dance.visuals.base import Features
from cube_dance.visuals.engine.elements import HeldStrobe
from cube_dance.visuals.engine.mixer import DeckMixer
from cube_dance.woodland import build_woodland

MODEL = build_hardware_model()
FPS = 60


def run(look, frames, seconds, start=0.0, **kw):
    """Feed ``frames(t)`` at 60 a second. Returns when each new picture and each flash came."""
    pictures, flashes = [], []
    for i in range(round(seconds * FPS)):
        t, before = start + i / FPS, look.flashes
        if look.update(frames(t), 1 / FPS, **kw):
            pictures.append(t)
        if look.flashes > before:
            flashes.append(t)
    return pictures, flashes


def cube(rgb):
    return np.tile(np.float32(rgb), (MODEL.n, 1))


@pytest.mark.parametrize("spot", ["truss", "foldbacks", "subs", "trees"])
def test_every_spot_is_clear_of_the_ground_and_cabinets(spot):
    stage = load_stage(CubeConfig())
    size, spots = load_boards(stage)
    solid = [b for b in stage.boxes if b.kind in ("speaker", "grille", "deck", "table")]
    assert len(spots[spot]) == 2
    for board in spots[spot]:
        np.testing.assert_allclose(board.rot.T @ board.rot, np.eye(3), atol=1e-9)
        assert np.linalg.det(board.rot) > 0.99
        u, v = (g.ravel() for g in np.meshgrid(np.linspace(-0.5, 0.5, 25), np.linspace(-0.5, 0.5, 25)))
        pts = board.center + np.outer(u * size[0], board.rot[:, 0]) + np.outer(v * size[1], board.rot[:, 1])
        assert (pts[:, 1] > stage.hill.height(pts[:, 0], pts[:, 2])).all()
        assert (np.abs(pts).max(axis=1) > 1.34).all()  # outside the cube
        for box in solid:
            assert not (np.abs((pts - box.center) @ box.rot) < box.size / 2).all(axis=1).any(), box.name
    out = spots[spot][0].rot[:, 2]
    assert out[2] < 0 < out[1] if spot == "trees" else out[2] > 0.9


def test_the_tree_boards_lean_on_the_far_side_of_the_big_log():
    stage = load_stage(CubeConfig())
    size, spots = load_boards(stage)
    dead = deadwood(stage.hill)
    log = dead[(dead[:, 9] == 1) & (dead[:, 0] > 0), :3]
    wood = build_woodland(stage)[0][:, :3]
    for board in spots["trees"]:
        out = board.rot[:, 2]
        assert out[2] < -0.5 and out[1] > 0.6  # away from the cube, and up
        for solid in (log, wood):
            near = np.abs((solid - board.center) @ board.rot)
            assert not (near < [size[0] / 2, size[1] / 2, 0.02]).all(axis=1).any()
        moved = np.abs((log - board.center - [0, 0, 0.05]) @ board.rot)  # 5 cm further and it's in the log
        assert (moved < [size[0] / 2, size[1] / 2, 0.02]).all(axis=1).any()
        corners = board.center + np.array([[-1, -1], [1, -1]]) * size / 2 @ board.rot[:, :2].T
        gap = corners[:, 1] - stage.hill.height(corners[:, 0], corners[:, 2])
        assert (gap > 0).all() and gap.min() < 0.15  # its foot is on the ground


def test_the_tree_boards_look_toward_the_trunks_on_their_own_side():
    left, right = load_boards(load_stage(CubeConfig()))[1]["trees"]
    assert left.center[0] < right.center[0] and left.rot[0, 2] < -0.1 and right.rot[0, 2] > 0.1
    for board, (x, z) in ((left, (-1.45, -6.1)), (right, (5.79, -5.4))):
        up_the_trunk = np.array([x, 2.0, z]) - board.center
        assert up_the_trunk @ board.rot[:, 2] > 0.7 * np.linalg.norm(up_the_trunk)


def test_mesh_has_one_lit_face_per_board_looking_outwards():
    size, spots = load_boards(load_stage(CubeConfig()))
    mesh = board_mesh(size, spots["truss"])
    lit = mesh[mesh[:, 8] > 0.5]
    assert len(mesh) == 2 * 36 and len(lit) == 2 * 6
    a, b, c = lit[:3, :3]
    assert np.cross(b - a, c - a) @ lit[0, 5:8] > 0


def test_a_fast_strobe_becomes_flashes_the_wifi_can_carry():
    look = BoardLook(MODEL.positions)
    pictures, flashes = run(look, lambda t: cube([1, 1, 1] if int(t * 20) % 2 else [0, 0, 0]), 5)
    assert 2 <= len(flashes) / 5 <= 4
    assert np.diff(flashes).min() >= GAP - 1e-6
    # A flash can bring a picture forward, never by enough to flood the link.
    assert len(pictures) / 5 <= 25


def test_flash_shows_at_once_in_the_cubes_colour_then_goes():
    look = BoardLook(MODEL.positions)
    run(look, lambda t: cube([0, 0, 0]), 1)
    assert not look.colors.any()
    assert look.update(cube([1, 0, 0]), 1 / FPS)
    assert look.colors[:, :, 0].min() > 0.95 and look.colors[:, :, 1:].max() < 0.01
    run(look, lambda t: cube([0, 0, 0]), 0.4)
    assert look.colors.max() < 0.35


def test_a_real_strobe_pad_flashes_the_boards():
    mixer, look = DeckMixer(MODEL, deck_presets=["lacing"]), BoardLook(MODEL.positions)
    quiet = Features(buckets_l=np.zeros(8), buckets_r=np.zeros(8), events=[], wave=np.zeros((96, 2), np.float32))
    assert mixer.trigger_hold(0, "strobe")
    pad = mixer.fire(0, "strobe")
    assert isinstance(pad, HeldStrobe)

    def frame(t):
        mixer.update(MODEL, t, quiet)
        return MODEL.colors

    _, flashes = run(look, frame, 2)
    assert 4 <= len(flashes) <= 8


def test_the_wash_is_slow_colourful_and_split_left_and_right():
    look = BoardLook(MODEL.positions)
    split = np.where(MODEL.positions[:, :1] < 0, np.float32([[0.3, 0, 0]]), np.float32([[0, 0, 0.3]]))
    pictures, flashes = run(look, lambda t: split, 3)
    assert not flashes and 19 <= len(pictures) / 3 <= 21
    left, right = look.colors[:ROWS], look.colors[ROWS:]
    assert left[..., 0].min() > 0.1 and left[..., 2].max() < 0.01
    assert right[..., 2].min() > 0.1 and right[..., 0].max() < 0.01
    before = look.colors.copy()
    run(look, lambda t: split, 0.1)
    assert np.abs(look.colors - before).max() < 0.05
    # Blue and yellow together would average to grey
    mixed = np.where(np.arange(MODEL.n)[:, None] % 2, np.float32([[0.6, 0.5, 0]]), np.float32([[0, 0, 0.6]]))
    run(look, lambda t: mixed, 3)
    assert np.ptp(look.colors, axis=2).min() > 0.1


def test_blackout_is_immediate_and_the_cube_is_never_touched():
    look, frame = BoardLook(MODEL.positions), cube([0.8, 0.4, 0.2])
    kept = frame.copy()
    run(look, lambda t: frame, 1)
    assert look.colors.any()
    assert look.update(frame, 1 / FPS, dark=True)
    assert not look.colors.any()
    assert look.colors.shape == (2 * ROWS, COLS, 3)
    np.testing.assert_array_equal(frame, kept)


def test_each_spot_draws_and_only_the_trees_get_board_light():
    from test_render_offscreen import _standalone_ctx

    from cube_dance.render.camera import OrbitCamera
    from cube_dance.render.scene import CubeScene

    ctx = _standalone_ctx()
    try:
        fbo = ctx.framebuffer([ctx.texture((320, 240), 3)], ctx.depth_renderbuffer((320, 240)))
        fbo.use()
        scene = CubeScene(ctx, MODEL)
        cam = OrbitCamera(distance=8)
        cam.aspect = 4 / 3
        seen = {}
        for _ in range(5):
            scene.boards.update(cube([0, 0, 0]), 0.05, dark=True)
            scene.boards.update(cube([1, 1, 1]), 0.05)
            fbo.clear()
            scene.render(cam.view_bytes(), cam.proj_bytes(), 300)
            seen[scene.boards.spot] = np.frombuffer(fbo.read(components=3), np.uint8).astype(int)
            assert any(scene.boards.wash()["u_wash"]) == (scene.boards.spot == "trees")
            scene.boards.next_spot()
        assert list(seen) == ["trees", "truss", "foldbacks", "subs", "off"] and scene.boards.spot == "trees"
        for spot in ("truss", "foldbacks", "subs", "trees"):
            assert (np.abs(seen[spot] - seen["off"]) > 12).sum() > 300, spot
    finally:
        ctx.release()
