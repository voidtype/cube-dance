"""Offscreen GPU render test.

Exercises the full render path (programs, VAOs, dynamic color buffer, draw
calls, camera matrices) by rendering into a framebuffer -- no window required.
Skips cleanly on machines without an available GL context (e.g. headless CI).
"""

from __future__ import annotations

import math

import numpy as np
import pytest


def _standalone_ctx():
    try:
        import moderngl as mgl

        return mgl.create_standalone_context(require=330)
    except Exception as exc:  # pragma: no cover - platform dependent
        pytest.skip(f"no standalone GL context available: {exc}")


def test_scene_renders_lit_pixels_offscreen():
    from cube_dance.config import CubeConfig
    from cube_dance.led_topology import build_model
    from cube_dance.patterns import PlaceholderPattern
    from cube_dance.render.camera import OrbitCamera
    from cube_dance.render.scene import CubeScene

    ctx = _standalone_ctx()
    try:
        w = h = 256
        fbo = ctx.framebuffer(
            color_attachments=[ctx.texture((w, h), 3)],
            depth_attachment=ctx.depth_renderbuffer((w, h)),
        )
        fbo.use()

        cfg = CubeConfig()
        model = build_model(cfg)
        PlaceholderPattern().apply(model, 0.7)
        scene = CubeScene(ctx, model)
        scene.update_colors()

        cam = OrbitCamera(distance=cfg.half * math.sqrt(3) / math.sin(math.radians(22.5)) * 1.15)
        cam.aspect = w / h
        ps = CubeScene.proj_scale(h, cam.fovy_deg)

        fbo.clear(0.02, 0.02, 0.03)
        scene.render(cam.view_bytes(), cam.proj_bytes(), ps)

        data = np.frombuffer(fbo.read(components=3), dtype=np.uint8).reshape(h, w, 3)
        lit = data.astype(int).sum(axis=2) > (5 + 5 + 7) + 30
        assert int(lit.sum()) > 200  # the cube actually drew something
    finally:
        ctx.release()


def test_night_scene_drifts_without_changing_output_or_depth():
    from cube_dance.hardware.model import build_hardware_model
    from cube_dance.render.camera import OrbitCamera
    from cube_dance.render.scene import CubeScene

    ctx = _standalone_ctx()
    try:
        w, h = 384, 216
        fbo = ctx.simple_framebuffer((w, h))
        fbo.use()
        model = build_hardware_model()
        model.colors[:] = [0.5, 0.05, 0.3]
        original = model.colors.copy()
        scene = CubeScene(ctx, model)
        cam = OrbitCamera(distance=6.77, azimuth_deg=25, elevation_deg=2)
        cam.aspect = w / h
        ps = scene.proj_scale(h, cam.fovy_deg)

        def frame(seconds):
            fbo.clear()
            scene.render(cam.view_bytes(), cam.proj_bytes(), ps, seconds=seconds)
            return (np.frombuffer(fbo.read(), dtype=np.uint8).reshape(h, w, 3),
                    fbo.read(attachment=-1, components=1, dtype="f4"))

        first, depth = frame(0)
        later, next_depth = frame(9)
        # Virtual GPUs vary even when repeating one frame. Time must add nothing to that.
        def moved(a, b):
            return np.mean(np.abs(np.frombuffer(a, "f4") - np.frombuffer(b, "f4")) > 1e-4)

        noise = max(moved(depth, frame(0)[1]) for _ in range(4))
        assert moved(depth, next_depth) <= 2 * noise, f"same-frame noise {noise}"
        assert np.count_nonzero(first != later) > w * h // 10
        assert np.percentile(first, 50) < 45
        np.testing.assert_array_equal(model.colors, original)
    finally:
        ctx.release()
