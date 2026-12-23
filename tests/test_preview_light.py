"""The web preview must respect intentional darkness in the artist's output."""

import numpy as np

from web.bridge import Bridge


def test_no_residual_light_after_last_pixel_turns_off():
    bridge = Bridge()
    assert bridge.load_code("""
class Effect:
    def apply(self, ctx, out):
        if ctx.t < 1:
            out[ctx.model.corner_mask] = [0, .7, 0]
""")["ok"]
    bridge.step(0)
    assert bridge.out.any()
    assert not bridge.out[bridge.model.edge_mask].any()
    assert not bridge.out[:, (0, 2)].any()
    bridge.step(1)
    assert not bridge.out.any()
    assert not bridge.panel_means.any()
