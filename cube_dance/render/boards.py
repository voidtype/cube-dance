"""Draws the extra LED boards, and lends their light to the trees when they stand behind the cube."""

from pathlib import Path

import moderngl as mgl
import numpy as np

from ..boards import COLS, ROWS, BoardLook, board_mesh, load_boards

VERTEX = """#version 330
uniform mat4 u_view, u_proj;
in vec3 in_pos, in_normal;
in vec2 in_uv;
in float in_lit, in_board;
out vec3 v_n;
out vec2 v_uv;
out float v_lit, v_board;
void main() {
    v_n = in_normal; v_uv = in_uv; v_lit = in_lit; v_board = in_board;
    gl_Position = u_proj * u_view * vec4(in_pos, 1.0);
}
"""


class BoardView:
    def __init__(self, ctx, stage, positions) -> None:
        self.look = BoardLook(positions)
        self.size, self.spots = load_boards(stage)
        self.names = [*self.spots, "off"]
        self.spot = self.names[0]
        self.tex = ctx.texture((COLS, 2 * ROWS), 3, dtype="f4")
        self.tex.filter = (mgl.NEAREST, mgl.NEAREST)
        self.prog = ctx.program(vertex_shader=VERTEX, fragment_shader="#version 330\n"
                                + Path(__file__).with_name("board.glsl").read_text(encoding="utf-8"))
        self.vaos = {name: ctx.vertex_array(self.prog, [(ctx.buffer(board_mesh(self.size, boards).tobytes()),
                                                         "3f 2f 3f 1f 1f", "in_pos", "in_uv", "in_normal", "in_lit", "in_board")])
                     for name, boards in self.spots.items()}

    def next_spot(self) -> str:
        self.spot = self.names[(self.names.index(self.spot) + 1) % len(self.names)]
        return self.spot

    def update(self, rgb, dt, *, dark=False) -> None:
        if self.spot != "off" and self.look.update(rgb, dt, dark=dark):
            self.tex.write(self.look.colors.tobytes())

    def wash(self) -> dict:
        """The light on the trees, for the night shaders."""
        boards = self.spots.get(self.spot)
        if not boards or boards[0].rot[2, 2] > 0:  # facing the crowd
            return {"u_wash": (0.0, 0.0, 0.0)}
        a, b = (tuple(map(float, x.center)) for x in boards)
        return {"u_wash": tuple(map(float, self.look.mean)), "u_wash_a": a, "u_wash_b": b,
                **{f"u_wash_dir_{k}": tuple(map(float, x.rot[:, 2])) for k, x in zip("ab", boards)}}

    def render(self, view, proj) -> None:
        if self.spot not in self.vaos:
            return
        self.tex.use(0)
        self.prog["u_view"].write(view)
        self.prog["u_proj"].write(proj)
        self.prog["u_leds"].value = 0
        self.prog["u_size"].value = tuple(map(float, self.size))
        self.vaos[self.spot].render(mgl.TRIANGLES)
