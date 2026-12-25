"""Desktop environment shading. All positions, including the drifting haze, are in world space."""

from pathlib import Path

import moderngl as mgl
import numpy as np

from ..sky import star_field
from ..woodland import build_woodland, foliage_mask

AIR = Path(__file__).with_name("air.glsl").read_text(encoding="utf-8")

SKY_VERTEX = """
#version 330
uniform mat4 u_proj;
uniform mat4 u_view;
out vec3 v_ray;
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2) * 2.0 - 1.0;
    v_ray = transpose(mat3(u_view)) * vec3(p.x/u_proj[0][0], p.y/u_proj[1][1], -1.0);
    gl_Position = vec4(p, 1.0, 1.0);
}
"""

SKY_FRAGMENT = (
    "#version 330\n"
    + AIR
    + """
in vec3 v_ray;
out vec4 f_color;
void main() {
    f_color = vec4(nightSky(normalize(v_ray)), 1.0);
}
"""
)

LEAF_VERTEX = """
#version 330
uniform mat4 u_view;
uniform mat4 u_proj;
in vec3 in_pos;
in vec2 in_uv;
in float in_shade;
out vec3 v_pos;
out vec2 v_uv;
out float v_shade;
void main() {
    v_pos = in_pos;
    v_uv = in_uv;
    v_shade = in_shade;
    gl_Position = u_proj * u_view * vec4(in_pos, 1.0);
}
"""

LEAF_FRAGMENT = "#version 330\n" + AIR + Path(__file__).with_name("leaf.glsl").read_text(encoding="utf-8")


STAR_VERTEX = (
    "#version 330\n"
    + Path(__file__).with_name("starlight.glsl").read_text(encoding="utf-8")
    + """
uniform mat4 u_view, u_proj;
in vec3 direction;
in vec2 photometry;
void main(){star(direction, photometry.x, photometry.y, u_view, u_proj, 1.);}
"""
)


class Night:
    def __init__(self, ctx, stage, enabled):
        self.ctx = ctx
        self.noise = ctx.texture((128, 128), 1, np.random.default_rng(8).bytes(128 * 128))
        self.left = self.right = (0.0, 0.0, 0.0)
        self.wash = {}  # from LED boards aimed at the trees
        self.sky = self.leaves = None
        self.trunks = np.empty((0, 9), dtype="f4")
        if not enabled:
            return
        self.trunks, clusters = build_woodland(stage)
        self.sky = ctx.vertex_array(ctx.program(vertex_shader=SKY_VERTEX, fragment_shader=SKY_FRAGMENT), [])
        stars = star_field(stage.sky)
        self.stars = None
        if len(stars):
            prog = ctx.program(
                vertex_shader=STAR_VERTEX,
                fragment_shader="#version 330\n" + Path(__file__).with_name("stars.glsl").read_text(encoding="utf-8"),
            )
            self.stars = ctx.vertex_array(
                prog, [(ctx.buffer(stars.tobytes()), "3f 2f", "direction", "photometry")]
            )
        if len(clusters):
            prog = ctx.program(vertex_shader=LEAF_VERTEX, fragment_shader=LEAF_FRAGMENT)
            self.leaves = ctx.vertex_array(
                prog, [(ctx.buffer(clusters.tobytes()), "3f 2f 1f", "in_pos", "in_uv", "in_shade")]
            )
            self.mask = ctx.texture((512, 512), 1, foliage_mask())
            self.mask.build_mipmaps()
            prog["u_leaf"].value = 4

    def begin(self, view, proj, seconds):
        matrix = np.frombuffer(view, dtype="f4").reshape(4, 4).T
        self.eye = tuple(-matrix[:3, :3].T @ matrix[:3, 3])
        self.seconds = seconds
        self.noise.use(3)
        if self.sky:
            self.sky.program["u_view"].write(view)
            self.sky.program["u_proj"].write(proj)
            self.ctx.disable(mgl.DEPTH_TEST)
            self.sky.render(vertices=3)
            if self.stars:
                self.stars.program["u_view"].write(view)
                self.stars.program["u_proj"].write(proj)
                self.ctx.enable(mgl.BLEND | mgl.PROGRAM_POINT_SIZE)
                self.ctx.blend_func = mgl.ONE, mgl.ONE
                self.stars.render(mgl.POINTS)
                self.ctx.disable(mgl.BLEND)
                self.ctx.blend_func = mgl.DEFAULT_BLENDING
            self.ctx.enable(mgl.DEPTH_TEST)

    def shade(self, prog):
        prog["u_eye"].value = self.eye
        prog["u_time"].value = self.seconds
        prog["u_left"].value = self.left
        prog["u_right"].value = self.right
        prog["u_noise"].value = 3
        for name, value in self.wash.items():
            if name in prog:  # only the trees use it
                prog[name].value = value

    def draw_leaves(self, view, proj):
        if self.leaves:
            self.mask.use(4)
            self.shade(self.leaves.program)
            self.leaves.program["u_view"].write(view)
            self.leaves.program["u_proj"].write(proj)
            self.leaves.render()
