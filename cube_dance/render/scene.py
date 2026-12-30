"""moderngl rendering: emissive LED strips (tubes) + truss + scenery.

LEDs are drawn as thin **emissive tube geometry** (one tube per LED run), not
point sprites. Solid geometry has proper per-fragment depth, so beams occlude and
are occluded correctly with no popping, and brightness is independent of the view
angle (no additive sprite pile-up). Per-pixel colour comes from the LED color
buffer uploaded as a 1-D texture and sampled along each tube. The opaque pass writes depth before
the beams blend against it. The HUD does its own alpha blending.
"""

from __future__ import annotations

import math
from pathlib import Path

import moderngl as mgl
import numpy as np

from ..deadwood import deadwood
from ..led_mesh import build_led_strips
from ..led_topology import CubeModel
from ..panel_mesh import PanelMesh
from ..scenery import build_ground, build_solids, build_speaker_markers
from ..stage import GROUND_IMAGE, load_stage
from ..stump import load_image, load_stump
from ..stump_lights import lights
from ..truss import build_truss
from .boards import BoardView
from .night import AIR, Night

# Emissive LED strip: colour sampled per-pixel from the LED color texture.
LED_STRIP_VERTEX_SHADER = """
#version 330
uniform mat4 u_view;
uniform mat4 u_proj;
in vec3 in_pos;
in vec3 in_normal;
in float in_uv;
out float v_uv;
out vec3 v_n;
out vec3 v_vpos;
void main() {
    vec4 vp = u_view * vec4(in_pos, 1.0);
    v_vpos = vp.xyz;
    v_n = mat3(u_view) * in_normal;
    v_uv = in_uv;
    gl_Position = u_proj * vp;
}
"""

LED_STRIP_FRAGMENT_SHADER = """
#version 330
uniform sampler2D u_colors;
uniform float u_n_leds;   // total LED count (for the discrete-LED gap pattern)
uniform float u_led_frac; // lit fraction of each LED cell (rest is a dark gap)
in float v_uv;
in vec3 v_n;
in vec3 v_vpos;
out vec4 f_color;
void main() {
    vec3 c = texture(u_colors, vec2(v_uv, 0.5)).rgb;   // per-pixel LED colour
    // Discrete LEDs: a small dark break between each one.
    float ph = fract(v_uv * u_n_leds);
    float gap = 1.0 - smoothstep(u_led_frac * 0.5, u_led_frac * 0.5 + 0.07, abs(ph - 0.5));
    vec3 n = normalize(v_n);
    vec3 vd = normalize(-v_vpos);
    float rim = pow(1.0 - max(dot(n, vd), 0.0), 2.0) * 0.30;  // subtle edge pop
    f_color = vec4(c * gap * (1.0 + rim), 1.0);               // emissive
}
"""

# Small opaque points for the speaker marker LEDs.
MARKER_VERTEX_SHADER = """
#version 330
uniform mat4 u_view;
uniform mat4 u_proj;
uniform float u_psize;
in vec3 in_pos;
in vec3 in_color;
out vec3 v_color;
void main() {
    gl_Position = u_proj * u_view * vec4(in_pos, 1.0);
    gl_PointSize = u_psize;
    v_color = in_color;
}
"""

MARKER_FRAGMENT_SHADER = """
#version 330
in vec3 v_color;
out vec4 f_color;
void main() {
    if (length(gl_PointCoord - vec2(0.5)) > 0.5) discard;
    f_color = vec4(v_color, 1.0);
}
"""

SOLID_VERTEX_SHADER = """
#version 330
uniform mat4 u_view;
uniform mat4 u_proj;
in vec3 in_pos;
in vec3 in_normal;
in vec3 in_color;
out vec3 v_n;
out vec3 v_color;
out vec3 v_pos;
void main() {
    v_pos = in_pos;
    v_n = in_normal;
    v_color = in_color;
    gl_Position = u_proj * u_view * vec4(in_pos, 1.0);
}
"""

SOLID_FRAGMENT_SHADER = "#version 330\n" + AIR + Path(__file__).with_name("solid.glsl").read_text(encoding="utf-8")

WOOD_VERTEX_SHADER = """
#version 330
uniform mat4 u_view;
uniform mat4 u_proj;
in vec3 in_pos;
in vec3 in_normal;
in vec3 in_color;
in float in_bark;
out vec3 v_n;
out vec3 v_color;
out vec3 v_pos;
out float v_bark;
void main() {
    v_pos = in_pos;
    v_n = in_normal;
    v_color = in_color;
    v_bark = in_bark;
    gl_Position = u_proj * u_view * vec4(in_pos, 1.0);
}
"""

WOOD_FRAGMENT_SHADER = "#version 330\n" + AIR + Path(__file__).with_name("wood.glsl").read_text(encoding="utf-8")

# Stumpy: the solid look, with a picture on it.
STUMP_VERTEX_SHADER = """
#version 330
uniform mat4 u_view;
uniform mat4 u_proj;
in vec3 in_pos;
in vec3 in_normal;
in vec2 in_uv;
in vec3 in_color;
in float in_response;
out float v_response;
out vec3 v_n;
out vec2 v_uv;
out vec3 v_color;
out vec3 v_pos;
void main() {
    v_pos = in_pos;
    v_n = in_normal;
    v_uv = in_uv;
    v_color = in_color;
    v_response = in_response;
    gl_Position = u_proj * u_view * vec4(in_pos, 1.0);
}
"""

STUMP_FRAGMENT_SHADER = "#version 330\n" + AIR + Path(__file__).with_name("stump.glsl").read_text(encoding="utf-8")

BEAM_VERTEX = """
#version 330
uniform mat4 u_view, u_proj;
in vec3 in_pos, in_rgb;
in float in_t;
out vec3 v_pos, energy;
out float reach;
void main(){
    v_pos=in_pos;
    energy=in_rgb;
    reach=in_t;
    gl_Position=u_proj*u_view*vec4(in_pos,1.);
}
"""

# Sand and leaf litter, laid flat over the world, so the hill and Stumpy's mound match.
GROUND_VERTEX_SHADER = """
#version 330
uniform mat4 u_view;
uniform mat4 u_proj;
in vec3 in_pos;
in vec3 in_normal;
out vec3 v_n;
out vec3 v_pos;
void main() {
    v_n = in_normal;
    v_pos = in_pos;
    gl_Position = u_proj * u_view * vec4(in_pos, 1.0);
}
"""

GROUND_FRAGMENT_SHADER = "#version 330\n" + AIR + Path(__file__).with_name("ground.glsl").read_text(encoding="utf-8")

# Clad panels, matched to a close-up photo of a real lit corner panel and a video of one
# running red, green, blue and white: 5 mm dots that burn out toward white, an 11 mm
# coloured halo round each, a soft band along the strip, off-white canvas over a frame.
PANEL_VERTEX_SHADER = """
#version 330
uniform mat4 u_view;
uniform mat4 u_proj;
in vec3 in_pos;
in vec3 in_normal;
in vec2 in_local;
in float in_panel;
in float in_side;
out vec3 v_pos;
out vec3 v_n;
out vec2 v_local;
flat out int v_panel;
flat out int v_side;
void main() {
    v_pos = in_pos;
    v_n = in_normal;
    v_local = in_local;
    v_panel = int(in_panel + 0.5);
    v_side = int(round(in_side));
    gl_Position = u_proj * u_view * vec4(in_pos, 1.0);
}
"""

PANEL_FRAGMENT_SHADER = "#version 330\n" + Path(__file__).with_name("panel.glsl").read_text(encoding="utf-8")


METAL_VERTEX_SHADER = """
#version 330
uniform mat4 u_view;
uniform mat4 u_proj;
in vec3 in_pos;
in vec3 in_normal;
out vec3 v_n;
out vec3 v_vpos;
void main() {
    vec4 vp = u_view * vec4(in_pos, 1.0);
    v_vpos = vp.xyz;
    v_n = mat3(u_view) * in_normal;
    gl_Position = u_proj * vp;
}
"""

METAL_FRAGMENT_SHADER = """
#version 330
in vec3 v_n;
in vec3 v_vpos;
out vec4 f_color;
uniform vec3 u_color;
void main() {
    vec3 n = normalize(v_n);
    vec3 l = normalize(vec3(0.3, 0.8, 0.6));
    vec3 vdir = normalize(-v_vpos);
    if (dot(n, vdir) < 0.0) n = -n;
    float diff = max(dot(n, l), 0.0);
    vec3 half_v = normalize(l + vdir);
    float spec = pow(max(dot(n, half_v), 0.0), 20.0) * 0.30;
    float fres = pow(1.0 - max(dot(n, vdir), 0.0), 3.0) * 0.12;
    vec3 c = u_color * (0.11 + 0.22 * diff) + vec3(.44 * spec + .46 * fres);
    f_color = vec4(c, 1.0);
}
"""


def _set(prog: mgl.Program, name: str, value) -> None:
    try:
        prog[name].value = value
    except KeyError:
        pass


class CubeScene:
    def __init__(
        self,
        ctx: mgl.Context,
        model: CubeModel,
        *,
        led_radius_m: float = 0.012,
        led_surface_offset_m: float = 0.032,
        marker_px: float = 5.0,
        ambient: float = 0.55,
    ) -> None:
        self.ctx = ctx
        self.model = model
        self.cfg = model.cfg
        self.marker_px = marker_px
        self.ambient = ambient
        stage = load_stage(self.cfg)
        self.night = Night(ctx, stage, self.cfg.show_bushes)
        self.boards = BoardView(ctx, stage, model.positions) if self.cfg.show_speakers and stage.boards else None

        self.strip_prog = ctx.program(
            vertex_shader=LED_STRIP_VERTEX_SHADER, fragment_shader=LED_STRIP_FRAGMENT_SHADER
        )
        self.marker_prog = ctx.program(
            vertex_shader=MARKER_VERTEX_SHADER, fragment_shader=MARKER_FRAGMENT_SHADER
        )
        self.solid_prog = ctx.program(vertex_shader=SOLID_VERTEX_SHADER, fragment_shader=SOLID_FRAGMENT_SHADER)
        self.metal_prog = ctx.program(vertex_shader=METAL_VERTEX_SHADER, fragment_shader=METAL_FRAGMENT_SHADER)

        # LED color buffer as a 1-D (N x 1) texture, sampled along each strip.
        # NEAREST so each LED is its own crisp colour (discrete look).
        self._color_tex = ctx.texture((model.n, 1), 3, dtype="f4")
        self._color_tex.filter = (mgl.NEAREST, mgl.NEAREST)
        # The real cube has clad panels; the old idealised model doesn't.
        self.panels = PanelMesh(model) if getattr(model, "panels", None) else None
        if self.panels is not None:
            self.panel_prog = ctx.program(vertex_shader=PANEL_VERTEX_SHADER, fragment_shader=PANEL_FRAGMENT_SHADER)
            self._left_panels = np.array([p["center"][0] < 0 for p in model.panels])
            table = self.panels.strips
            self._strips_tex = ctx.texture((table.shape[1], table.shape[0]), 4, table.tobytes(), dtype="f4")
            self._average_tex = ctx.texture((len(table), 2), 3, dtype="f4")
            for t in (self._strips_tex, self._average_tex):
                t.filter = (mgl.NEAREST, mgl.NEAREST)
            self._panel_half = np.c_[self.panels.half, np.zeros(len(table), np.float32)].astype("f4")
            self.panel_vao = ctx.vertex_array(
                self.panel_prog,
                [(ctx.buffer(self.panels.vertices.tobytes()), "3f 3f 2f 1f 1f",
                  "in_pos", "in_normal", "in_local", "in_panel", "in_side")],
            )
        self.update_colors()

        # The old idealised cube: bare LED strips, one tube per run. On the real one the
        # panel shader draws the LEDs.
        self.strip_vao = None
        if self.panels is None:
            self._build_bare_strips(led_radius_m, led_surface_offset_m)

        # The closed speaker cabinets, rig and trunks share a single draw.
        solids = np.vstack([np.column_stack(build_solids(self.cfg)), self.night.trunks])
        self.board = None
        if stage.board and self.cfg.show_stump:
            from ..set_times import raster, structure

            frame, surface = structure(stage)
            solids = np.vstack([solids, frame])
            prog = ctx.program(vertex_shader="""#version 330
                uniform mat4 u_view,u_proj;
                in vec3 in_pos;
                in vec2 in_uv;
                out vec3 v_pos;
                out vec2 v_uv;
                void main(){
                    v_pos=in_pos; v_uv=in_uv;
                    gl_Position=u_proj*u_view*vec4(in_pos,1.);
                }""", fragment_shader="#version 330\n" + AIR + Path(__file__).with_name("set_times.glsl").read_text(encoding="utf-8"))
            self.board = ctx.vertex_array(prog, [(ctx.buffer(surface.tobytes()), "3f 2f", "in_pos", "in_uv")])
            self.board_tex = self._picture(raster(self.cfg.lineup))
        self.beams = None
        if self.cfg.show_stump and stage.stump:
            fixtures, beams = lights(stage)
            solids = np.vstack([solids,fixtures])
            prog = ctx.program(vertex_shader=BEAM_VERTEX, fragment_shader="#version 330\n" +
                               Path(__file__).with_name("beam.glsl").read_text(encoding="utf-8"))
            self.beams = ctx.vertex_array(prog, [(ctx.buffer(beams.tobytes()), "3f 3f 1f", "in_pos","in_rgb","in_t")])
            prog["u_noise"].value = 3
        self.log_vao = None
        if self.cfg.show_bushes:
            self.log_prog = ctx.program(vertex_shader=WOOD_VERTEX_SHADER, fragment_shader=WOOD_FRAGMENT_SHADER)
            self.log_vao = ctx.vertex_array(self.log_prog, [(ctx.buffer(deadwood(stage.hill).tobytes()),
                                              "3f 3f 3f 1f", "in_pos", "in_normal", "in_color", "in_bark")])
        self._solid_n = len(solids)
        self.solid_vao = None
        if self._solid_n:
            self.solid_vao = ctx.vertex_array(
                self.solid_prog,
                [(ctx.buffer(solids.tobytes()), "3f 3f 3f", "in_pos", "in_normal", "in_color")],
            )

        # The ground, plus the soil banked against Stumpy.
        ground = [build_ground(self.cfg)[:2]] if self.cfg.show_floor else []

        # Stumpy: one draw per picture; plain-coloured parts use a white pixel.
        self.stump_draws = []
        if self.cfg.show_stump:
            self.stump_prog = ctx.program(vertex_shader=STUMP_VERTEX_SHADER, fragment_shader=STUMP_FRAGMENT_SHADER)
            for b in load_stump(self.cfg):
                if b.names == ("ground_patch",):
                    ground.append((b.positions, b.normals))
                    continue
                img = b.image if b.image is not None else np.full((1, 1, 3), 255, np.uint8)
                tex = self._picture(img)
                data = np.hstack([b.positions, b.normals, b.uvs, b.colors, b.response[:, None]]).astype("f4")
                vao = ctx.vertex_array(self.stump_prog, [(ctx.buffer(data.tobytes()), "3f 3f 2f 3f 1f",
                                                          "in_pos", "in_normal", "in_uv", "in_color", "in_response")])
                self.stump_draws.append((tex, vao))

        self.ground_vao = None
        if ground:
            self.ground_prog = ctx.program(vertex_shader=GROUND_VERTEX_SHADER, fragment_shader=GROUND_FRAGMENT_SHADER)
            for i, footprint in enumerate(stage.sub_footprints):
                self.ground_prog[f"u_sub{i}"].value = footprint if self.cfg.show_speakers else (0.,0.,0.,0.)
            tripod = stage.tripods[-1] if self.cfg.show_speakers and stage.tripods else None
            self.ground_prog["u_tripod"].value = (
                (tripod.base[0], tripod.base[2], tripod.radius) if tripod else (0., 0., 0.)
            )
            self.ground_prog["u_wood"].value = self.cfg.show_bushes
            self.ground_prog["u_stump"].value = ((*stage.stump["position"], 1.)
                if stage.stump and self.cfg.show_stump else (0., 0., 0.))
            self._ground_tex = self._picture(load_image(GROUND_IMAGE.read_bytes()))
            data = np.concatenate([np.hstack(g) for g in ground]).astype("f4")
            self.ground_vao = ctx.vertex_array(
                self.ground_prog, [(ctx.buffer(data.tobytes()), "3f 3f", "in_pos", "in_normal")])

        # Dull-aluminium truss.
        self.truss_vao = None
        self._truss_n = 0
        if self.cfg.show_truss:
            t_pos, t_nrm = build_truss(self.cfg)
            self._truss_n = t_pos.shape[0]
            self.truss_vao = ctx.vertex_array(
                self.metal_prog,
                [(ctx.buffer(t_pos.tobytes()), "3f", "in_pos"), (ctx.buffer(t_nrm.tobytes()), "3f", "in_normal")],
            )

        # Speaker marker LEDs.
        self.marker_vao = None
        self._marker_n = 0
        if self.cfg.show_speakers:
            m_pos, m_col = build_speaker_markers(self.cfg)
            self._marker_n = m_pos.shape[0]
            self.marker_vao = ctx.vertex_array(
                self.marker_prog,
                [(ctx.buffer(m_pos.tobytes()), "3f", "in_pos"), (ctx.buffer(m_col.tobytes()), "3f", "in_color")],
            )

    def _picture(self, img: np.ndarray) -> mgl.Texture:
        tex = self.ctx.texture((img.shape[1], img.shape[0]), 3, img.tobytes(), alignment=1)
        tex.build_mipmaps()
        tex.filter = (mgl.LINEAR_MIPMAP_LINEAR, mgl.LINEAR)
        tex.anisotropy = 8.0
        return tex

    def _build_bare_strips(self, led_radius_m: float, led_surface_offset_m: float) -> None:
        ctx, model = self.ctx, self.model
        offset = led_surface_offset_m if self.cfg.show_truss else 0.0
        s_pos, s_nrm, s_uv = build_led_strips(model, radius=led_radius_m, offset=offset)
        self._strip_n = s_pos.shape[0]
        sp = ctx.buffer(s_pos.tobytes())
        sn = ctx.buffer(s_nrm.tobytes())
        su = ctx.buffer(s_uv.tobytes())
        self.strip_vao = ctx.vertex_array(
            self.strip_prog,
            [(sp, "3f", "in_pos"), (sn, "3f", "in_normal"), (su, "1f", "in_uv")],
        )

    def update_colors(self, colors=None) -> None:
        colors = self.model.colors if colors is None else colors
        self._color_tex.write(colors.astype("f4").tobytes())
        if self.panels is not None:
            mean = self.panels.average(colors)
            # Only the preview uses this light spill. The LED buffer stays untouched.
            self.night.left = tuple(mean[self._left_panels].mean(axis=0))
            self.night.right = tuple(mean[~self._left_panels].mean(axis=0))
            self._average_tex.write(np.vstack([mean, self._panel_half]).astype("f4").tobytes())

    @staticmethod
    def proj_scale(viewport_height: int, fovy_deg: float) -> float:
        return viewport_height / (2.0 * math.tan(math.radians(fovy_deg) / 2.0))

    def render(self, view_bytes: bytes, proj_bytes: bytes, proj_scale: float, *, seconds: float = 0.0,
               cube_only: bool = False) -> None:
        """``cube_only`` leaves out the scenery, so nothing is in front of the cube, not even from below."""
        ctx = self.ctx
        ctx.enable(mgl.DEPTH_TEST)
        ctx.disable(mgl.BLEND)  # whole 3D scene is opaque; the HUD blends separately

        if not cube_only:
            self._render_scenery(view_bytes, proj_bytes, seconds)

        if self.truss_vao is not None:
            self.metal_prog["u_view"].write(view_bytes)
            self.metal_prog["u_proj"].write(proj_bytes)
            _set(self.metal_prog, "u_color", (0.40, 0.42, 0.45))
            self.truss_vao.render(mgl.TRIANGLES, vertices=self._truss_n)

        if self.boards and not cube_only:
            self.boards.render(view_bytes, proj_bytes)

        self._color_tex.use(0)
        if self.panels is not None:
            self._strips_tex.use(1)
            self._average_tex.use(2)
            self.panel_prog["u_view"].write(view_bytes)
            self.panel_prog["u_proj"].write(proj_bytes)
            for unit, name in enumerate(("u_colors", "u_strips", "u_average")):
                _set(self.panel_prog, name, unit)
            self.panel_vao.render(mgl.TRIANGLES)

        # Bare emissive strips (opaque solid tubes -> view-independent brightness).
        if self.strip_vao is not None:
            self.strip_prog["u_view"].write(view_bytes)
            self.strip_prog["u_proj"].write(proj_bytes)
            _set(self.strip_prog, "u_colors", 0)
            _set(self.strip_prog, "u_n_leds", float(self.model.n))
            _set(self.strip_prog, "u_led_frac", 0.6)
            self.strip_vao.render(mgl.TRIANGLES, vertices=self._strip_n)

        if cube_only:
            return
        if self.beams is not None:
            prog = self.beams.program
            prog["u_view"].write(view_bytes)
            prog["u_proj"].write(proj_bytes)
            prog["u_time"].value = seconds
            ctx.enable(mgl.BLEND)
            ctx.blend_func = mgl.ONE, mgl.ONE
            ctx.fbo.depth_mask = False
            self.beams.render(mgl.TRIANGLES)
            ctx.fbo.depth_mask = True
            ctx.blend_func = mgl.DEFAULT_BLENDING
            ctx.disable(mgl.BLEND)

        if self.marker_vao is not None:
            ctx.enable(mgl.PROGRAM_POINT_SIZE)
            self.marker_prog["u_view"].write(view_bytes)
            self.marker_prog["u_proj"].write(proj_bytes)
            _set(self.marker_prog, "u_psize", float(self.marker_px))
            self.marker_vao.render(mgl.POINTS, vertices=self._marker_n)

    def _render_scenery(self, view_bytes: bytes, proj_bytes: bytes, seconds: float) -> None:
        if self.boards:
            self.night.wash = self.boards.wash()
        self.night.begin(view_bytes, proj_bytes, seconds)
        if self.solid_vao is not None:
            self.night.shade(self.solid_prog)
            self.solid_prog["u_view"].write(view_bytes)
            self.solid_prog["u_proj"].write(proj_bytes)
            _set(self.solid_prog, "u_ambient", float(self.ambient))
            self.solid_vao.render(mgl.TRIANGLES, vertices=self._solid_n)

        if self.ground_vao is not None:
            self.night.shade(self.ground_prog)
            self.ground_prog["u_view"].write(view_bytes)
            self.ground_prog["u_proj"].write(proj_bytes)
            _set(self.ground_prog, "u_image", 0)
            self._ground_tex.use(0)
            self.ground_vao.render(mgl.TRIANGLES)

        if self.board is not None:
            prog = self.board.program
            self.night.shade(prog)
            prog["u_view"].write(view_bytes)
            prog["u_proj"].write(proj_bytes)
            prog["u_image"].value = 0
            self.board_tex.use(0)
            self.board.render(mgl.TRIANGLES)

        if self.stump_draws:
            self.night.shade(self.stump_prog)
            self.stump_prog["u_view"].write(view_bytes)
            self.stump_prog["u_proj"].write(proj_bytes)
            _set(self.stump_prog, "u_image", 0)
            for tex, vao in self.stump_draws:
                tex.use(0)
                vao.render(mgl.TRIANGLES)

        if self.log_vao is not None:
            self.night.shade(self.log_prog)
            self.log_prog["u_view"].write(view_bytes)
            self.log_prog["u_proj"].write(proj_bytes)
            self.log_vao.render(mgl.TRIANGLES)
        self.night.draw_leaves(view_bytes, proj_bytes)
