"""moderngl rendering: emissive LED strips (tubes) + truss + scenery.

LEDs are drawn as thin **emissive tube geometry** (one tube per LED run), not
point sprites. Solid geometry has proper per-fragment depth, so beams occlude and
are occluded correctly with no popping, and brightness is independent of the view
angle (no additive sprite pile-up). Per-pixel colour comes from the LED color
buffer uploaded as a 1-D texture and sampled along each tube. Everything in the
3D scene is opaque (depth test + write); the HUD does its own alpha blending.
"""

from __future__ import annotations

import math

import moderngl as mgl
import numpy as np

from ..led_mesh import build_led_strips
from ..led_topology import CubeModel
from ..panel_mesh import PanelMesh
from ..scenery import build_ground, build_solids, build_speaker_markers
from ..stage import GROUND_IMAGE
from ..stump import load_image, load_stump
from ..truss import build_truss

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
void main() {
    v_n = mat3(u_view) * in_normal;
    v_color = in_color;
    gl_Position = u_proj * u_view * vec4(in_pos, 1.0);
}
"""

SOLID_FRAGMENT_SHADER = """
#version 330
in vec3 v_n;
in vec3 v_color;
out vec4 f_color;
uniform float u_ambient;
void main() {
    vec3 n = normalize(v_n);
    float diff = max(dot(n, normalize(vec3(0.3, 0.8, 0.6))), 0.0);
    f_color = vec4(v_color * (u_ambient + (1.0 - u_ambient) * diff), 1.0);
}
"""

# Stumpy: the solid look, with a picture on it.
STUMP_VERTEX_SHADER = """
#version 330
uniform mat4 u_view;
uniform mat4 u_proj;
in vec3 in_pos;
in vec3 in_normal;
in vec2 in_uv;
in vec3 in_color;
out vec3 v_n;
out vec2 v_uv;
out vec3 v_color;
void main() {
    v_n = in_normal;
    v_uv = in_uv;
    v_color = in_color;
    gl_Position = u_proj * u_view * vec4(in_pos, 1.0);
}
"""

STUMP_FRAGMENT_SHADER = """
#version 330
uniform sampler2D u_image;
in vec3 v_n;
in vec2 v_uv;
in vec3 v_color;
out vec4 f_color;
void main() {
    vec3 n = normalize(v_n);
    if (!gl_FrontFacing) n = -n;
    float diff = max(dot(n, normalize(vec3(-0.5, 0.6, 0.3))), 0.0);
    f_color = vec4(texture(u_image, v_uv).rgb * v_color * (0.62 + 0.38 * diff), 1.0);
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

GROUND_FRAGMENT_SHADER = """
#version 330
uniform sampler2D u_image;
in vec3 v_n;
in vec3 v_pos;
out vec4 f_color;
float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}
void main() {
    vec2 p = v_pos.xz;
    // Two turned copies, swapped in patches, hide the 2 m repeat.
    vec3 a = texture(u_image, p / 2.0).rgb;
    vec3 b = texture(u_image, mat2(0.80, 0.60, -0.60, 0.80) * p / 2.0 + vec2(0.37, 0.61)).rgb;
    vec3 c = mix(a, b, smoothstep(0.42, 0.58, noise(p * 0.9)));
    // Broad drifts: barer sand here, thicker leaves there.
    float drift = 0.6 * noise(p * 0.35 + 7.0) + 0.4 * noise(p * 1.1 + 3.0);
    float bare = smoothstep(0.25, 0.75, drift);
    float lum = dot(c, vec3(0.3, 0.6, 0.1));
    c = mix(c, vec3(0.78, 0.66, 0.49) * (0.55 + lum), (0.25 + 0.5 * bare) * smoothstep(0.24, 0.44, lum));
    c *= mix(0.85, 1.05, bare);
    float diff = max(dot(normalize(v_n), normalize(vec3(0.0, 0.9, 0.35))), 0.0);
    // Keep it a backdrop: softer detail, and dark enough that the cube is the bright thing.
    vec3 plain = vec3(0.50, 0.41, 0.31);
    c = mix(plain, c, 0.45);
    f_color = vec4(c * (0.20 + 0.25 * diff), 1.0);
}
"""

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

PANEL_FRAGMENT_SHADER = """
#version 330
uniform sampler2D u_colors;    // one texel per LED
uniform sampler2D u_strips;    // two texels per strip, one row per panel
uniform sampler2D u_average;   // one texel per panel: colour, and half size in the next row
in vec3 v_pos;
in vec3 v_n;
in vec2 v_local;
flat in int v_panel;
flat in int v_side;
out vec4 f_color;

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}
vec3 led(int first, int n, int k) { return texelFetch(u_colors, ivec2(first + clamp(k, 0, n - 1), 0), 0).rgb; }

void main() {
    vec3 mean = texelFetch(u_average, ivec2(v_panel, 0), 0).rgb;
    vec2 half_size = texelFetch(u_average, ivec2(v_panel, 1), 0).xy;

    // Off-white canvas: barely uneven, with a fine weave up close.
    vec2 q = v_local + float(v_panel) * vec2(3.7, 1.9);
    float px = max(length(fwidth(v_local)), 1e-6);         // metres per screen pixel
    float uneven = noise(q * 5.0);
    float weave = 0.5 + 0.5 * sin(q.x * 5200.0) * sin(q.y * 5200.0);
    vec3 cloth = vec3(0.86, 0.82, 0.74) * mix(0.96, 1.0, uneven);
    cloth *= 1.0 - 0.10 * weave * clamp(1.0 - px / 0.0006, 0.0, 1.0);
    vec2 to_edge = half_size - abs(v_local);
    float edge = min(to_edge.x, to_edge.y);
    float night = 0.17 + 0.05 * max(dot(normalize(v_n), normalize(vec3(0.3, 0.8, 0.6))), 0.0);

    vec3 glow = mean * 0.17;            // light bouncing round inside the panel
    vec3 dots = vec3(0.0);
    for (int i = 0; i < 6; i++) {
        vec4 ends = texelFetch(u_strips, ivec2(2 * i, v_panel), 0);
        vec4 info = texelFetch(u_strips, ivec2(2 * i + 1, v_panel), 0);
        int first = int(info.x + 0.5), n = int(info.y + 0.5);
        if (n < 2) continue;
        vec2 ab = ends.zw - ends.xy;
        float len = length(ab);
        vec2 dir = ab / len;
        float pitch = len / float(n - 1);
        vec2 rel = v_local - ends.xy;
        float along = dot(rel, dir), off = abs(dot(rel, vec2(-dir.y, dir.x)));
        float beyond = max(max(-along, along - len), 0.0);
        float dist = length(vec2(off, beyond));
        if (dist > 0.16) continue;

        // The band along the strip: colour averaged over a few neighbours.
        float at = along / pitch;
        int k = int(floor(at + 0.5));
        vec3 near = (led(first, n, k - 2) + led(first, n, k - 1) * 2.0 + led(first, n, k) * 3.0
                     + led(first, n, k + 1) * 2.0 + led(first, n, k + 2)) / 9.0;
        float wide = mix(0.011, 0.017, info.z);
        glow += near * (0.26 * exp(-dist * dist / (2.0 * wide * wide)) + 0.13 * exp(-dist / 0.038));
        if (v_side != 1 || dist > 0.05) continue;

        // The dots. Never thinner than a screen pixel, and dimmer to match, so they
        // don't sparkle when seen from across the dancefloor.
        float core = mix(0.0021, 0.0031, info.z), halo = mix(0.0040, 0.0058, info.z);
        float s1 = sqrt(core * core + 0.20 * px * px), s2 = sqrt(halo * halo + 0.20 * px * px);
        for (int j = k - 1; j <= k + 1; j++) {
            if (j < 0 || j >= n) continue;
            vec3 c = led(first, n, j);
            float d = length(vec2(off, along - float(j) * pitch));
            float power = max(c.r, max(c.g, c.b));
            vec3 hot = mix(c, vec3(power), 0.88 * power * (1.0 - 0.40 * info.z));
            dots += hot * mix(1.7, 1.0, info.z) * exp(-d * d / (2.0 * s1 * s1)) * pow(core / s1, 1.1);
            dots += c * 0.42 * exp(-d * d / (2.0 * s2 * s2)) * (halo / s2);
        }
    }

    vec3 c;
    if (v_side == 1) {
        // The cloth is laid over a frame: no backlight on the last couple of centimetres.
        float lit = mix(0.6, 1.0, smoothstep(0.000, 0.012, edge));
        c = cloth * (night * mix(0.80, 1.0, smoothstep(0.0, 0.006, edge)) + 1.25 * glow * lit) + dots;
    } else if (v_side == 0) {
        c = cloth * (night * 0.75 + 0.22 * glow);          // folded edge
    } else {
        c = vec3(0.80, 0.82, 0.84) * (night * 0.7 + 0.45 * glow);   // white plastic behind
    }
    // Roll off like a camera, so bright colour goes pale rather than clipping flat.
    c = mix(c, 1.0 - exp(-(c - 0.6) / 0.4) * 0.4, step(0.6, c));
    f_color = vec4(c, 1.0);
}
"""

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
    vec3 c = u_color * (0.22 + 0.55 * diff) + vec3(spec) + vec3(fres);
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
        marker_px: float = 9.0,
        ambient: float = 0.55,
    ) -> None:
        self.ctx = ctx
        self.model = model
        self.cfg = model.cfg
        self.marker_px = marker_px
        self.ambient = ambient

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

        # Solid scenery (speakers + bushes) -- one combined draw.
        g_pos, g_nrm, g_col = build_solids(self.cfg)
        self._solid_n = g_pos.shape[0]
        self.solid_vao = None
        if self._solid_n:
            self.solid_vao = ctx.vertex_array(
                self.solid_prog,
                [(ctx.buffer(g_pos.tobytes()), "3f", "in_pos"),
                 (ctx.buffer(g_nrm.tobytes()), "3f", "in_normal"),
                 (ctx.buffer(g_col.tobytes()), "3f", "in_color")],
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
                data = np.hstack([b.positions, b.normals, b.uvs, b.colors]).astype("f4")
                vao = ctx.vertex_array(self.stump_prog, [(ctx.buffer(data.tobytes()), "3f 3f 2f 3f",
                                                          "in_pos", "in_normal", "in_uv", "in_color")])
                self.stump_draws.append((tex, vao))

        self.ground_vao = None
        if ground:
            self.ground_prog = ctx.program(vertex_shader=GROUND_VERTEX_SHADER, fragment_shader=GROUND_FRAGMENT_SHADER)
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

    def update_colors(self) -> None:
        self._color_tex.write(self.model.colors.astype("f4").tobytes())
        if self.panels is not None:
            mean = self.panels.average(self.model.colors)
            self._average_tex.write(np.vstack([mean, self._panel_half]).astype("f4").tobytes())

    @staticmethod
    def proj_scale(viewport_height: int, fovy_deg: float) -> float:
        return viewport_height / (2.0 * math.tan(math.radians(fovy_deg) / 2.0))

    def render(self, view_bytes: bytes, proj_bytes: bytes, proj_scale: float) -> None:
        ctx = self.ctx
        ctx.enable(mgl.DEPTH_TEST)
        ctx.disable(mgl.BLEND)  # whole 3D scene is opaque; the HUD blends separately

        if self.solid_vao is not None:
            self.solid_prog["u_view"].write(view_bytes)
            self.solid_prog["u_proj"].write(proj_bytes)
            _set(self.solid_prog, "u_ambient", float(self.ambient))
            self.solid_vao.render(mgl.TRIANGLES, vertices=self._solid_n)

        if self.ground_vao is not None:
            self.ground_prog["u_view"].write(view_bytes)
            self.ground_prog["u_proj"].write(proj_bytes)
            _set(self.ground_prog, "u_image", 0)
            self._ground_tex.use(0)
            self.ground_vao.render(mgl.TRIANGLES)

        if self.stump_draws:
            self.stump_prog["u_view"].write(view_bytes)
            self.stump_prog["u_proj"].write(proj_bytes)
            _set(self.stump_prog, "u_image", 0)
            for tex, vao in self.stump_draws:
                tex.use(0)
                vao.render(mgl.TRIANGLES)

        if self.truss_vao is not None:
            self.metal_prog["u_view"].write(view_bytes)
            self.metal_prog["u_proj"].write(proj_bytes)
            _set(self.metal_prog, "u_color", (0.40, 0.42, 0.45))
            self.truss_vao.render(mgl.TRIANGLES, vertices=self._truss_n)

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

        if self.marker_vao is not None:
            ctx.enable(mgl.PROGRAM_POINT_SIZE)
            self.marker_prog["u_view"].write(view_bytes)
            self.marker_prog["u_proj"].write(proj_bytes)
            _set(self.marker_prog, "u_psize", float(self.marker_px))
            self.marker_vao.render(mgl.POINTS, vertices=self._marker_n)
