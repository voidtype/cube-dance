#ifdef BROWSER
uniform float u_gain;
uniform float u_width;
#else
const float u_width = 1.;
#endif
uniform sampler2D u_colors;    // one texel per LED
uniform sampler2D u_strips;    // two texels per strip, one row per panel
uniform sampler2D u_average;   // one texel per panel: colour, and half size in the next row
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
vec3 led(int first, int n, int k) {
    int i = first + clamp(k, 0, n - 1);
    int width = textureSize(u_colors, 0).x;
    return texelFetch(u_colors, ivec2(i % width, i / width), 0).rgb;
}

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
    float night = 0.046 + 0.035 * max(dot(normalize(v_n), normalize(vec3(0.3, 0.8, 0.6))), 0.0);

    // Less diffuse fill on the small corner faces keeps their X legible.
    vec3 glow = mean * (max(half_size.x,half_size.y) < .25 ? .066 : .125);
    vec3 dots = vec3(0.0);
    vec2 dx = dFdx(v_local), dy = dFdy(v_local);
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

        // Project the pixel onto the run and its normal independently, so a
        // foreshortened strip does not smear across the face of the panel.
        vec2 normal = vec2(-dir.y, dir.x);
        float across = length(vec2(dot(dx, normal), dot(dy, normal)));
        float span = length(vec2(dot(dx, dir), dot(dy, dir)));
        float at = along / pitch;
        int k = int(floor(at + .5));
        vec3 centre = led(first,n,k);
        vec3 neighbours = led(first,n,k-1) + led(first,n,k+1);
        vec3 near = (3.*centre + 2.*neighbours + led(first,n,k-2) + led(first,n,k+2)) / 9.;
        float wide = mix(.011, .017, info.z);
        glow += near * (.38 * exp(-.5*dist*dist/(wide*wide)) + .31 * exp(-dist / .044));
        if (v_side != 1) continue;

        // Resolve dots up close and crossfade to a continuous line when the
        // spacing approaches a pixel. Only average the core if necessary.
        float footprint = span / pitch;
        float line = smoothstep(.34,1.,footprint);
        vec3 run = mix(centre, .5*centre + .25*neighbours, smoothstep(.6,2.,footprint));
        run = mix(run, near, smoothstep(2.,4.,footprint));
        float power = max(run.r, max(run.g, run.b));
        float core = u_width * mix(.0021, .0031, info.z);
        float width = sqrt(core*core + .36*u_width*u_width*across*across);
        float strip = exp(-.5*(off*off/(width*width) + beyond*beyond/(core*core + .36*span*span)));
        vec3 hot = mix(run, vec3(power), .30*strip*smoothstep(.35,1.,power));
        dots += 1.85 * line * hot * strip;
        if (line >= 1. || dist > .05) continue;

        vec2 variance = vec2(core*core) + .30 * vec2(across*across, span*span);
        for (int j = k - 1; j <= k + 1; j++) {
            if (j < 0 || j >= n) continue;
            vec3 c = led(first, n, j);
            vec2 delta = vec2(off, along - float(j) * pitch);
            float intensity = max(c.r, max(c.g, c.b));
            float spot = exp(-.5 * dot(delta, delta/variance));
            vec3 white = mix(c, vec3(intensity), .54*intensity*spot);
            dots += (1.-line) * (2.25*white*spot + .42*c*sqrt(spot));
        }
    }

    // Only light from the diodes passes through the camera's exposure gain.
    // At RGB zero the diffuser is still visible under cool forest light.
    vec3 fabric = cloth * night * vec3(.84,.95,1.12);
    vec3 emission;
    if (v_side == 1) {
        float lit = mix(0.6, 1.0, smoothstep(0.000, 0.012, edge));
        fabric *= mix(.80, 1., smoothstep(0., .006, edge));
        emission = mix(cloth, vec3(.83), .74) * glow * lit + dots;
    } else if (v_side == 0) {
        fabric *= .75;
        emission = cloth * .22 * glow;
    } else {
        fabric *= .70;
        emission = vec3(.80,.82,.84) * .45 * glow;
    }
#ifdef BROWSER
    // Retain headroom for the browser lens pass. Only the narrow emitters
    // exceed the threshold, even on a fully lit face.
    float drive = max(mean.r, max(mean.g, mean.b));
    float fill = min(mean.r, min(mean.g, mean.b));
    float exposure = 1. + .48*(1.-smoothstep(.09,.62,drive)) - .19*smoothstep(.45,1.,fill);
    f_color = vec4(fabric + emission * exposure * u_gain, 1.);
#else
    // Roll off like a camera, so bright colour goes pale rather than clipping flat.
    vec3 c = fabric + emission;
    c = mix(c, 1.0 - exp(-(c - 0.6) / 0.4) * 0.4, step(0.6, c));
    f_color = vec4(c, 1.0);
#endif
}
