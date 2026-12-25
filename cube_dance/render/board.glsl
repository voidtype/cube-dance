// An LED board: 15 strips of 60. Dots up close, an even glow where they're too small to see.
#ifdef BROWSER
uniform float u_gain;
#endif
uniform sampler2D u_leds;   // 60 wide, 15 rows for each board
uniform vec2 u_size;        // metres
in vec2 v_uv;
in vec3 v_n;
in float v_lit;
in float v_board;
out vec4 f_color;
void main() {
    vec3 c = vec3(.030,.034,.042) * (.6 + .7*max(0., dot(normalize(v_n), normalize(vec3(.3,.8,.6)))));
    if (v_lit > .5) {
        vec2 grid = vec2(60., 15.), at = v_uv * grid;
        vec2 cell = clamp(floor(at), vec2(0.), grid - 1.);
        vec3 led = texelFetch(u_leds, ivec2(int(cell.x), int(cell.y + 15.*floor(v_board + .5))), 0).rgb;
        vec2 off = (at - cell - .5) * u_size / grid;   // metres from the LED
        vec2 px = fwidth(at) * u_size / grid;
        vec2 var = vec2(.0026*.0026) + .30*px*px;
        float dots = exp(-.5*dot(off, off/var)) * 1.9 * min(1., .0036/max(px.x, px.y) + .25);
        float row = exp(-.5*off.y*off.y/(.006*.006 + .3*px.y*px.y));
        float far = smoothstep(.35, 1.1, max(fwidth(at).x, fwidth(at).y));
        float strip = smoothstep(.0065, .005, abs(off.y));
        c += vec3(.05) * strip * (1. - far);
        c += led * mix(dots + .30*row + .10, .85, far);
        float power = max(led.r, max(led.g, led.b));
        c += vec3(power) * .35 * dots * power * (1. - far);
    }
#ifdef BROWSER
    f_color = vec4(c * mix(1., u_gain, step(.5, v_lit)), 1.);
#else
    c = mix(c, 1. - exp(-(c - .6)/.4)*.4, step(.6, c));
    f_color = vec4(c, 1.);
#endif
}
