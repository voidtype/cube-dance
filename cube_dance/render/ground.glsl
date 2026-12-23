uniform vec4 u_sub0, u_sub1;
uniform vec3 u_tripod;
uniform bool u_wood;
uniform vec3 u_stump;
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
    vec2 edge = max(abs(p) - vec2(1.31), 0.);
    vec2 left = max(abs(p - u_sub0.xy) - u_sub0.zw, 0.);
    vec2 right = max(abs(p - u_sub1.xy) - u_sub1.zw, 0.);
    float shadow = smoothstep(0., .46, min(length(edge), min(length(left), length(right))));
    // The three bags at each stand sit directly on the soil.
    if (u_tripod.z > 0.) {
        vec2 t = vec2(abs(p.x),p.y) - u_tripod.xy;
        float r = u_tripod.z - .052;
        float foot = min(length(t - vec2(r,0.)), length(vec2(t.x+.5*r,abs(t.y)-.866*r)));
        shadow *= .18 + .82*smoothstep(.074,.24,foot);
    }
    vec3 tint = mix(u_left, u_right, smoothstep(-1., 1., p.x));
    vec3 light = vec3(.083, .117, .173) * (.36 + .64 * diff) * (.65 + .55 * drift);
    light += .79 * tint * exp(-1.25 * length(edge));
    light += vec3(.12,.042,.55)*u_stump.z*exp(-.86*dot(p-u_stump.xy,p-u_stump.xy));
    if (u_wood) {
        vec2 wood = p - vec2(clamp(p.x,.52,4.16),-4.45);
        shadow *= smoothstep(.18,.81,length(wood));
    }
    c *= light * (.18 + .82 * shadow);
    f_color = vec4(air(c, v_pos), 1.0);
}
