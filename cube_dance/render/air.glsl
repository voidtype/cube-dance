#ifdef CAMPFIRE
uniform vec3 u_fire;
#endif
uniform vec3 u_eye;
uniform float u_time;
uniform vec3 u_left;
uniform vec3 u_right;
uniform sampler2D u_noise;

// The LED boards behind the cube light the trees: their colour, places and direction.
uniform vec3 u_wash;
uniform vec3 u_wash_a;
uniform vec3 u_wash_b;
uniform vec3 u_wash_dir_a;
uniform vec3 u_wash_dir_b;
vec3 boardLight(vec3 world) {
    vec3 a = world - u_wash_a, b = world - u_wash_b;
    float near = max(0., dot(normalize(a), u_wash_dir_a)) / (1. + .055*dot(a, a))
               + max(0., dot(normalize(b), u_wash_dir_b)) / (1. + .055*dot(b, b));
    return u_wash * near;
}

float cloud(vec2 p) {
    return texture(u_noise, p / 128.0).r;
}
vec3 nightSky(vec3 ray) {
    float above = smoothstep(-0.12, 0.54, ray.y);
    float horizon = max(dot(ray, normalize(vec3(-0.66, 0.32, -0.65))), 0.0);
    return mix(vec3(0.058, 0.089, 0.122), vec3(0.012, 0.021, 0.053), above)
         + vec3(0.053, 0.082, 0.105) * pow(horizon, 6.0);
}
// Approximate scattered light along the line of sight to the surface. Low
// wisps collect near the ground, with a much thinner veil higher in the trees.
vec3 air(vec3 rgb, vec3 world) {
    vec3 delta = world - u_eye;
    float dist = max(length(delta), .001);
    vec3 ray = delta / dist;
    vec3 p = u_eye + ray * min(dist * .72, 14.0);
    vec2 uv = vec2(p.x + .47*p.z, p.y*2.4 - .21*p.z) + vec2(.073, .012)*u_time;
    float wisps = cloud(uv*.54) * .62 + cloud(uv*1.52) * .26 + cloud(uv*3.15) * .12;
    float low = exp(-.38 * abs(p.y + .65 + .10*p.z));
    float fog = (.017 + low * (.003 + .15*wisps*wisps)) * max(0.0, dist - 3.0);
    float fade = exp(-fog) * (1.0 - smoothstep(27., 43., dist));
#ifdef CAMPFIRE
    vec3 toFire = world-u_fire;
    float pulse = .9 + .09*sin(12.*u_time) + .085*sin(17.7*u_time);
    rgb += pulse * vec3(.79,.245,.034) * exp(-.33*dot(toFire,toFire));
#endif
    vec3 colour = mix(nightSky(ray), rgb, fade);
    // Small pockets of denser mist, brightest when backlit along the hill.
    colour += vec3(.036, .059, .078) * low * smoothstep(.31, .81, wisps)
              * smoothstep(3., 13., dist) * fade;
    vec3 closest = u_eye + ray * clamp(dot(-u_eye, ray), 0., dist);
    float halo = exp(-.28 * dot(closest, closest)) * (.10 + .25*wisps);
    // From within the booth there is little haze between the eye and the
    // emitters. Distant silhouettes disappear into the same air as the sky.
    halo *= smoothstep(0., 3., length(u_eye)) * (1. - smoothstep(12., 30., dist));
    return colour + halo * mix(u_left, u_right, smoothstep(-1.5, 1.5, closest.x));
}
