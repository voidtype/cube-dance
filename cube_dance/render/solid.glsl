in vec3 v_n;
in vec3 v_color;
in vec3 v_pos;
out vec4 f_color;
uniform float u_ambient;
void main() {
    vec3 n = normalize(v_n);
    float diff = max(dot(n, normalize(vec3(-.65, .65, -.4))), 0.0);
    float rim = pow(max(0., 1.0 - abs(dot(n, normalize(u_eye - v_pos)))), 3.);
    vec3 c = v_color * (u_ambient*.76 + .39*diff + .28*rim) * vec3(.72,.8,1.);
    if (max(v_color.r, max(v_color.g, v_color.b)) > 1.0) {
        f_color = vec4(v_color,1.);
        return;
    }
    if (length(v_pos.xz) > 4.0) {
        vec2 bark = vec2(v_pos.x*2. + v_pos.z, v_pos.y*.23);
        float grain = cloud(bark*5.) + .6*cloud(bark*20.);
        c *= .30 + .70*grain;
        c += vec3(.11,.14,.16) * pow(diff, 3.) * grain;
        vec2 offset = v_pos.xz - vec2(-1.63,-6.3);
        float uplight = exp(-dot(offset, offset)*.68 - .056*pow(abs(v_pos.y-2.),2.));
        c += boardLight(v_pos) * vec3(.62,.58,.52) * grain * (.35 + .65*max(0.,n.z));
        c += vec3(.46,.43,.23) * uplight * grain * max(0.,n.z);
    }
    f_color = vec4(air(c, v_pos), 1.0);
}
