uniform sampler2D u_leaf;
in vec3 v_pos;
in vec2 v_uv;
in float v_shade;
out vec4 f_color;
void main() {
    float leaf = texture(u_leaf, v_uv).r;
    if (leaf < .33) discard;
    float mottling = cloud(v_pos.xy*5.0 + v_pos.z);
    vec3 c = vec3(.021, .052, .051) * v_shade * (.3 + 1.1*mottling) * (.5 + v_uv.y);
    f_color = vec4(air(c, v_pos), 1.0);
}
