in float v_bark;
in vec3 v_n;
in vec3 v_pos;
in vec3 v_color;
out vec4 f_color;
void main() {
    vec3 n = normalize(v_n);
    float top = max(dot(n, normalize(vec3(-.28,.9,.46))),0.);
    vec2 uv = vec2(v_pos.x, v_pos.y - .55*v_pos.z);
    float bark = cloud(uv*vec2(8.,135.) + 2.*cloud(uv*5.));
    float fleck = cloud(uv*98.);
    float moss = smoothstep(.0,.12,v_color.g-v_color.r);
    float fissure = cloud(uv*vec2(12.,210.) + 3.*cloud(uv*vec2(3.,25.)));
    float grit = cloud(uv*344.);
    float textureLight = mix(.15+1.31*bark,.21+1.32*fleck,moss) * (.48+.83*grit);
    textureLight *= mix(.22,1.,smoothstep(.12,.39,fissure+.09*moss));
    textureLight = mix(.84 + .32*fleck, textureLight, v_bark);
    vec3 bounce = mix(u_left,u_right,smoothstep(-1.,1.,v_pos.x));
    vec3 light = vec3(.54,.46,.39) + .11 * bounce;
    vec3 colour = v_color * light * (.55+.69*top) * textureLight;
    f_color = vec4(air(colour,v_pos),1.);
}
