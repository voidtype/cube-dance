in vec3 v_pos;
in vec2 v_uv;
uniform sampler2D u_image;
out vec4 f_color;
void main(){
    vec3 paper=texture(u_image,v_uv).rgb;
    float wash=.53+.29*(1.-v_uv.y)+.08*cos(v_uv.x*19.);
    wash*=1.-.43*smoothstep(3.,10.,distance(v_pos,u_eye));
    float grain=fract(sin(dot(floor(v_uv*vec2(1800.,1080.)),vec2(127.1,311.7)))*43758.5453);
    vec3 c=paper*vec3(1.,.94,.86)*wash*(.945+.11*grain);
    f_color=vec4(air(c,v_pos),1.);
}
