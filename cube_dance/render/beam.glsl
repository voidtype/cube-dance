in vec3 v_pos;
in vec3 energy;
in float reach;
uniform sampler2D u_noise;
uniform float u_time;
out vec4 result;
void main(){
    vec2 q = v_pos.xy + vec2(.37,-.45)*v_pos.z + vec2(.06,.035)*u_time;
    float haze = texture(u_noise,q*.021).r*.46 + texture(u_noise,q*.066).r*.22;
    float fade = (1.-smoothstep(.07,1.,reach))/(1.+reach*4.);
    result=vec4(energy*(.57+haze)*fade,0.);
}
