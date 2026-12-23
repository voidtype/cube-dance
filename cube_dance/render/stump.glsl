uniform sampler2D u_image;
in float v_response;
in vec3 v_n;
in vec2 v_uv;
in vec3 v_color;
in vec3 v_pos;
out vec4 f_color;
void main() {
    vec3 n = normalize(v_n);
    if (!gl_FrontFacing) n = -n;
    float diff = max(dot(n, normalize(vec3(-0.5, 0.6, 0.3))), 0.0);
    vec3 paint = texture(u_image, v_uv).rgb * v_color;
    float mask = v_response;
    if (mask < 0.) {
        // The photographed bark has some colour of its own. Suppress dull
        // russets, retaining bright orange and the cyan and magenta strokes.
        float peak = max(paint.r,max(paint.g,paint.b));
        float chroma = peak-min(paint.r,min(paint.g,paint.b));
        mask = smoothstep(.05,.16,chroma)*smoothstep(.12,.32,chroma/max(peak,.001));
        if (paint.r >= paint.g && paint.g >= paint.b)
            mask *= mix(.10,1.,smoothstep(.30,.50,chroma));
        mask *= 1.-smoothstep(.29,.47,abs(v_uv.x-.5));
    }
    vec3 c = paint * (.028+.047*diff);
    vec3 uv = paint * vec3(.88,.62,1.46) * (.72+.28*diff);
    c += min(vec3(.92),uv*mask*1.22);
    c += paint * vec3(.13,.058,.023) * smoothstep(.45,1.,-n.y);
    f_color = vec4(air(c, v_pos), 1.0);
}
