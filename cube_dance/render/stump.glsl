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
    // Separate fluorescent pigment from the photographed grey base. Only
    // the strongest marks cross the bloom threshold, preserving fine ink.
    float hi = max(paint.r,max(paint.g,paint.b));
    float lo = min(paint.r,min(paint.g,paint.b));
    vec3 pigment = (paint-lo)/max(.06,hi-lo);
    vec3 dye = vec3(pigment.r+.08*pigment.b, .92*pigment.g,
                    pigment.b+.42*pigment.r+.12*pigment.g);
    vec3 uv = mix(vec3(.46,.36,1.),dye,smoothstep(.035,.22,hi-lo));
    float emission = mask * hi * (1.62+.28*diff);
    c += uv * min(1.16,emission) + .11*paint*mask;
    c += paint * vec3(.13,.058,.023) * smoothstep(.45,1.,-n.y);
    // The reflectance curve is independent of viewing distance. Roll off
    // overexposed pigment while keeping the luminance of fine brushwork.
    float peak = max(.001,max(c.r,max(c.g,c.b)));
    float shoulder = .53 + .47 * (1. - exp(-2.12 * max(peak-.53,0.)));
    vec3 detail = c * min(1., shoulder / peak) * (.86 + .14 * hi);
    float coverage = 1.;
#ifdef STUMP_BLOOM
    // This is an opaque draw. The post-process reads alpha as scatter strength.
    // Distant, subpixel strokes need a halo. Close strokes stay crisp.
    vec3 delta = u_eye-v_pos;
    float d2 = dot(delta,delta);
    float edge = smoothstep(.04,.34,fwidth(peak));
    float halo = .04 + .96 * d2 / (d2 + 15.);
    float scatter = mix(halo, 1., .13*edge);
    coverage = .98 * scatter * smoothstep(.56,1.12,peak);
#endif
    f_color = vec4(air(detail, v_pos), coverage);
}
