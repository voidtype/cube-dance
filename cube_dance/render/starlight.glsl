// Shared vertex function. Direction only, no camera translation or parallax.
out vec3 starlight;
void star(vec3 dir, float magnitude, float kelvin, mat4 view, mat4 proj, float pixels) {
    vec4 p = proj * vec4(mat3(view)*dir,1.);
    gl_Position = p.xyww;
    float bright = clamp((6.5-magnitude)/7.,0.,1.);
    vec3 hue = mix(vec3(1.,.69,.45),vec3(1.),smoothstep(3000.,6500.,kelvin));
    hue = mix(hue,vec3(.65,.79,1.),smoothstep(6500.,16000.,kelvin));
    starlight = hue*(.12+1.10*pow(bright,1.35))*smoothstep(.015,.33,dir.y);
    gl_PointSize = pixels*(2.25 + 3.8*bright*bright);
}
