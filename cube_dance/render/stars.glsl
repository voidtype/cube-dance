in vec3 starlight;
out vec4 result;
void main() {
    vec2 p = gl_PointCoord - .5;
    float d = dot(p,p);
    result = vec4(starlight * (exp(-24.*d) + .11*exp(-9.*d)), 1.);
}
