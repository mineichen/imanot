// See `image_uniforms.glsl`, which precedes this.

// In image pixels, pixel (x, y) covers x..x + 1, y..y + 1
out vec2 v_pixel;

void main() {
    // One triangle strip covering the viewport, which is the visible part of
    // the image (the rect of the paint callback)
    vec2 clip = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1)) * 2.0 - 1.0;
    v_pixel = clip * imanot_clip_to_pixel.xy + imanot_clip_to_pixel.zw;
    gl_Position = vec4(clip, 0.0, 1.0);
}
