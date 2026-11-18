// Images drawn by an `ImageShader`, see `gpu/image.rs`. Keep in sync with
// `image.wgsl`. Declared in both stages, the `#version` line is prepended at
// runtime.

layout(std140) uniform ImageUniforms {
    // Clip space -> image pixel: pixel = clip * xy + zw
    vec4 imanot_clip_to_pixel;
    // Width and height of the image (its first channel), channels, width of
    // the texture in texels
    uvec4 imanot_image;
    // x: 1.0 to filter bilinear (zoomed out), 0.0 for the nearest pixel
    vec4 imanot_draw;
    // Of each channel: width, height, format (elements per pixel, bytes per
    // element << 8, 1 << 16 for floats) and the texture row its bytes start
    // at, four bytes per texel
    uvec4 imanot_channels[4];
};
