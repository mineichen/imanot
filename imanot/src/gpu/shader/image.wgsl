// Images drawn by an `ImageShader`, see `gpu/image.rs`. Keep in sync with
// `image_uniforms.glsl`, `image.vert` and `image.frag`. The code of the shader
// (`pixel_color`) follows.

struct ImageUniforms {
    // Clip space -> image pixel: pixel = clip * xy + zw
    clip_to_pixel: vec4<f32>,
    // Width and height of the image (its first channel), channels, width of
    // the texture in texels
    image: vec4<u32>,
    // x: 1.0 to filter bilinear (zoomed out), 0.0 for the nearest pixel
    draw: vec4<f32>,
    // Of each channel: width, height, format (elements per pixel, bytes per
    // element << 8, 1 << 16 for floats) and the texture row its bytes start
    // at, four bytes per texel
    channels: array<vec4<u32>, 4>,
}

@group(0) @binding(0) var<uniform> imanot: ImageUniforms;
@group(0) @binding(1) var imanot_texels: texture_2d<u32>;

// The bits of `element` of `pixel` (of the image, the same place in channels
// of another size) in `channel`, zero-extended
fn imanot_load(channel: u32, pixel: vec2<u32>, element: u32) -> u32 {
    let stored = imanot.channels[channel];
    var at = pixel;
    if any(stored.xy != imanot.image.xy) {
        at = min(vec2<u32>(vec2<f32>(pixel) * vec2<f32>(stored.xy) / vec2<f32>(imanot.image.xy)), stored.xy - 1u);
    }
    let elements = stored.z & 0xffu;
    let bytes = (stored.z >> 8u) & 0xffu;
    let byte = ((at.y * stored.x + at.x) * elements + element) * bytes;
    let texel = byte >> 2u;
    let t = textureLoad(imanot_texels, vec2<u32>(texel % imanot.image.w, stored.w + texel / imanot.image.w), 0);
    // Little endian, as in memory
    if bytes == 4u {
        return t.r | (t.g << 8u) | (t.b << 16u) | (t.a << 24u);
    }
    if bytes == 2u {
        return select(t.b | (t.a << 8u), t.r | (t.g << 8u), (byte & 2u) == 0u);
    }
    return t[byte & 3u];
}

fn imanot_is_float(channel: u32) -> bool {
    return (imanot.channels[channel].z & 0x10000u) != 0u;
}

// `false` for NaN and infinite floats of `channel`
fn imanot_is_number(channel: u32, bits: u32) -> bool {
    return !imanot_is_float(channel) || (bits & 0x7f800000u) != 0x7f800000u;
}

// The bits of an element of `channel` as number
fn imanot_number(channel: u32, bits: u32) -> f32 {
    if imanot_is_float(channel) {
        return bitcast<f32>(bits);
    }
    return f32(bits);
}

fn imanot_premultiplied(pixel: vec2<u32>) -> vec4<f32> {
    let color = clamp(pixel_color(pixel), vec4<f32>(0.0), vec4<f32>(1.0));
    return vec4<f32>(color.rgb * color.a, color.a);
}

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    // In image pixels, pixel (x, y) covers x..x + 1, y..y + 1
    @location(0) pixel: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vertex: u32) -> VertexOutput {
    // One triangle strip covering the viewport, which is the visible part of
    // the image (the rect of the paint callback)
    let clip = vec2<f32>(f32(vertex & 1u), f32(vertex >> 1u)) * 2.0 - 1.0;
    var output: VertexOutput;
    output.position = vec4<f32>(clip, 0.0, 1.0);
    output.pixel = clip * imanot.clip_to_pixel.xy + imanot.clip_to_pixel.zw;
    return output;
}

// Premultiplied, in gamma space like everything egui draws
fn image_color(position: vec2<f32>) -> vec4<f32> {
    let size = vec2<f32>(imanot.image.xy);
    if any(position < vec2<f32>(0.0)) || any(position >= size) {
        discard;
    }
    if imanot.draw.x == 0.0 {
        // Zoomed in: square pixels
        return imanot_premultiplied(vec2<u32>(position));
    }
    // Zoomed out: bilinear between the centers of the pixels around, like
    // egui samples textures
    let centered = position - 0.5;
    let f = fract(centered);
    let origin = vec2<i32>(floor(centered));
    let last = vec2<i32>(imanot.image.xy) - 1;
    let top_left = imanot_premultiplied(vec2<u32>(clamp(origin, vec2<i32>(0), last)));
    let top_right = imanot_premultiplied(vec2<u32>(clamp(origin + vec2<i32>(1, 0), vec2<i32>(0), last)));
    let bottom_left = imanot_premultiplied(vec2<u32>(clamp(origin + vec2<i32>(0, 1), vec2<i32>(0), last)));
    let bottom_right = imanot_premultiplied(vec2<u32>(clamp(origin + vec2<i32>(1, 1), vec2<i32>(0), last)));
    return mix(mix(top_left, top_right, f.x), mix(bottom_left, bottom_right, f.x), f.y);
}

@fragment
fn fs_main_gamma_framebuffer(input: VertexOutput) -> @location(0) vec4<f32> {
    return image_color(input.pixel);
}

// For sRGB render targets, which convert to gamma themselves (as egui does).
// Blending then happens in linear space, like for egui's own shapes.
@fragment
fn fs_main_linear_framebuffer(input: VertexOutput) -> @location(0) vec4<f32> {
    let color = image_color(input.pixel);
    let cutoff = color.rgb < vec3<f32>(0.04045);
    let lower = color.rgb / vec3<f32>(12.92);
    let higher = pow((color.rgb + vec3<f32>(0.055)) / vec3<f32>(1.055), vec3<f32>(2.4));
    return vec4<f32>(select(higher, lower, cutoff), color.a);
}
