// `GrayShader`, see `gpu/shader.rs`. Keep in sync with `gray.glsl`.

// `LimitUniforms`: (value - offset) * scale is shown, clamped to 0..1
struct Limits {
    offset: f32,
    scale: f32,
}

@group(1) @binding(0) var<uniform> limits: Limits;

fn pixel_color(pixel: vec2<u32>) -> vec4<f32> {
    let bits = imanot_load(0u, pixel, 0u);
    if !imanot_is_number(0u, bits) {
        return vec4<f32>(0.0);
    }
    let gray = clamp((imanot_number(0u, bits) - limits.offset) * limits.scale, 0.0, 1.0);
    return vec4<f32>(vec3<f32>(gray), 1.0);
}
