// `RgbShader`, see `gpu/shader.rs`. Keep in sync with `rgb.glsl`.

// `LimitUniforms`: (value - offset) * scale is shown, clamped to 0..1
struct Limits {
    offset: f32,
    scale: f32,
}

@group(1) @binding(0) var<uniform> limits: Limits;

fn pixel_color(pixel: vec2<u32>) -> vec4<f32> {
    let bits = vec3<u32>(imanot_load(0u, pixel, 0u), imanot_load(0u, pixel, 1u), imanot_load(0u, pixel, 2u));
    if !imanot_is_number(0u, bits.r) || !imanot_is_number(0u, bits.g) || !imanot_is_number(0u, bits.b) {
        return vec4<f32>(0.0);
    }
    let rgb = vec3<f32>(imanot_number(0u, bits.r), imanot_number(0u, bits.g), imanot_number(0u, bits.b));
    return vec4<f32>(clamp((rgb - limits.offset) * limits.scale, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
