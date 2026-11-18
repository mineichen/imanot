// `RgbShader`, see `gpu/shader.rs`. Keep in sync with `rgb.wgsl`.

// `LimitUniforms`: (value - offset) * scale is shown, clamped to 0..1
layout(std140) uniform ShaderUniforms {
    float limits_offset;
    float limits_scale;
};

vec4 pixel_color(uvec2 pixel) {
    uvec3 bits = uvec3(imanot_load(0u, pixel, 0u), imanot_load(0u, pixel, 1u), imanot_load(0u, pixel, 2u));
    if (!imanot_is_number(0u, bits.r) || !imanot_is_number(0u, bits.g) || !imanot_is_number(0u, bits.b)) {
        return vec4(0.0);
    }
    vec3 rgb = vec3(imanot_number(0u, bits.r), imanot_number(0u, bits.g), imanot_number(0u, bits.b));
    return vec4(clamp((rgb - limits_offset) * limits_scale, 0.0, 1.0), 1.0);
}
