// `GrayShader`, see `gpu/shader.rs`. Keep in sync with `gray.wgsl`.

// `LimitUniforms`: (value - offset) * scale is shown, clamped to 0..1
layout(std140) uniform ShaderUniforms {
    float limits_offset;
    float limits_scale;
};

vec4 pixel_color(uvec2 pixel) {
    uint bits = imanot_load(0u, pixel, 0u);
    if (!imanot_is_number(0u, bits)) {
        return vec4(0.0);
    }
    float gray = clamp((imanot_number(0u, bits) - limits_offset) * limits_scale, 0.0, 1.0);
    return vec4(vec3(gray), 1.0);
}
