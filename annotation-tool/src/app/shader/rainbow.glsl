// `RainbowShader`, see `rainbow.rs`. Keep in sync with `rainbow.wgsl`.

// `RainbowUniforms`
layout(std140) uniform ShaderUniforms {
    // The value of hue 0
    float rainbow_low;
    // Turns of the hue circle per value
    float rainbow_turns;
    // The one shown
    uint rainbow_channel;
};

// Fully saturated and bright, hue in 0..1 (red, green, blue, red)
vec3 hue_to_rgb(float hue) {
    return clamp(abs(fract(hue + vec3(0.0, 2.0, 1.0) / 3.0) * 6.0 - 3.0) - 1.0, 0.0, 1.0);
}

vec4 pixel_color(uvec2 pixel) {
    uint bits = imanot_load(rainbow_channel, pixel, 0u);
    if (!imanot_is_number(rainbow_channel, bits)) {
        return vec4(0.0);
    }
    float turns = (imanot_number(rainbow_channel, bits) - rainbow_low) * rainbow_turns;
    return vec4(hue_to_rgb(fract(turns)), 1.0);
}
