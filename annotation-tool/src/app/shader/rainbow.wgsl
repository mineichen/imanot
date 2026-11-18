// `RainbowShader`, see `rainbow.rs`. Keep in sync with `rainbow.glsl`.

// `RainbowUniforms`
struct Rainbow {
    // The value of hue 0
    low: f32,
    // Turns of the hue circle per value
    turns: f32,
    // The one shown
    channel: u32,
}

@group(1) @binding(0) var<uniform> rainbow: Rainbow;

// Fully saturated and bright, hue in 0..1 (red, green, blue, red)
fn hue_to_rgb(hue: f32) -> vec3<f32> {
    let channels = fract(vec3<f32>(hue) + vec3<f32>(0.0, 2.0, 1.0) / 3.0);
    return clamp(abs(channels * 6.0 - 3.0) - 1.0, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn pixel_color(pixel: vec2<u32>) -> vec4<f32> {
    let bits = imanot_load(rainbow.channel, pixel, 0u);
    if !imanot_is_number(rainbow.channel, bits) {
        return vec4<f32>(0.0);
    }
    let turns = (imanot_number(rainbow.channel, bits) - rainbow.low) * rainbow.turns;
    return vec4<f32>(hue_to_rgb(fract(turns)), 1.0);
}
