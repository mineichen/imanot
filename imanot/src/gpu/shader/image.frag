// See `image_uniforms.glsl`, which precedes this. The code of the shader
// (`pixel_color`) follows.

uniform usampler2D imanot_texels;

in vec2 v_pixel;
out vec4 f_color;

// Gamma space RGBA, not premultiplied, defined by the shader
vec4 pixel_color(uvec2 pixel);

// The bits of `element` of `pixel` (of the image, the same place in channels
// of another size) in `channel`, zero-extended
uint imanot_load(uint channel, uvec2 pixel, uint element) {
    uvec4 stored = imanot_channels[channel];
    uvec2 at = pixel;
    if (any(notEqual(stored.xy, imanot_image.xy))) {
        at = min(uvec2(vec2(pixel) * vec2(stored.xy) / vec2(imanot_image.xy)), stored.xy - 1u);
    }
    uint elements = stored.z & 0xffu;
    uint bytes = (stored.z >> 8u) & 0xffu;
    uint byte = ((at.y * stored.x + at.x) * elements + element) * bytes;
    uint texel = byte >> 2u;
    uvec4 t = texelFetch(imanot_texels, ivec2(int(texel % imanot_image.w), int(stored.w + texel / imanot_image.w)), 0);
    // Little endian, as in memory
    if (bytes == 4u) {
        return t.r | (t.g << 8u) | (t.b << 16u) | (t.a << 24u);
    }
    if (bytes == 2u) {
        return (byte & 2u) == 0u ? t.r | (t.g << 8u) : t.b | (t.a << 8u);
    }
    return t[int(byte & 3u)];
}

bool imanot_is_float(uint channel) {
    return (imanot_channels[channel].z & 0x10000u) != 0u;
}

// `false` for NaN and infinite floats of `channel`
bool imanot_is_number(uint channel, uint bits) {
    return !imanot_is_float(channel) || (bits & 0x7f800000u) != 0x7f800000u;
}

float imanot_float_from_bits(uint bits) {
#if __VERSION__ >= 300
    return uintBitsToFloat(bits);
#else
    // GLSL 1.40 has no bit casts
    float sign = (bits & 0x80000000u) != 0u ? -1.0 : 1.0;
    int exponent = int((bits >> 23u) & 0xffu);
    float mantissa = float(bits & 0x7fffffu);
    if (exponent == 0) {
        return sign * mantissa * exp2(-149.0);
    }
    return sign * (mantissa + 8388608.0) * exp2(float(exponent - 150));
#endif
}

// The bits of an element of `channel` as number
float imanot_number(uint channel, uint bits) {
    if (imanot_is_float(channel)) {
        return imanot_float_from_bits(bits);
    }
    return float(bits);
}

vec4 imanot_premultiplied(uvec2 pixel) {
    vec4 color = clamp(pixel_color(pixel), 0.0, 1.0);
    return vec4(color.rgb * color.a, color.a);
}

void main() {
    if (any(lessThan(v_pixel, vec2(0.0))) || any(greaterThanEqual(v_pixel, vec2(imanot_image.xy)))) {
        discard;
    }
    if (imanot_draw.x == 0.0) {
        // Zoomed in: square pixels
        f_color = imanot_premultiplied(uvec2(v_pixel));
    } else {
        // Zoomed out: bilinear between the centers of the pixels around, like
        // egui samples textures
        vec2 position = v_pixel - 0.5;
        vec2 f = fract(position);
        ivec2 origin = ivec2(floor(position));
        ivec2 last = ivec2(imanot_image.xy) - 1;
        vec4 top_left = imanot_premultiplied(uvec2(clamp(origin, ivec2(0), last)));
        vec4 top_right = imanot_premultiplied(uvec2(clamp(origin + ivec2(1, 0), ivec2(0), last)));
        vec4 bottom_left = imanot_premultiplied(uvec2(clamp(origin + ivec2(0, 1), ivec2(0), last)));
        vec4 bottom_right = imanot_premultiplied(uvec2(clamp(origin + ivec2(1, 1), ivec2(0), last)));
        f_color = mix(mix(top_left, top_right, f.x), mix(bottom_left, bottom_right, f.x), f.y);
    }
}
