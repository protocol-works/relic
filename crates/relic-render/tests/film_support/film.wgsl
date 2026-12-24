// A black-and-white film as a colour hook: grey everywhere, but for a few soft spheres that keep
// their colour. What `Film::values` packs:
//   [0]: grey, number of patches, grain, contrast. No grey means no film.
//   [1]: tint.
//   [2 + 2 i]: centre and radius of patch i.
//   [3 + 2 i]: 1 / the distance over which it fades, and its strength.
const color_hook_luma = vec3<f32>(0.2126, 0.7152, 0.0722);

// `x`: how much colour is taken away. `y`: what the grain multiplies the grey by.
fn color_hook_at(p: vec3<f32>) -> vec4<f32> {
    let head = color_hook_data.values[0];
    if (head.x <= 0.0) { return vec4<f32>(0.0, 1.0, 0.0, 0.0); }
    var kept = 0.0;
    var lost = 0.0;
    for (var i = 0u; i < u32(head.y); i = i + 1u) {
        let sphere = color_hook_data.values[2u + 2u * i];
        let edge = color_hook_data.values[3u + 2u * i];
        let t = clamp((sphere.w - distance(p, sphere.xyz)) * edge.x, 0.0, 1.0);
        let weight = edge.y * t * t * (3.0 - 2.0 * t);
        kept = max(kept, weight);
        lost = max(lost, -weight);
    }
    return vec4<f32>(head.x * (1.0 - kept * (1.0 - lost)), color_hook_grain(p, head.z), 0.0, 0.0);
}

fn color_hook(rgb: vec3<f32>, at: vec4<f32>) -> vec3<f32> {
    if (at.x <= 0.0) { return rgb; }
    var luma = max(dot(rgb, color_hook_luma), 0.0);
    let contrast = color_hook_data.values[0].w;
    if (contrast != 1.0) { luma = 0.18 * pow(luma / 0.18, contrast); }
    return mix(rgb, color_hook_data.values[1].xyz * (luma * at.y), at.x);
}

fn color_hook_grain(p: vec3<f32>, strength: f32) -> f32 {
    if (strength <= 0.0) { return 1.0; }
    let fade = 1.0 - smoothstep(1.0, 5.0, distance(p, color_hook_data.eye.xyz));
    if (fade <= 0.0) { return 1.0; }
    // Cells of 4 mm on axes turned away from the world's, so that no floor or wall lies on a cell
    // boundary, where rounding would make it flicker.
    let q = vec3<f32>(
        dot(p, vec3<f32>(0.36, 0.48, -0.8)),
        dot(p, vec3<f32>(-0.8, 0.6, 0.0)),
        dot(p, vec3<f32>(0.48, 0.64, 0.6)),
    ) * 250.0;
    let cell = bitcast<vec3<u32>>(vec3<i32>(floor(q)));
    var h = (cell.x * 73856093u) ^ (cell.y * 19349663u) ^ (cell.z * 83492791u);
    h = (h ^ (h >> 13u)) * 1274126177u;
    h = h ^ (h >> 16u);
    return 1.0 + (f32(h & 0xffffu) / 65535.0 - 0.5) * 0.4 * strength * fade;
}
