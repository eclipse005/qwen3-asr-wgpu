// N16-K64-Kquad-Nlane-I8LE, shared with quant.rs.
// Activations occupy one scale and 16 signed packed quads per input group.
struct Shape { m: u32, n: u32, k: u32, residual: u32 };
@group(0) @binding(0) var<storage, read> input: array<u32>;
@group(0) @binding(1) var<storage, read_write> a8: array<u32>;
@group(0) @binding(2) var<storage, read> w8: array<u32>;
@group(0) @binding(3) var<storage, read> w_scale: array<f32>;
@group(0) @binding(4) var<storage, read_write> output: array<u32>;
@group(0) @binding(5) var<uniform> shape: Shape;

var<workgroup> values: array<f32, 64>;
var<workgroup> maxima: array<f32, 64>;

fn groups() -> u32 { return (shape.k + 63u) / 64u; }
fn byte_code(x: f32, scale: f32) -> u32 {
    let q = x / scale;
    // Equivalent to Rust round(): halfway values go away from zero.
    let i = i32(sign(q) * min(floor(abs(q) + 0.5), 127.0));
    return bitcast<u32>(i) & 255u;
}

// All 64 lanes call this after filling values/maxima.
fn store_a8_group(a: u32, lane: u32) {
    workgroupBarrier();
    for (var step = 32u; step > 0u; step >>= 1u) {
        if (lane < step) { maxima[lane] = max(maxima[lane], maxima[lane + step]); }
        workgroupBarrier();
    }
    let mx = maxima[0];
    let scale = select(max(mx / 127.0, 1.17549435e-38), 1.0, mx == 0.0);
    if (lane == 0u) { a8[a] = bitcast<u32>(scale); }
    if (lane < 16u) {
        let at = 4u * lane;
        a8[a + 1u + lane] = byte_code(values[at], scale)
            | (byte_code(values[at + 1u], scale) << 8u)
            | (byte_code(values[at + 2u], scale) << 16u)
            | (byte_code(values[at + 3u], scale) << 24u);
    }
}

@compute @workgroup_size(64)
fn prepare(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let col = 64u * wg.x + lane;
    var x = 0.0;
    if (col < shape.k) {
        let at = wg.y * shape.k + col;
        let pair = unpack2x16float(input[at / 2u]);
        x = pair[at & 1u];
    }
    values[lane] = x;
    maxima[lane] = abs(x);
    store_a8_group((wg.y * groups() + wg.x) * 17u, lane);
}

// Exact f32 std::f32::consts::LOG2_E, as used by silu_mul_split.
const QWEN_LOG2E: f32 = 0x1.715476p0;

// A decode row's gate/up halves are already rounded FP16 by the projection.
@group(0) @binding(7) var<storage, read> gate_up: array<u32>;
var<workgroup> rounded_silu: array<u32, 32>;

@compute @workgroup_size(64)
fn prepare_silu_m1(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    if (lane < 32u) {
        let word = wg.x * 32u + lane;
        var packed = 0u;
        let half_width = shape.k / 2u;
        if (word < half_width) {
            let gv = unpack2x16float(gate_up[word]);
            let uv = unpack2x16float(gate_up[half_width + word]);
            // Match silu_mul_split, including the FP16 rounding before A8
            // observes the values. Do not quantize the unrounded SiLU result.
            let sx = 1.0 / (1.0 + exp2(-gv.x * QWEN_LOG2E));
            let sy = 1.0 / (1.0 + exp2(-gv.y * QWEN_LOG2E));
            packed = pack2x16float(vec2<f32>(gv.x * sx * uv.x, gv.y * sy * uv.y));
        }
        rounded_silu[lane] = packed;
    }
    // Publish the actual half-word bits to other lanes. A direct
    // unpack(pack(v)) can be folded to v by shader compilers.
    workgroupBarrier();
    let pair = unpack2x16float(rounded_silu[lane / 2u]);
    let x = pair[lane & 1u];
    values[lane] = x;
    maxima[lane] = abs(x);
    store_a8_group(wg.x * 17u, lane);
}

// Keep the builtin in a function so Metal lowering never duplicates packed
// casts for a reused argument. The portable backend lowering is still a dot.
fn integer_dot(x: u32, y: u32) -> i32 { return dot4I8Packed(x, y); }

@compute @workgroup_size(8, 8)
fn product(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) id: vec3<u32>) {
    let decode = shape.m == 1u;
    let tile = select(wg.x, wg.x * 8u + id.y, decode);
    let row = select(wg.y * 8u + id.y, 0u, decode);
    let lane = id.x * 2u;
    let col = tile * 16u + lane;
    if (row >= shape.m || col >= shape.n) { return; }
    var acc = vec2<f32>(0.0);
    let ng = groups();
    for (var g = 0u; g < ng; g++) {
        let a = (row * ng + g) * 17u;
        let w = tile * ng + g;
        var d = vec2<i32>(0);
        for (var j = 0u; j < 16u; j++) {
            let x = a8[a + 1u + j];
            let i = (w * 16u + j) * 16u + lane;
            d += vec2<i32>(integer_dot(x, w8[i]), integer_dot(x, w8[i + 1u]));
        }
        let sa = bitcast<f32>(a8[a]);
        let s = w * 16u + lane;
        acc = fma(vec2<f32>(d), sa * vec2<f32>(w_scale[s], w_scale[s + 1u]), acc);
    }
    let pos = (row * shape.n + col) / 2u;
    if (shape.residual != 0u) { acc += unpack2x16float(output[pos]); }
    output[pos] = pack2x16float(acc);
}

// B1: one workgroup per N16 tile, rather than eight tiles with one K
// scan per output pair. Each y lane owns distinct K64 groups; the x
// lanes read neighboring packed weight words. Keep the original ordered
// FP32 scale/FMA epilogue so extra parallelism does not change rounding.
// Maximum supported K64 group count is mirrored in quant_gpu.rs.
const DECODE_K_GROUPS: u32 = 96u;
var<workgroup> partial: array<vec2<i32>, DECODE_K_GROUPS * 8u>;

@compute @workgroup_size(8, 8)
fn product_m1(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) id: vec3<u32>) {
    let lane = id.x * 2u;
    let col = wg.x * 16u + lane;
    let ng = groups();
    if (col < shape.n) {
        for (var g = id.y; g < ng; g += 8u) {
            let a = g * 17u;
            let w = wg.x * ng + g;
            var d = vec2<i32>(0);
            for (var j = 0u; j < 16u; j++) {
                let x = a8[a + 1u + j];
                let i = (w * 16u + j) * 16u + lane;
                d += vec2<i32>(integer_dot(x, w8[i]), integer_dot(x, w8[i + 1u]));
            }
            partial[g * 8u + id.x] = d;
        }
    }
    // Include all lanes, even in a partial N or K tile.
    workgroupBarrier();
    if (id.y != 0u || col >= shape.n) { return; }

    var acc = vec2<f32>(0.0);
    for (var g = 0u; g < ng; g++) {
        let sa = bitcast<f32>(a8[g * 17u]);
        let s = (wg.x * ng + g) * 16u + lane;
        acc = fma(vec2<f32>(partial[g * 8u + id.x]),
                  sa * vec2<f32>(w_scale[s], w_scale[s + 1u]), acc);
    }
    let pos = col / 2u;
    if (shape.residual != 0u) { acc += unpack2x16float(output[pos]); }
    output[pos] = pack2x16float(acc);
}

// Deep K (e.g. the down projection): use one half of the stored N16 tile
// per group. More output groups and twice the K lanes expose parallel work
// when N is small. Stage the scale product alongside the exact integer dot
// (a 64-term 8-bit dot fits exactly in f32). N8 keeps the two arrays' worth of
// state within the same 6 KiB as the N16 kernel.
var<workgroup> deep_partial: array<vec2<f32>, DECODE_K_GROUPS * 8u>;

@compute @workgroup_size(8, 16)
fn product_m1_deep(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) id: vec3<u32>) {
    let tile = wg.x / 2u;
    let first = (wg.x & 1u) * 8u;
    let ng = groups();
    if (wg.x * 8u + id.x < shape.n) {
        let lane = first + id.x;
        for (var g = id.y; g < ng; g += 16u) {
            let a = g * 17u;
            let w = tile * ng + g;
            let sa = bitcast<f32>(a8[a]);
            let sw = w_scale[w * 16u + lane];
            var d = 0i;
            for (var j = 0u; j < 16u; j++) {
                d += integer_dot(a8[a + 1u + j], w8[(w * 16u + j) * 16u + lane]);
            }
            deep_partial[g * 8u + id.x] = vec2<f32>(f32(d), sa * sw);
        }
    }
    workgroupBarrier();

    let pair = id.x * 2u;
    let col = wg.x * 8u + pair;
    if (id.y != 0u || pair >= 8u || col >= shape.n) { return; }
    // Both halves of any valid packed output word are within N. Keep the
    // original left-to-right FMA chain, and the unchanged residual/FP16
    // epilogue. No global scale loads remain in this dependent loop.
    var acc = vec2<f32>(0.0);
    for (var g = 0u; g < ng; g++) {
        let off = g * 8u + pair;
        let lo = deep_partial[off];
        let hi = deep_partial[off + 1u];
        acc = fma(vec2<f32>(lo.x, hi.x), vec2<f32>(lo.y, hi.y), acc);
    }
    let pos = col / 2u;
    if (shape.residual != 0u) { acc += unpack2x16float(output[pos]); }
    output[pos] = pack2x16float(acc);
}

// Prefill: 32 rows x 64 output channels, with a 4 x 4 register tile per
// invocation. Binding 6 is the SAME packed weight buffer as binding 2, viewed
// as four adjacent channels; only one view is bound for each entry point.
@group(0) @binding(6) var<storage, read> packed_w4: array<vec4<u32>>;

// Each activation vector spans four rows. The 17th slot holds their scales
// and gives successive rows a non-power-of-two stride. Weight vectors span
// four output channels; a K64 group consists of 16 packed signed-byte quads.
var<workgroup> block_a: array<vec4<u32>, 8 * 17>;
var<workgroup> block_w: array<vec4<u32>, 16 * 16>;
var<workgroup> block_scale: array<vec4<f32>, 16>;

fn load_a4(base: vec4<u32>, offset: u32) -> vec4<u32> {
    return vec4<u32>(a8[base.x + offset], a8[base.y + offset],
                     a8[base.z + offset], a8[base.w + offset]);
}

fn dot4cols(a: u32, w: vec4<u32>) -> vec4<i32> {
    return vec4<i32>(integer_dot(a, w.x), integer_dot(a, w.y),
                     integer_dot(a, w.z), integer_dot(a, w.w));
}

fn write4(row: u32, col: u32, v: vec4<f32>) {
    if (row >= shape.m || col >= shape.n) { return; }
    let pos = (row * shape.n + col) / 2u;
    var lo = v.xy;
    if (shape.residual != 0u) { lo += unpack2x16float(output[pos]); }
    output[pos] = pack2x16float(lo);
    if (col + 2u < shape.n) {
        var hi = v.zw;
        if (shape.residual != 0u) { hi += unpack2x16float(output[pos + 1u]); }
        output[pos + 1u] = pack2x16float(hi);
    }
}

@compute @workgroup_size(16, 8)
fn product_prefill(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) id: vec3<u32>) {
    let row = wg.y * 32u + id.y * 4u;
    let col = wg.x * 64u + id.x * 4u;
    let ng = groups();
    // Clamp only reads belonging to masked outputs. Every invocation must
    // participate in both barriers, including the final partial M/N tile.
    let rows = min(vec4<u32>(row) + vec4<u32>(0u, 1u, 2u, 3u), vec4<u32>(shape.m - 1u));
    let base = rows * (ng * 17u);
    let tile = min(col / 16u, (shape.n - 1u) / 16u);
    let lane = id.x % 4u;
    let a = id.y * 17u;
    var c0 = vec4<f32>(0.0);
    var c1 = vec4<f32>(0.0);
    var c2 = vec4<f32>(0.0);
    var c3 = vec4<f32>(0.0);
    for (var g = 0u; g < ng; g++) {
        let w = tile * ng + g;
        if (g > 0u) { workgroupBarrier(); }
        block_a[a + id.x] = load_a4(base, g * 17u + 1u + id.x);
        if (id.x == 0u) { block_a[a + 16u] = load_a4(base, g * 17u); }
        let wi = w * 64u + id.y * 4u + lane;
        block_w[id.y * 16u + id.x] = packed_w4[wi];
        block_w[(id.y + 8u) * 16u + id.x] = packed_w4[wi + 32u];
        if (id.y == 0u) {
            let s = w * 16u + lane * 4u;
            block_scale[id.x] = vec4<f32>(w_scale[s], w_scale[s + 1u], w_scale[s + 2u], w_scale[s + 3u]);
        }
        workgroupBarrier();

        // Reuse each weight across all 32 rows and each activation across
        // all 64 columns. Keep the K64 integer dots and ordered FP32 FMAs.
        var d0 = vec4<i32>(0);
        var d1 = vec4<i32>(0);
        var d2 = vec4<i32>(0);
        var d3 = vec4<i32>(0);
        for (var j = 0u; j < 16u; j++) {
            let x = block_a[a + j];
            let v = block_w[j * 16u + id.x];
            d0 += dot4cols(x.x, v);
            d1 += dot4cols(x.y, v);
            d2 += dot4cols(x.z, v);
            d3 += dot4cols(x.w, v);
        }
        let sa = bitcast<vec4<f32>>(block_a[a + 16u]);
        let sw = block_scale[id.x];
        c0 = fma(vec4<f32>(d0), sa.x * sw, c0);
        c1 = fma(vec4<f32>(d1), sa.y * sw, c1);
        c2 = fma(vec4<f32>(d2), sa.z * sw, c2);
        c3 = fma(vec4<f32>(d3), sa.w * sw, c3);
    }
    write4(row, col, c0);
    write4(row + 1u, col, c1);
    write4(row + 2u, col, c2);
    write4(row + 3u, col, c3);
}
