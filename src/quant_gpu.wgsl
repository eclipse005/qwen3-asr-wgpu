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
    workgroupBarrier();
    for (var step = 32u; step > 0u; step >>= 1u) {
        if (lane < step) { maxima[lane] = max(maxima[lane], maxima[lane + step]); }
        workgroupBarrier();
    }
    let a = (wg.y * groups() + wg.x) * 17u;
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
