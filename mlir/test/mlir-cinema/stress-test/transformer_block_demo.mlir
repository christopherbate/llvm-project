// Large end-to-end MLIR Transformer block demo for IRHistoryRecorder & mlir-cinema.
// Includes RMSNorm, Scaled Dot-Product Attention (with 3-pass Softmax),
// SwiGLU Gated MLP, Residual Connections, plus dead/foldable IR for early passes.

#map_2d = affine_map<(d0, d1) -> (d0, d1)>
#map_row = affine_map<(d0, d1) -> (d0)>
#map_col = affine_map<(d0, d1) -> (d1)>
#map_transpose = affine_map<(d0, d1) -> (d1, d0)>

module {
  // Dead private helper removed by symbol-dce.
  func.func private @unused_debug_scratch(%x: tensor<32x64xf32>) -> tensor<32x64xf32> {
    %c0 = arith.constant 0.0 : f32
    %init = tensor.empty() : tensor<32x64xf32>
    %z = linalg.fill ins(%c0 : f32) outs(%init : tensor<32x64xf32>) -> tensor<32x64xf32>
    return %z : tensor<32x64xf32>
  }

  // RMSNorm: y[i, j] = x[i, j] * rsqrt(mean_j(x[i, j]^2) + eps) * weight[j]
  func.func private @rmsnorm_f32(
      %x: tensor<32x64xf32>,
      %weight: tensor<64xf32>) -> tensor<32x64xf32> {
    %c0 = arith.constant 0.0 : f32
    %c0_dup = arith.constant 0.0 : f32
    %zero_fold = arith.addf %c0, %c0_dup : f32
    %inv_n = arith.constant 0.015625 : f32   // 1 / 64
    %eps = arith.constant 1.0e-5 : f32
    %dead_idx = arith.constant 42 : index
    %dead_add = arith.addi %dead_idx, %dead_idx : index

    // 1. Elementwise square.
    %sq_init = tensor.empty() : tensor<32x64xf32>
    %sq = linalg.generic {
      indexing_maps = [#map_2d, #map_2d],
      iterator_types = ["parallel", "parallel"]
    } ins(%x : tensor<32x64xf32>) outs(%sq_init : tensor<32x64xf32>) {
    ^bb0(%in: f32, %out: f32):
      %p = arith.mulf %in, %in : f32
      linalg.yield %p : f32
    } -> tensor<32x64xf32>

    // 2. Row-wise sum of squares.
    %sum_empty = tensor.empty() : tensor<32xf32>
    %sum_init = linalg.fill ins(%zero_fold : f32) outs(%sum_empty : tensor<32xf32>) -> tensor<32xf32>
    %row_sum = linalg.generic {
      indexing_maps = [#map_2d, #map_row],
      iterator_types = ["parallel", "reduction"]
    } ins(%sq : tensor<32x64xf32>) outs(%sum_init : tensor<32xf32>) {
    ^bb0(%in: f32, %acc: f32):
      %s = arith.addf %acc, %in : f32
      linalg.yield %s : f32
    } -> tensor<32xf32>

    // 3. Inverse RMS per row: rsqrt(row_sum * inv_n + eps).
    %inv_rms_init = tensor.empty() : tensor<32xf32>
    %inv_rms = linalg.generic {
      indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
      iterator_types = ["parallel"]
    } ins(%row_sum : tensor<32xf32>) outs(%inv_rms_init : tensor<32xf32>) {
    ^bb0(%s: f32, %out: f32):
      %mean = arith.mulf %s, %inv_n : f32
      %var = arith.addf %mean, %eps : f32
      %r = math.rsqrt %var : f32
      linalg.yield %r : f32
    } -> tensor<32xf32>

    // 4. Normalize and apply learned affine weight.
    %norm_init = tensor.empty() : tensor<32x64xf32>
    %norm = linalg.generic {
      indexing_maps = [#map_2d, #map_row, #map_col, #map_2d],
      iterator_types = ["parallel", "parallel"]
    } ins(%x, %inv_rms, %weight : tensor<32x64xf32>, tensor<32xf32>, tensor<64xf32>)
      outs(%norm_init : tensor<32x64xf32>) {
    ^bb0(%xv: f32, %rv: f32, %wv: f32, %out: f32):
      %scaled = arith.mulf %xv, %rv : f32
      %res = arith.mulf %scaled, %wv : f32
      linalg.yield %res : f32
    } -> tensor<32x64xf32>

    return %norm : tensor<32x64xf32>
  }

  // Scaled Dot-Product Self-Attention: softmax((Q @ K^T) * scale) @ V
  func.func private @scaled_dot_product_attention(
      %Q: tensor<32x64xf32>,
      %K: tensor<32x64xf32>,
      %V: tensor<32x64xf32>) -> tensor<32x64xf32> {
    %c0 = arith.constant 0.0 : f32
    %neg_inf = arith.constant -3.40282347e+38 : f32
    %scale = arith.constant 0.125 : f32      // 1 / sqrt(64)

    // 1. Transpose K: [32, 64] -> [64, 32]
    %kt_init = tensor.empty() : tensor<64x32xf32>
    %KT = linalg.generic {
      indexing_maps = [#map_2d, #map_transpose],
      iterator_types = ["parallel", "parallel"]
    } ins(%K : tensor<32x64xf32>) outs(%kt_init : tensor<64x32xf32>) {
    ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
    } -> tensor<64x32xf32>

    // 2. Scores = Q @ K^T: [32, 32]
    %scores_empty = tensor.empty() : tensor<32x32xf32>
    %scores_zero = linalg.fill ins(%c0 : f32) outs(%scores_empty : tensor<32x32xf32>) -> tensor<32x32xf32>
    %raw_scores = linalg.matmul
      ins(%Q, %KT : tensor<32x64xf32>, tensor<64x32xf32>)
      outs(%scores_zero : tensor<32x32xf32>) -> tensor<32x32xf32>

    // 3. Scale scores by 1 / sqrt(d)
    %scaled_init = tensor.empty() : tensor<32x32xf32>
    %scaled = linalg.generic {
      indexing_maps = [#map_2d, #map_2d],
      iterator_types = ["parallel", "parallel"]
    } ins(%raw_scores : tensor<32x32xf32>) outs(%scaled_init : tensor<32x32xf32>) {
    ^bb0(%s: f32, %out: f32):
      %v = arith.mulf %s, %scale : f32
      linalg.yield %v : f32
    } -> tensor<32x32xf32>

    // 4. Numerically stable Softmax: row max -> exp(x - max) -> row sum -> div
    %max_empty = tensor.empty() : tensor<32xf32>
    %max_init = linalg.fill ins(%neg_inf : f32) outs(%max_empty : tensor<32xf32>) -> tensor<32xf32>
    %row_max = linalg.generic {
      indexing_maps = [#map_2d, #map_row],
      iterator_types = ["parallel", "reduction"]
    } ins(%scaled : tensor<32x32xf32>) outs(%max_init : tensor<32xf32>) {
    ^bb0(%s: f32, %acc: f32):
      %m = arith.maximumf %s, %acc : f32
      linalg.yield %m : f32
    } -> tensor<32xf32>

    %exp_init = tensor.empty() : tensor<32x32xf32>
    %exps = linalg.generic {
      indexing_maps = [#map_2d, #map_row, #map_2d],
      iterator_types = ["parallel", "parallel"]
    } ins(%scaled, %row_max : tensor<32x32xf32>, tensor<32xf32>)
      outs(%exp_init : tensor<32x32xf32>) {
    ^bb0(%s: f32, %m: f32, %out: f32):
      %shifted = arith.subf %s, %m : f32
      %e = math.exp %shifted : f32
      linalg.yield %e : f32
    } -> tensor<32x32xf32>

    %esum_empty = tensor.empty() : tensor<32xf32>
    %esum_init = linalg.fill ins(%c0 : f32) outs(%esum_empty : tensor<32xf32>) -> tensor<32xf32>
    %row_esum = linalg.generic {
      indexing_maps = [#map_2d, #map_row],
      iterator_types = ["parallel", "reduction"]
    } ins(%exps : tensor<32x32xf32>) outs(%esum_init : tensor<32xf32>) {
    ^bb0(%e: f32, %acc: f32):
      %s = arith.addf %acc, %e : f32
      linalg.yield %s : f32
    } -> tensor<32xf32>

    %probs_init = tensor.empty() : tensor<32x32xf32>
    %probs = linalg.generic {
      indexing_maps = [#map_2d, #map_row, #map_2d],
      iterator_types = ["parallel", "parallel"]
    } ins(%exps, %row_esum : tensor<32x32xf32>, tensor<32xf32>)
      outs(%probs_init : tensor<32x32xf32>) {
    ^bb0(%e: f32, %denom: f32, %out: f32):
      %p = arith.divf %e, %denom : f32
      linalg.yield %p : f32
    } -> tensor<32x32xf32>

    // 5. Context = Probs @ V: [32, 64]
    %ctx_empty = tensor.empty() : tensor<32x64xf32>
    %ctx_zero = linalg.fill ins(%c0 : f32) outs(%ctx_empty : tensor<32x64xf32>) -> tensor<32x64xf32>
    %ctx = linalg.matmul
      ins(%probs, %V : tensor<32x32xf32>, tensor<32x64xf32>)
      outs(%ctx_zero : tensor<32x64xf32>) -> tensor<32x64xf32>
    return %ctx : tensor<32x64xf32>
  }

  // SwiGLU Feed-Forward Block: (silu(X @ W_gate) * (X @ W_up)) @ W_down + bias
  func.func private @swiglu_mlp(
      %x: tensor<32x64xf32>,
      %W_gate: tensor<64x128xf32>,
      %W_up: tensor<64x128xf32>,
      %W_down: tensor<128x64xf32>,
      %bias: tensor<64xf32>) -> tensor<32x64xf32> {
    %c0 = arith.constant 0.0 : f32
    %c1 = arith.constant 1.0 : f32
    %redundant = arith.mulf %c0, %c1 : f32

    %gate_empty = tensor.empty() : tensor<32x128xf32>
    %gate_init = linalg.fill ins(%redundant : f32) outs(%gate_empty : tensor<32x128xf32>) -> tensor<32x128xf32>
    %gate = linalg.matmul
      ins(%x, %W_gate : tensor<32x64xf32>, tensor<64x128xf32>)
      outs(%gate_init : tensor<32x128xf32>) -> tensor<32x128xf32>

    %up_empty = tensor.empty() : tensor<32x128xf32>
    %up_init = linalg.fill ins(%c0 : f32) outs(%up_empty : tensor<32x128xf32>) -> tensor<32x128xf32>
    %up = linalg.matmul
      ins(%x, %W_up : tensor<32x64xf32>, tensor<64x128xf32>)
      outs(%up_init : tensor<32x128xf32>) -> tensor<32x128xf32>

    // SiLU(gate) * up = (gate / (1 + exp(-gate))) * up
    %act_init = tensor.empty() : tensor<32x128xf32>
    %act = linalg.generic {
      indexing_maps = [#map_2d, #map_2d, #map_2d],
      iterator_types = ["parallel", "parallel"]
    } ins(%gate, %up : tensor<32x128xf32>, tensor<32x128xf32>)
      outs(%act_init : tensor<32x128xf32>) {
    ^bb0(%g: f32, %u: f32, %out: f32):
      %neg_g = arith.negf %g : f32
      %exp_ng = math.exp %neg_g : f32
      %denom = arith.addf %c1, %exp_ng : f32
      %sig = arith.divf %c1, %denom : f32
      %silu = arith.mulf %g, %sig : f32
      %prod = arith.mulf %silu, %u : f32
      linalg.yield %prod : f32
    } -> tensor<32x128xf32>

    %down_empty = tensor.empty() : tensor<32x64xf32>
    %down_init = linalg.fill ins(%c0 : f32) outs(%down_empty : tensor<32x64xf32>) -> tensor<32x64xf32>
    %down = linalg.matmul
      ins(%act, %W_down : tensor<32x128xf32>, tensor<128x64xf32>)
      outs(%down_init : tensor<32x64xf32>) -> tensor<32x64xf32>

    %biased_init = tensor.empty() : tensor<32x64xf32>
    %biased = linalg.generic {
      indexing_maps = [#map_2d, #map_col, #map_2d],
      iterator_types = ["parallel", "parallel"]
    } ins(%down, %bias : tensor<32x64xf32>, tensor<64xf32>)
      outs(%biased_init : tensor<32x64xf32>) {
    ^bb0(%d: f32, %b: f32, %out: f32):
      %s = arith.addf %d, %b : f32
      linalg.yield %s : f32
    } -> tensor<32x64xf32>

    return %biased : tensor<32x64xf32>
  }

  // Full Pre-Norm Transformer Block:
  //   h = x + Attention(RMSNorm(x))
  //   y = h + SwiGLU(RMSNorm(h))
  func.func @transformer_block(
      %x: tensor<32x64xf32>,
      %norm1_w: tensor<64xf32>,
      %Wq: tensor<64x64xf32>,
      %Wk: tensor<64x64xf32>,
      %Wv: tensor<64x64xf32>,
      %Wo: tensor<64x64xf32>,
      %norm2_w: tensor<64xf32>,
      %W_gate: tensor<64x128xf32>,
      %W_up: tensor<64x128xf32>,
      %W_down: tensor<128x64xf32>,
      %mlp_bias: tensor<64xf32>) -> tensor<32x64xf32> {
    %c0 = arith.constant 0.0 : f32

    // Pre-attention RMSNorm
    %xn1 = func.call @rmsnorm_f32(%x, %norm1_w)
        : (tensor<32x64xf32>, tensor<64xf32>) -> tensor<32x64xf32>

    // Q, K, V projections
    %q_empty = tensor.empty() : tensor<32x64xf32>
    %q_init = linalg.fill ins(%c0 : f32) outs(%q_empty : tensor<32x64xf32>) -> tensor<32x64xf32>
    %Q = linalg.matmul ins(%xn1, %Wq : tensor<32x64xf32>, tensor<64x64xf32>)
                       outs(%q_init : tensor<32x64xf32>) -> tensor<32x64xf32>

    %k_empty = tensor.empty() : tensor<32x64xf32>
    %k_init = linalg.fill ins(%c0 : f32) outs(%k_empty : tensor<32x64xf32>) -> tensor<32x64xf32>
    %K = linalg.matmul ins(%xn1, %Wk : tensor<32x64xf32>, tensor<64x64xf32>)
                       outs(%k_init : tensor<32x64xf32>) -> tensor<32x64xf32>

    %v_empty = tensor.empty() : tensor<32x64xf32>
    %v_init = linalg.fill ins(%c0 : f32) outs(%v_empty : tensor<32x64xf32>) -> tensor<32x64xf32>
    %V = linalg.matmul ins(%xn1, %Wv : tensor<32x64xf32>, tensor<64x64xf32>)
                       outs(%v_init : tensor<32x64xf32>) -> tensor<32x64xf32>

    // Attention + output projection
    %attn_ctx = func.call @scaled_dot_product_attention(%Q, %K, %V)
        : (tensor<32x64xf32>, tensor<32x64xf32>, tensor<32x64xf32>) -> tensor<32x64xf32>

    %o_empty = tensor.empty() : tensor<32x64xf32>
    %o_init = linalg.fill ins(%c0 : f32) outs(%o_empty : tensor<32x64xf32>) -> tensor<32x64xf32>
    %attn_out = linalg.matmul ins(%attn_ctx, %Wo : tensor<32x64xf32>, tensor<64x64xf32>)
                              outs(%o_init : tensor<32x64xf32>) -> tensor<32x64xf32>

    // Residual add 1
    %h_init = tensor.empty() : tensor<32x64xf32>
    %h = linalg.generic {
      indexing_maps = [#map_2d, #map_2d, #map_2d],
      iterator_types = ["parallel", "parallel"]
    } ins(%x, %attn_out : tensor<32x64xf32>, tensor<32x64xf32>)
      outs(%h_init : tensor<32x64xf32>) {
    ^bb0(%a: f32, %b: f32, %out: f32):
      %s = arith.addf %a, %b : f32
      linalg.yield %s : f32
    } -> tensor<32x64xf32>

    // Pre-MLP RMSNorm + SwiGLU MLP
    %hn2 = func.call @rmsnorm_f32(%h, %norm2_w)
        : (tensor<32x64xf32>, tensor<64xf32>) -> tensor<32x64xf32>
    %mlp_out = func.call @swiglu_mlp(%hn2, %W_gate, %W_up, %W_down, %mlp_bias)
        : (tensor<32x64xf32>, tensor<64x128xf32>, tensor<64x128xf32>,
           tensor<128x64xf32>, tensor<64xf32>) -> tensor<32x64xf32>

    // Residual add 2
    %y_init = tensor.empty() : tensor<32x64xf32>
    %y = linalg.generic {
      indexing_maps = [#map_2d, #map_2d, #map_2d],
      iterator_types = ["parallel", "parallel"]
    } ins(%h, %mlp_out : tensor<32x64xf32>, tensor<32x64xf32>)
      outs(%y_init : tensor<32x64xf32>) {
    ^bb0(%a: f32, %b: f32, %out: f32):
      %s = arith.addf %a, %b : f32
      linalg.yield %s : f32
    } -> tensor<32x64xf32>

    return %y : tensor<32x64xf32>
  }
}
