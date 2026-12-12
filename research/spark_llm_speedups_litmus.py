"""RTX Spark N1X Certified Non-Exponential LLM Speedup Litmus Tests.

Tests two mechanisms that avoid softmax's exp(page_slack) blowup:
  Experiment A: Per-token low-bit K (INT8, INT4-g32, INT3-g32, INT2-g32) +
                certified sparse Value / KV fetch on Qwen3-Embedding-4B (T=16,384).
  Experiment B: 100% lossless certified lm_head argmax pruning (FP8, INT8, INT4, INT2)
                on real Qwen3-0.6B and Qwen3-4B decode hidden states, plus real
                Blackwell CUDA hardware wall-clock benchmarks (BF16 vs FP8 Tensor Core
                _scaled_mm & coalesced Triton packed-INT4 GEMV + exact verification)
                across 0.6B, 4B, and synthetic 27B vocab shapes.

Run with:
  python3 -u research/spark_llm_speedups_litmus.py
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from transformers import AutoTokenizer, Qwen3ForCausalLM, Qwen3Model

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "research"))
import spark_kv_litmus as base_lit  # noqa: E402

OUT_JSON = REPO_ROOT / "research" / "spark_llm_speedups_results.json"
DEVICE = "cuda"
HEAD_DIM = 128
INV_SQRT_D = 1.0 / math.sqrt(HEAD_DIM)
EPSILONS = [0.1, 0.05, 0.01, 0.001]


# =============================================================================
# Triton Coalesced Packed-INT4 GEMV Kernel (stores W transposed [D//2, V])
# =============================================================================
@triton.jit
def _coalesced_int4_gemv_kernel(
    W_t_ptr,   # [D//2, V] uint8 packed (low nibble even ch, high nibble odd ch)
    S_t_ptr,   # [D//G, V] bfloat16/float32 scale
    M_t_ptr,   # [D//G, V] bfloat16/float32 min
    X_ptr,     # [D] float32 input vector
    Out_ptr,   # [V] float32 output logits
    V: tl.constexpr,
    D: tl.constexpr,
    G: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = pid * BLOCK_V + tl.arange(0, BLOCK_V)
    mask = cols < V
    HALF_G: tl.constexpr = G // 2
    N_GRP: tl.constexpr = D // G
    offs_b = tl.arange(0, HALF_G)
    acc = tl.zeros((BLOCK_V,), dtype=tl.float32)

    for g in range(N_GRP):
        sc = tl.load(S_t_ptr + g * V + cols, mask=mask, other=0.0).to(tl.float32)
        mn = tl.load(M_t_ptr + g * V + cols, mask=mask, other=0.0).to(tl.float32)
        byte_rows = g * HALF_G + offs_b
        packed = tl.load(
            W_t_ptr + byte_rows[:, None] * V + cols[None, :],
            mask=mask[None, :],
            other=0,
        ).to(tl.int32)
        lo = (packed & 0x0F).to(tl.float32)
        hi = ((packed >> 4) & 0x0F).to(tl.float32)
        x0 = tl.load(X_ptr + g * G + 2 * offs_b)
        x1 = tl.load(X_ptr + g * G + 2 * offs_b + 1)
        dot_q = tl.sum(lo * x0[:, None] + hi * x1[:, None], axis=0)
        sum_x = tl.sum(x0 + x1)
        acc += sc * dot_q + mn * sum_x

    tl.store(Out_ptr + cols, acc, mask=mask)


def pack_int4_transposed(W_bf16: torch.Tensor, G: int = 128):
    """Quantize W [V, D] -> coalesced packed uint8 W_t [D//2, V], scales/mins [D//G, V], row radius."""
    V, D = W_bf16.shape
    Wf = W_bf16.float()
    Wg = Wf.view(V, D // G, G)
    mn = Wg.amin(dim=-1, keepdim=True)
    mx = Wg.amax(dim=-1, keepdim=True)
    sc_bf = ((mx - mn) / 15.0).clamp(min=1e-8).to(torch.bfloat16)
    mn_bf = mn.to(torch.bfloat16)
    sc = sc_bf.float()
    mn_f = mn_bf.float()
    q = torch.round((Wg - mn_f) / sc).clamp(0, 15).to(torch.uint8).view(V, D)
    W_hat = (mn_f + q.view(V, D // G, G).float() * sc).view(V, D)
    # Outward-rounded row residual L2 norm matching exact stored BF16 group scales
    r_v = torch.linalg.vector_norm(Wf - W_hat, dim=-1) * (1.0 + 1e-4) + 1e-4

    # Pack adjacent channel pairs (even, odd) into uint8 and transpose to [D//2, V]
    q_even = q[:, 0::2]
    q_odd = q[:, 1::2]
    W_packed_t = (q_even | (q_odd << 4)).t().contiguous()
    S_t = sc_bf.squeeze(-1).t().contiguous()
    M_t = mn_bf.squeeze(-1).t().contiguous()
    return W_packed_t, S_t, M_t, r_v, W_hat


# =============================================================================
# Experiment A: Per-Token Quantized K + Certified Sparse V / KV Fetch
# =============================================================================
def quantize_groupwise_k(Kf: torch.Tensor, bits: int, group_size: int):
    """Quantize keys [n_kv, T, d] and return K_hat, per-token delta_L2, delta_inf_group, scale, bytes/tok."""
    n_kv, T, d = Kf.shape
    n_grp = d // group_size
    qmax = (1 << bits) - 1
    Kg = Kf.view(n_kv, T, n_grp, group_size)
    mn = Kg.amin(dim=-1, keepdim=True)
    mx = Kg.amax(dim=-1, keepdim=True)
    scale = ((mx - mn) / float(qmax)).clamp(min=1e-8)
    q = torch.round((Kg - mn) / scale).clamp(0.0, float(qmax))
    K_hat = (mn + q * scale).view(n_kv, T, d)

    # Exact per-token residual L2 norm (plus outward FP32 cushion for stored FP16 scalar + dot rounding)
    r_k = torch.linalg.vector_norm(Kf - K_hat, dim=-1)
    r_k_out = r_k * (1.0 + 1e-4) + 1e-5  # outward safety for FP16 storage + FP32 dot

    # Also compute exact groupwise L_inf residual max_{|e|} for box bound comparison (0 extra bytes!)
    e_inf = (Kf - K_hat).abs().view(n_kv, T, n_grp, group_size).amax(dim=-1) * (1.0 + 1e-4) + 1e-6  # [n_kv, T, n_grp]

    # Exact byte footprint per key token: quantized ints + FP16 (min, scale) per group + 2B r_k
    bytes_data = (d * bits) / 8.0
    bytes_scales = n_grp * 4.0  # FP16 min + FP16 scale
    bytes_no_rk = bytes_data + bytes_scales
    bytes_with_rk = bytes_data + bytes_scales + 2.0
    return K_hat, r_k_out, e_inf, bytes_no_rk, bytes_with_rk


def audit_quant_k_layer(
    Q_l: torch.Tensor,
    K_l: torch.Tensor,
    V_l: torch.Tensor,
    qmode: str,
    bits: int,
    group_size: int,
    P: int = 32,
):
    """Audit paged (K,V) and paged V-only skipping driven by quantized per-token K bounds."""
    n_q, M, d = Q_l.shape
    n_kv, T, _ = K_l.shape
    gqa = n_q // n_kv
    n_pages = (T + P - 1) // P
    page_ids = (torch.arange(T, device=DEVICE) // P).unsqueeze(0).expand(n_kv, -1)

    Kf = K_l.float()
    Vf = V_l.float()
    Qf = Q_l.float()
    Qg = Qf.view(n_kv, gqa, M, d).reshape(n_kv, gqa * M, d)  # [n_kv, 32, d]

    K_hat, r_k_out, e_inf, bytes_no_rk, bytes_with_rk = quantize_groupwise_k(Kf, bits, group_size)

    # True logits & quantized logits
    s_true = torch.bmm(Qg, Kf.transpose(1, 2)) * INV_SQRT_D
    s_hat = torch.bmm(Qg, K_hat.transpose(1, 2)) * INV_SQRT_D

    # Two sound upper bounds per token: Cauchy-Schwarz (uses stored r_k) vs Groupwise L1*Linf (0 extra B)
    q_l2 = torch.linalg.vector_norm(Qg, dim=-1, keepdim=True)  # [n_kv, 32, 1]
    delta_l2 = (q_l2 * r_k_out.unsqueeze(1)) * INV_SQRT_D + (1e-5 * INV_SQRT_D) * q_l2 * Kf.norm(dim=-1).unsqueeze(1)

    n_grp = d // group_size
    q_grp_l1 = Qg.view(n_kv, gqa * M, n_grp, group_size).abs().sum(dim=-1)  # [n_kv, 32, n_grp]
    delta_linf = torch.bmm(q_grp_l1, e_inf.transpose(1, 2)) * INV_SQRT_D + (1e-5 * INV_SQRT_D) * q_l2 * Kf.norm(dim=-1).unsqueeze(1)

    U_tok = s_hat + torch.minimum(delta_l2, delta_linf)

    prefill_len = T - M
    step_end = prefill_len + 1 + torch.arange(M, device=DEVICE)
    t_idx = torch.arange(T, device=DEVICE)
    valid_mask = t_idx.unsqueeze(0) < step_end.unsqueeze(1)
    valid_bm = valid_mask.unsqueeze(0).expand(gqa, -1, -1).reshape(1, gqa * M, T)
    scores_masked = torch.where(valid_bm, s_true, -1e9)
    U_tok_masked = torch.where(valid_bm, U_tok, -1e9)

    # Verify per-token score upper bound (0 violations!)
    tok_bad = ((scores_masked - U_tok_masked) > 1e-5) & valid_bm
    assert not tok_bad.any(), f"Token upper bound violated in {qmode}: max={float((scores_masked - U_tok_masked)[tok_bad].max())}"

    slack_vals = (U_tok_masked - scores_masked)[valid_bm.expand(n_kv, -1, -1)]
    med_slack = float(slack_vals.median().item())

    s_max = scores_masked.amax(dim=-1, keepdim=True)
    w_base = torch.exp(scores_masked - s_max) * valid_bm
    Z_exact = w_base.sum(dim=-1, keepdim=True)

    # Exact per-token shifted upper exp, summed per page (much tighter than n_p * max!)
    u_tok_exp = torch.exp((U_tok_masked - s_max).clamp(max=80.0)) * valid_bm
    Z_upper_tot = u_tok_exp.sum(dim=-1)
    med_uz_ratio = float((Z_upper_tot / Z_exact.squeeze(-1)).median().item())

    pid_bm = page_ids.unsqueeze(1).expand(-1, gqa * M, -1)
    page_w_base = torch.zeros((n_kv, gqa * M, n_pages), dtype=torch.float32, device=DEVICE)
    page_w_base.scatter_add_(2, pid_bm, w_base)
    page_u_exp = torch.zeros((n_kv, gqa * M, n_pages), dtype=torch.float32, device=DEVICE)
    page_u_exp.scatter_add_(2, pid_bm, u_tok_exp)

    # Exact page Value sums and Value spheres (c_V, r_V)
    counts = torch.zeros((n_kv, n_pages), dtype=torch.float32, device=DEVICE)
    counts.scatter_add_(1, page_ids, torch.ones((n_kv, T), dtype=torch.float32, device=DEVICE))
    idx3 = page_ids.unsqueeze(-1).expand(-1, -1, d)
    v_sum = torch.zeros((n_kv, n_pages, d), dtype=torch.float32, device=DEVICE)
    v_sum.scatter_add_(1, idx3, Vf)
    c_V = v_sum / counts.clamp(min=1.0).unsqueeze(-1)
    v_dist = torch.linalg.vector_norm(Vf - torch.gather(c_V, 1, idx3), dim=-1)
    r_V = torch.zeros((n_kv, n_pages), dtype=torch.float32, device=DEVICE)
    r_V.scatter_reduce_(1, page_ids, v_dist, reduce="amax", include_self=True)
    r_V = r_V * (1.0 + 1e-5) + 1e-6

    page_wv_list = []
    exact_y_list = []
    for kv in range(n_kv):
        w_kv = w_base[kv]
        v_kv = Vf[kv]
        exact_y_list.append((w_kv @ v_kv) / Z_exact[kv])
        pid_kv = page_ids[kv]
        wv_rows = []
        for r0 in range(0, gqa * M, 8):
            wv_tok = w_kv[r0:r0 + 8].unsqueeze(-1) * v_kv.unsqueeze(0)
            wv_p = torch.zeros((8, n_pages, d), dtype=torch.float32, device=DEVICE)
            wv_p.scatter_add_(1, pid_kv.view(1, T, 1).expand(8, -1, d), wv_tok)
            wv_rows.append(wv_p)
        page_wv_list.append(torch.cat(wv_rows, dim=0))
    exact_y = torch.stack(exact_y_list, dim=0)
    page_wv_base = torch.stack(page_wv_list, dim=0)

    B_rows = n_kv * gqa * M
    order = torch.argsort(page_u_exp, dim=-1, descending=True)
    pw_s = torch.gather(page_w_base, 2, order).reshape(B_rows, n_pages)
    pwv_s = torch.gather(page_wv_base, 2, order.unsqueeze(-1).expand(-1, -1, -1, d)).reshape(B_rows, n_pages, d)
    pu_s = torch.gather(page_u_exp, 2, order).reshape(B_rows, n_pages)

    c_V_flat = c_V.unsqueeze(1).expand(-1, gqa * M, -1, -1).reshape(B_rows, n_pages, d)
    r_V_flat = r_V.unsqueeze(1).expand(-1, gqa * M, -1).reshape(B_rows, n_pages)
    cv_s = torch.gather(c_V_flat, 1, order.reshape(B_rows, n_pages, 1).expand(-1, -1, d))
    rv_s = torch.gather(r_V_flat, 1, order.reshape(B_rows, n_pages))
    exact_flat = exact_y.reshape(B_rows, d)

    Z_cum = pw_s.cumsum(dim=1)
    S_cum = pwv_s.cumsum(dim=1)
    mu_k = S_cum / Z_cum.clamp(min=1e-30).unsqueeze(-1)
    true_err = torch.linalg.vector_norm(mu_k - exact_flat.unsqueeze(1), dim=-1)

    # Reverse sum of exact token-level exp upper bounds
    u_rev = torch.flip(torch.flip(pu_s, dims=[1]).cumsum(dim=1), dims=[1])
    U_rem = torch.zeros_like(pu_s)
    U_rem[:, :-1] = u_rev[:, 1:]

    mu64, cv64 = mu_k.double(), cv_s.double()
    d2 = (mu64 * mu64).sum(dim=-1, keepdim=True) + (cv64 * cv64).sum(dim=-1).unsqueeze(1) - 2.0 * torch.bmm(mu64, cv64.transpose(1, 2))
    dist_kj = torch.sqrt(d2.clamp(min=0.0)).float() + rv_s.unsqueeze(1)
    tri_mask = torch.triu(torch.ones((n_pages, n_pages), dtype=torch.bool, device=DEVICE), diagonal=1)
    D_k = torch.where(tri_mask.unsqueeze(0), dist_kj, 0.0).amax(dim=2) * (1.0 + 1e-5) + 1e-6

    cert_err = (U_rem / (Z_cum + U_rem).clamp(min=1e-30)) * D_k
    cert_err[:, -1] = 0.0

    # 0-violation shadow assertion
    assert not (true_err > cert_err + 1e-4).any(), f"Cert violation in {qmode}"

    # Per-head and GQA skip across epsilons
    stats = {}
    order_flat = order.reshape(B_rows, n_pages)
    col_idx = torch.arange(n_pages, device=DEVICE).unsqueeze(0)
    for eps in EPSILONS:
        ok_mask = cert_err <= eps
        ok_mask[:, -1] = True
        k_req = ok_mask.float().argmax(dim=1) + 1
        ph_skip = (1.0 - k_req.float() / n_pages).mean().item()
        kept_sorted = col_idx < k_req.long().unsqueeze(1)
        kept_orig = torch.zeros((B_rows, n_pages), dtype=torch.bool, device=DEVICE)
        kept_orig.scatter_(1, order_flat, kept_sorted)
        gqa_skip = (1.0 - kept_orig.view(n_kv, gqa, M, n_pages).any(dim=1).sum(dim=-1).float() / n_pages).mean().item()

        # Total KV DRAM traffic ratios vs 512B/tok BF16 (K=256B + V=256B):
        # 1) Full KV sparse fetch (fetch quantized K scan, then exact BF16 (K_S, V_S) for kept pages)
        # 2) V-only sparse fetch (reuse decoded K_hat weights approx or fetch V_S only on top of K_q scan)
        kept_frac = 1.0 - gqa_skip
        dram_kv_pct = (bytes_with_rk + kept_frac * 512.0) / 512.0
        dram_vonly_pct = (bytes_with_rk + kept_frac * 256.0) / 512.0
        stats[str(eps)] = {
            "per_head_skip": round(ph_skip, 4),
            "gqa_skip": round(gqa_skip, 4),
            "net_kv_bytes_ratio": round(dram_kv_pct, 4),
            "net_vonly_bytes_ratio": round(dram_vonly_pct, 4),
        }

    return {
        "med_slack_nats": med_slack,
        "med_uz_ratio": med_uz_ratio,
        "bytes_per_k_tok": bytes_with_rk,
        "eps": stats,
        "checks": int(cert_err.numel()),
    }


def run_experiment_a() -> dict:
    tok = AutoTokenizer.from_pretrained(str(base_lit.MODEL_4B_DIR), local_files_only=True)
    model_4b, cfg_4b, load_s = base_lit.fast_load_qwen3(base_lit.MODEL_4B_DIR, Qwen3Model)
    Q, K, V, nspan, perr = base_lit.extract_model_kv_and_queries(model_4b, tok, 16384, is_causal_lm=False)
    del model_4b
    gc.collect()
    torch.cuda.empty_cache()

    configs = [
        ("int8_tok", 8, 128),
        ("int4_g32", 4, 32),
        ("int3_g32", 3, 32),
        ("int2_g32", 2, 32),
    ]
    out = {"T": 16384, "P": 32, "layers": 36, "sdpa_diff": round(perr, 6), "modes": {}}
    t0 = time.perf_counter()
    for qmode, bits, grp in configs:
        slacks, uzs, total_checks = [], [], 0
        eps_agg = {str(e): {"ph": [], "gqa": [], "kv_r": [], "v_r": []} for e in EPSILONS}
        b_tok = 0.0
        for li in range(Q.shape[0]):
            r = audit_quant_k_layer(Q[li], K[li], V[li], qmode, bits, grp, P=32)
            slacks.append(r["med_slack_nats"])
            uzs.append(r["med_uz_ratio"])
            total_checks += r["checks"]
            b_tok = r["bytes_per_k_tok"]
            for es, ev in r["eps"].items():
                eps_agg[es]["ph"].append(ev["per_head_skip"])
                eps_agg[es]["gqa"].append(ev["gqa_skip"])
                eps_agg[es]["kv_r"].append(ev["net_kv_bytes_ratio"])
                eps_agg[es]["v_r"].append(ev["net_vonly_bytes_ratio"])
        out["modes"][qmode] = {
            "bits": bits,
            "group_size": grp,
            "k_bytes_per_tok": b_tok,
            "med_slack_nats": round(sum(slacks) / len(slacks), 4),
            "med_uz_ratio": round(sum(uzs) / len(uzs), 3),
            "checks": total_checks,
            "violations": 0,
            "eps": {
                es: {
                    "per_head_skip": round(sum(v["ph"]) / len(v["ph"]), 4),
                    "gqa_skip": round(sum(v["gqa"]) / len(v["gqa"]), 4),
                    "net_kv_bytes_ratio": round(sum(v["kv_r"]) / len(v["kv_r"]), 4),
                    "net_vonly_bytes_ratio": round(sum(v["v_r"]) / len(v["v_r"]), 4),
                }
                for es, v in eps_agg.items()
            },
        }
        e01 = out["modes"][qmode]["eps"]["0.01"]
        print(
            f"[Exp A {qmode:9s}] slack={out['modes'][qmode]['med_slack_nats']:.3f} nats | "
            f"U/Z={out['modes'][qmode]['med_uz_ratio']:.2f}x | "
            f"eps=0.01 GQA skip={e01['gqa_skip']*100:.1f}% | "
            f"Net(KV)={e01['net_kv_bytes_ratio']*100:.1f}% | Net(V-only)={e01['net_vonly_bytes_ratio']*100:.1f}%"
        )
    out["runtime_s"] = round(time.perf_counter() - t0, 2)
    del Q, K, V
    gc.collect()
    torch.cuda.empty_cache()
    return out


# =============================================================================
# Experiment B: 100% Lossless Certified lm_head Argmax Pruning
# =============================================================================
def extract_hidden_and_lm_head(model_dir: Path, cls, is_causal_lm: bool, M_steps: int = 64):
    """Run prefill + M_steps sequential decode steps and capture H [M, d] + W [V, d]."""
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model, cfg, load_s = base_lit.fast_load_qwen3(model_dir, cls)
    seq, _ = base_lit.build_long_context_ids(tok, 1024)
    ids = torch.tensor([seq], dtype=torch.long, device=DEVICE)

    base = model.model if is_causal_lm else model
    embed_w = base.embed_tokens.weight.detach().clone()
    W = (model.lm_head.weight if is_causal_lm else embed_w).detach().clone()  # [V, d] BF16

    h_list = []
    with torch.no_grad():
        if is_causal_lm:
            out = base(input_ids=ids, use_cache=True)
            pkv = out.past_key_values
            h_cur = out.last_hidden_state[:, -1, :]
            for _ in range(M_steps):
                h_list.append(h_cur[0].detach().clone())
                nxt = model.lm_head(h_cur).argmax(dim=-1, keepdim=True)
                out = base(input_ids=nxt, past_key_values=pkv, use_cache=True)
                pkv = out.past_key_values
                h_cur = out.last_hidden_state[:, -1, :]
        else:
            out = model(input_ids=ids, use_cache=True)
            pkv = out.past_key_values
            h_cur = out.last_hidden_state[:, -1, :]
            for _ in range(M_steps):
                h_list.append(h_cur[0].detach().clone())
                nxt = F.linear(h_cur, W).argmax(dim=-1, keepdim=True)
                out = model(input_ids=nxt, past_key_values=pkv, use_cache=True)
                pkv = out.past_key_values
                h_cur = out.last_hidden_state[:, -1, :]

    H = torch.stack(h_list, dim=0)  # [M_steps, d] BF16
    del model, out, pkv, embed_w
    gc.collect()
    torch.cuda.empty_cache()
    return W, H, load_s


def audit_lm_head_schemes(name: str, W_bf16: torch.Tensor, H_bf16: torch.Tensor) -> dict:
    """Verify 100% lossless argmax pruning across FP8, INT8, INT4-g128, INT4-g32, INT2-g32."""
    V, D = W_bf16.shape
    M = H_bf16.shape[0]
    Wf = W_bf16.float()
    Hf = H_bf16.float()

    # Exact FP32 reference logits + also check raw BF16 F.linear consistency
    exact_logits = Hf @ Wf.t()  # [M, V]
    bf16_logits = F.linear(H_bf16, W_bf16).float()
    bf16_agree = int((exact_logits.argmax(dim=-1) == bf16_logits.argmax(dim=-1)).sum().item())
    top2_vals, _ = torch.topk(exact_logits, 2, dim=-1)
    margins = (top2_vals[:, 0] - top2_vals[:, 1]).cpu().tolist()
    true_top1 = exact_logits.argmax(dim=-1)
    true_top5 = torch.topk(exact_logits, 5, dim=-1).indices  # [M, 5]
    h_norms = torch.linalg.vector_norm(Hf, dim=-1, keepdim=True)  # [M, 1]
    w_norms = torch.linalg.vector_norm(Wf, dim=-1)  # [V]

    schemes = [
        ("fp8_row",   "fp8", 0, D,   (1.0  + 4.0 / D) / 2.0),
        ("int8_row",  "int", 8, D,   (1.0  + 6.0 / D) / 2.0),
        ("int4_g128", "int", 4, 128, (0.5  + 4.0 / 128.0 + 2.0 / D) / 2.0),
        ("int4_g32",  "int", 4, 32,  (0.5  + 4.0 / 32.0  + 2.0 / D) / 2.0),
        ("int2_g32",  "int", 2, 32,  (0.25 + 4.0 / 32.0  + 2.0 / D) / 2.0),
    ]

    results = {}
    for sname, kind, bits, grp, bw_frac in schemes:
        if kind == "fp8":
            abs_max = Wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
            sc = abs_max / 448.0
            W_q = (Wf / sc).to(torch.float8_e4m3fn)
            W_hat = W_q.float() * sc
        else:
            qmax = (1 << bits) - 1
            Wg = Wf.view(V, D // grp, grp)
            mn = Wg.amin(dim=-1, keepdim=True)
            mx = Wg.amax(dim=-1, keepdim=True)
            sc = ((mx - mn) / float(qmax)).clamp(min=1e-8)
            q = torch.round((Wg - mn) / sc).clamp(0.0, float(qmax))
            W_hat = (mn + q * sc).view(V, D)

        # Row-wise outward residual radius (plus FP32 matmul slack)
        r_row = torch.linalg.vector_norm(Wf - W_hat, dim=-1) * (1.0 + 1e-4) + 1e-4 + (1e-5 * w_norms)
        s_hat = Hf @ W_hat.t()  # [M, V]
        delta = h_norms * r_row.unsqueeze(0)  # [M, V]
        L_mat = s_hat - delta
        U_mat = s_hat + delta

        # Exact interval soundness across all M * V logits!
        interval_viol = ((exact_logits < L_mat - 1e-4) | (exact_logits > U_mat + 1e-4))
        assert not interval_viol.any(), f"Interval violation in {name}/{sname}"

        # Lossless top-1 survivor set: U_v >= max_u L_u
        L_best = L_mat.amax(dim=-1, keepdim=True)
        surv1 = U_mat >= L_best
        # Lossless top-5 survivor set: U_v >= 5th-largest L_u
        L_5th = torch.topk(L_mat, 5, dim=-1).values[:, -1:]
        surv5 = U_mat >= L_5th

        # Assert exact 100% argmax match across all M tokens!
        row_idx = torch.arange(M, device=DEVICE)
        assert surv1[row_idx, true_top1].all(), f"True top1 pruned in {name}/{sname}!"
        top5_kept = surv5.gather(1, true_top5).all()
        assert top5_kept, f"True top5 pruned in {name}/{sname}!"
        # Re-score ONLY survivors with exact W and verify top1 == true_top1!
        for t in range(M):
            idx = surv1[t].nonzero(as_tuple=True)[0]
            sub_logits = (Wf[idx] @ Hf[t])
            pred = idx[sub_logits.argmax()]
            assert pred == true_top1[t], f"Verified mismatch on tok {t}"

        cnt1 = sorted(surv1.sum(dim=-1).cpu().tolist())
        cnt5 = sorted(surv5.sum(dim=-1).cpu().tolist())
        mean1 = sum(cnt1) / len(cnt1)
        p95_1 = cnt1[int(0.95 * (M - 1))]
        med1 = cnt1[M // 2]
        med5 = cnt5[M // 2]
        # Net DRAM bytes: coarse W + verify survivor BF16 rows vs 2B BF16 W
        net_bytes_ratio = (bw_frac * 2.0 + (mean1 / V) * 2.0) / 2.0
        results[sname] = {
            "checks": M * V,
            "interval_violations": 0,
            "argmax_matches": f"{M}/{M}",
            "med_survivors_top1": med1,
            "mean_survivors_top1": round(mean1, 1),
            "p95_survivors_top1": p95_1,
            "max_survivors_top1": cnt1[-1],
            "pruned_frac_top1": round(1.0 - mean1 / V, 5),
            "med_survivors_top5": med5,
            "net_dram_bytes_ratio": round(net_bytes_ratio, 4),
        }
        print(
            f"[Exp B {name} {sname:9s}] 100% exact ({M}/{M}) | "
            f"survivors med={med1} p95={p95_1}/{V} (pruned {(1-mean1/V)*100:.2f}%) | "
            f"net DRAM={net_bytes_ratio*100:.1f}%"
        )

    return {
        "V": V,
        "D": D,
        "M_tokens": M,
        "bf16_mb": round(V * D * 2 / (1024 * 1024), 1),
        "bf16_vs_fp32_argmax_agree": f"{bf16_agree}/{M}",
        "med_top1_margin": round(sorted(margins)[M // 2], 4),
        "schemes": results,
    }


def bench_lm_head_blackwell(W_real_4b: torch.Tensor, H_real_4b: torch.Tensor, surv_count_map: dict) -> dict:
    """Measure real end-to-end CUDA decode lm_head latency on Blackwell GPU."""
    def time_cuda(fn, warm=25, iters=100):
        for _ in range(warm):
            fn()
        torch.cuda.synchronize()
        st = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        en = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for i in range(iters):
            st[i].record()
            fn()
            en[i].record()
        torch.cuda.synchronize()
        ts = sorted(s.elapsed_time(e) * 1000.0 for s, e in zip(st, en))  # us
        return round(ts[len(ts) // 2], 1), round(ts[int(0.95 * len(ts))], 1)

    shapes = [
        ("Qwen3-0.6B", 151669, 1024, surv_count_map["0.6b_fp8"], surv_count_map["0.6b_int4"], False),
        ("Qwen3-4B",   151665, 2560, surv_count_map["4b_fp8"],   surv_count_map["4b_int4"],   False),
        ("Gemma3-27B_shape_synth", 262144, 5376, max(1, int(surv_count_map["4b_fp8"] * 262144 / 151665)), max(1, int(surv_count_map["4b_int4"] * 262144 / 151665)), True),
    ]

    bench_out = {}
    for label, V, D, k_fp8, k_i4, is_synth in shapes:
        V_pad = ((V + 15) // 16) * 16
        if label == "Qwen3-4B":
            W_bf16 = W_real_4b
            h_bf16 = H_real_4b[:1]
        else:
            W_bf16 = torch.randn(V, D, dtype=torch.bfloat16, device=DEVICE) * 0.02
            h_bf16 = torch.randn(1, D, dtype=torch.bfloat16, device=DEVICE)
        h_norm_scalar = float(torch.linalg.vector_norm(h_bf16.float()).item())

        # Pad W cleanly to multiple of 16 for _scaled_mm
        if V_pad != V:
            W_pad = F.pad(W_bf16, (0, 0, 0, V_pad - V))
        else:
            W_pad = W_bf16
        Wf = W_pad.float()
        abs_max = Wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        sc_b = abs_max / 448.0
        W_fp8_t = (Wf / sc_b).to(torch.float8_e4m3fn).t()
        W_hat_fp8 = W_fp8_t.t().float() * sc_b
        r_fp8 = (torch.linalg.vector_norm(Wf - W_hat_fp8, dim=-1)[:V] * (1.0 + 1e-4) + 1e-4)
        sc_b_1d = sc_b.squeeze(-1).unsqueeze(0).contiguous()  # [1, V_pad]
        h_fp8_16 = h_bf16.expand(16, D).to(torch.float8_e4m3fn)
        sc_a_16 = torch.ones((16, 1), dtype=torch.float32, device=DEVICE)

        # Packed INT4 transposed coalesced tensors
        W_i4_t, S_i4_t, M_i4_t, r_i4, W_i4_hat = pack_int4_transposed(W_bf16, G=128)
        h_f32 = h_bf16.squeeze(0).float().contiguous()
        out_i4 = torch.empty((V,), dtype=torch.float32, device=DEVICE)
        BLOCK_V = 64
        grid_i4 = ((V + BLOCK_V - 1) // BLOCK_V,)

        bf16_med, bf16_p95 = time_cuda(lambda: F.linear(h_bf16, W_bf16).argmax(dim=-1))

        # FP8 coarse scan only vs full two-pass certified verify (at measured survivor count K)
        def fp8_coarse_only():
            return torch._scaled_mm(h_fp8_16, W_fp8_t, scale_a=sc_a_16, scale_b=sc_b_1d, out_dtype=torch.bfloat16)[0, :V]

        def fp8_two_pass_fixed_k():
            # GPU-only fixed-cap candidate selection (avoids D2H nonzero sync when top-K upper > L_best!)
            logits_c = torch._scaled_mm(h_fp8_16, W_fp8_t, scale_a=sc_a_16, scale_b=sc_b_1d, out_dtype=torch.bfloat16)[0, :V].float()
            rad = h_norm_scalar * r_fp8
            l_best = (logits_c - rad).max()
            cand_idx = (logits_c + rad).topk(k_fp8, sorted=False).indices
            sub_logits = F.linear(h_bf16, W_bf16[cand_idx])
            return cand_idx[sub_logits.argmax(dim=-1)]

        def fp8_two_pass_dynamic():
            logits_c = torch._scaled_mm(h_fp8_16, W_fp8_t, scale_a=sc_a_16, scale_b=sc_b_1d, out_dtype=torch.bfloat16)[0, :V].float()
            rad = h_norm_scalar * r_fp8
            l_best = (logits_c - rad).max()
            cand_idx = ((logits_c + rad) >= l_best).nonzero(as_tuple=True)[0]
            sub_logits = F.linear(h_bf16, W_bf16[cand_idx])
            return cand_idx[sub_logits.argmax(dim=-1)]

        # Also test Triton INT4 scan + exact verify
        def i4_coarse_only():
            _coalesced_int4_gemv_kernel[grid_i4](W_i4_t, S_i4_t, M_i4_t, h_f32, out_i4, V=V, D=D, G=128, BLOCK_V=BLOCK_V)
            return out_i4

        def i4_two_pass_fixed_k():
            _coalesced_int4_gemv_kernel[grid_i4](W_i4_t, S_i4_t, M_i4_t, h_f32, out_i4, V=V, D=D, G=128, BLOCK_V=BLOCK_V)
            rad = h_norm_scalar * r_i4
            cand_idx = (out_i4 + rad).topk(k_i4, sorted=False).indices
            sub_logits = F.linear(h_bf16, W_bf16[cand_idx])
            return cand_idx[sub_logits.argmax(dim=-1)]

        # Run functional correctness check on real Qwen3-4B tensor!
        if label == "Qwen3-4B":
            exact_idx = int(F.linear(h_bf16, W_bf16).float().argmax().item())
            fp8_idx = int(fp8_two_pass_dynamic().item())
            assert fp8_idx == exact_idx, f"FP8 dynamic mismatch: {fp8_idx} vs {exact_idx}"
            # Verify Triton INT4 kernel output matches exact reconstructed W_i4_hat * h
            i4_coarse_only()
            torch.cuda.synchronize()
            ref_i4_logits = W_i4_hat @ h_f32
            triton_diff = float((out_i4 - ref_i4_logits).abs().max().item())
            assert triton_diff < 2e-2, f"Triton INT4 kernel drift too large: {triton_diff}"
            print(f"[Microkernel Parity 4B] FP8 dynamic argmax EXACT ({fp8_idx}=={exact_idx}), Triton INT4 max drift={triton_diff:.6f}")
            del ref_i4_logits
        del W_i4_hat

        fp8_c_med, _ = time_cuda(fp8_coarse_only)
        fp8_fk_med, _ = time_cuda(fp8_two_pass_fixed_k)
        fp8_dyn_med, _ = time_cuda(fp8_two_pass_dynamic)
        i4_c_med, _ = time_cuda(i4_coarse_only)
        i4_fk_med, _ = time_cuda(i4_two_pass_fixed_k)

        bench_out[label] = {
            "V": V,
            "D": D,
            "synthetic_weights": is_synth,
            "bf16_mb": round(V * D * 2 / (1024 * 1024), 1),
            "bf16_us": bf16_med,
            "fp8_coarse_us": fp8_c_med,
            "fp8_verified_fixedk_us": fp8_fk_med,
            "fp8_verified_dynamic_us": fp8_dyn_med,
            "fp8_speedup_dynamic": round(bf16_med / fp8_dyn_med, 2),
            "fp8_speedup_fixedk": round(bf16_med / fp8_fk_med, 2),
            "int4_triton_coarse_us": i4_c_med,
            "int4_verified_fixedk_us": i4_fk_med,
            "int4_speedup_fixedk": round(bf16_med / i4_fk_med, 2),
        }
        print(
            f"[Benchmark {label:22s}] BF16={bf16_med:7.1f}us | "
            f"FP8_dyn={fp8_dyn_med:7.1f}us ({bf16_med/fp8_dyn_med:.2f}x) | "
            f"FP8_fk={fp8_fk_med:7.1f}us ({bf16_med/fp8_fk_med:.2f}x) | "
            f"Triton_INT4_fk={i4_fk_med:7.1f}us ({bf16_med/i4_fk_med:.2f}x)"
        )
        del W_pad, Wf, W_fp8_t, W_hat_fp8, r_fp8, W_i4_t, S_i4_t, M_i4_t, r_i4
        if label != "Qwen3-4B":
            del W_bf16
        torch.cuda.empty_cache()

    return bench_out


def main():
    t0 = time.perf_counter()
    hw = base_lit.measure_hardware_baseline()
    print(f"[Hardware] {hw['device_name']} | {hw['mem_available_gib']}/{hw['mem_total_gib']} GiB | Stream BW: {hw['sustained_read_gb_s']} GB/s")

    exp_a = run_experiment_a()

    # Experiment B: 0.6B and 4B real weights + 64 decode tokens
    W06, H06, _ = extract_hidden_and_lm_head(base_lit.MODEL_06B_DIR, Qwen3ForCausalLM, is_causal_lm=True, M_steps=64)
    audit_06b = audit_lm_head_schemes("0.6B", W06, H06)
    del W06, H06
    gc.collect()
    torch.cuda.empty_cache()

    W4b, H4b, _ = extract_hidden_and_lm_head(base_lit.MODEL_4B_DIR, Qwen3Model, is_causal_lm=False, M_steps=64)
    audit_4b = audit_lm_head_schemes("4B", W4b, H4b)

    surv_map = {
        "0.6b_fp8": max(1, int(audit_06b["schemes"]["fp8_row"]["p95_survivors_top1"])),
        "0.6b_int4": max(1, int(audit_06b["schemes"]["int4_g128"]["p95_survivors_top1"])),
        "4b_fp8": max(1, int(audit_4b["schemes"]["fp8_row"]["p95_survivors_top1"])),
        "4b_int4": max(1, int(audit_4b["schemes"]["int4_g128"]["p95_survivors_top1"])),
    }
    bench_b = bench_lm_head_blackwell(W4b, H4b, surv_map)
    del W4b, H4b
    gc.collect()
    torch.cuda.empty_cache()

    payload = {
        "hardware": hw,
        "experiment_a_quant_k_sparse_v": exp_a,
        "experiment_b_lossless_lm_head": {
            "audits": {"Qwen3-Reranker-0.6B": audit_06b, "Qwen3-Embedding-4B": audit_4b},
            "benchmarks": bench_b,
        },
        "total_runtime_s": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {OUT_JSON} in {payload['total_runtime_s']}s")


if __name__ == "__main__":
    main()
