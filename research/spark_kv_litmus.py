"""RTX Spark N1X Certified Pre-Fetch KV-Cache Envelope Litmus Test.

Measures whether pre-fetch outward-rounded KV page bounds (Contiguous Box/Quest,
Contiguous Sphere, Contiguous Hybrid, and Spherical k-Means Clustered Hybrid,
plus INT8 quantized Box metadata) skip enough KV-cache DRAM reads on real
post-RoPE Qwen3 KV caches to beat dense Blackwell SDPA decode in wall-clock time.

Run with:
  python3 research/spark_kv_litmus.py
"""
from __future__ import annotations

import gc
import glob
import json
import math
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoConfig, AutoTokenizer, Qwen3ForCausalLM, Qwen3Model
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb


REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_4B_DIR = Path(os.environ.get("QWEN3_4B_DIR", "models/Qwen3-Embedding-4B"))
MODEL_06B_DIR = Path(os.environ.get("QWEN3_06B_DIR", "models/Qwen3-Reranker-0.6B"))
OUT_JSON = REPO_ROOT / "research" / "spark_kv_litmus_results.json"

DEVICE = "cuda"
HEAD_DIM = 128
INV_SQRT_D = 1.0 / math.sqrt(HEAD_DIM)
DECODE_STEPS = 8
EPSILONS = [0.1, 0.05, 0.01, 0.001]


def fast_load_qwen3(model_dir: Path, cls):
    """Load safetensors weights directly onto CUDA via meta initialization."""
    t0 = time.perf_counter()
    cfg = AutoConfig.from_pretrained(str(model_dir), local_files_only=True)
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = cls(cfg)
    sd = {}
    for sf in sorted(glob.glob(str(model_dir / "*.safetensors"))):
        sd.update(load_file(sf, device=DEVICE))
    missing, unexpected = model.load_state_dict(sd, assign=True, strict=False)
    if cls is Qwen3ForCausalLM and getattr(cfg, "tie_word_embeddings", False) and "lm_head.weight" in missing:
        model.tie_weights()
        missing = [k for k in missing if k != "lm_head.weight"]
    base = model.model if hasattr(model, "model") else model
    rot = base.rotary_emb
    inv_freq, _ = rot.rope_init_fn(rot.config, device=DEVICE)
    rot.register_buffer("inv_freq", inv_freq, persistent=False)
    rot.original_inv_freq = inv_freq
    for name, buf in model.named_buffers():
        if buf.device.type == "meta":
            raise RuntimeError(f"Unmaterialized meta buffer: {name}")
    if missing or unexpected:
        raise RuntimeError(f"Weight mismatch: missing={missing}, unexpected={unexpected}")
    torch.cuda.synchronize()
    return model.eval(), cfg, time.perf_counter() - t0


def measure_hardware_baseline() -> dict:
    meminfo = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        if k in ("MemTotal", "MemAvailable"):
            meminfo[k] = round(int(v.strip().split()[0]) / (1024 * 1024), 2)

    # 512 MiB BF16 read-bandwidth test (256M elements * 2 bytes = 536.87 MB)
    n_elems = 256 * 1024 * 1024
    buf = torch.ones(n_elems, dtype=torch.bfloat16, device=DEVICE)
    for _ in range(5):
        _ = buf.sum()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(30)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(30)]
    sink = 0.0
    for i in range(30):
        starts[i].record()
        s = buf.sum()
        ends[i].record()
        sink += float(s.item())
    torch.cuda.synchronize()
    times_ms = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    med_ms = times_ms[len(times_ms) // 2]
    n_bytes = n_elems * 2
    gb_per_s = (n_bytes / (med_ms * 1e-3)) / 1e9
    del buf
    torch.cuda.empty_cache()
    return {
        "device_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "mem_total_gib": meminfo.get("MemTotal"),
        "mem_available_gib": meminfo.get("MemAvailable"),
        "stream_512mib_median_ms": round(med_ms, 3),
        "sustained_read_gb_s": round(gb_per_s, 2),
        "sink_ok": sink > 0,
    }


def build_long_context_ids(tok, target_prefill_len: int, needle_code: str = "BERYL-4829") -> list[int]:
    """Build deterministic monograph-derived token stream with 3 inserted needles."""
    tex_files = sorted((REPO_ROOT / "causal-prediction-monograph").glob("sec*.tex"))
    tex_files += sorted((REPO_ROOT / "causal-prediction-monograph").glob("app*.tex"))
    raw = "\n\n".join(p.read_text() for p in tex_files)
    clean = re.sub(r"\\[a-zA-Z]+\*?\{([^}]*)\}", r"\1", raw)
    clean = re.sub(r"\s+", " ", clean).strip()
    base_ids = tok(clean, add_special_tokens=False).input_ids
    while len(base_ids) < target_prefill_len + 256:
        base_ids = base_ids + base_ids

    n1 = tok(" [LOG-A] Auxiliary archive verification passkey alpha is ATLAS-7391. ", add_special_tokens=False).input_ids
    n2 = tok(f" [LOG-B] Critical middle document verification passkey is {needle_code}; record {needle_code} exactly. ", add_special_tokens=False).input_ids
    n3 = tok(" [LOG-C] Trailing footer archive passkey gamma is COBALT-9154. ", add_special_tokens=False).input_ids
    q_ids = tok(
        "\n\nQuestion: Look back at LOG-B around the middle of the text above. "
        "Repeat the exact LOG-B verification passkey verbatim: ",
        add_special_tokens=False,
    ).input_ids

    # Construct exact target_prefill_len tokens with needles near 10%, 50%, 90%
    body_budget = target_prefill_len - (len(n1) + len(n2) + len(n3) + len(q_ids) + 1)
    c1 = int(0.10 * body_budget)
    c2 = int(0.40 * body_budget)
    c3 = int(0.40 * body_budget)
    c4 = body_budget - (c1 + c2 + c3)
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else [tok.eos_token_id]
    pos = 0
    s1 = base_ids[pos:pos + c1]; pos += c1
    s2 = base_ids[pos:pos + c2]; pos += c2
    s3 = base_ids[pos:pos + c3]; pos += c3
    s4 = base_ids[pos:pos + c4]
    seq = bos + s1 + n1 + s2 + n2 + s3 + n3 + s4 + q_ids
    assert len(seq) == target_prefill_len, (len(seq), target_prefill_len)
    needle_start = len(bos) + len(s1) + len(n1) + len(s2)
    needle_end = needle_start + len(n2)
    return seq, (needle_start, needle_end)


def extract_model_kv_and_queries(model, tok, target_T: int, is_causal_lm: bool):
    """Prefill T-8 tokens and decode 8 steps, capturing post-RoPE decode Q and K/V."""
    prefill_len = target_T - DECODE_STEPS
    ids_list, needle_span = build_long_context_ids(tok, prefill_len)
    input_ids = torch.tensor([ids_list], dtype=torch.long, device=DEVICE)

    base = model.model if is_causal_lm else model
    n_layers = len(base.layers)
    n_q = base.config.num_attention_heads
    n_kv = base.config.num_key_value_heads
    captured_q = [[None] * DECODE_STEPS for _ in range(n_layers)]
    parity_samples = {}
    decode_step_ref = [-1]

    hooks = []
    for l_idx, layer in enumerate(base.layers):
        attn = layer.self_attn

        def make_hook(li):
            def hook(module, args, kwargs, output):
                step = decode_step_ref[0]
                if step < 0:
                    return
                hs = kwargs.get("hidden_states", None)
                if hs is None:
                    hs = args[0]
                if hs.shape[1] != 1:
                    return
                pos = kwargs["position_embeddings"]
                hidden_shape = (1, 1, -1, module.head_dim)
                q = module.q_norm(module.q_proj(hs).view(hidden_shape)).transpose(1, 2)
                cos, sin = pos
                q_rot, _ = apply_rotary_pos_emb(q, q, cos, sin)
                captured_q[li][step] = q_rot[0, :, 0, :].detach().clone()  # [n_q, 128]
                if step == DECODE_STEPS - 1 and li in (0, n_layers // 2, n_layers - 1):
                    out_tensor = output[0] if isinstance(output, tuple) else output
                    parity_samples[li] = (q_rot.detach().clone(), out_tensor.detach().clone(), module.o_proj)

            return hook

        hooks.append(attn.register_forward_hook(make_hook(l_idx), with_kwargs=True))

    with torch.no_grad():
        out = model(input_ids=input_ids, use_cache=True)
        pkv = out.past_key_values
        last_h = out.logits[:, -1, :] if is_causal_lm else out.last_hidden_state[:, -1, :]
        # Greedy decode tokens (for Embedding-4B which has no lm_head, project with embed_tokens^T!)
        embed_w = base.embed_tokens.weight
        next_tok = (last_h if is_causal_lm else F.linear(last_h, embed_w)).argmax(dim=-1, keepdim=True)
        for s in range(DECODE_STEPS):
            decode_step_ref[0] = s
            out = model(input_ids=next_tok, past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            last_h = out.logits[:, -1, :] if is_causal_lm else out.last_hidden_state[:, -1, :]
            next_tok = (last_h if is_causal_lm else F.linear(last_h, embed_w)).argmax(dim=-1, keepdim=True)

    for h in hooks:
        h.remove()

    # Check SDPA reference parity on captured layers (0, n//2, n-1) at last decode step
    parity_max_err = 0.0
    for li, (q_rot, real_out, o_proj) in parity_samples.items():
        k_l = pkv.layers[li].keys[:, :, :target_T, :]
        v_l = pkv.layers[li].values[:, :, :target_T, :]
        with torch.no_grad():
            sdpa_out = F.scaled_dot_product_attention(q_rot, k_l, v_l, enable_gqa=True)
            manual_out = o_proj(sdpa_out.transpose(1, 2).reshape(1, 1, -1))
            err = float((manual_out - real_out).abs().max().item())
            parity_max_err = max(parity_max_err, err)

    # Stack queries [n_layers, n_q, DECODE_STEPS, d] and keys/values [n_layers, n_kv, target_T, d]
    Q_all = torch.stack([torch.stack(row, dim=1) for row in captured_q], dim=0)
    K_all = torch.stack([pkv.layers[li].keys[0, :, :target_T, :].detach().clone() for li in range(n_layers)], dim=0)
    V_all = torch.stack([pkv.layers[li].values[0, :, :target_T, :].detach().clone() for li in range(n_layers)], dim=0)
    assert K_all.shape == (n_layers, n_kv, target_T, HEAD_DIM)
    assert Q_all.shape == (n_layers, n_q, DECODE_STEPS, HEAD_DIM)
    return Q_all, K_all, V_all, needle_span, parity_max_err


def run_reranker_probe(needle_present: bool) -> dict:
    """Measure real Qwen3-Reranker-0.6B yes/no output logit margin at T=8192."""
    tok = AutoTokenizer.from_pretrained(str(MODEL_06B_DIR), local_files_only=True)
    model, cfg, load_s = fast_load_qwen3(MODEL_06B_DIR, Qwen3ForCausalLM)
    yes_id = tok.convert_tokens_to_ids("yes")
    no_id = tok.convert_tokens_to_ids("no")

    needle = "BERYL-4829" if needle_present else "NONE-0000"
    seq, _ = build_long_context_ids(tok, 8191, needle_code=needle)
    ids = torch.tensor([seq], dtype=torch.long, device=DEVICE)
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=True)
        logits = out.logits[0, -1, :]
        margin = float((logits[yes_id] - logits[no_id]).abs().item())
        yes_val = float(logits[yes_id].item())
        no_val = float(logits[no_id].item())
    del model, out
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "load_s": round(load_s, 2),
        "T": 8191,
        "needle_present": needle_present,
        "yes_logit": round(yes_val, 3),
        "no_logit": round(no_val, 3),
        "abs_margin": round(margin, 3),
        "half_margin": round(margin / 2.0, 3),
    }


def spherical_kmeans_pages(K_kv: torch.Tensor, P: int, reserve_tail: int = DECODE_STEPS, iters: int = 8) -> torch.Tensor:
    """Cluster prefix tokens per KV head into n_pages-1 groups, keeping hot tail in last page."""
    n_kv, T, d = K_kv.shape
    n_pages = (T + P - 1) // P
    n_clust = max(1, n_pages - 1)
    T_pre = T - reserve_tail
    k_norm = F.normalize(K_kv[:, :T_pre, :], dim=-1)  # [n_kv, T_pre, d]
    init_idx = torch.linspace(0, T_pre - 1, n_clust, device=DEVICE).long()
    centroids = k_norm[:, init_idx, :].clone()  # [n_kv, n_clust, d]
    assign_pre = None
    for _ in range(iters):
        sims = torch.bmm(k_norm, centroids.transpose(1, 2))  # [n_kv, T_pre, n_clust]
        assign_pre = sims.argmax(dim=-1)  # [n_kv, T_pre]
        new_c = torch.zeros_like(centroids)
        new_c.scatter_add_(1, assign_pre.unsqueeze(-1).expand(-1, -1, d), k_norm)
        norms = new_c.norm(dim=-1, keepdim=True)
        centroids = torch.where(norms > 1e-6, new_c / norms.clamp(min=1e-6), centroids)
    tail_assign = torch.full((n_kv, reserve_tail), n_pages - 1, dtype=torch.long, device=DEVICE)
    return torch.cat([assign_pre, tail_assign], dim=1)


def audit_layer_certificates(
    Q_l: torch.Tensor,      # [n_q, M, d] BF16
    K_l: torch.Tensor,      # [n_kv, T, d] BF16
    V_l: torch.Tensor,      # [n_kv, T, d] BF16
    page_ids: torch.Tensor, # [n_kv, T] int64 in 0..n_pages-1
    n_pages: int,
    needle_span: tuple[int, int],
    compute_int8_box: bool = False,
) -> tuple[dict, int, int]:
    """Audit all (q_head, step) rows in one layer across Oracle/Box/Sphere/Hybrid.

    Returns per-method skip stats plus exact total shadow-mode checks and violations.
    """
    n_q, M, d = Q_l.shape
    n_kv, T, _ = K_l.shape
    gqa_ratio = n_q // n_kv

    Kf = K_l.float()  # [n_kv, T, d]
    Vf = V_l.float()  # [n_kv, T, d]
    Qf = Q_l.float()  # [n_q, M, d]

    # Precompute page metadata per KV head & page in [n_kv, n_pages, ...]
    # Map empty clusters safely by setting counts n_p=0 cleanly
    counts = torch.zeros((n_kv, n_pages), dtype=torch.float32, device=DEVICE)
    counts.scatter_add_(1, page_ids, torch.ones((n_kv, T), dtype=torch.float32, device=DEVICE))
    nonempty = counts > 0

    # Key Box [l_p, h_p] via scatter_reduce (amin / amax)
    k_lo = torch.full((n_kv, n_pages, d), 1e9, dtype=torch.float32, device=DEVICE)
    k_hi = torch.full((n_kv, n_pages, d), -1e9, dtype=torch.float32, device=DEVICE)
    idx3 = page_ids.unsqueeze(-1).expand(-1, -1, d)
    k_lo.scatter_reduce_(1, idx3, Kf, reduce="amin", include_self=True)
    k_hi.scatter_reduce_(1, idx3, Kf, reduce="amax", include_self=True)
    k_lo = torch.where(nonempty.unsqueeze(-1), k_lo, 0.0)
    k_hi = torch.where(nonempty.unsqueeze(-1), k_hi, 0.0)

    # Key Sphere (c_p, r_p)
    k_sum = torch.zeros((n_kv, n_pages, d), dtype=torch.float32, device=DEVICE)
    k_sum.scatter_add_(1, idx3, Kf)
    c_K = k_sum / counts.clamp(min=1.0).unsqueeze(-1)
    c_K_tok = torch.gather(c_K, 1, idx3)
    k_dist = torch.linalg.vector_norm(Kf - c_K_tok, dim=-1)
    r_K = torch.zeros((n_kv, n_pages), dtype=torch.float32, device=DEVICE)
    r_K.scatter_reduce_(1, page_ids, k_dist, reduce="amax", include_self=True)

    # Value Sphere (c_V, r_V) with FP32 outward rounding safety cushion
    v_sum = torch.zeros((n_kv, n_pages, d), dtype=torch.float32, device=DEVICE)
    v_sum.scatter_add_(1, idx3, Vf)
    c_V = v_sum / counts.clamp(min=1.0).unsqueeze(-1)
    c_V_tok = torch.gather(c_V, 1, idx3)
    v_dist = torch.linalg.vector_norm(Vf - c_V_tok, dim=-1)
    r_V = torch.zeros((n_kv, n_pages), dtype=torch.float32, device=DEVICE)
    r_V.scatter_reduce_(1, page_ids, v_dist, reduce="amax", include_self=True)
    r_V = torch.where(nonempty, r_V * (1.0 + 1e-5) + 1e-6, 0.0)

    # Optional outward-rounded INT8 Box [l_p, h_p] metadata check
    if compute_int8_box:
        abs_max = torch.maximum(k_lo.abs(), k_hi.abs()).amax(dim=-1, keepdim=True).clamp(min=1e-8)
        scale = abs_max / 127.0
        q_lo = torch.floor(k_lo / scale).clamp(-127.0, 127.0)
        q_hi = torch.ceil(k_hi / scale).clamp(-127.0, 127.0)
        ulp_slack = scale * 1e-4 + 1e-6
        k_lo_i8 = q_lo * scale - ulp_slack
        k_hi_i8 = q_hi * scale + ulp_slack
        assert (k_lo_i8 <= k_lo + 1e-12).all() and (k_hi_i8 >= k_hi - 1e-12).all()

    # Exact token logits s_{h, m, t} grouped by KV head: [n_kv, gqa, M, d] @ [n_kv, d, T]
    Qg = Qf.view(n_kv, gqa_ratio, M, d).reshape(n_kv, gqa_ratio * M, d)  # [n_kv, G*M, d]
    scores = torch.bmm(Qg, Kf.transpose(1, 2)) * INV_SQRT_D  # [n_kv, G*M, T]

    # Causal visibility mask for sequential decode steps s=0..M-1:
    # prefill_len = T - M, so step s sees t < (T - M + s + 1)
    prefill_len = T - M
    step_end = prefill_len + 1 + torch.arange(M, device=DEVICE)  # [M]
    t_idx = torch.arange(T, device=DEVICE)
    # valid_mask: [M, T]
    valid_mask = t_idx.unsqueeze(0) < step_end.unsqueeze(1)
    valid_bm = valid_mask.unsqueeze(0).expand(gqa_ratio, -1, -1).reshape(1, gqa_ratio * M, T)
    scores_masked = torch.where(valid_bm, scores, -1e9)

    # Exact shifted per-token softmax weights & per-page exact sums [n_kv, G*M, n_pages]
    # Shift per row by max_t(scores_masked) OR global upper ceiling m_row computed per method
    s_max = scores_masked.amax(dim=-1, keepdim=True)  # [n_kv, G*M, 1]
    w_unnorm_base = torch.exp(scores_masked - s_max) * valid_bm
    Z_exact_base = w_unnorm_base.sum(dim=-1, keepdim=True)  # [n_kv, G*M, 1]

    # Exact per-page weights & weighted value sums under shift s_max
    # [n_kv, G*M, n_pages]
    pid_bm = page_ids.unsqueeze(1).expand(-1, gqa_ratio * M, -1)
    page_w_base = torch.zeros((n_kv, gqa_ratio * M, n_pages), dtype=torch.float32, device=DEVICE)
    page_w_base.scatter_add_(2, pid_bm, w_unnorm_base)

    # Weighted values per page: v_weighted_tok = w_unnorm_base * V, summed per page
    # Fast scatter per page: compute exact page weighted values via chunk or indicator matmul?
    # Note T <= 16384 and G*M = 32: [n_kv, 32, T] @ [n_kv, T, 128] is only exact full output,
    # Wait: for page sums per (row, page), we can build page-weighted matrix cleanly per kv_head or scatter!
    # Check memory for scatter_add on [32, n_pages, 128]: zero T*d expansion if we loop over kv_head (8 iters!)
    page_wv_list = []
    exact_y_list = []
    for kv in range(n_kv):
        w_kv = w_unnorm_base[kv]  # [32, T]
        v_kv = Vf[kv]             # [T, 128]
        ex_y = (w_kv @ v_kv) / Z_exact_base[kv]  # [32, 128]
        exact_y_list.append(ex_y)
        # [32, T, 1] * [1, T, 128] -> chunk over 32 rows in blocks of 8 to keep peak VRAM tiny (<300 MB)
        pid_kv = page_ids[kv]     # [T]
        wv_rows = []
        for r0 in range(0, gqa_ratio * M, 8):
            w_sub = w_kv[r0:r0 + 8]  # [8, T]
            wv_tok = w_sub.unsqueeze(-1) * v_kv.unsqueeze(0)  # [8, T, 128] (~134 MB at T=16384)
            wv_p = torch.zeros((8, n_pages, d), dtype=torch.float32, device=DEVICE)
            wv_p.scatter_add_(1, pid_kv.view(1, T, 1).expand(8, -1, d), wv_tok)
            wv_rows.append(wv_p)
        page_wv_list.append(torch.cat(wv_rows, dim=0))  # [32, n_pages, 128]
    exact_y = torch.stack(exact_y_list, dim=0)     # [n_kv, 32, d]
    page_wv_base = torch.stack(page_wv_list, dim=0) # [n_kv, 32, n_pages, d]

    # Exact per-page active token counts per decode step [n_kv, 32, n_pages]
    page_np = torch.zeros((n_kv, gqa_ratio * M, n_pages), dtype=torch.float32, device=DEVICE)
    page_np.scatter_add_(2, pid_bm, valid_bm.float().expand_as(pid_bm))

    # Compute Box & Sphere upper bounds U_p for every [n_kv, 32, n_pages]
    q_pos = Qg.clamp(min=0.0)
    q_neg = Qg.clamp(max=0.0)
    q_l1 = Qg.abs().sum(dim=-1, keepdim=True)  # [n_kv, 32, 1]
    q_l2 = torch.linalg.vector_norm(Qg, dim=-1, keepdim=True)  # [n_kv, 32, 1]
    U_box = (torch.bmm(q_pos, k_hi.transpose(1, 2)) + torch.bmm(q_neg, k_lo.transpose(1, 2))) * INV_SQRT_D
    U_box = U_box + (1e-5 * INV_SQRT_D) * q_l1

    c_norm = torch.linalg.vector_norm(c_K, dim=-1).unsqueeze(1)  # [n_kv, 1, n_pages]
    U_sph = (torch.bmm(Qg, c_K.transpose(1, 2)) + q_l2 * r_K.unsqueeze(1)) * INV_SQRT_D
    U_sph = U_sph + (1e-5 * INV_SQRT_D) * q_l2 * (c_norm + r_K.unsqueeze(1))
    U_hyb = torch.minimum(U_box, U_sph)

    # Mask empty / completely masked pages out of U_p
    valid_pages = page_np > 0
    U_box = torch.where(valid_pages, U_box, -1e9)
    U_sph = torch.where(valid_pages, U_sph, -1e9)
    U_hyb = torch.where(valid_pages, U_hyb, -1e9)

    if compute_int8_box:
        U_i8 = (torch.bmm(q_pos, k_hi_i8.transpose(1, 2)) + torch.bmm(q_neg, k_lo_i8.transpose(1, 2))) * INV_SQRT_D
        U_i8 = torch.where(valid_pages, U_i8 + (1e-5 * INV_SQRT_D) * q_l1, -1e9)

    # Assert exact token bound U_p >= s_t for every valid token (0 token bound violations!)
    token_violations = 0
    for name_u, U_mat in [("box", U_box), ("sphere", U_sph)] + ([("int8_box", U_i8)] if compute_int8_box else []):
        U_tok = torch.gather(U_mat, 2, pid_bm)
        bad = ((scores_masked - U_tok) > 1e-6) & valid_bm
        token_violations += int(bad.sum().item())
        if bad.any():
            max_diff = float((scores_masked - U_tok)[bad].max().item())
            raise AssertionError(f"Token score upper bound violated on {name_u}: {max_diff}")

    # Exact needle pages (for needle preservation audit)
    n_lo, n_hi = needle_span
    is_needle_tok = ((t_idx >= n_lo) & (t_idx < n_hi)).float()  # [T]
    needle_page_mass = torch.zeros((n_kv, n_pages), dtype=torch.float32, device=DEVICE)
    needle_page_mass.scatter_add_(1, page_ids, is_needle_tok.unsqueeze(0).expand(n_kv, -1))
    needle_page_mask = needle_page_mass > 0  # [n_kv, n_pages]
    # Exact needle softmax mass per row
    tok_prob = w_unnorm_base / Z_exact_base  # [n_kv, 32, T]
    needle_attn_mass = (tok_prob * is_needle_tok.view(1, 1, T)).sum(dim=-1)  # [n_kv, 32]
    needle_sig = needle_attn_mass >= 0.01  # [n_kv, 32] where needle gets >= 1% attention

    # Exact norm of reference outputs for relative error check
    exact_norm = torch.linalg.vector_norm(exact_y, dim=-1).clamp(min=1e-6)  # [n_kv, 32]

    methods = {
        "oracle": None,
        "box": U_box,
        "sphere": U_sph,
        "hybrid": U_hyb,
    }
    if compute_int8_box:
        methods["int8_box"] = U_i8

    # Exact oracle uses true per-page mass + true per-page value error priority
    # (page_w_base / Z_exact_base)
    results = {}
    total_audit_checks = 0
    total_audit_violations = token_violations

    c_V_flat = c_V.unsqueeze(1).expand(-1, gqa_ratio * M, -1, -1).reshape(n_kv * gqa_ratio * M, n_pages, d)
    r_V_flat = r_V.unsqueeze(1).expand(-1, gqa_ratio * M, -1).reshape(n_kv * gqa_ratio * M, n_pages)
    exact_flat = exact_y.reshape(n_kv * gqa_ratio * M, d)
    exact_norm_flat = exact_norm.reshape(n_kv * gqa_ratio * M)
    needle_mask_flat = needle_page_mask.unsqueeze(1).expand(-1, gqa_ratio * M, -1).reshape(n_kv * gqa_ratio * M, n_pages)
    needle_sig_flat = needle_sig.reshape(n_kv * gqa_ratio * M)

    B_rows = n_kv * gqa_ratio * M  # 8 * 32 = 256 rows per layer

    for mname, U_mat in methods.items():
        if mname == "oracle":
            # Sort strictly by actual exact page mass descending
            true_p_mass = page_w_base / Z_exact_base
            order = torch.argsort(true_p_mass, dim=-1, descending=True)  # [n_kv, 32, n_pages]
            # For oracle, actual Z_tail and actual ||mu_tail - mu_k|| can still be checked OR
            # exact prefix error true_err_k itself! Here oracle measures exact minimal k where true_err_k <= eps!
            use_exact_tail = True
        else:
            order = torch.argsort(U_mat, dim=-1, descending=True)
            use_exact_tail = False

        # Reorder page tensors along sorted order
        pw_s = torch.gather(page_w_base, 2, order).reshape(B_rows, n_pages)
        pwv_s = torch.gather(page_wv_base, 2, order.unsqueeze(-1).expand(-1, -1, -1, d)).reshape(B_rows, n_pages, d)
        np_s = torch.gather(page_np, 2, order).reshape(B_rows, n_pages)
        cv_s = torch.gather(c_V_flat, 1, order.reshape(B_rows, n_pages, 1).expand(-1, -1, d))
        rv_s = torch.gather(r_V_flat, 1, order.reshape(B_rows, n_pages))

        Z_cum = pw_s.cumsum(dim=1)  # [B, n_pages]
        S_cum = pwv_s.cumsum(dim=1) # [B, n_pages, d]
        mu_k = S_cum / Z_cum.clamp(min=1e-30).unsqueeze(-1)  # [B, n_pages, d]
        true_err = torch.linalg.vector_norm(mu_k - exact_flat.unsqueeze(1), dim=-1)  # [B, n_pages]

        if use_exact_tail:
            # Oracle certificate IS exact true error at step k (monotonic or first prefix where true_err <= eps)
            cert_err = true_err.clone()
        else:
            U_s = torch.gather(U_mat, 2, order).reshape(B_rows, n_pages)
            s_max_flat = s_max.reshape(B_rows, 1)
            # U_shift = sum_{j > k} n_p[j] * exp(U_s[j] - s_max) computed via exact reverse cumsum!
            u_exp_s = np_s * torch.exp((U_s - s_max_flat).clamp(max=80.0))
            u_rev_cum = torch.flip(torch.flip(u_exp_s, dims=[1]).cumsum(dim=1), dims=[1])
            U_rem = torch.zeros_like(u_exp_s)
            U_rem[:, :-1] = u_rev_cum[:, 1:]

            # All-pairs ||mu_k - c_V,j||_2 in float64 dot to avoid cancellation and stay < 50 ms
            mu64 = mu_k.double()
            cv64 = cv_s.double()
            mu2 = (mu64 * mu64).sum(dim=-1, keepdim=True)
            cv2 = (cv64 * cv64).sum(dim=-1).unsqueeze(1)
            d2 = mu2 + cv2 - 2.0 * torch.bmm(mu64, cv64.transpose(1, 2))
            dist_kj = torch.sqrt(d2.clamp(min=0.0)).float() + rv_s.unsqueeze(1)  # [B, n_pages, n_pages]

            # Take max strictly over j > k (upper triangle offset=1); mask out empty pages (np_s == 0)
            tri_mask = torch.triu(torch.ones((n_pages, n_pages), dtype=torch.bool, device=DEVICE), diagonal=1)
            nonempty_j = (np_s > 0).unsqueeze(1)  # [B, 1, n_pages]
            dist_kj = torch.where(tri_mask.unsqueeze(0) & nonempty_j, dist_kj, 0.0)
            D_k = dist_kj.amax(dim=2) * (1.0 + 1e-5) + 1e-6  # [B, n_pages]

            cert_err = (U_rem / (Z_cum + U_rem).clamp(min=1e-30)) * D_k
            # Last step (all pages fetched) is exact zero
            cert_err[:, -1] = 0.0

        # Shadow-mode audit: exact true_err <= cert_err + 1e-4 everywhere (FP32 sum vs GEMM)!
        total_audit_checks += int(cert_err.numel())
        viol = (true_err > cert_err + 1e-4)
        if viol.any():
            max_v = float((true_err - cert_err)[viol].max().item())
            total_audit_violations += int(viol.sum().item())
            raise AssertionError(f"Certificate violation in {mname}: max_excess={max_v}")

        # Active pages per row (for clustered pages with empty slots or seq tail, count non-empty pages)
        n_active_pages = (np_s > 0).sum(dim=1).float()  # [B]

        # Track skip stats across epsilons (both absolute L2 and relative L2)
        m_stats = {}
        order_flat = order.reshape(B_rows, n_pages)
        needle_ord = torch.gather(needle_mask_flat, 1, order_flat)  # [B, n_pages]

        for mode_label, scale_vec in [("abs_l2", torch.ones_like(exact_norm_flat)), ("rel_l2", exact_norm_flat)]:
            eps_dict = {}
            for eps in EPSILONS:
                thresh = eps * scale_vec.unsqueeze(1)  # [B, 1]
                ok_mask = cert_err <= thresh
                # Force final active index true so argmax always hits
                ok_mask[:, -1] = True
                k_req = ok_mask.float().argmax(dim=1) + 1  # [B] in 1..n_pages (number of pages fetched)
                # Cap by active pages fetched (though sorted puts nonempty pages first)
                k_req = torch.minimum(k_req.float(), n_active_pages)
                skip_per_head = (1.0 - k_req / n_active_pages).mean().item()

                # GQA-group shared skip rate: group [n_kv, gqa=4, M, n_pages] -> union over 4 Q heads per (kv, step)
                # Build boolean keep mask [B, n_pages] in sorted order, scatter back to page IDs [B, n_pages]
                col_idx = torch.arange(n_pages, device=DEVICE).unsqueeze(0)
                kept_sorted = col_idx < k_req.long().unsqueeze(1)
                kept_orig = torch.zeros((B_rows, n_pages), dtype=torch.bool, device=DEVICE)
                kept_orig.scatter_(1, order_flat, kept_sorted)
                kept_gqa = kept_orig.view(n_kv, gqa_ratio, M, n_pages).any(dim=1)  # [n_kv, M, n_pages]
                # Active pages per (kv, M)
                active_gqa = (page_np.view(n_kv, gqa_ratio, M, n_pages)[:, 0] > 0).sum(dim=-1).float()
                gqa_fetched = kept_gqa.sum(dim=-1).float()
                gqa_skip = (1.0 - gqa_fetched / active_gqa).mean().item()

                # Needle preservation when needle carries >= 1% attention weight
                has_sig = int(needle_sig_flat.sum().item())
                needle_hit = 0
                if has_sig > 0:
                    kept_needle = (kept_sorted & needle_ord)[needle_sig_flat].any(dim=1)
                    needle_hit = int(kept_needle.sum().item())

                # Verify achieved true_err at stopped k_req is also <= thresh (except tiny FP)
                stopped_err = true_err[torch.arange(B_rows, device=DEVICE), (k_req.long() - 1)]
                max_real_err = float(stopped_err.max().item())

                eps_dict[str(eps)] = {
                    "per_head_skip": round(skip_per_head, 5),
                    "gqa_skip": round(gqa_skip, 5),
                    "max_true_err": round(max_real_err, 6),
                    "needle_sig_rows": has_sig,
                    "needle_hits": needle_hit,
                }
            m_stats[mode_label] = eps_dict
        results[mname] = m_stats

    return results, total_audit_checks, total_audit_violations, float(exact_norm.mean().item())


def evaluate_full_model_kv(
    Q_all: torch.Tensor,
    K_all: torch.Tensor,
    V_all: torch.Tensor,
    needle_span: tuple[int, int],
    P: int,
    compute_int8_box: bool = False,
) -> dict:
    n_layers, n_q, M, d = Q_all.shape
    _, n_kv, T, _ = K_all.shape
    n_pages = (T + P - 1) // P

    # Contiguous pages [0..T-1] // P
    contig_pid = (torch.arange(T, device=DEVICE) // P).unsqueeze(0).expand(n_kv, -1)

    agg = {}
    layer_skip_rel01 = {"oracle": [], "hybrid": [], "clustered_hybrid": []}
    total_checks = 0
    total_viols = 0
    norm_acc = []

    t0 = time.perf_counter()
    for l_idx in range(n_layers):
        res_c, chk_c, vio_c, mu_norm = audit_layer_certificates(
            Q_all[l_idx], K_all[l_idx], V_all[l_idx], contig_pid, n_pages, needle_span, compute_int8_box
        )
        total_checks += chk_c
        total_viols += vio_c
        norm_acc.append(mu_norm)

        # Clustered hybrid (GPU spherical k-means on post-RoPE keys per layer)
        clust_pid = spherical_kmeans_pages(K_all[l_idx].float(), P=P, iters=8)
        res_cl, chk_cl, vio_cl, _ = audit_layer_certificates(
            Q_all[l_idx], K_all[l_idx], V_all[l_idx], clust_pid, n_pages, needle_span, False
        )
        total_checks += chk_cl
        total_viols += vio_cl

        res_c["clustered_hybrid"] = res_cl["hybrid"]

        layer_skip_rel01["oracle"].append(round(res_c["oracle"]["abs_l2"]["0.01"]["gqa_skip"], 4))
        layer_skip_rel01["hybrid"].append(round(res_c["hybrid"]["abs_l2"]["0.01"]["gqa_skip"], 4))
        layer_skip_rel01["clustered_hybrid"].append(round(res_c["clustered_hybrid"]["abs_l2"]["0.01"]["gqa_skip"], 4))

        for mname, md in res_c.items():
            if mname not in agg:
                agg[mname] = {
                    ml: {
                        str(e): {"ph": [], "gqa": [], "max_e": 0.0, "n_sig": 0, "n_hit": 0}
                        for e in EPSILONS
                    }
                    for ml in ("abs_l2", "rel_l2")
                }
            for ml in ("abs_l2", "rel_l2"):
                for e_str, vals in md[ml].items():
                    slot = agg[mname][ml][e_str]
                    slot["ph"].append(vals["per_head_skip"])
                    slot["gqa"].append(vals["gqa_skip"])
                    slot["max_e"] = max(slot["max_e"], vals["max_true_err"])
                    slot["n_sig"] += vals["needle_sig_rows"]
                    slot["n_hit"] += vals["needle_hits"]

    summary = {}
    for mname, md in agg.items():
        summary[mname] = {}
        for ml in ("abs_l2", "rel_l2"):
            summary[mname][ml] = {}
            for e_str, slot in md[ml].items():
                summary[mname][ml][e_str] = {
                    "per_head_skip": round(sum(slot["ph"]) / len(slot["ph"]), 4),
                    "gqa_skip": round(sum(slot["gqa"]) / len(slot["gqa"]), 4),
                    "max_true_err": round(slot["max_e"], 6),
                    "needle_recall": round(slot["n_hit"] / slot["n_sig"], 4) if slot["n_sig"] > 0 else None,
                    "needle_sig_rows": slot["n_sig"],
                }

    return {
        "T": T,
        "P": P,
        "n_pages": n_pages,
        "mean_output_norm": round(sum(norm_acc) / len(norm_acc), 4),
        "audit_checks": total_checks,
        "audit_violations": total_viols,
        "audit_s": round(time.perf_counter() - t0, 2),
        "methods": summary,
        "per_layer_gqa_skip_abs001": layer_skip_rel01,
    }


def bench_spark_microkernels(T_list=(8192, 16384, 32768), P=32) -> dict:
    """Measure real BF16 decode SDPA vs metadata+gather+sparse SDPA on RTX Spark."""
    n_q, n_kv, d = 32, 8, 128
    gqa = n_q // n_kv
    kept_fracs = [1.0, 0.5, 0.3, 0.2, 0.1, 0.05]

    def time_cuda(fn, warm=30, iters=120):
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
        return round(ts[len(ts) // 2], 2), round(ts[int(0.95 * len(ts))], 2)

    out = {}
    for T in T_list:
        n_pages = T // P
        q_full = torch.randn(1, n_q, 1, d, dtype=torch.bfloat16, device=DEVICE)
        q_grp = q_full.view(n_kv, gqa, d)
        q_pos = q_grp.clamp(min=0)
        q_neg = q_grp.clamp(max=0)
        K_full = torch.randn(1, n_kv, T, d, dtype=torch.bfloat16, device=DEVICE)
        V_full = torch.randn(1, n_kv, T, d, dtype=torch.bfloat16, device=DEVICE)

        K_paged = K_full.view(n_kv, n_pages, P, d)
        V_paged = V_full.view(n_kv, n_pages, P, d)
        c_K = torch.randn(n_kv, d, n_pages, dtype=torch.bfloat16, device=DEVICE)
        r_K = torch.rand(n_kv, 1, n_pages, dtype=torch.bfloat16, device=DEVICE)
        c_V = torch.randn(n_kv, n_pages, d, dtype=torch.bfloat16, device=DEVICE)
        r_V = torch.rand(n_kv, 1, n_pages, dtype=torch.bfloat16, device=DEVICE)
        k_lo = torch.randn(n_kv, d, n_pages, dtype=torch.bfloat16, device=DEVICE)
        k_hi = torch.randn(n_kv, d, n_pages, dtype=torch.bfloat16, device=DEVICE)

        dense_med, dense_p95 = time_cuda(lambda: F.scaled_dot_product_attention(q_full, K_full, V_full, enable_gqa=True))

        def meta_sphere():
            u = torch.bmm(q_grp, c_K) + torch.linalg.vector_norm(q_grp, dim=-1, keepdim=True) * r_K
            _ = u.topk(min(32, n_pages), dim=-1)

        def meta_box():
            u = torch.bmm(q_pos, k_hi) + torch.bmm(q_neg, k_lo)
            _ = u.topk(min(32, n_pages), dim=-1)

        sph_meta_med, _ = time_cuda(meta_sphere)
        box_meta_med, _ = time_cuda(meta_box)

        rows = []
        for kf in kept_fracs:
            k_pages = max(1, int(round(kf * n_pages)))
            sel = torch.arange(k_pages, device=DEVICE).unsqueeze(0).expand(n_kv, -1)  # [n_kv, k_pages]

            def sparse_sphere_step():
                # 1) Sphere metadata scan + topk selection (union approx simulated via page gather)
                u = torch.bmm(q_grp, c_K) + torch.linalg.vector_norm(q_grp, dim=-1, keepdim=True) * r_K
                _ = torch.linalg.vector_norm(c_V[:, :1, :], dim=-1) + r_V[:, :, :1]
                # 2) Gather K,V pages per KV head into [1, n_kv, k_pages*P, d]
                idx4 = sel.view(n_kv, k_pages, 1, 1).expand(-1, -1, P, d)
                k_sub = torch.gather(K_paged, 1, idx4).reshape(1, n_kv, k_pages * P, d)
                v_sub = torch.gather(V_paged, 1, idx4).reshape(1, n_kv, k_pages * P, d)
                return F.scaled_dot_product_attention(q_full, k_sub, v_sub, enable_gqa=True)

            sp_med, sp_p95 = time_cuda(sparse_sphere_step)

            def gather_only_sdpa():
                idx4 = sel.view(n_kv, k_pages, 1, 1).expand(-1, -1, P, d)
                k_sub = torch.gather(K_paged, 1, idx4).reshape(1, n_kv, k_pages * P, d)
                v_sub = torch.gather(V_paged, 1, idx4).reshape(1, n_kv, k_pages * P, d)
                return F.scaled_dot_product_attention(q_full, k_sub, v_sub, enable_gqa=True)

            ga_med, _ = time_cuda(gather_only_sdpa)
            # Zero-copy kernel upper bound (pre-sliced contiguous sub-tensor, no gather copy)
            k_zero = K_full[:, :, : k_pages * P, :].contiguous()
            v_zero = V_full[:, :, : k_pages * P, :].contiguous()
            zc_med, _ = time_cuda(lambda: F.scaled_dot_product_attention(q_full, k_zero, v_zero, enable_gqa=True))

            rows.append({
                "kept_frac": kf,
                "skip_frac": round(1.0 - kf, 2),
                "k_pages": k_pages,
                "sparse_with_meta_us": sp_med,
                "sparse_with_meta_p95_us": sp_p95,
                "gather_sdpa_us": ga_med,
                "zero_copy_fused_bound_us": round(zc_med + sph_meta_med, 2),
                "speedup_with_gather": round(dense_med / sp_med, 2),
                "speedup_fused_bound": round(dense_med / (zc_med + sph_meta_med), 2),
            })

        out[str(T)] = {
            "T": T,
            "n_pages": n_pages,
            "dense_sdpa_us": dense_med,
            "dense_sdpa_p95_us": dense_p95,
            "meta_sphere_us": sph_meta_med,
            "meta_box_us": box_meta_med,
            "rows": rows,
        }
        del q_full, K_full, V_full, K_paged, V_paged, c_K, r_K, c_V, r_V, k_lo, k_hi
        torch.cuda.empty_cache()
    return out


def main():
    t_start = time.perf_counter()
    hw = measure_hardware_baseline()
    print(f"[Stage 1] {hw['device_name']} | {hw['mem_available_gib']}/{hw['mem_total_gib']} GiB | Stream BW: {hw['sustained_read_gb_s']} GB/s")

    reranker_hit = run_reranker_probe(needle_present=True)
    reranker_miss = run_reranker_probe(needle_present=False)
    print(f"[Reranker-0.6B] T=8191 margin_hit={reranker_hit['abs_margin']} | margin_miss={reranker_miss['abs_margin']}")

    tok = AutoTokenizer.from_pretrained(str(MODEL_4B_DIR), local_files_only=True)
    model_4b, cfg_4b, load_4b_s = fast_load_qwen3(MODEL_4B_DIR, Qwen3Model)
    print(f"[Model] Qwen3-Embedding-4B loaded in {load_4b_s:.2f}s (layers={cfg_4b.num_hidden_layers}, n_q={cfg_4b.num_attention_heads}, n_kv={cfg_4b.num_key_value_heads}, d={cfg_4b.head_dim})")

    kv_datasets = {}
    parity_errs = {}
    for T in (4096, 8192, 16384):
        Q, K, V, nspan, perr = extract_model_kv_and_queries(model_4b, tok, T, is_causal_lm=False)
        kv_datasets[T] = (Q, K, V, nspan)
        parity_errs[str(T)] = round(perr, 6)
        assert perr < 2e-2, f"SDPA hook parity failed at T={T}: {perr}"
        print(f"[Stage 2] Extracted T={T} Q/K/V, needle={nspan}, max_sdpa_o_proj_diff={perr:.5f}")

    # Free 4B model weights before audit & kernel microbenchmarks
    del model_4b
    gc.collect()
    torch.cuda.empty_cache()

    audits = {}
    for T in (4096, 8192, 16384):
        Q, K, V, nspan = kv_datasets[T]
        res = evaluate_full_model_kv(Q, K, V, nspan, P=32, compute_int8_box=(T == 8192))
        audits[f"T{T}_P32"] = res
        m = res["methods"]
        print(
            f"[Audit T={T}, P=32] checks={res['audit_checks']} viol={res['audit_violations']} | "
            f"eps=0.01 GQA skip: Oracle={m['oracle']['abs_l2']['0.01']['gqa_skip']*100:.1f}%, "
            f"ClustHyb={m['clustered_hybrid']['abs_l2']['0.01']['gqa_skip']*100:.1f}%, "
            f"ContHyb={m['hybrid']['abs_l2']['0.01']['gqa_skip']*100:.1f}%, "
            f"Box={m['box']['abs_l2']['0.01']['gqa_skip']*100:.1f}%, "
            f"Sph={m['sphere']['abs_l2']['0.01']['gqa_skip']*100:.1f}%"
        )

    # Page-size sweep P=16, P=64 at T=8192
    Q8, K8, V8, ns8 = kv_datasets[8192]
    for P in (16, 64):
        res_p = evaluate_full_model_kv(Q8, K8, V8, ns8, P=P, compute_int8_box=False)
        audits[f"T8192_P{P}"] = res_p
        m = res_p["methods"]
        print(
            f"[Audit T=8192, P={P}] checks={res_p['audit_checks']} viol={res_p['audit_violations']} | "
            f"eps=0.01 GQA skip: Oracle={m['oracle']['abs_l2']['0.01']['gqa_skip']*100:.1f}%, "
            f"ClustHyb={m['clustered_hybrid']['abs_l2']['0.01']['gqa_skip']*100:.1f}%, "
            f"ContHyb={m['hybrid']['abs_l2']['0.01']['gqa_skip']*100:.1f}%"
        )

    del kv_datasets, Q8, K8, V8
    gc.collect()
    torch.cuda.empty_cache()

    micro = bench_spark_microkernels(T_list=(8192, 16384, 32768), P=32)
    for tk, tv in micro.items():
        print(f"[Microkernel T={tk}] Dense={tv['dense_sdpa_us']}us | MetaSph={tv['meta_sphere_us']}us | MetaBox={tv['meta_box_us']}us")
        for r in tv["rows"]:
            print(
                f"   skip={int(r['skip_frac']*100):2d}% (keep {r['k_pages']:4d}p): "
                f"gather+meta={r['sparse_with_meta_us']:7.1f}us ({r['speedup_with_gather']:.2f}x) | "
                f"fused_bound={r['zero_copy_fused_bound_us']:7.1f}us ({r['speedup_fused_bound']:.2f}x)"
            )

    payload = {
        "hardware": hw,
        "model_4b": {
            "name": "Qwen3-Embedding-4B",
            "load_s": round(load_4b_s, 2),
            "layers": cfg_4b.num_hidden_layers,
            "num_q_heads": cfg_4b.num_attention_heads,
            "num_kv_heads": cfg_4b.num_key_value_heads,
            "head_dim": cfg_4b.head_dim,
            "parity_max_diff": parity_errs,
        },
        "reranker_06b_margin": {
            "hit": reranker_hit,
            "miss": reranker_miss,
        },
        "audits": audits,
        "microbenchmarks": micro,
        "total_runtime_s": round(time.perf_counter() - t_start, 2),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {OUT_JSON} in {payload['total_runtime_s']}s")


if __name__ == "__main__":
    main()
