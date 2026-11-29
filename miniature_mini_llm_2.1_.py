r"""
mini_llm —— PyTorch / GPU 字级语言模型（BF16+FP8+NVFP4+FP16）

架构选项（--arch）：
  1. modern（默认）：2025–2026 一线大模型真实商用落地主干（Qwen3-Next / Gemma-3 / DeepSeek-V3 / Kimi K2 同款）
     GQA 分组查询注意力 + QK-Norm + RoPE（支持 --rope_scale NTK 扩窗）+ Qwen3 门控注意力
     + Gemma-3 Peri-Norm（进出双重 RMSNorm）+ 可选 Value Residual（--modern_vres）
     + 可选 Local-Global 滑窗交替（--window_size / --global_every）
     + 可选纯 PyTorch WY 分块加速版 Gated DeltaNet-2 3:1 混装（--hybrid_ratio）
     + 可选小模型专属 MiniMoE（--n_experts：细粒度路由 + 共享专家 + Aux-Loss-Free 均衡）
     + SwiGLU / ReLU² + Logit Soft-Cap + Z-Loss + MTP 多 Token 预测（训练 + 推理自投机解码 --spec_decode）
  2. super：完整保留全部超级拼装零件（100% 兼容已有 super 构型检查点）：
     mHC 多流残差（Sinkhorn）+ Canon 因果短卷积 + Engram N-gram 哈希记忆 + Value Residual
     + Huginn 前导-循环核心-收尾深度 + QK-Norm + Gated Attention + Soft-Cap + Z-Loss + MTP
  3. llama：经典 RoPE + RMSNorm + SwiGLU 结构

针对 40 系（Ada Lovelace sm_89）打造的混合精度与显存加速体系（训练推荐 BF16/FP16，推理与大矩阵可选 FP8+NVFP4）：
  - 高速训练（--dtype auto / bf16 / fp16）：40 系原生硬件 BF16/FP16 Tensor Core（小矩阵如 384 维最稳最快，bf16 无需 GradScaler）
  - 敏感度感知混合精度（--dtype fp8_fp4）：Attention / 线性投影走 40 系原生硬件 FP8（_scaled_mm Tensor Core），
    大块 FFN 与 MoE 专家走 NVFP4（E2M1 + 组16 两级缩放 + Hadamard-16 正交平滑）QAT 协同训练
  - 推理双压模式（--quant mix / nvfp4 / fp8 / int8 / int4 + --fp8_kv）：Attention 走 FP8，FFN/专家压成打包 NVFP4（0.5625 B/参数），
    KV Cache 按 token-head 缩放压到 FP8 E4M3（显存减半），MTP 头支持无损自投机解码（--spec_decode）
  - 优化器与稳态：Muon（分桶 bmm + Polar + NorMuon + Cautious）+ 可选 --qk_clip（Kimi K2 防注意力尖峰）+ --grad_accum + --sched wsd + --ema
  - 工程化闭环（单卡 40 系实用）：--doctor（初始 loss≈log(V) / 25 步过拟合 / 数据等待比 / 显存拆解体检）
    + --autotune（冻结验证集不变量 + OOM 安全自动寻优 batch/grad_accum/精度）
    + --selfplay（无 Critic 单卡 GRPO 规则验真自博弈微调，KL 防遗忘，不用 LoRA）
  - 对话学习（--chat / --sleep，纯主干微调无 LoRA）：真多轮上下文（支持 DeltaNet 跨窗压缩）+ 在线扩词表 + /keep /teach /correct /dream /sleep

★ 默认全开（本文件把所有可选功能默认打开，不传开关就是 2026 旗舰全量配置）：
  架构：QK-Norm + Qwen3 门控注意力 + Gemma-3 Peri-Norm + Value Residual
        + Local-Global 滑窗（window_size=128 / global_every=8）
        + MiniMoE：默认关（同尺寸下 val loss 劣于稠密且更慢；需要时用 --n_experts 8 开启）
        + MTP(2) + Logit Soft-Cap(30) + Z-Loss(1e-4) + NTK-RoPE(2x)
        DeltaNet-2 混装默认关闭（block_size=256 下拿不到长文收益，只是纯亏：
        短序列下反而比全 attention 更慢；要开用 --hybrid_ratio 3）
  训练：Muon（Polar + NorMuon + Cautious）+ WSD + EMA(0.999) + QK-Clip(1.0) + torch.compile + 显存剖析
  推理：--quant mix（FP8 Attention + 打包 NVFP4 FFN/专家）+ FP8 KV Cache + MTP 自投机解码
        + min_p(0.05) + 空行自然停
  对话：在线扩词表 + 做梦整理 + 梦境混放(0.5) + In-Place TTT(10 步)
  单独关闭：--no_modern_vres / --no_normuon / --no_cautious / --no_compile / --no_profile
            / --no_fp8_kv / --no_spec_decode / --no_stop_at_blank / --no_dream
            / --no_hadamard / --no_grow_vocab_in_chat
  数值回退：--window_size 0 --n_experts 1 --mtp 0 --qk_clip 0 --ema 0
            --optim adamw --sched cosine --quant none --rope_scale 1.0 --ttt_steps 0 --dream_mix 0
  super 全拼装（这四项只在 --arch super 生效，默认保持关以免破坏已有 super 检查点）：
            --arch super --engram 65536 --hc_n 2 --prelude 2 --coda 2
  精度说明：训练精度仍走 --dtype auto（40 系自动 BF16，小矩阵最稳最快）；要把
            FP8+NVFP4 QAT 也开到训练期，显式加 --dtype fp8_fp4（小模型上通常更慢，见 --doctor 建议）

常用命令（默认已全开，比旧版短很多）：
  训练 Modern 稠密旗舰配置（40 系 BF16 主干 + MTP + Muon + EMA，batch 32）:
    python mini_llm_2.1.py data\corpus --train --steps 20000 --total_steps 20000 --ckpt ckpt\model.pt
  开训前单卡体检 / 自动调参（不覆盖模型）:
    python mini_llm_2.1.py data\corpus --doctor
    python mini_llm_2.1.py data\corpus --autotune
  单卡 GRPO 规则验真自博弈（无需 Critic / 不用 LoRA）:
    python mini_llm_2.1.py --selfplay ckpt\model.pt --rl_steps 50
  生成（FP8 Attention + 打包 NVFP4 FFN + FP8 KV Cache + MTP 自投机解码，均已默认开启）:
    python mini_llm_2.1.py --generate ckpt\model.pt --prompt "从前，有一只小猫"
  对话学习（多轮上下文 + /keep + /teach + /correct + /dream + /sleep，不用 LoRA）:
    python mini_llm_2.1.py --chat ckpt\model.pt --replay data\corpus
"""
import argparse
import gc
import json
import math
import os
import re
import sys
import time
import zlib

import torch
import torch.nn as nn
import torch.nn.functional as F

IGNORE = -100  # SFT labels 掩码：与 data.py 的 -100 掩码口径一致，普通纯 LM 训练不会出现该值，天然向后兼容


def masked_cross_entropy(logits_2d, targets_1d):
    """带全掩码保护的交叉熵：若 targets_1d 全为 IGNORE(-100)，返回 (0.0, 0) 而不产生 NaN。"""
    if logits_2d.dtype == torch.float16:
        logits_2d = logits_2d.float()
    n_valid = (targets_1d != IGNORE).sum()
    loss_sum = F.cross_entropy(logits_2d, targets_1d, ignore_index=IGNORE, reduction="sum")
    loss = loss_sum / n_valid.clamp(min=1).to(loss_sum.dtype)
    return loss, n_valid


for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass


# ============================== 基础组件 ==============================
class RMSNorm(nn.Module):
    def __init__(self, C, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(C))

    def forward(self, x):
        if hasattr(F, "rms_norm"):
            w = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
            with torch.autocast(device_type=x.device.type, enabled=False):
                return F.rms_norm(x, (x.size(-1),), w, self.eps)
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).type_as(x)


def rope_cache(T, hs, base, rope_scale=1.0):
    if rope_scale and float(rope_scale) > 1.0 and hs > 2:
        base = base * (float(rope_scale) ** (hs / (hs - 2)))
    inv = 1.0 / (base ** (torch.arange(0, hs, 2, dtype=torch.float32) / hs))
    freqs = torch.outer(torch.arange(T, dtype=torch.float32), inv)
    return freqs.cos(), freqs.sin()


def extend_rope_buffers(model, rope_scale):
    scale = float(rope_scale)
    if scale <= 1.0:
        return model.cfg["block_size"]
    cfg = model.cfg
    hs = cfg["n_embd"] // cfg["n_head"]
    new_T = max(cfg["block_size"], int(round(cfg["block_size"] * scale)))
    cos, sin = rope_cache(new_T, hs, float(cfg.get("rope_base", 10000.0)), scale)
    dev = model.rope_cos.device
    model.register_buffer("rope_cos", cos.to(dev), persistent=False)
    model.register_buffer("rope_sin", sin.to(dev), persistent=False)
    return new_T


def _autocast_act_dtype(device_type, fallback):
    if device_type == "cuda" and hasattr(torch, "is_autocast_enabled"):
        try:
            enabled = torch.is_autocast_enabled("cuda")
        except TypeError:
            enabled = torch.is_autocast_enabled()
        if enabled:
            if hasattr(torch, "get_autocast_dtype"):
                return torch.get_autocast_dtype("cuda")
            if hasattr(torch, "get_autocast_gpu_dtype"):
                return torch.get_autocast_gpu_dtype()
    return fallback


def apply_rope(x, cos, sin):
    h = x.size(-1) // 2
    xf = x.float()
    c = cos if cos.dtype == xf.dtype else cos.float()
    s = sin if sin.dtype == xf.dtype else sin.float()
    x1, x2 = xf[..., :h], xf[..., h:]
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).type_as(x)


def ffn_hidden(C, mult=0.0):
    """FFN 隐藏维。mult>0 时按 mult*C 显式指定（--ffn_mult，单变量加容量实验用）；
    mult<=0（默认）走原有自动公式 8C/3，与现有默认配置/旧检查点数值完全一致。"""
    if mult and mult > 0:
        return max(64, 64 * round(C * float(mult) / 64))
    return max(64, 64 * round(8 * C / 3 / 64))


def expand_kv(x, n_rep):
    if n_rep == 1:
        return x
    B, n_kv, T, hs = x.shape
    return x.unsqueeze(2).expand(B, n_kv, n_rep, T, hs).reshape(B, n_kv * n_rep, T, hs)


def _kv_buf_append(kv_cache, fields, tensors, T_new, window_size, is_global):
    """在预分配 KV 缓冲区内追加新帧，按需平移局部滑窗或倍增扩容（消除 O(N^2) torch.cat 拷贝）。"""
    cur_start = kv_cache.get("start", 0)
    cur_end = kv_cache.get("end", 0)
    cur_len = cur_end - cur_start
    B = tensors[0].size(0)
    hint_cap = int(kv_cache.get("max_len", 0))
    has_buf = all((f in kv_cache) for f in fields) and kv_cache[fields[0]].size(0) == B
    if not has_buf:
        min_cap = (window_size + T_new) if (window_size > 0 and not is_global) else (cur_len + T_new)
        cap = max(hint_cap, min_cap, 64)
        for f, t in zip(fields, tensors):
            shp = list(t.shape)
            shp[2] = cap
            kv_cache[f] = t.new_empty(shp)
        cur_start = 0
        cur_end = 0
        cur_len = 0
    else:
        cap = kv_cache[fields[0]].size(2)
        if cur_end + T_new > cap:
            if window_size > 0 and not is_global and cur_len + T_new <= cap:
                if cur_len > 0 and cur_start > 0:
                    for f in fields:
                        buf = kv_cache[f]
                        buf[:, :, :cur_len].copy_(buf[:, :, cur_start:cur_end])
                cur_start = 0
                cur_end = cur_len
            else:
                need = cur_len + T_new
                new_cap = max(cap * 2, need, hint_cap, 64)
                for f in fields:
                    old = kv_cache[f]
                    shp = list(old.shape)
                    shp[2] = new_cap
                    nb = old.new_empty(shp)
                    if cur_len > 0:
                        nb[:, :, :cur_len].copy_(old[:, :, cur_start:cur_end])
                    kv_cache[f] = nb
                cur_start = 0
                cur_end = cur_len
    new_end = cur_end + T_new
    for f, t in zip(fields, tensors):
        kv_cache[f][:, :, cur_end:new_end].copy_(t)
    if window_size > 0 and not is_global:
        attn_start = max(cur_start, cur_end - max(0, window_size - 1))
        next_start = max(cur_start, new_end - window_size)
    else:
        attn_start = cur_start
        next_start = cur_start
    kv_cache["start"] = next_start
    kv_cache["end"] = new_end
    return attn_start, new_end


def _kv_store_update(kv_cache, k_new, v_new, window_size=0, is_global=True):
    """统一的 KV Cache 更新器（预分配缓冲 + FP32 防下溢缩放 FP8 E4M3 压缩 + 精确局部滑窗裁剪）。"""
    T_new = k_new.size(2)
    use_fp8_kv = bool(kv_cache.get("fp8_kv", False)) and has_fp8_dtype(str(k_new.device.type))
    if use_fp8_kv:
        def _q(t):
            amax = t.detach().abs().amax(dim=-1, keepdim=True).float().clamp(min=1e-8)
            sc = (amax / 448.0).clamp(min=1e-12)
            return (t.float() / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn), sc

        kq, ks = _q(k_new)
        vq, vs = _q(v_new)
        a0, a1 = _kv_buf_append(kv_cache, ("kq", "ks", "vq", "vs"), (kq, ks, vq, vs), T_new, window_size, is_global)
        k_full = (kv_cache["kq"][:, :, a0:a1].float() * kv_cache["ks"][:, :, a0:a1]).to(k_new.dtype)
        v_full = (kv_cache["vq"][:, :, a0:a1].float() * kv_cache["vs"][:, :, a0:a1]).to(v_new.dtype)
        return k_full, v_full
    a0, a1 = _kv_buf_append(kv_cache, ("k", "v"), (k_new, v_new), T_new, window_size, is_global)
    return kv_cache["k"][:, :, a0:a1], kv_cache["v"][:, :, a0:a1]


def _attn_with_kv_cache(q, k_full, v_full, window_size=0, is_global=True):
    """带 KV Cache 的精确因果/滑窗注意力：多 Token 增量时使用右下对齐偏移掩码，杜绝 is_causal 左上对齐错位。"""
    Tq = q.size(2)
    Tk = k_full.size(2)
    if Tq <= 1:
        return F.scaled_dot_product_attention(q, k_full, v_full, is_causal=False, dropout_p=0.0)
    P = Tk - Tq
    has_win = (window_size > 0 and not is_global)
    if P == 0 and (not has_win or Tk <= window_size):
        return F.scaled_dot_product_attention(q, k_full, v_full, is_causal=True, dropout_p=0.0)
    pos_q = torch.arange(P, Tk, device=q.device)
    pos_k = torch.arange(Tk, device=q.device)
    diff = pos_q[:, None] - pos_k[None, :]
    mask = ((diff >= 0) & (diff < window_size)) if has_win else (diff >= 0)
    return F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=mask, dropout_p=0.0)


def resolve_n_kv_head(n_head, n_kv_head):
    if n_kv_head and n_kv_head > 0:
        return int(n_kv_head)
    if n_head % 3 == 0:
        return n_head // 3
    if n_head % 2 == 0:
        return n_head // 2
    return n_head


# ============================== Llama 结构（--arch llama） ==============================
class LlamaBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        C = cfg["n_embd"]
        H = ffn_hidden(C)
        self.n_head = cfg["n_head"]
        self.dropout = cfg.get("dropout", 0.0)
        self.norm1 = RMSNorm(C)
        self.qkv = nn.Linear(C, 3 * C, bias=False)
        self.proj = nn.Linear(C, C, bias=False)
        self.norm2 = RMSNorm(C)
        self.w_gate = nn.Linear(C, H, bias=False)
        self.w_up = nn.Linear(C, H, bias=False)
        self.w_down = nn.Linear(H, C, bias=False)

    def forward(self, x, cos, sin, kv_cache=None):
        B, T, C = x.shape
        h = self.n_head
        q, k, v = self.qkv(self.norm1(x)).split(C, dim=2)
        q = apply_rope(q.view(B, T, h, C // h).transpose(1, 2), cos, sin)
        k = apply_rope(k.view(B, T, h, C // h).transpose(1, 2), cos, sin)
        v = v.view(B, T, h, C // h).transpose(1, 2)
        if kv_cache is not None:
            k_full, v_full = _kv_store_update(kv_cache, k, v)
            y = _attn_with_kv_cache(q, k_full, v_full)
        else:
            p = self.dropout if self.training else 0.0
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=p)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        p = self.dropout if self.training else 0.0
        x = x + F.dropout(self.proj(y), p, self.training)
        n = self.norm2(x)
        x = x + F.dropout(self.w_down(F.silu(self.w_gate(n)) * self.w_up(n)), p, self.training)
        return x


class LlamaGPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        V, T, C, L = cfg["vocab_size"], cfg["block_size"], cfg["n_embd"], cfg["n_layer"]
        hs = C // cfg["n_head"]
        if hs % 2:
            die("Llama 结构要求每个头的维度（n_embd / n_head）是偶数")
        self.loops = max(1, int(cfg.get("loops", 1)))
        self.mtp = max(0, int(cfg.get("mtp", 0)))
        self.wte = nn.Embedding(V, C)
        self.blocks = nn.ModuleList([LlamaBlock(cfg) for _ in range(L)])
        self.normf = RMSNorm(C)
        self.mtp_blocks = nn.ModuleList([LlamaBlock(cfg) for _ in range(self.mtp)])
        self.mtp_norms = nn.ModuleList([RMSNorm(C) for _ in range(self.mtp)])
        cos, sin = rope_cache(T, hs, float(cfg.get("rope_base", 10000.0)), float(cfg.get("rope_scale", 1.0)))
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        depth = L * self.loops
        for name, prm in self.named_parameters():
            if prm.dim() < 2:
                continue
            std = 0.02
            if name.endswith("proj.weight") or name.endswith("w_down.weight"):
                std = 0.02 / math.sqrt(2 * depth)
            nn.init.normal_(prm, mean=0.0, std=std)
        self.aux_loss = None

    def forward(self, idx, targets=None):
        B, T = idx.shape
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        x = F.dropout(self.wte(idx), self.cfg.get("dropout", 0.0), self.training)
        for _ in range(self.loops):
            for b in self.blocks:
                x = b(x, cos, sin)
        logits = F.linear(self.normf(x), self.wte.weight)
        self.aux_loss = None
        if targets is None:
            return logits, None
        V = logits.size(-1)
        loss, _ = masked_cross_entropy(logits.float().view(-1, V), targets.reshape(-1))
        if self.training and self.mtp:
            aux_sum = aux_heads = None
            h = x
            for k, (blk, nm) in enumerate(zip(self.mtp_blocks, self.mtp_norms), start=1):
                if T - k <= 0:
                    break
                h = blk(h, cos, sin)
                lg = F.linear(nm(h[:, :T - k]), self.wte.weight)
                lk, nk = masked_cross_entropy(lg.float().reshape(-1, V), targets[:, k:].reshape(-1))
                has_k = (nk > 0).to(lk.dtype)
                term = lk * has_k
                aux_sum = term if aux_sum is None else (aux_sum + term)
                aux_heads = has_k if aux_heads is None else (aux_heads + has_k)
            if aux_sum is not None:
                self.aux_loss = aux_sum / aux_heads.clamp(min=1)
        return logits, loss

    def forward_cached(self, idx, cache=None, fp8_kv=False, return_hidden=False):
        B, T_cur = idx.shape
        pos = 0 if cache is None else cache["pos"]
        cos, sin = self.rope_cos[pos:pos + T_cur], self.rope_sin[pos:pos + T_cur]
        if cache is None:
            cache = {"pos": 0, "kv": {}, "fp8_kv": bool(fp8_kv)}
        x = self.wte(idx)
        step_i = 0
        max_len = self.rope_cos.size(0)
        for _ in range(self.loops):
            for b in self.blocks:
                kv = cache["kv"].setdefault(step_i, {"fp8_kv": bool(cache.get("fp8_kv", False)), "max_len": max_len})
                x = b(x, cos, sin, kv_cache=kv)
                step_i += 1
        cache["pos"] = pos + T_cur
        lg = F.linear(self.normf(x), self.wte.weight)
        if return_hidden:
            return lg, cache, x
        return lg, cache


# ============================== 2026 旗舰商用主干（--arch modern，默认） ==============================
# Qwen3-Next + Gemma-3 + DeepSeek-V3 + Kimi K2 真实生产落地栈（去掉实验玩具）：
#   - GQA 分组查询注意力 + QK-Norm + RoPE + Qwen3 门控注意力
#   - Gemma-3 Peri-Norm（子层输入 Pre-Norm + 输出 Post-Norm，抑制深层尖峰）
#   - Local-Global 滑窗交替注意力（--window_size / --global_every）
#   - 纯 PyTorch WY 分块矩阵并行 Gated DeltaNet-2 线性注意力混装（--hybrid_ratio，无逐字 Python 循环）
#   - SwiGLU / ReLU² + Logit Soft-Cap + Z-Loss + MTP
class ChunkedGatedDeltaNet(nn.Module):
    """纯 PyTorch WY 分块并行版 Gated DeltaNet-2（Qwen3-Next / Kimi Linear 商用架构）：
    训练/预填充用 32-token 分块 WY + 一次三角求解，消除逐字循环；单步生成与跨轮记忆 O(1) 更新。"""

    def __init__(self, cfg):
        super().__init__()
        C = cfg["n_embd"]
        self.n_head = cfg["n_head"]
        self.hs = C // self.n_head
        self.chunk_size = max(1, int(cfg.get("delta_chunk", 32)))
        self.dropout = cfg.get("dropout", 0.0)
        self.wq = nn.Linear(C, C, bias=False)
        self.wk = nn.Linear(C, C, bias=False)
        self.wv = nn.Linear(C, C, bias=False)
        self.w_alpha = nn.Linear(C, self.n_head, bias=False)
        self.w_beta = nn.Linear(C, self.n_head, bias=False)
        self.out_gate = nn.Linear(C, C, bias=False)
        self.norm_out = RMSNorm(self.hs)
        self.proj = nn.Linear(C, C, bias=False)

    def forward(self, x, cos=None, sin=None, init_state=None, state_out=None, kv_cache=None):
        B, T, C = x.shape
        h, hs = self.n_head, self.hs
        q = F.normalize(F.silu(self.wq(x)).view(B, T, h, hs).float(), dim=-1)
        k = F.normalize(F.silu(self.wk(x)).view(B, T, h, hs).float(), dim=-1)
        v = F.silu(self.wv(x)).view(B, T, h, hs).float()
        alpha = torch.sigmoid(self.w_alpha(x).float()).clamp(min=1e-4)  # (B, T, h)
        beta = torch.sigmoid(self.w_beta(x).float())                    # (B, T, h)

        S = None
        if kv_cache is not None and "S" in kv_cache:
            S = kv_cache["S"]
        elif init_state is not None and init_state.size(0) == B:
            S = init_state.to(device=x.device, dtype=torch.float32).clone()
        if S is None:
            S = torch.zeros(B, h, hs, hs, device=x.device, dtype=torch.float32)

        if T == 1:
            q0, k0, v0 = q[:, 0], k[:, 0], v[:, 0]
            a0 = alpha[:, 0].unsqueeze(-1)
            b0 = beta[:, 0].unsqueeze(-1)
            pred = torch.einsum("bhvk,bhk->bhv", S, k0)
            u0 = b0 * (v0 - a0 * pred)
            S = a0.unsqueeze(-1) * S + torch.einsum("bhv,bhk->bhvk", u0, k0)
            y = torch.einsum("bhvk,bhk->bhv", S, q0).unsqueeze(1)  # (B, 1, h, hs)
        else:
            ck = min(self.chunk_size, T)
            pad = (ck - T % ck) % ck
            if pad > 0:
                q = F.pad(q, (0, 0, 0, 0, 0, pad))
                k = F.pad(k, (0, 0, 0, 0, 0, pad))
                v = F.pad(v, (0, 0, 0, 0, 0, pad))
                alpha = F.pad(alpha, (0, 0, 0, pad), value=1.0)
                beta = F.pad(beta, (0, 0, 0, pad), value=0.0)
            Tp = T + pad
            nc = Tp // ck
            qh = q.permute(0, 2, 1, 3).reshape(B, h, nc, ck, hs)
            kh = k.permute(0, 2, 1, 3).reshape(B, h, nc, ck, hs)
            vh = v.permute(0, 2, 1, 3).reshape(B, h, nc, ck, hs)
            ah = alpha.permute(0, 2, 1).reshape(B, h, nc, ck)
            bh = beta.permute(0, 2, 1).reshape(B, h, nc, ck)

            log_a = torch.log(ah)
            g = log_a.cumsum(dim=-1)  # (B, h, nc, ck)
            exp_g = torch.exp(g)
            diff_g = g.unsqueeze(-1) - g.unsqueeze(-2)
            tril_mask = torch.tril(torch.ones(ck, ck, device=x.device, dtype=torch.bool))
            strict_mask = torch.tril(torch.ones(ck, ck, device=x.device, dtype=torch.bool), diagonal=-1)
            causal_decay = torch.where(tril_mask, torch.exp(diff_g.clamp(max=0.0)), torch.zeros_like(diff_g))
            strict_decay = torch.where(strict_mask, torch.exp(diff_g.clamp(max=0.0)), torch.zeros_like(diff_g))

            kk = torch.matmul(kh, kh.transpose(-1, -2))
            eye = torch.eye(ck, device=x.device, dtype=torch.float32)
            L = eye + bh.unsqueeze(-1) * strict_decay * kk
            rhs = torch.cat([(bh * exp_g).unsqueeze(-1) * kh, bh.unsqueeze(-1) * vh], dim=-1)
            sol = torch.linalg.solve_triangular(L, rhs, upper=False, unitriangular=True)
            W_chunk, U_base = sol[..., :hs], sol[..., hs:]

            ys = []
            for c in range(nc):
                u_c = U_base[:, :, c] - torch.matmul(W_chunk[:, :, c], S.transpose(-1, -2))
                q_c, k_c = qh[:, :, c], kh[:, :, c]
                qk_c = torch.matmul(q_c, k_c.transpose(-1, -2)) * causal_decay[:, :, c]
                y_c = torch.matmul(q_c * exp_g[:, :, c].unsqueeze(-1), S.transpose(-1, -2)) + torch.matmul(qk_c, u_c)
                ys.append(y_c)
                end_decay = torch.exp((g[:, :, c, -1:] - g[:, :, c]).clamp(max=0.0))
                S = torch.exp(g[:, :, c, -1]).unsqueeze(-1).unsqueeze(-1) * S + \
                    torch.matmul((u_c * end_decay.unsqueeze(-1)).transpose(-1, -2), k_c)
            y = torch.cat(ys, dim=2)[:, :, :T].permute(0, 2, 1, 3)  # (B, T, h, hs)

        if kv_cache is not None:
            kv_cache["S"] = S.detach()
        if state_out is not None:
            state_out["S"] = S.detach()
        y = self.norm_out(y).type_as(x).reshape(B, T, C)
        y = y * torch.sigmoid(self.out_gate(x))
        p = self.dropout if self.training else 0.0
        return F.dropout(self.proj(y), p, self.training)


class ModernAttention(nn.Module):
    """GQA 分组查询注意力 + QK-Norm + RoPE + Qwen3 门控注意力 + Local-Global 滑窗。"""

    def __init__(self, cfg, is_global=True):
        super().__init__()
        C = cfg["n_embd"]
        self.n_head = cfg["n_head"]
        self.n_kv_head = resolve_n_kv_head(self.n_head, cfg.get("n_kv_head", 0))
        if self.n_head % self.n_kv_head != 0:
            die(f"n_head ({self.n_head}) 必须能被 n_kv_head ({self.n_kv_head}) 整除")
        self.n_rep = self.n_head // self.n_kv_head
        self.hs = C // self.n_head
        self.is_global = is_global
        self.window_size = int(cfg.get("window_size", 0))
        self.dropout = cfg.get("dropout", 0.0)
        self.use_qk_norm = bool(cfg.get("qk_norm", True))
        self.use_gated = bool(cfg.get("gated", True))

        self.wq = nn.Linear(C, self.n_head * self.hs, bias=False)
        self.wk = nn.Linear(C, self.n_kv_head * self.hs, bias=False)
        self.wv = nn.Linear(C, self.n_kv_head * self.hs, bias=False)
        if self.use_qk_norm:
            self.q_norm = RMSNorm(self.hs)
            self.k_norm = RMSNorm(self.hs)
        if self.use_gated:
            self.attn_gate = nn.Linear(C, self.n_head, bias=False)
        self.proj = nn.Linear(self.n_head * self.hs, C, bias=False)
        self._win_mask_cache = None

    def forward(self, x, cos, sin, kv_cache=None, v_state=None, v_lam=None):
        B, T, C = x.shape
        q = self.wq(x).view(B, T, self.n_head, self.hs).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_head, self.hs).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_head, self.hs).transpose(1, 2)
        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if v_state is not None:
            if "v1" not in v_state:
                v_state["v1"] = v
            elif v_lam is not None:
                lam = torch.sigmoid(v_lam).to(v.dtype)
                v = (1 - lam) * v + lam * v_state["v1"]

        if kv_cache is not None:
            k_full, v_full = _kv_store_update(kv_cache, k, v, self.window_size, self.is_global)
            ke = expand_kv(k_full, self.n_rep)
            ve = expand_kv(v_full, self.n_rep)
            y = _attn_with_kv_cache(q, ke, ve, window_size=self.window_size, is_global=self.is_global)
        else:
            ke = expand_kv(k, self.n_rep)
            ve = expand_kv(v, self.n_rep)
            p = self.dropout if self.training else 0.0
            if self.window_size > 0 and not self.is_global and T > self.window_size:
                cached = self._win_mask_cache
                if cached is None or cached[0] != T or cached[1] != x.device:
                    pos = torch.arange(T, device=x.device)
                    diff = pos[:, None] - pos[None, :]
                    mask = (diff >= 0) & (diff < self.window_size)
                    self._win_mask_cache = (T, x.device, mask)
                else:
                    mask = cached[2]
                y = F.scaled_dot_product_attention(q, ke, ve, attn_mask=mask, dropout_p=p)
            else:
                y = F.scaled_dot_product_attention(q, ke, ve, is_causal=True, dropout_p=p)

        y = y.transpose(1, 2)  # (B, T, n_head, hs)
        if self.use_gated:
            y = y * torch.sigmoid(self.attn_gate(x)).unsqueeze(-1)
        y = y.contiguous().view(B, T, C)
        out = self.proj(y)
        if self.training and self.dropout > 0:
            out = F.dropout(out, self.dropout, True)
        return out


class DenseFFN(nn.Module):
    """从 ModernBlock 中拆出的密集 FFN（SwiGLU / ReLU²），可被多层共享同一实例（--ffn_share_group）。"""

    def __init__(self, cfg):
        super().__init__()
        C = cfg["n_embd"]
        self.ffn = cfg.get("ffn", "swiglu")
        self.dropout = cfg.get("dropout", 0.0)
        if self.ffn == "relu2":
            self.w_up = nn.Linear(C, 4 * C, bias=False)
            self.w_down = nn.Linear(4 * C, C, bias=False)
        else:
            H = ffn_hidden(C, cfg.get("ffn_mult", 0.0))
            self.w_gate = nn.Linear(C, H, bias=False)
            self.w_up = nn.Linear(C, H, bias=False)
            self.w_down = nn.Linear(H, C, bias=False)

    def forward(self, x):
        p = self.dropout if self.training else 0.0
        if self.ffn == "relu2":
            m = self.w_down(F.relu(self.w_up(x)).square())
        else:
            m = self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))
        return F.dropout(m, p, True) if (self.training and p > 0) else m


def moe_expert_hidden(cfg):
    d = int(cfg.get("moe_dim", 0))
    if d > 0:
        return d
    C = cfg["n_embd"]
    base = 4 * C if cfg.get("ffn", "swiglu") == "relu2" else ffn_hidden(C)
    active = max(1, int(cfg.get("top_k_experts", 2)) + int(cfg.get("shared_experts", 1)))
    return max(64, 64 * round(base / active / 64))


class ExpertFFN(nn.Module):
    """Mini MoE 单个细粒度专家（支持 SwiGLU 与 ReLU²，与 Muon 矩阵分桶完全兼容）。"""

    def __init__(self, C, H, ffn="swiglu", dropout=0.0):
        super().__init__()
        self.ffn = ffn
        self.dropout = dropout
        if ffn == "relu2":
            self.w_up = nn.Linear(C, H, bias=False)
            self.w_down = nn.Linear(H, C, bias=False)
        else:
            self.w_gate = nn.Linear(C, H, bias=False)
            self.w_up = nn.Linear(C, H, bias=False)
            self.w_down = nn.Linear(H, C, bias=False)

    def forward(self, x):
        p = self.dropout if self.training else 0.0
        if self.ffn == "relu2":
            h = F.relu(self.w_up(x)).square()
        else:
            h = F.silu(self.w_gate(x)) * self.w_up(x)
        return F.dropout(self.w_down(h), p, self.training)


class MiniMoE(nn.Module):
    """小模型专属 Mini MoE（DeepSeek-V3 / Qwen3-MoE 架构缩微优化版）：
    1. 细粒度专家拆分 + 常驻共享专家（Shared Expert）：激活算力≈稠密 FFN，总知识容量翻倍且不爆显存；
    2. Sigmoid 亲和路由 + Aux-Loss-Free 动态偏置均衡：不往主 loss 塞辅助噪声，不塌缩不偏科；
    3. 小批量训练/预填充（N<=4096 且非量化层）走零同步 B3 固定容量 bmm 路径（searchsorted + 垃圾槽，消除 bincount/tolist 同步），
       大批量（N>4096）与量化层走精确稀疏派发，单步生成走零排序极速分支。"""

    def __init__(self, cfg):
        super().__init__()
        C = cfg["n_embd"]
        self.n_experts = int(cfg.get("n_experts", 8))
        self.top_k = min(max(1, int(cfg.get("top_k_experts", 2))), self.n_experts)
        self.n_shared = max(0, int(cfg.get("shared_experts", 1)))
        self.expert_dim = moe_expert_hidden(cfg)
        ffn = cfg.get("ffn", "swiglu")
        dropout = cfg.get("dropout", 0.0)

        self.router = nn.Linear(C, self.n_experts, bias=False)
        self.experts = nn.ModuleList([ExpertFFN(C, self.expert_dim, ffn, dropout) for _ in range(self.n_experts)])
        self.shared = ExpertFFN(C, self.expert_dim * self.n_shared, ffn, dropout) if self.n_shared > 0 else None
        self.register_buffer("expert_bias", torch.zeros(self.n_experts))
        self._last_load = None
        self.last_zloss = None

    def _route(self, x_flat):
        r_logits = self.router(x_flat).float()
        self.last_zloss = r_logits.pow(2).mean() if self.training else None
        scores = torch.sigmoid(r_logits)
        biased = scores + self.expert_bias.float()
        _, topk_idx = torch.topk(biased, k=self.top_k, dim=-1)
        topk_w = torch.gather(scores, -1, topk_idx)
        topk_w = (topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-6)).type_as(x_flat)
        return topk_idx, topk_w

    def _shared_out(self, x_flat):
        if self.shared is not None:
            return self.shared(x_flat).float()
        return torch.zeros_like(x_flat, dtype=torch.float32)

    def _forward_b3(self, x, x_flat, N, C, topk_idx, topk_w, out):
        """零同步固定容量 B3：searchsorted + 单次 bmm，若路由倾斜超容则回退精确稀疏路径（零静默丢弃）。"""
        E, K = self.n_experts, self.top_k
        flat_e = topk_idx.reshape(-1)
        flat_w = topk_w.reshape(-1).float()
        tok_all = torch.arange(N, device=x.device).repeat_interleave(K)
        cap = max(1, -(-(N * K * 5) // (4 * E)))

        order = torch.argsort(flat_e, stable=True)
        e_sorted = flat_e[order]
        offs = torch.searchsorted(e_sorted, torch.arange(E, device=x.device))
        pos = torch.arange(N * K, device=x.device) - offs.gather(0, e_sorted)
        if bool((pos >= cap).any().item()):
            return self._forward_split(x, x_flat, N, topk_idx, topk_w, out)
        slot = e_sorted * cap + pos

        tok_sorted = tok_all[order]
        buf = x_flat.new_zeros(E * cap, C)
        buf.index_add_(0, slot, x_flat[tok_sorted])
        bwbuf = torch.zeros(E * cap, 1, device=x.device, dtype=torch.float32)
        bwbuf.index_add_(0, slot, flat_w[order].unsqueeze(-1))

        bx = buf.view(E, cap, C)
        bw = bwbuf.view(E, cap, 1)
        wu = torch.stack([m.w_up.weight for m in self.experts]).to(bx.dtype)
        wd = torch.stack([m.w_down.weight for m in self.experts]).to(bx.dtype)
        if self.experts[0].ffn == "relu2":
            h = F.relu(torch.bmm(bx, wu.transpose(1, 2))).square()
        else:
            wg = torch.stack([m.w_gate.weight for m in self.experts]).to(bx.dtype)
            h = F.silu(torch.bmm(bx, wg.transpose(1, 2))) * torch.bmm(bx, wu.transpose(1, 2))
        p = self.experts[0].dropout if self.training else 0.0
        y = F.dropout(torch.bmm(h, wd.transpose(1, 2)), p, self.training).float() * bw
        out.index_add_(0, tok_sorted, y.reshape(E * cap, C)[slot])

        if self.training:
            load = torch.zeros(E, device=x.device, dtype=torch.float32)
            load.scatter_add_(0, flat_e, torch.ones_like(flat_e, dtype=torch.float32))
            self._last_load = load.detach()
        else:
            self._last_load = None
        return out.type_as(x).view(x.shape)

    def _forward_split(self, x, x_flat, N, topk_idx, topk_w, out):
        flat_idx = topk_idx.reshape(-1)
        flat_w = topk_w.reshape(-1)
        token_ids = torch.arange(N, device=x.device).repeat_interleave(self.top_k)

        order = torch.argsort(flat_idx)
        sorted_tokens = x_flat[token_ids[order]]
        sorted_w = flat_w[order]
        sorted_tids = token_ids[order]
        counts = torch.bincount(flat_idx, minlength=self.n_experts)

        if self.training:
            self._last_load = counts.float().detach()
        else:
            self._last_load = None

        counts_list = counts.tolist()
        chunks_x = sorted_tokens.split(counts_list, dim=0)
        chunks_w = sorted_w.split(counts_list, dim=0)
        chunks_tid = sorted_tids.split(counts_list, dim=0)

        for e, cnt in enumerate(counts_list):
            if cnt == 0:
                continue
            y_e = self.experts[e](chunks_x[e]) * chunks_w[e].unsqueeze(-1)
            out.index_add_(0, chunks_tid[e], y_e.float())

        return out.type_as(x).view(x.shape)

    def forward(self, x):
        B, T, C = x.shape
        x_flat = x.reshape(-1, C)
        N = x_flat.size(0)
        topk_idx, topk_w = self._route(x_flat)
        out = self._shared_out(x_flat)

        if N <= 4 and not self.training:
            idxs = topk_idx.tolist()
            for ti in range(N):
                xt = x_flat[ti:ti + 1]
                for j, e in enumerate(idxs[ti]):
                    out[ti:ti + 1].add_(self.experts[e](xt).float() * topk_w[ti, j].float())
            self._last_load = None
            return out.type_as(x).view(B, T, C)

        if N <= 4096 and type(self.experts[0].w_up) is nn.Linear:
            return self._forward_b3(x, x_flat, N, C, topk_idx, topk_w, out)
        return self._forward_split(x, x_flat, N, topk_idx, topk_w, out)

    @torch.no_grad()
    def update_bias(self, lr_bias=1e-3):
        if self._last_load is not None:
            avg = self._last_load.mean()
            self.expert_bias.add_(lr_bias * torch.sign(avg - self._last_load))
            self.expert_bias.clamp_(-2.0, 2.0)
            self._last_load = None


class ModernBlock(nn.Module):
    """Gemma-3 Peri-Norm（子层前后双 RMSNorm）+ (GQA 或 分块 GatedDeltaNet-2) + (SwiGLU/ReLU² 或 MiniMoE)。"""

    def __init__(self, cfg, is_linear=False, is_global=True, use_moe=False, shared_ffn=False):
        super().__init__()
        C = cfg["n_embd"]
        self.is_linear = is_linear
        self.use_moe = use_moe
        self.peri_norm = bool(cfg.get("peri_norm", True))
        self.ffn = cfg.get("ffn", "swiglu")
        self.dropout = cfg.get("dropout", 0.0)

        self.norm1 = RMSNorm(C)
        self.post_norm1 = RMSNorm(C) if self.peri_norm else None
        self.attn = ChunkedGatedDeltaNet(cfg) if is_linear else ModernAttention(cfg, is_global=is_global)

        self.norm2 = RMSNorm(C)
        self.post_norm2 = RMSNorm(C) if self.peri_norm else None
        if use_moe:
            self.moe = MiniMoE(cfg)
            self.ffn_mod = None
        elif shared_ffn:
            self.ffn_mod = None  # 由外部 ffn_groups 提供，本层不持有独立 FFN 权重
        elif self.ffn == "relu2":
            self.w_up = nn.Linear(C, 4 * C, bias=False)
            self.w_down = nn.Linear(4 * C, C, bias=False)
        else:
            H = ffn_hidden(C, cfg.get("ffn_mult", 0.0))
            self.w_gate = nn.Linear(C, H, bias=False)
            self.w_up = nn.Linear(C, H, bias=False)
            self.w_down = nn.Linear(H, C, bias=False)

    def forward(self, x, cos, sin, init_state=None, state_out=None, kv_cache=None, v_state=None, v_lam=None,
                ffn_override=None):
        h1 = self.norm1(x)
        if self.is_linear:
            a = self.attn(h1, init_state=init_state, state_out=state_out, kv_cache=kv_cache)
        else:
            a = self.attn(h1, cos, sin, kv_cache=kv_cache, v_state=v_state, v_lam=v_lam)
        if self.post_norm1 is not None:
            a = self.post_norm1(a)
        x = x + a

        h2 = self.norm2(x)
        if self.use_moe:
            m = self.moe(h2)
        elif ffn_override is not None:
            m = ffn_override(h2)
        elif self.ffn == "relu2":
            m = self.w_down(F.relu(self.w_up(h2)).square())
            if self.training and self.dropout > 0:
                m = F.dropout(m, self.dropout, True)
        else:
            m = self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
            if self.training and self.dropout > 0:
                m = F.dropout(m, self.dropout, True)
        if self.post_norm2 is not None:
            m = self.post_norm2(m)
        return x + m


class ModernGPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        V, T, C, L = cfg["vocab_size"], cfg["block_size"], cfg["n_embd"], cfg["n_layer"]
        hs = C // cfg["n_head"]
        if hs % 2:
            die("modern 结构要求每个头的维度（n_embd / n_head）是偶数")
        self.hybrid_ratio = max(0, int(cfg.get("hybrid_ratio", 0)))
        self.global_every = max(1, int(cfg.get("global_every", 4)))
        self.n_experts = max(1, int(cfg.get("n_experts", 1)))
        self.moe_every = max(1, int(cfg.get("moe_every", 1)))
        self.mtp = max(0, int(cfg.get("mtp", 0)))
        self.softcap = float(cfg.get("softcap", 30.0))
        self.zloss = float(cfg.get("zloss", 1e-4))

        self.ffn_share = max(1, int(cfg.get("ffn_share_group", 1)))
        if self.ffn_share > 1:
            n_ffn_groups = math.ceil(L / self.ffn_share)
            self.ffn_groups = nn.ModuleList([DenseFFN(cfg) for _ in range(n_ffn_groups)])
        else:
            self.ffn_groups = None

        self.wte = nn.Embedding(V, C)
        blocks = []
        for i in range(L):
            is_lin = (self.hybrid_ratio > 0) and ((i + 1) % (self.hybrid_ratio + 1) != 0) and (i != L - 1)
            is_glob = ((i + 1) % self.global_every == 0) or (i == L - 1)
            is_moe = (self.n_experts > 1) and ((i + 1) % self.moe_every == 0)
            shared = (self.ffn_groups is not None) and (not is_moe)
            blocks.append(ModernBlock(cfg, is_linear=is_lin, is_global=is_glob, use_moe=is_moe, shared_ffn=shared))
        self.blocks = nn.ModuleList(blocks)
        self.modern_vres = bool(cfg.get("modern_vres", False))
        if self.modern_vres:
            self.v_res_logits = nn.Parameter(torch.zeros(L))
        self.normf = RMSNorm(C)
        mtp_cfg = dict(cfg, n_experts=1)
        self.mtp_blocks = nn.ModuleList([ModernBlock(mtp_cfg, is_linear=False, is_global=True) for _ in range(self.mtp)])
        self.mtp_norms = nn.ModuleList([RMSNorm(C) for _ in range(self.mtp)])

        cos, sin = rope_cache(T, hs, float(cfg.get("rope_base", 10000.0)), float(cfg.get("rope_scale", 1.0)))
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        for name, prm in self.named_parameters():
            if prm.dim() < 2:
                continue
            std = 0.02
            if name.endswith("w_down.weight") and ".moe." not in name:
                std = 0.02 / math.sqrt(2 * L)
                ffn_mult = float(cfg.get("ffn_mult", 0.0))
                if ffn_mult > 0:
                    # --ffn_mult 的配套修正：按实际 i/d 收缩 down_proj 初始化方差，
                    # 避免「加宽 FFN」实验把初始化方差漂移也混进 loss 变化里。
                    # ffn_mult<=0（默认公式）时不触发，现有默认配置数值完全不变。
                    H_actual = ffn_hidden(C, ffn_mult)
                    std = std / math.sqrt(H_actual / C)
            elif name.endswith("proj.weight") or name.endswith("w_down.weight"):
                std = 0.02 / math.sqrt(2 * L)
            nn.init.normal_(prm, mean=0.0, std=std)
        self.aux_loss = None
        self.extra_loss = None

    @torch.no_grad()
    def update_moe_biases(self, lr_bias=1e-3):
        for b in self.blocks:
            if b.use_moe:
                b.moe.update_bias(lr_bias)

    def active_params_count(self):
        tot = sum(p.numel() for p in self.parameters())
        if self.n_experts <= 1:
            return tot
        inactive = 0
        for b in self.blocks:
            if b.use_moe:
                one_exp = sum(p.numel() for p in b.moe.experts[0].parameters())
                inactive += (b.moe.n_experts - b.moe.top_k) * one_exp
        return tot - inactive

    def _logits(self, h):
        lg = F.linear(h, self.wte.weight)
        if self.softcap > 0:
            lg = self.softcap * torch.tanh(lg / self.softcap)
        return lg

    def forward(self, idx, targets=None, delta_states=None, update_delta_states=False):
        B, T = idx.shape
        x = self.wte(idx)
        act_dt = _autocast_act_dtype(idx.device.type, x.dtype)
        if x.dtype != act_dt:
            x = x.to(act_dt)
        drop_p = self.cfg.get("dropout", 0.0)
        if self.training and drop_p > 0:
            x = F.dropout(x, drop_p, True)
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        delta_out = {} if (update_delta_states and delta_states is not None) else None
        v_state = {} if self.modern_vres else None
        for i, b in enumerate(self.blocks):
            st_in = delta_states.get(i) if delta_states is not None else None
            st_out = {} if delta_out is not None else None
            v_lam = self.v_res_logits[i] if self.modern_vres else None
            ffn_ov = self.ffn_groups[i // self.ffn_share] if (self.ffn_groups is not None and not b.use_moe) else None
            x = b(x, cos, sin, init_state=st_in, state_out=st_out, v_state=v_state, v_lam=v_lam, ffn_override=ffn_ov)
            if delta_out is not None and "S" in st_out:
                delta_out[i] = st_out["S"]
        if delta_out is not None and delta_states is not None:
            delta_states.update(delta_out)

        logits = self._logits(self.normf(x))
        self.aux_loss = None
        self.extra_loss = None
        if targets is None:
            return logits, None
        V = logits.size(-1)
        t_flat = targets.reshape(-1)
        if (not self.training) or self.zloss > 0:
            lf = logits.float().reshape(-1, V)
            loss, n_valid = masked_cross_entropy(lf, t_flat)
            if self.training and self.zloss > 0:
                z_scale = (n_valid > 0).to(lf.dtype)
                self.extra_loss = self.zloss * torch.logsumexp(lf, dim=-1).pow(2).mean() * z_scale
        else:
            loss, n_valid = masked_cross_entropy(logits.reshape(-1, V), t_flat)
        if self.training and self.n_experts > 1:
            rz = [b.moe.last_zloss for b in self.blocks if b.use_moe and b.moe.last_zloss is not None]
            if rz:
                z_scale = (n_valid > 0).to(torch.float32)
                rz_loss = 1e-4 * torch.stack(rz).mean() * z_scale
                self.extra_loss = rz_loss if self.extra_loss is None else (self.extra_loss + rz_loss)
        if self.training and self.mtp:
            aux_sum = aux_heads = None
            h = x
            for k, (blk, nm) in enumerate(zip(self.mtp_blocks, self.mtp_norms), start=1):
                if T - k <= 0:
                    break
                h = blk(h, cos, sin)
                lg = self._logits(nm(h[:, :T - k]))
                lk, nk = masked_cross_entropy(lg.reshape(-1, V), targets[:, k:].reshape(-1))
                has_k = (nk > 0).to(lk.dtype)
                term = lk * has_k
                aux_sum = term if aux_sum is None else (aux_sum + term)
                aux_heads = has_k if aux_heads is None else (aux_heads + has_k)
            if aux_sum is not None:
                self.aux_loss = aux_sum / aux_heads.clamp(min=1)
        return logits, loss

    def forward_cached(self, idx, cache=None, delta_states=None, update_delta_states=False, fp8_kv=False, return_hidden=False):
        B, T_cur = idx.shape
        pos = 0 if cache is None else cache["pos"]
        if cache is None:
            cache = {"pos": 0, "kv": {}, "fp8_kv": bool(fp8_kv)}
            if delta_states is not None:
                for i, v in delta_states.items():
                    cache["kv"][i] = {"S": v.clone()}
        x = self.wte(idx)
        act_dt = _autocast_act_dtype(idx.device.type, x.dtype)
        if x.dtype != act_dt:
            x = x.to(act_dt)
        cos = self.rope_cos[pos:pos + T_cur]
        sin = self.rope_sin[pos:pos + T_cur]
        v_state = {} if self.modern_vres else None
        use_fp8_kv = bool(cache.get("fp8_kv", False))
        max_len = self.rope_cos.size(0)
        for i, b in enumerate(self.blocks):
            kv = cache["kv"].setdefault(i, {"fp8_kv": use_fp8_kv, "max_len": max_len})
            if not b.is_linear and "fp8_kv" not in kv:
                kv["fp8_kv"] = use_fp8_kv
            if not b.is_linear and "max_len" not in kv:
                kv["max_len"] = max_len
            v_lam = self.v_res_logits[i] if self.modern_vres else None
            ffn_ov = self.ffn_groups[i // self.ffn_share] if (self.ffn_groups is not None and not b.use_moe) else None
            x = b(x, cos, sin, kv_cache=kv, v_state=v_state, v_lam=v_lam, ffn_override=ffn_ov)
            if update_delta_states and delta_states is not None and "S" in kv:
                delta_states[i] = kv["S"].detach()
        cache["pos"] = pos + T_cur
        lg = self._logits(self.normf(x))
        if return_hidden:
            return lg, cache, x
        return lg, cache


# ============================== 超级拼装（--arch super，100% 兼容已有 super 检查点） ==============================
def sinkhorn(logits, iters):
    """支持批量：logits 形状 (..., n, n)，每个矩阵各自做行、列归一化。"""
    lf = logits.float()
    P = torch.exp(lf - lf.amax(dim=(-2, -1), keepdim=True))
    for _ in range(iters):
        P = P / P.sum(-1, keepdim=True)
        P = P / P.sum(-2, keepdim=True)
    return P


def hc_step(H, f, M, pre, post):
    """mHC：H 是 (B, T, n, C) 的 n 条残差流，M 是已经算好的双随机混合矩阵。"""
    n = H.size(2)
    if n == 1:
        return H + f(H[:, :, 0]).unsqueeze(2)
    with torch.autocast(device_type=H.device.type, enabled=False):
        xin = torch.einsum("btnc,n->btc", H.float(), pre.float()).type_as(H)
    y = f(xin)
    with torch.autocast(device_type=H.device.type, enabled=False):
        return torch.einsum("mn,btnc->btmc", M, H.float()) + y.float().unsqueeze(2) * post.float().view(1, 1, n, 1)


class SuperBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        C, nh = cfg["n_embd"], cfg["n_head"]
        hs = C // nh
        self.n_head = nh
        self.dropout = cfg.get("dropout", 0.0)
        self.qk_norm = cfg.get("qk_norm", True)
        self.gated = cfg.get("gated", True)
        self.vres = cfg.get("vres", True)
        self.ffn = cfg.get("ffn", "swiglu")
        k = int(cfg.get("canon", 4))
        self.canon_k = k
        self.norm1 = RMSNorm(C)
        self.qkv = nn.Linear(C, 3 * C, bias=False)
        self.proj = nn.Linear(C, C, bias=False)
        if self.qk_norm:
            self.q_norm = RMSNorm(hs)
            self.k_norm = RMSNorm(hs)
        if self.gated:
            self.attn_gate = nn.Linear(C, C, bias=False)
        self.canon1 = nn.Conv1d(C, C, k, groups=C, bias=False, padding=k - 1) if k > 1 else None
        self.canon2 = nn.Conv1d(C, C, k, groups=C, bias=False, padding=k - 1) if k > 1 else None
        self.norm2 = RMSNorm(C)
        if self.ffn == "relu2":
            self.w_up = nn.Linear(C, 4 * C, bias=False)
            self.w_down = nn.Linear(4 * C, C, bias=False)
        else:
            H = ffn_hidden(C)
            self.w_gate = nn.Linear(C, H, bias=False)
            self.w_up = nn.Linear(C, H, bias=False)
            self.w_down = nn.Linear(H, C, bias=False)
        n = int(cfg.get("hc_n", 1))
        for j in (1, 2):
            setattr(self, f"hc_mix{j}", nn.Parameter(3.0 * torch.eye(n)))
            setattr(self, f"hc_pre{j}", nn.Parameter(torch.full((n,), 1.0 / n)))
            setattr(self, f"hc_post{j}", nn.Parameter(torch.ones(n)))

    @staticmethod
    def _canon(conv, h, cache_entry=None, step_idx=0):
        if conv is None:
            return h
        T = h.size(1)
        k = conv.kernel_size[0]
        if cache_entry is not None:
            prev = cache_entry.get(step_idx)
            if prev is None:
                # 预填充：正常因果卷积并缓存最后 k-1 帧
                out = h + conv(h.transpose(1, 2))[..., :T].transpose(1, 2)
                if T >= k - 1:
                    cache_entry[step_idx] = h[:, -(k - 1):].detach()
                else:
                    pad = torch.zeros(h.size(0), (k - 1) - T, h.size(2), device=h.device, dtype=h.dtype)
                    cache_entry[step_idx] = torch.cat([pad, h.detach()], dim=1)
                return out
            # 单步或增量滑窗卷积（与全长等价）
            win = torch.cat([prev, h], dim=1)
            cache_entry[step_idx] = win[:, -(k - 1):].detach()
            conv_y = F.conv1d(win.transpose(1, 2), conv.weight, bias=None, groups=h.size(2)).transpose(1, 2)
            return h + conv_y
        return h + conv(h.transpose(1, 2))[..., :T].transpose(1, 2)

    def attn(self, x, cos, sin, state):
        B, T, C = x.shape
        nh = self.n_head
        step_idx = state.get("cur_step", 0)
        h = self._canon(self.canon1, self.norm1(x), state.get("canon1_cache"), step_idx)
        qkv = self.qkv(h).view(B, T, 3, nh, C // nh)
        v = qkv[:, :, 2].transpose(1, 2)
        qk = qkv[:, :, :2].permute(2, 0, 3, 1, 4)
        with torch.autocast(device_type=x.device.type, enabled=False):
            qkf = qk.float()
            if self.qk_norm:
                w = torch.stack([self.q_norm.weight, self.k_norm.weight]).float().view(2, 1, 1, 1, -1)
                qkf = qkf * torch.rsqrt(qkf.pow(2).mean(-1, keepdim=True) + self.q_norm.eps) * w
            qkf = apply_rope(qkf, cos, sin)
        qk = qkf.to(v.dtype)
        q, k = qk[0], qk[1]
        if self.vres:
            if state.get("v1") is None:
                state["v1"] = v
            else:
                lam = torch.sigmoid(state["v_lam"]).to(v.dtype)
                v = (1 - lam) * v + lam * state["v1"]

        kv_cache = state.get("kv_cache")
        if kv_cache is not None:
            entry = kv_cache.setdefault(step_idx, {"fp8_kv": bool(state.get("fp8_kv", False)),
                                                   "max_len": int(state.get("max_len", 0))})
            k_full, v_full = _kv_store_update(entry, k, v)
            y = _attn_with_kv_cache(q, k_full, v_full)
        else:
            p = self.dropout if self.training else 0.0
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=p)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        if self.gated:
            y = y * torch.sigmoid(self.attn_gate(h))
        p = self.dropout if self.training else 0.0
        return F.dropout(self.proj(y), p, self.training)

    def mlp(self, x, state=None):
        step_idx = state.get("cur_step", 0) if state is not None else 0
        c2_cache = state.get("canon2_cache") if state is not None else None
        h = self._canon(self.canon2, self.norm2(x), c2_cache, step_idx)
        p = self.dropout if self.training else 0.0
        if self.ffn == "relu2":
            out = self.w_down(F.relu(self.w_up(h)).square())
        else:
            out = self.w_down(F.silu(self.w_gate(h)) * self.w_up(h))
        return F.dropout(out, p, self.training)


class SuperGPT(nn.Module):
    def __init__(self, cfg, vocab):
        super().__init__()
        self.cfg = cfg
        V, T, C, L = cfg["vocab_size"], cfg["block_size"], cfg["n_embd"], cfg["n_layer"]
        hs = C // cfg["n_head"]
        if hs % 2:
            die("super 结构要求每个头的维度（n_embd / n_head）是偶数")
        self.prelude, self.coda = int(cfg.get("prelude", 0)), int(cfg.get("coda", 0))
        if self.prelude + self.coda >= L:
            die("--prelude + --coda 必须小于 --n_layer（至少留 1 层给循环核心）")
        self.loops = max(1, int(cfg.get("loops", 1)))
        self.loops_eval = None
        self.mtp = max(0, int(cfg.get("mtp", 0)))
        self.hc_n = max(1, int(cfg.get("hc_n", 1)))
        self.hc_iters = int(cfg.get("hc_iters", 10))
        self.softcap = float(cfg.get("softcap", 0.0))
        self.zloss = float(cfg.get("zloss", 0.0))
        self.wte = nn.Embedding(V, C)
        self.engram_size = int(cfg.get("engram", 0))
        if self.engram_size:
            d = int(cfg.get("engram_dim", 64))
            self.engram2 = nn.Embedding(self.engram_size, d)
            self.engram3 = nn.Embedding(self.engram_size, d)
            self.engram_proj = nn.Linear(d, C, bias=False)
            self.engram_norm = RMSNorm(d)
            self.engram_gate = nn.Parameter(torch.zeros(C))
            if vocab is None:
                die("super 结构需要词表")
            cp = [ord(c) if len(c) == 1 else (zlib.crc32(c.encode("utf-8")) + 0x110000) for c in vocab]
            self.register_buffer("cp", torch.tensor(cp, dtype=torch.long), persistent=False)
        self.blocks = nn.ModuleList([SuperBlock(cfg) for _ in range(L)])
        self.inject = nn.Parameter(torch.zeros(self.loops * C))
        n_steps = self.prelude + self.coda + (L - self.prelude - self.coda) * self.loops
        if cfg.get("vres", True):
            self.v_res_logits = nn.Parameter(torch.zeros(n_steps))
        self.normf = RMSNorm(C)
        self.mtp_blocks = nn.ModuleList([LlamaBlock(cfg) for _ in range(self.mtp)])
        self.mtp_norms = nn.ModuleList([RMSNorm(C) for _ in range(self.mtp)])
        cos, sin = rope_cache(T, hs, float(cfg.get("rope_base", 10000.0)), float(cfg.get("rope_scale", 1.0)))
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        depth = self.prelude + self.coda + (L - self.prelude - self.coda) * self.loops
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
            elif isinstance(m, nn.Conv1d):
                nn.init.zeros_(m.weight)
        for name, prm in self.named_parameters():
            if name.endswith("proj.weight") and "engram" not in name or name.endswith("w_down.weight"):
                nn.init.normal_(prm, mean=0.0, std=0.02 / math.sqrt(2 * depth))
        if self.engram_size:
            nn.init.zeros_(self.engram_proj.weight)
        self.aux_loss = None
        self.extra_loss = None

    def _embed(self, idx, cache=None):
        x = self.wte(idx)
        if self.engram_size:
            c0 = self.cp[idx]
            if cache is not None and cache.get("prev_c") is not None:
                prev_c = cache["prev_c"]  # (B, 2)
                c_all = torch.cat([prev_c, c0], dim=1)
                c1 = c_all[:, 1:-1]
                c2 = c_all[:, :-2]
                cache["prev_c"] = c_all[:, -2:].detach()
            else:
                c1 = F.pad(c0, (1, 0))[:, :-1]
                c2 = F.pad(c0, (2, 0))[:, :-2]
                if cache is not None:
                    if c0.size(1) >= 2:
                        cache["prev_c"] = c0[:, -2:].detach()
                    else:
                        cache["prev_c"] = F.pad(c0, (2 - c0.size(1), 0)).detach()
            S = self.engram_size
            h2 = (c1 * 1000003 + c0 * 998244353 + 7) % S
            h3 = (((c2 * 1000003 + c1) % 1000000007) * 1000003 + c0 + 11) % S
            e = self.engram_proj(self.engram_norm(self.engram2(h2) + self.engram3(h3)))
            xn = F.rms_norm(x.float(), (x.size(-1),)) if hasattr(F, "rms_norm") else \
                x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-5)
            gate = torch.sigmoid((xn * self.engram_gate.float()).sum(-1, keepdim=True) / math.sqrt(x.size(-1)))
            x = x + gate.to(x.dtype) * e
        return x

    def _block(self, i, H, cos, sin, state):
        b = self.blocks[i]
        k = state.get("step", 0)
        state["cur_step"] = k
        if hasattr(self, "v_res_logits"):
            state["v_lam"] = self.v_res_logits[min(k, self.v_res_logits.numel() - 1)]
        state["step"] = k + 1
        Ms = state.get("hc_M")
        M1 = Ms[2 * i] if Ms is not None else None
        M2 = Ms[2 * i + 1] if Ms is not None else None
        H = hc_step(H, lambda z: b.attn(z, cos, sin, state), M1, b.hc_pre1, b.hc_post1)
        H = hc_step(H, lambda z: b.mlp(z, state), M2, b.hc_pre2, b.hc_post2)
        return H

    def _n_loops(self):
        if self.training and self.loops > 1:
            return int(torch.randint(max(1, self.loops - 1), self.loops + 1, (1,)).item())
        return self.loops_eval or self.loops

    def _logits(self, h):
        lg = F.linear(h, self.wte.weight)
        if self.softcap > 0:
            lg = self.softcap * torch.tanh(lg / self.softcap)
        return lg

    def forward(self, idx, targets=None):
        B, T = idx.shape
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        x = F.dropout(self._embed(idx), self.cfg.get("dropout", 0.0), self.training)
        H = x.unsqueeze(2).expand(B, T, self.hc_n, x.size(-1)).contiguous()
        state = {}
        if self.hc_n > 1:
            with torch.autocast(device_type=idx.device.type, enabled=False):
                mixes = torch.stack([m for b in self.blocks for m in (b.hc_mix1, b.hc_mix2)])
                state["hc_M"] = sinkhorn(mixes, self.hc_iters)
        L = len(self.blocks)
        for i in range(self.prelude):
            H = self._block(i, H, cos, sin, state)
        e = H
        for k in range(self._n_loops()):
            if k > 0:
                gk = torch.tanh(self.inject.view(self.loops, -1)[min(k, self.loops - 1)])
                H = H + gk.to(H.dtype).view(1, 1, 1, -1) * e
            for i in range(self.prelude, L - self.coda):
                H = self._block(i, H, cos, sin, state)
        for i in range(L - self.coda, L):
            H = self._block(i, H, cos, sin, state)
        x = H.mean(2)
        logits = self._logits(self.normf(x))
        self.aux_loss = None
        self.extra_loss = None
        if targets is None:
            return logits, None
        V = logits.size(-1)
        lf = logits.float().view(-1, V)
        loss, n_valid = masked_cross_entropy(lf, targets.reshape(-1))
        if self.training and self.zloss > 0:
            z_scale = (n_valid > 0).to(lf.dtype)
            self.extra_loss = self.zloss * torch.logsumexp(lf, dim=-1).pow(2).mean() * z_scale
        if self.training and self.mtp:
            aux_sum = aux_heads = None
            h = x
            for k, (blk, nm) in enumerate(zip(self.mtp_blocks, self.mtp_norms), start=1):
                if T - k <= 0:
                    break
                h = blk(h, cos, sin)
                lg = self._logits(nm(h[:, :T - k]))
                lk, nk = masked_cross_entropy(lg.float().reshape(-1, V), targets[:, k:].reshape(-1))
                has_k = (nk > 0).to(lk.dtype)
                term = lk * has_k
                aux_sum = term if aux_sum is None else (aux_sum + term)
                aux_heads = has_k if aux_heads is None else (aux_heads + has_k)
            if aux_sum is not None:
                self.aux_loss = aux_sum / aux_heads.clamp(min=1)
        return logits, loss

    def forward_cached(self, idx, cache=None, fp8_kv=False, return_hidden=False):
        """带 KV Cache（支持 FP8）+ Canon 滑窗缓存 + 静态 hc_M 预缓存的高速推理前向。"""
        B, T_cur = idx.shape
        pos = 0 if cache is None else cache["pos"]
        cos, sin = self.rope_cos[pos:pos + T_cur], self.rope_sin[pos:pos + T_cur]
        if cache is None:
            cache = {
                "pos": 0, "prev_c": None, "kv": {}, "canon1": {}, "canon2": {},
                "hc_M": None, "e_anchor": None, "fp8_kv": bool(fp8_kv),
            }
            if self.hc_n > 1:
                with torch.autocast(device_type=idx.device.type, enabled=False):
                    mixes = torch.stack([m for b in self.blocks for m in (b.hc_mix1, b.hc_mix2)])
                    cache["hc_M"] = sinkhorn(mixes, self.hc_iters)
        x = self._embed(idx, cache=cache)
        H = x.unsqueeze(2).expand(B, T_cur, self.hc_n, x.size(-1)).contiguous()
        state = {
            "hc_M": cache["hc_M"],
            "kv_cache": cache["kv"],
            "canon1_cache": cache["canon1"],
            "canon2_cache": cache["canon2"],
            "v1": None,
            "fp8_kv": bool(cache.get("fp8_kv", False)),
            "max_len": self.rope_cos.size(0),
        }
        L = len(self.blocks)
        for i in range(self.prelude):
            H = self._block(i, H, cos, sin, state)
        e = H
        for k in range(self._n_loops()):
            if k > 0:
                gk = torch.tanh(self.inject.view(self.loops, -1)[min(k, self.loops - 1)])
                H = H + gk.to(H.dtype).view(1, 1, 1, -1) * e
            for i in range(self.prelude, L - self.coda):
                H = self._block(i, H, cos, sin, state)
        for i in range(L - self.coda, L):
            H = self._block(i, H, cos, sin, state)
        x = H.mean(2)
        cache["pos"] = pos + T_cur
        lg = self._logits(self.normf(x))
        if return_hidden:
            return lg, cache, x
        return lg, cache


def build_model(cfg, vocab=None):
    arch = cfg.get("arch", "modern")
    if arch == "gpt2":
        die("本脚本已彻底移除老旧 GPT-2 架构；请使用 --arch modern（默认）/ super / llama")
    if arch == "modern":
        return ModernGPT(cfg)
    if arch == "super":
        return SuperGPT(cfg, vocab)
    if arch == "llama":
        return LlamaGPT(cfg)
    die(f"不认识的结构 {arch}")


# ============================== Muon 优化器（--optim muon） ==============================
POLAR_COEFFS = [
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
]


def newton_schulz5(G, steps=5, eps=1e-7, polar=False):
    squeeze = G.dim() == 2
    if squeeze:
        G = G.unsqueeze(0)
    nrm = G.float().norm(dim=(-2, -1), keepdim=True) * (1.01 if polar else 1.0) + eps
    X = G.float() / nrm
    X = X.half() if G.is_cuda else X
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.mT
    for i in range(steps):
        a, b, c = POLAR_COEFFS[min(i, len(POLAR_COEFFS) - 1)] if polar else (3.4445, -4.7750, 2.0315)
        A = torch.bmm(X, X.mT)
        B = torch.baddbmm(A, A, A, beta=b, alpha=c)
        X = torch.baddbmm(X, B, X, beta=a, alpha=1.0)
    if transposed:
        X = X.mT
    return X[0] if squeeze else X


def _foreach_copy_stacked(dst, stacked):
    srcs = list(stacked.unbind(0))
    if hasattr(torch, "_foreach_copy_"):
        torch._foreach_copy_(dst, srcs)
    else:
        for d_, s_ in zip(dst, srcs):
            d_.copy_(s_)


class MuonWithAdamW(torch.optim.Optimizer):
    """Muon（同形状分桶 bmm + _foreach_* + Polar Express + NorMuon + Cautious）+ AdamW。"""

    def __init__(self, groups, lr, betas, eps, momentum, ns_steps, polar=False, normuon=False, cautious=False):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=0.0, momentum=momentum,
                        ns_steps=ns_steps, use_muon=False, lr_mult=1.0)
        super().__init__(groups, defaults)
        self.polar, self.normuon, self.cautious = polar, normuon, cautious

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            ps = [p for p in g["params"] if p.grad is not None]
            if not ps:
                continue
            lr = g["lr"] * g["lr_mult"]
            wd = g["weight_decay"]
            if g["use_muon"]:
                buckets = {}
                for p in ps:
                    buckets.setdefault((tuple(p.shape), p.dtype), []).append(p)
                for bp in buckets.values():
                    self._muon_bucket(bp, g, lr, wd)
            else:
                self._adamw_group(ps, g, lr, wd)

    def _muon_bucket(self, ps, g, lr, wd):
        mom = g["momentum"]
        bufs = []
        for p in ps:
            st = self.state[p]
            if "momentum_buffer" not in st:
                st["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)
            bufs.append(st["momentum_buffer"])
        G = torch.stack([p.grad for p in ps]).float()
        Bf = torch.stack(bufs)
        Bf.mul_(mom).add_(G)
        _foreach_copy_stacked(bufs, Bf)
        U = G.add(Bf, alpha=mom)
        O = newton_schulz5(U, g["ns_steps"], polar=self.polar).float()
        if self.normuon:
            rows = []
            for p in ps:
                st = self.state[p]
                if "row_v" not in st:
                    st["row_v"] = torch.zeros(p.size(0), 1, device=p.device, dtype=torch.float32)
                rows.append(st["row_v"])
            RV = torch.stack(rows)
            RV.mul_(0.95).add_(O.pow(2).mean(-1, keepdim=True), alpha=0.05)
            _foreach_copy_stacked(rows, RV)
            rms0 = O.pow(2).mean(dim=(-2, -1), keepdim=True).sqrt()
            O = O / (RV.sqrt() + 1e-8)
            O = O * (rms0 / (O.pow(2).mean(dim=(-2, -1), keepdim=True).sqrt() + 1e-8))
        if self.cautious:
            mask = (O * G > 0).to(O.dtype)
            O = O * mask * (mask[0].numel() / mask.sum(dim=(-2, -1), keepdim=True).clamp(min=1))
        O.mul_(0.2 * math.sqrt(max(ps[0].size(0), ps[0].size(1))))
        if wd:
            torch._foreach_mul_(ps, 1 - lr * wd)
        torch._foreach_add_(ps, list(O.to(ps[0].dtype).unbind(0)), alpha=-lr)

    def _adamw_group(self, ps, g, lr, wd):
        b1, b2 = g["betas"]
        ms, vs, bc1, bc2 = [], [], [], []
        for p in ps:
            st = self.state[p]
            if "exp_avg" not in st:
                st["step"] = 0
                st["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
            st["step"] += 1
            t = st["step"]
            ms.append(st["exp_avg"])
            vs.append(st["exp_avg_sq"])
            bc1.append(1 - b1 ** t)
            bc2.append(1 - b2 ** t)
        grads = [p.grad if p.grad.dtype == torch.float32 else p.grad.float() for p in ps]
        torch._foreach_lerp_(ms, grads, 1 - b1)
        torch._foreach_mul_(vs, b2)
        torch._foreach_addcmul_(vs, grads, grads, value=1 - b2)
        den = torch._foreach_div(vs, bc2)
        torch._foreach_sqrt_(den)
        torch._foreach_add_(den, g["eps"])
        upd = torch._foreach_div(ms, bc1)
        torch._foreach_div_(upd, den)
        if self.cautious:
            mk = torch._foreach_mul(upd, grads)
            torch._foreach_sign_(mk)
            torch._foreach_clamp_min_(mk, 0.0)
            cnt = torch.stack(torch._foreach_norm(mk, 1)).clamp(min=1)
            numel = torch.tensor([x.numel() for x in mk], device=cnt.device, dtype=cnt.dtype)
            scales = (numel / cnt).tolist()
            torch._foreach_mul_(upd, mk)
            torch._foreach_mul_(upd, scales)
        if wd:
            torch._foreach_mul_(ps, 1 - lr * wd)
        torch._foreach_add_(ps, [u.to(p.dtype) for u, p in zip(upd, ps)], alpha=-lr)


def build_optimizer(model, a, device):
    if a.optim == "adamw":
        decay, no_decay = [], []
        for name, prm in model.named_parameters():
            (decay if prm.dim() >= 2 and ".hc_" not in name else no_decay).append(prm)
        return torch.optim.AdamW(
            [{"params": decay, "weight_decay": a.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
            lr=a.lr, betas=(a.beta1, a.beta2), eps=1e-8,
            **({"fused": True} if device == "cuda" else {}),
        )
    muon, emb, other = [], [], []
    moe_adamw = getattr(a, "moe_optim", "muon") == "adamw"
    for name, prm in model.named_parameters():
        if prm.dim() == 2 and name not in ("wte.weight", "wpe.weight") and "engram2" not in name \
                and "engram3" not in name and ".hc_" not in name and "w_alpha" not in name \
                and not name.endswith("router.weight") and not (moe_adamw and ".experts." in name):
            muon.append(prm)
        elif prm.dim() >= 2 and ".hc_" not in name and not name.endswith("router.weight"):
            emb.append(prm)
        else:
            other.append(prm)
    groups = [
        {"params": muon, "use_muon": True, "weight_decay": a.weight_decay, "lr_mult": a.muon_lr_mult},
        {"params": emb, "weight_decay": a.weight_decay},
        {"params": other, "weight_decay": 0.0},
    ]
    groups = [g for g in groups if g["params"]]
    n_m = sum(p.numel() for p in muon)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"Muon 管 {len(muon)} 个矩阵、{n_m:,} 参数（{n_m / n_all * 100:.1f}%），其余用 AdamW；"
          f"momentum={a.muon_momentum} lr 倍数={a.muon_lr_mult}")
    return MuonWithAdamW(
        groups, lr=a.lr, betas=(a.beta1, a.beta2), eps=1e-8,
        momentum=a.muon_momentum, ns_steps=a.muon_ns_steps,
        polar=bool(a.muon_polar), normuon=a.normuon, cautious=a.cautious,
    )


# ============================== 工具 ==============================
DEFAULT_ROPE_SCALE = 2.0  # 默认全开：新训练默认 NTK-RoPE 2x 扩窗


def die(msg):
    print("错误：" + msg, file=sys.stderr)
    sys.exit(1)


def train_rope_scale(a):
    """--rope_scale 未显式指定时，新训练默认启用 DEFAULT_ROPE_SCALE（NTK 扩窗）。"""
    return DEFAULT_ROPE_SCALE if a.rope_scale is None else float(a.rope_scale)


def ckpt_rope_scale(a, cfg):
    """生成/对话：未显式给 --rope_scale 时沿用检查点训练时的倍率，避免破坏旧模型的位置编码。"""
    return float(cfg.get("rope_scale", 1.0)) if a.rope_scale is None else float(a.rope_scale)


# ============================== FP8 / NVFP4 / Hadamard-16 / INT8 / INT4 精度引擎 ==============================
_FP8_HW_OK = None
_FP8_DTYPE_CACHE = {}
_HAD16_CACHE = {}
_NVFP4_LUT_CACHE = {}
_NVFP4_THRESH_CACHE = {}
FP8_MAX_E4M3 = 448.0


def has_fp8_dtype(device):
    if device in _FP8_DTYPE_CACHE:
        return _FP8_DTYPE_CACHE[device]
    ok = False
    if hasattr(torch, "float8_e4m3fn"):
        try:
            _ = torch.ones(1, device=device, dtype=torch.float32).to(torch.float8_e4m3fn)
            ok = True
        except Exception:
            ok = False
    _FP8_DTYPE_CACHE[device] = ok
    return ok


def has_fp8_hw(device):
    global _FP8_HW_OK
    if _FP8_HW_OK is not None:
        return _FP8_HW_OK
    if device != "cuda" or not hasattr(torch, "float8_e4m3fn") or not hasattr(torch, "_scaled_mm"):
        _FP8_HW_OK = False
        return False
    try:
        if torch.cuda.get_device_capability() < (8, 9):
            _FP8_HW_OK = False
            return False
        a = torch.ones(16, 16, device="cuda", dtype=torch.float8_e4m3fn)
        b = torch.ones(16, 16, device="cuda", dtype=torch.float8_e4m3fn).t()
        s = torch.ones((), device="cuda", dtype=torch.float32)
        res = torch._scaled_mm(a, b, scale_a=s, scale_b=s, out_dtype=torch.float16)
        _ = res[0] if isinstance(res, tuple) else res
        _FP8_HW_OK = True
    except Exception:
        _FP8_HW_OK = False
    return _FP8_HW_OK


def _get_hadamard16(device, dtype):
    key = (str(device), dtype)
    if key not in _HAD16_CACHE:
        h = torch.tensor([[1.0]], device=device, dtype=torch.float32)
        for _ in range(4):
            h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        _HAD16_CACHE[key] = (h * 0.25).to(dtype).contiguous()
    return _HAD16_CACHE[key]


def _apply_had16(t):
    h = _get_hadamard16(t.device, t.dtype)
    return (t.reshape(-1, 16) @ h).reshape(t.shape)


def _get_nvfp4_lut(device):
    key = str(device)
    if key not in _NVFP4_LUT_CACHE:
        vals = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
        _NVFP4_LUT_CACHE[key] = torch.tensor(vals, device=device, dtype=torch.float32)
    return _NVFP4_LUT_CACHE[key]


def _get_nvfp4_thresh(device):
    key = str(device)
    if key not in _NVFP4_THRESH_CACHE:
        _NVFP4_THRESH_CACHE[key] = torch.tensor(
            [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=device, dtype=torch.float32
        )
    return _NVFP4_THRESH_CACHE[key]


def _nvfp4_scales_and_codes(t):
    orig_shape = t.shape
    tf = t.detach().float()
    tg = tf.reshape(*orig_shape[:-1], orig_shape[-1] // 16, 16)
    global_amax = tf.abs().max().clamp(min=1e-12)
    global_scale = (global_amax / (FP8_MAX_E4M3 * 6.0)).clamp(min=1e-12)
    local_amax = tg.abs().amax(dim=-1, keepdim=True)
    local_raw = (local_amax * (1.0 / (6.0 * global_scale))).clamp(min=0.0, max=FP8_MAX_E4M3)
    if has_fp8_dtype(str(t.device.type)):
        local_q = local_raw.to(torch.float8_e4m3fn)
        local_f = local_q.float()
    else:
        m, e = torch.frexp(local_raw)
        local_f = torch.where(local_raw > 0, torch.ldexp(torch.round(m * 8.0) / 8.0, e), torch.zeros_like(local_raw))
        local_f = local_f.clamp(max=FP8_MAX_E4M3)
        local_q = local_f.half()
    eff_scale = local_f * global_scale
    safe_inv = torch.where(eff_scale > 0, 1.0 / eff_scale.clamp(min=1e-30), torch.zeros_like(eff_scale))
    u = (tg * safe_inv).clamp(-6.0, 6.0)
    thresh = _get_nvfp4_thresh(t.device)
    mag_idx = (u.abs().unsqueeze(-1) >= thresh).sum(dim=-1).to(torch.uint8)
    code = mag_idx | ((u < 0).to(torch.uint8) << 3)
    return code, local_q, global_scale, eff_scale


def _sim_nvfp4(t):
    code, _, _, eff_scale = _nvfp4_scales_and_codes(t)
    lut = _get_nvfp4_lut(t.device)
    return (lut[code.long()] * eff_scale).reshape(t.shape).type_as(t)


class _NVFP4STEQuant(torch.autograd.Function):
    @staticmethod
    def forward(ctx, t):
        return _sim_nvfp4(t)

    @staticmethod
    def backward(ctx, grad_out):
        return grad_out


def _to_fp8_e4m3(t):
    amax = t.detach().abs().max().float().clamp(min=1e-12)
    scale = amax / FP8_MAX_E4M3
    inv_scale = FP8_MAX_E4M3 / amax
    q = (t.float() * inv_scale).clamp(-FP8_MAX_E4M3, FP8_MAX_E4M3).to(torch.float8_e4m3fn)
    return q, scale


def _sim_fp8_e4m3(t):
    amax = t.detach().abs().max().float().clamp(min=1e-12)
    scale = amax / FP8_MAX_E4M3
    inv_scale = FP8_MAX_E4M3 / amax
    scaled = (t.float() * inv_scale).clamp(-FP8_MAX_E4M3, FP8_MAX_E4M3)
    if has_fp8_dtype(str(t.device.type)):
        return (scaled.to(torch.float8_e4m3fn).float() * scale).type_as(t)
    # 兼容极老版 PyTorch：按 3-bit 尾数近似量化到 E4M3 网格
    m, e = torch.frexp(scaled)
    mq = torch.round(m * 8.0) / 8.0
    return (torch.ldexp(mq, e) * scale).type_as(t)


class _FP8STEQuant(torch.autograd.Function):
    @staticmethod
    def forward(ctx, t):
        return _sim_fp8_e4m3(t)

    @staticmethod
    def backward(ctx, grad_out):
        return grad_out


class _FP8Matmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        orig_shape = x.shape
        K = orig_shape[-1]
        x2d = x.reshape(-1, K)
        M = x2d.size(0)
        pad = (16 - M % 16) % 16
        xp = F.pad(x2d, (0, 0, 0, pad)) if pad else x2d
        xq, sx = _to_fp8_e4m3(xp.contiguous())
        wq, sw = _to_fp8_e4m3(w.contiguous())
        out_dt = torch.bfloat16 if x.dtype == torch.bfloat16 else torch.float16
        res = torch._scaled_mm(xq, wq.t(), scale_a=sx, scale_b=sw, out_dtype=out_dt)
        y = (res[0] if isinstance(res, tuple) else res)[:M]
        ctx.save_for_backward(xq, sx, wq, sw)
        ctx.meta = (M, pad, orig_shape, x.dtype, w.dtype)
        return (y if y.dtype == x.dtype else y.to(x.dtype)).view(*orig_shape[:-1], w.size(0))

    @staticmethod
    def backward(ctx, grad_y):
        xq, sx, wq, sw = ctx.saved_tensors
        M, pad, orig_shape, x_dtype, w_dtype = ctx.meta
        N = wq.size(0)
        gy2d = grad_y.reshape(M, N)
        gyp = F.pad(gy2d, (0, 0, 0, pad)) if pad else gy2d

        # grad_y 只量化一次；wq 与 xq 直接复用前向缓存的 FP8 张量和缩放，省去 3 次量化与 1 次 FP32 反量化
        gy_q, sg = _to_fp8_e4m3(gyp.contiguous())
        wt_q = wq.t().contiguous()
        out_x_dt = torch.bfloat16 if x_dtype == torch.bfloat16 else torch.float16
        rx = torch._scaled_mm(gy_q, wt_q.t(), scale_a=sg, scale_b=sw, out_dtype=out_x_dt)
        gx_raw = (rx[0] if isinstance(rx, tuple) else rx)[:M]
        gx = (gx_raw if gx_raw.dtype == x_dtype else gx_raw.to(x_dtype)).view(orig_shape)

        gy_T_q = gy_q.t().contiguous()
        x_col_q = xq.t().contiguous()
        out_w_dt = torch.bfloat16 if w_dtype == torch.bfloat16 else torch.float16
        rw = torch._scaled_mm(gy_T_q, x_col_q.t(), scale_a=sg, scale_b=sx, out_dtype=out_w_dt)
        gw_raw = rw[0] if isinstance(rw, tuple) else rw
        gw = gw_raw if gw_raw.dtype == w_dtype else gw_raw.to(w_dtype)
        return gx, gw


class FP8Linear(nn.Linear):
    """兼容标准 nn.Linear 状态字典键名的 FP8 线性层（40/50 系硬件 _scaled_mm，其余设备 STE 模拟）。"""

    def __init__(self, src: nn.Linear, use_hw: bool):
        nn.Module.__init__(self)
        self.in_features = src.in_features
        self.out_features = src.out_features
        self.weight = src.weight
        self.bias = src.bias
        self.use_hw = use_hw

    def forward(self, x):
        if x.numel() == 0:
            return F.linear(x, self.weight, self.bias)
        w = self.weight.to(x.dtype) if self.weight.dtype != x.dtype else self.weight
        if self.use_hw and x.is_cuda and self.bias is None:
            return _FP8Matmul.apply(x, w)
        return F.linear(_FP8STEQuant.apply(x), _FP8STEQuant.apply(w), self.bias)


class NVFP4Linear(nn.Linear):
    """NVFP4（E2M1 + 组16 FP8/FP32 两级缩放 + Hadamard-16 正交平滑）QAT 线性层。
    保持 weight 参数名（100% 兼容检查点与 Muon）；40 系用原生 FP8 _scaled_mm 执行 W4A8 协同训练。"""

    def __init__(self, src: nn.Linear, use_hw_fp8: bool, use_hadamard: bool = True):
        nn.Module.__init__(self)
        self.in_features = src.in_features
        self.out_features = src.out_features
        self.weight = src.weight
        self.bias = src.bias
        self.use_hw_fp8 = use_hw_fp8
        self.use_hadamard = use_hadamard

    def forward(self, x):
        if x.numel() == 0:
            return F.linear(x, self.weight, self.bias)
        xh = _apply_had16(x) if self.use_hadamard else x
        w_cast = self.weight.to(xh.dtype) if self.weight.dtype != xh.dtype else self.weight
        wh = _apply_had16(w_cast) if self.use_hadamard else w_cast
        wq = _NVFP4STEQuant.apply(wh)
        if self.use_hw_fp8 and x.is_cuda and self.bias is None:
            return _FP8Matmul.apply(xh, wq)
        return F.linear(_FP8STEQuant.apply(xh), wq, self.bias)


class QuantLinear(nn.Module):
    """推理专用权重量化层（fp8 支持原生 _scaled_mm；nvfp4/int4 按 4-bit 打包省显存存储并在矩阵乘前动态解包/反量化，M>=16 时 nvfp4 可转走 FP8 _scaled_mm）。"""

    def __init__(self, src: nn.Linear, mode: str, use_hw_fp8: bool = False, use_hadamard: bool = True):
        super().__init__()
        self.in_features = src.in_features
        self.out_features = src.out_features
        self.mode = mode
        self.use_hw_fp8 = use_hw_fp8
        self.use_hadamard = use_hadamard
        self.register_buffer("bias_buf", src.bias.detach().clone() if src.bias is not None else None)
        w = src.weight.detach().float()
        if mode == "fp8":
            if has_fp8_dtype(str(w.device.type)):
                q, s = _to_fp8_e4m3(w.contiguous())
                self.register_buffer("w_q", q)
                self.register_buffer("scale", s)
            else:
                self.mode = "int8"
                mode = "int8"
        if mode == "nvfp4":
            w_proc = _apply_had16(w) if self.use_hadamard else w
            code, local_q, global_scale, _ = _nvfp4_scales_and_codes(w_proc)
            code_flat = code.view(self.out_features, self.in_features)
            packed = (code_flat[:, 0::2] & 0x0F) | ((code_flat[:, 1::2] & 0x0F) << 4)
            self.register_buffer("w_q", packed.contiguous())
            self.register_buffer("local_scale", local_q.contiguous())
            self.register_buffer("global_scale", global_scale.reshape(()))
        elif mode == "int8":
            amax = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
            scale = (amax / 127.0).half()
            q = torch.round(w / scale.float()).clamp(-127, 127).to(torch.int8)
            self.register_buffer("w_q", q)
            self.register_buffer("scale", scale)
        elif mode == "int4":
            gs = 64 if self.in_features % 64 == 0 else (32 if self.in_features % 32 == 0 else 16)
            self.group_size = gs
            n_g = self.in_features // gs
            wg = w.view(self.out_features, n_g, gs)
            amax = wg.abs().amax(dim=2, keepdim=True).clamp(min=1e-8)
            scale = (amax / 7.0).half()
            q = (torch.round(wg / scale.float()).clamp(-8, 7).to(torch.int16) + 8).to(torch.uint8)
            q_flat = q.view(self.out_features, self.in_features)
            packed = (q_flat[:, 0::2] & 0x0F) | ((q_flat[:, 1::2] & 0x0F) << 4)
            self.register_buffer("w_q", packed.contiguous())
            self.register_buffer("scale", scale)

    def forward(self, x):
        if self.mode == "fp8":
            if self.use_hw_fp8 and x.is_cuda and self.bias_buf is None and x.numel() > 0:
                K = x.shape[-1]
                x2d = x.reshape(-1, K)
                M = x2d.size(0)
                pad = (16 - M % 16) % 16
                xp = F.pad(x2d, (0, 0, 0, pad)) if pad else x2d
                xq, sx = _to_fp8_e4m3(xp.contiguous())
                res = torch._scaled_mm(
                    xq, self.w_q.t(), scale_a=sx, scale_b=self.scale,
                    out_dtype=(torch.bfloat16 if x.dtype == torch.bfloat16 else torch.float16),
                )
                y = (res[0] if isinstance(res, tuple) else res)[:M]
                return y.to(x.dtype).view(*x.shape[:-1], self.out_features)
            w = (self.w_q.float() * self.scale).type_as(x)
            return F.linear(x, w, self.bias_buf)
        if self.mode == "nvfp4":
            lo = (self.w_q & 0x0F).long()
            hi = ((self.w_q >> 4) & 0x0F).long()
            lut = _get_nvfp4_lut(x.device)
            codes = torch.stack([lo, hi], dim=-1).view(self.out_features, self.in_features // 16, 16)
            w = (lut[codes] * (self.local_scale.float() * self.global_scale.float())).view(
                self.out_features, self.in_features
            )
            xh = _apply_had16(x) if self.use_hadamard else x
            if self.use_hw_fp8 and x.is_cuda and self.bias_buf is None and x.numel() > 0:
                x2d = xh.reshape(-1, self.in_features)
                M = x2d.size(0)
                if M >= 16:
                    pad = (16 - M % 16) % 16
                    xp = F.pad(x2d, (0, 0, 0, pad)) if pad else x2d
                    xq, sx = _to_fp8_e4m3(xp.contiguous())
                    wq, sw = _to_fp8_e4m3(w.contiguous())
                    res = torch._scaled_mm(
                        xq, wq.t(), scale_a=sx, scale_b=sw,
                        out_dtype=(torch.bfloat16 if x.dtype == torch.bfloat16 else torch.float16),
                    )
                    y = (res[0] if isinstance(res, tuple) else res)[:M]
                    return y.to(x.dtype).view(*x.shape[:-1], self.out_features)
            return F.linear(xh, w.to(x.dtype), self.bias_buf)
        if self.mode == "int8":
            w = (self.w_q.to(x.dtype) * self.scale.to(x.dtype))
            return F.linear(x, w, self.bias_buf)
        lo = (self.w_q & 0x0F).to(torch.int8) - 8
        hi = ((self.w_q >> 4) & 0x0F).to(torch.int8) - 8
        n_g = self.in_features // self.group_size
        w = torch.stack([lo, hi], dim=-1).view(self.out_features, n_g, self.group_size).to(x.dtype) * self.scale.to(x.dtype)
        return F.linear(x, w.view(self.out_features, self.in_features), self.bias_buf)


def apply_fp8(model, use_hw):
    cnt = 0
    for mod in model.modules():
        for name, child in list(mod.named_children()):
            if isinstance(child, nn.Linear) and not isinstance(child, (FP8Linear, NVFP4Linear)) \
                    and child.bias is None and child.in_features % 16 == 0 and child.out_features % 16 == 0:
                setattr(mod, name, FP8Linear(child, use_hw=use_hw))
                cnt += 1
    return cnt


def apply_fp8_fp4(model, use_hw_fp8, use_hadamard=True):
    """敏感度感知混合精度：Attention/线性注意力投影用 FP8，大块 FFN/MoE 专家用 NVFP4(+Hadamard-16)，门控路由保持 FP16。"""
    n_fp8, n_nv4 = 0, 0

    def _walk(mod, path=""):
        nonlocal n_fp8, n_nv4
        for name, child in list(mod.named_children()):
            sub = f"{path}.{name}" if path else name
            if isinstance(child, nn.Linear) and not isinstance(child, (FP8Linear, NVFP4Linear)) \
                    and child.bias is None and child.in_features % 16 == 0 and child.out_features % 16 == 0:
                if name in ("router", "w_alpha", "w_beta"):
                    continue
                if name in ("w_gate", "w_up", "w_down") and "mtp_blocks" not in sub:
                    setattr(mod, name, NVFP4Linear(child, use_hw_fp8=use_hw_fp8, use_hadamard=use_hadamard))
                    n_nv4 += 1
                else:
                    setattr(mod, name, FP8Linear(child, use_hw=use_hw_fp8))
                    n_fp8 += 1
            else:
                _walk(child, sub)

    _walk(model)
    return n_fp8, n_nv4


def apply_quant(model, mode, device, keep_last_trainable=False, use_hadamard=True):
    if mode == "none":
        return 0
    use_hw_fp8 = has_fp8_hw(device) if mode in ("fp8", "mix", "nvfp4") else False
    skip_mod = model.blocks[-1] if (keep_last_trainable and hasattr(model, "blocks") and len(model.blocks) > 0) else None
    cnt = 0

    def _walk(m, path=""):
        nonlocal cnt
        if m is skip_mod:
            return
        for name, child in list(m.named_children()):
            sub = f"{path}.{name}" if path else name
            if isinstance(child, nn.Linear) and child.in_features % 16 == 0 and child.out_features % 16 == 0:
                if mode == "mix":
                    if name in ("router", "w_alpha", "w_beta"):
                        continue
                    layer_mode = "nvfp4" if (name in ("w_gate", "w_up", "w_down") and "mtp_blocks" not in sub) else "fp8"
                else:
                    layer_mode = mode
                setattr(m, name, QuantLinear(child, mode=layer_mode, use_hw_fp8=use_hw_fp8, use_hadamard=use_hadamard))
                cnt += 1
            else:
                _walk(child, sub)

    _walk(model)
    return cnt


@torch.no_grad()
def apply_qk_clip(model, max_rms):
    """Kimi K2 风格 QK-Clip：限制 Q/K 投影行 RMS，防止 Muon 训练早期或深层注意力 logit 尖峰爆炸。"""
    if not max_rms or max_rms <= 0:
        return
    for mod in model.modules():
        if hasattr(mod, "wq") and hasattr(mod, "wk") and hasattr(mod, "hs"):
            for proj in (mod.wq, mod.wk):
                w = proj.weight
                rms = w.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-8)
                w.mul_((max_rms / rms).clamp(max=1.0).to(w.dtype))
        elif hasattr(mod, "qkv") and hasattr(mod, "n_head"):
            w = mod.qkv.weight
            qk_rows = 2 * w.size(0) // 3
            w_qk = w[:qk_rows]
            rms = w_qk.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-8)
            w_qk.mul_((max_rms / rms).clamp(max=1.0).to(w.dtype))


def _unwrap(m):
    return getattr(m, "_orig_mod", m)


def _safe_compile_method(owner, attr_name, **compile_kw):
    import importlib.util
    if importlib.util.find_spec("triton") is None or not hasattr(torch, "compile"):
        return
    orig_fn = getattr(owner, attr_name)
    compiled_fn = torch.compile(orig_fn, **compile_kw)
    active = False

    def _wrapped(*args, **kwargs):
        nonlocal active
        if active:
            return compiled_fn(*args, **kwargs)
        try:
            out = compiled_fn(*args, **kwargs)
            active = True
            setattr(owner, attr_name, compiled_fn)
            return out
        except Exception as e:
            print(f"提示：torch.compile 首次图编译失败（Windows 常见于缺 Triton/编译器），自动回退 eager：{e}")
            setattr(owner, attr_name, orig_fn)
            return orig_fn(*args, **kwargs)

    setattr(owner, attr_name, _wrapped)


def maybe_compile_model(model, do_compile, for_infer=False, quiet_disabled=False):
    if not do_compile:
        if not quiet_disabled:
            print("提示：已关闭 torch.compile（--no_compile，eager 运行）")
        return model
    import importlib.util
    if importlib.util.find_spec("triton") is None:
        print("提示：未安装 triton，跳过 torch.compile（eager 运行）")
        return model
    if not hasattr(torch, "compile"):
        print("提示：当前 PyTorch 不支持 torch.compile，跳过图编译")
        return model
    try:
        _safe_compile_method(model, "forward")
        if for_infer and hasattr(model, "forward_cached"):
            _safe_compile_method(model, "forward_cached", dynamic=True)
        print("已启用 torch.compile 图编译（首次运行生效，若环境不支持将自动回退 eager）")
    except Exception as e:
        print(f"提示：torch.compile 不可用（Windows 常见于缺 Triton），自动回退 eager：{e}")
    return model


def make_grad_scaler(device, eff_dtype):
    enabled = (device == "cuda" and eff_dtype in ("fp16", "fp8", "fp8_fp4"))
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def pick_device(name):
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        die("没有可用的 CUDA 显卡。请确认装的是 CUDA 版 PyTorch，并且驱动正常（nvidia-smi）。")
    return name


def resolve_dtype(device, dtype):
    bf16_ok = (device == "cuda" and hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported())
    if device != "cuda":
        if dtype in ("auto", "bf16", "fp16"):
            return "fp32"
        return dtype
    if dtype == "auto":
        return "bf16" if bf16_ok else "fp16"
    if dtype == "bf16" and not bf16_ok:
        return "fp16"
    return dtype


def autocast_ctx(device, dtype):
    eff = resolve_dtype(device, dtype)
    if device == "cuda":
        if eff == "bf16":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        if eff in ("fp16", "fp8", "fp8_fp4"):
            return torch.autocast("cuda", dtype=torch.float16)
    return torch.autocast("cpu", enabled=False)


def warmup_steps(total, warmup_arg):
    if warmup_arg >= 0:
        return max(1, warmup_arg)
    return max(1, max(1, total) // 20)


def lr_at(step, max_lr, warmup, total, min_ratio, sched="cosine", decay_frac=0.2, wsd_decay="sqrt"):
    min_lr = max_lr * min_ratio
    if step <= warmup:
        return max_lr * step / max(1, warmup)
    if step >= total:
        return min_lr
    if sched == "wsd":
        d0 = total - max(1, int(total * decay_frac))
        if step <= d0:
            return max_lr
        prog = (step - d0) / max(1, total - d0)
        if wsd_decay == "sqrt":
            prog = math.sqrt(prog)
        return max_lr + (min_lr - max_lr) * prog
    prog = (step - warmup) / max(1, total - warmup)
    return min_lr + (max_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * prog))


def read_text(path):
    if not os.path.isfile(path):
        die(f"找不到文本文件 {path}")
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def load_bin_dataset(path):
    try:
        import numpy as np
    except ImportError:
        die("读二进制语料需要 numpy：pip install numpy")
    mp = os.path.join(path, "meta.json")
    if not os.path.isfile(mp):
        die(f"{path} 是文件夹，但里面没有 meta.json。请先用 prepare_data.py 生成")
    with open(mp, encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("format") != "mini_llm_bin_v1":
        die(f"{mp} 格式不认识：{meta.get('format')}")
    vocab = meta.get("vocab")
    if not isinstance(vocab, list) or len(vocab) == 0:
        die(f"{mp} 里的 vocab 为空或格式无效")
    v_len = len(vocab)
    arrs = {}
    for k in ("train", "val"):
        fp = os.path.join(path, k + ".bin")
        if not os.path.isfile(fp):
            die(f"找不到 {fp}")
        arrs[k] = np.memmap(fp, dtype=np.dtype("<u2"), mode="r")
        if len(arrs[k]) != meta[k + "_tokens"]:
            die(f"{fp} 的长度 {len(arrs[k])} 和 meta.json 记录的 {meta[k + '_tokens']} 不一致")
        if len(arrs[k]) == 0 or int(arrs[k].max()) >= v_len:
            die(f"{fp} 含越界或空 token ID（vocab_size={v_len}）")
    return meta, arrs["train"], arrs["val"]


def try_load_bin_labels(path, split, meta):
    """可选加载 SFT loss 掩码标签（{split}_lbl.bin，int16，-100=忽略 / token id=计损）。
    不存在时返回 None（保持纯 LM 预训练的现有行为完全不变，向后兼容）。
    标签文件约定与 data.py 的 encode_row() 输出一致：与 ids 同长度、同位置，
    计损位置 lbl[j]==ids[j]，其余为 IGNORE(-100)；训练时需配合 shift（labels[1:] 对应 idx[:-1]）使用。
    """
    import numpy as np
    fp = os.path.join(path, f"{split}_lbl.bin")
    if not os.path.isfile(fp):
        return None
    arr = np.memmap(fp, dtype=np.dtype("<i2"), mode="r")
    expect = meta.get(f"{split}_tokens")
    if expect is not None and len(arr) != expect:
        die(f"{fp} 的长度 {len(arr)} 和 meta.json 记录的 {expect} 不一致")
    return arr


@torch.no_grad()
def evaluate(model, val, T, n_windows, eval_bs, device, dtype, val_lbl=None):
    if n_windows <= 0 or eval_bs <= 0:
        return float("nan")
    model.eval()
    total, count = 0.0, 0
    starts = torch.arange(n_windows, device=device) * T
    offs = torch.arange(T + 1, device=device)
    for i in range(0, n_windows, eval_bs):
        s = starts[i:i + eval_bs]
        chunk = val[s[:, None] + offs[None, :]]
        if val_lbl is not None:
            lbl_chunk = val_lbl[s[:, None] + offs[None, :]]
            targets = lbl_chunk[:, 1:]
            n_valid = int((targets != IGNORE).sum().item())
        else:
            targets = chunk[:, 1:]
            n_valid = targets.numel()
        if n_valid <= 0:
            continue
        with autocast_ctx(device, dtype):
            _, loss = model(chunk[:, :-1], targets)
        total += loss.item() * n_valid
        count += n_valid
    model.train()
    return (total / count) if count > 0 else float("nan")


def save_ckpt(path, model, cfg, vocab, step, opt=None, gen=None, best_val=None, total_steps=None, unk=None,
              optim=None, scaler=None, ema=None, save_rng=False, ema_steps=None):
    dname = os.path.dirname(path)
    if dname:
        os.makedirs(dname, exist_ok=True)
    d = {"format": "mini_llm_torch_v1", "config": cfg, "vocab": vocab, "step": step,
         "model": model.state_dict(), "best_val": best_val, "total_steps": total_steps}
    if unk is not None:
        d["unk"] = unk
    if opt is not None:
        d["optimizer"] = opt.state_dict()
    if optim and optim != "adamw":
        d["optim"] = optim
    if scaler is not None and scaler.is_enabled():
        d["scaler"] = scaler.state_dict()
    if ema is not None:
        d["ema"] = ema
        if ema_steps is not None:
            d["ema_steps"] = int(ema_steps)
    if gen is not None:
        d["rng"] = gen.get_state()
    if save_rng or gen is not None:
        d["cpu_rng"] = torch.get_rng_state()
        if torch.cuda.is_available():
            try:
                d["cuda_rng"] = torch.cuda.get_rng_state_all()
            except Exception:
                pass
    tmp = path + ".tmp"
    torch.save(d, tmp)
    os.replace(tmp, path)


def transfer_weights(model, init, vocab, device, counts=None):
    old_vocab = init["vocab"]
    old_idx = {c: i for i, c in enumerate(old_vocab)}
    sd = init["model"]
    own = model.state_dict()
    for k, v in sd.items():
        if k not in own:
            die(f"旧检查点里有新模型没有的权重 {k}，模型结构不一致")
        if k == "wte.weight":
            continue
        if own[k].shape != v.shape:
            die(f"权重 {k} 形状不一致：旧 {tuple(v.shape)}，新 {tuple(own[k].shape)}")
    missing = [k for k in own if k not in sd]
    if missing:
        die(f"旧检查点缺少权重 {missing[:3]}，模型结构不一致")
    with torch.no_grad():
        for name, prm in model.named_parameters():
            if name != "wte.weight":
                prm.copy_(sd[name].to(device))
        new_rows, old_rows = [], []
        for i, c in enumerate(vocab):
            j = old_idx.get(c)
            if j is not None:
                new_rows.append(i)
                old_rows.append(j)
        if not new_rows:
            die("新旧词表没有一个相同的字，不能在旧模型上接着训")
        w_old = sd["wte.weight"].to(device)
        model.wte.weight[torch.tensor(new_rows, device=device)] = w_old[torch.tensor(old_rows, device=device)]

        fresh = [i for i, c in enumerate(vocab) if c not in old_idx]
        if fresh:
            cjk = [i for i in new_rows if "\u4e00" <= vocab[i] <= "\u9fff"]
            if counts is not None:
                cjk = [i for i in cjk if int(counts[i]) > 0]
                cjk.sort(key=lambda i: int(counts[i]))
                ref_ids = cjk[:max(1, len(cjk) // 2)]
            else:
                ref_ids = cjk
            if not ref_ids:
                ref_ids = new_rows
            ref = model.wte.weight[torch.tensor(ref_ids, device=device)].float()
            mean = ref.mean(0)
            target = ref.norm(dim=1).mean()
            g = torch.Generator().manual_seed(1234)
            noise = torch.randn(len(fresh), mean.numel(), generator=g).to(device) * 1e-3
            v = mean[None, :] + noise
            v = v / v.norm(dim=1, keepdim=True) * target
            model.wte.weight[torch.tensor(fresh, device=device)] = v.to(model.wte.weight.dtype)
            print(f"新字 {len(fresh)} 个：用 {len(ref_ids)} 个低频旧汉字的平均向量加微小噪声初始化，"
                  f"向量长度 {target.item():.4f}")
    n_copy = len(new_rows)
    return n_copy, len(vocab) - n_copy, len(old_vocab) - n_copy


@torch.no_grad()
def upcycle_dense_to_minimoe(model, init, vocab, device, counts=None, down_scale=0.05, q_noise_ratio=0.10, seed=42):
    """Dense -> MiniMoE 热启动（Sparse Upcycling）：
    1. Embedding / Norm / Attention / 非 MoE 的密集 FFN：按 transfer_weights 同样的规则，形状匹配直接拷贝；
    2. 升级为 MoE 的层：
       - shared 专家：从旧密集 FFN 的前若干通道完整继承（保底不丢旧能力）；
       - 每个路由专家：从旧密集 FFN 切出一段不重叠的通道继承（+ 极小噪声打散专家间初始对称性），
         down_proj 继承段按 down_scale 缩小，避免第 0 步输出幅度突变；
       - 超出可继承通道数的剩余部分，用与模型默认初始化一致的小方差随机初始化补齐；
       - router 用小方差随机初始化，expert_bias 保持全 0（和 MiniMoE.__init__ 默认一致）。
    仅支持旧检查点是 ffn_share_group<=1 的纯密集模型（即每层有独立的 blocks.{i}.w_gate/w_up/w_down）。
    """
    old_cfg = init["config"]
    if old_cfg.get("arch", "modern") != "modern":
        die("upcycle_dense_to_minimoe 只支持从 --arch modern 的稠密检查点升级")
    if int(old_cfg.get("ffn_share_group", 1)) > 1:
        die("upcycle_dense_to_minimoe 暂不支持旧检查点启用了 --ffn_share_group 的情况")
    if int(old_cfg.get("n_experts", 1)) > 1:
        die("upcycle_dense_to_minimoe 只支持从稠密检查点升级，旧检查点已经是 MoE")
    ffn_kind = old_cfg.get("ffn", "swiglu")

    old_vocab = init["vocab"]
    old_idx = {c: i for i, c in enumerate(old_vocab)}
    sd = init["model"]
    own = model.state_dict()

    moe_layer_idx = {b.idx if hasattr(b, "idx") else i for i, b in enumerate(model.blocks) if b.use_moe}
    skip_prefixes = tuple(f"blocks.{i}.moe." for i in moe_layer_idx)
    old_ffn_keys = {
        f"blocks.{i}.{w}"
        for i in moe_layer_idx
        for w in ("w_up.weight", "w_down.weight") + (("w_gate.weight",) if ffn_kind != "relu2" else ())
    }

    # 1) 非 MoE 相关权重：要求形状完全匹配，否则视为结构不一致直接报错（与 transfer_weights 一致的严格性）
    for k, v in sd.items():
        if k == "wte.weight" or k.startswith(skip_prefixes) or k in old_ffn_keys:
            continue
        if k not in own:
            die(f"旧检查点里有新模型没有的权重 {k}，模型结构不一致")
        if own[k].shape != v.shape:
            die(f"权重 {k} 形状不一致：旧 {tuple(v.shape)}，新 {tuple(own[k].shape)}")
    missing = [k for k in own if (k not in sd) and (k != "wte.weight") and not k.startswith(skip_prefixes)]
    if missing:
        die(f"旧检查点缺少权重 {missing[:3]}，模型结构不一致（非 MoE 升级层应与旧模型完全一致）")

    with torch.no_grad():
        for name, prm in model.named_parameters():
            if name == "wte.weight" or name.startswith(skip_prefixes):
                continue
            prm.copy_(sd[name].to(device))

        # 2) 字嵌入：与 transfer_weights 相同的新旧词表对齐逻辑
        new_rows, old_rows = [], []
        for i, c in enumerate(vocab):
            j = old_idx.get(c)
            if j is not None:
                new_rows.append(i)
                old_rows.append(j)
        if not new_rows:
            die("新旧词表没有一个相同的字，不能在旧模型上接着训")
        w_old = sd["wte.weight"].to(device)
        model.wte.weight[torch.tensor(new_rows, device=device)] = w_old[torch.tensor(old_rows, device=device)]
        fresh = [i for i, c in enumerate(vocab) if c not in old_idx]
        if fresh:
            cjk = [i for i in new_rows if "\u4e00" <= vocab[i] <= "\u9fff"]
            if counts is not None:
                cjk = [i for i in cjk if int(counts[i]) > 0]
                cjk.sort(key=lambda i: int(counts[i]))
                ref_ids = cjk[:max(1, len(cjk) // 2)]
            else:
                ref_ids = cjk
            if not ref_ids:
                ref_ids = new_rows
            ref = model.wte.weight[torch.tensor(ref_ids, device=device)].float()
            mean = ref.mean(0)
            target = ref.norm(dim=1).mean()
            g = torch.Generator().manual_seed(1234)
            noise = torch.randn(len(fresh), mean.numel(), generator=g).to(device) * 1e-3
            v = mean[None, :] + noise
            v = v / v.norm(dim=1, keepdim=True) * target
            model.wte.weight[torch.tensor(fresh, device=device)] = v.to(model.wte.weight.dtype)

        # 3) MoE 层：按通道切片继承旧密集 FFN
        C = model.wte.weight.shape[1]
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        for i in moe_layer_idx:
            pref = f"blocks.{i}."
            moe = model.blocks[i].moe
            if (pref + "w_up.weight") not in sd or (pref + "w_down.weight") not in sd:
                die(f"旧检查点缺少 {pref}w_up.weight 或 w_down.weight，无法对第 {i} 层做 MoE 热启动")
            if (pref + "w_gate.weight") not in sd and ffn_kind != "relu2":
                die(f"旧检查点缺少 {pref}w_gate.weight，无法对第 {i} 层做 MoE 热启动")
            wu_old = sd[pref + "w_up.weight"].float()      # (H_old, C)
            wd_old = sd[pref + "w_down.weight"].float()    # (C, H_old)
            H_old = wu_old.shape[0]
            if wu_old.shape != (H_old, C) or wd_old.shape != (C, H_old):
                die(f"第 {i} 层旧 FFN 权重形状异常：w_up {tuple(wu_old.shape)}，w_down {tuple(wd_old.shape)}，期望隐维 {C}")
            wg_old = sd.get(pref + "w_gate.weight")
            wg_old = wg_old.float() if wg_old is not None else None
            if wg_old is not None and wg_old.shape != (H_old, C):
                die(f"第 {i} 层旧 w_gate.weight 形状异常：{tuple(wg_old.shape)}，期望 {(H_old, C)}")
            E = moe.n_experts

            # 3a) shared 专家：从旧 FFN 前段完整继承（保底不丢能力）
            if moe.shared is not None:
                sh_dim = moe.shared.w_up.weight.shape[0]
                k = min(sh_dim, H_old)
                if wg_old is not None and hasattr(moe.shared, "w_gate"):
                    moe.shared.w_gate.weight[:k].copy_(
                        wg_old[:k].to(moe.shared.w_gate.weight.device, dtype=moe.shared.w_gate.weight.dtype))
                moe.shared.w_up.weight[:k].copy_(
                    wu_old[:k].to(moe.shared.w_up.weight.device, dtype=moe.shared.w_up.weight.dtype))
                moe.shared.w_down.weight[:, :k].copy_(
                    wd_old[:, :k].to(moe.shared.w_down.weight.device, dtype=moe.shared.w_down.weight.dtype))

            # 3b) 路由专家：按编号切片继承一段不重叠通道 + 补新容量
            slice_w = min(moe.expert_dim, H_old // E) if E > 0 else 0
            q_std = float(wu_old.std().item()) * float(q_noise_ratio)
            for e in range(E):
                exp = moe.experts[e]
                s0, s1 = e * slice_w, (e + 1) * slice_w
                if hasattr(exp, "w_gate") and wg_old is not None:
                    g_new = torch.randn(exp.w_gate.weight.shape, generator=gen, dtype=torch.float32) * 0.02
                    if slice_w > 0:
                        g_new[:slice_w] = wg_old[s0:s1] + torch.randn(slice_w, wg_old.shape[1], generator=gen) * q_std
                    exp.w_gate.weight.copy_(g_new.to(exp.w_gate.weight.device, dtype=exp.w_gate.weight.dtype))
                u_new = torch.randn(exp.w_up.weight.shape, generator=gen, dtype=torch.float32) * 0.02
                if slice_w > 0:
                    u_new[:slice_w] = wu_old[s0:s1]
                exp.w_up.weight.copy_(u_new.to(exp.w_up.weight.device, dtype=exp.w_up.weight.dtype))
                d_new = torch.randn(exp.w_down.weight.shape, generator=gen, dtype=torch.float32) * 1e-3
                if slice_w > 0:
                    d_new[:, :slice_w] = wd_old[:, s0:s1] * float(down_scale)
                exp.w_down.weight.copy_(d_new.to(exp.w_down.weight.device, dtype=exp.w_down.weight.dtype))

            # 3c) router 小方差随机初始化，expert_bias 保持 0（register_buffer 默认值）
            nn.init.normal_(moe.router.weight, mean=0.0, std=0.01)
            moe.expert_bias.zero_()

    n_copy = len(new_rows)
    return n_copy, len(vocab) - n_copy, len(old_vocab) - n_copy


# ============================== 显存 / 算力精确估算与吞吐统计 ==============================
def estimate_static_vram_bytes(n_all, n_muon=0, optim="adamw", has_ema=False):
    """估算单卡训练静态显存（字节）：主权重(FP32=4B) + 梯度(4B) + 优化器状态(Muon=4B, AdamW=8B) + 可选EMA(4B)。"""
    n_all = max(0, int(n_all))
    n_muon = max(0, min(n_all, int(n_muon)))
    w_bytes = 4 * n_all
    g_bytes = 4 * n_all
    if optim == "muon" and n_muon > 0:
        opt_bytes = 4 * n_muon + 8 * (n_all - n_muon)
    else:
        opt_bytes = 8 * n_all
    ema_bytes = (4 * n_all) if has_ema else 0
    return {
        "weights": w_bytes,
        "grads": g_bytes,
        "optim": opt_bytes,
        "ema": ema_bytes,
        "total": w_bytes + g_bytes + opt_bytes + ema_bytes,
    }


def estimate_active_flops_per_token(cfg, active_params):
    """估算每 token 前向+反向训练总浮点运算量（~6 * N_active + 注意力上下文修正）。"""
    L = int(cfg.get("n_layer", 1))
    D = int(cfg.get("n_embd", 256))
    T = int(cfg.get("block_size", 256))
    return float(6 * int(active_params) + 12 * L * D * T)


def estimate_vram_stats(model, cfg, optim, batch, grad_accum, has_ema=False, device="cpu"):
    """结合实际模型参数与 Muon 覆盖率估算静态/激活显存（GiB）。"""
    n_all = sum(p.numel() for p in model.parameters())
    n_muon = 0
    if optim == "muon":
        for name, prm in model.named_parameters():
            if prm.dim() == 2 and name not in ("wte.weight", "wpe.weight") and "engram2" not in name \
                    and "engram3" not in name and ".hc_" not in name and "w_alpha" not in name \
                    and not name.endswith("router.weight"):
                n_muon += prm.numel()
    st = estimate_static_vram_bytes(n_all, n_muon=n_muon, optim=optim, has_ema=has_ema)
    L = max(1, int(cfg.get("n_layer", 1)))
    D = max(16, int(cfg.get("n_embd", 256)))
    T = max(1, int(cfg.get("block_size", 256)))
    H = max(1, int(cfg.get("n_head", 1)))
    V = max(1, int(cfg.get("vocab_size", 256)))
    hc_n = max(1, int(cfg.get("hc_n", 1))) if cfg.get("arch") == "super" else 1
    # 估算单微批激活峰值：主干残差/FFN/Attention 矩阵 + 输出 logits FP32 交叉熵
    act_bytes = int(batch) * T * (L * (14 * D * hc_n + 2 * H * T) + 6 * V) * 2
    gpu_total_gb = None
    if device == "cuda" and torch.cuda.is_available():
        try:
            gpu_total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        except Exception:
            gpu_total_gb = None
    gib = 1024 ** 3
    static_gb = st["total"] / gib
    act_gb = act_bytes / gib
    return {
        "n_all": n_all,
        "n_muon": n_muon,
        "static_gb": static_gb,
        "optim_gb": st["optim"] / gib,
        "act_gb": act_gb,
        "est_total_gb": static_gb + act_gb + 0.35,  # + CUDA 上下文/工作区缓冲
        "gpu_total_gb": gpu_total_gb,
        "eff_batch": int(batch) * max(1, int(grad_accum)),
    }


# ============================== 训练 ==============================
def _collect_explicit_flags(argv):
    flags = set()
    for tok in argv:
        if tok == "--":
            break
        if tok.startswith("--"):
            flags.add(tok[2:].split("=", 1)[0].replace("-", "_"))
    return flags


def _warn_ignored_struct_args(a, cfg, source_label="检查点"):
    explicit = getattr(a, "_explicit_flags", None)
    if not explicit:
        return
    ignored = []
    struct_keys = (
        "arch", "n_layer", "n_head", "n_kv_head", "n_embd", "block_size", "mtp", "loops",
        "ffn", "n_experts", "top_k_experts", "shared_experts", "moe_dim", "moe_every",
        "ffn_share_group", "ffn_mult",
        "hybrid_ratio", "delta_chunk", "window_size", "global_every", "softcap", "zloss",
        "canon", "engram", "engram_dim", "hc_n", "hc_iters", "prelude", "coda",
    )
    for k in struct_keys:
        if k not in explicit:
            continue
        if k in cfg:
            cval = cfg[k]
        elif k == "arch":
            cval = "modern"
        elif k == "n_experts":
            cval = 1
        else:
            continue
        val = resolve_n_kv_head(a.n_head, a.n_kv_head) if k == "n_kv_head" else getattr(a, k)
        if isinstance(cval, float):
            if abs(float(val) - float(cval)) > 1e-12:
                ignored.append(f"--{k}={val}({source_label}={cval})")
        elif val != cval:
            ignored.append(f"--{k}={val}({source_label}={cval})")
    bool_flags = (
        ("no_qk_norm", "qk_norm", False),
        ("no_gated", "gated", False),
        ("no_peri_norm", "peri_norm", False),
        ("modern_vres", "modern_vres", True),
        ("no_modern_vres", "modern_vres", False),
        ("no_vres", "vres", False),
    )
    for flag, ck_key, expected in bool_flags:
        if flag in explicit and ck_key in cfg and bool(cfg[ck_key]) != expected:
            ignored.append(f"--{flag}({source_label}={ck_key}={cfg[ck_key]})")
    if ignored:
        print(f"提示：已忽略与{source_label}不一致的命令行结构参数（{', '.join(ignored)}），沿用{source_label}配置")


def _format_steady_ms(step_dts):
    if not step_dts:
        return ""
    if len(step_dts) > 30:
        arr = sorted(step_dts[30:])
        tag = "去掉前 30 步"
    else:
        arr = sorted(step_dts)
        tag = f"全部 {len(arr)} 步"
    n = len(arr)
    mid = n // 2
    p50 = arr[mid] if (n % 2 == 1) else 0.5 * (arr[mid - 1] + arr[mid])
    return f"稳态 p50 {p50:.1f} ms | min {arr[0]:.1f} | max {arr[-1]:.1f}（{tag}）"


def train(a):
    device = pick_device(a.device)
    eff_dtype = resolve_dtype(device, a.dtype)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(a.seed)
    if device == "cuda" and a.profile:
        torch.cuda.reset_peak_memory_stats()

    bin_mode = os.path.isdir(a.data)
    unk = None
    has_labels = False
    train_lbl_mm = val_lbl_mm = None
    if bin_mode:
        meta, train_mm, val_mm = load_bin_dataset(a.data)
        unk = meta.get("unk")
        train_lbl_mm = try_load_bin_labels(a.data, "train", meta)
        val_lbl_mm = try_load_bin_labels(a.data, "val", meta)
        if (train_lbl_mm is not None) != (val_lbl_mm is not None):
            present = "train_lbl.bin" if train_lbl_mm is not None else "val_lbl.bin"
            missing = "val_lbl.bin" if train_lbl_mm is not None else "train_lbl.bin"
            die(f"检测到 {a.data} 中存在 {present}，但缺少 {missing}；"
                f"SFT loss 掩码标签必须成对存在，请补齐后重试")
        has_labels = (train_lbl_mm is not None) and (val_lbl_mm is not None)
        if has_labels:
            print(f"检测到 SFT loss 掩码标签（{a.data} 下的 train_lbl.bin + val_lbl.bin）："
                  f"训练将只对标注为计损的 token（如 assistant 回复）算 loss，其余位置忽略")
    else:
        text = read_text(a.data)
        nbytes = os.path.getsize(a.data)
    last_path = a.ckpt + ".last"

    ck = None
    init = None
    if a.resume and a.init_from:
        die("--resume 和 --init_from 不能一起用：--resume 是断了接着跑，--init_from 是在旧模型上训新数据")
    if a.resume:
        if not os.path.isfile(last_path):
            die(f"--resume 需要 {last_path}，但它不存在")
        ck = torch.load(last_path, map_location=device, weights_only=True)
        if "optimizer" not in ck:
            die(f"{last_path} 里没有优化器状态，不能续训")
        if ck.get("optim", "adamw") != a.optim:
            die(f"{last_path} 是用 --optim {ck.get('optim', 'adamw')} 训的，续训必须用同一个优化器")
        vocab = ck["vocab"]
        cfg = ck["config"]
        _warn_ignored_struct_args(a, cfg, source_label="续训检查点")
        if bin_mode:
            if list(meta["vocab"]) != list(vocab):
                die("语料目录的词表和检查点不一样，词表变了只能从头训练")
        else:
            bad = sorted(set(text) - set(vocab))
            if bad:
                die(f"文本里有 {len(bad)} 个字不在检查点词表里（如 {''.join(bad[:10])}），词表变了只能从头训练")
    else:
        if os.path.exists(a.ckpt) and not a.overwrite:
            die(f"{a.ckpt} 已存在。要续训请加 --resume；要覆盖请加 --overwrite")
        vocab = list(meta["vocab"]) if bin_mode else sorted(set(text))
        moe_upcycle = False
        if a.init_from:
            if not os.path.isfile(a.init_from):
                die(f"找不到 {a.init_from}")
            init = torch.load(a.init_from, map_location="cpu", weights_only=True)
            cfg = dict(init["config"])
            explicit = getattr(a, "_explicit_flags", None) or set()
            old_n_experts = int(cfg.get("n_experts", 1))
            if "n_experts" in explicit and int(a.n_experts) != old_n_experts:
                if old_n_experts > 1:
                    die("--init_from 检查点本身已是 MiniMoE，暂不支持再次切换专家数（不支持 MoE→MoE 热迁移）")
                if int(a.n_experts) <= 1:
                    die("--init_from 检查点是稠密模型，--n_experts 必须 > 1 才能触发 dense→MoE 热启动")
                moe_upcycle = True
                cfg["n_experts"] = a.n_experts
                cfg["top_k_experts"] = a.top_k_experts
                cfg["shared_experts"] = a.shared_experts
                cfg["moe_dim"] = a.moe_dim
                cfg["moe_every"] = a.moe_every
                print(f"提示：检测到 --init_from 为稠密检查点，--n_experts {a.n_experts} 将触发 dense→MoE 热启动升级"
                      f"（而非像其余结构参数一样被忽略）")
            _warn_ignored_struct_args(a, cfg, source_label="init_from 检查点")
            cfg["vocab_size"] = len(vocab)
            cfg["dropout"] = a.dropout
            if unk is None and init.get("unk"):
                unk = init["unk"]
        else:
            cfg = {
                "n_layer": a.n_layer, "n_head": a.n_head,
                "n_kv_head": resolve_n_kv_head(a.n_head, a.n_kv_head),
                "n_embd": a.n_embd, "block_size": a.block_size,
                "vocab_size": len(vocab), "dropout": a.dropout,
                "arch": a.arch, "mtp": a.mtp, "loops": a.loops,
                "qk_norm": not a.no_qk_norm, "gated": not a.no_gated,
                "peri_norm": not a.no_peri_norm,
                "hybrid_ratio": a.hybrid_ratio, "delta_chunk": a.delta_chunk,
                "window_size": a.window_size, "global_every": a.global_every,
                "n_experts": a.n_experts, "top_k_experts": a.top_k_experts,
                "shared_experts": a.shared_experts, "moe_dim": a.moe_dim, "moe_every": a.moe_every,
                "ffn_share_group": a.ffn_share_group,
                "vres": not a.no_vres, "canon": a.canon, "ffn": a.ffn, "ffn_mult": a.ffn_mult,
                "engram": a.engram, "engram_dim": a.engram_dim,
                "hc_n": a.hc_n, "hc_iters": a.hc_iters, "prelude": a.prelude, "coda": a.coda,
                "softcap": a.softcap, "zloss": a.zloss,
                "rope_scale": train_rope_scale(a), "modern_vres": bool(a.modern_vres),
            }
    if cfg["n_embd"] % cfg["n_head"] != 0:
        die("n_embd 必须能被 n_head 整除")

    T, B = cfg["block_size"], a.batch
    if bin_mode:
        import numpy as np
        n_train_tok, n_val_tok = len(train_mm), len(val_mm)
        n = n_train_tok + n_val_tok
        if n_train_tok < T + 2 or n_val_tok < T + 2:
            die("语料太短")
        max_windows = (n_val_tok - 1) // T
        n_windows = min(a.eval_batches * B, max_windows)
        val_d = torch.from_numpy(np.asarray(val_mm[:n_windows * T + 1]).astype(np.int64)).to(device)
        val_lbl_d = (torch.from_numpy(np.asarray(val_lbl_mm[:n_windows * T + 1]).astype(np.int64)).to(device)
                     if has_labels else None)
        np_offs = np.arange(T + 1, dtype=np.int64)
        pin = device == "cuda"
    else:
        stoi = {ch: i for i, ch in enumerate(vocab)}
        data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
        n = len(data)
        n_train = int(n * 0.9)
        train_d = data[:n_train].to(device)
        val_d = data[n_train:].to(device)
        val_lbl_d = None
        n_train_tok, n_val_tok = len(train_d), len(val_d)
        if n_train_tok < T + 2 or n_val_tok < T + 2:
            die("文本太短")
        max_windows = (n_val_tok - 1) // T
        n_windows = min(a.eval_batches * B, max_windows)

    model = build_model(cfg, vocab).to(device)
    if device == "cuda" and cfg.get("arch") == "super":
        torch.backends.cudnn.benchmark = True
    nparams = sum(p.numel() for p in model.parameters())
    if init is not None:
        if bin_mode:
            sample = np.asarray(train_mm[:min(n_train_tok, 20_000_000)]).astype(np.int64)
            counts = np.bincount(sample, minlength=len(vocab))
        else:
            counts = torch.bincount(data[:min(n_train, 20_000_000)], minlength=len(vocab)).tolist()
        if moe_upcycle:
            n_copy, n_new, n_lost = upcycle_dense_to_minimoe(
                model, init, vocab, device, counts=counts,
                down_scale=a.moe_upcycle_scale, q_noise_ratio=a.moe_upcycle_noise)
            print(f"从 {a.init_from} 热启动为 MiniMoE（dense→MoE upcycle）：复制 {n_copy} 个字嵌入，"
                  f"新字 {n_new} 个初始化，丢弃 {n_lost} 个旧字；"
                  f"MoE 专家权重按通道切片继承旧 FFN（down_scale={a.moe_upcycle_scale}，noise={a.moe_upcycle_noise}）")
        else:
            n_copy, n_new, n_lost = transfer_weights(model, init, vocab, device, counts)
            print(f"从 {a.init_from} 初始化（沿用旧模型结构）：复制 {n_copy} 个字嵌入，新字 {n_new} 个初始化，丢弃 {n_lost} 个旧字")
    n_fp8, n_nv4 = 0, 0
    if eff_dtype == "fp8_fp4":
        n_fp8, n_nv4 = apply_fp8_fp4(model, use_hw_fp8=has_fp8_hw(device), use_hadamard=a.hadamard)
    elif eff_dtype == "fp8":
        n_fp8 = apply_fp8(model, use_hw=has_fp8_hw(device))
    opt = build_optimizer(model, a, device)
    scaler = make_grad_scaler(device, eff_dtype)
    gen = torch.Generator()
    gen.manual_seed(a.seed)
    start_step, best_val = 0, float("inf")
    if ck is not None:
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        if "scaler" in ck and scaler.is_enabled():
            scaler.load_state_dict(ck["scaler"])
        if "rng" in ck:
            gen.set_state(ck["rng"].cpu())
        if "cpu_rng" in ck:
            torch.set_rng_state(ck["cpu_rng"].cpu())
        if device == "cuda" and "cuda_rng" in ck and torch.cuda.is_available():
            try:
                torch.cuda.set_rng_state_all([s.cpu() for s in ck["cuda_rng"]])
            except Exception:
                pass
        start_step = ck["step"]
        if ck.get("best_val") is not None:
            best_val = ck["best_val"]
        if os.path.isfile(a.ckpt):
            b = torch.load(a.ckpt, map_location="cpu", weights_only=True)
            if b.get("best_val") is not None:
                best_val = b["best_val"]
    ema = None
    ema_steps = 0
    if a.ema > 0:
        live_sd = model.state_dict()
        saved_ema = ck.get("ema") if ck is not None else None
        if saved_ema is not None:
            ema = {k: (saved_ema[k].detach().clone().to(device=v.device, dtype=torch.float32)
                       if k in saved_ema else v.detach().clone().float())
                   for k, v in live_sd.items()}
            ema_steps = int(ck.get("ema_steps", start_step))
        else:
            ema = {k: v.detach().clone().float() for k, v in live_sd.items()}
            ema_steps = 0
        ema_keys = [k for k, v in live_sd.items() if v.dtype.is_floating_point]
        ema_dst = [ema[k] for k in ema_keys]
        ema_src = [live_sd[k] for k in ema_keys]
        resumed_ema_tag = f"（已从检查点恢复，累计 {ema_steps} 步）" if saved_ema is not None else ""
        print(f"EMA: decay={a.ema}{resumed_ema_tag}，验证和存最佳检查点都用滑动平均后的权重")
    maybe_compile_model(model, a.compile, for_infer=False)

    total_steps = a.total_steps or (start_step + a.steps)
    if ck is not None and ck.get("total_steps"):
        if ck["total_steps"] != total_steps:
            print(f"提示：续训沿用检查点里的 total_steps={ck['total_steps']}（命令行 {total_steps} 被忽略）")
        total_steps = ck["total_steps"]
    warmup = warmup_steps(total_steps, a.warmup)
    end_step = start_step + a.steps
    grad_accum = max(1, int(a.grad_accum))
    epochs = a.steps * B * grad_accum * T / n_train_tok

    print("===== 训练 =====")
    if bin_mode:
        print(f"二进制语料: {a.data}，词表大小: {len(vocab)}（占位符 {unk}），token 总数: {n}")
    else:
        print(f"文本字节数: {nbytes}，字符数: {n}，词表大小: {len(vocab)}，token 总数: {n}")
    print(f"训练 token: {n_train_tok}，验证 token: {n_val_tok}")
    print(f"Config: arch={cfg.get('arch', 'modern')} n_layer={cfg['n_layer']} n_head={cfg['n_head']} "
          f"n_kv_head={cfg.get('n_kv_head', cfg['n_head'])} n_embd={cfg['n_embd']} block_size={T} vocab_size={len(vocab)}")
    if hasattr(model, "active_params_count") and cfg.get("n_experts", 1) > 1:
        print(f"参数量: 总计 {nparams:,} | 每字激活 {model.active_params_count():,}")
    else:
        print(f"参数量: {nparams:,}")
    if cfg.get("arch") == "modern":
        moe_msg = f" | MiniMoE={cfg.get('n_experts', 1)}x(top{cfg.get('top_k_experts', 2)}+{cfg.get('shared_experts', 1)}共享, 宽{moe_expert_hidden(cfg)}, 每{cfg.get('moe_every', 1)}层)" if cfg.get("n_experts", 1) > 1 else ""
        vres_msg = " | ModernVRes=开" if cfg.get("modern_vres", False) else ""
        rope_msg = f" | RoPE-NTK={cfg.get('rope_scale', 1.0)}x" if float(cfg.get("rope_scale", 1.0)) > 1.0 else ""
        share_msg = f" | FFN-Share=每{cfg.get('ffn_share_group', 1)}层1组" if int(cfg.get("ffn_share_group", 1)) > 1 else ""
        mult_msg = f" | FFN-Mult={cfg.get('ffn_mult')}x(i={ffn_hidden(cfg['n_embd'], float(cfg.get('ffn_mult', 0.0)))})" \
            if float(cfg.get("ffn_mult", 0.0)) > 0 else ""
        print(f"Modern 特性: GQA({cfg['n_head']}:{cfg.get('n_kv_head', cfg['n_head'])}) | QK-Norm={cfg.get('qk_norm', True)} | "
              f"Gated={cfg.get('gated', True)} | Peri-Norm={cfg.get('peri_norm', True)} | "
              f"Hybrid-DeltaNet={cfg.get('hybrid_ratio', 0)} | Win={cfg.get('window_size', 0)}{vres_msg}{rope_msg}{share_msg}{mult_msg}{moe_msg}")
    dev_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    hw_str = "硬件 _scaled_mm" if has_fp8_hw(device) else "E4M3 STE 模拟"
    if eff_dtype == "fp8_fp4":
        had_tag = "+Had16" if a.hadamard else ""
        dtype_desc = f"fp8_fp4 (Attn/投影={n_fp8}层 FP8 {hw_str}, FFN/专家={n_nv4}层 NVFP4{had_tag} QAT)"
    elif eff_dtype == "fp8":
        dtype_desc = f"fp8 ({hw_str}+FP16混精, {n_fp8}层)"
    else:
        dtype_desc = eff_dtype
    print(f"设备: {device}（{dev_name}），精度: {dtype_desc}，调度: {a.sched}，PyTorch {torch.__version__}")
    clip_msg = f" | qk_clip={a.qk_clip}" if a.qk_clip > 0 else ""
    acc_msg = f" x {grad_accum}累积" if grad_accum > 1 else ""
    print(f"优化器: {a.optim} | lr={a.lr:.3e} warmup={warmup} min_lr={a.lr * a.min_lr_ratio:.3e} batch={B}{acc_msg}{clip_msg}")
    print(f"步数: 当前 {start_step}，本次目标 {end_step}，学习率总步数 {total_steps}（约看语料 {epochs:.2f} 遍）")
    vs = estimate_vram_stats(model, cfg, a.optim, B, grad_accum, has_ema=(ema is not None), device=device)
    gpu_cap = f" / 显卡总显存 {vs['gpu_total_gb']:.1f} GiB" if vs["gpu_total_gb"] else ""
    print(f"显存估算: 静态 {vs['static_gb']:.2f} GiB（含优化器 {vs['optim_gb']:.2f} GiB）+ "
          f"激活约 {vs['act_gb']:.2f} GiB ≈ {vs['est_total_gb']:.2f} GiB{gpu_cap}")

    active_p = model.active_params_count() if hasattr(model, "active_params_count") else nparams
    flops_per_tok = estimate_active_flops_per_token(cfg, active_p)
    model.train()
    offs = torch.arange(T + 1, device=device)
    t_start = time.time()
    t_int = time.time()
    loss_sum_t = torch.zeros((), device=device, dtype=torch.float32)
    loss_tok_cnt, step_cnt, train_time, data_wait_s = 0, 0, 0.0, 0.0
    step_dts = []
    warned_io = False
    gnorm = torch.tensor(0.0)
    hi = n_train_tok - T - 1
    for step in range(start_step + 1, end_step + 1):
        t_step0 = time.perf_counter()
        lr = lr_at(step, a.lr, warmup, total_steps, a.min_lr_ratio, a.sched, a.decay_frac, a.wsd_decay)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        if has_labels:
            micro_batches = []
            step_valid_toks = 0
            for _ in range(grad_accum):
                t_d0 = time.perf_counter()
                ix = torch.randint(0, hi + 1, (B,), generator=gen)
                ix_np = ix.numpy()[:, None] + np_offs[None, :]
                lbl_rows = np.asarray(train_lbl_mm[ix_np]).astype(np.int64)
                n_m = int((lbl_rows[:, 1:] != IGNORE).sum())
                if n_m <= 0:
                    data_wait_s += time.perf_counter() - t_d0
                    continue
                rows = np.asarray(train_mm[ix_np]).astype(np.int64)
                chunk = torch.from_numpy(rows)
                lbl_chunk = torch.from_numpy(lbl_rows)
                if pin:
                    chunk = chunk.pin_memory()
                    lbl_chunk = lbl_chunk.pin_memory()
                chunk = chunk.to(device, non_blocking=True)
                lbl_chunk = lbl_chunk.to(device, non_blocking=True)
                data_wait_s += time.perf_counter() - t_d0
                step_valid_toks += n_m
                micro_batches.append((chunk, lbl_chunk, n_m))
            if step_valid_toks > 0:
                micro_weighted = []
                for chunk, lbl_chunk, n_m in micro_batches:
                    with autocast_ctx(device, eff_dtype):
                        _, loss = model(chunk[:, :-1], lbl_chunk[:, 1:])
                    total = loss
                    aux = getattr(model, "aux_loss", None)
                    if aux is not None:
                        total = total + a.mtp_weight * aux
                    extra = getattr(model, "extra_loss", None)
                    if extra is not None:
                        total = total + extra
                    scaler.scale(total * (n_m / step_valid_toks)).backward()
                    micro_weighted.append(loss.detach().float() * n_m)
                scaler.unscale_(opt)
                gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), a.max_norm)
                old_scale = scaler.get_scale() if scaler.is_enabled() else 1.0
                scaler.step(opt)
                scaler.update()
                step_ok = (not scaler.is_enabled()) or (scaler.get_scale() >= old_scale)
                if step_ok:
                    if a.qk_clip > 0:
                        apply_qk_clip(model, a.qk_clip)
                    if hasattr(model, "update_moe_biases"):
                        model.update_moe_biases(lr_bias=a.moe_bias_lr)
                    if ema is not None:
                        ema_steps += 1
                        d = min(a.ema, (1 + ema_steps) / (10 + ema_steps))
                        with torch.no_grad():
                            torch._foreach_lerp_(ema_dst, ema_src, 1 - d)
                loss_sum_t = loss_sum_t + torch.stack(micro_weighted).sum()
                loss_tok_cnt += step_valid_toks
            else:
                gnorm = torch.zeros(())
        else:
            micro_losses = []
            for _ in range(grad_accum):
                t_d0 = time.perf_counter()
                ix = torch.randint(0, hi + 1, (B,), generator=gen)
                if bin_mode:
                    rows = np.asarray(train_mm[ix.numpy()[:, None] + np_offs[None, :]]).astype(np.int64)
                    chunk = torch.from_numpy(rows)
                    if pin:
                        chunk = chunk.pin_memory()
                    chunk = chunk.to(device, non_blocking=True)
                else:
                    ix = ix.to(device, non_blocking=True)
                    chunk = train_d[ix[:, None] + offs[None, :]]
                data_wait_s += time.perf_counter() - t_d0
                with autocast_ctx(device, eff_dtype):
                    _, loss = model(chunk[:, :-1], chunk[:, 1:])
                total = loss
                aux = getattr(model, "aux_loss", None)
                if aux is not None:
                    total = total + a.mtp_weight * aux
                extra = getattr(model, "extra_loss", None)
                if extra is not None:
                    total = total + extra
                scaler.scale(total / grad_accum).backward()
                micro_losses.append(loss.detach())
            scaler.unscale_(opt)
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), a.max_norm)
            old_scale = scaler.get_scale() if scaler.is_enabled() else 1.0
            scaler.step(opt)
            scaler.update()
            step_ok = (not scaler.is_enabled()) or (scaler.get_scale() >= old_scale)
            if step_ok:
                if a.qk_clip > 0:
                    apply_qk_clip(model, a.qk_clip)
                if hasattr(model, "update_moe_biases"):
                    model.update_moe_biases(lr_bias=a.moe_bias_lr)
                if ema is not None:
                    ema_steps += 1
                    d = min(a.ema, (1 + ema_steps) / (10 + ema_steps))
                    with torch.no_grad():
                        torch._foreach_lerp_(ema_dst, ema_src, 1 - d)
            step_toks = B * grad_accum * T
            loss_sum_t = loss_sum_t + torch.stack(micro_losses).mean().float() * step_toks
            loss_tok_cnt += step_toks
        step_cnt += 1
        step_dts.append((time.perf_counter() - t_step0) * 1000.0)

        if step % a.eval_every == 0 or step == end_step:
            if device == "cuda":
                torch.cuda.synchronize()
            dt = max(1e-6, time.time() - t_int)
            train_time += dt
            tok_s = (step_cnt * B * grad_accum * T) / dt
            wait_pct = min(100.0, 100.0 * data_wait_s / dt)
            est_tf = tok_s * flops_per_tok / 1e12
            tr = (loss_sum_t / loss_tok_cnt).item() if loss_tok_cnt > 0 else float("nan")
            if ema is not None:
                live = {k: v.detach().clone() for k, v in model.state_dict().items()}
                model.load_state_dict({k: ema[k].to(live[k].dtype) for k in live})
            va = evaluate(model, val_d, T, n_windows, a.eval_bs, device, eff_dtype, val_lbl=val_lbl_d)
            mark = ""
            if va < best_val:
                best_val = va
                save_ckpt(a.ckpt, model, cfg, vocab, step, best_val=best_val, unk=unk)
                mark = " *"
            if ema is not None:
                model.load_state_dict(live)
                del live
            tok_fmt = f"{tok_s / 1000:.1f}k" if tok_s >= 1000 else f"{tok_s:.0f}"
            print(f"step {step}/{end_step} | train {tr:.4f} | val {va:.4f} | lr {lr:.3e} | "
                  f"gnorm {gnorm.item():.4f} | {dt * 1000 / step_cnt:.1f} ms/step | "
                  f"{tok_fmt} tok/s | data {wait_pct:.1f}% | {est_tf:.2f} TF{mark}")
            if step % 100 == 0 and step != end_step:
                print(f"  {_format_steady_ms(step_dts)}")
            if (not warned_io) and wait_pct > 25.0 and not bin_mode:
                print("[瓶颈提示] 数据加载等待占比偏高（GPU 利用率可能锯齿抖动），建议先用 prepare_data.py 转为二进制 memmap")
                warned_io = True
            if step % a.save_every == 0 or step == end_step:
                save_ckpt(last_path, model, cfg, vocab, step, opt=opt, gen=gen, best_val=best_val,
                          total_steps=total_steps, unk=unk, optim=a.optim, scaler=scaler,
                          ema=ema, save_rng=True, ema_steps=ema_steps)
            loss_sum_t = torch.zeros((), device=device, dtype=torch.float32)
            loss_tok_cnt, step_cnt, data_wait_s = 0, 0, 0.0
            t_int = time.time()
        elif step % 100 == 0:
            print(f"step {step}/{end_step} | {_format_steady_ms(step_dts)}")

    tot = time.time() - t_start
    avg_tok_s = (a.steps * B * grad_accum * T) / max(1e-6, train_time)
    print(f"训练结束: 本次 {a.steps} 步，累计 {end_step} 步，总耗时 {tot:.2f} s，"
          f"平均 {train_time * 1000 / max(1, a.steps):.1f} ms/step（{avg_tok_s / 1000:.1f}k tok/s）")
    if step_dts:
        print(_format_steady_ms(step_dts))
    print(f"最佳验证 loss: {best_val:.6f} | 检查点: {a.ckpt}（最佳） / {last_path}（续训）")
    if device == "cuda" and a.profile:
        alloc = torch.cuda.max_memory_allocated() / (1024 ** 3)
        reserved = torch.cuda.max_memory_reserved() / (1024 ** 3)
        print(f"显存峰值: allocated {alloc:.2f} GiB, reserved {reserved:.2f} GiB")


# ============================== 高速生成（KV Cache + FP8 KV + MTP 自投机解码 + NVFP4/FP8） ==============================
def _postprocess_probs(raw_logits, idx, rep_penalty, rep_window, temperature, min_p, top_k):
    logits = raw_logits.float().clone()
    if rep_penalty > 1.0 and rep_window > 0 and idx.size(1) > 0:
        recent = idx[0, -rep_window:].unique()
        sel = logits[recent]
        logits[recent] = torch.where(sel > 0, sel / rep_penalty, sel * rep_penalty)
    logits = logits / max(temperature, 1e-6)
    min_p = max(0.0, min(1.0, float(min_p)))
    if min_p > 0:
        pr = F.softmax(logits, dim=-1)
        logits[pr < min_p * pr.max()] = -float("inf")
    if top_k and 0 < top_k < logits.numel():
        v, _ = torch.topk(logits, top_k)
        logits[logits < v[-1]] = -float("inf")
    if not torch.isfinite(logits).any():
        logits = raw_logits.float().nan_to_num(nan=0.0, posinf=30.0, neginf=-30.0)
    probs = F.softmax(logits, dim=-1)
    if not torch.isfinite(probs).all() or float(probs.sum().item()) <= 0.0:
        probs = torch.full_like(probs, 1.0 / max(1, probs.numel()))
    return probs.cpu()


def _snapshot_cache(cache, cfg):
    snap = {
        "pos": cache["pos"],
        "need_replay": (cfg.get("arch") == "super" or cfg.get("window_size", 0) > 0 or cfg.get("hybrid_ratio", 0) > 0),
        "S": {},
        "win_kv": {},
    }
    for k, kv in cache["kv"].items():
        if "S" in kv:
            snap["S"][k] = kv["S"].clone()
        elif snap["need_replay"]:
            s_idx = int(kv.get("start", 0))
            e_idx = int(kv.get("end", 0))
            d_snap = {}
            for kk, vv in kv.items():
                if torch.is_tensor(vv) and vv.ndim == 4 and kk in ("k", "v", "kq", "ks", "vq", "vs") and "end" in kv:
                    d_snap[kk] = vv[:, :, s_idx:e_idx].clone()
                else:
                    d_snap[kk] = vv.clone() if torch.is_tensor(vv) else vv
            if "end" in kv:
                d_snap["start"] = 0
                d_snap["end"] = e_idx - s_idx
            snap["win_kv"][k] = d_snap
    if cfg.get("arch") == "super":
        snap["prev_c"] = cache["prev_c"].clone() if cache.get("prev_c") is not None else None
        snap["canon1"] = {k: v.clone() for k, v in cache.get("canon1", {}).items()}
        snap["canon2"] = {k: v.clone() for k, v in cache.get("canon2", {}).items()}
    return snap


def _rollback_cache(model, cache, snap, prefix_ids, keep_len, cfg, device, eff_dtype):
    if snap["need_replay"]:
        cache["pos"] = snap["pos"]
        for k, s in snap["S"].items():
            cache["kv"][k]["S"] = s
        for k, kv_dict in snap["win_kv"].items():
            cache["kv"][k] = kv_dict
        if cfg.get("arch") == "super":
            cache["prev_c"] = snap["prev_c"]
            cache["canon1"] = snap["canon1"]
            cache["canon2"] = snap["canon2"]
        if prefix_ids.size(1) > 0:
            with autocast_ctx(device, eff_dtype):
                _, cache = model.forward_cached(prefix_ids, cache=cache)
    else:
        cache["pos"] = keep_len
        for kv in cache["kv"].values():
            if "end" in kv:
                kv["start"] = 0
                kv["end"] = keep_len
            else:
                for fld in ("k", "v", "kq", "ks", "vq", "vs"):
                    if fld in kv:
                        kv[fld] = kv[fld][:, :, :keep_len]
    return cache


@torch.no_grad()
def sample_tokens(model, cfg, vocab, idx, max_new, temperature, top_k, min_p, rep_penalty, rep_window,
                  stop_at_blank, g, device, dtype, delta_states=None, update_delta_states=False,
                  fp8_kv=False, spec_decode=False):
    """统一的 KV Cache（支持 FP8 KV + MTP 无损自投机解码 + 扩窗 RoPE + 精确 DeltaNet 滑窗接力）加速采样器。"""
    T = model.rope_cos.size(0) if hasattr(model, "rope_cos") else cfg["block_size"]
    eff_dtype = resolve_dtype(device, dtype)
    use_cache = hasattr(model, "forward_cached")
    use_spec = bool(spec_decode and use_cache and getattr(model, "mtp", 0) > 0)
    is_hybrid = (cfg.get("arch") == "modern" and cfg.get("hybrid_ratio", 0) > 0)
    cache = None
    out = []

    delta_base = {k: v.clone() for k, v in delta_states.items()} if (delta_states is not None and is_hybrid) else ({} if is_hybrid else None)
    if idx.size(1) > T:
        overflow = idx.size(1) - T
        if is_hybrid:
            with autocast_ctx(device, eff_dtype):
                for off in range(0, overflow, T):
                    model(idx[:, off:min(overflow, off + T)], delta_states=delta_base, update_delta_states=True)
            if update_delta_states and delta_states is not None:
                delta_states.update({k: v.clone() for k, v in delta_base.items()})
        idx = idx[:, -T:]

    win_idx = idx
    local_delta = {k: v.clone() for k, v in delta_base.items()} if delta_base is not None else None
    pending_tok = None

    while len(out) < max_new:
        if pending_tok is not None:
            tok_cur = pending_tok
            pending_tok = None
            t_cur = torch.tensor([[tok_cur]], device=device)
            idx = torch.cat([idx, t_cur], dim=1)
            win_idx = torch.cat([win_idx, t_cur], dim=1)
            out.append(vocab[tok_cur])
            if stop_at_blank and len(out) >= 2 and out[-1] == "\n" and out[-2] == "\n":
                out = out[:-2]
                break
            if len(out) >= max_new:
                break

        if win_idx.size(1) > T:
            evict_n = win_idx.size(1) - T
            if is_hybrid and delta_base is not None:
                with autocast_ctx(device, eff_dtype):
                    for off in range(0, evict_n, T):
                        model(win_idx[:, off:min(evict_n, off + T)], delta_states=delta_base, update_delta_states=True)
                local_delta = {k: v.clone() for k, v in delta_base.items()}
            win_idx = win_idx[:, evict_n:]
            cache = None

        with autocast_ctx(device, eff_dtype):
            if use_cache:
                inp = win_idx if cache is None else win_idx[:, -1:]
                if cfg.get("arch") == "modern":
                    res = model.forward_cached(
                        inp, cache=cache, delta_states=(local_delta if cache is None else None),
                        update_delta_states=is_hybrid, fp8_kv=fp8_kv, return_hidden=use_spec,
                    )
                else:
                    res = model.forward_cached(inp, cache=cache, fp8_kv=fp8_kv, return_hidden=use_spec)
                if use_spec:
                    logits, cache, h_last = res
                else:
                    logits, cache = res
            else:
                cache = None
                h_last = None
                if is_hybrid and delta_base is not None:
                    local_delta = {k: v.clone() for k, v in delta_base.items()}
                    logits, _ = model(win_idx, delta_states=local_delta, update_delta_states=True)
                else:
                    logits, _ = model(win_idx)

        probs = _postprocess_probs(logits[0, -1], idx, rep_penalty, rep_window, temperature, min_p, top_k)
        nxt = torch.multinomial(probs, 1, generator=g).item()
        out.append(vocab[nxt])
        if stop_at_blank and len(out) >= 2 and out[-1] == "\n" and out[-2] == "\n":
            out = out[:-2]
            break
        t_nxt = torch.tensor([[nxt]], device=device)
        idx = torch.cat([idx, t_nxt], dim=1)
        win_idx = torch.cat([win_idx, t_nxt], dim=1)
        if len(out) >= max_new:
            break

        M = getattr(model, "mtp", 0)
        if use_spec and cache is not None and h_last is not None and M > 0 and (cache["pos"] + M + 1) <= T and (len(out) + 1) <= max_new:
            M_eff = min(M, max_new - len(out))
            p_cur = cache["pos"] - 1
            cos_p, sin_p = model.rope_cos[p_cur:p_cur + 1], model.rope_sin[p_cur:p_cur + 1]
            h_mtp = h_last[:, -1:]
            draft_ids = [nxt]
            draft_probs = []
            sim_idx = idx
            with autocast_ctx(device, eff_dtype):
                for k in range(M_eff):
                    h_mtp = model.mtp_blocks[k](h_mtp, cos_p, sin_p)
                    h_nm = model.mtp_norms[k](h_mtp)
                    lg_k = model._logits(h_nm) if hasattr(model, "_logits") else F.linear(h_nm, model.wte.weight)
                    q_k = _postprocess_probs(lg_k[0, -1], sim_idx, rep_penalty, rep_window, temperature, min_p, top_k)
                    d_k = torch.multinomial(q_k, 1, generator=g).item()
                    draft_ids.append(d_k)
                    draft_probs.append(q_k)
                    sim_idx = torch.cat([sim_idx, torch.tensor([[d_k]], device=device)], dim=1)

            snap = _snapshot_cache(cache, cfg)
            pos_before = cache["pos"]
            verify_t = torch.tensor([draft_ids], dtype=torch.long, device=device)
            with autocast_ctx(device, eff_dtype):
                v_logits, cache = model.forward_cached(verify_t, cache=cache)

            accepted = 0
            replaced = None
            for j in range(M_eff):
                d_j = draft_ids[j + 1]
                q_j = draft_probs[j]
                p_j = _postprocess_probs(v_logits[0, j], idx, rep_penalty, rep_window, temperature, min_p, top_k)
                if temperature <= 1e-4:
                    ok = (d_j == int(torch.argmax(p_j).item()))
                else:
                    ratio = float(p_j[d_j].item()) / max(float(q_j[d_j].item()), 1e-12)
                    ok = float(torch.rand((), generator=g).item()) < min(1.0, ratio)
                if ok:
                    accepted += 1
                    out.append(vocab[d_j])
                    t_dj = torch.tensor([[d_j]], device=device)
                    idx = torch.cat([idx, t_dj], dim=1)
                    win_idx = torch.cat([win_idx, t_dj], dim=1)
                    if stop_at_blank and len(out) >= 2 and out[-1] == "\n" and out[-2] == "\n":
                        out = out[:-2]
                        cache = _rollback_cache(model, cache, snap, verify_t[:, :1 + accepted], pos_before + 1 + accepted, cfg, device, eff_dtype)
                        if update_delta_states and delta_states is not None and local_delta is not None:
                            for i_s, kv_s in cache["kv"].items():
                                if "S" in kv_s:
                                    local_delta[i_s] = kv_s["S"].detach()
                            delta_states.update(local_delta)
                        return out
                else:
                    if temperature <= 1e-4:
                        replaced = int(torch.argmax(p_j).item())
                    else:
                        res_p = (p_j - q_j).clamp(min=0.0)
                        s_res = float(res_p.sum().item())
                        if s_res > 1e-9:
                            replaced = torch.multinomial(res_p / s_res, 1, generator=g).item()
                        else:
                            replaced = torch.multinomial(p_j, 1, generator=g).item()
                    break

            if accepted < M_eff:
                cache = _rollback_cache(model, cache, snap, verify_t[:, :1 + accepted], pos_before + 1 + accepted, cfg, device, eff_dtype)
                pending_tok = replaced
            elif len(out) < max_new:
                bonus_p = _postprocess_probs(v_logits[0, M_eff], idx, rep_penalty, rep_window, temperature, min_p, top_k)
                pending_tok = torch.multinomial(bonus_p, 1, generator=g).item()

            if local_delta is not None:
                for i_s, kv_s in cache["kv"].items():
                    if "S" in kv_s:
                        local_delta[i_s] = kv_s["S"].detach()

    if update_delta_states and delta_states is not None and local_delta is not None:
        if cache is not None:
            for i_s, kv_s in cache["kv"].items():
                if "S" in kv_s:
                    local_delta[i_s] = kv_s["S"].detach()
        delta_states.update(local_delta)
    return out


@torch.no_grad()
def generate(a):
    device = pick_device(a.device)
    if not os.path.isfile(a.generate):
        die(f"找不到检查点 {a.generate}")
    ck = torch.load(a.generate, map_location=device, weights_only=True)
    cfg, vocab = ck["config"], ck["vocab"]
    _warn_ignored_struct_args(a, cfg, source_label="检查点")
    stoi = {ch: i for i, ch in enumerate(vocab)}
    bad = sorted({c for c in a.prompt if c not in stoi})
    if bad:
        die("prompt 中的字符不在词表里：" + " ".join(repr(c) for c in bad))
    if not a.prompt:
        die("--prompt 不能为空")
    model = build_model(cfg, vocab).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    rs = ckpt_rope_scale(a, cfg)
    if rs > 1.0:
        extend_rope_buffers(model, rs)
    eff_dtype = resolve_dtype(device, a.dtype)
    if a.quant != "none":
        apply_quant(model, a.quant, device, use_hadamard=a.hadamard)
    elif eff_dtype == "fp8_fp4":
        apply_fp8_fp4(model, use_hw_fp8=has_fp8_hw(device), use_hadamard=a.hadamard)
    elif eff_dtype == "fp8":
        apply_fp8(model, use_hw=has_fp8_hw(device))
    if a.gen_loops and hasattr(model, "loops_eval"):
        model.loops_eval = a.gen_loops
    maybe_compile_model(model, a.compile, for_infer=True)
    use_fp8_kv = bool(a.fp8_kv or eff_dtype == "fp8_fp4" or a.quant == "mix")
    g = torch.Generator()
    g.manual_seed(a.seed)
    idx = torch.tensor([[stoi[c] for c in a.prompt]], dtype=torch.long, device=device)
    out = sample_tokens(
        model, cfg, vocab, idx, a.max_new, a.temperature, a.top_k, a.min_p,
        a.rep_penalty, a.rep_window, a.stop_at_blank, g, device, a.dtype,
        fp8_kv=use_fp8_kv, spec_decode=a.spec_decode,
    )
    print(a.prompt + "".join(out))


# ============================== 对话学习（--chat / --sleep，无 LoRA） ==============================
def load_for_use(path, device):
    if not os.path.isfile(path):
        die(f"找不到检查点 {path}")
    ck = torch.load(path, map_location=device, weights_only=True)
    model = build_model(ck["config"], ck["vocab"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return ck, model


@torch.no_grad()
def expand_vocab_online(model, cfg, vocab, stoi, new_chars, device):
    """对话遇到生僻字不崩溃：按低频旧汉字均值 + 微小噪声扩展 wte，并刷新字符编码缓冲。"""
    if not new_chars:
        return 0
    old_v = len(vocab)
    cjk_ids = [i for i, c in enumerate(vocab) if "\u4e00" <= c <= "\u9fff"]
    ref_ids = cjk_ids[:max(1, len(cjk_ids) // 2)] if cjk_ids else list(range(old_v))
    w_old = model.wte.weight.data
    ref = w_old[torch.tensor(ref_ids, device=device)].float()
    mean = ref.mean(0)
    target = ref.norm(dim=1).mean().clamp(min=1e-4)

    new_vecs = []
    for ch in new_chars:
        vocab.append(ch)
        stoi[ch] = len(vocab) - 1
        noise = torch.randn(mean.numel(), device=device) * 1e-3
        v = mean + noise
        v = v / v.norm().clamp(min=1e-8) * target
        new_vecs.append(v.to(w_old.dtype))

    new_w = torch.cat([w_old, torch.stack(new_vecs, dim=0)], dim=0)
    new_emb = nn.Embedding(len(vocab), w_old.size(1), device=device, dtype=w_old.dtype)
    new_emb.weight.data.copy_(new_w)
    new_emb.weight.requires_grad_(w_old.requires_grad)
    model.wte = new_emb
    cfg["vocab_size"] = len(vocab)
    if hasattr(model, "cp"):
        cp = torch.tensor(
            [ord(c) if len(c) == 1 else (zlib.crc32(c.encode("utf-8")) + 0x110000) for c in vocab],
            dtype=torch.long, device=device,
        )
        model.register_buffer("cp", cp, persistent=False)
    return len(new_chars)


def encode_text_online(text, model, cfg, vocab, stoi, unk_id, allow_grow, device):
    missing, seen = [], set()
    for c in text:
        if c not in stoi and c not in seen:
            seen.add(c)
            missing.append(c)
    if missing:
        if allow_grow or unk_id is None:
            added = expand_vocab_online(model, cfg, vocab, stoi, missing, device)
            print(f"[词表] 在线吸收 {added} 个新字：{''.join(missing[:12])}")
        else:
            print(f"[词表] 映射 {len(missing)} 个未知字到占位符")
    return [stoi[c] if c in stoi else unk_id for c in text]


def inplace_ttt_step(model, opt, ids, cfg, device, dtype, steps):
    """纯 In-Place Test-Time Training（无 LoRA）：仅在 /teach 或 /correct 时微调最后一层投影。"""
    if opt is None or steps <= 0 or len(ids) < 2:
        return None
    T = cfg["block_size"]
    seq = torch.tensor([ids[-(T + 1):]], dtype=torch.long, device=device)
    x_in, y_tg = seq[:, :-1], seq[:, 1:]
    eff_dtype = resolve_dtype(device, dtype)
    scaler = make_grad_scaler(device, eff_dtype)
    model.eval()
    with torch.no_grad(), autocast_ctx(device, eff_dtype):
        _, loss0 = model(x_in, y_tg)
    ppl0 = math.exp(min(20.0, loss0.item()))
    model.train()
    for _ in range(steps):
        with autocast_ctx(device, eff_dtype):
            _, loss = model(x_in, y_tg)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        scaler.step(opt)
        scaler.update()
    model.eval()
    with torch.no_grad(), autocast_ctx(device, eff_dtype):
        _, loss1 = model(x_in, y_tg)
    ppl1 = math.exp(min(20.0, loss1.item()))
    return ppl0, ppl1


def next_version_path(path):
    base, ext = os.path.splitext(path)
    m = re.match(r"^(.*)_learn(\d+)$", base)
    stem, n = (m.group(1), int(m.group(2)) + 1) if m else (base, 1)
    while os.path.exists(f"{stem}_learn{n}{ext}"):
        n += 1
    return f"{stem}_learn{n}{ext}"


def _open_replay_source(replay_path, stoi, unk, T):
    if not replay_path:
        return None, None
    if os.path.isdir(replay_path):
        meta, rep_mm, _ = load_bin_dataset(replay_path)
        if list(meta["vocab"]) != [k for k, _ in sorted(stoi.items(), key=lambda kv: kv[1])][:len(meta["vocab"])]:
            print(f"提示：{replay_path} 词表与当前模型不一致，跳过旧语料回放")
            return None, None
        if len(rep_mm) <= T + 2:
            print(f"提示：{replay_path} 长度不足一个完整训练窗口（{len(rep_mm)} <= {T + 2}），跳过旧语料回放")
            return None, None
        return "bin", rep_mm
    if os.path.isfile(replay_path):
        txt = read_text(replay_path)
        unk_id = stoi.get(unk, 0) if unk is not None else 0
        ids = torch.tensor([stoi.get(c, unk_id) for c in txt], dtype=torch.long)
        if len(ids) > T + 2:
            return "txt", ids
    print(f"提示：找不到回放语料 {replay_path}，将仅用记忆数据微调（无旧语料混训）")
    return None, None


def dream_dedup_stories(stories):
    """睡前整理（Auto Dream 剪枝合并）：去重并消解同提示词多轮 /correct 的前后矛盾，保留最新版。"""
    kept = []
    seen_norm = {}
    seen_first = {}
    n_dup, n_contra = 0, 0
    for raw in stories:
        norm = re.sub(r"\s+", " ", raw.strip())
        if not norm:
            continue
        lines = [ln.strip() for ln in raw.strip().splitlines() if ln.strip()]
        first = lines[0] if len(lines) >= 2 and len(lines[0]) >= 4 else None
        if norm in seen_norm:
            kept[seen_norm[norm]] = None
            n_dup += 1
        elif first is not None and first in seen_first:
            if kept[seen_first[first]] is not None:
                kept[seen_first[first]] = None
                n_contra += 1
        pos = len(kept)
        kept.append(raw.strip())
        seen_norm[norm] = pos
        if first is not None:
            seen_first[first] = pos
    return [x for x in kept if x is not None], n_dup, n_contra


def _dream_output_path(mem_path):
    base, ext = os.path.splitext(mem_path)
    return f"{base}_dream{ext or '.txt'}"


@torch.no_grad()
def score_memory_surprise(model, stories, stoi, unk_id, T, device, eff_dtype):
    """用当前模型评估每条记忆的按目标 token 数加权平均 loss / 惊奇度，挑出没学会的错题高权重强化。"""
    was_train = model.training
    model.eval()
    results = []
    for s in stories:
        ids = [stoi.get(c, unk_id) for c in (s + "\n\n")]
        if len(ids) < 2:
            results.append((s, ids, 1.0))
            continue
        loss_sum, tok_sum = 0.0, 0
        for off in range(0, len(ids) - 1, T):
            win = ids[off:off + T + 1]
            if len(win) < 2:
                break
            n_tgt = len(win) - 1
            seq = torch.tensor([win], dtype=torch.long, device=device)
            with autocast_ctx(device, eff_dtype):
                _, lv = model(seq[:, :-1], seq[:, 1:])
            loss_sum += float(lv.item()) * n_tgt
            tok_sum += n_tgt
        avg_loss = loss_sum / max(1, tok_sum)
        results.append((s, ids, avg_loss))
    if was_train:
        model.train()
    return results


def _char_ngram_rep_ratio(text, n=4):
    """计算字符级 n-gram 重复率（1 - unique/total）以及单字连续重复最大长度。"""
    s = re.sub(r"\s+", " ", text).strip()
    if len(s) < max(2, n):
        return 0.0, 1
    grams = [s[i:i + n] for i in range(len(s) - n + 1)]
    rep_ratio = 1.0 - (len(set(grams)) / max(1, len(grams)))
    max_streak, cur_streak, prev = 1, 1, None
    for ch in s:
        if ch == prev:
            cur_streak += 1
            if cur_streak > max_streak:
                max_streak = cur_streak
        else:
            cur_streak = 1
            prev = ch
    return rep_ratio, max_streak


def verify_rollout_text(text, unk=None, pattern=None, min_chars=16):
    """启发式文本质量 + 可选正则规则评分器（防复读/防乱码/长度/标点/正则格式，非事实真伪判定）：返回 (reward[0..1], passed, reason)。"""
    stripped = (text or "").strip()
    if not stripped:
        return 0.0, False, "empty"
    if len(stripped) < min_chars:
        return round(0.15 * len(stripped) / max(1, min_chars), 4), False, "short"
    if unk and unk in stripped:
        unk_rate = stripped.count(unk) / max(1, len(stripped))
        if unk_rate > 0.05:
            return round(max(0.0, 0.25 - unk_rate), 4), False, "unk"
    else:
        unk_rate = 0.0
    ctrl = sum(1 for c in stripped if ord(c) < 32 and c not in "\n\r\t")
    if ctrl / max(1, len(stripped)) > 0.02:
        return 0.05, False, "ctrl"
    rep4, streak = _char_ngram_rep_ratio(stripped, n=4)
    if streak >= 6 or rep4 > 0.55:
        return round(max(0.0, 0.35 * (1.0 - rep4)), 4), False, "repeat"
    pat_ok = True
    if pattern:
        try:
            pat_ok = bool(re.search(pattern, stripped, flags=re.MULTILINE))
        except re.error:
            pat_ok = (pattern in stripped)
    diversity = max(0.0, 1.0 - rep4)
    len_score = min(1.0, len(stripped) / max(min_chars * 2, 32))
    punct_bonus = 0.1 if any(p in stripped for p in ("。", "！", "？", ".", "!", "?", "，", ",")) else 0.0
    unk_pen = min(0.25, unk_rate * 2.0)
    base = 0.50 * diversity + 0.30 * len_score + punct_bonus - unk_pen
    if pattern:
        reward = (0.45 + 0.55 * max(0.0, min(1.0, base))) if pat_ok else 0.20 * max(0.0, min(1.0, base))
        return round(max(0.0, min(1.0, reward)), 4), pat_ok, ("ok" if pat_ok else "no_match")
    reward = max(0.0, min(1.0, base + 0.10))
    return round(reward, 4), True, "ok"


@torch.no_grad()
def dream_generate_replay(teacher, vocab, T, n_samples, device, eff_dtype, g, unk=None, return_stats=False):
    """离线做梦回放：过采样后经本地验真器过滤复读/乱码塌缩样本，仅保留高质量伪经验用于 KL 防遗忘。"""
    if n_samples <= 0 or not hasattr(teacher, "forward_cached"):
        return (None, 0, 0) if return_stats else None
    was_train = teacher.training
    teacher.eval()
    cand_n = min(max(n_samples * 2, n_samples + 4), n_samples + 24)
    cands = [i for i, c in enumerate(vocab) if not c.isspace()] or list(range(len(vocab)))
    pick = torch.randint(0, len(cands), (cand_n,), generator=g).tolist()
    cur = torch.tensor([[cands[j]] for j in pick], dtype=torch.long, device=device)
    seqs = [cur]
    cache = None
    top_k = min(50, len(vocab))
    for _ in range(T):
        with autocast_ctx(device, eff_dtype):
            logits, cache = teacher.forward_cached(cur, cache=cache, fp8_kv=True)
        lg = logits[:, -1].float() / 0.9
        if top_k < lg.size(-1):
            v, _ = torch.topk(lg, top_k, dim=-1)
            lg = lg.masked_fill(lg < v[:, -1:], -float("inf"))
        probs = F.softmax(lg, dim=-1).cpu()
        cur = torch.multinomial(probs, 1, generator=g).to(device)
        seqs.append(cur)
    if was_train:
        teacher.train()
    all_seqs = torch.cat(seqs, dim=1)
    scored_rows = []
    min_ch = max(16, T // 4)
    for idx_r in range(all_seqs.size(0)):
        txt = "".join(vocab[int(t)] for t in all_seqs[idx_r].tolist())
        rew, ok, _ = verify_rollout_text(txt, unk=unk, min_chars=min_ch)
        scored_rows.append((1 if ok else 0, rew, idx_r))
    scored_rows.sort(key=lambda x: (x[0], x[1]), reverse=True)
    keep_idx = [r[2] for r in scored_rows[:n_samples]]
    n_passed = sum(1 for r in scored_rows if r[0] == 1)
    n_dropped = max(0, cand_n - n_passed)
    out_seqs = all_seqs[torch.tensor(keep_idx, dtype=torch.long, device=device)]
    if return_stats:
        return out_seqs, n_passed, n_dropped
    return out_seqs


def sleep_train(a, ckpt_path, device, live_vocab=None, live_model=None):
    """AI 睡眠巩固（做梦整理去重消歧 + 惊奇度加权 + 旧语料/自生成梦境双回放 + KL 防遗忘），存为 xxx_learnN.pt。"""
    if not os.path.isfile(a.memory):
        print(f"记忆文件 {a.memory} 不存在，没有可学的内容")
        return None
    with open(a.memory, encoding="utf-8-sig") as f:
        mem_text = f.read()
    raw_stories = [x.strip() for x in re.split(r"\n\s*\n", mem_text.replace("\r\n", "\n")) if x.strip()]
    if not raw_stories:
        print("记忆文件是空的，没有可学的内容")
        return None

    if a.dream:
        stories, n_dup, n_contra = dream_dedup_stories(raw_stories)
        dream_path = _dream_output_path(a.memory)
        with open(dream_path, "w", encoding="utf-8") as df:
            df.write("\n\n".join(stories) + "\n\n")
        print(f"[做梦整理] {len(raw_stories)} 段 -> 保留 {len(stories)} 段（去重 {n_dup}、消解旧纠正 {n_contra}），已存到 {dream_path}")
    else:
        stories = raw_stories

    if not os.path.isfile(ckpt_path):
        die(f"找不到检查点 {ckpt_path}")
    ck = torch.load(ckpt_path, map_location=device, weights_only=True)
    cfg = dict(ck["config"])
    _warn_ignored_struct_args(a, cfg, source_label="检查点")
    vocab = list(live_vocab) if live_vocab is not None else list(ck["vocab"])
    stoi = {c: i for i, c in enumerate(vocab)}
    unk = ck.get("unk") or ("□" if "□" in stoi else None)
    unk_id = stoi.get(unk, 0) if unk is not None else 0
    text = "\n\n".join(stories) + "\n\n"
    miss = sorted({c for c in text if c not in stoi})
    if miss:
        if a.grow_vocab_in_chat or unk is None:
            for c in miss:
                stoi[c] = len(vocab)
                vocab.append(c)
            print(f"[词表] 睡眠阶段吸收 {len(miss)} 个新字：{''.join(miss[:12])}")
        else:
            print(f"提示：{len(miss)} 种字不在词表里，按占位符 {unk} 处理")

    cfg["vocab_size"] = len(vocab)
    student = build_model(cfg, vocab).to(device)
    teacher = build_model(cfg, vocab).to(device)
    if len(vocab) == len(ck["vocab"]):
        student.load_state_dict(ck["model"])
        teacher.load_state_dict(ck["model"])
    else:
        transfer_weights(student, ck, vocab, device)
        transfer_weights(teacher, ck, vocab, device)
    teacher.eval()
    if live_model is not None:
        src_model = _unwrap(live_model)
        st_params = dict(student.named_parameters())
        n_ttt_sync = 0
        with torch.no_grad():
            for nm, prm in src_model.named_parameters():
                dst = st_params.get(nm)
                if dst is None:
                    continue
                if dst.shape == prm.shape:
                    dst.copy_(prm.detach().to(device=dst.device, dtype=dst.dtype))
                    n_ttt_sync += 1
                elif nm == "wte.weight" and dst.size(1) == prm.size(1) and dst.size(0) > prm.size(0):
                    dst[:prm.size(0)].copy_(prm.detach().to(device=dst.device, dtype=dst.dtype))
                    n_ttt_sync += 1
        if n_ttt_sync > 0 and getattr(a, "ttt_steps", 0) > 0:
            print(f"[TTT 衔接] 已同步对话期实时快权重/词表更新到学生模型（老师模型仍锚定 {ckpt_path}）")

    T = cfg["block_size"]
    eff_dtype = resolve_dtype(device, a.dtype)
    if eff_dtype == "fp8_fp4":
        hw = has_fp8_hw(device)
        apply_fp8_fp4(student, use_hw_fp8=hw, use_hadamard=a.hadamard)
        apply_fp8_fp4(teacher, use_hw_fp8=hw, use_hadamard=a.hadamard)
    elif eff_dtype == "fp8":
        hw = has_fp8_hw(device)
        apply_fp8(student, use_hw=hw)
        apply_fp8(teacher, use_hw=hw)

    if a.dream:
        scored = score_memory_surprise(teacher, stories, stoi, unk_id, T, device, eff_dtype)
        weighted_ids = []
        tiers = [0, 0, 0]
        for _, s_ids, s_loss in scored:
            if s_loss < 0.4:
                rep_n = 1
                tiers[0] += 1
            elif s_loss < 1.5:
                rep_n = 2
                tiers[1] += 1
            else:
                rep_n = 4
                tiers[2] += 1
            weighted_ids.extend(s_ids * rep_n)
        print(f"[惊奇度分级] 已熟记(1x) {tiers[0]} 段 | 巩固中(2x) {tiers[1]} 段 | 高惊奇错题(4x) {tiers[2]} 段")
        mem_ids = torch.tensor(weighted_ids, dtype=torch.long)
    else:
        mem_ids = torch.tensor([stoi.get(c, unk_id) for c in text], dtype=torch.long)
    while len(mem_ids) < T + 2:
        mem_ids = torch.cat([mem_ids, mem_ids])

    rep_mode, rep_data = _open_replay_source(a.replay, stoi, unk, T)
    if rep_mode == "bin":
        import numpy as np
        np_offs = np.arange(T + 1, dtype=np.int64)

    g = torch.Generator().manual_seed(a.seed)
    dream_seqs = None
    if a.dream and (rep_mode is None or a.dream_mix > 0) and a.dream_samples > 0:
        dream_seqs, d_pass, d_drop = dream_generate_replay(
            teacher, vocab, T, a.dream_samples, device, eff_dtype, g, unk=unk, return_stats=True
        )
        if dream_seqs is not None:
            print(f"[梦境回放] 由老师模型自生成并经本地验真择优保留 {dream_seqs.size(0)} 条（候选合格 {d_pass}，过滤塌缩/复读 {d_drop}）")

    student.train()
    for prm in teacher.parameters():
        prm.requires_grad_(False)
    opt = torch.optim.AdamW(student.parameters(), lr=a.sleep_lr, betas=(0.9, 0.95), weight_decay=0.0)
    has_replay = (rep_mode is not None) or (dream_seqs is not None)
    Bm = max(1, a.sleep_batch // (1 + max(0, a.replay_ratio))) if has_replay else a.sleep_batch
    Br = (a.sleep_batch - Bm) if (has_replay and a.replay_ratio > 0) else 0
    n_tok = len(mem_ids)
    scaler = make_grad_scaler(device, eff_dtype)

    rep_src_desc = "旧语料+梦境混放" if (rep_mode and dream_seqs is not None) else ("旧语料回放" if rep_mode else ("自生成梦境回放" if dream_seqs is not None else "无回放"))
    print(f"===== 睡眠巩固 =====\n记忆 {len(stories)} 段（加权长度 {n_tok} 字）；每步 {Bm} 个记忆窗口 + {Br} 个{rep_src_desc}窗口；"
          f"{a.sleep_steps} 步，lr={a.sleep_lr}，KL 系数 {a.kl}")
    t0 = time.time()
    for step in range(1, a.sleep_steps + 1):
        lr = a.sleep_lr * min(1.0, step / max(1, a.sleep_steps // 10))
        for gr in opt.param_groups:
            gr["lr"] = lr
        mi = torch.randint(0, max(1, n_tok - T - 1), (Bm,), generator=g)
        mem = torch.stack([mem_ids[i:i + T + 1] for i in mi.tolist()]).to(device)
        with autocast_ctx(device, eff_dtype):
            _, l_mem = student(mem[:, :-1], mem[:, 1:])
        if Br > 0:
            use_dream = (rep_mode is None) or (dream_seqs is not None and a.dream_mix > 0 and float(torch.rand((), generator=g).item()) < a.dream_mix)
            if use_dream:
                di = torch.randint(0, dream_seqs.size(0), (Br,), generator=g).to(device)
                rep = dream_seqs[di]
            elif rep_mode == "bin":
                ri = torch.randint(0, len(rep_data) - T - 1, (Br,), generator=g).numpy()
                rep = torch.from_numpy(np.asarray(rep_data[ri[:, None] + np_offs[None, :]]).astype(np.int64)).to(device)
            else:
                ri = torch.randint(0, len(rep_data) - T - 1, (Br,), generator=g)
                rep = torch.stack([rep_data[i:i + T + 1] for i in ri.tolist()]).to(device)
            with autocast_ctx(device, eff_dtype):
                lg, l_rep = student(rep[:, :-1], rep[:, 1:])
                with torch.no_grad():
                    lt, _ = teacher(rep[:, :-1])
            kl = F.kl_div(F.log_softmax(lg.float(), -1), F.log_softmax(lt.float(), -1),
                          log_target=True, reduction="batchmean") / T
        else:
            l_rep = kl = torch.zeros((), device=device)
        loss = l_mem + l_rep + a.kl * kl
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        old_s = scaler.get_scale() if scaler.is_enabled() else 1.0
        scaler.step(opt)
        scaler.update()
        if (not scaler.is_enabled() or scaler.get_scale() >= old_s) and hasattr(student, "update_moe_biases"):
            student.update_moe_biases(lr_bias=a.moe_bias_lr)
        if step % max(1, a.sleep_steps // 5) == 0 or step == a.sleep_steps:
            print(f"sleep {step}/{a.sleep_steps} | 记忆 {l_mem.item():.4f} | 回放 {l_rep.item():.4f} | KL {kl.item():.4f}")
    out = a.out or next_version_path(ckpt_path)
    student.eval()
    save_ckpt(out, student, cfg, vocab, ck.get("step", 0), best_val=ck.get("best_val"), unk=ck.get("unk"))
    if a.archive_memory:
        arch = os.path.splitext(a.memory)[0] + "_learned.txt"
        with open(arch, "a", encoding="utf-8") as f:
            f.write(text)
        open(a.memory, "w", encoding="utf-8").close()
        print(f"已学过的内容挪到 {arch}，{a.memory} 清空")
    print(f"睡眠结束，{time.time() - t0:.1f}s，新版本：{out}（原模型 {ckpt_path} 没动）")
    return out


def _attach_inplace_ttt(model, ttt_lr):
    """若开启 --ttt_steps > 0，仅解冻最后一块下投影作为纯 In-Place 快权重（无 LoRA），并同步新词表嵌入。"""
    for p in model.parameters():
        p.requires_grad_(False)
    last_blk = model.blocks[-1] if hasattr(model, "blocks") and len(model.blocks) > 0 else None
    fast = []
    if last_blk is not None:
        for nm, p in last_blk.named_parameters():
            if any(k in nm for k in ("w_down", "proj")):
                p.requires_grad_(True)
                fast.append(p)
    if not fast:
        return None
    return torch.optim.AdamW(fast, lr=ttt_lr, betas=(0.9, 0.95), weight_decay=0.0)


def chat(a):
    device = pick_device(a.device)
    path = a.chat
    ck, model = load_for_use(path, device)
    cfg = dict(ck["config"])
    _warn_ignored_struct_args(a, cfg, source_label="检查点")
    vocab = list(ck["vocab"])
    stoi = {c: i for i, c in enumerate(vocab)}
    unk = ck.get("unk") or ("□" if "□" in stoi else None)
    unk_id = stoi.get(unk) if unk is not None else None
    rs = ckpt_rope_scale(a, cfg)
    if rs > 1.0:
        extend_rope_buffers(model, rs)
    eff_dtype = resolve_dtype(device, a.dtype)
    if a.quant != "none":
        apply_quant(model, a.quant, device, keep_last_trainable=(a.ttt_steps > 0), use_hadamard=a.hadamard)
    elif eff_dtype == "fp8_fp4":
        apply_fp8_fp4(model, use_hw_fp8=has_fp8_hw(device), use_hadamard=a.hadamard)
    elif eff_dtype == "fp8":
        apply_fp8(model, use_hw=has_fp8_hw(device))
    if a.gen_loops and hasattr(model, "loops_eval"):
        model.loops_eval = a.gen_loops
    maybe_compile_model(model, a.compile, for_infer=(a.ttt_steps <= 0))
    use_fp8_kv = bool(a.fp8_kv or eff_dtype == "fp8_fp4" or a.quant == "mix")
    ttt_opt = _attach_inplace_ttt(model, a.ttt_lr) if a.ttt_steps > 0 else None

    g = torch.Generator()
    g.manual_seed(a.seed)
    T = model.rope_cos.size(0) if hasattr(model, "rope_cos") else cfg["block_size"]
    history_ids = []
    delta_states = {} if (cfg.get("arch") == "modern" and cfg.get("hybrid_ratio", 0) > 0) else None
    last_reply = None
    last_prompt = ""

    q_tag = f" | 量化={a.quant}" if a.quant != "none" else ""
    kv_tag = "FP8" if use_fp8_kv else "FP16"
    spec_tag = " | MTP自投机=开" if (a.spec_decode and getattr(model, "mtp", 0) > 0) else ""
    print(f"已加载 {path} | arch={cfg.get('arch', 'modern')} | 精度={eff_dtype}{q_tag} | KV={kv_tag}{spec_tag}")
    if delta_states is not None:
        print("Gated DeltaNet-2 跨轮快权重状态已开启（超长对话自动压入矩阵态 S）")
    print(f"支持多轮上下文。命令：\n"
          f"  /keep          把上一段存进 {a.memory}\n"
          f"  /keep 文字      把你写的这段存进去\n"
          f"  /teach 知识     存入记忆并触发 In-Place 快权重学习（若 --ttt_steps > 0）\n"
          f"  /correct 纠正   把上一轮输入+你的理想纠正存入记忆\n"
          f"  /mem           看记忆里攒了几段\n"
          f"  /dream         试整理记忆（去重+消解矛盾+按惊奇度体检，写到 *_dream.txt）\n"
          f"  /reset         清空当前多轮对话历史\n"
          f"  /sleep         做梦整理并把记忆巩固进权重，存成新版本并换上\n"
          f"  /quit          退出")

    while True:
        try:
            line = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in ("/quit", "/exit", "/q"):
            break
        if line == "/reset":
            history_ids = []
            if delta_states is not None:
                delta_states.clear()
            print("[重置] 已清空多轮对话历史")
            continue
        if line == "/mem":
            n = 0
            if os.path.isfile(a.memory):
                with open(a.memory, encoding="utf-8-sig") as f:
                    n = len([x for x in re.split(r"\n\s*\n", f.read().replace("\r\n", "\n")) if x.strip()])
            print(f"{a.memory} 里有 {n} 段")
            continue
        if line == "/dream":
            if not os.path.isfile(a.memory):
                print(f"记忆文件 {a.memory} 不存在")
                continue
            with open(a.memory, encoding="utf-8-sig") as f:
                raw_s = [x.strip() for x in re.split(r"\n\s*\n", f.read().replace("\r\n", "\n")) if x.strip()]
            if not raw_s:
                print("记忆文件是空的")
                continue
            cleaned, n_dup, n_contra = dream_dedup_stories(raw_s)
            dp = _dream_output_path(a.memory)
            with open(dp, "w", encoding="utf-8") as df:
                df.write("\n\n".join(cleaned) + "\n\n")
            scored = score_memory_surprise(model, cleaned, stoi, unk_id if unk_id is not None else 0, cfg["block_size"], device, eff_dtype)
            scored.sort(key=lambda x: x[2], reverse=True)
            print(f"[做梦整理预览] {len(raw_s)} 段 -> {len(cleaned)} 段（去重 {n_dup}、消解旧纠正 {n_contra}），已存 {dp}")
            for i_s, (st_txt, _, st_l) in enumerate(scored[:5], start=1):
                tag = "高惊奇(4x)" if st_l >= 1.5 else ("巩固(2x)" if st_l >= 0.4 else "已熟(1x)")
                prev_txt = st_txt.replace("\n", " / ")[:36]
                print(f"  {i_s}. [{tag} loss={st_l:.2f}] {prev_txt}")
            continue
        if line.startswith("/keep"):
            piece = line[5:].strip() or last_reply
            if not piece:
                print("还没有可存的内容")
                continue
            with open(a.memory, "a", encoding="utf-8") as f:
                f.write(piece.strip() + "\n\n")
            print(f"已存进 {a.memory}（{len(piece)} 字）")
            continue
        if line.startswith("/teach ") or line.startswith("/correct "):
            if line.startswith("/teach "):
                txt = line[7:].strip()
            else:
                corr = line[9:].strip()
                txt = (last_prompt + "\n" + corr) if last_prompt else corr
            if not txt:
                continue
            with open(a.memory, "a", encoding="utf-8") as f:
                f.write(txt + "\n\n")
            ids = encode_text_online(txt, model, cfg, vocab, stoi, unk_id, a.grow_vocab_in_chat, device)
            if ttt_opt is not None:
                res = inplace_ttt_step(model, ttt_opt, ids, cfg, device, a.dtype, a.ttt_steps)
                if res is not None:
                    print(f"[已记忆+In-Place TTT] ppl: {res[0]:.2f} -> {res[1]:.2f}（已写入 {a.memory}）")
                    continue
            print(f"[已记忆] 已存入 {a.memory}（稍后可用 /sleep 巩固进权重）")
            continue
        if line == "/sleep":
            new = sleep_train(a, path, device, live_vocab=vocab, live_model=model)
            if new:
                path = new
                ck, model = load_for_use(path, device)
                cfg = dict(ck["config"])
                _warn_ignored_struct_args(a, cfg, source_label="检查点")
                vocab = list(ck["vocab"])
                stoi = {c: i for i, c in enumerate(vocab)}
                unk = ck.get("unk") or ("□" if "□" in stoi else None)
                unk_id = stoi.get(unk) if unk is not None else None
                rs = ckpt_rope_scale(a, cfg)
                if rs > 1.0:
                    extend_rope_buffers(model, rs)
                T = model.rope_cos.size(0) if hasattr(model, "rope_cos") else cfg["block_size"]
                if a.quant != "none":
                    apply_quant(model, a.quant, device, keep_last_trainable=(a.ttt_steps > 0), use_hadamard=a.hadamard)
                elif eff_dtype == "fp8_fp4":
                    apply_fp8_fp4(model, use_hw_fp8=has_fp8_hw(device), use_hadamard=a.hadamard)
                elif eff_dtype == "fp8":
                    apply_fp8(model, use_hw=has_fp8_hw(device))
                if a.gen_loops and hasattr(model, "loops_eval"):
                    model.loops_eval = a.gen_loops
                maybe_compile_model(model, a.compile, for_infer=(a.ttt_steps <= 0))
                ttt_opt = _attach_inplace_ttt(model, a.ttt_lr) if a.ttt_steps > 0 else None
                history_ids = []
                if delta_states is not None:
                    delta_states.clear()
                print(f"已换上 {path}")
            continue

        last_prompt = line
        p_ids = encode_text_online(line, model, cfg, vocab, stoi, unk_id, a.grow_vocab_in_chat, device)
        history_ids.extend(p_ids)
        if len(history_ids) > T:
            if delta_states is not None:
                overflow = len(history_ids) - T
                with torch.no_grad(), autocast_ctx(device, a.dtype):
                    for off in range(0, overflow, T):
                        evict = torch.tensor([history_ids[off:min(overflow, off + T)]], dtype=torch.long, device=device)
                        model(evict, delta_states=delta_states, update_delta_states=True)
            history_ids = history_ids[-T:]

        idx = torch.tensor([history_ids[-T:]], dtype=torch.long, device=device)
        out_chars = sample_tokens(
            model, cfg, vocab, idx, a.max_new, a.temperature, a.top_k, a.min_p,
            a.rep_penalty, a.rep_window, True, g, device, a.dtype,
            delta_states=delta_states, update_delta_states=False,
            fp8_kv=use_fp8_kv, spec_decode=a.spec_decode,
        )
        reply = "".join(out_chars)
        history_ids.extend([stoi[c] for c in out_chars])
        if len(history_ids) > T:
            if delta_states is not None:
                overflow = len(history_ids) - T
                with torch.no_grad(), autocast_ctx(device, a.dtype):
                    for off in range(0, overflow, T):
                        evict = torch.tensor([history_ids[off:min(overflow, off + T)]], dtype=torch.long, device=device)
                        model(evict, delta_states=delta_states, update_delta_states=True)
            history_ids = history_ids[-T:]
        last_reply = line + reply
        print(reply)


# ============================== 单卡体检 / 自动调优 / GRPO 验真自博弈 ==============================
def _load_diag_corpus_and_cfg(a, device):
    """供 --doctor / --autotune 复用：读取语料（含可选 SFT 标签）、构造 cfg（支持 dense→MoE 热启动），不触碰生产检查点。"""
    if not a.data:
        die("该模式需要语料路径（txt 文件或 prepare_data.py 生成的目录）")
    bin_mode = os.path.isdir(a.data)
    train_lbl_src = val_lbl_src = None
    if bin_mode:
        meta, train_mm, val_mm = load_bin_dataset(a.data)
        train_lbl_mm = try_load_bin_labels(a.data, "train", meta)
        val_lbl_mm = try_load_bin_labels(a.data, "val", meta)
        if (train_lbl_mm is not None) != (val_lbl_mm is not None):
            present = "train_lbl.bin" if train_lbl_mm is not None else "val_lbl.bin"
            missing = "val_lbl.bin" if train_lbl_mm is not None else "train_lbl.bin"
            die(f"检测到 {a.data} 中存在 {present}，但缺少 {missing}；SFT loss 掩码标签必须成对存在")
        vocab = list(meta["vocab"])
        n_train_tok, n_val_tok = len(train_mm), len(val_mm)
        train_src, val_src = train_mm, val_mm
        train_lbl_src, val_lbl_src = train_lbl_mm, val_lbl_mm
    else:
        text = read_text(a.data)
        vocab = sorted(set(text))
        stoi = {c: i for i, c in enumerate(vocab)}
        data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
        n_train = int(len(data) * 0.9)
        train_src = data[:n_train].to(device)
        val_src = data[n_train:].to(device)
        n_train_tok, n_val_tok = len(train_src), len(val_src)
    init = None
    moe_upcycle = False
    if a.init_from:
        if not os.path.isfile(a.init_from):
            die(f"找不到 {a.init_from}")
        init = torch.load(a.init_from, map_location="cpu", weights_only=True)
        cfg = dict(init["config"])
        explicit = getattr(a, "_explicit_flags", None) or set()
        old_n_experts = int(cfg.get("n_experts", 1))
        if "n_experts" in explicit and int(a.n_experts) != old_n_experts:
            if old_n_experts > 1:
                die("--init_from 检查点本身已是 MiniMoE，暂不支持再次切换专家数")
            if int(a.n_experts) <= 1:
                die("--init_from 检查点是稠密模型，--n_experts 必须 > 1 才能触发 dense→MoE 热启动")
            moe_upcycle = True
            cfg["n_experts"] = a.n_experts
            cfg["top_k_experts"] = a.top_k_experts
            cfg["shared_experts"] = a.shared_experts
            cfg["moe_dim"] = a.moe_dim
            cfg["moe_every"] = a.moe_every
        _warn_ignored_struct_args(a, cfg, source_label="init_from 检查点")
        cfg["vocab_size"] = len(vocab)
        cfg["dropout"] = a.dropout
    else:
        cfg = {
            "n_layer": a.n_layer, "n_head": a.n_head,
            "n_kv_head": resolve_n_kv_head(a.n_head, a.n_kv_head),
            "n_embd": a.n_embd, "block_size": a.block_size,
            "vocab_size": len(vocab), "dropout": a.dropout,
            "arch": a.arch, "mtp": a.mtp, "loops": a.loops,
            "qk_norm": not a.no_qk_norm, "gated": not a.no_gated,
            "peri_norm": not a.no_peri_norm,
            "hybrid_ratio": a.hybrid_ratio, "delta_chunk": a.delta_chunk,
            "window_size": a.window_size, "global_every": a.global_every,
            "n_experts": a.n_experts, "top_k_experts": a.top_k_experts,
            "shared_experts": a.shared_experts, "moe_dim": a.moe_dim, "moe_every": a.moe_every,
            "ffn_share_group": a.ffn_share_group,
            "vres": not a.no_vres, "canon": a.canon, "ffn": a.ffn, "ffn_mult": a.ffn_mult,
            "engram": a.engram, "engram_dim": a.engram_dim,
            "hc_n": a.hc_n, "hc_iters": a.hc_iters, "prelude": a.prelude, "coda": a.coda,
            "softcap": a.softcap, "zloss": a.zloss,
            "rope_scale": train_rope_scale(a), "modern_vres": bool(a.modern_vres),
        }
    T = cfg["block_size"]
    if n_train_tok < T + 2 or n_val_tok < T + 2:
        die("语料太短，不够切分一个完整 block_size 窗口")
    return bin_mode, vocab, train_src, val_src, train_lbl_src, val_lbl_src, n_train_tok, cfg, init, moe_upcycle


def _sample_diag_batch(bin_mode, src, n_tok, B, T, gen, device, lbl_src=None):
    hi = max(1, n_tok - T - 1)
    if lbl_src is None:
        ix = torch.randint(0, hi + 1, (B,), generator=gen)
        if bin_mode:
            import numpy as np
            np_offs = np.arange(T + 1, dtype=np.int64)
            rows = np.asarray(src[ix.numpy()[:, None] + np_offs[None, :]]).astype(np.int64)
            ch = torch.from_numpy(rows)
            if device == "cuda":
                ch = ch.pin_memory()
            ch = ch.to(device, non_blocking=True)
            return ch[:, :-1], ch[:, 1:], ch.size(0) * T
        offs = torch.arange(T + 1, device=device)
        ch = src[ix.to(device)[:, None] + offs[None, :]]
        return ch[:, :-1], ch[:, 1:], ch.size(0) * T
    import numpy as np
    np_offs = np.arange(T + 1, dtype=np.int64)
    for _ in range(8):
        ix = torch.randint(0, hi + 1, (B,), generator=gen)
        ix_np = ix.numpy()[:, None] + np_offs[None, :]
        lbl_rows = np.asarray(lbl_src[ix_np]).astype(np.int64)
        n_valid = int((lbl_rows[:, 1:] != IGNORE).sum())
        if n_valid > 0:
            rows = np.asarray(src[ix_np]).astype(np.int64)
            ch = torch.from_numpy(rows)
            lbl_ch = torch.from_numpy(lbl_rows)
            if device == "cuda":
                ch = ch.pin_memory()
                lbl_ch = lbl_ch.pin_memory()
            ch = ch.to(device, non_blocking=True)
            lbl_ch = lbl_ch.to(device, non_blocking=True)
            return ch[:, :-1], lbl_ch[:, 1:], n_valid
    rows = np.asarray(src[ix_np]).astype(np.int64)
    ch = torch.from_numpy(rows)
    lbl_ch = torch.from_numpy(lbl_rows)
    if device == "cuda":
        ch = ch.pin_memory()
        lbl_ch = lbl_ch.pin_memory()
    return ch.to(device, non_blocking=True)[:, :-1], lbl_ch.to(device, non_blocking=True)[:, 1:], 0


def _diag_total_loss(model, loss, mtp_weight):
    total = loss
    aux = getattr(model, "aux_loss", None)
    if aux is not None:
        total = total + mtp_weight * aux
    extra = getattr(model, "extra_loss", None)
    if extra is not None:
        total = total + extra
    return total


def doctor_check(a):
    """开训前单卡体检（人工基线 + InfraRSI 不变量）：显存拆解、init loss≈log(V)、25步过拟合、数据/计算占比。"""
    device = pick_device(a.device)
    eff_dtype = resolve_dtype(device, a.dtype)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats()
    bin_mode, vocab, train_src, _, train_lbl_src, _, n_train_tok, cfg, init, moe_upcycle = _load_diag_corpus_and_cfg(a, device)
    T, B, V = cfg["block_size"], max(1, int(a.batch)), len(vocab)
    grad_accum = max(1, int(a.grad_accum))

    torch.manual_seed(a.seed)
    model = build_model(cfg, vocab).to(device)
    if init is not None:
        if moe_upcycle:
            upcycle_dense_to_minimoe(
                model, init, vocab, device,
                down_scale=a.moe_upcycle_scale, q_noise_ratio=a.moe_upcycle_noise,
            )
        else:
            transfer_weights(model, init, vocab, device)
    if eff_dtype == "fp8_fp4":
        apply_fp8_fp4(model, use_hw_fp8=has_fp8_hw(device), use_hadamard=a.hadamard)
    elif eff_dtype == "fp8":
        apply_fp8(model, use_hw=has_fp8_hw(device))
    opt = build_optimizer(model, a, device)
    scaler = make_grad_scaler(device, eff_dtype)
    maybe_compile_model(model, a.compile, for_infer=False)

    vs = estimate_vram_stats(model, cfg, a.optim, B, grad_accum, has_ema=(a.ema > 0), device=device)
    print("===== 单卡开训前体检 (--doctor) =====")
    print(f"结构: arch={cfg.get('arch', 'modern')} | 参数 {vs['n_all']:,} | 词表 V={V} | 精度={eff_dtype} | 优化器={a.optim}")
    gpu_info = f" / GPU {vs['gpu_total_gb']:.1f} GiB" if vs["gpu_total_gb"] else ""
    print(f"[1/4 显存拆解] 静态 {vs['static_gb']:.2f} GiB（优化器 {vs['optim_gb']:.2f} GiB）+ "
          f"激活约 {vs['act_gb']:.2f} GiB ≈ {vs['est_total_gb']:.2f} GiB{gpu_info}")
    if cfg.get("n_embd", 0) % 16 != 0:
        print(f"  [警告] n_embd={cfg['n_embd']} 不是 16 的倍数，无法启用 40 系 FP8 _scaled_mm / NVFP4 Tensor Core 路径")

    # 检查 2：初始 Loss ≈ log(V) 不变量 + 单微批过拟合验证
    gen = torch.Generator().manual_seed(a.seed)
    fx_in, fx_tgt, fx_valid = _sample_diag_batch(bin_mode, train_src, n_train_tok, B, T, gen, device, lbl_src=train_lbl_src)
    model.train()
    exp_loss0 = math.log(max(2, V))
    losses, grad_ok, finite_steps = [], True, 0
    for step in range(1, 26):
        if fx_valid <= 0:
            break
        opt.zero_grad(set_to_none=True)
        with autocast_ctx(device, eff_dtype):
            _, loss = model(fx_in, fx_tgt)
        if not torch.isfinite(loss):
            grad_ok = False
            break
        losses.append(float(loss.item()))
        scaler.scale(_diag_total_loss(model, loss, a.mtp_weight)).backward()
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), a.max_norm)
        if torch.isfinite(gn):
            finite_steps += 1
        elif not scaler.is_enabled():
            grad_ok = False
            break
        old_s = scaler.get_scale() if scaler.is_enabled() else 1.0
        scaler.step(opt)
        scaler.update()
        if step == 1 and a.qk_clip > 0 and (not scaler.is_enabled() or scaler.get_scale() >= old_s):
            apply_qk_clip(model, a.qk_clip)
    if losses and finite_steps == 0:
        grad_ok = False

    loss0 = losses[0] if losses else float("nan")
    loss25 = losses[-1] if losses else float("nan")
    init_ok = (init is not None) or (math.isfinite(loss0) and abs(loss0 - exp_loss0) <= 1.5)
    overfit_ok = (fx_valid > 0) and grad_ok and math.isfinite(loss25) and (loss25 < loss0 * 0.80)
    print(f"[2/4 初始不变量] init_loss={loss0:.3f} vs 理论 log(V)={exp_loss0:.3f} -> {'通过' if init_ok else '异常偏离'}")
    print(f"[3/4 小批过拟合] 25 步固定样本: {loss0:.3f} -> {loss25:.3f} | 梯度有限={'是' if grad_ok else '否'} -> "
          f"{'通过' if overfit_ok else '未收敛/异常'}")

    # 检查 4：真实采样耗时拆解（Data Wait vs Compute vs Optimizer）
    data_ms, comp_ms, opt_ms = 0.0, 0.0, 0.0
    n_prof = 10
    if device == "cuda":
        torch.cuda.synchronize()
    t_all0 = time.perf_counter()
    for _ in range(n_prof):
        opt.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            t0 = time.perf_counter()
            x_in, y_tg, n_v = _sample_diag_batch(bin_mode, train_src, n_train_tok, B, T, gen, device, lbl_src=train_lbl_src)
            if device == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            if n_v > 0:
                with autocast_ctx(device, eff_dtype):
                    _, lv = model(x_in, y_tg)
                scaler.scale(_diag_total_loss(model, lv, a.mtp_weight) / grad_accum).backward()
            if device == "cuda":
                torch.cuda.synchronize()
            t2 = time.perf_counter()
            data_ms += (t1 - t0) * 1000.0
            comp_ms += (t2 - t1) * 1000.0
        t3 = time.perf_counter()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), a.max_norm)
        scaler.step(opt)
        scaler.update()
        if device == "cuda":
            torch.cuda.synchronize()
        opt_ms += (time.perf_counter() - t3) * 1000.0
    tot_s = max(1e-6, time.perf_counter() - t_all0)
    tok_s = (n_prof * B * grad_accum * T) / tot_s
    active_p = model.active_params_count() if hasattr(model, "active_params_count") else vs["n_all"]
    tflops = tok_s * estimate_active_flops_per_token(cfg, active_p) / 1e12
    sum_ms = max(1e-6, data_ms + comp_ms + opt_ms)
    data_pct = 100.0 * data_ms / sum_ms
    print(f"[4/4 吞吐剖析] {tot_s * 1000 / n_prof:.1f} ms/step | {tok_s / 1000:.1f}k tok/s | 估算有效算力 {tflops:.2f} TFLOPS")
    print(f"     耗时分布: 数据加载 {data_pct:.1f}% ({data_ms / n_prof:.1f}ms) | "
          f"前向反向 {100.0 * comp_ms / sum_ms:.1f}% ({comp_ms / n_prof:.1f}ms) | "
          f"优化器 {100.0 * opt_ms / sum_ms:.1f}% ({opt_ms / n_prof:.1f}ms)")
    if device == "cuda":
        peak = torch.cuda.max_memory_allocated() / (1024 ** 3)
        print(f"     实测显存峰值: {peak:.2f} GiB")

    print("----- 诊断建议 -----")
    if data_pct > 20.0 and not bin_mode:
        print("- 数据读取占比过高（GPU 可能呈锯齿状空等），强烈建议先用 prepare_data.py 转为 .bin memmap 目录")
    if vs["gpu_total_gb"] and vs["est_total_gb"] > vs["gpu_total_gb"] * 0.9:
        print("- 显存逼近上限，建议减小 --batch 并搭配 --grad_accum 保持等效总 batch，同时开启 --optim muon 减半优化器状态显存")
    if eff_dtype in ("fp8", "fp8_fp4") and cfg.get("n_embd", 384) <= 512:
        print("- 当前为小矩阵规模（n_embd<=512），训练推荐 --dtype bf16 通常比 FP8/NVFP4 QAT 更快；FP8/NVFP4 更适合推理(--quant mix)或更大宽度模型")
    if init_ok and overfit_ok and data_pct <= 20.0:
        print("- 一切健康：初始不变量、反向过拟合链路、数据吞吐均通过检查，可直接 --train 开跑。")


def autotune_single_gpu(a):
    """单卡安全自动调优（InfraRSI/H²O 单卡裁剪版）：锁定等效 batch 与冻结验证集不变量，OOM 自动回退并选最高 tok/s 组合。"""
    device = pick_device(a.device)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    bin_mode, vocab, train_src, val_src, train_lbl_src, val_lbl_src, n_train_tok, cfg, init, moe_upcycle = _load_diag_corpus_and_cfg(a, device)
    T = cfg["block_size"]
    target_eff = max(1, int(a.batch)) * max(1, int(a.grad_accum))

    # 冻结一个小验证微批做研究级不变量门槛（杜绝假提速 / 数值发散）
    gen_fix = torch.Generator().manual_seed(a.seed)
    val_x, val_y, val_v = _sample_diag_batch(bin_mode, val_src, len(val_src), min(8, target_eff), T, gen_fix, device, lbl_src=val_lbl_src)
    tr_x, tr_y, tr_v = _sample_diag_batch(bin_mode, train_src, n_train_tok, min(8, target_eff), T, gen_fix, device, lbl_src=train_lbl_src)

    torch.manual_seed(a.seed)
    base_m = build_model(cfg, vocab).to(device)
    if init is not None:
        if moe_upcycle:
            upcycle_dense_to_minimoe(
                base_m, init, vocab, device,
                down_scale=a.moe_upcycle_scale, q_noise_ratio=a.moe_upcycle_noise,
            )
        else:
            transfer_weights(base_m, init, vocab, device)
    base_m.eval()
    with torch.no_grad(), autocast_ctx(device, resolve_dtype(device, "auto")):
        _, base_loss_t = base_m(val_x, val_y)
    base_loss = float(base_loss_t.item()) if val_v > 0 else float("nan")
    del base_m
    if device == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

    if a.dtype == "auto":
        if device != "cuda":
            dtypes = ["fp32"]
        else:
            dtypes = ["bf16", "fp16", "fp8", "fp8_fp4"] if resolve_dtype(device, "auto") == "bf16" else ["fp16", "fp8", "fp8_fp4"]
    else:
        dtypes = [a.dtype]
    bs_cands = []
    for div in (1, 2, 4):
        b_cand = max(1, target_eff // div)
        ga_cand = max(1, (target_eff + b_cand - 1) // b_cand)
        if (b_cand, ga_cand) not in bs_cands:
            bs_cands.append((b_cand, ga_cand))
    import importlib.util
    has_triton = importlib.util.find_spec("triton") is not None
    comp_cands = [False, True] if (a.compile and has_triton) else [False]

    print(f"===== 单卡自动寻优 (--autotune) =====\n目标等效 batch={target_eff} | 冻结验证基线 loss={base_loss:.4f} | 候选组合 {len(dtypes) * len(bs_cands) * len(comp_cands)} 组")
    results = []
    for dt_cand in dtypes:
        eff_dt = resolve_dtype(device, dt_cand)
        for b_cand, ga_cand in bs_cands:
            for comp_cand in comp_cands:
                tag = f"dtype={dt_cand} batch={b_cand} grad_accum={ga_cand}" + (" compile" if comp_cand else "")
                m = opt = scaler = None
                try:
                    if device == "cuda":
                        torch.cuda.reset_peak_memory_stats()
                    torch.manual_seed(a.seed)
                    m = build_model(cfg, vocab).to(device)
                    if init is not None:
                        if moe_upcycle:
                            upcycle_dense_to_minimoe(
                                m, init, vocab, device,
                                down_scale=a.moe_upcycle_scale, q_noise_ratio=a.moe_upcycle_noise,
                            )
                        else:
                            transfer_weights(m, init, vocab, device)
                    if eff_dt == "fp8_fp4":
                        apply_fp8_fp4(m, use_hw_fp8=has_fp8_hw(device), use_hadamard=a.hadamard)
                    elif eff_dt == "fp8":
                        apply_fp8(m, use_hw=has_fp8_hw(device))
                    opt = build_optimizer(m, a, device)
                    scaler = make_grad_scaler(device, eff_dtype=eff_dt)
                    maybe_compile_model(m, comp_cand, for_infer=False, quiet_disabled=True)

                    # 1. 不变量检查：初始 val loss 与基线偏离 < 0.35
                    if val_v > 0:
                        m.eval()
                        with torch.no_grad(), autocast_ctx(device, eff_dt):
                            _, l_val = m(val_x, val_y)
                        val0 = float(l_val.item())
                        if (not math.isfinite(val0)) or abs(val0 - base_loss) > 0.35:
                            print(f"  [淘汰] {tag} -> 初始验证偏移过大 ({val0:.3f} vs {base_loss:.3f})")
                            continue

                    # 2. 6 步同批微调验证损失下降 + 有限梯度（允许 FP16 GradScaler 正常缩容回退）
                    m.train()
                    overfit_losses = []
                    finite_ok, finite_steps = True, 0
                    for _ in range(6):
                        if tr_v <= 0:
                            break
                        opt.zero_grad(set_to_none=True)
                        with autocast_ctx(device, eff_dt):
                            _, lv = m(tr_x, tr_y)
                        if not torch.isfinite(lv):
                            finite_ok = False
                            break
                        overfit_losses.append(float(lv.item()))
                        scaler.scale(_diag_total_loss(m, lv, a.mtp_weight)).backward()
                        scaler.unscale_(opt)
                        gn = torch.nn.utils.clip_grad_norm_(m.parameters(), a.max_norm)
                        if torch.isfinite(gn):
                            finite_steps += 1
                        elif not scaler.is_enabled():
                            finite_ok = False
                            break
                        scaler.step(opt)
                        scaler.update()
                    if tr_v > 0 and ((not finite_ok) or finite_steps == 0 or overfit_losses[-1] >= overfit_losses[0]):
                        print(f"  [淘汰] {tag} -> 收敛/梯度不变量失败")
                        continue

                    # 3. 2 步热身 + 6 步真实吞吐测速
                    g_run = torch.Generator().manual_seed(a.seed)
                    for step_i in range(8):
                        if step_i == 2:
                            if device == "cuda":
                                torch.cuda.synchronize()
                            t0 = time.perf_counter()
                        opt.zero_grad(set_to_none=True)
                        for _ in range(ga_cand):
                            x_in, y_tg, n_v = _sample_diag_batch(bin_mode, train_src, n_train_tok, b_cand, T, g_run, device, lbl_src=train_lbl_src)
                            if n_v > 0:
                                with autocast_ctx(device, eff_dt):
                                    _, lv = m(x_in, y_tg)
                                scaler.scale(_diag_total_loss(m, lv, a.mtp_weight) / ga_cand).backward()
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(m.parameters(), a.max_norm)
                        scaler.step(opt)
                        scaler.update()
                    if device == "cuda":
                        torch.cuda.synchronize()
                    elapsed = max(1e-6, time.perf_counter() - t0)
                    tok_s = (6 * b_cand * ga_cand * T) / elapsed
                    peak_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if device == "cuda" else 0.0
                    drop_v = (overfit_losses[0] - overfit_losses[-1]) if len(overfit_losses) >= 2 else 0.0
                    results.append((tok_s, peak_gb, dt_cand, b_cand, ga_cand, comp_cand, drop_v))
                    print(f"  [通过] {tag} -> {tok_s / 1000:.1f}k tok/s | 峰值 {peak_gb:.2f} GiB | 6步降损 {drop_v:.3f}")
                except RuntimeError as err:
                    if "out of memory" in str(err).lower():
                        print(f"  [OOM 跳过] {tag}")
                    else:
                        print(f"  [异常跳过] {tag}: {err}")
                finally:
                    del m, opt, scaler
                    if device == "cuda":
                        torch.cuda.empty_cache()
                    gc.collect()

    if not results:
        print("没有通过测试的可用配置，请尝试更小的 --batch 或更轻量的模型尺寸。")
        return
    results.sort(key=lambda x: x[0], reverse=True)
    best = results[0]
    comp_flag = "" if best[5] else " --no_compile"
    extra_flags = ""
    if a.init_from:
        extra_flags += f" --init_from {a.init_from}"
    if cfg.get("n_kv_head", 0) and cfg["n_kv_head"] != resolve_n_kv_head(cfg["n_head"], 0):
        extra_flags += f" --n_kv_head {cfg['n_kv_head']}"
    if cfg.get("n_experts", 1) > 1:
        extra_flags += f" --n_experts {cfg['n_experts']} --top_k_experts {cfg.get('top_k_experts', 2)} --shared_experts {cfg.get('shared_experts', 1)}"
        if cfg.get("moe_dim", 0) > 0:
            extra_flags += f" --moe_dim {cfg['moe_dim']}"
        if cfg.get("moe_every", 1) != 1:
            extra_flags += f" --moe_every {cfg['moe_every']}"
    if cfg.get("ffn_share_group", 1) != 1:
        extra_flags += f" --ffn_share_group {cfg['ffn_share_group']}"
    if float(cfg.get("ffn_mult", 0.0)) > 0:
        extra_flags += f" --ffn_mult {cfg['ffn_mult']}"
    if cfg.get("hybrid_ratio", 0) > 0:
        extra_flags += f" --hybrid_ratio {cfg['hybrid_ratio']}"
        if cfg.get("delta_chunk", 32) != 32:
            extra_flags += f" --delta_chunk {cfg['delta_chunk']}"
    if int(cfg.get("window_size", 128)) != 128 or int(cfg.get("global_every", 8)) != 8:
        extra_flags += f" --window_size {cfg.get('window_size', 128)} --global_every {cfg.get('global_every', 8)}"
    if cfg.get("ffn", "swiglu") != "swiglu":
        extra_flags += f" --ffn {cfg['ffn']}"
    if float(cfg.get("softcap", 30.0)) != 30.0:
        extra_flags += f" --softcap {cfg['softcap']}"
    if float(cfg.get("zloss", 1e-4)) != 1e-4:
        extra_flags += f" --zloss {cfg['zloss']}"
    if abs(float(cfg.get("rope_scale", DEFAULT_ROPE_SCALE)) - DEFAULT_ROPE_SCALE) > 1e-9:
        extra_flags += f" --rope_scale {cfg['rope_scale']}"
    if not cfg.get("modern_vres", True):
        extra_flags += " --no_modern_vres"
    if not cfg.get("qk_norm", True):
        extra_flags += " --no_qk_norm"
    if not cfg.get("gated", True):
        extra_flags += " --no_gated"
    if not cfg.get("peri_norm", True):
        extra_flags += " --no_peri_norm"
    if int(cfg.get("mtp", 2)) != 2:
        extra_flags += f" --mtp {cfg['mtp']}"
    if float(a.qk_clip) != 1.0:
        extra_flags += f" --qk_clip {a.qk_clip}"
    dt_cli = "auto" if best[2] == "fp32" else best[2]
    prog_name = os.path.basename(sys.argv[0]) or "mini_llm_2.1.py"
    print("\n===== 调优冠军配置 =====")
    print(f"最佳吞吐: {best[0] / 1000:.1f}k tok/s | 峰值显存 {best[1]:.2f} GiB")
    print("推荐直接复制运行：")
    print(f"  python {prog_name} {a.data} --train --arch {cfg.get('arch', a.arch)} --n_layer {cfg['n_layer']} "
          f"--n_head {cfg['n_head']} --n_embd {cfg['n_embd']} --block_size {T} --batch {best[3]} "
          f"--grad_accum {best[4]} --dtype {dt_cli} --optim {a.optim}{extra_flags}{comp_flag} --ckpt {a.ckpt}")


@torch.no_grad()
def _batch_sample_rollouts(model, prompt_ids, G, max_new, T, temperature, top_k, min_p, g, device, eff_dtype, fp8_kv=True):
    """单卡批量并行采样 G 条完整序列（利用 KV Cache + FP8 KV），供 GRPO 组相对优势评估。"""
    was_train = model.training
    model.eval()
    p_len = min(len(prompt_ids), max(1, T // 2))
    p_ids = prompt_ids[-p_len:]
    gen_lim = max(1, min(max_new, T - p_len))
    cur = torch.tensor([p_ids] * G, dtype=torch.long, device=device)
    cache = None
    chunks = [cur]
    use_cache = hasattr(model, "forward_cached")
    for _ in range(gen_lim):
        if use_cache:
            with autocast_ctx(device, eff_dtype):
                logits, cache = model.forward_cached(cur if cache is None else cur[:, -1:], cache=cache, fp8_kv=fp8_kv)
        else:
            full = torch.cat(chunks, dim=1)[:, -T:]
            with autocast_ctx(device, eff_dtype):
                logits, _ = model(full)
        raw_lg = logits[:, -1].float()
        lg = raw_lg / max(temperature, 1e-5)
        mp = max(0.0, min(1.0, float(min_p)))
        if mp > 0:
            pr = F.softmax(lg, dim=-1)
            lg[pr < mp * pr.amax(dim=-1, keepdim=True)] = -float("inf")
        if top_k and 0 < top_k < lg.size(-1):
            v, _ = torch.topk(lg, top_k, dim=-1)
            lg = lg.masked_fill(lg < v[:, -1:], -float("inf"))
        bad_rows = ~torch.isfinite(lg).any(dim=-1)
        if bad_rows.any():
            lg[bad_rows] = raw_lg[bad_rows].nan_to_num(nan=0.0, posinf=30.0, neginf=-30.0)
        probs = F.softmax(lg, dim=-1).cpu()
        nxt = torch.multinomial(probs, 1, generator=g).to(device)
        chunks.append(nxt)
        cur = nxt
    if was_train:
        model.train()
    full_seqs = torch.cat(chunks, dim=1)
    return full_seqs, p_len


def _collect_rl_prompts(a, vocab, stoi, unk_id, g):
    prompts = []
    if a.rl_prompts and os.path.isfile(a.rl_prompts):
        with open(a.rl_prompts, encoding="utf-8-sig") as f:
            for ln in f:
                s = ln.strip()
                if s:
                    prompts.append([stoi.get(c, unk_id) for c in s[:48]])
    if not prompts and a.replay and os.path.isdir(a.replay):
        meta, rep_mm, _ = load_bin_dataset(a.replay)
        rep_vocab = list(meta["vocab"])
        if len(rep_mm) > 24:
            for _ in range(64):
                off = int(torch.randint(0, len(rep_mm) - 20, (1,), generator=g).item())
                seg_txt = "".join(rep_vocab[int(t)] for t in rep_mm[off:off + 20] if int(t) < len(rep_vocab))
                seg_txt = seg_txt.strip()
                if len(seg_txt) >= 6:
                    prompts.append([stoi.get(c, unk_id) for c in seg_txt[:16]])
    if not prompts and a.replay and os.path.isfile(a.replay):
        txt = read_text(a.replay)
        for seg in re.split(r"\n\s*\n", txt.replace("\r\n", "\n"))[:200]:
            s = seg.strip()
            if len(s) >= 6:
                prompts.append([stoi.get(c, unk_id) for c in s[:16]])
    if not prompts:
        cands = [i for i, c in enumerate(vocab) if not c.isspace()] or list(range(len(vocab)))
        for _ in range(32):
            pick = torch.randint(0, len(cands), (4,), generator=g).tolist()
            prompts.append([cands[j] for j in pick])
    return prompts


def selfplay_grpo(a):
    """单卡 GRPO 规则自博弈微调：无 Critic 模型，组内批量采样 G 条并按启发式质量+可选正则规则打分（非事实真伪判定），带 KL 约束原地更新主干。"""
    device = pick_device(a.device)
    ckpt_path = a.selfplay
    ck, teacher = load_for_use(ckpt_path, device)
    cfg = dict(ck["config"])
    _warn_ignored_struct_args(a, cfg, source_label="检查点")
    vocab = list(ck["vocab"])
    stoi = {c: i for i, c in enumerate(vocab)}
    unk = ck.get("unk") or ("□" if "□" in stoi else None)
    unk_id = stoi.get(unk, 0) if unk is not None else 0

    student = build_model(cfg, vocab).to(device)
    student.load_state_dict(ck["model"])
    eff_dtype = resolve_dtype(device, a.dtype)
    if eff_dtype == "fp8_fp4":
        hw = has_fp8_hw(device)
        apply_fp8_fp4(student, use_hw_fp8=hw, use_hadamard=a.hadamard)
        apply_fp8_fp4(teacher, use_hw_fp8=hw, use_hadamard=a.hadamard)
    elif eff_dtype == "fp8":
        hw = has_fp8_hw(device)
        apply_fp8(student, use_hw=hw)
        apply_fp8(teacher, use_hw=hw)
    for prm in teacher.parameters():
        prm.requires_grad_(False)
    teacher.eval()
    student.train()

    opt = torch.optim.AdamW(student.parameters(), lr=a.rl_lr, betas=(0.9, 0.95), weight_decay=0.0)
    scaler = make_grad_scaler(device, eff_dtype)
    g = torch.Generator().manual_seed(a.seed)
    T = cfg["block_size"]
    G = max(2, int(a.rl_group))
    max_new = max(16, min(a.max_new, T - 4))
    prompts = _collect_rl_prompts(a, vocab, stoi, unk_id, g)
    use_fp8_kv = bool(a.fp8_kv or eff_dtype == "fp8_fp4")

    print(f"===== 单卡 GRPO 验真自博弈 (--selfplay) =====\n基座: {ckpt_path} | 组大小 G={G} | 步数={a.rl_steps} | "
          f"生成={max_new} | KL={a.kl} | 规则正则={a.rl_pattern or '防复读/防乱码综合分'}")
    t0 = time.time()
    rew_hist = []
    for step in range(1, a.rl_steps + 1):
        p_idx = int(torch.randint(0, len(prompts), (1,), generator=g).item())
        full_seqs, p_len = _batch_sample_rollouts(
            student, prompts[p_idx], G, max_new, T, max(0.7, a.temperature),
            a.top_k, a.min_p, g, device, eff_dtype, fp8_kv=use_fp8_kv,
        )
        rewards = []
        for i_g in range(G):
            gen_txt = "".join(vocab[int(t)] for t in full_seqs[i_g, p_len:].tolist())
            rw, _, _ = verify_rollout_text(gen_txt, unk=unk, pattern=a.rl_pattern or None, min_chars=max(12, max_new // 4))
            rewards.append(rw)
        rw_t = torch.tensor(rewards, dtype=torch.float32, device=device)
        rew_hist.append(float(rw_t.mean().item()))
        std_r = rw_t.std(unbiased=False)
        if float(std_r.item()) < 1e-5:
            if step % max(1, a.rl_steps // 5) == 0 or step == a.rl_steps:
                print(f"grpo {step}/{a.rl_steps} | avg_reward {rw_t.mean().item():.3f} | 组内方差为 0 跳过更新")
            continue

        adv = ((rw_t - rw_t.mean()) / (std_r + 1e-6)).clamp(-3.0, 3.0)
        inp = full_seqs[:, :-1]
        tgt = full_seqs[:, 1:]
        mask = torch.zeros_like(tgt, dtype=torch.float32)
        mask[:, max(0, p_len - 1):] = 1.0
        tok_cnt = mask.sum(dim=1).clamp(min=1.0)

        with autocast_ctx(device, eff_dtype):
            lg_s, _ = student(inp)
            with torch.no_grad():
                lg_t, _ = teacher(inp)
        logp_s_all = F.log_softmax(lg_s.float(), dim=-1)
        logp_t_all = F.log_softmax(lg_t.float(), dim=-1)
        logp_s = logp_s_all.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        logp_t = logp_t_all.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        kl_tok = (torch.exp((logp_t - logp_s).clamp(-10.0, 10.0)) - (logp_t - logp_s) - 1.0).clamp(0.0, 20.0)
        seq_logp = (logp_s * mask).sum(dim=1) / tok_cnt
        kl_mean = (kl_tok * mask).sum() / mask.sum().clamp(min=1.0)
        loss = -(adv * seq_logp).mean() + a.kl * kl_mean

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        old_s = scaler.get_scale() if scaler.is_enabled() else 1.0
        scaler.step(opt)
        scaler.update()
        if not scaler.is_enabled() or scaler.get_scale() >= old_s:
            if a.qk_clip > 0:
                apply_qk_clip(student, a.qk_clip)
            if hasattr(student, "update_moe_biases"):
                student.update_moe_biases(lr_bias=a.moe_bias_lr)

        if step % max(1, a.rl_steps // 5) == 0 or step == a.rl_steps:
            print(f"grpo {step}/{a.rl_steps} | avg_reward {rw_t.mean().item():.3f} | "
                  f"max_reward {rw_t.max().item():.3f} | KL {kl_mean.item():.4f} | loss {loss.item():.4f}")

    out = a.out or next_version_path(ckpt_path)
    student.eval()
    save_ckpt(out, student, cfg, vocab, ck.get("step", 0), best_val=ck.get("best_val"), unk=ck.get("unk"))
    avg_first = sum(rew_hist[:max(1, len(rew_hist) // 3)]) / max(1, len(rew_hist) // 3)
    avg_last = sum(rew_hist[-max(1, len(rew_hist) // 3):]) / max(1, len(rew_hist) // 3)
    print(f"自博弈结束 ({time.time() - t0:.1f}s) | 平均奖励趋势: {avg_first:.3f} -> {avg_last:.3f} | 新版本：{out}")
    return out


# ============================== 入口 ==============================
def main():
    p = argparse.ArgumentParser(description="mini_llm PyTorch/GPU版")
    p.add_argument("data", nargs="?", help="训练文本（UTF-8），或 prepare_data.py 生成的目录")
    p.add_argument("--train", action="store_true", help="启动训练模式")
    p.add_argument("--doctor", action="store_true", help="开训前单卡体检：显存拆解 / 初始loss≈log(V) / 25步过拟合 / 数据耗时剖析")
    p.add_argument("--autotune", action="store_true", help="单卡安全自动寻优：冻结验证集不变量 + OOM回退，搜索最佳 batch/grad_accum/精度")
    p.add_argument("--selfplay", metavar="CKPT", help="单卡 GRPO 启发式规则评分自博弈微调（无 Critic/LoRA，按防复读/格式正则打分，非事实验真），输出新版本检查点")
    p.add_argument("--generate", metavar="CKPT", help="用检查点高速生成文本（KV Cache + FP8/FP16/量化）")
    p.add_argument("--chat", metavar="CKPT", help="多轮对话学习：/keep /teach /correct /sleep")
    p.add_argument("--sleep", metavar="CKPT", help="直接把记忆文件学进模型，存成新版本")

    p.add_argument("--rl_steps", type=int, default=50, help="GRPO 自博弈更新步数（默认 %(default)s）")
    p.add_argument("--rl_group", type=int, default=4, help="GRPO 每条提示并行的采样组大小 G（默认 %(default)s）")
    p.add_argument("--rl_lr", type=float, default=5e-5, help="GRPO 学习率（默认 %(default)s）")
    p.add_argument("--rl_prompts", default="", help="GRPO 提示词文件（每行一条），留空则从回放语料或词表自动构造")
    p.add_argument("--rl_pattern", default="", help="GRPO 附加正则格式规则（如要求包含特定句式/标点）")

    p.add_argument("--memory", default="memory.txt", help="记忆文件，段落之间空一行（默认 %(default)s）")
    p.add_argument("--replay", default=os.path.join("data", "corpus"), help="复习用的旧数据目录或 .txt 文件（默认 %(default)s）")
    p.add_argument("--replay_ratio", type=int, default=4, help="每个记忆窗口配几个旧故事窗口（默认 %(default)s）")
    p.add_argument("--sleep_steps", type=int, default=50, help="睡眠巩固步数（默认 %(default)s）")
    p.add_argument("--sleep_lr", type=float, default=1e-4, help="睡眠巩固学习率（默认 %(default)s）")
    p.add_argument("--sleep_batch", type=int, default=20, help="睡眠巩固 batch（默认 %(default)s）")
    p.add_argument("--kl", type=float, default=1.0, help="KL 约束系数，已按序列长度归一化（默认 %(default)s）")
    p.add_argument("--archive_memory", action="store_true", help="学完后把记忆挪到 *_learned.txt 并清空")
    p.add_argument("--dream", action="store_true", default=True, help="睡前做梦整理：去重消歧 + 按加权惊奇度排序 + 启发式质量过滤梦境回放（默认开启）")
    p.add_argument("--no_dream", dest="dream", action="store_false", help="关掉睡前做梦整理")
    p.add_argument("--dream_samples", type=int, default=16, help="做梦回放：老师模型自生成伪经验条数（默认 %(default)s）")
    p.add_argument("--dream_mix", type=float, default=0.5, help="有旧语料时额外混入自生成梦境回放的概率（0~1，默认 %(default)s）")
    p.add_argument("--out", help="--sleep / --selfplay 的输出路径，默认自动命名为 xxx_learnN.pt")
    p.add_argument("--ttt_steps", type=int, default=10, help="对话 /teach /correct 时立即执行的 In-Place TTT 步数（默认 %(default)s，0 关掉）")
    p.add_argument("--ttt_lr", type=float, default=5e-5, help="In-Place TTT 学习率（默认 %(default)s）")
    p.add_argument("--grow_vocab_in_chat", action="store_true", default=True, help="对话遇到新字时在线扩词表（默认开启）")
    p.add_argument("--no_grow_vocab_in_chat", dest="grow_vocab_in_chat", action="store_false", help="关掉对话在线扩词表")

    p.add_argument("--ckpt", default="ckpt/torch_model.pt", help="检查点保存路径（默认 %(default)s）")
    p.add_argument("--resume", action="store_true", help="从 <ckpt>.last 续训")
    p.add_argument("--init_from", metavar="CKPT", help="从旧模型权重开始微调新数据")
    p.add_argument("--overwrite", action="store_true", help="允许覆盖已存在的检查点")

    p.add_argument("--arch", default="modern", choices=["modern", "super", "llama"],
                   help="modern（默认：GQA+QK-Norm+Gated+Peri-Norm+DeltaNet）、super（全拼装）、llama")
    p.add_argument("--n_layer", type=int, default=10, help="Transformer 层数（默认 %(default)s）")
    p.add_argument("--n_head", type=int, default=6, help="Query 注意力头数（默认 %(default)s）")
    p.add_argument("--n_kv_head", type=int, default=0, help="GQA 的 KV 头数（默认 %(default)s，0 表示自动按 1/3 或 1/2 分配）")
    p.add_argument("--n_embd", type=int, default=384, help="隐藏维宽度（默认 %(default)s）")
    p.add_argument("--block_size", type=int, default=256, help="上下文窗口长度（默认 %(default)s）")
    p.add_argument("--dropout", type=float, default=0.0, help="Dropout 概率（默认 %(default)s）")
    p.add_argument("--mtp", type=int, default=2, help="多 token 预测：额外预测后面几个字（默认 %(default)s，0 关掉；训练+自投机解码共用）")
    p.add_argument("--mtp_weight", type=float, default=0.3, help="MTP 辅助损失权重（默认 %(default)s）")
    p.add_argument("--loops", type=int, default=1, help="循环深度，用于 --arch super / llama（默认 %(default)s）")

    g_m = p.add_argument_group("2026 旗舰架构 & 超级拼装开关（modern 与 super 通用）")
    g_m.add_argument("--no_qk_norm", action="store_true", help="关掉 QK-Norm")
    g_m.add_argument("--no_gated", action="store_true", help="关掉 Qwen3 Gated Attention")
    g_m.add_argument("--no_peri_norm", action="store_true", help="关掉 Gemma-3 Peri-Norm（modern 默认开启）")
    g_m.add_argument("--modern_vres", action="store_true", default=True, help="modern 开启 Value Residual（首层 V 残差直连，默认开启）")
    g_m.add_argument("--no_modern_vres", dest="modern_vres", action="store_false", help="关掉 modern Value Residual")
    g_m.add_argument("--rope_scale", type=float, default=None,
                     help="NTK-RoPE 扩窗倍率（默认：新训练用 2.0 全开；生成/对话沿用检查点训练时的倍率；1.0 关掉）")
    g_m.add_argument("--hybrid_ratio", type=int, default=0,
                     help="modern：分块并行 Gated DeltaNet-2 混装比（默认 %(default)s = 全 attention；3 即 3:1 启用 DeltaNet。"
                          "短上下文下 DeltaNet 比 SDPA 更慢且拿不到长文收益，故默认关）")
    g_m.add_argument("--delta_chunk", type=int, default=32, help="Gated DeltaNet 分块大小（默认 %(default)s）")
    g_m.add_argument("--window_size", type=int, default=128, help="modern：局部滑窗大小（默认 %(default)s，0 为全全局）")
    g_m.add_argument("--global_every", type=int, default=8, help="modern：每隔几层放一个全局注意力层（默认 %(default)s：10 层里 2 层全局、其余走 128 滑窗）")
    g_m.add_argument("--n_experts", type=int, default=1,
                     help="modern MiniMoE：路由专家总数（默认 %(default)s 关掉，同尺寸下 val loss 劣于稠密且更慢；开启推荐 8）")
    g_m.add_argument("--top_k_experts", type=int, default=2,
                     help="modern MiniMoE：每个字激活几个路由专家（默认 %(default)s；仅 --n_experts > 1 时生效）")
    g_m.add_argument("--shared_experts", type=int, default=1,
                     help="modern MiniMoE：常驻共享专家数（默认 %(default)s，0 关掉；仅 --n_experts > 1 时生效）")
    g_m.add_argument("--moe_dim", type=int, default=0,
                     help="modern MiniMoE：单专家隐藏维（默认 %(default)s，0 表示自动按激活量等比缩小；仅 --n_experts > 1 时生效）")
    g_m.add_argument("--moe_every", type=int, default=1,
                     help="modern MiniMoE：每隔几层放一个 MoE 层（默认 %(default)s，1 为每层、2 为稠密/MoE 交替；仅 --n_experts > 1 时生效）")
    g_m.add_argument("--ffn_share_group", type=int, default=1,
                     help="modern 密集 FFN 跨层共享：每 N 层共享同一组 FFN 权重（默认 %(default)s=不共享；MoE 层不受影响，始终独立）")
    g_m.add_argument("--moe_upcycle_scale", type=float, default=0.05,
                     help="dense→MoE 热启动：路由专家 down_proj 继承段的缩放系数（默认 %(default)s；仅 --init_from 检查点为稠密、"
                          "本次显式指定 --n_experts > 1 时生效）")
    g_m.add_argument("--moe_upcycle_noise", type=float, default=0.10,
                     help="dense→MoE 热启动：路由专家继承段叠加的噪声比例（相对旧 w_up 的 std，默认 %(default)s）")
    g_m.add_argument("--moe_bias_lr", type=float, default=1e-3,
                     help="MiniMoE Aux-Loss-Free 负载偏置更新步长（默认 %(default)s；仅 --n_experts > 1 时生效）")
    g_m.add_argument("--ffn", default="swiglu", choices=["swiglu", "relu2"], help="FFN 激活类型（默认 %(default)s）")
    g_m.add_argument("--ffn_mult", type=float, default=0.0,
                     help="modern 密集 FFN 单变量加容量实验：显式指定隐藏维倍率 i/d（默认 %(default)s=按原 8/3 自动公式，"
                          "数值与现有默认配置完全一致；仅影响 --ffn_share_group 下各组的独立 FFN 与非 MoE 层，"
                          "不影响 MoE 专家宽度，那个走 --moe_dim）。配套会按实际 i/d 收缩 w_down 初始化方差（resid_init_scale），"
                          "避免加宽 FFN 的实验混入初始化方差漂移这个混杂变量")
    g_m.add_argument("--softcap", type=float, default=30.0, help="logit soft-cap，0 关掉（默认 %(default)s）")
    g_m.add_argument("--zloss", type=float, default=1e-4, help="z-loss 系数，0 关掉（默认 %(default)s）")

    g_s = p.add_argument_group("super 专属拼装零件（--arch super）")
    g_s.add_argument("--no_vres", action="store_true", help="关掉 Value Residual")
    g_s.add_argument("--canon", type=int, default=4, help="Canon 因果短卷积宽度，1 关掉（默认 %(default)s）")
    g_s.add_argument("--engram", type=int, default=0, help="N-gram 哈希表行数，0 关掉（默认 %(default)s）")
    g_s.add_argument("--engram_dim", type=int, default=64, help="Engram 向量维度（默认 %(default)s）")
    g_s.add_argument("--hc_n", type=int, default=1, help="mHC 残差流条数，1 关掉（默认 %(default)s）")
    g_s.add_argument("--hc_iters", type=int, default=10, help="mHC Sinkhorn 迭代次数（默认 %(default)s）")
    g_s.add_argument("--prelude", type=int, default=0, help="Huginn 前导层数（默认 %(default)s）")
    g_s.add_argument("--coda", type=int, default=0, help="Huginn 收尾层数（默认 %(default)s）")

    p.add_argument("--batch", type=int, default=32, help="每步批大小（默认 %(default)s）")
    p.add_argument("--grad_accum", type=int, default=1, help="梯度累积微步数（默认 %(default)s，小显存 40 系卡跑大有效 batch）")
    p.add_argument("--steps", type=int, default=1000, help="本次训练步数（默认 %(default)s）")
    p.add_argument("--total_steps", "--total-steps", dest="total_steps", type=int, default=0, help="学习率调度总步数，0 表示用 start+steps（默认 %(default)s）")
    p.add_argument("--lr", type=float, default=1.2e-3, help="学习率（默认 %(default)s；batch 32 时建议 1.7e-3（√2 缩放））")
    p.add_argument("--warmup", type=int, default=-1, help="预热步数，-1 为自动（默认 %(default)s）")
    p.add_argument("--min_lr_ratio", type=float, default=0.1, help="末期最小学习率比例（默认 %(default)s）")
    p.add_argument("--weight_decay", type=float, default=0.1, help="权重衰减（默认 %(default)s）")
    p.add_argument("--beta1", type=float, default=0.9, help="AdamW beta1（默认 %(default)s）")
    p.add_argument("--beta2", type=float, default=0.95, help="AdamW beta2（默认 %(default)s）")
    p.add_argument("--max_norm", type=float, default=1.0, help="梯度裁剪范数上限（默认 %(default)s）")
    p.add_argument("--qk_clip", type=float, default=1.0, help="Kimi K2 风格 QK-Clip 行 RMS 上限（默认 %(default)s，0 关掉）")
    p.add_argument("--optim", default="muon", choices=["adamw", "muon"], help="优化器（默认 %(default)s）")
    p.add_argument("--muon_lr_mult", type=float, default=1.0, help="Muon 学习率倍率（默认 %(default)s）")
    p.add_argument("--muon_momentum", type=float, default=0.95, help="Muon 动量系数（默认 %(default)s）")
    p.add_argument("--muon_ns_steps", type=int, default=5, help="Muon Newton-Schulz 迭代步数（默认 %(default)s）")
    p.add_argument("--muon_polar", type=int, default=1, help="Polar Express 多项式系数（默认 %(default)s，0 用经典 NS5）")
    p.add_argument("--moe_optim", choices=["muon", "adamw"], default="muon",
                   help="MoE 专家矩阵走哪个优化器（默认 %(default)s；adamw 把专家踢出 Newton–Schulz，"
                        "通常更省时，专家每步只有部分行拿到梯度，Muon 收益本来就不确定；仅 --n_experts > 1 时生效）")
    p.add_argument("--normuon", action="store_true", default=True, help="NorMuon 行级二阶矩归一（默认开启）")
    p.add_argument("--no_normuon", dest="normuon", action="store_false", help="关掉 NorMuon")
    p.add_argument("--cautious", action="store_true", default=True, help="Cautious 优化：只更新与梯度同向的分量（默认开启）")
    p.add_argument("--no_cautious", dest="cautious", action="store_false", help="关掉 Cautious")
    p.add_argument("--sched", default="wsd", choices=["cosine", "wsd"], help="学习率调度（默认 %(default)s）")
    p.add_argument("--decay_frac", type=float, default=0.2, help="WSD 衰减阶段占比（默认 %(default)s）")
    p.add_argument("--wsd_decay", default="sqrt", choices=["sqrt", "linear"], help="WSD 衰减曲线（默认 %(default)s）")
    p.add_argument("--ema", type=float, default=0.999, help="权重滑动平均 decay（默认 %(default)s，0 关掉）")
    p.add_argument("--eval_every", type=int, default=500, help="每隔多少步验证一次（默认 %(default)s）")
    p.add_argument("--eval_batches", type=int, default=210, help="验证窗口批次数（默认 %(default)s）")
    p.add_argument("--eval_bs", type=int, default=128, help="验证批大小（默认 %(default)s）")
    p.add_argument("--save_every", type=int, default=1000, help="每隔多少步保存续训检查点（默认 %(default)s）")
    p.add_argument("--seed", type=int, default=1337, help="随机种子（默认 %(default)s）")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="运行设备（默认 %(default)s）")
    p.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp8_fp4", "fp8", "fp16"],
                   help="计算精度：默认 %(default)s（支持BF16的40系优先bf16）/ bf16 / fp8_fp4（FP8 Attention + NVFP4+Had16 FFN/专家 QAT）/ fp8 / fp16")
    p.add_argument("--quant", default="mix", choices=["none", "mix", "fp8", "nvfp4", "int8", "int4"],
                   help="推理权重压缩（默认 %(default)s：FP8 Attention + 打包 NVFP4 FFN/专家）/ nvfp4 / fp8 / int8 / int4 / none 关掉")
    p.add_argument("--hadamard", action="store_true", default=True, help="为 NVFP4 启用 Hadamard-16 正交平滑（默认开启）")
    p.add_argument("--no_hadamard", dest="hadamard", action="store_false", help="关掉 NVFP4 Hadamard-16 平滑")
    p.add_argument("--fp8_kv", action="store_true", default=True, help="推理开启 FP8 E4M3 KV Cache（默认开启）")
    p.add_argument("--no_fp8_kv", dest="fp8_kv", action="store_false", help="关掉 FP8 KV Cache")
    p.add_argument("--spec_decode", action="store_true", default=True, help="推理用 MTP 头做无损自投机解码（默认开启，需 --mtp > 0 训练）")
    p.add_argument("--no_spec_decode", dest="spec_decode", action="store_false", help="关掉 MTP 自投机解码")
    p.add_argument("--compile", action="store_true", default=True, help="torch.compile 图编译（默认开启，无 Triton 时自动回退 eager）")
    p.add_argument("--no_compile", dest="compile", action="store_false", help="关掉 torch.compile")
    p.add_argument("--profile", action="store_true", default=True, help="显存峰值/耗时剖析（默认开启）")
    p.add_argument("--no_profile", dest="profile", action="store_false", help="关掉剖析输出")
    p.add_argument("--prompt", default="", help="生成起始提示词（默认空）")
    p.add_argument("--max_new", type=int, default=120, help="最多生成字符数（默认 %(default)s）")
    p.add_argument("--stop_at_blank", action="store_true", default=True, help="生成到连续空行时自然结束（默认开启）")
    p.add_argument("--no_stop_at_blank", dest="stop_at_blank", action="store_false", help="关掉空行自然结束")
    p.add_argument("--temperature", type=float, default=0.8, help="采样温度（默认 %(default)s）")
    p.add_argument("--top_k", type=int, default=100, help="Top-K 截断，0 关掉（默认 %(default)s）")
    p.add_argument("--min_p", type=float, default=0.05, help="min-p 采样阈值（默认 %(default)s，0 关掉）")
    p.add_argument("--rep_penalty", type=float, default=1.0, help="重复惩罚，1.0 关掉（默认 %(default)s）")
    p.add_argument("--rep_window", type=int, default=64, help="重复惩罚窗口大小（默认 %(default)s）")
    p.add_argument("--gen_loops", type=int, default=0, help="推理循环深度覆盖，0 用训练值（默认 %(default)s）")
    a = p.parse_args()
    a._explicit_flags = _collect_explicit_flags(sys.argv[1:])

    modes = [nm for flg, nm in [
        (a.train, "--train"), (a.doctor, "--doctor"), (a.autotune, "--autotune"),
        (bool(a.selfplay), "--selfplay"), (bool(a.generate), "--generate"),
        (bool(a.chat), "--chat"), (bool(a.sleep), "--sleep"),
    ] if flg]
    if len(modes) > 1:
        die(f"以下运行模式互斥，每次只能选一个：{' / '.join(modes)}")
    if a.eval_batches <= 0 or a.eval_bs <= 0:
        die("--eval_batches / --eval_bs 必须大于 0")
    if a.batch <= 0 or a.block_size <= 0 or a.n_layer <= 0 or a.n_head <= 0 or a.n_embd <= 0:
        die("--batch / --block_size / --n_layer / --n_head / --n_embd 必须大于 0")
    if a.delta_chunk < 1:
        die("--delta_chunk 必须 >= 1")
    if not (0.0 <= a.min_p <= 1.0):
        die("--min_p 必须在 [0, 1] 范围内")
    if a.rep_window < 0 or a.window_size < 0 or a.top_k < 0 or a.temperature < 0:
        die("--rep_window / --window_size / --top_k / --temperature 不能为负数")
    if a.global_every < 1 or a.max_new <= 0:
        die("--global_every 与 --max_new 必须大于 0")
    if a.n_experts < 1 or a.top_k_experts < 1 or a.shared_experts < 0 or a.moe_every < 1:
        die("MoE 参数无效：--n_experts/--top_k_experts/--moe_every 需 >= 1，--shared_experts 需 >= 0")
    if a.ffn_share_group < 1:
        die("--ffn_share_group 需 >= 1")
    if a.ffn_mult < 0:
        die("--ffn_mult 需 >= 0（0 表示用原自动公式）")

    if a.chat:
        chat(a)
    elif a.sleep:
        sleep_train(a, a.sleep, pick_device(a.device))
    elif a.selfplay:
        selfplay_grpo(a)
    elif a.doctor:
        doctor_check(a)
    elif a.autotune:
        autotune_single_gpu(a)
    elif a.generate:
        generate(a)
    elif a.train:
        if not a.data:
            die("训练需要文本文件路径")
        if a.eval_every <= 0 or a.save_every <= 0 or a.steps <= 0 or a.grad_accum <= 0:
            die("--steps / --eval_every / --save_every / --grad_accum 必须大于 0")
        train(a)
    else:
        p.print_help()


if __name__ == "__main__":
    main()
