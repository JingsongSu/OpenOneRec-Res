#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OpenOneRec-Res branch-conditioned interleaved latent residual SID evaluation
with GitHub-style (OpenOneRec-Res vllm085_plugin) CONSTRAINED DECODING — HF path.

Drop-in replacement for eval_beauty_trie_local.py. Same data loading /
validation / prompt construction / metrics; only the constrained-decoding
kernel differs:

  OLD (dense, DECODE_MODE=dense):
      python dict trie -> dense bool mask -> masked_fill -> log_softmax
      (SUBSET RENORMALIZATION) -> flat topk over beam*256
  NEW (csr, DECODE_MODE=csr, default — matches OpenOneRec-Res
       pretrain/vllm085_plugin constrained_model.py semantics):
      legal SIDs packed into sorted int64 prefix keys (k1..k4) ->
      CSR (parents, row pointers, child ids) on GPU ->
      log_softmax over the FULL 256-code layer FIRST (normalize-before-mask,
      true conditional probabilities) -> searchsorted legal children per
      parent beam -> gather -> per-parent topk(cap=beam) -> merge ->
      global topk.

Measured on b24 Toys-cfw2.75-1.7B (single L20, beam20, 19,412 rows):
  csr   = 181 rows/s/GPU  vs dense = 100 rows/s/GPU  (1.81x faster)
  csr   N@10 5.30 vs dense 4.90 (+8.2% rel; dense's subset renorm is a
          biased approximation of the beam score)

DECODE_MODE=csr_renorm reproduces the old score semantics through the fast
CSR kernel (isolates mechanism vs normalization; verified bit-equal to dense).

Raw target and inference prompt suffix (unchanged):

    <|sid_begin|><s_a_*><s_b_*><s_c_*><s_d_*><|sid_end|>
    <|sid_begin|>    # inference suffix only

Evaluate Hit@5, Hit@10, NDCG@5, NDCG@10 with beam size 20 (configurable).
"""


import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import glob
import json
import re
import sys
import time
import traceback
from multiprocessing import Process, Queue, set_start_method
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoConfig, AutoTokenizer, PreTrainedTokenizer
from safetensors.torch import load_file

import importlib.util
import types as _types


# ============================================================================
# Fixed config
# ============================================================================

MODEL_PATH = os.environ.get(
    "MODEL_PATH",
    (
        "/home/jovyan/ceph-1/sujinsong/sujinsong/OpenOneRec-latent/pretrain/model_output/beauty"
    ),
)

DATA_PATH = os.environ.get(
    "DATA_PATH",
    (
        "/home/jovyan/ceph-1/sujinsong/sujinsong/OpenOneRec-latent/Beauty_cfw350/test/test.parquet"
    ),
)

# RQ-VAE codebook json: {item_id: ["<s_a_i>", "<s_b_j>", "<s_c_k>", "<s_d_l>"]}
CODEBOOK_PATH = os.environ.get(
    "CODEBOOK_PATH",
    "/home/jovyan/ceph-1/sujinsong/sujinsong/OpenOneRec-latent/Beauty_cfw350/codebook.json",
)

# Root of the pretrain repo that contains onerec_llm/models/qwen3/
# (modeling_qwen3_residual_sid.py). Must be the same source tree used
# for training/export.
ONEREC_PRETRAIN_ROOT = os.environ.get(
    "ONEREC_PRETRAIN_ROOT",
    "/home/jovyan/ceph-1/sujinsong/sujinsong/OpenOneRec-latent/pretrain",
)

NUM_GPUS = int(os.environ.get("NUM_GPUS", "8"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "32"))
BEAM_SIZE = int(os.environ.get("BEAM_SIZE", "20"))
DTYPE = "bfloat16"
STRICT_DATA_VALIDATION = True
# csr        = GitHub/OpenOneRec-Res semantics (recommended, matches online)
# dense      = legacy eval_beauty_trie_local.py behavior (A/B reference)
# csr_renorm = fast CSR kernel + legacy subset renorm (bit-equal to dense)
DECODE_MODE = os.environ.get("DECODE_MODE", "csr")
# Optional smoke-test cap (0 = full dataset).
MAX_SAMPLES = int(os.environ.get("MAX_SAMPLES", "0"))

# Codes per SID layer (RQ codebook size). Used for prefix key packing.
SID_LAYER_V = 256


# ============================================================================
# Token format
# ============================================================================

LS_RE = re.compile(r"<ls_[ab]_\d+>")
UNEXPECTED_FEATURE_RE = re.compile(
    r"<mid_[abc]_\d+>|<(?:\|)?ctype_\d+(?:\|)?>|<\|time_\d+\|>"
)

SID_BEGIN = "<|sid_begin|>"
SID_END = "<|sid_end|>"

SID_LAYER_RES = {
    "a": re.compile(r"<s_a_\d+>"),
    "b": re.compile(r"<s_b_\d+>"),
    "c": re.compile(r"<s_c_\d+>"),
    "d": re.compile(r"<s_d_\d+>"),
}

HISTORY_EVENT_RE = re.compile(
    r"<\|sid_begin\|>"
    r"<s_a_\d+>"
    r"<s_b_\d+>"
    r"<s_c_\d+>"
    r"<s_d_\d+>"
    r"<\|sid_end\|>"
)


# ============================================================================
# HF model loading (bypasses vLLM plugin; same weights, same math)
# ============================================================================

def load_residual_sid_model_class(pretrain_root: str):
    pkgdir = os.path.join(pretrain_root, "onerec_llm/models/qwen3")
    if not os.path.isdir(pkgdir):
        raise FileNotFoundError(f"modeling package dir not found: {pkgdir}")
    if "qwen3_direct" not in sys.modules:
        pkg = _types.ModuleType("qwen3_direct")
        pkg.__path__ = [pkgdir]
        sys.modules["qwen3_direct"] = pkg

    def _load(name: str, fname: str):
        spec = importlib.util.spec_from_file_location(
            f"qwen3_direct.{name}", os.path.join(pkgdir, fname)
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules[f"qwen3_direct.{name}"] = mod
        spec.loader.exec_module(mod)
        return mod

    _load("configuration_qwen3", "configuration_qwen3.py")
    _load("modeling_qwen3", "modeling_qwen3.py")
    m = _load(
        "modeling_qwen3_residual_sid", "modeling_qwen3_residual_sid.py"
    )
    return m.Qwen3ForCausalLMResidualSID


# ============================================================================
# Data helpers (unchanged)
# ============================================================================

def content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        if content.get("type") == "text":
            return str(content.get("text", ""))
        return ""
    if isinstance(content, list):
        result: List[str] = []
        for item in content:
            if isinstance(item, str):
                result.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                result.append(str(item.get("text", "")))
        return "".join(result)
    raise ValueError(f"Unsupported content type: {type(content)}")


def load_messages(value: Any) -> List[Dict[str, Any]]:
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, list):
        raise ValueError(
            f"messages must be list or JSON string, got {type(value)}"
        )
    if len(value) < 2:
        raise ValueError(
            "messages must contain input messages and one final assistant target"
        )
    return value


def convert_messages(
    messages: Sequence[Dict[str, str]],
) -> List[Dict[str, str]]:
    result: List[Dict[str, str]] = []
    for message in messages:
        if "role" not in message:
            raise ValueError(f"Message has no role: {message}")
        result.append(
            {
                "role": str(message["role"]),
                "content": content_to_text(message.get("content", "")),
            }
        )
    return result


def unique_match(
    text: str,
    pattern: re.Pattern,
    description: str,
) -> str:
    values = list(dict.fromkeys(pattern.findall(text)))
    if len(values) != 1:
        raise ValueError(
            f"Expected exactly one {description}, "
            f"got {values}; text={text!r}"
        )
    return values[0]


# ============================================================================
# Model config (unchanged)
# ============================================================================

def load_residual_config(
    model_path: str,
) -> Tuple[List[int], List[int], int]:
    config = AutoConfig.from_pretrained(
        model_path,
        trust_remote_code=True,
    )
    required_fields = (
        "residual_sid_layer_starts",
        "residual_sid_layer_sizes",
        "residual_sid_begin_token_id",
    )
    for field in required_fields:
        if not hasattr(config, field):
            raise ValueError(f"Missing {field} in model config.json")

    starts = [int(x) for x in config.residual_sid_layer_starts]
    sizes = [int(x) for x in config.residual_sid_layer_sizes]
    sid_begin_id = int(config.residual_sid_begin_token_id)

    if len(starts) != 4 or len(sizes) != 4:
        raise ValueError(
            f"Expected four SID layers, got starts={starts}, sizes={sizes}"
        )
    if any(x <= 0 for x in sizes):
        raise ValueError(f"Invalid SID layer sizes: {sizes}")
    return starts, sizes, sid_begin_id


# ============================================================================
# Target extraction and validation (unchanged)
# ============================================================================

def extract_target_sid(
    answer_text: str,
    tokenizer,
    layer_starts: Sequence[int],
    layer_sizes: Sequence[int],
) -> List[int]:
    answer_ids = tokenizer.encode(
        answer_text,
        add_special_tokens=False,
    )
    target: List[int] = []

    for layer_index, (start, size) in enumerate(
        zip(layer_starts, layer_sizes)
    ):
        end = start + size
        matched = [
            token_id
            for token_id in answer_ids
            if start <= token_id < end
        ]
        if len(matched) != 1:
            raise ValueError(
                "Cannot uniquely extract SID layer "
                f"{layer_index} in [{start}, {end}); "
                f"answer={answer_text!r}; answer_ids={answer_ids}; "
                f"matched={matched}"
            )
        target.append(int(matched[0]))

    return target


def validate_sample(
    input_messages: Sequence[Dict[str, Any]],
    answer_text: str,
    row_context: str,
) -> None:
    input_text = "".join(
        content_to_text(message.get("content", ""))
        for message in input_messages
    )
    combined_text = input_text + answer_text

    if LS_RE.search(combined_text):
        raise ValueError(f"{row_context}: LS token remains")
    unexpected_feature = UNEXPECTED_FEATURE_RE.search(combined_text)
    if unexpected_feature:
        raise ValueError(
            f"{row_context}: unexpected feature token "
            f"{unexpected_feature.group(0)!r}; expected SID-only data"
        )

    history_sid_begin_count = input_text.count(SID_BEGIN)
    history_sid_end_count = input_text.count(SID_END)

    if history_sid_begin_count != history_sid_end_count:
        raise ValueError(
            f"{row_context}: historical SID_BEGIN/SID_END count mismatch; "
            f"sid_begin={history_sid_begin_count}, "
            f"sid_end={history_sid_end_count}"
        )

    if history_sid_end_count == 0:
        raise ValueError(f"{row_context}: input side contains no historical SID")

    history_events = HISTORY_EVENT_RE.findall(input_text)

    if len(history_events) != history_sid_end_count:
        raise ValueError(
            f"{row_context}: historical events are not exactly "
            "SID_BEGIN + A/B/C/D + SID_END; "
            f"history_sid_count={history_sid_end_count}, "
            f"matched_event_count={len(history_events)}"
        )

    if answer_text.count(SID_BEGIN) != 1:
        raise ValueError(
            f"{row_context}: assistant must contain exactly one SID_BEGIN"
        )
    if answer_text.count(SID_END) != 1:
        raise ValueError(
            f"{row_context}: assistant must contain exactly one SID_END"
        )

    sid_tokens = [
        unique_match(
            answer_text,
            SID_LAYER_RES[layer],
            f"target SID layer {layer}",
        )
        for layer in ("a", "b", "c", "d")
    ]

    expected_answer = (
        SID_BEGIN
        + "".join(sid_tokens)
        + SID_END
    )
    if answer_text != expected_answer:
        raise ValueError(
            f"{row_context}: assistant target is not exactly "
            "SID_BEGIN + A/B/C/D + SID_END; "
            f"expected={expected_answer!r}; actual={answer_text!r}"
        )


def validate_prefix_tokenization(
    tokenizer,
    sid_begin_token_id: int,
    row_context: str,
) -> List[int]:
    """Residual-SID inference prefix without CType: SID_BEGIN only."""
    prefix_text = SID_BEGIN

    prefix_ids = tokenizer.encode(
        prefix_text,
        add_special_tokens=False,
    )

    if len(prefix_ids) != 1:
        raise ValueError(
            f"{row_context}: target prefix tokenized into "
            f"{len(prefix_ids)} tokens, expected 1; "
            f"prefix={prefix_text!r}; ids={prefix_ids}. "
            "SID_BEGIN must be one tokenizer token."
        )

    if int(prefix_ids[-1]) != int(sid_begin_token_id):
        raise ValueError(
            f"{row_context}: prefix does not end with SID_BEGIN; "
            f"ids={prefix_ids}, expected_last={sid_begin_token_id}"
        )

    return [
        int(token_id)
        for token_id in prefix_ids
    ]


# ============================================================================
# Trie construction from item catalog
#   dense mode  -> python dict child sets (legacy)
#   csr mode    -> packed int64 prefix keys + CSR arrays (GitHub semantics)
# ============================================================================

def build_trie(codebook_path: str):
    """level_sets[0]: set of legal A codes.
    child[l]: dict prefix_tuple(layer0..l) -> set of legal next codes."""
    cb = json.load(open(codebook_path))
    items = set()
    for _item_id, codes in cb.items():
        items.add(
            tuple(int(t.strip("<>").split("_")[1]) for t in codes)
        )
    level_sets = [set(), set(), set(), set()]
    child = [dict(), dict(), dict()]
    for loc in items:
        level_sets[0].add(loc[0])
        child[0].setdefault((loc[0],), set()).add(loc[1])
        child[1].setdefault(loc[:2], set()).add(loc[2])
        child[2].setdefault(loc[:3], set()).add(loc[3])
    return items, level_sets, child


def build_csr_structures(items, dev: str, v: int = SID_LAYER_V):
    """Port of OpenOneRec-Res constrained_model.py packing:
    sorted int64 prefix keys k1..k4; CSR row pointers per layer.
    Returns (csr_layers, first_mask) where
      csr_layers[l-1] = (parents, pointers, child_ids, max_degree) for layer l
      first_mask      = bool (v,) legal layer-A codes."""
    arr = np.array(sorted(items), dtype=np.int64)
    k1 = np.unique(arr[:, 0])
    k2 = np.unique(arr[:, 0] * v + arr[:, 1])
    k3 = np.unique(arr[:, 0] * v * v + arr[:, 1] * v + arr[:, 2])
    k4 = np.unique(
        arr[:, 0] * v**3 + arr[:, 1] * v * v + arr[:, 2] * v + arr[:, 3]
    )
    keys = (k1, k2, k3, k4)
    csr = []
    for L in (1, 2, 3):
        parents, children_packed = keys[L - 1], keys[L]
        starts_np = np.searchsorted(
            children_packed, parents * v, side="left"
        ).astype(np.int64)
        pointers = np.concatenate(
            [starts_np, np.asarray([len(children_packed)], dtype=np.int64)]
        )
        degrees = np.diff(pointers)
        assert np.all(degrees > 0), f"broken CSR layer {L}"
        child_ids = (children_packed % v).astype(np.int64)
        csr.append(
            (
                torch.from_numpy(parents.copy()).to(dev),
                torch.from_numpy(pointers).to(dev),
                torch.from_numpy(child_ids).to(dev),
                int(degrees.max()),
            )
        )
    root_t = torch.from_numpy(k1.copy()).to(dev)
    ids0 = torch.arange(v, device=dev, dtype=torch.int64)
    loc0 = torch.searchsorted(root_t, ids0.contiguous())
    first_mask = (loc0 < root_t.numel()) & (
        root_t[loc0.clamp(max=root_t.numel() - 1)] == ids0
    )
    return csr, first_mask


# ============================================================================
# Constrained hierarchical beam decode (HF, branch-conditioned latent)
# ============================================================================

@torch.no_grad()
def run_batch(
    model,
    tokenizer,
    prompt_id_list: List[List[int]],
    starts: Sequence[int],
    sizes: Sequence[int],
    beam_size: int,
    mode: str,
    level_sets,
    child,
    csr_layers,
    first_mask,
    pad_id: int,
    dev: str,
) -> Tuple[np.ndarray, np.ndarray]:
    B = len(prompt_id_list)
    maxlen = max(len(x) for x in prompt_id_list)
    input_ids = torch.full(
        (B, maxlen), pad_id, dtype=torch.long, device=dev
    )
    attn = torch.zeros(
        (B, maxlen), dtype=torch.long, device=dev
    )
    for i, ids in enumerate(prompt_id_list):
        # left padding so the last real token is SID_BEGIN for every row
        input_ids[i, maxlen - len(ids):] = torch.tensor(ids, device=dev)
        attn[i, maxlen - len(ids):] = 1

    hidden = model.model(
        input_ids=input_ids,
        attention_mask=attn,
    ).last_hidden_state[:, -1, :]  # hidden(SID_BEGIN)

    lm_w = model.lm_head.weight
    v = SID_LAYER_V

    def layer_logits(h: torch.Tensor, layer: int) -> torch.Tensor:
        w = lm_w[starts[layer]: starts[layer] + sizes[layer]]
        return F.linear(h.float(), w.float())

    def masked_logp(logits: torch.Tensor, allowed_mask: torch.Tensor):
        lg = logits.masked_fill(~allowed_mask, float("-inf"))
        return F.log_softmax(lg, dim=-1)

    def csr_legal_topk(lp_full: torch.Tensor, seqs: torch.Tensor,
                       layer: int, renorm: bool, cap: int):
        """lp_full: (B,beam,v) log_softmax over the FULL layer (no masking).
        GitHub semantics: gather legal children, keep true probabilities.
        Returns (top_s (B,beam,K), child_sel (B,beam,K))."""
        parents, ptr, child_ids, max_degree = csr_layers[layer - 1]
        bm = seqs.shape[1]
        parent_ids = seqs[..., 0].long()
        for j in range(1, layer):
            parent_ids = parent_ids * v + seqs[..., j].long()
        flat_parents = parent_ids.reshape(-1)
        loc = torch.searchsorted(parents, flat_parents.contiguous())
        safe = loc.clamp(max=parents.numel() - 1)
        valid_parent = (loc < parents.numel()) & (
            parents[safe] == flat_parents
        )
        start = ptr[safe]
        end = ptr[safe + 1]
        count = torch.where(
            valid_parent, end - start, torch.zeros_like(start)
        ).reshape(B, bm)
        width = max_degree
        slot = torch.arange(width, device=lp_full.device, dtype=torch.long)
        idx = start.reshape(B, bm, 1) + slot.view(1, 1, -1)
        valid_child = slot.view(1, 1, -1) < count.unsqueeze(-1)
        idx = idx.clamp(max=child_ids.numel() - 1)
        code = child_ids[idx]  # (B,bm,width)
        legal = torch.gather(
            lp_full.reshape(B * bm, -1), dim=-1,
            index=code.reshape(B * bm, width),
        ).reshape(B, bm, width)
        if renorm:  # legacy subset renormalization (dense-equivalent)
            mx = legal.masked_fill(~valid_child, float("-inf"))
            legal = mx - torch.logsumexp(mx, dim=-1, keepdim=True)
        else:       # normalize-before-masking (GitHub / online semantics)
            legal = legal.masked_fill(~valid_child, float("-inf"))
        K = min(cap, width)
        top_s, top_p = torch.topk(legal, k=K, dim=-1,
                                  largest=True, sorted=True)
        child_sel = torch.gather(code, dim=-1, index=top_p)
        return top_s, child_sel

    # --- layer A from raw SID_BEGIN hidden ---
    lg0 = layer_logits(hidden, 0)
    if mode == "dense":
        mask0 = torch.zeros(sizes[0], dtype=torch.bool, device=dev)
        mask0[list(level_sets[0])] = True
        lp = masked_logp(lg0, mask0)          # subset renorm (legacy)
    else:
        lp0 = F.log_softmax(lg0, dim=-1)      # full-layer normalization
        if mode == "csr_renorm":
            mx = lp0.masked_fill(~first_mask, float("-inf"))
            lp = mx - torch.logsumexp(mx, dim=-1, keepdim=True)
        else:
            lp = lp0.masked_fill(~first_mask, float("-inf"))
    sc, cid = torch.topk(lp, k=beam_size, dim=-1)
    seqs = cid.unsqueeze(-1)  # (B, beam, layer_count) local codes
    cur_h = hidden.unsqueeze(1).expand(
        B, beam_size, hidden.shape[-1]
    ).contiguous()

    # --- layers B/C/D: branch-conditioned latent thought, then residual ---
    for L in (1, 2, 3):
        prev_global = seqs[:, :, -1] + starts[L - 1]
        prev_emb = model.model.embed_tokens(prev_global)
        nxt = []
        for b in range(B):
            _t, n = model._interleaved_transition(
                cur_h[b], prev_emb[b], L - 1
            )
            nxt.append(n)
        nxt = torch.stack(nxt)  # (B, beam, H)

        lg = layer_logits(nxt, L)
        if mode == "dense":
            am = torch.full((B, beam_size, sizes[L]), False, device=dev)
            for b in range(B):
                for j in range(beam_size):
                    pref = tuple(int(x) for x in seqs[b, j])
                    allowed = child[L - 1].get(pref, set())
                    if allowed:
                        am[b, j, list(allowed)] = True
            lp = masked_logp(lg, am)
            tot = sc.unsqueeze(-1) + lp
            flat = tot.reshape(B, -1)
            sc, fi = torch.topk(flat, k=beam_size, dim=-1)
            parent = fi // sizes[L]
            code = fi % sizes[L]
        else:
            lp_full = F.log_softmax(lg, dim=-1)  # theirs: normalize first
            top_s, child_sel = csr_legal_topk(
                lp_full, seqs, L,
                renorm=(mode == "csr_renorm"), cap=beam_size)
            tot = sc.unsqueeze(-1) + top_s       # (B,beam,K)
            K = top_s.shape[-1]
            flat = tot.reshape(B, -1)
            sc, fi = torch.topk(flat, k=beam_size, dim=-1)
            parent = fi // K
            sel_pos = fi % K
            bi_ = torch.arange(B, device=dev).unsqueeze(1)
            code = child_sel[bi_, parent, sel_pos]
        bi = torch.arange(B, device=dev).unsqueeze(1)
        seqs = torch.cat(
            [seqs[bi, parent], code.unsqueeze(-1)], dim=-1
        )
        cur_h = nxt[bi, parent]

    return seqs.cpu().numpy(), sc.cpu().numpy()


# ============================================================================
# Single-GPU worker
# ============================================================================

def evaluate_worker(
    rank: int,
    world_size: int,
    result_queue: Queue,
) -> None:
    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(rank)
        dev = "cuda:0"

        print(f"[Rank {rank}] CUDA_VISIBLE_DEVICES={rank}")

        tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(
            MODEL_PATH,
            trust_remote_code=True,
        )
        if tokenizer.chat_template is None:
            raise ValueError(
                "tokenizer.chat_template is None in exported model. "
                "The SFT/converted/exported tokenizer must preserve "
                "the Qwen3 chat template."
            )

        (
            layer_starts,
            layer_sizes,
            sid_begin_token_id,
        ) = load_residual_config(MODEL_PATH)

        print(f"[Rank {rank}] SID starts={layer_starts}")
        print(f"[Rank {rank}] SID sizes={layer_sizes}")

        tokenizer_sid_begin_id = tokenizer.convert_tokens_to_ids(SID_BEGIN)
        if tokenizer_sid_begin_id != sid_begin_token_id:
            raise ValueError(
                "Tokenizer/config SID_BEGIN mismatch: "
                f"tokenizer={tokenizer_sid_begin_id}, "
                f"config={sid_begin_token_id}"
            )
        sid_begin_encoded = tokenizer.encode(
            SID_BEGIN, add_special_tokens=False
        )
        if sid_begin_encoded != [sid_begin_token_id]:
            raise ValueError(
                "SID_BEGIN is not atomic: "
                f"encoded={sid_begin_encoded}, "
                f"expected={[sid_begin_token_id]}"
            )

        items, level_sets, child = build_trie(CODEBOOK_PATH)
        csr_layers, first_mask = (
            build_csr_structures(items, dev)
            if DECODE_MODE != "dense"
            else (None, None)
        )
        print(
            f"[Rank {rank}] trie: items={len(items)} "
            f"L1_codes={len(level_sets[0])} mode={DECODE_MODE}"
        )

        print(f"[Rank {rank}] Loading HF residual-SID model...")
        cls = load_residual_sid_model_class(ONEREC_PRETRAIN_ROOT)
        cfg0 = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
        model = cls(cfg0)
        sd = {}
        for f in sorted(glob.glob(os.path.join(MODEL_PATH, "*.safetensors"))):
            sd.update(load_file(f))
        missing, unexpected = model.load_state_dict(sd, strict=False)
        # *_rotary_emb / non-persistent buffers are legitimately absent.
        hard_missing = [
            m for m in missing
            if "rotary" not in m.lower() and "inv_freq" not in m.lower()
        ]
        if hard_missing:
            raise RuntimeError(
                f"Missing weights when loading {MODEL_PATH}: "
                f"{hard_missing[:10]} ... ({len(hard_missing)} total)"
            )
        if unexpected:
            print(f"[Rank {rank}] warning: unexpected keys: {unexpected[:10]}")
        model = model.to(dtype=torch.bfloat16).to(dev).eval()

        dataframe = pd.read_parquet(DATA_PATH)
        if "messages" not in dataframe.columns:
            raise ValueError(
                f"DATA_PATH has no messages column: {DATA_PATH}"
            )
        dataframe = dataframe.iloc[rank::world_size].reset_index(drop=True)
        if MAX_SAMPLES > 0:
            # global cap applied after sharding (smoke test)
            per_rank = max(1, MAX_SAMPLES // world_size)
            dataframe = dataframe.iloc[:per_rank].reset_index(drop=True)
        print(f"[Rank {rank}] Assigned {len(dataframe)} samples")

        hit_at_5 = 0
        hit_at_10 = 0
        ndcg_at_5 = 0.0
        ndcg_at_10 = 0.0
        count = 0
        diag_legal_beams = 0.0

        prompt_id_list: List[List[int]] = []
        target_list: List[Tuple[int, int, int, int]] = []

        def flush():
            nonlocal hit_at_5, hit_at_10, ndcg_at_5, ndcg_at_10
            nonlocal count, diag_legal_beams
            if not prompt_id_list:
                return
            seqs, scores = run_batch(
                model=model,
                tokenizer=tokenizer,
                prompt_id_list=prompt_id_list,
                starts=layer_starts,
                sizes=layer_sizes,
                beam_size=BEAM_SIZE,
                mode=DECODE_MODE,
                level_sets=level_sets,
                child=child,
                csr_layers=csr_layers,
                first_mask=first_mask,
                pad_id=(
                    tokenizer.pad_token_id
                    if tokenizer.pad_token_id is not None
                    else 0
                ),
                dev=dev,
            )
            order_all = np.argsort(-scores, axis=1, kind="stable")
            for b, (tgt, order) in enumerate(zip(target_list, order_all)):
                cands_all = [
                    tuple(int(x) for x in seqs[b, k]) for k in order
                ]
                # dedupe, keep best score order
                cands = list(dict.fromkeys(cands_all))
                diag_legal_beams += sum(
                    1 for c in cands_all if c in items
                )
                try:
                    pos = cands.index(tgt)
                except ValueError:
                    pos = None
                if pos is not None:
                    rank_i = pos + 1
                    discount = 1.0 / np.log2(rank_i + 1)
                    if rank_i <= 5:
                        hit_at_5 += 1
                        ndcg_at_5 += discount
                    if rank_i <= 10:
                        hit_at_10 += 1
                        ndcg_at_10 += discount
                count += 1
            prompt_id_list.clear()
            target_list.clear()

        start_time = time.perf_counter()

        for row_index, row in tqdm(
            dataframe.iterrows(), total=len(dataframe), desc=f"GPU-{rank}"
        ):
            row_context = (
                f"rank={rank}, row={row_index}, "
                f"uuid={row.get('uuid', 'unknown')}"
            )

            messages_all = load_messages(row["messages"])
            input_messages = messages_all[:-1]
            target_message = messages_all[-1]

            if str(target_message.get("role", "")).lower() != "assistant":
                raise ValueError(
                    f"{row_context}: final message is not assistant"
                )

            answer_text = content_to_text(target_message.get("content", ""))

            if STRICT_DATA_VALIDATION:
                validate_sample(
                    input_messages=input_messages,
                    answer_text=answer_text,
                    row_context=row_context,
                )

            chat_prompt_ids = list(
                tokenizer.apply_chat_template(
                    convert_messages(input_messages),
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )

            prefix_ids = validate_prefix_tokenization(
                tokenizer=tokenizer,
                sid_begin_token_id=sid_begin_token_id,
                row_context=row_context,
            )

            prompt_token_ids = chat_prompt_ids + prefix_ids
            if (
                not prompt_token_ids
                or prompt_token_ids[-1] != sid_begin_token_id
            ):
                raise ValueError(
                    f"{row_context}: final prompt does not end with SID_BEGIN"
                )

            prompt_id_list.append(prompt_token_ids)

            target_sid = extract_target_sid(
                answer_text=answer_text,
                tokenizer=tokenizer,
                layer_starts=layer_starts,
                layer_sizes=layer_sizes,
            )
            # global token id -> local code per layer (decoder works in
            # restricted-head local space)
            target_list.append(
                tuple(
                    int(g) - int(s)
                    for g, s in zip(target_sid, layer_starts)
                )
            )

            if len(prompt_id_list) >= BATCH_SIZE:
                flush()

        flush()

        elapsed = time.perf_counter() - start_time

        result_queue.put(
            {
                "rank": rank,
                "hit_at_5": hit_at_5,
                "hit_at_10": hit_at_10,
                "ndcg_at_5": ndcg_at_5,
                "ndcg_at_10": ndcg_at_10,
                "count": count,
                "elapsed": elapsed,
                "mean_legal_beams": (
                    diag_legal_beams / count if count else 0.0
                ),
            }
        )

        denominator = count if count > 0 else 1
        print(
            f"[Rank {rank}] "
            f"Hit@5={hit_at_5 / denominator:.6f}, "
            f"Hit@10={hit_at_10 / denominator:.6f}, "
            f"NDCG@5={ndcg_at_5 / denominator:.6f}, "
            f"NDCG@10={ndcg_at_10 / denominator:.6f}, "
            f"mean_legal_beams={diag_legal_beams / denominator:.3f}, "
            f"Count={count}, Time={elapsed:.2f}s"
        )

    except Exception as exc:
        trace = traceback.format_exc()
        print(trace)
        result_queue.put(
            {
                "rank": rank,
                "error": repr(exc),
                "traceback": trace,
            }
        )


# ============================================================================
# Main
# ============================================================================

def main() -> None:
    if DECODE_MODE not in ("csr", "dense", "csr_renorm"):
        raise ValueError(
            f"DECODE_MODE must be csr|dense|csr_renorm, got {DECODE_MODE}"
        )
    if NUM_GPUS <= 0:
        raise ValueError(f"NUM_GPUS must be positive, got {NUM_GPUS}")
    if BATCH_SIZE <= 0:
        raise ValueError(f"BATCH_SIZE must be positive, got {BATCH_SIZE}")
    if BEAM_SIZE <= 0:
        raise ValueError(f"BEAM_SIZE must be positive, got {BEAM_SIZE}")
    if not os.path.isdir(MODEL_PATH):
        raise FileNotFoundError(f"MODEL_PATH does not exist: {MODEL_PATH}")
    if not os.path.isfile(DATA_PATH):
        raise FileNotFoundError(f"DATA_PATH does not exist: {DATA_PATH}")
    if not os.path.isfile(CODEBOOK_PATH):
        raise FileNotFoundError(
            f"CODEBOOK_PATH does not exist: {CODEBOOK_PATH}"
        )

    set_start_method("spawn", force=True)

    result_queue = Queue()
    processes: List[Process] = []

    for rank in range(NUM_GPUS):
        process = Process(
            target=evaluate_worker,
            args=(rank, NUM_GPUS, result_queue),
        )
        process.start()
        processes.append(process)

    total_hit_at_5 = 0
    total_hit_at_10 = 0
    total_ndcg_at_5 = 0.0
    total_ndcg_at_10 = 0.0
    total_count = 0
    legal_beam_acc = 0.0
    worker_times: List[float] = []

    try:
        for _ in range(NUM_GPUS):
            result = result_queue.get()
            if "error" in result:
                for process in processes:
                    if process.is_alive():
                        process.terminate()
                raise RuntimeError(
                    f"Rank {result['rank']} failed: "
                    f"{result['error']}\n"
                    f"{result.get('traceback', '')}"
                )
            print(
                f"Receive rank {result['rank']} result: "
                f"Hit@5={result['hit_at_5']}/{result['count']}, "
                f"Hit@10={result['hit_at_10']}/{result['count']}"
            )
            total_hit_at_5 += int(result["hit_at_5"])
            total_hit_at_10 += int(result["hit_at_10"])
            total_ndcg_at_5 += float(result["ndcg_at_5"])
            total_ndcg_at_10 += float(result["ndcg_at_10"])
            total_count += int(result["count"])
            legal_beam_acc += float(result["mean_legal_beams"])
            worker_times.append(float(result["elapsed"]))
    finally:
        for process in processes:
            process.join()

    for process in processes:
        if process.exitcode != 0:
            raise RuntimeError(
                f"Worker pid={process.pid} exited with code {process.exitcode}"
            )

    wall_time = max(worker_times) if worker_times else 0.0

    hit_5 = total_hit_at_5 / total_count if total_count > 0 else 0.0
    hit_10 = total_hit_at_10 / total_count if total_count > 0 else 0.0
    ndcg_5 = total_ndcg_at_5 / total_count if total_count > 0 else 0.0
    ndcg_10 = total_ndcg_at_10 / total_count if total_count > 0 else 0.0
    throughput = total_count / wall_time if wall_time > 0 else 0.0

    print("=" * 72)
    print("FINAL RESULT")
    print(f"Decode Mode = {DECODE_MODE}")
    print(f"Beam Size = {BEAM_SIZE}")
    print(f"Hit@5 = {total_hit_at_5}/{total_count} = {hit_5:.6f}")
    print(f"Hit@10 = {total_hit_at_10}/{total_count} = {hit_10:.6f}")
    print(f"NDCG@5 = {ndcg_5:.6f}")
    print(f"NDCG@10 = {ndcg_10:.6f}")
    print(
        "mean legal beams (of beam_size) = "
        f"{legal_beam_acc / NUM_GPUS if NUM_GPUS else 0:.3f}"
    )
    print(f"Wall Time = {wall_time:.2f} s")
    print(f"Throughput = {throughput:.2f} samples/s")
    print("=" * 72)


if __name__ == "__main__":
    main()
