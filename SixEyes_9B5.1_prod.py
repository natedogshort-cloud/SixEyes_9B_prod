import os
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True") # flagged-token tensors change size every step
os.environ.setdefault("USE_HUB_KERNELS", "0") # use locally installed fla & causal-conv1d instead of downloading HF Hub kernels
os.environ.setdefault("KERNELS_CACHE", "/root/.cache/huggingface/kernels") # local FS supporting chmod if USE_HUB_KERNELS=1 is set
import sys
import json
import math
import time
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
try: # featurev8: Triton kernels (dexat_scan firing loop, FeatureGather backward)
    import triton
    import triton.language as tl
except ImportError:
    triton = None

# 4.7: configurable dense branch matmul precision ('tf32', 'bf16', or 'fp32' for strict legacy non-TF32).
# Gate comparisons, potentiation matching, DEXAT scans, NMDA updates, and master weights always stay in strict fp32.
branch_matmul_precision = 'tf32'
if branch_matmul_precision not in ('fp32', 'tf32', 'bf16'):
    raise ValueError(f"branch_matmul_precision must be 'fp32', 'tf32', or 'bf16', got {branch_matmul_precision!r}")
if branch_matmul_precision == 'fp32':
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
else:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision('high')

BRANCH_FORMAT = '9B4.1' # the saved branch layout / semantics (9B4.1: gated-only live gate/dep/NMDA buffers, compressed
                        # live dtypes, bit-packed donor_init, shared_gates S_gate=1 option; load_layer also auto-migrates
                        # legacy '9B3.8w-1h' checkpoints from SixEyes_9B4.0 / 9B3.9w / 9B3.8w)

# ---------------- hyperparameters ----------------
base_repo = 'Qwen/Qwen3.5-9B'
# local copy of the base model: downloaded from base_repo into this folder on the first run, loaded from it afterwards
# (base_repo is still the id recorded in / checked against the layer files)
weights_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'weights', 'Qwen3.5-9B')
replace_layer = None # None: the lowest replaceable layer not replaced yet (used only when train_all_layers = False)
replace_layer_types = ('linear_attention', 'full_attention') # 9B4.0: all 32 layers (or ('full_attention',) for 8 only)
train_all_layers = True # 4.6: distill all replaceable layers simultaneously (local error-corrected MSE) + 1 final heal
ckpt_interval = 400 # v5.1: save crash-safe training snapshot every N steps (halfway at step 400 of 800) and auto-resume on restart
heal_groups = 1 # 4.6: split final healing into this many contiguous layer groups (1 = all 32 jointly on B300; 2 = 2x16 halves on 180 GB B200)
distill_dir = 'SixEyes_9B5.1_distill' # v5.1 output folder (separate from v5 so source checkpoint is never overwritten)
# v5.1: optional read-only source directory to import 32 layers and skip Stage 1 (None = fresh Stage 1 + Stage 2 run)
import_source_dir = None
save_stage1_dir = True # v5.1: permanently save all 32 post-Stage-1 layers + manifest.json to <distill_dir>_stage1 before healing
force_reheal = False # v5.1: set True with import_source_dir to re-run Stage 2 even if distill_dir already has saved layers
import_from_dirs = []
target_error_corr = 0.15 # v5: gentle error correction for simultaneous 32-layer student-chained tail & eval (0.7 amplified drift across 32 moving layers)
eval_only = False 
branch_inter = 12288 
frozen_nmda_live = True # also depreciated - there are no layers being imported
nmda_live_cadence = 1 # depreciated - there are no frozen layers in either training stage in the full run
shared_gates = False
device_map = {'': 0} # the whole model on GPU 0 (no CPU offload: the hooks assume the layers stay put)
dataset_name = 'HuggingFaceFW/fineweb-edu'
dataset_config = 'sample-10BT'
val_docs = 1000 # the first val_docs documents of the stream are held out for validation, training starts after them
batch_size = 8 # also the number of per-sequence gate-state rows of every replaced layer (must match across runs)
block_size = 1024
eval_batches = 10 # fixed validation windows: eval_batches batches of batch_size x block_size tokens
seed = 1337
distill_iters = 900 # v5.1: 500 teacher-forced (0..499) + 400 student-chained (500..899)
distill_teacher_forced_steps = 500 # v5.1: teacher-forced Stage 1 steps (0..499); remaining 400 steps (500..899) run student-chained
distill_lr = 4e-4 # v5: peak Stage 1 LR (was flat 6e-4; combined with cosine decay + grad clip for 32-layer stability)
distill_min_lr = 5e-5 # v5: cosine LR decay floor at end of Stage 1
distill_lr_decay = True # v5: cosine decay from distill_lr down to distill_min_lr after warmup/unfreeze
distill_warmup = 100 # linear learning-rate warmup (linear2 starts at 0)
distill_unfreeze_warmup = 100 # v5: gentle LR re-warmup over N steps when general weights unfreeze at init_general_freeze_steps (0 = off)
distill_grad_clip = 1.0 # v5: per-layer gradient norm clip during Stage 1 (0 or None = off)
distill_weight_decay = 0.0 # v5.1: zero weight decay in Stage 1 so sparse gated rows don't shrink
distill_eval_interval = 250
distill_loss = 'relative'
heal_iters = 800 # v5.1: 800-step E2E healing pass after truncated Stage 1
heal_lr = 1.5e-4 # v5.1: peak Stage 2 LR (warmed up then cosine-decayed to heal_min_lr)
heal_min_lr = 1.5e-5 # v5.1: cosine LR floor at end of Stage 2
heal_lr_decay = True # v5.1: cosine LR decay from heal_lr -> heal_min_lr after heal_warmup
heal_warmup = 50
heal_grad_clip = 1.0 # v5.1: per-layer gradient norm clip during Stage 2 (0 or None = off)
heal_weight_decay = 0.0 # v5.1: zero weight decay so anchored general weights never drift and sparse gated rows don't shrink
heal_eval_interval = 200 # print E2E val KL at steps 200, 400, 600 (+ after healing at 800)
freeze_general_in_heal = False # v5.1 fresh run: let both halves co-adapt on E2E KL (unit_scope='gated' + wd=0 + clip prevents gated collapse)
revive_gated = False # only used when import_source_dir is set (set True only if importing a gated-collapsed checkpoint)
gated_revive_scale = 0.75 # gentle donor scale (~12-15% initial gated h energy so anchored general RMSNorm barely shifts at step 0)
heal_kl_weight = 1.0 # KL(teacher || student) per token
heal_ce_weight = 0.1 # next-token cross-entropy per token
heal_temperature = 1.0 # softmax temperature of both distributions in the KL
grad_ckpt = True # healing: gradient-checkpoint layers above min_g (controlled by grad_ckpt_every below)
grad_ckpt_every = 1 # 4.7/v5 B300 (267.7 GiB usable): checkpoint all 32 layers in Stage 2 (~215-225 GiB peak w/ AdamW states
                    # + persist_gate_sort_cache; every=2 exceeds 268 GiB because 16 uncheckpointed layers hold ~140 GiB of activations)
ce_chunk = 1024 # 4.7: custom ChunkedKLCE computes exact gradients in 1 pass (zero recomputation, ~4 GB transient at 1024)
use_cuda_ext = True # 4.7: inline CUDA C++ extension (shared-mem LUT nearest_cand, O(N) radix unit_select, dirty-tracked
                    # shared-mem gate sort); automatically falls back to Triton/PyTorch if nvcc/toolchain unavailable
persist_gate_sort_cache = True # 4.7: keep sorted gate tables resident in VRAM (~22.5 GB across 32 layers) and re-sort
                               # only rows mutated by update_gates / depreciate (eliminates 4.8B sorts/step)
pot_cand_interval = 1 # 4.7: recompute donor top-k candidate features every N steps (1 = exact; 4-8 saves extra ~0.5-0.8 s/step)
async_data_prefetch = True # 4.7: prefetch next FineWeb-Edu batch on a background thread (checkpoint-resume exact)
ctx_chunk = 1024 # flagged query rows per head computed at once by HeadMixContext
train_log_interval = 100 # print the mean training-step loss every this many steps
log_step_speed = True # 4.7: print step speed (s/step over last 10 steps, run avg, and VRAM) every 10 steps
gen_mode = 'raw' # 'raw': continue gen_prompt as plain text; 'chat': chat template with enable_thinking=False
gen_prompt = 'The most important idea in the history of science is'
gen_tokens = 200
gen_temperature = 0.7 # Qwen's recommended non-thinking sampling
gen_top_p = 0.8
gen_top_k = 20
gen_state_stream = 0 # per-sequence gates: generation uses this training stream's gate state (read-only)
gen_kv_cache = True
gen_kv_refill = block_size // 2
gen_kv_check = 8
gate_slots = 512 # how many accepted input values (gate values) each neuron can hold
torch._dynamo.config.recompile_limit = max(8, gate_slots + 2)
nmda_slots = 512 # how many retained significant values each neuron can hold
gate_eps = 0.125 # tolerance for a gate value to count as aligned with an input value (in units of the feature's spread)
pot_eps = 2e-5
pot_cand_low, pot_cand_high = 512, 3072 # range of the random per-neuron candidate feature count (like depot_low, depot_high)
pot_cand = pot_cand_low if pot_cand_low == pot_cand_high else (pot_cand_low, pot_cand_high)
pot_eps_cand = (pot_eps * 4096 / pot_cand_low if pot_cand_low == pot_cand_high
                else (pot_eps * 4096 / pot_cand_high, pot_eps * 4096 / pot_cand_low)) # (reported and recorded; GatedLinear.forward uses each neuron's own pot_cand and in_features)
nmda_adam_betas = (0.9, 0.999)
nmda_adam_eps = 1e-8
general_frac = 0.5 # fraction of neurons that are "general" and process all of the inputs
init_general_from_orig = True
init_cal_batches = 6 # streaming training batches (~49k tokens at B=8, T=1024) for unit scoring & linear2 ridge solve
init_ridge_rel = 1e-4 # ridge penalty = init_ridge_rel * mean(diag(H^T H))
init_general_freeze_steps = 100 # freeze general weights during the first N distill steps while gates fill (0 = off)
gated_gain = 28
gated_open_slots = 36.0
gated_gain_learnable = False
eval_gated_ablation = True # each distillation eval also measures the error with the gated units zeroed (one more eval pass)
gated_kernel = 'fused'
frozen_gated_kernel = None
frozen_bf16_gemm = True
compact_frozen = False
fused_near_exact = False
event_cache_frozen = False
if gated_kernel not in ('scan', 'fused', 'event'):
    raise ValueError(f"gated_kernel must be 'scan', 'fused' or 'event', got {gated_kernel!r}")
if frozen_gated_kernel is not None and frozen_gated_kernel not in ('scan', 'fused', 'event'):
    raise ValueError(f"frozen_gated_kernel must be None, 'scan', 'fused' or 'event', got {frozen_gated_kernel!r}")
if not isinstance(nmda_live_cadence, int) or nmda_live_cadence < 0:
    raise ValueError(f'nmda_live_cadence must be a non-negative integer, got {nmda_live_cadence!r}')
if not (isinstance(pot_cand_low, int) and isinstance(pot_cand_high, int) and 1 <= pot_cand_low <= pot_cand_high):
    raise ValueError(f'pot_cand_low/high must be ints with 1 <= pot_cand_low <= pot_cand_high, got {(pot_cand_low, pot_cand_high)!r}')
unit_sparse = True
unit_min_open = 1 # first-open slots (gate row + up row) a gated unit needs on a token to be active
unit_active_frac = 'auto'
unit_cats_target = 0.12
unit_active_grid = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70, 0.80, 0.90, 1.0)
_LEGACY_UNIT_ACTIVE_FRAC = {3: 0.3, 7: 0.5, 11: 0.5, 15: 0.45, 19: 0.45, 23: 0.4, 27: 0.3, 31: 0.15}
unit_rank = 'gate' # 9B3.8: the proposal's default (was 'h' in 9B3.7)
unit_scope = 'gated' # v5.1 Option A: general half always active; gated units compete ONLY against gated units in k-WTA
sparse_linear2 = False # with unit_sparse: block-dispatched linear2 (False: dense linear2 on the masked h)
sparse_block = 256 # gated units per linear2 dispatch block
decode_sparse = True
decode_max_tokens = 8
eval_mask_off = True
if unit_sparse:
    distill_dir = 'SixEyes_9B5.1_sparse_distill' # v5.1 Option A output folder (leaves SixEyes_9Bv5_sparse_distill untouched)
    import_from_dirs = []
ste_temp = 1.0 # temperature of the surrogate gradient through the change threshold
depot_low, depot_high = 8, 16 # featurev4: range of the random per-neuron lifetime (in training steps) of a retained value
dep_base = 30 # default base threshold for gate depreciation
gate_update_interval = 2 # run gate depreciation every this many training steps
dexat_bias_init = 0.5  # initial weight of each exponential in the DEXAT equations
dexat_short_tau = 2.0 # initial short interval
dexat_long_tau = 20.0 # initial long interval
dexat_dev_init = 0.1 # initial deviation
dexat_base_quantile = 0.1
pot_ste_temp = 0.5
gate_min_fill = 16 # gate depreciation never removes a neuron's last gate_min_fill gate values
dep_ste_temp = 1.0 # temperature of the surrogate gradient through the depreciation threshold
tie_tol = 1e-6 # featurev7: a later gate slot must be closer by more than this to beat an earlier one
near_band = 1e-5 # featurev7: a gate_eps test counts as "near the threshold" when the distance is within this of gate_eps
pot_per_step = 64
# ---- prod: manual runtime hyperparameter overrides (None = use trained checkpoint parameters) ----
dexat_dev = None                 # float or None: manually override DEXAT deviation (flagging + depreciation)
dexat_bias = None                # float or None: manually override DEXAT bias1/bias2 & dep_s_bias/dep_l_bias
dexat_short_tau_override = None  # float (> 0) or None: manually override DEXAT short tau (flagging interval1 + dep_s_int)
dep_base_override = None         # float or None: manually override dep_base at runtime
_DEFAULT_RUNTIME_HYPERPARAMS = {
    'pot_per_step': int(pot_per_step),
    'dexat_dev': None,
    'dexat_bias': None,
    'dexat_short_tau': None,
    'dep_base': float(dep_base),
    'depot_low': int(depot_low),
    'depot_high': int(depot_high),
    'gen_temperature': float(gen_temperature),
}

def effective_dep_base():
    return float(dep_base if dep_base_override is None else dep_base_override)

def _iter_loaded_branches(slots=None):
    if slots is None:
        return []
    items = slots.values() if isinstance(slots, dict) else slots
    out = []
    for item in items:
        br = getattr(item, 'branch', item)
        if br is not None and hasattr(br, 'linear1') and hasattr(br, 'dexat'):
            out.append(br)
    return out

def _trained_dexat_stats(slots=None):
    branches = _iter_loaded_branches(slots)
    if not branches:
        return {
            'dexat_dev': float(dexat_dev_init),
            'dexat_bias': float(dexat_bias_init),
            'dexat_short_tau': float(dexat_short_tau),
        }
    devs, biases, taus = [], [], []
    with torch.no_grad():
        for br in branches:
            devs.append(float(br.dexat.deviation.detach().float().mean().item()))
            biases.append(0.5 * float(br.dexat.bias1.detach().float().mean().item() + br.dexat.bias2.detach().float().mean().item()))
            taus.append(float(F.softplus(br.dexat.interval1.detach().float()).mean().item()))
    return {
        'dexat_dev': round(sum(devs) / len(devs), 4),
        'dexat_bias': round(sum(biases) / len(biases), 4),
        'dexat_short_tau': round(sum(taus) / len(taus), 4),
    }

def get_runtime_hyperparams(slots=None):
    return {
        'pot_per_step': int(pot_per_step),
        'dexat_dev': None if dexat_dev is None else float(dexat_dev),
        'dexat_bias': None if dexat_bias is None else float(dexat_bias),
        'dexat_short_tau': None if dexat_short_tau_override is None else float(dexat_short_tau_override),
        'dep_base': effective_dep_base(),
        'depot_low': int(depot_low),
        'depot_high': int(depot_high),
        'gen_temperature': float(gen_temperature),
        'trained_defaults': _trained_dexat_stats(slots),
        'defaults': dict(_DEFAULT_RUNTIME_HYPERPARAMS),
    }

@torch.no_grad()
def set_runtime_hyperparams(slots=None, **kwargs):
    global pot_per_step, dexat_dev, dexat_bias, dexat_short_tau_override
    global dep_base, dep_base_override, depot_low, depot_high, gen_temperature
    branches = _iter_loaded_branches(slots)

    if 'pot_per_step' in kwargs and kwargs['pot_per_step'] is not None:
        val = int(kwargs['pot_per_step'])
        if not 1 <= val <= 512:
            raise ValueError(f'pot_per_step must be in [1, 512], got {val}')
        pot_per_step = val
        for br in branches:
            if '_orig_pot_per_step' not in br.linear1.__dict__:
                br.linear1.__dict__['_orig_pot_per_step'] = int(br.linear1.pot_per_step)
            br.linear1.pot_per_step = val

    if 'dexat_dev' in kwargs:
        v = kwargs['dexat_dev']
        if v is None:
            dexat_dev = None
        else:
            vf = float(v)
            if not math.isfinite(vf):
                raise ValueError(f'dexat_dev must be finite, got {v!r}')
            dexat_dev = vf

    if 'dexat_bias' in kwargs:
        v = kwargs['dexat_bias']
        if v is None:
            dexat_bias = None
        else:
            vf = float(v)
            if not math.isfinite(vf):
                raise ValueError(f'dexat_bias must be finite, got {v!r}')
            dexat_bias = vf

    if 'dexat_short_tau' in kwargs:
        v = kwargs['dexat_short_tau']
        if v is None:
            dexat_short_tau_override = None
        else:
            vf = float(v)
            if not (math.isfinite(vf) and vf > 0.0):
                raise ValueError(f'dexat_short_tau must be > 0, got {v!r}')
            dexat_short_tau_override = vf

    if 'dep_base' in kwargs and kwargs['dep_base'] is not None:
        vf = float(kwargs['dep_base'])
        if not (math.isfinite(vf) and vf >= 1.0):
            raise ValueError(f'dep_base must be >= 1.0, got {vf!r}')
        dep_base = vf
        dep_base_override = vf

    new_low = depot_low if ('depot_low' not in kwargs or kwargs['depot_low'] is None) else int(kwargs['depot_low'])
    new_high = depot_high if ('depot_high' not in kwargs or kwargs['depot_high'] is None) else int(kwargs['depot_high'])
    if 'depot_low' in kwargs or 'depot_high' in kwargs:
        if new_low < 1 or new_high < new_low or new_high > 4096:
            raise ValueError(f'depot_low/depot_high must satisfy 1 <= depot_low <= depot_high <= 4096, got ({new_low}, {new_high})')
        depot_low, depot_high = new_low, new_high
        for br in branches:
            if '_orig_interval1' not in br.__dict__:
                br.__dict__['_orig_interval1'] = br.interval1.detach().clone()
            orig = br.__dict__['_orig_interval1'].to(br.interval1.device)
            if new_low == new_high:
                br.interval1.fill_(new_low)
            else:
                omin = float(orig.min().item()) if orig.numel() > 0 else float(new_low)
                omax = float(orig.max().item()) if orig.numel() > 0 else float(new_high)
                if omax > omin:
                    u = (orig.float() - omin) / (omax - omin)
                    mapped = torch.round(new_low + u * (new_high - new_low)).clamp(new_low, new_high).to(br.interval1.dtype)
                    br.interval1.copy_(mapped)
                else:
                    gen = torch.Generator(device='cpu').manual_seed(1337 + int(br.__dict__.get('layer_idx', 0)))
                    sampled = torch.randint(new_low, new_high + 1, br.interval1.shape, generator=gen, dtype=br.interval1.dtype)
                    br.interval1.copy_(sampled.to(br.interval1.device))
            if new_high > 255 and br.nmda_age1.dtype == torch.uint8:
                br.nmda_age1 = br.nmda_age1.to(torch.int16)

    if 'gen_temperature' in kwargs and kwargs['gen_temperature'] is not None:
        vf = float(kwargs['gen_temperature'])
        if not (math.isfinite(vf) and 0.0 <= vf <= 5.0):
            raise ValueError(f'gen_temperature must be in [0.0, 5.0], got {vf!r}')
        gen_temperature = vf

    return get_runtime_hyperparams(slots)

@torch.no_grad()
def reset_runtime_hyperparams(slots=None):
    global pot_per_step, dexat_dev, dexat_bias, dexat_short_tau_override
    global dep_base, dep_base_override, depot_low, depot_high, gen_temperature
    pot_per_step = int(_DEFAULT_RUNTIME_HYPERPARAMS['pot_per_step'])
    dexat_dev = None
    dexat_bias = None
    dexat_short_tau_override = None
    dep_base = float(_DEFAULT_RUNTIME_HYPERPARAMS['dep_base'])
    dep_base_override = None
    depot_low = int(_DEFAULT_RUNTIME_HYPERPARAMS['depot_low'])
    depot_high = int(_DEFAULT_RUNTIME_HYPERPARAMS['depot_high'])
    gen_temperature = float(_DEFAULT_RUNTIME_HYPERPARAMS['gen_temperature'])
    for br in _iter_loaded_branches(slots):
        br.linear1.__dict__.pop('_orig_pot_per_step', None)
        br.linear1.pot_per_step = pot_per_step
        if '_orig_interval1' in br.__dict__:
            br.interval1.copy_(br.__dict__.pop('_orig_interval1').to(br.interval1.device))
    return get_runtime_hyperparams(slots)

use_rate = None
use_ref_batch = 64
use_ref_block = 32
# -------------------------------------------------

torch.manual_seed(seed)

# ---- 4.7: inline CUDA C++ extension (shared-mem LUT nearest_cand, O(N) radix unit_select, dirty-tracked gate sort) ----
_SIXEYES_CUDA_EXT = None
_SIXEYES_CUDA_TRIED = False

_SIXEYES_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <climits>

namespace {

__device__ __forceinline__ int lut_bin(float x, float v_min, float inv_step) {
    float t = (x - v_min) * inv_step;
    int b = (int)floorf(t);
    return b < 0 ? 0 : (b > 255 ? 255 : b);
}

template <typename CAND_T, typename MS_T>
__global__ void nearest_cand_batched_kernel_cuda(
    const float* __restrict__ xt,       // (I, N_tot)
    const int32_t* __restrict__ off,    // (S + 1,)
    const CAND_T* __restrict__ cand,    // (G, M)
    const int32_t* __restrict__ clen,   // (G,)
    const float* __restrict__ sv,       // (S * G, Kc)
    const MS_T* __restrict__ ms,        // (S * G, Kc)
    const int32_t* __restrict__ fill,   // (S * G,)
    int64_t* __restrict__ slot_out,     // (G, N_tot)
    int64_t* __restrict__ near_out,     // (G, N_tot)
    int64_t N_tot, int64_t G, int64_t M, int32_t Kc
) {
    extern __shared__ char smem[];
    float* s_sv = reinterpret_cast<float*>(smem);
    int32_t* s_ms = reinterpret_cast<int32_t*>(s_sv + Kc);
    int32_t* s_cand = s_ms + Kc;
    uint16_t* s_lo = reinterpret_cast<uint16_t*>(s_cand + 64);

    const int64_t sg = (int64_t)blockIdx.x;
    const int64_t s_idx = sg / G;
    const int64_t g = sg % G;
    const int32_t t_start = off[s_idx];
    const int32_t t_end = off[s_idx + 1];
    const int32_t na_s = t_end - t_start;
    const int32_t t_base = (int32_t)blockIdx.y * (int32_t)blockDim.x;
    if (t_base >= na_s) return;

    const int32_t tid = (int32_t)threadIdx.x;
    const int32_t t_loc = t_base + tid;
    const bool tm = (t_loc < na_s);
    const int64_t t_glob = tm ? (int64_t)(t_start + t_loc) : (int64_t)0;
    const int64_t out_off = g * N_tot + t_glob;

    int32_t nu = fill[sg];
    if (nu < 0) nu = 0;
    if (nu > Kc) nu = Kc;
    int32_t mg = clen[g];
    if (mg < 0) mg = 0;
    if (mg > (int32_t)M) mg = (int32_t)M;

    if (nu == 0 || mg == 0) {
        if (tm) {
            slot_out[out_off] = 0;
            near_out[out_off] = 0;
        }
        return;
    }

    const int64_t srow = sg * (int64_t)Kc;
    for (int32_t i = tid; i < Kc; i += (int32_t)blockDim.x) {
        s_sv[i] = sv[srow + i];
        s_ms[i] = (int32_t)ms[srow + i];
    }
    __syncthreads();

    const float v_min = s_sv[0];
    const float v_max = s_sv[nu - 1];
    const double dspan = (double)v_max - (double)v_min;
    const float inv_step = (dspan > 0.0 && isfinite(dspan)) ? (float)(256.0 / dspan) : 0.0f;
    const bool use_lut = (nu > 8) && isfinite(v_min) && isfinite(v_max)
                         && isfinite(inv_step) && (inv_step > 0.0f)
                         && isfinite((v_max - v_min) * inv_step);
    if (use_lut) {
        if (tid == 0) {
            s_lo[0] = 0;
            s_lo[256] = (uint16_t)nu;
        }
        for (int32_t b = tid + 1; b < 256; b += (int32_t)blockDim.x) {
            int32_t lo = 0, hi = nu;
            while (lo < hi) {
                int32_t mid = (lo + hi) >> 1;
                if (lut_bin(s_sv[mid], v_min, inv_step) < b) lo = mid + 1;
                else hi = mid;
            }
            s_lo[b] = (uint16_t)lo;
        }
        __syncthreads();
    }

    float best_d = INFINITY;
    int32_t best_s = Kc;
    int32_t best_j = 0;
    bool seen_nan = false;

    const int64_t crow = g * M;
    for (int32_t j0 = 0; j0 < mg; j0 += 64) {
        const int32_t tile = (mg - j0 < 64) ? (mg - j0) : 64;
        for (int32_t j_t = tid; j_t < tile; j_t += (int32_t)blockDim.x) {
            s_cand[j_t] = (int32_t)cand[crow + j0 + j_t];
        }
        __syncthreads();

        if (tm) {
            for (int32_t jj = 0; jj < tile; ++jj) {
                const int32_t j = j0 + jj;
                const int64_t f = (int64_t)s_cand[jj];
                const float v = xt[f * N_tot + t_glob];
                if (isnan(v)) {
                    seen_nan = true;
                    continue;
                }
                if (use_lut && isfinite(v)) {
                    if (v <= v_min) {
                        const float d = fabsf(v_min - v);
                        if (d <= best_d) {
                            const int32_t s = s_ms[0];
                            if (d < best_d || (d == best_d && s < best_s)) {
                                best_d = d; best_s = s; best_j = j;
                            }
                        }
                        continue;
                    }
                    if (v > v_max) {
                        const float d = fabsf(v_max - v);
                        if (d <= best_d) {
                            const int32_t s = s_ms[nu - 1];
                            if (d < best_d || (d == best_d && s < best_s)) {
                                best_d = d; best_s = s; best_j = j;
                            }
                        }
                        continue;
                    }
                    const int b = lut_bin(v, v_min, inv_step);
                    int32_t lo = (int32_t)s_lo[b];
                    int32_t hi = (int32_t)s_lo[b + 1];
                    while (lo < hi) {
                        int32_t mid = (lo + hi) >> 1;
                        if (!(s_sv[mid] >= v)) lo = mid + 1;
                        else hi = mid;
                    }
                    const float d_lo = (lo > 0) ? fabsf(s_sv[lo - 1] - v) : INFINITY;
                    const float d_hi = (lo < nu) ? fabsf(s_sv[lo] - v) : INFINITY;
                    const float d = (d_lo < d_hi) ? d_lo : d_hi;
                    if (d <= best_d) {
                        int32_t s;
                        if (d_lo < d_hi) s = s_ms[lo - 1];
                        else if (d_hi < d_lo) s = s_ms[lo];
                        else {
                            const int32_t sl = s_ms[lo > 0 ? lo - 1 : 0];
                            const int32_t sh = s_ms[lo < Kc ? lo : Kc - 1];
                            s = (sl < sh) ? sl : sh;
                        }
                        if (d < best_d || (d == best_d && s < best_s)) {
                            best_d = d; best_s = s; best_j = j;
                        }
                    }
                } else {
                    int32_t lo = 0, hi = Kc;
                    while (lo < hi) {
                        int32_t mid = lo + ((hi - lo) >> 1);
                        float mv = s_sv[mid < Kc ? mid : Kc - 1];
                        if (!(mv >= v)) lo = mid + 1;
                        else hi = mid;
                    }
                    const int32_t c_lo = (lo > 0) ? (lo - 1) : 0;
                    const int32_t c_hi = (lo < Kc) ? lo : (Kc - 1);
                    const float d_lo = (lo > 0) ? fabsf(s_sv[c_lo] - v) : INFINITY;
                    const float d_hi = (lo < nu) ? fabsf(s_sv[c_hi] - v) : INFINITY;
                    const bool nan_d = isnan(d_lo) || isnan(d_hi);
                    if (nan_d) {
                        seen_nan = true;
                        continue;
                    }
                    const float d = (d_lo < d_hi) ? d_lo : d_hi;
                    if (d <= best_d) {
                        const int32_t sl = s_ms[c_lo];
                        const int32_t sh = s_ms[c_hi];
                        const int32_t s = (d_lo < d_hi) ? sl : ((d_hi < d_lo) ? sh : (sl < sh ? sl : sh));
                        if (d < best_d || (d == best_d && s < best_s)) {
                            best_d = d; best_s = s; best_j = j;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (tm) {
        const int32_t slot = seen_nan ? (Kc - 1) : (best_s < Kc ? best_s : Kc - 1);
        const int32_t jj = seen_nan ? (mg - 1) : (best_j < mg ? best_j : mg - 1);
        slot_out[out_off] = (int64_t)slot;
        near_out[out_off] = (int64_t)cand[crow + jj];
    }
}

__device__ __forceinline__ uint32_t f32_to_sortable_key(float x) {
    if (isnan(x)) return 0xFFFFFFFFu;
    if (x == 0.0f) x = 0.0f;
    uint32_t u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ uint32_t block_excl_scan_256(uint32_t val, uint32_t* s_warp, uint32_t* s_total) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    uint32_t x = val;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t y = __shfl_up_sync(0xFFFFFFFFu, x, off);
        if (lane >= off) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        uint32_t w = (lane < 8) ? s_warp[lane] : 0u;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            uint32_t y = __shfl_up_sync(0xFFFFFFFFu, w, off);
            if (lane >= off) w += y;
        }
        if (lane < 8) s_warp[lane] = w;
        if (lane == 7 && s_total != nullptr) *s_total = w;
    }
    __syncthreads();
    const uint32_t warp_excl = (warp > 0) ? s_warp[warp - 1] : 0u;
    return warp_excl + x - val;
}

__global__ void unit_select_radix_kernel(
    const float* __restrict__ score,  // (N, inter)
    bool* __restrict__ active,        // (N, inter)
    int64_t inter, uint32_t kk
) {
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_warp[8];
    __shared__ int32_t s_found_bin;
    __shared__ uint32_t s_found_above;
    __shared__ uint32_t s_block_eq;

    const int64_t row_idx = (int64_t)blockIdx.x;
    const float* row = score + row_idx * inter;
    bool* out = active + row_idx * inter;
    const int tid = (int)threadIdx.x;

    uint32_t rem = kk;
    uint32_t prefix = 0u;
    uint32_t tau_key = 0u;
    bool has_ties = false;

    // Pass 1: bits [31:21] (2048 bins)
    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();
    for (int64_t u = tid; u < inter; u += 256) {
        uint32_t key = f32_to_sortable_key(row[u]);
        atomicAdd(&s_hist[key >> 21], 1u);
    }
    __syncthreads();
    {
        uint32_t my_sum = 0u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) my_sum += s_hist[2047 - (tid * 8 + i)];
        uint32_t excl = block_excl_scan_256(my_sum, s_warp, nullptr);
        if (excl < rem && excl + my_sum >= rem) {
            uint32_t acc = excl;
            for (int i = 0; i < 8; ++i) {
                int b = 2047 - (tid * 8 + i);
                uint32_t c = s_hist[b];
                if (acc + c >= rem) { s_found_bin = b; s_found_above = acc; break; }
                acc += c;
            }
        }
        __syncthreads();
    }
    int32_t b1 = s_found_bin;
    rem -= s_found_above;
    uint32_t cnt1 = s_hist[b1];
    prefix = ((uint32_t)b1) << 21;
    bool done = (cnt1 == rem);
    if (done) {
        tau_key = prefix;
        has_ties = false;
    }

    // Pass 2: bits [20:10] (2048 bins)
    if (!done) {
        __syncthreads();
        for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
        __syncthreads();
        for (int64_t u = tid; u < inter; u += 256) {
            uint32_t key = f32_to_sortable_key(row[u]);
            if ((key & 0xFFE00000u) == prefix) {
                atomicAdd(&s_hist[(key >> 10) & 0x7FFu], 1u);
            }
        }
        __syncthreads();
        {
            uint32_t my_sum = 0u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) my_sum += s_hist[2047 - (tid * 8 + i)];
            uint32_t excl = block_excl_scan_256(my_sum, s_warp, nullptr);
            if (excl < rem && excl + my_sum >= rem) {
                uint32_t acc = excl;
                for (int i = 0; i < 8; ++i) {
                    int b = 2047 - (tid * 8 + i);
                    uint32_t c = s_hist[b];
                    if (acc + c >= rem) { s_found_bin = b; s_found_above = acc; break; }
                    acc += c;
                }
            }
            __syncthreads();
        }
        int32_t b2 = s_found_bin;
        rem -= s_found_above;
        uint32_t cnt2 = s_hist[b2];
        prefix |= ((uint32_t)b2) << 10;
        done = (cnt2 == rem);
        if (done) {
            tau_key = prefix;
            has_ties = false;
        }
    }

    // Pass 3: bits [9:0] (1024 bins)
    if (!done) {
        __syncthreads();
        for (int i = tid; i < 1024; i += 256) s_hist[i] = 0u;
        __syncthreads();
        for (int64_t u = tid; u < inter; u += 256) {
            uint32_t key = f32_to_sortable_key(row[u]);
            if ((key & 0xFFFFFC00u) == prefix) {
                atomicAdd(&s_hist[key & 0x3FFu], 1u);
            }
        }
        __syncthreads();
        {
            uint32_t my_sum = 0u;
            #pragma unroll
            for (int i = 0; i < 4; ++i) my_sum += s_hist[1023 - (tid * 4 + i)];
            uint32_t excl = block_excl_scan_256(my_sum, s_warp, nullptr);
            if (excl < rem && excl + my_sum >= rem) {
                uint32_t acc = excl;
                for (int i = 0; i < 4; ++i) {
                    int b = 1023 - (tid * 4 + i);
                    uint32_t c = s_hist[b];
                    if (acc + c >= rem) { s_found_bin = b; s_found_above = acc; break; }
                    acc += c;
                }
            }
            __syncthreads();
        }
        int32_t b3 = s_found_bin;
        rem -= s_found_above;
        uint32_t cnt3 = s_hist[b3];
        tau_key = prefix | (uint32_t)b3;
        has_ties = (cnt3 > rem);
    }

    // Final write pass (100% coalesced, exact tie-breaking by ascending u)
    if (!has_ties) {
        for (int64_t u = tid; u < inter; u += 256) {
            float val = row[u];
            uint32_t key = f32_to_sortable_key(val);
            out[u] = (key >= tau_key) && (val >= 0.0f);
        }
    } else {
        uint32_t tie_offset = 0u;
        for (int64_t base = 0; base < inter; base += 256) {
            int64_t u = base + tid;
            bool in_b = (u < inter);
            float val = in_b ? row[u] : -1.0f;
            uint32_t key = in_b ? f32_to_sortable_key(val) : 0u;
            uint32_t is_eq = (in_b && (key == tau_key)) ? 1u : 0u;
            __syncthreads();
            uint32_t excl_eq = block_excl_scan_256(is_eq, s_warp, &s_block_eq);
            if (in_b) {
                bool win = (key > tau_key) || (is_eq && (tie_offset + excl_eq < rem));
                out[u] = win && (val >= 0.0f);
            }
            tie_offset += s_block_eq;
        }
    }
}

__device__ __forceinline__ bool less_val_ord(float va, int32_t ka, float vb, int32_t kb) {
    bool na = isnan(va), nb = isnan(vb);
    if (na != nb) return !na;
    if (na) return ka < kb;
    if (va != vb) return va < vb;
    return ka < kb;
}

__device__ __forceinline__ bool less_feat_val_ord(
    int32_t fa, float va, int32_t ka,
    int32_t fb, float vb, int32_t kb
) {
    if (fa != fb) return fa < fb;
    return less_val_ord(va, ka, vb, kb);
}

template <typename FILL_T, typename FEAT_T, typename ORD_T, typename MS_T>
__global__ void dirty_sort_gates_kernel_cuda(
    const float* __restrict__ gates,    // (R, K)
    const FILL_T* __restrict__ fill,    // (R,)
    const FEAT_T* __restrict__ feat,    // (R, K)
    bool* __restrict__ dirty,           // (R,)
    float* __restrict__ gv_s,           // (R, K)
    FEAT_T* __restrict__ fs_s,          // (R, K)
    ORD_T* __restrict__ ord_s,          // (R, K)
    int32_t* __restrict__ fill_s,       // (R,)
    float* __restrict__ sv,             // (R, K)
    MS_T* __restrict__ ms,              // (R, K)
    int32_t K, int32_t KP, int32_t I
) {
    const int64_t r = (int64_t)blockIdx.x;
    if (!dirty[r]) return;

    extern __shared__ char smem[];
    float* s_val = reinterpret_cast<float*>(smem);
    int32_t* s_feat = reinterpret_cast<int32_t*>(s_val + KP);
    int32_t* s_ord = s_feat + KP;
    int32_t* s_h0 = s_ord + KP;
    int32_t* s_h1 = s_h0 + KP;

    const int32_t tid = (int32_t)threadIdx.x;
    const int32_t half = KP >> 1;
    const int64_t row_off = r * (int64_t)K;
    int32_t fg = (int32_t)fill[r];
    if (fg < 0) fg = 0;
    if (fg > K) fg = K;

    // Load 2 elements per thread
    for (int32_t pass = 0; pass < 2; ++pass) {
        int32_t idx = tid + pass * half;
        if (idx < K) {
            float v = (idx < fg) ? gates[row_off + idx] : INFINITY;
            int32_t ft = (idx < fg && v < INFINITY) ? (int32_t)feat[row_off + idx] : I;
            s_val[idx] = v;
            s_feat[idx] = ft;
            s_ord[idx] = idx;
        } else {
            s_val[idx] = NAN;
            s_feat[idx] = I + 1;
            s_ord[idx] = idx;
        }
    }
    __syncthreads();

    // Sort 1: by (val, orig_slot) -> sv, ms
    for (int32_t size = 2; size <= KP; size <<= 1) {
        for (int32_t stride = size >> 1; stride > 0; stride >>= 1) {
            int32_t pos = 2 * tid - (tid & (stride - 1));
            int32_t partner = pos | stride;
            bool asc = ((pos & size) == 0);
            float va = s_val[pos], vb = s_val[partner];
            int32_t ka = s_ord[pos], kb = s_ord[partner];
            bool swap = asc ? less_val_ord(vb, kb, va, ka) : less_val_ord(va, ka, vb, kb);
            if (swap) {
                int32_t fa = s_feat[pos], fb = s_feat[partner];
                s_val[pos] = vb; s_val[partner] = va;
                s_ord[pos] = kb; s_ord[partner] = ka;
                s_feat[pos] = fb; s_feat[partner] = fa;
            }
            __syncthreads();
        }
    }

    // Compute run-head index for ms via Hillis-Steele inclusive max-scan
    for (int32_t pass = 0; pass < 2; ++pass) {
        int32_t idx = tid + pass * half;
        bool is_head = (idx == 0) || (idx >= K) || !(s_val[idx] == s_val[idx - 1]);
        s_h0[idx] = is_head ? idx : 0;
    }
    __syncthreads();
    int32_t* h_src = s_h0;
    int32_t* h_dst = s_h1;
    for (int32_t off = 1; off < KP; off <<= 1) {
        for (int32_t pass = 0; pass < 2; ++pass) {
            int32_t idx = tid + pass * half;
            int32_t cur = h_src[idx];
            if (idx >= off) {
                int32_t prev = h_src[idx - off];
                if (prev > cur) cur = prev;
            }
            h_dst[idx] = cur;
        }
        __syncthreads();
        int32_t* tmp = h_src; h_src = h_dst; h_dst = tmp;
    }
    for (int32_t pass = 0; pass < 2; ++pass) {
        int32_t idx = tid + pass * half;
        if (idx < K) {
            sv[row_off + idx] = s_val[idx];
            ms[row_off + idx] = (MS_T)s_ord[h_src[idx]];
        }
    }
    __syncthreads();

    // Sort 2: by (feat, val, orig_slot) -> gv_s, fs_s, ord_s, fill_s
    for (int32_t size = 2; size <= KP; size <<= 1) {
        for (int32_t stride = size >> 1; stride > 0; stride >>= 1) {
            int32_t pos = 2 * tid - (tid & (stride - 1));
            int32_t partner = pos | stride;
            bool asc = ((pos & size) == 0);
            int32_t fa = s_feat[pos], fb = s_feat[partner];
            float va = s_val[pos], vb = s_val[partner];
            int32_t ka = s_ord[pos], kb = s_ord[partner];
            bool swap = asc
                ? less_feat_val_ord(fb, vb, kb, fa, va, ka)
                : less_feat_val_ord(fa, va, ka, fb, vb, kb);
            if (swap) {
                s_feat[pos] = fb; s_feat[partner] = fa;
                s_val[pos] = vb; s_val[partner] = va;
                s_ord[pos] = kb; s_ord[partner] = ka;
            }
            __syncthreads();
        }
    }

    for (int32_t pass = 0; pass < 2; ++pass) {
        int32_t idx = tid + pass * half;
        if (idx < K) {
            gv_s[row_off + idx] = s_val[idx];
            fs_s[row_off + idx] = (FEAT_T)s_feat[idx];
            ord_s[row_off + idx] = (ORD_T)s_ord[idx];
            if (s_feat[idx] < I && (idx == K - 1 || s_feat[idx + 1] >= I)) {
                fill_s[r] = idx + 1;
            }
        }
    }
    if (tid == 0) {
        if (K == 0 || s_feat[0] >= I) fill_s[r] = 0;
        dirty[r] = false;
    }
}

} // namespace

std::vector<torch::Tensor> nearest_cand_batched_cuda(
    torch::Tensor xt, torch::Tensor off, torch::Tensor cand, torch::Tensor clen,
    torch::Tensor sv, torch::Tensor ms, torch::Tensor fill, int64_t max_na
) {
    TORCH_CHECK(xt.is_cuda() && xt.dtype() == torch::kFloat32 && xt.is_contiguous());
    const at::cuda::CUDAGuard device_guard(xt.device());
    TORCH_CHECK(off.is_cuda() && off.device() == xt.device() && off.dtype() == torch::kInt32 && off.is_contiguous());
    TORCH_CHECK(cand.is_cuda() && cand.device() == xt.device() && cand.is_contiguous());
    TORCH_CHECK(clen.is_cuda() && clen.device() == xt.device() && clen.dtype() == torch::kInt32 && clen.is_contiguous());
    TORCH_CHECK(sv.is_cuda() && sv.device() == xt.device() && sv.dtype() == torch::kFloat32 && sv.is_contiguous());
    TORCH_CHECK(ms.is_cuda() && ms.device() == xt.device() && ms.is_contiguous());
    TORCH_CHECK(fill.is_cuda() && fill.device() == xt.device() && fill.dtype() == torch::kInt32 && fill.is_contiguous());

    const int64_t N_tot = xt.size(1);
    const int64_t G = cand.size(0);
    const int64_t M = cand.size(1);
    const int64_t SG = sv.size(0);
    const int32_t Kc = (int32_t)sv.size(1);
    TORCH_CHECK(Kc > 0 && Kc <= 1024, "nearest_cand_batched_cuda requires 1 <= Kc <= 1024");
    TORCH_CHECK(ms.sizes() == sv.sizes(), "nearest_cand_batched_cuda: ms shape mismatch");
    TORCH_CHECK(G == 0 || (SG % G == 0), "nearest_cand_batched_cuda: SG must be a multiple of G");
    const int64_t S = (G > 0) ? (SG / G) : 0;
    TORCH_CHECK(off.numel() >= S + 1 && clen.numel() >= G && fill.numel() >= SG,
                "nearest_cand_batched_cuda: shape mismatch on off/clen/fill");

    auto opts = torch::TensorOptions().dtype(torch::kInt64).device(xt.device());
    if (N_tot == 0 || G == 0 || SG == 0 || max_na <= 0) {
        return {torch::zeros({N_tot, G}, opts), torch::zeros({N_tot, G}, opts)};
    }
    auto slot_t = torch::empty({G, N_tot}, opts);
    auto near_t = torch::empty({G, N_tot}, opts);

    const int32_t BT = (max_na <= 64) ? 64 : 128;
    dim3 grid((unsigned int)SG, (unsigned int)((max_na + BT - 1) / BT));
    dim3 block((unsigned int)BT);
    size_t smem_bytes = (size_t)(2 * Kc + 64) * sizeof(int32_t) + 257 * sizeof(uint16_t);
    smem_bytes = (smem_bytes + 15) & ~((size_t)15);
    auto stream = at::cuda::getCurrentCUDAStream();

    auto launch_ms = [&](auto cand_tag) {
        using CAND_T = decltype(cand_tag);
        if (ms.scalar_type() == torch::kInt16) {
            nearest_cand_batched_kernel_cuda<CAND_T, int16_t><<<grid, block, smem_bytes, stream>>>(
                xt.data_ptr<float>(), off.data_ptr<int32_t>(), cand.data_ptr<CAND_T>(),
                clen.data_ptr<int32_t>(), sv.data_ptr<float>(), ms.data_ptr<int16_t>(),
                fill.data_ptr<int32_t>(), slot_t.data_ptr<int64_t>(), near_t.data_ptr<int64_t>(),
                N_tot, G, M, Kc);
        } else {
            TORCH_CHECK(ms.scalar_type() == torch::kInt32);
            nearest_cand_batched_kernel_cuda<CAND_T, int32_t><<<grid, block, smem_bytes, stream>>>(
                xt.data_ptr<float>(), off.data_ptr<int32_t>(), cand.data_ptr<CAND_T>(),
                clen.data_ptr<int32_t>(), sv.data_ptr<float>(), ms.data_ptr<int32_t>(),
                fill.data_ptr<int32_t>(), slot_t.data_ptr<int64_t>(), near_t.data_ptr<int64_t>(),
                N_tot, G, M, Kc);
        }
    };
    if (cand.scalar_type() == torch::kInt16) launch_ms(int16_t(0));
    else if (cand.scalar_type() == torch::kInt32) launch_ms(int32_t(0));
    else { TORCH_CHECK(cand.scalar_type() == torch::kInt64); launch_ms(int64_t(0)); }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {slot_t.t().contiguous(), near_t.t().contiguous()};
}

torch::Tensor unit_select_cuda(torch::Tensor score, int64_t kk) {
    TORCH_CHECK(score.is_cuda() && score.dtype() == torch::kFloat32 && score.is_contiguous() && score.dim() == 2);
    const at::cuda::CUDAGuard device_guard(score.device());
    const int64_t N = score.size(0);
    const int64_t inter = score.size(1);
    TORCH_CHECK(inter <= (int64_t)INT_MAX, "unit_select_cuda requires inter <= INT_MAX");
    if (N == 0 || inter == 0 || kk <= 0) {
        return torch::zeros({N, inter}, score.options().dtype(torch::kBool));
    }
    if (kk >= inter) {
        return score >= 0.0f;
    }
    auto active = torch::empty({N, inter}, score.options().dtype(torch::kBool));
    auto stream = at::cuda::getCurrentCUDAStream();
    unit_select_radix_kernel<<<(unsigned int)N, 256, 0, stream>>>(
        score.data_ptr<float>(), active.data_ptr<bool>(), inter, (uint32_t)kk);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return active;
}

void dirty_sort_gates_cuda(
    torch::Tensor gates, torch::Tensor fill, torch::Tensor feat, torch::Tensor dirty,
    torch::Tensor gv_s, torch::Tensor fs_s, torch::Tensor ord_s, torch::Tensor fill_s,
    torch::Tensor sv, torch::Tensor ms, int64_t I
) {
    TORCH_CHECK(gates.is_cuda() && gates.dtype() == torch::kFloat32 && gates.is_contiguous());
    const at::cuda::CUDAGuard device_guard(gates.device());
    auto dev = gates.device();
    TORCH_CHECK(dirty.is_cuda() && dirty.device() == dev && dirty.dtype() == torch::kBool && dirty.is_contiguous());
    TORCH_CHECK(fill.is_cuda() && fill.device() == dev && fill.is_contiguous() && feat.is_cuda() && feat.device() == dev && feat.is_contiguous());
    TORCH_CHECK(gv_s.is_cuda() && gv_s.device() == dev && gv_s.dtype() == torch::kFloat32 && gv_s.is_contiguous());
    TORCH_CHECK(fs_s.is_cuda() && fs_s.device() == dev && fs_s.is_contiguous());
    TORCH_CHECK(ord_s.is_cuda() && ord_s.device() == dev && ord_s.is_contiguous());
    TORCH_CHECK(fill_s.is_cuda() && fill_s.device() == dev && fill_s.dtype() == torch::kInt32 && fill_s.is_contiguous());
    TORCH_CHECK(sv.is_cuda() && sv.device() == dev && sv.dtype() == torch::kFloat32 && sv.is_contiguous());
    TORCH_CHECK(ms.is_cuda() && ms.device() == dev && ms.is_contiguous());
    const int64_t R = gates.size(0);
    const int32_t K = (int32_t)gates.size(1);
    if (R == 0 || K == 0) return;
    TORCH_CHECK(K <= 1024, "dirty_sort_gates_cuda requires K <= 1024");
    int32_t KP = 2;
    while (KP < K) KP <<= 1;
    const int32_t threads = KP >> 1;
    const size_t smem_bytes = (size_t)(5 * KP) * sizeof(int32_t);
    auto stream = at::cuda::getCurrentCUDAStream();

    bool f16 = (fill.scalar_type() == torch::kInt16);
    bool ft16 = (feat.scalar_type() == torch::kInt16);
    bool o16 = (ord_s.scalar_type() == torch::kInt16);
    bool m16 = (ms.scalar_type() == torch::kInt16);
    TORCH_CHECK(f16 || fill.scalar_type() == torch::kInt32);
    TORCH_CHECK(ft16 || feat.scalar_type() == torch::kInt32);
    TORCH_CHECK(o16 || ord_s.scalar_type() == torch::kInt32);
    TORCH_CHECK(m16 || ms.scalar_type() == torch::kInt32);
    TORCH_CHECK(fs_s.scalar_type() == feat.scalar_type());

    auto launch_ms = [&](auto fill_tag, auto feat_tag, auto ord_tag) {
        using FILL_T = decltype(fill_tag);
        using FEAT_T = decltype(feat_tag);
        using ORD_T = decltype(ord_tag);
        if (m16) {
            dirty_sort_gates_kernel_cuda<FILL_T, FEAT_T, ORD_T, int16_t><<<(unsigned int)R, (unsigned int)threads, smem_bytes, stream>>>(
                gates.data_ptr<float>(), fill.data_ptr<FILL_T>(), feat.data_ptr<FEAT_T>(),
                dirty.data_ptr<bool>(), gv_s.data_ptr<float>(), fs_s.data_ptr<FEAT_T>(),
                ord_s.data_ptr<ORD_T>(), fill_s.data_ptr<int32_t>(), sv.data_ptr<float>(),
                ms.data_ptr<int16_t>(), K, KP, (int32_t)I);
        } else {
            dirty_sort_gates_kernel_cuda<FILL_T, FEAT_T, ORD_T, int32_t><<<(unsigned int)R, (unsigned int)threads, smem_bytes, stream>>>(
                gates.data_ptr<float>(), fill.data_ptr<FILL_T>(), feat.data_ptr<FEAT_T>(),
                dirty.data_ptr<bool>(), gv_s.data_ptr<float>(), fs_s.data_ptr<FEAT_T>(),
                ord_s.data_ptr<ORD_T>(), fill_s.data_ptr<int32_t>(), sv.data_ptr<float>(),
                ms.data_ptr<int32_t>(), K, KP, (int32_t)I);
        }
    };
    auto launch_ord = [&](auto fill_tag, auto feat_tag) {
        if (o16) launch_ms(fill_tag, feat_tag, int16_t(0));
        else launch_ms(fill_tag, feat_tag, int32_t(0));
    };
    auto launch_feat = [&](auto fill_tag) {
        if (ft16) launch_ord(fill_tag, int16_t(0));
        else launch_ord(fill_tag, int32_t(0));
    };
    if (f16) launch_feat(int16_t(0));
    else launch_feat(int32_t(0));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""

def _get_sixeyes_cuda_ext():
    global _SIXEYES_CUDA_EXT, _SIXEYES_CUDA_TRIED
    if _SIXEYES_CUDA_TRIED:
        return _SIXEYES_CUDA_EXT
    _SIXEYES_CUDA_TRIED = True
    if not use_cuda_ext or not torch.cuda.is_available():
        return None
    try:
        from torch.utils.cpp_extension import load_inline
        _SIXEYES_CUDA_EXT = load_inline(
            name='sixeyes_47_cuda_ext',
            cpp_sources=[
                'std::vector<torch::Tensor> nearest_cand_batched_cuda('
                'torch::Tensor xt, torch::Tensor off, torch::Tensor cand, torch::Tensor clen,'
                'torch::Tensor sv, torch::Tensor ms, torch::Tensor fill, int64_t max_na);',
                'torch::Tensor unit_select_cuda(torch::Tensor score, int64_t kk);',
                'void dirty_sort_gates_cuda('
                'torch::Tensor gates, torch::Tensor fill, torch::Tensor feat, torch::Tensor dirty,'
                'torch::Tensor gv_s, torch::Tensor fs_s, torch::Tensor ord_s, torch::Tensor fill_s,'
                'torch::Tensor sv, torch::Tensor ms, int64_t I);',
            ],
            cuda_sources=[_SIXEYES_CUDA_SRC],
            functions=['nearest_cand_batched_cuda', 'unit_select_cuda', 'dirty_sort_gates_cuda'],
            extra_cuda_cflags=['-O3'],
            verbose=False,
        )
        print('4.7: compiled & loaded inline CUDA C++ extension (LUT nearest_cand, radix unit_select, dirty gate sort)')
    except Exception as e:
        print(f'4.7: inline CUDA C++ extension unavailable ({e}); falling back to Triton/PyTorch kernels')
        _SIXEYES_CUDA_EXT = None
    return _SIXEYES_CUDA_EXT

def use_required(n_flagged, n_tokens, steps):
    if use_rate is None:
        if torch.is_tensor(n_tokens):
            return (n_tokens.float() / (steps * use_ref_batch * use_ref_block)).clamp(min=1.0)
        return max(n_tokens / (steps * use_ref_batch * use_ref_block), 1.0)
    return (use_rate * n_flagged.float()).clamp(min=1.0)

def aligned(dist):
    return dist < gate_eps

near_stats = None

@torch.compile(dynamic=True)
def _near_counts(d, keep=None):
    if keep is not None:
        d = d.masked_fill(~keep, float('inf'))
    return torch.stack([((d - gate_eps).abs() < near_band).sum(), torch.isfinite(d).sum()]) # unoccupied slots are inf

@torch.no_grad()
def record_near(dist, keep=None):
    global near_stats
    counts = _near_counts(dist.detach(), keep)
    near_stats = counts if near_stats is None else near_stats + counts

def near_threshold_report():
    global near_stats
    if near_stats is None:
        return 'no gate tests yet'
    near, total = near_stats.tolist()
    near_stats = None
    return f'{near}/{total} gate tests within {near_band:g} of gate_eps ({near / max(total, 1):.2e})'

pot_stats = None

@torch.no_grad()
def record_pot(hard, general=None):
    global pot_stats
    if general is not None and hard.size(-1) == general.numel():
        g = ~general
        counts = torch.stack([(hard & g).sum(), g.sum() * hard[..., 0].numel()])
    else: # 9B4.1: hard is already gated-only (..., Gg)
        counts = torch.stack([hard.sum(), torch.tensor(hard.numel(), dtype=torch.int64, device=hard.device)])
    pot_stats = counts if pot_stats is None else pot_stats + counts

def pot_report():
    global pot_stats
    if pot_stats is None:
        return 'no potentiation tests yet'
    passed, total = pot_stats.tolist()
    pot_stats = None
    # 9B3: gated neurons are tested on their per-neuron pot_cand candidate features at pot_eps * I / pot_cand
    if pot_cand_low == pot_cand_high:
        cand_s = f'{pot_cand_low} candidate features'
        eps_s = f'{pot_eps * 4096 / pot_cand_low:g}'
    else:
        cand_s = f'{pot_cand_low}..{pot_cand_high} candidate features'
        eps_s = f'{pot_eps * 4096 / pot_cand_high:g}..{pot_eps * 4096 / pot_cand_low:g}'
    return (f'{passed}/{total} (flagged token, gated neuron) pairs within pot_eps_cand {eps_s} on their '
            f'{cand_s} ({passed / max(total, 1):.2e})')

# 9B3: running sums, over training, on (flagged token, gated neuron) pairs where term2 is applied: term1^2 (the gated
# input sum, before the bias), term2^2, the pair count, and the gated neurons' active NMDA values (sum, neuron count);
# term_report gives the term2 / term1 RMS ratio, to check that term2 no longer swamps the gated signal (report item 5)
term_stats = None

@torch.no_grad()
def record_terms(term1, term2, retain_tok, n_active, general=None):
    global term_stats
    if general is not None and retain_tok.size(-1) == general.numel():
        m = retain_tok & ~general
        counts = torch.stack([(term1.pow(2) * m).sum(), (term2.pow(2) * m).sum(), m.sum().float(),
                              (n_active * ~general).sum().float(), (~general).sum().float()])
    else: # 9B4.1: gated-only tensors (B,T,Gg) and (B,Gg) / (Gg,)
        m = retain_tok
        counts = torch.stack([(term1.pow(2) * m).sum(), (term2.pow(2) * m).sum(), m.sum().float(),
                              n_active.sum().float(), torch.tensor(float(n_active.numel()), device=term1.device)])
    term_stats = counts if term_stats is None else term_stats + counts

def term_report():
    global term_stats
    if term_stats is None:
        return 'no flagged tokens yet'
    t1, t2, n, na, ng = term_stats.tolist()
    term_stats = None
    if n == 0:
        return f'term2 not applied on any gated neuron; mean active NMDA values {na / max(ng, 1):.1f}'
    return (f'gated neurons where term2 applies: term1 RMS {math.sqrt(t1 / n):.4g}, term2 RMS {math.sqrt(t2 / n):.4g} '
            f'(ratio {math.sqrt(t2 / max(t1, 1e-30)):.2f}); mean active NMDA values {na / max(ng, 1):.1f}')

def inv_softplus(v):
    # raw value whose softplus is v (intervals are stored raw and passed through softplus to stay positive)
    return math.log(math.expm1(v))

def time_constant(interval):
    # exp(-2/interval) with the interval kept positive, so the result always lies in (0, 1)
    return torch.exp(-2 / (F.softplus(interval) + 1e-4))

# 9B4.1: bit-packed donor_init helpers ((Gg, ceil(I/8)) uint8, 8x smaller than (Gg, I) bool) and gated/bf16 weight helpers
def pack_donor_init(mask):
    Gg, I = mask.shape
    nb = (I + 7) // 8
    pad = nb * 8 - I
    m = F.pad(mask.bool(), (0, pad)) if pad else mask.bool()
    bits = (1 << torch.arange(8, dtype=torch.uint8, device=mask.device))
    return (m.view(Gg, nb, 8).to(torch.uint8) * bits).sum(dim=-1, dtype=torch.uint8).contiguous()

def unpack_donor_init(packed, in_features):
    Gg = packed.size(0)
    shifts = torch.arange(8, dtype=torch.uint8, device=packed.device)
    return (((packed.unsqueeze(-1) >> shifts) & 1) != 0).reshape(Gg, -1)[:, :in_features].contiguous()

def get_donor_init(packed, rows, cols):
    c = cols.long()
    return (((packed[rows, c >> 3] >> (c & 7).to(torch.uint8)) & 1) != 0)

def set_donor_init_(packed, rows, cols, mask):
    # rows must be unique (e.g. arange(Gg)), so bitwise OR updates each row's byte without colliding on sibling bits
    c = cols.long()
    packed[rows, c >> 3] |= mask.to(torch.uint8) << (c & 7).to(torch.uint8)

def _gather_gated_weight(weight, gat_idx, gf_g, w_gat=None):
    # gather (Gg, K) slot weights for gated rows only, returned in fp32 (supports dense fp32/bf16, pre-sliced w_gat, CompactGatedWeight, and SplitOnlineWeight)
    gf_l = gf_g.long()
    if w_gat is not None:
        w = w_gat.gather(1, gf_l)
        return w.float() if w.dtype != torch.float32 else w
    if isinstance(weight, (CompactGatedWeight, SplitOnlineWeight)):
        return weight.gather_gated(gf_l).float()
    w = weight.index_select(0, gat_idx).gather(1, gf_l)
    return w.float() if w.dtype != torch.float32 else w

def _dense_linear_rows(x, weight, row_idx):
    # dense GEMM x @ weight[row_idx].T, running in weight's dtype (bf16 for frozen_bf16_gemm, SplitOnlineWeight general half,
    # or branch_matmul_precision=='bf16', fp32/tf32 otherwise) -> fp32
    w = weight.index_select(0, row_idx)
    if w.dtype != x.dtype:
        return (x.to(w.dtype) @ w.t()).float()
    if branch_matmul_precision == 'bf16' and x.is_cuda and x.dtype == torch.float32:
        return (x.to(torch.bfloat16) @ w.to(torch.bfloat16).t()).float()
    return x @ w.t()

def push_slot(vals, fill, new, mask):
    # vals (G,K), fill (G,) number of occupied slots, new (G,), mask (G,) which neurons receive a value
    # appends new[g] to the end of neuron g's slots; a full neuron drops its oldest value first (preserves vals/fill dtypes)
    # 4.5: replaces F.one_hot (50 MB int64) with in-place row/col write on a single out tensor
    G, K = vals.shape
    fill_dt = fill.dtype
    fill_l = fill.long()
    if G == 0 or K == 0:
        return vals, fill
    full = mask & (fill_l >= K) # (G,)
    shifted = torch.cat([vals[:, 1:], vals.new_zeros(G, 1)], dim=1) # (G,K)
    out = torch.where(full[:, None], shifted, vals)
    fill_l = torch.where(full, fill_l - 1, fill_l)
    slot_idx = fill_l.clamp(max=K - 1)
    o = torch.arange(G, device=vals.device)
    cur = out[o, slot_idx]
    out[o, slot_idx] = torch.where(mask, new.to(vals.dtype), cur)
    fill_l = torch.where(mask, fill_l + 1, fill_l)
    return out, fill_l.to(fill_dt)

def gate_slots_inf(gate_vals, gate_fill):
    # gate_vals (G,K), gate_fill (G,) -> (G,K) with the unoccupied slots set to inf, so they can never be within eps of an input
    K = gate_vals.size(1)
    return torch.where(torch.arange(K, device=gate_vals.device)[None, :] < gate_fill.long()[:, None], gate_vals, float('inf'))

@torch.compile(dynamic=True)
def _open_slots_fused(x, gi, gf, track: bool):
    # featurev9: gather, distance, near-count and aligned() test in one kernel; the (N,Gg,K) float distances are never stored
    dist = (x[:, gf.long()] - gi[None]).abs()
    op = aligned(dist)
    counts = torch.stack([((dist - gate_eps).abs() < near_band).sum(), torch.isfinite(dist).sum()]) if track else None
    return op, counts

@torch.compile(dynamic=True)
def _open_used(op, flagged):
    # featurev11: on how many flagged tokens did each slot open (G,K) int32, for the usage-rate test
    return (op & flagged[:, None, None]).sum(dim=0, dtype=torch.int32)

class OpenFirst(tuple):
    # 9B1: what the fused open/first-open kernel returns in place of the (N,G,K) open mask: first (N,G,K) bool, live
    # (G,K) bool, and the per-neuron slot plan (gi, gf, order, pos, seg) that GatedGatherSum.backward recomputes first from
    __slots__ = ()
    first = property(lambda s: s[0])
    live = property(lambda s: s[1])
    plan = property(lambda s: s[2])

@torch.no_grad()
def gate_open_slots(x, gi, gf, track=False, flagged=None, general=None):
    # 9B4.1: gated-only: gi (Gg,K) inf-padded gate values, gf (Gg,K) int16/long features -> open_slot (OpenFirst or
    # (N,Gg,K) bool), open_any (N,Gg) bool, used (Gg,K) int32 (None without flagged)
    global near_stats
    if x.is_cuda and triton is not None and x.dtype == torch.float32 and gi.dtype == torch.float32:
        plan = _slot_plan(gi, gf)
        first, open_any, used, live, counts = _open_first(x, plan, want_any=True, flagged=flagged, want_live=True, track=track)
        if track:
            near_stats = counts if near_stats is None else near_stats + counts
        return OpenFirst((first, live, plan)), open_any, used
    if x.is_cuda:
        op, counts = _open_slots_fused(x, gi, gf, track)
        open_any = op.any(dim=-1)
        used = _open_used(op, flagged) if flagged is not None else None
        if track:
            near_stats = counts if near_stats is None else near_stats + counts
        return op, open_any, used
    gf_l = gf.long()
    dist = (x[:, gf_l] - gi[None]).abs()
    if track:
        record_near(dist)
    op = aligned(dist)
    return op, op.any(dim=-1), (op[flagged].sum(dim=0, dtype=torch.int32) if flagged is not None else None)

def _dyn_tokens(*ts):
    # only the token dimension (dim 0) changes between calls (training, eval, generate); the feature dimensions stay static
    for t in ts:
        torch._dynamo.maybe_mark_dynamic(t, 0)
    return ts

if triton is not None:
    @triton.jit
    def _feature_sum_kernel(gout_ptr, first_ptr, wg_ptr, perm_ptr, live_ptr, start_ptr, out_ptr, N, G, K, I, BLOCK_N: tl.constexpr):
        # featurev8: out[n,i] = the sum of gt[n,p] over the slots p of feature i (perm[start[i]:start[i+1]], ascending slot
        # order); a slot that is not live has a gradient of exactly 0 for every token, so its load is skipped
        # (9B: GatedGatherSum now leaves non-live slots out of the buckets entirely, so the order is that of the live
        # slots only, and the result can differ from PyTorch's index backward of x[:, gf] by float rounding)
        # 9B1 (exact rewrite): gt[n,p] = (gout[n, p // K] * first[n,p]) * wg[p] is computed here instead of being read
        # from an (N, G*K) float32 tensor built by _gg_bwd_gt (4.3 GB at K=256); the same two float32 multiplies in the
        # same order, then the same adds in the same order. Launched with enable_fp_fusion=False, so the multiply and
        # the add are never fused into an FMA (the product is rounded first, as when it was stored): bit-identical
        i = tl.program_id(0)
        rows = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        rmask = rows < N
        r64 = rows.to(tl.int64)
        GK = G.to(tl.int64) * K
        s = tl.load(start_ptr + i)
        e = tl.load(start_ptr + i + 1)
        passes = (e - s) // 32
        lane = tl.arange(0, 32)
        lanes = tl.zeros([32, BLOCK_N], dtype=tl.float32)
        for t in range(passes):
            j = s + t * 32 + lane
            p = tl.load(perm_ptr + j)
            lv = tl.load(live_ptr + j) != 0
            m = lv[:, None] & rmask[None, :]
            go = tl.load(gout_ptr + r64[None, :] * G + (p // K)[:, None], mask=m, other=0.0)
            fi = tl.load(first_ptr + r64[None, :] * GK + p[:, None], mask=m, other=0).to(tl.float32)
            w = tl.load(wg_ptr + p, mask=lv, other=0.0)
            lanes += tl.where(m, (go * fi) * w[:, None], 0.0)
        # shuffle-down tree: lane l += lane l + offset (each step is a single add of two values)
        acc = tl.sum(tl.reshape(lanes, [2, 16, BLOCK_N]), axis=0)
        acc = tl.sum(tl.reshape(acc, [2, 8, BLOCK_N]), axis=0)
        acc = tl.sum(tl.reshape(acc, [2, 4, BLOCK_N]), axis=0)
        acc = tl.sum(tl.reshape(acc, [2, 2, BLOCK_N]), axis=0)
        acc = tl.sum(tl.reshape(acc, [2, 1, BLOCK_N]), axis=0)
        acc = tl.reshape(acc, [BLOCK_N])
        for j in range(s + passes * 32, e):
            p = tl.load(perm_ptr + j)
            lv = tl.load(live_ptr + j) != 0
            m = rmask & lv
            go = tl.load(gout_ptr + r64 * G + p // K, mask=m, other=0.0)
            fi = tl.load(first_ptr + r64 * GK + p, mask=m, other=0).to(tl.float32)
            w = tl.load(wg_ptr + p)
            acc += tl.where(m, (go * fi) * w, 0.0)
        tl.store(out_ptr + r64 * I + i, acc + 0.0, mask=rmask)

    @triton.jit
    def _seg_add(f1, c1, f2, c2):
        # segmented inclusive sum: f marks the first element of a segment
        return f1 | f2, tl.where(f2 != 0, c2, c1 + c2)

    @triton.jit
    def _open_first_kernel(x_ptr, gi_ptr, gf_ptr, ord_ptr, pos_ptr, seg_ptr, flag_ptr, first_ptr, any_ptr, used_ptr, live_ptr,
                           cnt_ptr, N, G, I, eps, band, K: tl.constexpr, KP: tl.constexpr, GB: tl.constexpr,
                           BN: tl.constexpr, ANY: tl.constexpr, USED: tl.constexpr, LIVE: tl.constexpr, TRACK: tl.constexpr):
        # 9B1: one program per block of GB neurons, looping over the tokens BN at a time; tile columns are (neuron,
        # slot). open = |x[n, feature] - gate value| < eps, the float32 test of _open_slots_fused / aligned(). A slot is
        # first-open iff it is open and no earlier slot of the same neuron on the same feature is open: the open bits
        # are permuted (in registers) into each neuron's (feature, slot) order (see _slot_plan), where every feature's
        # slots form one contiguous run in slot order, and a slot is first-open iff the segmented inclusive count of
        # open slots in its run is 1; the result is permuted back to slot order and stored. Optional outputs: open_any
        # (N,G), used (G,K) opens on flagged tokens, live (G,K) first-open on any token, near-threshold counts per block
        pid = tl.program_id(0)
        c = tl.arange(0, GB * KP)
        gl = c // KP
        k = c % KP
        g = pid * GB + gl
        cm = (k < K) & (g < G)
        sidx = g.to(tl.int64) * K + k
        gv = tl.load(gi_ptr + sidx, mask=cm, other=float('inf'))
        fs = tl.load(gf_ptr + sidx, mask=cm, other=0)
        ordc = gl * KP + tl.load(ord_ptr + sidx, mask=cm, other=0) # tile column of the slot at sorted position k
        ordc = tl.where(cm, ordc, c)
        posc = gl * KP + tl.load(pos_ptr + sidx, mask=cm, other=0) # tile column (sorted) of slot k
        posc = tl.where(cm, posc, c)
        sg = tl.load(seg_ptr + sidx, mask=cm, other=1).to(tl.int32)
        sg = tl.where(cm, sg, 1)
        ordb = tl.broadcast_to(ordc[None, :], [BN, GB * KP])
        posb = tl.broadcast_to(posc[None, :], [BN, GB * KP])
        sgb = tl.broadcast_to(sg[None, :], [BN, GB * KP])
        # per-(row, column) integer accumulators (reduced over rows once, after the token loop); a column counts at
        # most N tokens, so int32 is exact
        used = tl.zeros([BN, GB * KP], dtype=tl.int32)
        live = tl.zeros([BN, GB * KP], dtype=tl.int32)
        near_n = tl.zeros([BN, GB * KP], dtype=tl.int32)
        fin_n = tl.zeros([BN, GB * KP], dtype=tl.int32)
        for n0 in range(0, N, BN):
            n = n0 + tl.arange(0, BN)
            nm = n < N
            n64 = n.to(tl.int64)
            m2 = nm[:, None] & cm[None, :]
            xv = tl.load(x_ptr + n64[:, None] * I + fs[None, :], mask=m2, other=0.0)
            dist = tl.abs(xv - gv[None, :])
            op = (dist < eps) & m2
            op_s = tl.gather(op.to(tl.int32), ordb, 1)
            _, cnt = tl.associative_scan((sgb, op_s), 1, _seg_add)
            first_s = (op_s != 0) & (cnt == 1)
            first = tl.gather(first_s.to(tl.int32), posb, 1)
            tl.store(first_ptr + n64[:, None] * G * K + sidx[None, :], first.to(tl.int8), mask=m2)
            if ANY:
                oa = tl.max(tl.reshape(op.to(tl.int32), [BN, GB, KP]), axis=2)
                ga = pid * GB + tl.arange(0, GB)
                tl.store(any_ptr + n64[:, None] * G + ga[None, :], oa.to(tl.int8), mask=nm[:, None] & (ga < G)[None, :])
            if USED:
                fl = tl.load(flag_ptr + n, mask=nm, other=0) != 0
                used += (op & fl[:, None]).to(tl.int32)
            if LIVE:
                live = live | first
            if TRACK:
                near_n += ((tl.abs(dist - eps) < band) & m2).to(tl.int32)
                fin_n += ((dist < float('inf')) & m2).to(tl.int32)
        if USED:
            tl.store(used_ptr + sidx, tl.sum(used, axis=0), mask=cm)
        if LIVE:
            tl.store(live_ptr + sidx, tl.max(live, axis=0).to(tl.int8), mask=cm)
        if TRACK:
            tl.store(cnt_ptr + pid.to(tl.int64) * 2, tl.sum(tl.sum(near_n, axis=0).to(tl.int64), axis=0))
            tl.store(cnt_ptr + pid.to(tl.int64) * 2 + 1, tl.sum(tl.sum(fin_n, axis=0).to(tl.int64), axis=0))

@torch.no_grad()
def _slot_plan(gi, gf):
    # 9B1/9B4.1: token-independent part of the first-open test, per gated row (Gg,K); gf widened to long before gf*K
    G, K = gf.shape
    gf_l = gf.long()
    ar = torch.arange(K, device=gf.device)
    order = torch.sort(gf_l * K + ar, dim=1).indices # the keys are distinct, so the order is unique
    gfs = gf_l.gather(1, order)
    seg = torch.ones(G, K, dtype=torch.int8, device=gf.device)
    seg[:, 1:] = (gfs[:, 1:] != gfs[:, :-1]).to(torch.int8)
    pos = torch.empty_like(order).scatter_(1, order, ar.expand(G, K))
    return (gi.float().contiguous(), gf.to(torch.int32).contiguous(), order.to(torch.int32).contiguous(),
            pos.to(torch.int32).contiguous(), seg)

def _open_first(x, plan, want_any=False, flagged=None, want_live=False, track=False):
    # 9B1: launches _open_first_kernel; x (N,I) float32, plan from _slot_plan -> first (N,G,K) bool, open_any (N,G) bool,
    # used (G,K) int32 (with flagged (N,) bool), live (G,K) bool (any token, general neurons not excluded here), counts
    # (2,) int64 (track); the outputs not asked for are None
    gi, gf, order, pos, seg = plan
    x = x.detach().contiguous()
    N, I = x.shape
    G, K = gi.shape
    dev = x.device
    KP = triton.next_power_of_2(max(K, 1))
    GB = max(1, 256 // KP)
    BN = max(1, _OF_TILE // (GB * KP))
    nprog = triton.cdiv(G, GB)
    first = torch.empty(N, G, K, dtype=torch.int8, device=dev)
    any_ = torch.empty(N, G, dtype=torch.int8, device=dev) if want_any else first
    used = torch.empty(G, K, dtype=torch.int32, device=dev) if flagged is not None else first
    live = torch.empty(G, K, dtype=torch.int8, device=dev) if want_live else first
    cnt = torch.empty(nprog, 2, dtype=torch.int64, device=dev) if track else first
    fl = flagged.to(torch.int8).contiguous() if flagged is not None else first
    _open_first_kernel[(nprog,)](x, gi, gf, order, pos, seg, fl, first, any_, used, live, cnt, N, G, I, gate_eps, near_band,
                                 K=K, KP=KP, GB=GB, BN=BN, ANY=want_any, USED=flagged is not None, LIVE=want_live,
                                 TRACK=track, num_warps=_OF_WARPS)
    return (first.view(torch.bool), any_.view(torch.bool) if want_any else None, used if flagged is not None else None,
            live.view(torch.bool) if want_live else None, cnt.sum(dim=0) if track else None)
_OF_WARPS, _OF_TILE = 4, 1024 # 9B1: launch config of _open_first_kernel (tuned on an A100 at K = 64, 128, 256)

def _first_open(open_slot, gf, general=None):
    # 9B4.1: gated-only (N,Gg,K) -> first (N,Gg,K) bool, live (Gg,K) bool
    N, G, K = open_slot.shape
    _, _, order, _, seg = _slot_plan(torch.zeros(gf.shape, device=gf.device), gf)
    order = order.long()
    ar = torch.arange(K, device=gf.device)
    segstart = torch.where(seg.bool(), ar, 0).cummax(dim=1).values # sorted position where each feature's run starts
    inv = torch.argsort(order, dim=1)
    first = torch.empty_like(open_slot)
    step = max(1, (1 << 24) // max(G * K, 1))
    for n0 in range(0, N, step):
        so = open_slot[n0:n0 + step]
        n = so.size(0)
        so = so.gather(-1, order[None].expand(n, G, K))
        c = so.to(torch.int32).cumsum(-1)
        before = torch.where(segstart > 0, c.gather(-1, (segstart - 1).clamp(min=0)[None].expand(n, G, K)), 0)
        first[n0:n0 + n] = (so & (c - before == 1)).gather(-1, inv[None].expand(n, G, K))
    live = first.any(dim=0)
    if general is not None and general.numel() == G:
        live = live & ~general[:, None]
    return first, live

@torch.compile(dynamic=False)
def _gg_fwd(x, gf, wg, first):
    # featurev9: (x[:, gf] * wg * first).sum(-1) as one fused kernel (the (N,G,K) products are never stored)
    p = x[:, gf] * wg[None] * first
    if p.size(-1) == 8: # the same pairwise order as PyTorch's eager sum over 8 contiguous values
        c = [p[..., i] for i in range(8)]
        return ((c[0] + c[1]) + (c[2] + c[3])) + ((c[4] + c[5]) + (c[6] + c[7]))
    return p.sum(dim=-1)

@torch.compile(dynamic=False)
def _gg_fwd_rows(x, gf, wg, first, rows):
    # 9B21: _gg_fwd over the gated rows only: gf, wg (Gg,K) already sliced, first (N,G,K) row-gathered here (fused, the
    # (N,Gg,K) slice is not materialised)
    p = x[:, gf] * wg[None] * first[:, rows]
    if p.size(-1) == 8:
        c = [p[..., i] for i in range(8)]
        return ((c[0] + c[1]) + (c[2] + c[3])) + ((c[4] + c[5]) + (c[6] + c[7]))
    return p.sum(dim=-1)

@torch.compile(dynamic=False)
def _gg_bwd_w(gout, x, gf, first):
    # featurev9: the gradient of wg (G,K): a reduction over tokens, the (N,G,K) product is never stored
    return ((gout[:, :, None] * first) * x[:, gf]).sum(dim=0)

class GatedGatherSum(torch.autograd.Function):
    # featurev9: (x[:, gf] * wg[None] * first).sum(-1) with a fused forward and backward
    # 9B1 (exact rewrite): the (N,G,K) bool first is no longer saved for backward (15 GB at K=64 for 8 sequences x 2
    # layers, 60 GB at K=256); backward recomputes it with _open_first from x and the slot plan (gi, gf, order, pos, seg),
    # which gives the same booleans. x is saved with save_for_backward (version-checked; it is a fresh tensor: the
    # branch input / h, never modified in place) and the plan tensors are built fresh from gi (a torch.where output) and
    # gate_feat in every forward, so the recompute sees exactly the forward's inputs. With plan None (a raw open mask)
    # first is saved as before. The (N, G*K) gt is no longer built (see _feature_sum_kernel), and wg's gradient is
    # skipped when wg needs none (frozen layers while healing)
    @staticmethod
    def forward(ctx, x, gf, wg, first, live, gis=None, gfs=None, order=None, pos=None, seg=None, rows=None):
        # 9B21: rows (Gg,) long: gf, wg, live and the plan are already sliced to these rows of first (N,G,K); the output
        # is (N,Gg), and backward recomputes first for these rows only
        N, I = x.shape
        # 9B speedup: slots that are not live (never first-open, or of a general neuron) have a gradient of exactly 0 for
        # every token; they get the sentinel feature I, so their bucket (start[I]:) is never launched. Before, every
        # unoccupied slot sat on feature 0 (an empty slot's feature is 0), so feature 0's program looped over ~28k slots
        # while every other program looped over a few. The sums are unchanged except for rounding: dropping exact-0
        # terms changes the pairing order of the remaining adds within a feature
        flat = torch.where(live.flatten(), gf.flatten(), I)
        sflat, perm = torch.sort(flat, stable=True)
        start = torch.searchsorted(sflat, torch.arange(I + 1, device=x.device))
        ctx.recompute = gis is not None
        keep = (gis, gfs, order, pos, seg) if ctx.recompute else ((first if rows is None else first[:, rows]),)
        ctx.save_for_backward(x, gf, wg, perm, live.flatten()[perm].to(torch.int8), start, *keep)
        _dyn_tokens(x, first)
        return _gg_fwd(x, gf, wg, first) if rows is None else _gg_fwd_rows(x, gf, wg, first, rows)

    @staticmethod
    def backward(ctx, gout):
        x, gf, wg, perm, live, start, *keep = ctx.saved_tensors
        N, I = x.shape
        G, K = gf.shape
        first = _open_first(x, keep)[0] if ctx.recompute else keep[0]
        gout = gout.contiguous()
        _dyn_tokens(gout, x, first)
        gx = None
        if ctx.needs_input_grad[0]: # the slot gradients are only needed for x's gradient
            gx = torch.empty(N, I, dtype=gout.dtype, device=gout.device)
            BLOCK_N = 128
            _feature_sum_kernel[(I, triton.cdiv(N, BLOCK_N))](gout, first.view(torch.int8), wg.contiguous(), perm, live, start,
                                                              gx, N, G, K, I, BLOCK_N=BLOCK_N, enable_fp_fusion=False)
        gw = _gg_bwd_w(gout, x, gf, first) if ctx.needs_input_grad[2] else None
        return gx, None, gw, None, None, None, None, None, None, None, None

def _row_split(general):
    # 9B21: (general_idx, gated_idx) long index tensors of a general mask, cached on the tensor itself with its in-place
    # version (a load_state_dict copy into the buffer bumps it and recomputes; .to() makes a new tensor), so the
    # nonzero() sync happens once per buffer
    hit = getattr(general, '_row_split', None)
    if hit is None or hit[0] != general._version:
        hit = (general._version, general.nonzero().squeeze(1), (~general).nonzero().squeeze(1))
        general._row_split = hit
    return hit[1], hit[2]

def gated_feature_matmul(x, weight, gf_g, general, open_slot, dense_pre=None, w_gat_pre=None):
    # 9B4.1/4.5: gated-only: gf_g (Gg,K) int16/long, open_slot (OpenFirst or (N,Gg,K) bool) -> (N,G)
    general_idx, gated_idx = _row_split(general)
    N, G = x.size(0), weight.size(0)
    gf_l = gf_g.long()
    if isinstance(open_slot, OpenFirst):
        first, live, plan = open_slot
    else:
        first, live = _first_open(*_dyn_tokens(open_slot), gf_l)
        plan = (None,) * 5
    wg_g = _gather_gated_weight(weight, gated_idx, gf_l, w_gat=w_gat_pre) # (Gg,K) fp32
    if x.is_cuda and triton is not None and torch.is_grad_enabled() and (x.requires_grad or getattr(weight, 'requires_grad', False)):
        gated = GatedGatherSum.apply(x, gf_l, wg_g, first, live, *plan)
    elif x.is_cuda and not (torch.is_grad_enabled() and (x.requires_grad or getattr(weight, 'requires_grad', False))):
        _dyn_tokens(x, first)
        gated = _gg_fwd(x, gf_l, wg_g, first)
    else:
        gated = (x[:, gf_l] * wg_g[None] * first).sum(dim=-1) # (N,Gg)
    dense = _dense_linear_rows(x, weight, general_idx) if dense_pre is None else dense_pre # (N,Gd)
    out = x.new_empty(N, G, dtype=torch.result_type(dense, gated))
    return out.index_copy(1, general_idx, dense.to(out.dtype)).index_copy(1, gated_idx, gated.to(out.dtype))

@torch.no_grad()
def first_open_counts(open_slot, gf_g, general):
    # 9B4.1: gated-only open_slot (N,Gg,K) -> (N,G) int16 (general rows 0)
    first = open_slot.first if isinstance(open_slot, OpenFirst) else _first_open(open_slot, gf_g)[0]
    N, Gg, K = first.shape
    G = general.numel()
    gated_idx = _row_split(general)[1]
    cnt_g = torch.empty(N, Gg, dtype=torch.int16, device=first.device)
    rows = max(1, (1 << 26) // max(Gg * K, 1))
    for n0 in range(0, N, rows):
        cnt_g[n0:n0 + rows] = first[n0:n0 + rows].sum(dim=-1, dtype=torch.int16)
    out = torch.zeros(N, G, dtype=torch.int16, device=first.device)
    out.index_copy_(1, gated_idx, cnt_g)
    return out

# ---- 9B3.8, 4a Stage A: gated_kernel 'fused' (ethan-4c [9567d5], sparsity_collab/ethan-9567d5_38_stageA.py) ----
# First-open without a scan (ethan-48's observation): wg = W.gather(1, gf) depends only on (row, feature), so term1 and
# its gradients only need "each (row, feature) counted once if any of its slots is open", not WHICH slot. For a fixed x,
# open(v) = |x - v| < eps is an interval in v (fl(x - v) is monotone in v), so the open slots of one (row, feature) are
# consecutive in value order. Credit the lowest-value open slot: with dupv[g,k] = the value of slot k's predecessor
# among row g's slots on the same feature, in (feature, value, slot) order (+inf if none),
#   first'(n,g,k) = open(x[n,f], gv[g,k]) & !open(x[n,f], dupv[g,k])                         (2 compares, exact)
# Tied values: the tied predecessor has the same value, so it is open iff the slot is; only the first of a tie group
# is credited.
#
# Exactness contract vs 9B3.6 (all float32 compares are the same |x - v| < gate_eps):
#   bitwise: open_any (gated rows: all tokens; general rows: flagged tokens, False elsewhere: every consumer ANDs it
#            with flagged), used (G,K), first-open counts per (token, row), near-threshold counts (gated rows; general
#            rows bitwise only with fused_near_exact = True, see below)
#   up to float summation order: term1, d term1 / dx, d term1 / dW (the credited slot of a (row, feature) can differ
#            from 9B3.6's lowest-slot-index choice, which moves the term within the sum; same products otherwise)
#   different by design: the per-slot `live` (internal backward pruning only)

@torch.no_grad()
def slot_pred_values(gi, gf):
    # 9B3.8 'fused'/'event': (Gg,K) float32 dupv: the value of each slot's predecessor among its row's slots on the same
    # feature, in (feature, value, slot) order, +inf for the first slot of a (row, feature). gi inf-padded (unoccupied
    # slots inf: they sort last within their feature and are never open, so they never block an occupied slot)
    G, K = gi.shape
    gi = gi.float()
    gf_l = gf.long()
    o1 = torch.sort(gi, dim=1, stable=True).indices # by value, ties by slot
    o2 = torch.sort(gf_l.gather(1, o1), dim=1, stable=True).indices # then by feature, keeping (value, slot) order
    order = o1.gather(1, o2)
    fs, vs = gf_l.gather(1, order), gi.gather(1, order)
    pred = torch.full_like(vs, float('inf'))
    same = fs[:, 1:] == fs[:, :-1]
    pred[:, 1:] = torch.where(same, vs[:, :-1], float('inf'))
    return torch.empty_like(pred).scatter_(1, order, pred).contiguous()

@torch.no_grad()
def _sorted_gate_plan(gi_g, gf_g, I):
    # 9B4.3: sort each gated row's occupied slots by (feature, value, original_slot), pushing unoccupied (+inf/NaN) slots
    # to the end (sentinel feature I). Returns gv_s (G,K) fp32, fs_s (G,K) int16/int32, ord_s (G,K) int16/int32,
    # fill_s (G,) int32. Enables coalesced feature-major xt loads, skipping repeated features, and zero dv memory traffic.
    G, K = gi_g.shape
    gi_f = gi_g.float()
    gf_l = gf_g.long()
    occ = gi_f < float('inf')
    feat_key = torch.where(occ, gf_l, I)
    o1 = torch.sort(gi_f, dim=1, stable=True).indices # by value, ties by original slot
    o2 = torch.sort(feat_key.gather(1, o1), dim=1, stable=True).indices # then by feature (unoccupied last)
    order = o1.gather(1, o2)
    gv_s = gi_f.gather(1, order).contiguous()
    fs_dt = torch.int16 if I < 32767 else torch.int32
    ord_dt = torch.int16 if K <= 32767 else torch.int32
    fs_s = feat_key.gather(1, order).to(fs_dt).contiguous()
    ord_s = order.to(ord_dt).contiguous()
    fill_s = occ.sum(dim=1, dtype=torch.int32).contiguous()
    return gv_s, fs_s, ord_s, fill_s

@torch.no_grad()
def _dv_from_sorted(gv_s, fs_s, ord_s, I):
    # 9B4.3: derive slot_pred_values directly from _sorted_gate_plan output without re-sorting (used only when need_dx=True)
    pred_s = torch.full_like(gv_s, float('inf'))
    same = (fs_s[:, 1:] == fs_s[:, :-1]) & (fs_s[:, 1:].long() < I)
    pred_s[:, 1:] = torch.where(same, gv_s[:, :-1], float('inf'))
    return torch.empty_like(pred_s).scatter_(1, ord_s.long(), pred_s).contiguous()

if triton is not None:
    @triton.jit
    def _open_sum_sorted_kernel(
        xt_ptr, gv_ptr, fs_ptr, ord_ptr, wg_ptr, fill_ptr, flag_ptr,
        sum_ptr, ocnt_ptr, any_ptr, used_ptr, live_ptr, cnt_ptr,
        N, G, I, K, eps, band,
        BT: tl.constexpr, SUM: tl.constexpr, OCNT: tl.constexpr, ANY: tl.constexpr,
        USED: tl.constexpr, LIVE: tl.constexpr, TRACK: tl.constexpr,
    ):
        # 9B4.3 'fused' (exact): coalesced feature-major, (feature, value)-sorted open test & slot sum.
        # Grid = (G, cdiv(N, BT)): pid(0)=g varies fastest so concurrent CTAs share the SAME 2 MiB slice xt[:, n0:n0+BT]
        # (L2-resident on every GPU) and own distinct rows g (zero atomic contention).
        # Walking occupied slots 0..fill[g]-1 in sorted (feature, value) order means:
        #   - f is a uniform scalar across all BT threads -> xt[f, n0:n0+BT] is 100% coalesced (no 8x gather amplification)
        #   - consecutive slots on the same feature reuse xv from registers (zero reload)
        #   - first' = op & ~prev_op in registers (zero dv memory traffic, zero second abs/compare)
        g = tl.program_id(0)
        pid_n = tl.program_id(1)
        g64 = g.to(tl.int64)
        n = pid_n * BT + tl.arange(0, BT)
        nm = n < N
        n64 = n.to(tl.int64)
        fill_g = tl.load(fill_ptr + g64)
        row_off = g64 * K

        sum_acc = tl.zeros([BT], dtype=tl.float32)
        cnt_acc = tl.zeros([BT], dtype=tl.int32)
        any_acc = tl.zeros([BT], dtype=tl.int32)
        if USED:
            fl_v = ((tl.load(flag_ptr + n64, mask=nm, other=0) != 0) & nm).to(tl.int32)
        if LIVE:
            one_i8 = (g * 0 + 1).to(tl.int8)
        if TRACK:
            near_acc = tl.zeros([BT], dtype=tl.int32)
            fin_acc = tl.zeros([BT], dtype=tl.int32)

        prev_f = (g * 0 - 1).to(tl.int32)
        xv = tl.zeros([BT], dtype=tl.float32)
        prev_op = tl.zeros([BT], dtype=tl.int32)

        for s in range(0, fill_g):
            f = tl.load(fs_ptr + row_off + s).to(tl.int32)
            gv = tl.load(gv_ptr + row_off + s)
            if f != prev_f:
                xv = tl.load(xt_ptr + f.to(tl.int64) * N + n64, mask=nm, other=0.0)
                prev_op = tl.zeros([BT], dtype=tl.int32)
                prev_f = f
            dist = tl.abs(xv - gv)
            op = ((dist < eps) & nm).to(tl.int32)
            first = op & (1 - prev_op)
            prev_op = op
            if SUM:
                w = tl.load(wg_ptr + row_off + s).to(tl.float32)
                sum_acc += tl.where(first != 0, xv * w, 0.0)
            if OCNT:
                cnt_acc += first
            if ANY:
                any_acc = any_acc | op
            if USED:
                u_s = tl.sum(op & fl_v, axis=0)
                if u_s > 0:
                    orig_k = tl.load(ord_ptr + row_off + s).to(tl.int64)
                    tl.atomic_add(used_ptr + row_off + orig_k, u_s)
            if LIVE:
                if tl.max(first, axis=0) > 0:
                    orig_k = tl.load(ord_ptr + row_off + s).to(tl.int64)
                    tl.store(live_ptr + row_off + orig_k, one_i8)
            if TRACK:
                near_acc += ((tl.abs(dist - eps) < band) & nm).to(tl.int32)
                fin_acc += ((dist < float('inf')) & nm).to(tl.int32)

        out_off = g64 * N + n64 # (G, N) layout: 100% coalesced stores
        if SUM:
            tl.store(sum_ptr + out_off, sum_acc, mask=nm)
        if OCNT:
            tl.store(ocnt_ptr + out_off, cnt_acc.to(tl.int16), mask=nm)
        if ANY:
            tl.store(any_ptr + out_off, any_acc.to(tl.int8), mask=nm)
        if TRACK:
            tl.atomic_add(cnt_ptr + g64 * 2, tl.sum(near_acc, axis=0))
            tl.atomic_add(cnt_ptr + g64 * 2 + 1, tl.sum(fin_acc, axis=0))

    @triton.jit
    def _open_wgrad_sorted_kernel(
        xt_ptr, gout_t_ptr, gv_ptr, fs_ptr, ord_ptr, fill_ptr, gw_ptr,
        N, G, I, K, eps, BT: tl.constexpr,
    ):
        # 9B4.3 'fused' backward, d/d wg (G,K): coalesced feature-major & sorted slots.
        # Grid = (G, cdiv(N, BT)): go[g, n0:n0+BT] is loaded ONCE per CTA (coalesced), xt[f, n0:n0+BT] is 100% coalesced
        # and reused across consecutive slots on the same feature; 1 scalar atomic_add per (g, slot, token_block).
        g = tl.program_id(0)
        pid_n = tl.program_id(1)
        g64 = g.to(tl.int64)
        n = pid_n * BT + tl.arange(0, BT)
        nm = n < N
        n64 = n.to(tl.int64)
        fill_g = tl.load(fill_ptr + g64)
        row_off = g64 * K
        go = tl.load(gout_t_ptr + g64 * N + n64, mask=nm, other=0.0)

        prev_f = (g * 0 - 1).to(tl.int32)
        xv = tl.zeros([BT], dtype=tl.float32)
        prev_op = tl.zeros([BT], dtype=tl.int32)

        for s in range(0, fill_g):
            f = tl.load(fs_ptr + row_off + s).to(tl.int32)
            gv = tl.load(gv_ptr + row_off + s)
            if f != prev_f:
                xv = tl.load(xt_ptr + f.to(tl.int64) * N + n64, mask=nm, other=0.0)
                prev_op = tl.zeros([BT], dtype=tl.int32)
                prev_f = f
            op = ((tl.abs(xv - gv) < eps) & nm).to(tl.int32)
            first = op & (1 - prev_op)
            prev_op = op
            val = tl.sum(tl.where(first != 0, go * xv, 0.0), axis=0)
            if val != 0.0:
                orig_k = tl.load(ord_ptr + row_off + s).to(tl.int64)
                tl.atomic_add(gw_ptr + row_off + orig_k, val)

    @triton.jit
    def _feature_sum_open_kernel(gout_ptr, x_ptr, gvb_ptr, dvb_ptr, wb_ptr, rowb_ptr, start_ptr, out_ptr, N, G, I, eps,
                                 BLOCK_N: tl.constexpr):
        # 9B3.8 'fused' backward, d/dx (N,I): out[n,i] = sum over the live slots p of feature i (bucket
        # start[i]:start[i+1], gated rows only) of (gout[n, row(p)] * first'(n,p)) * wg[p], first' recomputed from x[n,i]
        # (all of a bucket's slots read the same input value) and the slot's and its predecessor's gate values, which
        # are stored in bucket order (gvb, dvb, wb, rowb) so each lane reads them contiguously. 9B3.6's
        # _feature_sum_kernel, with the mask load replaced by 2 compares
        i = tl.program_id(0)
        rows = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        rmask = rows < N
        r64 = rows.to(tl.int64)
        xi = tl.load(x_ptr + r64 * I + i, mask=rmask, other=0.0)
        s = tl.load(start_ptr + i)
        e = tl.load(start_ptr + i + 1)
        lane = tl.arange(0, 32)
        acc = tl.zeros([BLOCK_N], dtype=tl.float32)
        for j0 in range(s, e, 32):
            j = j0 + lane
            jm = j < e
            gv = tl.load(gvb_ptr + j, mask=jm, other=float('inf'))
            dv = tl.load(dvb_ptr + j, mask=jm, other=float('inf'))
            w = tl.load(wb_ptr + j, mask=jm, other=0.0)
            r = tl.load(rowb_ptr + j, mask=jm, other=0)
            m = jm[:, None] & rmask[None, :]
            first = (tl.abs(xi[None, :] - gv[:, None]) < eps) & (tl.abs(xi[None, :] - dv[:, None]) >= eps) & m
            go = tl.load(gout_ptr + r64[None, :] * G + r[:, None], mask=first, other=0.0)
            acc += tl.sum(tl.where(first, go * w[:, None], 0.0), axis=0)
        tl.store(out_ptr + r64 * I + i, acc, mask=rmask)

_FS_WARPS = 4 # 9B4.3: 128 threads = 1 thread per token at BT=128 (4 warps)

def _open_sum_sorted(xt, gv_s, fs_s, ord_s, fill_s, wg_s=None, flag=None,
                     want_sum=False, want_cnt=False, want_any=False, want_live=False, track=False):
    # 9B4.3: launches _open_sum_sorted_kernel on feature-major xt (I, N) float32 contiguous.
    # Returns dict of requested outputs in standard (N, G) / (G, K) / (2,) layouts.
    I, N = xt.shape
    G, K = gv_s.shape
    dev = xt.device
    BT = 128 if N >= 64 else 16
    nw = _FS_WARPS if BT == 128 else 1
    dummy = torch.empty(1, dtype=torch.int8, device=dev)
    out = {}
    if want_sum: out['sum'] = torch.empty(G, N, dtype=torch.float32, device=dev)
    if want_cnt: out['cnt'] = torch.empty(G, N, dtype=torch.int16, device=dev)
    if want_any: out['any'] = torch.empty(G, N, dtype=torch.int8, device=dev)
    if flag is not None: out['used'] = torch.zeros(G, K, dtype=torch.int32, device=dev)
    if want_live: out['live'] = torch.zeros(G, K, dtype=torch.int8, device=dev)
    if track: out['near'] = torch.zeros(G, 2, dtype=torch.int32, device=dev)
    if N > 0 and G > 0:
        fl_c = flag.contiguous() if flag is not None else dummy
        wg_c = wg_s.detach().contiguous() if wg_s is not None else gv_s
        _open_sum_sorted_kernel[(G, triton.cdiv(N, BT))](
            xt, gv_s, fs_s, ord_s, wg_c, fill_s, fl_c,
            out.get('sum', dummy), out.get('cnt', dummy), out.get('any', dummy),
            out.get('used', dummy), out.get('live', dummy), out.get('near', dummy),
            N, G, I, K, gate_eps, near_band, BT=BT, SUM=want_sum, OCNT=want_cnt, ANY=want_any,
            USED=flag is not None, LIVE=want_live, TRACK=track, num_warps=nw,
        )
    if 'sum' in out: out['sum'] = out['sum'].t().contiguous()
    if 'cnt' in out: out['cnt'] = out['cnt'].t().contiguous()
    if 'any' in out: out['any'] = out['any'].t().contiguous().view(torch.bool)
    if 'live' in out: out['live'] = out['live'].view(torch.bool)
    if 'near' in out: out['near'] = out['near'].sum(dim=0, dtype=torch.int64)
    return out

def _open_sum(x, gi, gf, dv=None, wg=None, flag=None, want_sum=False, want_cnt=False, want_any=False, want_live=False,
              track=False):
    # Compatibility wrapper (used by decode fused_rows_sum): sorts slots and delegates to coalesced _open_sum_sorted
    x = x.detach().contiguous()
    xt = x.t().contiguous()
    gv_s, fs_s, ord_s, fill_s = _sorted_gate_plan(gi, gf, xt.size(0))
    wg_s = wg.detach().gather(1, ord_s.long()).contiguous() if wg is not None else None
    return _open_sum_sorted(xt, gv_s, fs_s, ord_s, fill_s, wg_s=wg_s, flag=flag,
                            want_sum=want_sum, want_cnt=want_cnt, want_any=want_any, want_live=want_live, track=track)

class FusedOpenSum(torch.autograd.Function):
    # 9B4.3 'fused': coalesced feature-major + (feature, value)-sorted forward and d/dwg backward.
    # Skips live tracking & 6.3M-slot d/dx bucket sort when x needs no grad (all distillation + active layer in healing).
    @staticmethod
    def forward(ctx, x, wg, gi, gf, gv_s, fs_s, ord_s, fill_s, wg_s, flag, track, want_cnt):
        N, I = x.shape
        G, K = gv_s.shape
        need_dx = bool(ctx.needs_input_grad[0])
        xt = x.detach().t().contiguous() # (I, N) fp32 contiguous
        r = _open_sum_sorted(xt, gv_s, fs_s, ord_s, fill_s, wg_s=wg_s, flag=flag,
                             want_sum=True, want_cnt=want_cnt, want_any=True, want_live=need_dx, track=track)
        if need_dx:
            dv = _dv_from_sorted(gv_s, fs_s, ord_s, I)
            flat = torch.where(r['live'].flatten(), gf.flatten().long(), I)
            sflat, perm = torch.sort(flat, stable=True)
            start = torch.searchsorted(sflat, torch.arange(I + 1, device=x.device))
            gvb, dvb = gi.flatten()[perm].contiguous(), dv.flatten()[perm].contiguous()
            rowb = (perm // K).to(torch.int32).contiguous()
            live_out = r['live']
        else:
            perm = start = gvb = dvb = rowb = None
            live_out = torch.empty(0, dtype=torch.bool, device=x.device)
        ctx.save_for_backward(xt, wg, gv_s, fs_s, ord_s, fill_s, perm, start, gvb, dvb, rowb)
        outs = (r['sum'], r['any'], r.get('used', torch.empty(0, dtype=torch.int32, device=x.device)), live_out,
                r.get('near', torch.zeros(2, dtype=torch.int64, device=x.device)), r.get('cnt', torch.empty(0, dtype=torch.int16, device=x.device)))
        ctx.mark_non_differentiable(*outs[1:])
        return outs

    @staticmethod
    def backward(ctx, gout, *_):
        xt, wg, gv_s, fs_s, ord_s, fill_s, perm, start, gvb, dvb, rowb = ctx.saved_tensors
        I, N = xt.shape
        G, K = gv_s.shape
        gout = gout.contiguous().float()
        gx = gw = None
        if ctx.needs_input_grad[0]:
            gx = torch.empty(N, I, dtype=torch.float32, device=xt.device)
            xd = xt.t().contiguous()
            wb = wg.detach().float().flatten()[perm].contiguous()
            BLOCK_N = 128
            if N > 0:
                _feature_sum_open_kernel[(I, triton.cdiv(N, BLOCK_N))](gout, xd, gvb, dvb, wb, rowb, start, gx, N, G, I,
                                                                       gate_eps, BLOCK_N=BLOCK_N)
        if ctx.needs_input_grad[1]:
            gw = torch.zeros(G, K, dtype=torch.float32, device=xt.device)
            if N > 0 and G > 0:
                BT = 128 if N >= 64 else 16
                nw = _FS_WARPS if BT == 128 else 1
                gout_t = gout.t().contiguous()
                _open_wgrad_sorted_kernel[(G, triton.cdiv(N, BT))](
                    xt, gout_t, gv_s, fs_s, ord_s, fill_s, gw, N, G, I, K, gate_eps, BT=BT, num_warps=nw,
                )
        return gx, gw, None, None, None, None, None, None, None, None, None, None

def fused_ok(x, gi):
    # 9B3.8: can the 'fused' / 'event' Triton path run (CUDA float32; TRITON_INTERPRET=1 also lets CPU tensors through,
    # for the CPU tests)
    return (triton is not None and x.dtype == torch.float32 and gi.dtype == torch.float32
            and (x.is_cuda or os.environ.get('TRITON_INTERPRET') == '1'))

@torch.no_grad()
def _fused_plan_cached(cache, gate_state, weight, gat_idx, gi_g, gf_g, I, want_wg=True, max_entries=None):
    # 9B4.3/4.5: for live/eval earlier layers whose long-term gates and weights never change, cache the (feature, value)
    # sorted gate table (gv_s, fs_s, ord_s, fill_s, wg_s) once so every step skips gate_slots_inf, 2x 6.3M sorts, and
    # _gather_gated_weight. Holds references to gate_state tensors so storage addresses cannot be recycled.
    if max_entries is None:
        max_entries = max(16, 2 * batch_size)
    if cache is None or gate_state is None:
        gv_s, fs_s, ord_s, fill_s = _sorted_gate_plan(gi_g, gf_g, I)
        wg_s = None
        return gi_g, gv_s, fs_s, ord_s, fill_s, wg_s
    gv_raw, gfill_raw, gfeat_raw = gate_state
    if isinstance(weight, CompactGatedWeight):
        w_key = (id(weight), weight.vals.data_ptr(), weight.cols.data_ptr())
    elif isinstance(weight, SplitOnlineWeight):
        w_key = (id(weight), weight.wgat.data_ptr(), weight.wgat._version)
    else:
        w_key = (id(weight), weight.data_ptr(), weight._version)
    key = (gv_raw.data_ptr(), gv_raw._version, gfill_raw.data_ptr(), gfill_raw._version,
           gfeat_raw.data_ptr(), gfeat_raw._version, w_key, want_wg)
    hit = cache.get(key)
    if hit is not None:
        return hit[1]
    if gi_g is None:
        gi_g = gate_slots_inf(gv_raw, gfill_raw)
    gv_s, fs_s, ord_s, fill_s = _sorted_gate_plan(gi_g, gf_g, I)
    wg_s = None
    if want_wg:
        wg_g = _gather_gated_weight(weight, gat_idx, gf_g)
        w_dt = weight.dtype if (not isinstance(weight, (CompactGatedWeight, SplitOnlineWeight)) and weight.dtype == torch.bfloat16) else torch.float32
        wg_s = wg_g.gather(1, ord_s.long()).to(w_dt).contiguous()
    if len(cache) >= max_entries:
        cache.pop(next(iter(cache)))
    res = (gi_g, gv_s, fs_s, ord_s, fill_s, wg_s)
    cache[key] = ((gv_raw, gfill_raw, gfeat_raw), res)
    return res

def fused_open_linear(x, weight, gi_g, gf_g, general, flag_tok, count_used, track, want_cnt, want_term1=True,
                      cache=None, gate_state=None, dense_pre=None, w_gat_pre=None, return_plan=False):
    # 9B4.3/4.5 'fused' (gated-only, coalesced sorted): gi_g may be None when cache+gate_state are provided.
    # Returns term1 (N,G) or None, open_any_g (N,Gg) bool, used_g (Gg,K) int32 or None, cnt (N,G) int16 or None
    # (plus (gv_s, fs_s, fill_s) when return_plan=True, reused by _pot_aux binary-search lookup).
    global near_stats
    gen_idx, gat_idx = _row_split(general)
    N, I = x.shape
    G = weight.size(0)
    dev = x.device
    flag_tok = flag_tok.to(device=dev, dtype=torch.bool)
    fl8 = flag_tok.to(torch.int8).contiguous() if count_used else None
    need_grad = torch.is_grad_enabled() and (x.requires_grad or getattr(weight, 'requires_grad', False))
    if cache is not None and gate_state is not None:
        gi_g, gv_s, fs_s, ord_s, fill_s, wg_s = _fused_plan_cached(cache, gate_state, weight, gat_idx, gi_g, gf_g, I, want_wg=want_term1)
        wg_g = None
    else:
        gi_g = gi_g.contiguous()
        gv_s, fs_s, ord_s, fill_s = _sorted_gate_plan(gi_g, gf_g, I)
        wg_g = _gather_gated_weight(weight, gat_idx, gf_g, w_gat=w_gat_pre) if want_term1 else None
        wg_s = wg_g.detach().gather(1, ord_s.long()).contiguous() if want_term1 else None
    if want_term1:
        if need_grad:
            if wg_g is None:
                wg_g = _gather_gated_weight(weight, gat_idx, gf_g, w_gat=w_gat_pre)
            s_g, any_g, used_g, _, near_g, cnt_g = FusedOpenSum.apply(
                x.contiguous(), wg_g, gi_g, gf_g, gv_s, fs_s, ord_s, fill_s, wg_s, fl8, track, want_cnt)
        else:
            xt = x.detach().t().contiguous()
            r_g = _open_sum_sorted(xt, gv_s, fs_s, ord_s, fill_s, wg_s=wg_s, flag=fl8,
                                   want_sum=True, want_cnt=want_cnt, want_any=True, track=track)
            s_g, any_g, used_g, near_g, cnt_g = r_g['sum'], r_g['any'], r_g.get('used'), r_g.get('near'), r_g.get('cnt')
    else:
        xt = x.detach().t().contiguous()
        r_g = _open_sum_sorted(xt, gv_s, fs_s, ord_s, fill_s, flag=fl8, want_cnt=want_cnt, want_any=True, track=track)
        any_g, used_g, near_g, cnt_g = r_g['any'], r_g.get('used'), r_g.get('near'), r_g.get('cnt')
    if track:
        near_stats = near_g if near_stats is None else near_stats + near_g
    term1 = None
    if want_term1:
        dense = _dense_linear_rows(x, weight, gen_idx) if dense_pre is None else dense_pre # (N,Gd)
        dt = torch.result_type(dense, s_g)
        term1 = x.new_empty(N, G, dtype=dt).index_copy(1, gen_idx, dense.to(dt)).index_copy(1, gat_idx, s_g.to(dt))
    cnt = torch.zeros(N, G, dtype=torch.int16, device=dev).index_copy_(1, gat_idx, cnt_g) if want_cnt else None
    if return_plan:
        return term1, any_g, (used_g if count_used else None), cnt, (gv_s, fs_s, fill_s)
    return term1, any_g, (used_g if count_used else None), cnt

class FusedSlots(tuple):
    # 9B3.8 'fused': the open_slot GatedLinear.forward hands to the 4b decode path: just (gi_g,), the inf-padded gated values
    __slots__ = ()
    gi = property(lambda s: s[0])

@torch.no_grad()
def fused_rows_sum(x, weight, gi_g, gf_g, gat_idx, rows):
    # 9B4.1 'fused' decode path: (N,R) first-open slot sum of GATED rows `rows` (global indices, ascending)
    if rows.numel() == 0:
        return x.new_zeros(x.size(0), 0)
    loc = torch.searchsorted(gat_idx, rows)
    gi_r = gi_g.index_select(0, loc).contiguous()
    gf_r = gf_g.index_select(0, loc)
    wg_r = _gather_gated_weight(weight, gat_idx, gf_g).index_select(0, loc)
    return _open_sum(x, gi_r, gf_r.to(torch.int32).contiguous(), slot_pred_values(gi_r, gf_r), wg_r, want_sum=True)['sum']

# ---- 4.7: batched multi-stream FusedOpenSum (1 launch/layer, BT=1024 zero-atomic path, direct dw_gat, coalesced dx) ----
def _bf_cfg(T):
    if T <= 64:
        return 64, 2
    if T <= 128:
        return 128, 4
    if T <= 256:
        return 256, 4
    if T <= 512:
        return 512, 8
    if T <= 1024:
        return 1024, 8
    return 512, 8

if triton is not None:
    @triton.jit
    def _open_sum_sorted_batched_kernel(
        xt_ptr, gv_ptr, fs_ptr, ord_ptr, w_gat_ptr, fill_ptr, flag_ptr,
        sum_ptr, ocnt_ptr, any_ptr, used_ptr, live_s_ptr, cnt_ptr,
        S, T, G, I, K, n_tblocks, eps, band,
        BT: tl.constexpr, SINGLE_BLK: tl.constexpr, SUM: tl.constexpr, OCNT: tl.constexpr,
        ANY: tl.constexpr, USED: tl.constexpr, LIVE: tl.constexpr, TRACK: tl.constexpr,
    ):
        # 4.7 (exact): batched across all S streams. Grid = (G, S * n_tblocks) with g varying fastest so concurrent CTAs
        # share xt[s, :, t0:t0+BT] (<=16 MB, fits in B300 128 MB L2) and w_gat[g, :].
        # When SINGLE_BLK=True (T <= 1024), 1 CTA owns the full (s, g) row -> ZERO atomics on used/cnt!
        g = tl.program_id(0)
        pid_st = tl.program_id(1)
        s_idx = pid_st // n_tblocks
        t_blk = pid_st % n_tblocks
        g64 = g.to(tl.int64)
        s64 = s_idx.to(tl.int64)
        sg64 = s64 * G + g64
        t = t_blk * BT + tl.arange(0, BT)
        tm = t < T
        t64 = t.to(tl.int64)
        fill_g = tl.load(fill_ptr + sg64)
        row_off = sg64 * K

        sum_acc = tl.zeros([BT], dtype=tl.float32)
        cnt_acc = tl.zeros([BT], dtype=tl.int32)
        any_acc = tl.zeros([BT], dtype=tl.int32)
        if USED:
            fl_v = ((tl.load(flag_ptr + s64 * T + t64, mask=tm, other=0) != 0) & tm).to(tl.int32)
        if LIVE:
            one_i8 = (g * 0 + 1).to(tl.int8)
        if TRACK:
            near_acc = tl.zeros([BT], dtype=tl.int32)
            fin_acc = tl.zeros([BT], dtype=tl.int32)

        prev_f = (g * 0 - 1).to(tl.int32)
        xv = tl.zeros([BT], dtype=tl.float32)
        prev_op = tl.zeros([BT], dtype=tl.int32)
        w_cur = (g * 0).to(tl.float32)
        xt_s_off = s64 * I * T

        for s in range(0, fill_g):
            f = tl.load(fs_ptr + row_off + s).to(tl.int32)
            gv = tl.load(gv_ptr + row_off + s)
            if f != prev_f:
                f64 = f.to(tl.int64)
                xv = tl.load(xt_ptr + xt_s_off + f64 * T + t64, mask=tm, other=0.0)
                prev_op = tl.zeros([BT], dtype=tl.int32)
                if SUM:
                    w_cur = tl.load(w_gat_ptr + g64 * I + f64).to(tl.float32)
                prev_f = f
            dist = tl.abs(xv - gv)
            op = ((dist < eps) & tm).to(tl.int32)
            first = op & (1 - prev_op)
            prev_op = op
            if SUM:
                sum_acc += tl.where(first != 0, xv * w_cur, 0.0)
            if OCNT:
                cnt_acc += first
            if ANY:
                any_acc = any_acc | op
            if USED:
                u_s = tl.sum(op & fl_v, axis=0)
                if u_s > 0:
                    orig_k = tl.load(ord_ptr + row_off + s).to(tl.int64)
                    if SINGLE_BLK:
                        tl.store(used_ptr + row_off + orig_k, u_s)
                    else:
                        tl.atomic_add(used_ptr + row_off + orig_k, u_s)
            if LIVE:
                if tl.max(first, axis=0) > 0:
                    tl.store(live_s_ptr + row_off + s, one_i8)
            if TRACK:
                near_acc += ((tl.abs(dist - eps) < band) & tm).to(tl.int32)
                fin_acc += ((dist < float('inf')) & tm).to(tl.int32)

        out_off = sg64 * T + t64 # (S, G, T) layout: 100% coalesced stores
        if SUM:
            tl.store(sum_ptr + out_off, sum_acc, mask=tm)
        if OCNT:
            tl.store(ocnt_ptr + out_off, cnt_acc.to(tl.int16), mask=tm)
        if ANY:
            tl.store(any_ptr + out_off, any_acc.to(tl.int8), mask=tm)
        if TRACK:
            n_sum = tl.sum(near_acc, axis=0)
            f_sum = tl.sum(fin_acc, axis=0)
            if SINGLE_BLK:
                tl.store(cnt_ptr + sg64 * 2, n_sum)
                tl.store(cnt_ptr + sg64 * 2 + 1, f_sum)
            else:
                tl.atomic_add(cnt_ptr + sg64 * 2, n_sum)
                tl.atomic_add(cnt_ptr + sg64 * 2 + 1, f_sum)

    @triton.jit
    def _open_wgrad_sorted_batched_kernel(
        xt_ptr, gout_t_ptr, gv_ptr, fs_ptr, fill_ptr, dw_gat_ptr,
        S, T, G, I, K, n_tblocks, eps, BT: tl.constexpr,
    ):
        # 4.7 (exact): accumulates dL/dw_gat[g, f] directly per unique sorted feature f across all S streams
        # (eliminates (S, G, K) gw buffer + 8x PyTorch gather_backward scatter-adds).
        g = tl.program_id(0)
        pid_st = tl.program_id(1)
        s_idx = pid_st // n_tblocks
        t_blk = pid_st % n_tblocks
        g64 = g.to(tl.int64)
        s64 = s_idx.to(tl.int64)
        sg64 = s64 * G + g64
        t = t_blk * BT + tl.arange(0, BT)
        tm = t < T
        t64 = t.to(tl.int64)
        fill_g = tl.load(fill_ptr + sg64)
        row_off = sg64 * K
        go = tl.load(gout_t_ptr + sg64 * T + t64, mask=tm, other=0.0)

        prev_f = (g * 0 - 1).to(tl.int32)
        xv = tl.zeros([BT], dtype=tl.float32)
        prev_op = tl.zeros([BT], dtype=tl.int32)
        feat_acc = (g * 0).to(tl.float32)
        xt_s_off = s64 * I * T

        for s in range(0, fill_g):
            f = tl.load(fs_ptr + row_off + s).to(tl.int32)
            gv = tl.load(gv_ptr + row_off + s)
            if f != prev_f:
                if prev_f >= 0:
                    if feat_acc != 0.0:
                        tl.atomic_add(dw_gat_ptr + g64 * I + prev_f.to(tl.int64), feat_acc)
                f64 = f.to(tl.int64)
                xv = tl.load(xt_ptr + xt_s_off + f64 * T + t64, mask=tm, other=0.0)
                prev_op = tl.zeros([BT], dtype=tl.int32)
                feat_acc = (g * 0).to(tl.float32)
                prev_f = f
            op = ((tl.abs(xv - gv) < eps) & tm).to(tl.int32)
            first = op & (1 - prev_op)
            prev_op = op
            feat_acc += tl.sum(tl.where(first != 0, go * xv, 0.0), axis=0)
        if prev_f >= 0:
            if feat_acc != 0.0:
                tl.atomic_add(dw_gat_ptr + g64 * I + prev_f.to(tl.int64), feat_acc)

    @triton.jit
    def _feature_sum_open_batched_kernel(
        gout_t_ptr, xt_ptr, gvb_ptr, dvb_ptr, w_gat_ptr, rowb_ptr, start_ptr, gx_t_ptr,
        S, T, G, I, eps, BLOCK_N: tl.constexpr,
    ):
        # 4.7 (exact): 100% coalesced d/dx backward reading gout_t (S, G, T) and xt (S, I, T), skipping slots
        # that open on 0 tokens in the block (10-30x faster than uncoalesced _feature_sum_open_kernel).
        sf = tl.program_id(0)
        s_idx = sf // I
        f = sf % I
        s64 = s_idx.to(tl.int64)
        f64 = f.to(tl.int64)
        sf64 = sf.to(tl.int64)
        t = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        tm = t < T
        t64 = t.to(tl.int64)
        xi = tl.load(xt_ptr + sf64 * T + t64, mask=tm, other=0.0)
        s0 = tl.load(start_ptr + sf64)
        e0 = tl.load(start_ptr + sf64 + 1)
        acc = tl.zeros([BLOCK_N], dtype=tl.float32)
        for j in range(s0, e0):
            gv = tl.load(gvb_ptr + j)
            dv = tl.load(dvb_ptr + j)
            first = (tl.abs(xi - gv) < eps) & (tl.abs(xi - dv) >= eps) & tm
            if tl.max(first.to(tl.int32), axis=0) != 0:
                r = tl.load(rowb_ptr + j).to(tl.int64)
                w = tl.load(w_gat_ptr + r * I + f64).to(tl.float32)
                go = tl.load(gout_t_ptr + (s64 * G + r) * T + t64, mask=first, other=0.0)
                acc += tl.where(first, go * w, 0.0)
        tl.store(gx_t_ptr + sf64 * T + t64, acc, mask=tm)

def _open_sum_sorted_batched(xt, gv_s, fs_s, ord_s, fill_s, w_gat=None, flag=None,
                             want_sum=False, want_cnt=False, want_any=False, want_live=False, track=False):
    # xt: (S, I, T) fp32 contiguous; gv_s/fs_s/ord_s: (S, G, K); fill_s: (S, G) int32; w_gat: (G, I); flag: (S, T) int8
    S, I, T = xt.shape
    G, K = gv_s.size(1), gv_s.size(2)
    dev = xt.device
    BT, nw = _bf_cfg(T)
    n_tblocks = triton.cdiv(T, BT) if T > 0 else 0
    single_blk = (n_tblocks == 1)
    dummy = torch.empty(1, dtype=torch.int8, device=dev)
    out = {}
    if want_sum: out['sum'] = torch.empty(S, G, T, dtype=torch.float32, device=dev)
    if want_cnt: out['cnt'] = torch.empty(S, G, T, dtype=torch.int16, device=dev)
    if want_any: out['any'] = torch.empty(S, G, T, dtype=torch.int8, device=dev)
    if flag is not None: out['used'] = torch.zeros(S, G, K, dtype=torch.int32, device=dev)
    if want_live: out['live_s'] = torch.zeros(S, G, K, dtype=torch.int8, device=dev)
    if track: out['near'] = torch.zeros(S * G, 2, dtype=torch.int32, device=dev)
    if S > 0 and T > 0 and G > 0:
        fl_c = flag.contiguous() if flag is not None else dummy
        wg_c = w_gat.detach().contiguous() if w_gat is not None else gv_s
        _open_sum_sorted_batched_kernel[(G, S * n_tblocks)](
            xt, gv_s.contiguous(), fs_s.contiguous(), ord_s.contiguous(), wg_c, fill_s.contiguous(), fl_c,
            out.get('sum', dummy), out.get('cnt', dummy), out.get('any', dummy),
            out.get('used', dummy), out.get('live_s', dummy), out.get('near', dummy),
            S, T, G, I, K, n_tblocks, gate_eps, near_band,
            BT=BT, SINGLE_BLK=single_blk, SUM=want_sum, OCNT=want_cnt, ANY=want_any,
            USED=flag is not None, LIVE=want_live, TRACK=track, num_warps=nw,
        )
    if 'sum' in out: out['sum'] = out['sum'].transpose(1, 2).contiguous() # (S, T, G)
    if 'cnt' in out: out['cnt'] = out['cnt'].transpose(1, 2).contiguous() # (S, T, G)
    if 'any' in out: out['any'] = out['any'].transpose(1, 2).contiguous().view(torch.bool) # (S, T, G)
    if 'live_s' in out: out['live_s'] = out['live_s'].view(torch.bool)
    if 'near' in out: out['near'] = out['near'].sum(dim=0, dtype=torch.int64)
    return out

class BatchedFusedOpenSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w_gat, gv_s, fs_s, ord_s, fill_s, flag, track, want_cnt, gsc=None):
        # x: (S, T, I) fp32; w_gat: (G, I) fp32/bf16; gv_s/fs_s/ord_s: (S, G, K); fill_s: (S, G) int32
        need_dx = bool(ctx.needs_input_grad[0])
        gv_s = gv_s.contiguous()
        fs_s = fs_s.contiguous()
        ord_s = ord_s.contiguous()
        fill_s = fill_s.contiguous()
        xt = x.detach().float().transpose(1, 2).contiguous() # (S, I, T)
        r = _open_sum_sorted_batched(xt, gv_s, fs_s, ord_s, fill_s, w_gat=w_gat, flag=flag,
                                     want_sum=True, want_cnt=want_cnt, want_any=True, want_live=need_dx, track=track)
        live_s = r['live_s'] if need_dx else torch.empty(0, dtype=torch.bool, device=x.device)
        ctx.save_for_backward(xt, w_gat, gv_s, fs_s, fill_s, live_s)
        ctx._gsc = gsc
        if gsc is not None and (need_dx or ctx.needs_input_grad[1]):
            gsc._in_flight += 1
        outs = (r['sum'], r['any'], r.get('used', torch.empty(0, dtype=torch.int32, device=x.device)),
                r.get('near', torch.zeros(2, dtype=torch.int64, device=x.device)),
                r.get('cnt', torch.empty(0, dtype=torch.int16, device=x.device)))
        ctx.mark_non_differentiable(*outs[1:])
        return outs

    @staticmethod
    def backward(ctx, gout, *_):
        gsc = getattr(ctx, '_gsc', None)
        if gsc is not None and (ctx.needs_input_grad[0] or ctx.needs_input_grad[1]):
            gsc._in_flight = max(0, gsc._in_flight - 1)
        xt, w_gat, gv_s, fs_s, fill_s, live_s = ctx.saved_tensors
        S, I, T = xt.shape
        G, K = gv_s.size(1), gv_s.size(2)
        dev = xt.device
        gout_t = gout.float().transpose(1, 2).contiguous() # (S, G, T)
        gx = gw = None
        if ctx.needs_input_grad[0]:
            gx_t = torch.zeros(S, I, T, dtype=torch.float32, device=dev)
            if S > 0 and T > 0 and G > 0 and live_s.numel() > 0:
                live_idx = live_s.flatten().nonzero().squeeze(1)
                if live_idx.numel() > 0:
                    dv_s = torch.full_like(gv_s, float('inf'))
                    same = (fs_s[:, :, 1:] == fs_s[:, :, :-1]) & (fs_s[:, :, 1:].long() < I)
                    dv_s[:, :, 1:] = torch.where(same, gv_s[:, :, :-1], float('inf'))
                    f_live = fs_s.flatten().index_select(0, live_idx).to(torch.int32)
                    s_live = (live_idx // (G * K)).to(torch.int32)
                    r_live = ((live_idx // K) % G).to(torch.int32)
                    key = s_live * I + f_live
                    skey, perm = torch.sort(key)
                    start = torch.searchsorted(skey, torch.arange(S * I + 1, dtype=torch.int32, device=dev)).to(torch.int32).contiguous()
                    gvb = gv_s.flatten().index_select(0, live_idx).index_select(0, perm).contiguous()
                    dvb = dv_s.flatten().index_select(0, live_idx).index_select(0, perm).contiguous()
                    rowb = r_live.index_select(0, perm).contiguous()
                    BLOCK_N = 128 if T >= 64 else 32
                    nw_dx = 4 if BLOCK_N == 128 else 2
                    _feature_sum_open_batched_kernel[(S * I, triton.cdiv(T, BLOCK_N))](
                        gout_t, xt, gvb, dvb, w_gat.detach().contiguous(), rowb, start, gx_t,
                        S, T, G, I, gate_eps, BLOCK_N=BLOCK_N, num_warps=nw_dx)
            gx = gx_t.transpose(1, 2).contiguous()
        if ctx.needs_input_grad[1]:
            gw = torch.zeros(G, I, dtype=torch.float32, device=dev)
            if S > 0 and T > 0 and G > 0:
                BT, nw = _bf_cfg(T)
                n_tblocks = triton.cdiv(T, BT)
                _open_wgrad_sorted_batched_kernel[(G, S * n_tblocks)](
                    xt, gout_t, gv_s, fs_s, fill_s, gw, S, T, G, I, K, n_tblocks, gate_eps, BT=BT, num_warps=nw)
            if w_gat.dtype != torch.float32:
                gw = gw.to(w_gat.dtype)
        return gx, gw, None, None, None, None, None, None, None, None

class GateSortCache:
    """ 4.7: persistent dirty-tracked sorted gate tables (gv_s, fs_s, ord_s, fill_s, sv, ms) in VRAM.
    Only rows mutated by update_gates or depreciate are re-sorted; untouched rows cost 0 ms.
    Holds live tensor references (prevents CUDA allocator ABA reuse) and clones out-of-place if an
    earlier autograd backward is still in flight (prevents silent saved-tensor mutation). """
    def __init__(self):
        self.gv_s = self.fs_s = self.ord_s = self.fill_s = self.sv = self.ms = self.dirty = None
        self._ver = None
        self._refs = None
        self._in_flight = 0

    @staticmethod
    def _sig(gates, fill, feat, I):
        return (gates.data_ptr(), gates._version, fill.data_ptr(), fill._version, feat.data_ptr(), feat._version, int(I))

    @torch.no_grad()
    def ensure(self, gates, fill, feat, I):
        # gates: (Sg, Gg, K) fp32; fill: (Sg, Gg) int16/int32; feat: (Sg, Gg, K) int16/int32
        Sg, Gg, K = gates.shape
        dev = gates.device
        fs_dt = feat.dtype
        ord_dt = torch.int16 if K <= 32767 else torch.int32
        ms_dt = torch.int16 if K < 32767 else torch.int32
        need_alloc = (self.gv_s is None or self.gv_s.shape != (Sg, Gg, K)
                      or self.gv_s.device != dev or self.fs_s.dtype != fs_dt
                      or self.ord_s.dtype != ord_dt or self.ms.dtype != ms_dt)
        if need_alloc:
            self.gv_s = torch.empty(Sg, Gg, K, dtype=torch.float32, device=dev)
            self.fs_s = torch.empty(Sg, Gg, K, dtype=fs_dt, device=dev)
            self.ord_s = torch.empty(Sg, Gg, K, dtype=ord_dt, device=dev)
            self.fill_s = torch.empty(Sg, Gg, dtype=torch.int32, device=dev)
            self.sv = torch.empty(Sg, Gg, K, dtype=torch.float32, device=dev)
            self.ms = torch.empty(Sg, Gg, K, dtype=ms_dt, device=dev)
            self.dirty = torch.ones(Sg, Gg, dtype=torch.bool, device=dev)
            self._ver = None
            self._refs = None
        sig = self._sig(gates, fill, feat, I)
        if self._ver != sig:
            self.dirty.fill_(True)
        R = Sg * Gg
        if R > 0 and K > 0:
            # If an autograd backward still holds saved references to gv_s/fs_s/fill_s and any row is dirty,
            # clone the tables out-of-place before mutating so pending backward reads exact pre-mutation tensors.
            if self._in_flight > 0 and bool(self.dirty.any()):
                self.gv_s = self.gv_s.clone()
                self.fs_s = self.fs_s.clone()
                self.ord_s = self.ord_s.clone()
                self.fill_s = self.fill_s.clone()
                self.sv = self.sv.clone()
                self.ms = self.ms.clone()
            ext = _get_sixeyes_cuda_ext()
            if (ext is not None and gates.is_cuda and K <= 1024 and gates.dtype == torch.float32
                    and fill.dtype in (torch.int16, torch.int32) and feat.dtype in (torch.int16, torch.int32)):
                ext.dirty_sort_gates_cuda(
                    gates.reshape(R, K).contiguous(), fill.reshape(R).contiguous(), feat.reshape(R, K).contiguous(),
                    self.dirty.reshape(R),
                    self.gv_s.reshape(R, K), self.fs_s.reshape(R, K), self.ord_s.reshape(R, K), self.fill_s.reshape(R),
                    self.sv.reshape(R, K), self.ms.reshape(R, K), int(I))
            else:
                d_idx = self.dirty.reshape(R).nonzero().squeeze(1)
                if d_idx.numel() > 0:
                    g_sub = gates.reshape(R, K).index_select(0, d_idx)
                    f_sub = fill.reshape(R).index_select(0, d_idx)
                    ft_sub = feat.reshape(R, K).index_select(0, d_idx)
                    gi_sub = gate_slots_inf(g_sub, f_sub)
                    gv_u, fs_u, ord_u, fl_u = _sorted_gate_plan(gi_sub, ft_sub, I)
                    self.gv_s.reshape(R, K).index_copy_(0, d_idx, gv_u)
                    self.fs_s.reshape(R, K).index_copy_(0, d_idx, fs_u.to(fs_dt))
                    self.ord_s.reshape(R, K).index_copy_(0, d_idx, ord_u.to(ord_dt))
                    self.fill_s.reshape(R).index_copy_(0, d_idx, fl_u)
                    sv_u, sidx = torch.sort(gi_sub, dim=1, stable=True)
                    new_r = torch.ones_like(sv_u, dtype=torch.bool)
                    new_r[:, 1:] = sv_u[:, 1:] != sv_u[:, :-1]
                    rid = new_r.long().cumsum(dim=1) - 1
                    ms_u = torch.full_like(sidx, K).scatter_reduce_(1, rid, sidx, reduce='amin').gather(1, rid).to(ms_dt)
                    self.sv.reshape(R, K).index_copy_(0, d_idx, sv_u)
                    self.ms.reshape(R, K).index_copy_(0, d_idx, ms_u)
                    self.dirty.fill_(False)
        self._ver = sig
        self._refs = (gates, fill, feat)
        return self.gv_s, self.fs_s, self.ord_s, self.fill_s, self.sv, self.ms

    @torch.no_grad()
    def mark_dirty(self, gates, fill, feat, I, changed, old_sig=None):
        if self.dirty is None or self.dirty.shape != changed.shape:
            self._ver = None
            self._refs = None
            return
        if old_sig is not None and self._ver != old_sig:
            self.dirty.fill_(True)
        else:
            self.dirty |= changed.to(torch.bool)
        self._ver = self._sig(gates, fill, feat, I)
        self._refs = (gates, fill, feat)

    def invalidate(self):
        self._ver = None
        self._refs = None
        if self.dirty is not None:
            self.dirty.fill_(True)

    def clear(self):
        self.gv_s = self.fs_s = self.ord_s = self.fill_s = self.sv = self.ms = self.dirty = None
        self._ver = None
        self._refs = None
        self._in_flight = 0

# ---- 9B3.8, 4a Stage B: gated_kernel 'event' (ethan-48, sparsity_collab/ethan-48/sixeyes_event_9B3.8.py; slot_pred_values
# above is shared with Stage A). The index is rebuilt per call (two sorts of the ~6M occupied slots), or cached for
# non-training layers (event_cache_frozen) ----
# ---- the event index: every occupied slot of every row, sorted by (feature, value) ----
class EventIndex:
    # val, pv (E,) float32: gate value and its predecessor value (dupv); gslot (E,) int32: global slot g * K + k;
    # lslot (E,) int32: the slot in the gated rows' (Gg,K) layout (lrow * K + k), -1 for a general row's slot;
    # off (I+1,) int64: feature f's entries are off[f]:off[f+1]; occ_f (I,) int64: occupied slots per feature (for the
    # finite-distance count); nstep: binary-search steps (the longest feature run's bit length)
    __slots__ = ('val', 'pv', 'gslot', 'lslot', 'off', 'occ_f', 'nstep', 'G', 'Gg', 'K', 'I', 'gated_idx')

@torch.no_grad()
def build_event_index(gi_g, gf_g, general, I):
    # 9B4.1: gated-only event index over (Gg, K) slots (2x fewer slots to sort; lslot == gslot, saves 24 MiB/layer)
    Gg, K = gi_g.shape
    dev = gi_g.device
    gf_l = gf_g.long()
    dupv = slot_pred_values(gi_g, gf_l)
    _, gated_idx = _row_split(general)
    flat_v = gi_g.reshape(-1)
    gslot = (flat_v < float('inf')).nonzero().squeeze(1) # occupied (NaN never opens)
    val = flat_v[gslot]
    feat = gf_l.reshape(-1)[gslot]
    o = torch.sort(val, stable=True).indices
    o = o[torch.sort(feat[o], stable=True).indices]
    gslot, val, feat = gslot[o], val[o], feat[o]
    ix = EventIndex()
    ix.val = val.float().contiguous()
    ix.pv = dupv.reshape(-1)[gslot].contiguous()
    ix.gslot = gslot.to(torch.int32).contiguous()
    ix.lslot = ix.gslot # gated-only: local slot == global gated slot
    ix.off = torch.searchsorted(feat, torch.arange(I + 1, device=dev)).contiguous()
    ix.occ_f = torch.bincount(feat, minlength=I)
    runs = ix.off[1:] - ix.off[:-1]
    ix.nstep = max(1, int(runs.max()).bit_length()) if runs.numel() else 1 # one host sync per build
    ix.G, ix.Gg, ix.K, ix.I = general.numel(), Gg, K, I
    ix.gated_idx = gated_idx
    return ix

def event_index_cached(cache, gate_vals, gate_fill, gate_feat, general, gi, I, max_entries=16):
    # cache: a plain dict owned by the GatedLinear (self.__dict__.setdefault('_event_cache', {})). Keyed on the storage
    # pointer, shape and in-place version of gate_vals, gate_fill, gate_feat and general. The entry holds references to
    # those tensors, so their storage cannot be freed and reused by a new tensor at the same address (which would make a
    # stale entry look current). Frozen layers' gates never change, so they build each sequence's index once; the
    # trained layer's gates change every step (out of place), so it rebuilds every call (a GPU sort of ~6M keys)
    if cache is None:
        return build_event_index(gi, gate_feat, general, I)
    ts = (gate_vals, gate_fill, gate_feat, general)
    key = tuple((t.data_ptr(), tuple(t.shape), tuple(t.stride()), t._version) for t in ts)
    hit = cache.get(key)
    if hit is not None:
        return hit[1]
    ix = build_event_index(gi, gate_feat, general, I)
    if len(cache) >= max_entries:
        cache.pop(next(iter(cache)))
    cache[key] = (ts, ix)
    return ix

# ---- torch reference / fallback (CPU, or CUDA without Triton): gated-only dense (n, Gg, K) chunks ----
def _gated_open_torch(x, wg_g, gi_g, gf_g, dupv_g, general, flagged, track, chunk=None):
    # 9B4.1: gated-only: returns term (N,Gg), cnt_full (N,G) int16 (general 0), open_any_g (N,Gg) bool,
    # used_g (Gg,K) int32 or None, counts (2,) int64 or None
    N, I = x.shape
    Gg, K = gi_g.shape
    G = general.numel()
    _, gated_idx = _row_split(general)
    gf_l = gf_g.long()
    chunk = chunk or max(1, (1 << 24) // max(Gg * K, 1))
    terms, cnts, anys = [], [], []
    used = torch.zeros(Gg, K, dtype=torch.int32, device=x.device) if flagged is not None else None
    counts = torch.zeros(2, dtype=torch.int64, device=x.device) if track else None
    xd = x.detach()
    for n0 in range(0, N, chunk):
        xc = xd[n0:n0 + chunk]
        xs = xc[:, gf_l] # (n,Gg,K)
        dist = (xs - gi_g[None]).abs()
        op = dist < gate_eps
        first = op & ~((xs - dupv_g[None]).abs() < gate_eps)
        cnts.append(first.sum(dim=-1, dtype=torch.int16))
        anys.append(op.any(dim=-1))
        if used is not None:
            used += op[flagged[n0:n0 + chunk]].sum(dim=0, dtype=torch.int32)
        if track:
            counts += torch.stack([((dist - gate_eps).abs() < near_band).sum(), torch.isfinite(dist).sum()])
        terms.append((x[n0:n0 + chunk][:, gf_l] * wg_g[None] * first).sum(dim=-1))
    cnt_full = torch.zeros(N, G, dtype=torch.int16, device=x.device)
    if N > 0:
        cnt_full.index_copy_(1, gated_idx, torch.cat(cnts))
    term_out = torch.cat(terms) if N > 0 else x.new_zeros(0, Gg)
    any_out = torch.cat(anys) if N > 0 else torch.zeros(0, Gg, dtype=torch.bool, device=x.device)
    return term_out, cnt_full, any_out, used, counts

# ---- Triton kernels (GPU; also run on CPU tensors under TRITON_INTERPRET=1 for the tests) ----
if triton is not None:
    @triton.jit
    def _ev_lower_bound(val_ptr, s, e, key, fm, NSTEP: tl.constexpr, STRICT: tl.constexpr):
        # per lane: the first j in [s, e) with val[j] >= key (STRICT: val[j] > key); e if none. NSTEP >= bit length of
        # the longest run, so every lane converges
        lo = s
        hi = e
        for _ in range(NSTEP):
            act = (lo < hi) & fm
            mid = (lo + hi) // 2
            v = tl.load(val_ptr + mid, mask=act, other=0.0)
            if STRICT:
                go = v <= key
            else:
                go = v < key
            lo = tl.where(act & go, mid + 1, lo)
            hi = tl.where(act & (go == 0), mid, hi)
        return lo

    @triton.jit
    def _event_fwd_kernel(x_ptr, flag_ptr, val_ptr, pv_ptr, gslot_ptr, lslot_ptr, w_ptr, off_ptr,
                          term_ptr, cnt_ptr, any_ptr, used_ptr, near_ptr, I, G, Gg, K, eps, band,
                          FB: tl.constexpr, NSTEP: tl.constexpr, USED: tl.constexpr, TRACK: tl.constexpr):
        # one program per (token n, block of FB features). For each lane's feature f: binary-search the window of f's
        # entries whose value can be within eps of x[n,f] (slightly widened; the exact float32 test decides), then walk
        # it. Every open entry sets open_any[n, row] and (flagged token) used[slot]; a credited entry of a gated row
        # (first' = open & ~open(predecessor value)) adds x * w to term[n, lrow] and 1 to cnt[n, lrow]. Lanes are
        # different features, so two lanes can hit the same row: the adds are atomic (their order, and so float rounding
        # of term, is not deterministic; the counts are exact)
        # 9B4.2: grid is (nfb, N) so concurrent CTAs spread across distinct feature blocks first, reducing same-address
        # atomic contention on used_ptr / gwe_ptr when N=8192 (shared_gates=True)
        pid_f = tl.program_id(0)
        n = tl.program_id(1).to(tl.int64)
        f = pid_f * FB + tl.arange(0, FB)
        fm = f < I
        xv = tl.load(x_ptr + n * I + f, mask=fm, other=0.0)
        s = tl.load(off_ptr + f, mask=fm, other=0)
        e = tl.load(off_ptr + f + 1, mask=fm, other=0)
        pad = eps * 1e-3 + (tl.abs(xv) + eps) * 1e-6 + 1e-6 # >> band and >> a few ulp of x: the window is a superset
        a = _ev_lower_bound(val_ptr, s, e, xv - eps - pad, fm, NSTEP, False)
        b = _ev_lower_bound(val_ptr, a, e, xv + eps + pad, fm, NSTEP, True)
        b = tl.where(fm, b, a)
        fl = tl.load(flag_ptr + n) != 0
        L = tl.max(b - a, axis=0)
        near = tl.zeros([FB], dtype=tl.int32)
        for t in range(0, L):
            j = a + t
            m = j < b
            v = tl.load(val_ptr + j, mask=m, other=float('inf'))
            dist = tl.abs(xv - v)
            op = (dist < eps) & m
            if TRACK:
                near += ((tl.abs(dist - eps) < band) & m).to(tl.int32)
            gs = tl.load(gslot_ptr + j, mask=op, other=0)
            row = gs // K
            tl.store(any_ptr + n * G + row, tl.full([FB], 1, tl.int8), mask=op)
            if USED:
                tl.atomic_add(used_ptr + gs, tl.full([FB], 1, tl.int32), mask=op & fl)
            p = tl.load(pv_ptr + j, mask=op, other=float('inf'))
            ls = tl.load(lslot_ptr + j, mask=op, other=-1)
            cred = op & ((tl.abs(xv - p) < eps) == 0) & (ls >= 0) # ~open(predecessor); an inf (no) predecessor never opens
            lr = ls // K
            w = tl.load(w_ptr + j, mask=cred, other=0.0)
            tl.atomic_add(term_ptr + n * Gg + lr, xv * w, mask=cred)
            tl.atomic_add(cnt_ptr + n * Gg + lr, tl.full([FB], 1, tl.int32), mask=cred)
        if TRACK:
            tl.store(near_ptr + n * tl.num_programs(0) + pid_f, tl.sum(near, axis=0))

    @triton.jit
    def _event_bwd_kernel(x_ptr, gout_ptr, val_ptr, pv_ptr, lslot_ptr, w_ptr, off_ptr, gx_ptr, gwe_ptr,
                          I, Gg, K, eps, FB: tl.constexpr, NSTEP: tl.constexpr, GX: tl.constexpr, GW: tl.constexpr):
        # the same windows and credited entries as the forward. gx[n,f] = sum over f's credited entries of
        # gout[n, lrow] * w: one lane owns (n, f), so it is a plain store, in entry order (deterministic).
        # gwe[j] += gout[n, lrow] * x[n,f]: one entry is hit by many tokens (programs), so atomic
        # 9B4.2: grid is (nfb, N) to spread concurrent CTAs across distinct feature blocks
        f = tl.program_id(0) * FB + tl.arange(0, FB)
        n = tl.program_id(1).to(tl.int64)
        fm = f < I
        xv = tl.load(x_ptr + n * I + f, mask=fm, other=0.0)
        s = tl.load(off_ptr + f, mask=fm, other=0)
        e = tl.load(off_ptr + f + 1, mask=fm, other=0)
        pad = eps * 1e-3 + (tl.abs(xv) + eps) * 1e-6 + 1e-6
        a = _ev_lower_bound(val_ptr, s, e, xv - eps - pad, fm, NSTEP, False)
        b = _ev_lower_bound(val_ptr, a, e, xv + eps + pad, fm, NSTEP, True)
        b = tl.where(fm, b, a)
        L = tl.max(b - a, axis=0)
        acc = tl.zeros([FB], dtype=tl.float32)
        for t in range(0, L):
            j = a + t
            m = j < b
            v = tl.load(val_ptr + j, mask=m, other=float('inf'))
            op = (tl.abs(xv - v) < eps) & m
            p = tl.load(pv_ptr + j, mask=op, other=float('inf'))
            ls = tl.load(lslot_ptr + j, mask=op, other=-1)
            cred = op & ((tl.abs(xv - p) < eps) == 0) & (ls >= 0)
            lr = ls // K
            go = tl.load(gout_ptr + n * Gg + lr, mask=cred, other=0.0)
            if GX:
                w = tl.load(w_ptr + j, mask=cred, other=0.0)
                acc += tl.where(cred, go * w, 0.0)
            if GW:
                tl.atomic_add(gwe_ptr + j, go * xv, mask=cred)
        if GX:
            tl.store(gx_ptr + n * I + f, acc, mask=fm)

_EV_FB = 64 # features per program (lanes); tune on the A100

class EventGatedSum(torch.autograd.Function):
    # 9B4.1: gated-only: term (N,Gg), cnt_full (N,G) int16 (general 0), open_any_g (N,Gg) bool, used_g (Gg,K) int32, counts
    @staticmethod
    def forward(ctx, x, wg_g, ix, flagged, track):
        x = x.detach().contiguous().float()
        N, I = x.shape
        G, Gg, K = ix.G, ix.Gg, ix.K
        dev = x.device
        w = wg_g.detach().reshape(-1).float().index_select(0, ix.lslot.clamp(min=0).long()).contiguous() # entry weights
        term = torch.zeros(N, Gg, dtype=torch.float32, device=dev)
        cnt = torch.zeros(N, Gg, dtype=torch.int32, device=dev)
        anyo = torch.zeros(N, Gg, dtype=torch.int8, device=dev)
        used = torch.zeros(Gg * K, dtype=torch.int32, device=dev) if flagged is not None else torch.zeros(1, dtype=torch.int32, device=dev)
        nfb = triton.cdiv(I, _EV_FB)
        near = torch.zeros(N * nfb if track else 1, dtype=torch.int32, device=dev)
        fl = (flagged.to(torch.int8) if flagged is not None else torch.zeros(N, dtype=torch.int8, device=dev)).contiguous()
        # 9B4.2: bucket NSTEP to multiples of 4 (>=12) to avoid ~10 Triton JIT recompiles as gates fill, and launch (nfb, N)
        nstep_k = max(12, ((ix.nstep + 3) // 4) * 4)
        if N > 0 and ix.val.numel() > 0:
            _event_fwd_kernel[(nfb, N)](x, fl, ix.val, ix.pv, ix.gslot, ix.lslot, w, ix.off, term, cnt, anyo, used, near,
                                        I, Gg, Gg, K, gate_eps, near_band, FB=_EV_FB, NSTEP=nstep_k,
                                        USED=flagged is not None, TRACK=bool(track))
        gated_idx = ix.gated_idx
        cnt_full = torch.zeros(N, G, dtype=torch.int16, device=dev)
        if N > 0:
            cnt_full[:, gated_idx] = cnt.to(torch.int16)
        counts = None
        if track: # finite distances: an occupied slot's distance is finite iff x[n, its feature] is finite
            fin = (torch.isfinite(x).sum(dim=0, dtype=torch.int64) * ix.occ_f).sum()
            counts = torch.stack([near.sum(dtype=torch.int64), fin])
        ctx.ix = ix
        ctx.save_for_backward(x, w)
        ctx.wg_shape = wg_g.shape
        outs = (term, cnt_full, anyo.view(torch.bool), used.view(Gg, K) if flagged is not None else None, counts)
        ctx.mark_non_differentiable(*[o for o in outs[1:] if o is not None])
        return outs

    @staticmethod
    def backward(ctx, gterm, *_):
        x, w = ctx.saved_tensors
        ix = ctx.ix
        N, I = x.shape
        want_x, want_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        gx = torch.zeros(N, I, dtype=torch.float32, device=x.device) if want_x else torch.zeros(1, device=x.device)
        gwe = torch.zeros(ix.val.numel(), dtype=torch.float32, device=x.device) if want_w else torch.zeros(1, device=x.device)
        nstep_k = max(12, ((ix.nstep + 3) // 4) * 4)
        if N > 0 and ix.val.numel() > 0 and (want_x or want_w):
            _event_bwd_kernel[(triton.cdiv(I, _EV_FB), N)](x, gterm.contiguous().float(), ix.val, ix.pv, ix.lslot, w, ix.off,
                                                           gx, gwe, I, ix.Gg, ix.K, gate_eps, FB=_EV_FB, NSTEP=nstep_k,
                                                           GX=want_x, GW=want_w)
        gw = None
        if want_w:
            gw = torch.zeros(ctx.wg_shape[0] * ctx.wg_shape[1], dtype=torch.float32, device=x.device)
            if ix.val.numel() > 0:
                gw.index_add_(0, ix.lslot.long(), gwe)
            gw = gw.view(ctx.wg_shape)
        return (gx if want_x else None), gw, None, None, None

# ---- the one call that replaces gate_open_slots + first_open_counts + gated_feature_matmul in GatedLinear.forward ----
def gated_open_matmul(x, weight, gi_g, gf_g, general, flagged=None, track=False, kernel='event', cache=None, gate_state=None,
                      rows=None, dense_pre=None, w_gat_pre=None):
    # 9B4.1/4.5: gated-only: gi_g, gf_g are (Gg,K). Returns term1 (N,G) or (N,R), cnt (N,G) int16, open_any_g (N,Gg) bool,
    # used_g (Gg,K) int32 or None, counts (2,) int64 or None
    general_idx, gated_idx = _row_split(general)
    N, G = x.size(0), weight.size(0)
    wg_g = _gather_gated_weight(weight, gated_idx, gf_g, w_gat=w_gat_pre) # (Gg,K) fp32
    use_triton = triton is not None and kernel == 'event' and (x.is_cuda or _interpret())
    if use_triton:
        if gate_state is not None:
            ix = event_index_cached(cache, *gate_state, general, gi_g, x.size(1))
        else:
            ix = build_event_index(gi_g, gf_g, general, x.size(1))
        gated, cnt, open_any_g, used_g, counts = EventGatedSum.apply(x, wg_g, ix, flagged, track)
    else:
        with torch.no_grad():
            dupv = slot_pred_values(gi_g, gf_g)
        gated, cnt, open_any_g, used_g, counts = _gated_open_torch(x, wg_g, gi_g, gf_g, dupv, general, flagged, track)
    if rows is None:
        dense = _dense_linear_rows(x, weight, general_idx) if dense_pre is None else dense_pre # (N,Gd)
        dt = torch.result_type(dense, gated)
        out = x.new_empty(N, G, dtype=dt)
        term1 = out.index_copy(1, general_idx, dense.to(dt)).index_copy(1, gated_idx, gated.to(dt))
        return term1, cnt, open_any_g, used_g, counts
    lpos = torch.full((G,), -1, dtype=torch.long, device=x.device)
    lpos[gated_idx] = torch.arange(gated_idx.numel(), device=x.device)
    sel_gen = general[rows]
    r_gen, r_gat = sel_gen.nonzero().squeeze(1), (~sel_gen).nonzero().squeeze(1)
    if r_gen.numel():
        dense = _dense_linear_rows(x, weight, rows[r_gen])
    else:
        dense = x.new_zeros(N, 0)
    dt = torch.result_type(dense, gated)
    out = x.new_empty(N, rows.numel(), dtype=dt)
    term1 = out.index_copy(1, r_gen, dense.to(dt)).index_copy(1, r_gat, gated[:, lpos[rows[r_gat]]].to(dt))
    return term1, cnt, open_any_g, used_g, counts

def _interpret():
    import os
    return os.environ.get('TRITON_INTERPRET', '0') == '1'

class EventSlots(tuple):
    # 9B3.8 'event' (58fcd9): the open_slot GatedLinear.forward hands to the 4b decode path: (term (N,Gg) the gated rows'
    # slot sums from gated_open_matmul, lpos (G,) each row's position among the gated rows, -1 for general rows)
    __slots__ = ()
    term = property(lambda s: s[0])
    lpos = property(lambda s: s[1])

def block_dispatch_linear2(h, active, lin, unit_general, block):
    # 9B3.7-sparse / 9B4.1 / prod-online: supports fp32, frozen bf16, and SplitOnlineLinear2 weights
    if isinstance(lin, SplitOnlineLinear2):
        return lin(h * active)
    gen_idx, gat_idx = _row_split(unit_general)
    w_dt = lin.weight.dtype
    hb = h.to(w_dt) if h.dtype != w_dt else h
    b = lin.bias.to(w_dt) if (lin.bias is not None and lin.bias.dtype != w_dt) else lin.bias
    out = F.linear(hb.index_select(1, gen_idx), lin.weight.index_select(1, gen_idx), b).float()
    nb = -(-gat_idx.numel() // block)
    if nb == 0:
        return out
    pad = nb * block - gat_idx.numel()
    act = F.pad(active.index_select(1, gat_idx), (0, pad)).view(-1, nb, block).any(dim=-1) # (N,nb)
    nz_b, nz_t = act.t().nonzero(as_tuple=True) # one host sync for all blocks
    counts = torch.bincount(nz_b, minlength=nb).tolist()
    toks = nz_t.split(counts)
    for b_i in range(nb):
        if counts[b_i] == 0:
            continue
        cols = gat_idx[b_i * block:(b_i + 1) * block]
        tok = toks[b_i]
        part = (hb.index_select(0, tok).index_select(1, cols) @ lin.weight.index_select(1, cols).t()).float()
        out = out.index_add(0, tok, part)
    return out

# ---- 9B3.8, 4b decode path (ethan-8b, sparsity_collab/ethan-8b_38_decode.py) ----
def unit_select(g, unit_cnt2, ug, frac, h=None):
    # 9B3.8 (8b): the per-token unit mask of 9B3.7-sparse's GatedBranch.forward, factored out unchanged so the decode
    # path and the masked dense path select identically. g (T,inter) gate pre-activations (out1's gate half), unit_cnt2
    # (T, 2*inter) first-open counts per linear1 row (GatedLinear.last_open_cnt of one sequence), ug (inter,) general
    # unit flag, frac the keep fraction or None, h (T,inter) only for unit_rank 'h'. Returns active (T,inter) bool
    inter = g.size(-1)
    unit_cnt = unit_cnt2[..., :inter].int() + unit_cnt2[..., inter:].int()
    passed = unit_cnt >= unit_min_open
    if unit_scope == 'all':
        passed = passed | ug # general units: no open-count test, they compete on unit_rank only
    if frac is not None: # k-WTA over the competing units on each token
        score = {'h': lambda: h.detach().abs(), 'gate': lambda: F.silu(g.detach()).abs(),
                 'count': lambda: unit_cnt.float()}[unit_rank]()
        if unit_scope == 'all': # 9B4.2/4.7: O(N) bit-exact CUDA radix selection (fallback to torch.sort)
            kk = max(1, int(round(frac * inter)))
            c = score.masked_fill(~passed, -1)
            ext = _get_sixeyes_cuda_ext()
            if ext is not None and c.is_cuda and c.dtype == torch.float32:
                c2 = c.reshape(-1, inter).contiguous()
                passed = ext.unit_select_cuda(c2, kk).view_as(passed)
            else:
                # stable descending order: ties keep the lower unit index first
                top = torch.sort(c, dim=-1, descending=True, stable=True).indices[..., :kk]
                passed = torch.zeros_like(passed).scatter_(-1, top, True) & (c >= 0)
        else:
            gat = _row_split(ug)[1]
            kk = max(1, int(round(frac * gat.numel())))
            c = score.index_select(-1, gat).masked_fill(~passed.index_select(-1, gat), -1)
            ext = _get_sixeyes_cuda_ext()
            if ext is not None and c.is_cuda and c.dtype == torch.float32:
                c2 = c.reshape(-1, gat.numel()).contiguous()
                win = ext.unit_select_cuda(c2, kk).view_as(c)
            else:
                top = torch.sort(c, dim=-1, descending=True, stable=True).indices[..., :kk]
                win = torch.zeros_like(c, dtype=torch.bool).scatter_(-1, top, True) & (c >= 0)
            passed = torch.zeros_like(passed).index_copy_(-1, gat, win)
    return passed if unit_scope == 'all' else ug | passed

@torch.no_grad()
def gated_rows_matmul(x, weight, gf_g, general, open_slot, rows, compiled=True):
    # 9B4.1: gated-only gf_g (Gg,K), open_slot over Gg gated rows -> (N,R) for global `rows` (ascending)
    N = x.size(0)
    _, gat_idx = _row_split(general)
    gen_r = general.index_select(0, rows)
    rg, rd = rows[~gen_r], rows[gen_r] # gated / general global row indices
    rg_loc = torch.searchsorted(gat_idx, rg) if rg.numel() else rg
    if isinstance(open_slot, FusedSlots): # 9B3.8 'fused'
        gated = fused_rows_sum(x, weight, open_slot.gi, gf_g, gat_idx, rg)
    elif isinstance(open_slot, EventSlots): # 9B3.8 'event'
        gated = open_slot.term.index_select(1, rg_loc)
    else:
        if rg.numel() == 0:
            gated = x.new_zeros(N, 0)
        else:
            if isinstance(open_slot, OpenFirst):
                first = open_slot.first
            else:
                first = _first_open(open_slot, gf_g)[0]
            gf_r = gf_g.index_select(0, rg_loc).long()
            wg_r = _gather_gated_weight(weight, gat_idx, gf_g).index_select(0, rg_loc)
            if x.is_cuda and compiled:
                _dyn_tokens(x, first)
                gated = _gg_fwd_rows(x, gf_r, wg_r, first, rg_loc)
            else:
                gated = (x[:, gf_r] * wg_r[None] * first[:, rg_loc]).sum(dim=-1)
    dense = _dense_linear_rows(x, weight, rd) if rd.numel() else x.new_zeros(N, 0)
    dt = torch.result_type(dense, gated)
    out = x.new_zeros(N, rows.numel(), dtype=dt)
    pos = torch.arange(rows.numel(), device=x.device)
    return out.index_copy(1, pos[gen_r], dense.to(dt)).index_copy(1, pos[~gen_r], gated.to(dt))

@torch.no_grad()
def decode_linear1_term1(lin, x2, gate_feat_g, open_slot, open_any_g, flagged, nmda_state, select, retained=None):
    # 9B4.1: gated-only: open_any_g (N,Gg), retained (Gg,), nmda_state over Gg gated rows.
    # General rows have term2 = 0; gated rows scatter term2 onto the gate half [0, inter)
    N, G = x2.size(0), lin.out_features
    inter = G // 2
    dev = x2.device
    gat_idx = _row_split(lin.general)[1]
    scale = lin.gated_scale()
    scale_g = scale.index_select(0, gat_idx)
    if retained is None:
        nmda_vals, nmda_idx, nmda_age = nmda_state
        nmda_active = nmda_age > 0
        n_active = nmda_active.sum(dim=-1)
        if nmda_idx.ndim == 3:
            ret_list = []
            for b_i in range(nmda_idx.size(0)):
                wg_n = _gather_gated_weight(lin.weight, gat_idx, nmda_idx[b_i])
                ret_list.append((wg_n * nmda_vals[b_i] * nmda_active[b_i]).sum(dim=-1) * torch.rsqrt(n_active[b_i].clamp(min=1).float()))
            retained = torch.stack(ret_list, dim=0)
        else:
            wg_n = _gather_gated_weight(lin.weight, gat_idx, nmda_idx)
            retained = (wg_n * nmda_vals * nmda_active).sum(dim=-1) * torch.rsqrt(n_active.clamp(min=1).float())
    if retained.ndim == 2: # (B, Gg) -> (B*T, Gg)
        B_r = retained.size(0)
        T_r = N // B_r
        ret_tok = retained[:, None, :].expand(B_r, T_r, -1).reshape(N, -1)
    else:
        ret_tok = retained[None, :]
    term2_g = (flagged[:, None] & open_any_g) * (ret_tok * scale_g) # (N,Gg)
    gate_rows = torch.arange(inter, device=dev)
    t1g = gated_rows_matmul(x2, lin.weight, gate_feat_g, lin.general, open_slot, gate_rows)
    g = t1g * scale[:inter]
    if lin.bias is not None:
        g = g + lin.bias[:inter]
    g_mask = gat_idx < inter
    if bool(g_mask.any()):
        g = g.clone()
        g[:, gat_idx[g_mask]] = g[:, gat_idx[g_mask]] + term2_g[:, g_mask]
    active = select(g, lin.last_open_cnt.view(N, G))
    need = active.any(dim=0).nonzero().squeeze(1) # units active on some token
    term1 = x2.new_zeros(N, G, dtype=t1g.dtype)
    term1[:, :inter] = t1g
    if need.numel():
        term1[:, inter + need] = gated_rows_matmul(x2, lin.weight, gate_feat_g, lin.general, open_slot, inter + need, compiled=False)
    return term1, active

def linear2_t(branch):
    # 9B3.8 (8b) / prod-online: W2^T (inter, hidden) contiguous, cached on the branch, rebuilt when linear2.weight changes
    if isinstance(branch.linear2, SplitOnlineLinear2):
        return branch.linear2.cached_gat_t()
    w = branch.linear2.weight
    key = (w.device, w._version, w.data_ptr(), w.dtype)
    hit = branch.__dict__.get('_w2t')
    if hit is None or hit[0] != key:
        hit = (key, w.detach().t().contiguous())
        branch.__dict__['_w2t'] = hit
    return hit[1]

@torch.no_grad()
def embedding_bag_linear2(h, active, lin, w2t=None):
    # 9B3.8 / 9B4.1 / prod-online: supports fp32, frozen bf16, and SplitOnlineLinear2 weights, returns fp32
    if isinstance(lin, SplitOnlineLinear2):
        return lin.decode_forward(h, active, w2_gat_t=w2t)
    w2t = lin.weight.t().contiguous() if w2t is None else w2t
    tok, unit = active.nonzero(as_tuple=True) # row-major: grouped by token, ascending
    offsets = torch.zeros(h.size(0), dtype=torch.long, device=h.device)
    offsets[1:] = active.sum(dim=1).cumsum(0)[:-1]
    out = F.embedding_bag(unit, w2t, offsets, mode='sum', per_sample_weights=h[tok, unit].to(w2t.dtype)).float()
    return out if lin.bias is None else out + lin.bias.float()

# ---- 9B3.8, 4b eval diagnostics (ethan-8b, sparsity_collab/ethan-8b_38_diag.py) ----
class SparseDiag:
    # 9B3.8 (8b): accumulates activity-sparsity diagnostics over an eval pass. update() per sequence, report() once
    HB = 101 # per-token active-fraction histogram bins (0, 0.01, ..., 1)

    def __init__(self, inter):
        self.inter = inter
        self.m = None # moments for corr(count, |h|): n, sx, sy, sxx, syy, sxy (float64)
        self.e = None # energies: total, count-top10, oracle-top10, kept by mask, oracle at the mask's size (float64)
        self.unit_fire = None # (inter,) int64 active tokens per unit
        self.tok_hist = None # (HB,) int64 per-token active fraction
        self.tokens = 0
        self.comp = None

    @torch.no_grad()
    def update(self, h, unit_cnt, active, gen=None):
        # h (T,inter) pre-mask h, unit_cnt (T,inter) first-open slots (gate + up row), active (T,inter) bool,
        # gen (inter,) bool general units that do not compete (unit_scope 'gated'), or None (every unit competes)
        dev = h.device
        T, U = h.shape
        comp = torch.ones(U, dtype=torch.bool, device=dev) if gen is None else ~gen
        gated = ~gen if gen is not None else (unit_cnt > 0).any(0) # units with gate slots (general rows count 0)
        a = h.detach().abs().double()
        e2 = a.pow(2)
        # corr over (token, gated unit) pairs
        x = unit_cnt[:, gated].double().flatten()
        y = a[:, gated].flatten()
        mom = torch.stack([torch.tensor(float(x.numel()), dtype=torch.float64, device=dev), x.sum(), y.sum(),
                           x.pow(2).sum(), y.pow(2).sum(), (x * y).sum()])
        self.m = mom if self.m is None else self.m + mom
        # top-10% routing among gated units by count (ties at random, as a router would break them) vs oracle
        eg = e2[:, gated]
        k10 = max(1, int(round(0.1 * eg.size(1))))
        # 9B3.8 (58fcd9): a fixed pseudo-random tie-break instead of torch.rand, so the eval never draws from the global RNG
        ar = torch.arange(eg.numel(), device=dev, dtype=torch.int64).view(eg.shape)
        noise = ((ar * 2654435761) % 1000003).double() / 1000003 * 1e-3
        by_cnt = eg.gather(1, (unit_cnt[:, gated].double() + noise).topk(k10, dim=1).indices).sum()
        orc10 = eg.topk(k10, dim=1).values.sum()
        # energy kept by the mask among competing units, and the oracle at the same count per token
        ec = e2[:, comp]
        ac = active[:, comp]
        kept = (ec * ac).sum()
        n_act = ac.sum(1)
        srt = ec.sort(dim=1, descending=True).values.cumsum(1)
        orc_m = torch.where(n_act > 0, srt.gather(1, (n_act - 1).clamp(min=0)[:, None])[:, 0], 0.0).sum()
        en = torch.stack([eg.sum(), by_cnt, orc10, kept, orc_m, ec.sum()])
        self.e = en if self.e is None else self.e + en
        # fire rates
        uf = active.sum(0, dtype=torch.int64)
        self.unit_fire = uf if self.unit_fire is None else self.unit_fire + uf
        tf = (n_act.double() / max(int(comp.sum()), 1) * (self.HB - 1)).round().long()
        th = torch.bincount(tf, minlength=self.HB)
        self.tok_hist = th if self.tok_hist is None else self.tok_hist + th
        self.tokens += T
        self.comp = comp

    @torch.no_grad()
    def report(self):
        # dict of floats (keys prefixed for distill_report); empty if nothing was collected
        if self.m is None:
            return {}
        n, sx, sy, sxx, syy, sxy = self.m.tolist()
        cov = sxy / n - (sx / n) * (sy / n)
        vx, vy = sxx / n - (sx / n) ** 2, syy / n - (sy / n) ** 2
        corr = cov / max((vx * vy) ** 0.5, 1e-30)
        eg, by_cnt, orc10, kept, orc_m, ec = self.e.tolist()
        fire = (self.unit_fire[self.comp].double() / max(self.tokens, 1))
        q = lambda t, p: float(torch.quantile(t, p)) if t.numel() else float('nan')
        cdf = self.tok_hist.double().cumsum(0) / self.tok_hist.sum().clamp(min=1)
        tq = lambda p: float(torch.searchsorted(cdf, torch.tensor(p, dtype=torch.float64, device=cdf.device))) / (self.HB - 1)
        top = fire.sort(descending=True).values
        n1 = max(1, top.numel() // 100)
        hist = torch.histc(fire.float(), bins=10, min=0.0, max=1.0)
        return {'corr_cnt_h': corr, 'cap_cnt10': by_cnt / max(eg, 1e-30), 'cap_orc10': orc10 / max(eg, 1e-30),
                'mask_energy': kept / max(ec, 1e-30), 'mask_energy_orc': orc_m / max(ec, 1e-30),
                'tok_act_p10': tq(0.1), 'tok_act_p50': tq(0.5), 'tok_act_p90': tq(0.9),
                'unit_fire_p10': q(fire, 0.1), 'unit_fire_p50': q(fire, 0.5), 'unit_fire_p90': q(fire, 0.9),
                'unit_never': float((fire == 0).double().mean()), 'top1pct_share': float(top[:n1].sum() / top.sum().clamp(min=1e-30)),
                'unit_fire_hist': [int(v) for v in hist.tolist()]}

    @staticmethod
    def format(m):
        return (f'corr(count,|h|) {m["corr_cnt_h"]:+.3f} (count top10% keeps {m["cap_cnt10"]:.3f} of gated h energy, oracle '
                f'{m["cap_orc10"]:.3f}, random 0.100); mask keeps {m["mask_energy"]:.3f} of h energy (oracle at the same '
                f'size {m["mask_energy_orc"]:.3f}); active per token p10/p50/p90 {m["tok_act_p10"]:.2f}/{m["tok_act_p50"]:.2f}/'
                f'{m["tok_act_p90"]:.2f}; unit fire rate p10/p50/p90 {m["unit_fire_p10"]:.3f}/{m["unit_fire_p50"]:.3f}/'
                f'{m["unit_fire_p90"]:.3f}, never {m["unit_never"]:.3f}, busiest 1% take {m["top1pct_share"]:.3f}; '
                f'fire-rate hist (0-1, 10 bins) {m["unit_fire_hist"]}')

class CompactGatedWeight:
    # 9B3.8 / 9B4.1 (compact_frozen): frozen GatedLinear weight with gated rows stored compactly (int16 cols when I<32767,
    # fp32 vals, optional bf16 wgen via enable_bf16_, gated-only extra_cols and bit-packed donor_init).
    requires_grad = False

    def __init__(self, weight, general, cand_rows, cand, extra_cols, donor_init_packed=None, cand_len=None):
        # weight (G,I) dense; general (G,) bool; cand_rows (Gg,) ascending; cand (Gg,m) int16/long;
        # extra_cols: list of (Gg, *) int16/long tensors; donor_init_packed: (Gg, ceil(I/8)) uint8 or None;
        # cand_len: optional (Gg,) int per-neuron active candidate counts (<= m)
        G, I = weight.shape
        gen_idx, gat_idx = _row_split(general)
        if not torch.equal(cand_rows, gat_idx):
            raise ValueError('CompactGatedWeight: pot_candidates rows differ from the gated rows')
        self.shape = weight.shape
        self.device = weight.device
        self.dtype = weight.dtype
        self.general = general
        self.wgen = weight.detach().index_select(0, gen_idx).contiguous() # (Gd,I)
        cand_need = cand.long()
        if cand_len is not None and cand_need.size(1) > 0:
            valid_c = torch.arange(cand_need.size(1), device=cand.device)[None, :] < cand_len.long()[:, None]
            cand_need = torch.where(valid_c, cand_need, I)
        need = torch.cat([cand_need] + [c.long() for c in extra_cols], dim=1) # (Gg,*) with repeats
        need = torch.sort(need, dim=1).values
        dup = torch.zeros_like(need, dtype=torch.bool)
        dup[:, 1:] = need[:, 1:] == need[:, :-1]
        need = need.masked_fill(dup, I) # repeats -> sentinel I (sorted to the end below)
        C = int((~dup).sum(dim=1).max()) if need.numel() else 0
        cols_l = torch.sort(need, dim=1).values[:, :max(C, 1)].contiguous()
        self.cols = cols_l.to(torch.int16).contiguous() if I < 32767 else cols_l # (Gg,C) ascending, padded with I
        w_g = weight.detach().index_select(0, gat_idx).float()
        self.vals = torch.where(cols_l < I, w_g.gather(1, cols_l.clamp(max=I - 1)), 0.0).contiguous() # (Gg,C) fp32
        self.dinit = None # (Gg,C) bool, donor_init at the kept columns (False on the padding)
        if donor_init_packed is not None:
            o = torch.arange(gat_idx.numel(), device=weight.device)[:, None]
            self.dinit = (get_donor_init(donor_init_packed, o, cols_l.clamp(max=I - 1)) & (cols_l < I)).contiguous()
        self.gen_idx, self.gat_idx = gen_idx, gat_idx
        self.cand_rows, self.cand = cand_rows, cand

    def enable_bf16_(self):
        # 9B4.1: cast dense general rows to bf16 for tensor-core GEMMs while keeping compact gated vals in fp32
        old = self.wgen.numel() * self.wgen.element_size()
        self.wgen = self.wgen.to(torch.bfloat16).contiguous()
        return old - self.wgen.numel() * self.wgen.element_size()

    def size(self, d=None):
        return self.shape if d is None else self.shape[d]

    def detach(self):
        return self

    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in (self.wgen, self.cols, self.vals, self.dinit) if t is not None)

    def _lookup(self, idx_g):
        # idx_g (Gg,K) int/long columns of the gated rows -> (Gg,K) fp32 weights (0.0 where not kept)
        q = idx_g.to(self.cols.dtype).contiguous()
        p = torch.searchsorted(self.cols, q).clamp_(max=self.cols.size(1) - 1)
        hit = self.cols.gather(1, p) == q
        return torch.where(hit, self.vals.gather(1, p), 0.0), hit

    def gather_gated(self, idx_g):
        # 9B4.1: fast gated-only gather (Gg,K) -> (Gg,K) fp32 without touching general rows
        return self._lookup(idx_g)[0]

    def gather(self, dim, idx):
        # = weight.gather(1, idx) for idx (G,K) long (kept for compatibility)
        if dim != 1 or idx.dim() != 2 or idx.size(0) != self.shape[0]:
            raise ValueError('CompactGatedWeight.gather supports only gather(1, idx) with one index row per weight row')
        out = torch.empty(idx.shape, dtype=torch.float32, device=self.device)
        out.index_copy_(0, self.gen_idx, self.wgen.gather(1, idx.index_select(0, self.gen_idx).long()).float())
        out.index_copy_(0, self.gat_idx, self._lookup(idx.index_select(0, self.gat_idx))[0])
        return out

    def index_select(self, dim, rows):
        # = weight.index_select(0, rows): only the general rows (dense GEMM) are available
        if dim == 0 and (rows is self.gen_idx or torch.equal(rows, self.gen_idx)):
            return self.wgen
        pos = torch.searchsorted(self.gen_idx, rows).clamp_(max=max(self.gen_idx.numel() - 1, 0)) # a subset (decode path)
        if dim != 0 or rows.numel() and not bool((self.gen_idx.index_select(0, pos) == rows).all()):
            raise ValueError('CompactGatedWeight.index_select supports only general rows')
        return self.wgen.index_select(0, pos)

    def birth_weight(self, g_loc, f, donor):
        # 9B4.1: g_loc (n,) local gated row indices 0..Gg-1, f (n,) int/long features -> (n,) fp32 weights
        if self.dinit is None:
            raise RuntimeError('CompactGatedWeight.birth_weight needs donor_init_packed (pass it to the constructor)')
        f_l = f.long()
        g_full = self.gat_idx[g_loc]
        w = self.wgen[torch.searchsorted(self.gen_idx, donor[g_full]), f_l].float()
        if g_loc.numel() == 0:
            return w
        Gg, C = self.cols.shape
        stride = self.shape[1] + 1 # columns 0..I (I = padding)
        keys = (self.cols.long() + torch.arange(Gg, device=self.cols.device)[:, None] * stride).reshape(-1)
        q = g_loc.long() * stride + f_l
        p = torch.searchsorted(keys, q).clamp_(max=keys.numel() - 1)
        if not bool((keys[p] == q).all()):
            raise RuntimeError('CompactGatedWeight.birth_weight: a retained feature is not among the kept columns')
        return torch.where(self.dinit.reshape(-1)[p], self.vals.reshape(-1)[p].float(), w)

    def covers(self, idx_g, live):
        # coverage check: every column of idx_g (Gg,K) where live (Gg,K) bool is kept
        return bool((self._lookup(idx_g)[1] | ~live).all())

class SplitOnlineWeight:
    # prod-online: splits GatedLinear.weight into frozen bf16 general rows (weight_gen buffer) + trainable fp32 gated
    # rows (weight_gat nn.Parameter) so 8-bit AdamW only tracks the gated half (~4.5 GiB across 32 layers) while general
    # rows run fast bf16 tensor-core GEMMs with zero optimizer states.
    def __init__(self, lin):
        self._lin = lin
        G = lin.out_features
        I = lin.in_features
        self.shape = (G, I)
        gen_idx, gat_idx = _row_split(lin.general)
        self.gen_idx = gen_idx
        self.gat_idx = gat_idx
        dev = lin.weight_gat.device
        self.gen_loc = torch.full((G,), -1, dtype=torch.long, device=dev)
        if gen_idx.numel() > 0:
            self.gen_loc[gen_idx] = torch.arange(gen_idx.numel(), device=dev)
        self.gat_loc = torch.full((G,), -1, dtype=torch.long, device=dev)
        if gat_idx.numel() > 0:
            self.gat_loc[gat_idx] = torch.arange(gat_idx.numel(), device=dev)
        self.donor_gen_loc = self.gen_loc[lin.donor.index_select(0, gat_idx)] if gat_idx.numel() > 0 else torch.empty(0, dtype=torch.long, device=dev)

    @property
    def wgen(self):
        return self._lin.weight_gen

    @property
    def wgat(self):
        return self._lin.weight_gat

    @property
    def device(self):
        return self._lin.weight_gat.device

    @property
    def dtype(self):
        return self._lin.weight_gat.dtype

    @property
    def requires_grad(self):
        return self._lin.weight_gat.requires_grad

    @property
    def is_cuda(self):
        return self._lin.weight_gat.is_cuda

    @property
    def _version(self):
        return self._lin.weight_gat._version

    def data_ptr(self):
        return self._lin.weight_gat.data_ptr()

    def is_contiguous(self):
        return False

    def size(self, d=None):
        return self.shape if d is None else self.shape[d]

    def detach(self):
        return self

    def gather_gated(self, idx_g):
        return self._lin.weight_gat.gather(1, idx_g.long())

    def index_select(self, dim, rows):
        if dim != 0:
            raise ValueError('SplitOnlineWeight.index_select supports only dim=0')
        if rows is self.gen_idx or (rows.numel() == self.gen_idx.numel() and torch.equal(rows, self.gen_idx)):
            return self._lin.weight_gen
        if rows is self.gat_idx or (rows.numel() == self.gat_idx.numel() and torch.equal(rows, self.gat_idx)):
            return self._lin.weight_gat
        if rows.numel() == 0:
            return self._lin.weight_gen.new_empty(0, self.shape[1])
        gl = self.gen_loc.index_select(0, rows)
        if bool((gl >= 0).all()):
            return self._lin.weight_gen.index_select(0, gl)
        tl = self.gat_loc.index_select(0, rows)
        if bool((tl >= 0).all()):
            return self._lin.weight_gat.index_select(0, tl)
        # Mixed general + gated rows (rare): assemble fp32
        out = self._lin.weight_gat.new_empty(rows.numel(), self.shape[1])
        is_g = gl >= 0
        if bool(is_g.any()):
            out[is_g] = self._lin.weight_gen.index_select(0, gl[is_g]).float()
        if bool((~is_g).any()):
            out[~is_g] = self._lin.weight_gat.index_select(0, tl[~is_g])
        return out

    def birth_weight(self, g_loc, f, donor_init_packed):
        f_l = f.long()
        is_init = get_donor_init(donor_init_packed, g_loc, f_l)
        w_gat = self._lin.weight_gat.detach()[g_loc, f_l].float()
        if bool(is_init.all()):
            return w_gat
        w_don = self._lin.weight_gen[self.donor_gen_loc[g_loc], f_l].float()
        return torch.where(is_init, w_gat, w_don)

class SplitOnlineLinear2(nn.Module):
    # prod-online: splits linear2 into frozen bf16 general columns (weight_gen buffer) + trainable fp32 gated columns
    # (weight_gat nn.Parameter) + trainable fp32 bias.
    def __init__(self, lin2, unit_general):
        super().__init__()
        gen_u, gat_u = _row_split(unit_general)
        self.in_features = lin2.in_features
        self.out_features = lin2.out_features
        w = lin2.weight.detach()
        self.register_buffer('gen_u', gen_u.clone())
        self.register_buffer('gat_u', gat_u.clone())
        self.register_buffer('weight_gen', w.index_select(1, gen_u).to(torch.bfloat16).contiguous())
        self.weight_gat = nn.Parameter(w.index_select(1, gat_u).float().contiguous(), requires_grad=True)
        if lin2.bias is not None:
            self.bias = nn.Parameter(lin2.bias.detach().float().contiguous(), requires_grad=True)
        else:
            self.register_parameter('bias', None)
        self._w2_gen_t = None
        self._w2_gat_t_cache = None

    def cached_gat_t(self):
        w = self.weight_gat
        key = (w.device, w._version, w.data_ptr(), w.dtype)
        hit = self._w2_gat_t_cache
        if hit is None or hit[0] != key:
            hit = (key, w.detach().t().contiguous())
            self._w2_gat_t_cache = hit
        return hit[1]

    def forward(self, h):
        h_gen = h.index_select(-1, self.gen_u).to(self.weight_gen.dtype)
        y_gen = F.linear(h_gen, self.weight_gen).float()
        h_gat = h.index_select(-1, self.gat_u).float()
        y_gat = F.linear(h_gat, self.weight_gat, self.bias)
        return y_gen + y_gat

    @torch.no_grad()
    def decode_forward(self, h, active, w2_gat_t=None):
        # Fast T<=8 sparse decode: bf16 dense/masked general + fp32 embedding_bag gated
        act_gen = active.index_select(1, self.gen_u)
        if bool(act_gen.all()):
            y_gen = F.linear(h.index_select(1, self.gen_u).to(self.weight_gen.dtype), self.weight_gen).float()
        else:
            if self._w2_gen_t is None or self._w2_gen_t.device != self.weight_gen.device:
                self._w2_gen_t = self.weight_gen.t().contiguous()
            tok_g, u_g = act_gen.nonzero(as_tuple=True)
            off_g = torch.zeros(h.size(0), dtype=torch.long, device=h.device)
            off_g[1:] = act_gen.sum(dim=1).cumsum(0)[:-1]
            h_gen_sel = h.index_select(1, self.gen_u)
            y_gen = F.embedding_bag(u_g, self._w2_gen_t, off_g, mode='sum',
                                    per_sample_weights=h_gen_sel[tok_g, u_g].to(self._w2_gen_t.dtype)).float()
        act_gat = active.index_select(1, self.gat_u)
        if bool(act_gat.any()):
            wt = self.cached_gat_t() if w2_gat_t is None else w2_gat_t
            tok_t, u_t = act_gat.nonzero(as_tuple=True)
            off_t = torch.zeros(h.size(0), dtype=torch.long, device=h.device)
            off_t[1:] = act_gat.sum(dim=1).cumsum(0)[:-1]
            h_gat_sel = h.index_select(1, self.gat_u)
            y_gat = F.embedding_bag(u_t, wt, off_t, mode='sum',
                                    per_sample_weights=h_gat_sel[tok_t, u_t].to(wt.dtype)).float()
            out = y_gen + y_gat
        else:
            out = y_gen
        return out if self.bias is None else out + self.bias.float()

# featurev8: search in each token's sorted inputs for the closest input to each gate value
nearest_chunk = 1 << 25 # (token, gate value) pairs searched at once, bounds the memory of nearest_gate_tokens

@torch.compile(dynamic=True)
def _nearest_sorted(uv, ui, nu, q, occ):
    # featurev8: uv (N,U) each token's distinct input values ascending (padded with inf), ui (N,U) the lowest input index
    # holding each of them, nu (N,1) how many there are, q (M,) gate values -> d (N,M) distance to the closest input,
    # i (N,M) the lowest input index at exactly that distance, edge (N,M) the result needs the brute force
    N, U = uv.shape
    qf = q[None, :].expand(N, q.size(0))
    p = torch.searchsorted(uv, qf) # (N,M) first distinct value >= q
    ds, ids = [], []
    for o in (-2, -1, 0, 1):
        c = p + o
        valid = (c >= 0) & (c < nu)
        c = c.clamp(0, U - 1)
        ds.append(torch.where(valid, (uv.gather(1, c) - qf).abs(), float('inf')))
        ids.append(ui.gather(1, c))
    d = torch.minimum(torch.minimum(ds[0], ds[1]), torch.minimum(ds[2], ds[3]))
    i = torch.full_like(ids[0], U)
    for dj, ij in zip(ds, ids):
        i = torch.minimum(i, torch.where(dj == d, ij, U))
    edge = ((ds[0] == d) | (ds[3] == d)) & occ & torch.isfinite(d)
    return torch.where(occ, d, float('inf')), i, edge

@torch.compile(dynamic=True)
def _nearest_slot_pick(d, i):
    # featurev8: d (N,K,G) each slot's distance to its closest input (inf for unoccupied slots), i (N,K,G) that input ->
    # slot (N,G), nearest (N,G), the slots compared in order (a later slot wins only if closer by more than tie_tol)
    best, slot, nearest = d[:, 0], torch.zeros_like(i[:, 0]), torch.where(d[:, 0] < float('inf'), i[:, 0], 0)
    for k in range(1, d.size(1)):
        better = d[:, k] < best - tie_tol
        best = torch.where(better, d[:, k], best)
        slot = torch.where(better, k, slot)
        nearest = torch.where(better, i[:, k], nearest)
    return slot, nearest

@torch.no_grad()
def nearest_gate_tokens(gate_vals, gate_fill, ref):
    # gate_vals (G,K), gate_fill (G,), ref (B,T,I) -> for every token and neuron, the (slot, input) pair with the smallest
    # distance between one of the neuron's gate values and one of the token's values: slot (B,T,G), input index (B,T,G)
    # 9B1 (exact rewrite): on CUDA with Triton, _nearest_pick_kernel does _nearest_sorted's search and
    # _nearest_slot_pick's sequential pick for every (token, neuron) in one kernel, with the slot loop a runtime loop
    # (no recompile for every new int(gate_fill.max()), and no (N, K*G) distance / index tensors); the (token, neuron)
    # rows where any slot needs the brute force (edge) are flagged by the kernel and recomputed exactly as before by
    # _nearest_fix (one host sync per call instead of one per chunk). The same float32 comparisons and distances, so
    # slot and nearest are identical
    K = int(gate_fill.max())
    if K == 0:
        z = torch.zeros(ref.shape[:2] + gate_vals.shape[:1], dtype=torch.long, device=ref.device)
        return z, z.clone()
    B, T, I = ref.shape
    G = gate_vals.size(0)
    x = ref.reshape(B * T, I)
    occupied = torch.arange(K, device=ref.device)[:, None] < gate_fill[None, :] # (K,G) slot-major
    q = torch.where(occupied, gate_vals[:, :K].t(), 0.0).reshape(K * G)
    s, perm = torch.sort(x, dim=1)
    new = torch.ones_like(s, dtype=torch.bool)
    new[:, 1:] = s[:, 1:] != s[:, :-1]
    rid = new.long().cumsum(dim=1) - 1
    nu = rid[:, -1:] + 1
    uv = torch.full_like(s, float('inf')).scatter_(1, rid, s)
    ui = torch.full_like(perm, I).scatter_reduce_(1, rid, perm, reduce='amin')
    if x.is_cuda and triton is not None and x.dtype == torch.float32 and gate_vals.dtype == torch.float32:
        del s, perm, new, rid, q
        N = B * T
        gv = gate_vals.contiguous()
        slot = torch.empty(N, G, dtype=torch.long, device=x.device)
        nearest = torch.empty(N, G, dtype=torch.long, device=x.device)
        edge = torch.empty(N, G, dtype=torch.int8, device=x.device)
        BN, BG, nw = _NP_CFG
        _nearest_pick_kernel[(triton.cdiv(G, BG), triton.cdiv(N, BN))](
            uv, ui.to(torch.int32), nu.to(torch.int32).contiguous(), gv, gate_fill.contiguous(), slot, nearest, edge,
            N, G, I, gv.size(1), K, tie_tol, LOG=max(1, (I).bit_length()), BN=BN, BG=BG, num_warps=nw, enable_fp_fusion=False)
        rn, rg = edge.nonzero(as_tuple=True) # one sync
        if rn.numel():
            _nearest_fix(rn, rg, x, uv, ui, nu, gate_vals, gate_fill, K, slot, nearest)
        return slot.view(B, T, G), nearest.view(B, T, G)
    step = max(1, nearest_chunk // (G * K))
    slots, nears = [], []
    for n0 in range(0, B * T, step):
        d, i, edge = _nearest_sorted(uv[n0:n0 + step], ui[n0:n0 + step], nu[n0:n0 + step], q, occupied.reshape(1, K * G))
        if bool(edge.any()):
            n, m = edge.nonzero(as_tuple=True)
            de = (x[n0 + n] - q[m][:, None]).abs() # (E,I)
            dm = de.amin(dim=1)
            i[n, m] = torch.where(de == dm[:, None], torch.arange(I, device=ref.device), I).amin(dim=1)
            d[n, m] = dm
        slot, nearest = _nearest_slot_pick(d.view(-1, K, G), i.view(-1, K, G))
        slots.append(slot)
        nears.append(nearest)
    return torch.cat(slots).view(B, T, G), torch.cat(nears).view(B, T, G)

_NP_CFG = (1, 64, 2) # 9B1: _nearest_pick_kernel's tokens and neurons per program, and warps (tuned on an A100)

@torch.no_grad()
def _nearest_fix(rn, rg, x, uv, ui, nu, gate_vals, gate_fill, K, slot_out, near_out):
    # 9B1: the (token rn, neuron rg) rows flagged by _nearest_pick_kernel, redone with the original operations: the
    # sorted search of _nearest_sorted (per row, the neuron's own K gate values), the brute force on the edge slots,
    # then the sequential slot pick of _nearest_slot_pick; written into slot_out / near_out (N,G)
    U = uv.size(1)
    I = x.size(1)
    dev = x.device
    ar = torch.arange(K, device=dev)
    rows_per = max(1, (1 << 24) // (U + 16 * K))
    for r0 in range(0, rn.numel(), rows_per):
        n, g = rn[r0:r0 + rows_per], rg[r0:r0 + rows_per]
        occ = ar[None, :] < gate_fill[g][:, None] # (E,K)
        q = torch.where(occ, gate_vals[g, :K], 0.0)
        uvr, uir, nur = uv[n], ui[n], nu[n]
        p = torch.searchsorted(uvr, q)
        ds, ids = [], []
        for o in (-2, -1, 0, 1):
            c = p + o
            valid = (c >= 0) & (c < nur)
            c = c.clamp(0, U - 1)
            ds.append(torch.where(valid, (uvr.gather(1, c) - q).abs(), float('inf')))
            ids.append(uir.gather(1, c))
        d = torch.minimum(torch.minimum(ds[0], ds[1]), torch.minimum(ds[2], ds[3]))
        i = torch.full_like(ids[0], U)
        for dj, ij in zip(ds, ids):
            i = torch.minimum(i, torch.where(dj == d, ij, U))
        edge = ((ds[0] == d) | (ds[3] == d)) & occ & torch.isfinite(d)
        d = torch.where(occ, d, float('inf'))
        en, ek = edge.nonzero(as_tuple=True)
        per = max(1, (1 << 24) // I)
        for e0 in range(0, en.numel(), per):
            a, b = en[e0:e0 + per], ek[e0:e0 + per]
            de = (x[n[a]] - q[a, b][:, None]).abs() # (E,I)
            dm = de.amin(dim=1)
            i[a, b] = torch.where(de == dm[:, None], torch.arange(I, device=dev), I).amin(dim=1)
            d[a, b] = dm
        best, sl, near = d[:, 0], torch.zeros_like(i[:, 0]), torch.where(d[:, 0] < float('inf'), i[:, 0], 0)
        for k in range(1, K):
            better = d[:, k] < best - tie_tol
            best = torch.where(better, d[:, k], best)
            sl = torch.where(better, k, sl)
            near = torch.where(better, i[:, k], near)
        slot_out[n, g] = sl
        near_out[n, g] = near

if triton is not None:
    @triton.jit
    def _near_cand(uv_ptr, ui_ptr, row, c, nu, U, q):
        # one candidate of _nearest_sorted: distinct value c of the row (valid if 0 <= c < nu) -> distance, input index
        valid = (c >= 0) & (c < nu)
        cc = tl.minimum(tl.maximum(c, 0), U - 1)
        v = tl.load(uv_ptr + row + cc)
        return tl.where(valid, tl.abs(v - q), float('inf')), tl.load(ui_ptr + row + cc)

    @triton.jit
    def _near_slot(uv_ptr, ui_ptr, row, nu, U, q, occ, LOG: tl.constexpr, BN: tl.constexpr, BG: tl.constexpr):
        # _nearest_sorted for one slot of every (token, neuron) of the tile: q (BG,) the gate values -> d, i, edge (BN,BG)
        qb = tl.broadcast_to(q[None, :], [BN, BG])
        lo = tl.zeros([BN, BG], dtype=tl.int32)
        hi = tl.full([BN, BG], U, dtype=tl.int32)
        for _ in tl.static_range(LOG): # torch.searchsorted (left): the first distinct value >= q, over the whole row
            act = lo < hi
            mid = lo + ((hi - lo) >> 1)
            mv = tl.load(uv_ptr + row + tl.minimum(mid, U - 1), mask=act, other=0.0)
            right = act & ~(mv >= qb)
            lo = tl.where(right, mid + 1, lo)
            hi = tl.where(act & ~right, mid, hi)
        d0, i0 = _near_cand(uv_ptr, ui_ptr, row, lo - 2, nu, U, qb)
        d1, i1 = _near_cand(uv_ptr, ui_ptr, row, lo - 1, nu, U, qb)
        d2, i2 = _near_cand(uv_ptr, ui_ptr, row, lo, nu, U, qb)
        d3, i3 = _near_cand(uv_ptr, ui_ptr, row, lo + 1, nu, U, qb)
        d = tl.minimum(tl.minimum(d0, d1, propagate_nan=tl.PropagateNan.ALL),
                       tl.minimum(d2, d3, propagate_nan=tl.PropagateNan.ALL), propagate_nan=tl.PropagateNan.ALL)
        i = tl.full([BN, BG], U, dtype=tl.int32)
        i = tl.minimum(i, tl.where(d0 == d, i0, U))
        i = tl.minimum(i, tl.where(d1 == d, i1, U))
        i = tl.minimum(i, tl.where(d2 == d, i2, U))
        i = tl.minimum(i, tl.where(d3 == d, i3, U))
        occb = tl.broadcast_to(occ[None, :], [BN, BG])
        edge = ((d0 == d) | (d3 == d)) & occb & (d < float('inf'))
        return tl.where(occb, d, float('inf')), i, edge

    @triton.jit
    def _nearest_pick_kernel(uv_ptr, ui_ptr, nu_ptr, gv_ptr, fill_ptr, slot_ptr, near_ptr, edge_ptr, N, G, U, KS, Kmax,
                             tie, LOG: tl.constexpr, BN: tl.constexpr, BG: tl.constexpr):
        # 9B1: for a tile of BN tokens x BG neurons (one token per program is fastest: its row stays in cache): every
        # slot k < Kmax in order, its closest input (_nearest_sorted), and the sequential pick of _nearest_slot_pick (a
        # later slot wins only if closer by more than tie); edge (int8): some slot of this (token, neuron) needs the
        # brute force, the row is redone by _nearest_fix
        g = tl.program_id(0) * BG + tl.arange(0, BG)
        n = tl.program_id(1) * BN + tl.arange(0, BN)
        gm = g < G
        nm = n < N
        n64 = n.to(tl.int64)
        row = tl.broadcast_to((tl.minimum(n, N - 1).to(tl.int64) * U)[:, None], [BN, BG]) # rows past N read row N-1
        nu = tl.broadcast_to(tl.load(nu_ptr + n, mask=nm, other=1)[:, None], [BN, BG])
        fill = tl.load(fill_ptr + g, mask=gm, other=0)
        gbase = g.to(tl.int64) * KS
        q = tl.load(gv_ptr + gbase, mask=gm & (fill > 0), other=0.0)
        best, i, anye = _near_slot(uv_ptr, ui_ptr, row, nu, U, q, gm & (fill > 0), LOG, BN, BG)
        slot = tl.zeros([BN, BG], dtype=tl.int32)
        near = tl.where(best < float('inf'), i, 0)
        for k in range(1, Kmax):
            occ = gm & (k < fill)
            q = tl.load(gv_ptr + gbase + k, mask=occ, other=0.0)
            d, i, e = _near_slot(uv_ptr, ui_ptr, row, nu, U, q, occ, LOG, BN, BG)
            better = d < best - tie
            best = tl.where(better, d, best)
            slot = tl.where(better, k, slot)
            near = tl.where(better, i, near)
            anye = anye | e
        m2 = nm[:, None] & gm[None, :]
        off = n64[:, None] * G + g[None, :]
        tl.store(slot_ptr + off, slot.to(tl.int64), mask=m2)
        tl.store(near_ptr + off, near.to(tl.int64), mask=m2)
        tl.store(edge_ptr + off, anye.to(tl.int8), mask=m2)

    @triton.jit
    def _nearest_cand_kernel(xt_ptr, cand_ptr, cand_len_ptr, sv_ptr, ms_ptr, fill_ptr, slot_ptr, near_ptr, N, G, M, Kc,
                             LOG: tl.constexpr, BT: tl.constexpr):
        # 9B4.3 (exact): BG=1 neuron x BT=128 tokens per CTA, grid=(G, cdiv(N, BT)).
        # - sv[g, :Kc] (<=2 KiB) and ms[g, :Kc] (<=1 KiB int16) stay 100% resident in L1 cache across all mg candidates
        #   (vs 128 KiB/CTA spilling L1 at BG=32).
        # - f = cand[g, j] is a uniform scalar across all BT threads -> xt[f, t0:t0+BT] is 100% coalesced, and concurrent
        #   CTAs share the same 2 MiB L2-resident slice xt[:, t0:t0+BT].
        # - Preserves exact PyTorch lower_bound search, float32 distances, (d, slot, j) tie rules, NaN and fill==0 behavior.
        g = tl.program_id(0).to(tl.int64)
        t = tl.program_id(1) * BT + tl.arange(0, BT)
        tm = t < N
        t64 = tl.minimum(t, N - 1).to(tl.int64)
        srow = g * Kc
        crow = g * M
        nu = tl.load(fill_ptr + g) # scalar int32
        mg = tl.minimum(tl.load(cand_len_ptr + g), M) # scalar int32: per-neuron candidate count (<= M)
        out_off = g * N + t64 # (G, N) coalesced stores
        active = (nu > 0) & (mg > 0)
        if active:
            best_d = tl.full([BT], float('inf'), dtype=tl.float32)
            best_s = tl.full([BT], Kc, dtype=tl.int32)
            best_j = tl.zeros([BT], dtype=tl.int32)
            isnan = tl.zeros([BT], dtype=tl.int1)
            for j in range(0, mg):
                f = tl.load(cand_ptr + crow + j).to(tl.int64) # scalar feature index
                v = tl.load(xt_ptr + f * N + t64, mask=tm, other=0.0) # [BT] 100% coalesced
                lo = tl.zeros([BT], dtype=tl.int32)
                hi = tl.full([BT], Kc, dtype=tl.int32)
                for _ in tl.static_range(LOG):
                    act = lo < hi
                    mid = lo + ((hi - lo) >> 1)
                    mv = tl.load(sv_ptr + srow + tl.minimum(mid, Kc - 1), mask=act, other=0.0)
                    right = act & ~(mv >= v)
                    lo = tl.where(right, mid + 1, lo)
                    hi = tl.where(act & ~right, mid, hi)
                c = tl.maximum(lo - 1, 0)
                d_lo = tl.where(lo > 0, tl.abs(tl.load(sv_ptr + srow + c) - v), float('inf'))
                s_lo = tl.load(ms_ptr + srow + c).to(tl.int32)
                c = tl.minimum(lo, Kc - 1)
                d_hi = tl.where(lo < nu, tl.abs(tl.load(sv_ptr + srow + c) - v), float('inf'))
                s_hi = tl.load(ms_ptr + srow + c).to(tl.int32)
                d = tl.minimum(d_lo, d_hi, propagate_nan=tl.PropagateNan.ALL)
                s = tl.where(d_lo < d_hi, s_lo, tl.where(d_hi < d_lo, s_hi, tl.minimum(s_lo, s_hi)))
                isnan = isnan | (d != d)
                better = (d < best_d) | ((d == best_d) & (s < best_s))
                best_d = tl.where(better, d, best_d)
                best_s = tl.where(better, s, best_s)
                best_j = tl.where(better, j, best_j)
            slot = tl.where(isnan, Kc - 1, tl.minimum(best_s, Kc - 1))
            jj = tl.where(isnan, mg - 1, tl.minimum(best_j, mg - 1))
            near = tl.load(cand_ptr + crow + jj.to(tl.int64)).to(tl.int64)
            tl.store(slot_ptr + out_off, slot.to(tl.int64), mask=tm)
            tl.store(near_ptr + out_off, near, mask=tm)
        else:
            z = tl.zeros([BT], dtype=tl.int64)
            tl.store(slot_ptr + out_off, z, mask=tm)
            tl.store(near_ptr + out_off, z, mask=tm)

    @triton.jit
    def _nearest_cand_batched_kernel(xt_ptr, off_ptr, cand_ptr, cand_len_ptr, sv_ptr, ms_ptr, fill_ptr, slot_ptr,
                                     near_ptr, N_tot, G, M, Kc, LOG: tl.constexpr, BT: tl.constexpr):
        # 4.5 (exact): batched multi-stream counterpart of _nearest_cand_kernel for shared_gates=False.
        # Grid = (S * G, cdiv(max_na, BT)) with sg = s_idx * G + g (g varies fastest for L2 locality on xt).
        # Each stream s_idx owns contiguous token slice [off[s_idx], off[s_idx+1]) inside xt (I, N_tot) and outputs (G, N_tot).
        sg = tl.program_id(0).to(tl.int64)
        s_idx = sg // G
        g = sg % G
        t_start = tl.load(off_ptr + s_idx).to(tl.int32)
        t_end = tl.load(off_ptr + s_idx + 1).to(tl.int32)
        na_s = t_end - t_start
        t_base = tl.program_id(1) * BT
        if t_base < na_s:
            t_loc = t_base + tl.arange(0, BT)
            tm = t_loc < na_s
            t_glob = tl.minimum(t_start + t_loc, N_tot - 1).to(tl.int64)
            srow = sg * Kc
            crow = g * M
            nu = tl.load(fill_ptr + sg)
            mg = tl.minimum(tl.load(cand_len_ptr + g).to(tl.int32), M)
            out_off = g * N_tot + t_glob
            active = (nu > 0) & (mg > 0)
            if active:
                best_d = tl.full([BT], float('inf'), dtype=tl.float32)
                best_s = tl.full([BT], Kc, dtype=tl.int32)
                best_j = tl.zeros([BT], dtype=tl.int32)
                isnan = tl.zeros([BT], dtype=tl.int1)
                for j in range(0, mg):
                    f = tl.load(cand_ptr + crow + j).to(tl.int64)
                    v = tl.load(xt_ptr + f * N_tot + t_glob, mask=tm, other=0.0)
                    lo = tl.zeros([BT], dtype=tl.int32)
                    hi = tl.full([BT], Kc, dtype=tl.int32)
                    for _ in tl.static_range(LOG):
                        act = lo < hi
                        mid = lo + ((hi - lo) >> 1)
                        mv = tl.load(sv_ptr + srow + tl.minimum(mid, Kc - 1), mask=act, other=0.0)
                        right = act & ~(mv >= v)
                        lo = tl.where(right, mid + 1, lo)
                        hi = tl.where(act & ~right, mid, hi)
                    c = tl.maximum(lo - 1, 0)
                    d_lo = tl.where(lo > 0, tl.abs(tl.load(sv_ptr + srow + c) - v), float('inf'))
                    s_lo = tl.load(ms_ptr + srow + c).to(tl.int32)
                    c = tl.minimum(lo, Kc - 1)
                    d_hi = tl.where(lo < nu, tl.abs(tl.load(sv_ptr + srow + c) - v), float('inf'))
                    s_hi = tl.load(ms_ptr + srow + c).to(tl.int32)
                    d = tl.minimum(d_lo, d_hi, propagate_nan=tl.PropagateNan.ALL)
                    s = tl.where(d_lo < d_hi, s_lo, tl.where(d_hi < d_lo, s_hi, tl.minimum(s_lo, s_hi)))
                    isnan = isnan | (d != d)
                    better = (d < best_d) | ((d == best_d) & (s < best_s))
                    best_d = tl.where(better, d, best_d)
                    best_s = tl.where(better, s, best_s)
                    best_j = tl.where(better, j, best_j)
                slot = tl.where(isnan, Kc - 1, tl.minimum(best_s, Kc - 1))
                jj = tl.where(isnan, mg - 1, tl.minimum(best_j, mg - 1))
                near = tl.load(cand_ptr + crow + jj.to(tl.int64)).to(tl.int64)
                tl.store(slot_ptr + out_off, slot.to(tl.int64), mask=tm)
                tl.store(near_ptr + out_off, near, mask=tm)
            else:
                z = tl.zeros([BT], dtype=tl.int64)
                tl.store(slot_ptr + out_off, z, mask=tm)
                tl.store(near_ptr + out_off, z, mask=tm)

    @triton.jit
    def _pot_accepts_sorted_kernel(v_t_ptr, near_t_ptr, gv_s_ptr, fs_s_ptr, fill_s_ptr, acc_t_ptr, cnt_ptr,
                                   Na, K, eps, band, LOG: tl.constexpr, BT: tl.constexpr):
        # 4.5 (exact): replaces _pot_aux's O(Na*G*K) 512-slot brute-force scan with O(log K) binary search into the
        # (feature, value)-sorted gate table (gv_s, fs_s, fill_s) already built by fused_open_linear.
        g = tl.program_id(0).to(tl.int64)
        t = tl.program_id(1) * BT + tl.arange(0, BT)
        tm = t < Na
        t64 = tl.minimum(t, Na - 1).to(tl.int64)
        fill_g = tl.load(fill_s_ptr + g).to(tl.int32)
        row_off = g * K
        out_off = g * Na + t64
        acc = tl.zeros([BT], dtype=tl.int1)
        if fill_g > 0:
            v = tl.load(v_t_ptr + out_off, mask=tm, other=0.0)
            f = tl.load(near_t_ptr + out_off, mask=tm, other=-1).to(tl.int32)
            lo = tl.zeros([BT], dtype=tl.int32)
            hi = tl.zeros([BT], dtype=tl.int32) + fill_g
            for _ in tl.static_range(LOG):
                act = lo < hi
                mid = lo + ((hi - lo) >> 1)
                mf = tl.load(fs_s_ptr + row_off + tl.minimum(mid, K - 1), mask=act & tm, other=0).to(tl.int32)
                right = act & (mf < f)
                lo = tl.where(right, mid + 1, lo)
                hi = tl.where(act & ~right, mid, hi)
            s = lo
            in_b = (s < fill_g) & tm
            cur_f = tl.load(fs_s_ptr + row_off + tl.minimum(s, K - 1), mask=in_b, other=-1).to(tl.int32)
            hit = in_b & (cur_f == f)
            near_c = tl.zeros([BT], dtype=tl.int32)
            fin_c = tl.zeros([BT], dtype=tl.int32)
            any_hit = tl.max(hit.to(tl.int32), axis=0) != 0
            while any_hit:
                gv = tl.load(gv_s_ptr + row_off + tl.minimum(s, K - 1), mask=hit, other=0.0)
                dist = tl.abs(v - gv)
                acc = acc | (hit & (dist < eps))
                near_c += (hit & (tl.abs(dist - eps) < band)).to(tl.int32)
                fin_c += (hit & (dist < float('inf'))).to(tl.int32)
                s = s + hit.to(tl.int32)
                in_b = (s < fill_g) & tm
                cur_f = tl.load(fs_s_ptr + row_off + tl.minimum(s, K - 1), mask=in_b & hit, other=-1).to(tl.int32)
                hit = hit & in_b & (cur_f == f)
                any_hit = tl.max(hit.to(tl.int32), axis=0) != 0
            nc = tl.sum(near_c, axis=0)
            fc = tl.sum(fin_c, axis=0)
            if nc > 0:
                tl.atomic_add(cnt_ptr + g * 2, nc)
            if fc > 0:
                tl.atomic_add(cnt_ptr + g * 2 + 1, fc)
        tl.store(acc_t_ptr + out_off, acc.to(tl.int8), mask=tm)

    @triton.jit
    def _retain_significant_kernel(vals_ptr, idx_ptr, age_ptr, life_ptr, nv_ptr, ni_ptr, npot_ptr,
                                   out_vals_ptr, out_idx_ptr, out_age_ptr, out_slot_ptr,
                                   Kn, P, age_max, KP: tl.constexpr):
        # 4.5 (exact): 1-pass per-row NMDA aging + birth placement without 412 MB int64 cumsum/gather temporaries.
        row = tl.program_id(0).to(tl.int64)
        k = tl.arange(0, KP)
        km = k < Kn
        row_off = row * Kn
        p_off = row * P
        age_raw = tl.load(age_ptr + row_off + k, mask=km, other=0)
        age_i = tl.maximum(age_raw.to(tl.int32) - 1, 0)
        empty = (age_i == 0) & km
        rank = tl.cumsum(empty.to(tl.int32), axis=0) - 1
        n_pot = tl.load(npot_ptr + row).to(tl.int32)
        slot = empty & (rank < n_pot)
        r_idx = tl.minimum(tl.maximum(rank, 0), P - 1).to(tl.int64)
        v_old = tl.load(vals_ptr + row_off + k, mask=km, other=0.0)
        i_old = tl.load(idx_ptr + row_off + k, mask=km, other=0)
        nv = tl.load(nv_ptr + p_off + r_idx, mask=slot, other=0.0)
        ni = tl.load(ni_ptr + p_off + r_idx, mask=slot, other=0)
        life = tl.minimum(tl.maximum(tl.load(life_ptr + row).to(tl.int32), 0), age_max)
        tl.store(out_vals_ptr + row_off + k, tl.where(slot, nv, v_old), mask=km)
        tl.store(out_idx_ptr + row_off + k, tl.where(slot, ni, i_old), mask=km)
        tl.store(out_age_ptr + row_off + k, tl.where(slot, life, age_i).to(age_raw.dtype), mask=km)
        tl.store(out_slot_ptr + row_off + k, slot.to(tl.int8), mask=km)

    @triton.jit
    def _depreciate_kernel(gates_ptr, fill_ptr, used_ptr, dc_ptr, ts_ptr, tl_ptr, thr_ptr, feat_ptr,
                           sb_ptr, lb_ptr, stc_ptr, ltc_ptr, dev_ptr,
                           og_ptr, of_ptr, odc_ptr, ots_ptr, otl_ptr, othr_ptr, oft_ptr,
                           K, dc_max, dep_base_f, min_fill, KP: tl.constexpr, CLAMP_FP16: tl.constexpr):
        # 4.5 (exact): 1-pass fused DEXAT depreciation + prefix-sum stable compaction (replaces 50M sort + 6x int64 gather).
        g = tl.program_id(0).to(tl.int64)
        k = tl.arange(0, KP)
        km = k < K
        row_off = g * K
        fill_raw = tl.load(fill_ptr + g)
        fill_g = fill_raw.to(tl.int32)
        sb = tl.load(sb_ptr + g)
        lb = tl.load(lb_ptr + g)
        stc = tl.load(stc_ptr + g)
        ltc = tl.load(ltc_ptr + g)
        dv = tl.load(dev_ptr + g)
        gv = tl.load(gates_ptr + row_off + k, mask=km, other=0.0)
        us = (tl.load(used_ptr + row_off + k, mask=km, other=0) != 0) & km
        dc_raw = tl.load(dc_ptr + row_off + k, mask=km, other=0)
        ts_raw = tl.load(ts_ptr + row_off + k, mask=km, other=0.0)
        tl_raw = tl.load(tl_ptr + row_off + k, mask=km, other=0.0)
        thr_raw = tl.load(thr_ptr + row_off + k, mask=km, other=0.0)
        ft = tl.load(feat_ptr + row_off + k, mask=km, other=0)

        occupied = km & (k < fill_g)
        dc_i = tl.where(us, 0, tl.minimum(dc_raw.to(tl.int32) + 1, dc_max))
        ts_in = ts_raw.to(tl.float32)
        tl_in = tl_raw.to(tl.float32)
        ts_f = tl.where(us, (ts_in + dv) * stc, (ts_in - dv) * stc + (1.0 - stc))
        tl_f = tl.where(us, (tl_in + dv) * ltc, (tl_in - dv) * ltc + (1.0 - ltc))
        new_thr = dep_base_f + sb * ts_f + lb * tl_f
        thr_f = thr_raw.to(tl.float32)
        expired = (dc_i.to(tl.float32) >= thr_f) & (~us) & occupied
        keep0 = occupied & (~expired)
        short = tl.sum(keep0.to(tl.int32), axis=0) < min_fill
        newest_rank = fill_g - 1 - k
        keep = keep0 | (occupied & short & (newest_rank < min_fill))
        thr_f = tl.where(expired | (thr_f == dep_base_f), new_thr, thr_f)
        dc_i = tl.where(expired, 0, dc_i)
        fill_new = tl.sum(keep.to(tl.int32), axis=0)
        dest = tl.maximum(tl.cumsum(keep.to(tl.int32), axis=0) - 1, 0)
        empty_out = km & (k >= fill_new)
        if CLAMP_FP16:
            ts_f = tl.minimum(tl.maximum(ts_f, -65504.0, propagate_nan=tl.PropagateNan.ALL), 65504.0, propagate_nan=tl.PropagateNan.ALL)
            tl_f = tl.minimum(tl.maximum(tl_f, -65504.0, propagate_nan=tl.PropagateNan.ALL), 65504.0, propagate_nan=tl.PropagateNan.ALL)
            thr_f = tl.minimum(tl.maximum(thr_f, -65504.0, propagate_nan=tl.PropagateNan.ALL), 65504.0, propagate_nan=tl.PropagateNan.ALL)

        z_g = tl.zeros([KP], dtype=gv.dtype)
        z_dc = tl.zeros([KP], dtype=dc_raw.dtype)
        z_ts = tl.zeros([KP], dtype=ts_raw.dtype)
        z_tl = tl.zeros([KP], dtype=tl_raw.dtype)
        z_thr_f = tl.zeros([KP], dtype=tl.float32) + dep_base_f
        if CLAMP_FP16:
            z_thr_f = tl.minimum(tl.maximum(z_thr_f, -65504.0), 65504.0)
        z_thr = z_thr_f.to(thr_raw.dtype)
        z_ft = tl.zeros([KP], dtype=ft.dtype)
        # [0, fill_new) written via dest (mask=keep) and [fill_new, K) written via k (mask=empty_out): disjoint sets
        tl.store(og_ptr + row_off + dest, gv, mask=keep)
        tl.store(og_ptr + row_off + k, z_g, mask=empty_out)
        tl.store(odc_ptr + row_off + dest, dc_i.to(dc_raw.dtype), mask=keep)
        tl.store(odc_ptr + row_off + k, z_dc, mask=empty_out)
        tl.store(ots_ptr + row_off + dest, ts_f.to(ts_raw.dtype), mask=keep)
        tl.store(ots_ptr + row_off + k, z_ts, mask=empty_out)
        tl.store(otl_ptr + row_off + dest, tl_f.to(tl_raw.dtype), mask=keep)
        tl.store(otl_ptr + row_off + k, z_tl, mask=empty_out)
        tl.store(othr_ptr + row_off + dest, thr_f.to(thr_raw.dtype), mask=keep)
        tl.store(othr_ptr + row_off + k, z_thr, mask=empty_out)
        tl.store(oft_ptr + row_off + dest, ft, mask=keep)
        tl.store(oft_ptr + row_off + k, z_ft, mask=empty_out)
        tl.store(of_ptr + g, fill_new.to(fill_raw.dtype))

    @triton.jit
    def _nmda_adam_kernel(w_ptr, g_ptr, m_ptr, v_ptr, t_ptr, mask_ptr, N, lr, b1, b2, log_b1, log_b2, eps,
                          BLOCK: tl.constexpr):
        # 4.5: 1-pass fused masked Adam for nmda_w1 (skips inactive blocks completely; ~10x less HBM traffic at Kn=512).
        idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        in_b = idx < N
        mk = (tl.load(mask_ptr + idx, mask=in_b, other=0) != 0) & in_b
        if tl.max(mk.to(tl.int32), axis=0) != 0:
            g = tl.load(g_ptr + idx, mask=mk, other=0.0)
            mv = tl.load(m_ptr + idx, mask=mk, other=0.0)
            vv = tl.load(v_ptr + idx, mask=mk, other=0.0)
            tv = tl.load(t_ptr + idx, mask=mk, other=0)
            wv = tl.load(w_ptr + idx, mask=mk, other=0.0)
            mv = b1 * mv + (1.0 - b1) * g
            vv = b2 * vv + (1.0 - b2) * g * g
            tv = tv + 1
            tf = tv.to(tl.float32)
            bc1 = 1.0 - tl.exp(tf * log_b1)
            bc2 = 1.0 - tl.exp(tf * log_b2)
            upd = (mv / bc1) / (tl.sqrt(vv / bc2) + eps)
            tl.store(m_ptr + idx, mv, mask=mk)
            tl.store(v_ptr + idx, vv, mask=mk)
            tl.store(t_ptr + idx, tv, mask=mk)
            tl.store(w_ptr + idx, wv - lr * upd, mask=mk)

    @triton.jit
    def _pot_accepts_sorted_batched_kernel(
        v_t_ptr, near_t_ptr, off_ptr, gv_s_ptr, fs_s_ptr, fill_s_ptr, acc_t_ptr, cnt_ptr,
        N_tot, G, K, eps, band, LOG: tl.constexpr, BT: tl.constexpr,
    ):
        # 4.7 (exact): batched multi-stream counterpart of _pot_accepts_sorted_kernel (1 launch/layer instead of 8).
        sg = tl.program_id(0).to(tl.int64)
        s_idx = sg // G
        g = sg % G
        t_start = tl.load(off_ptr + s_idx).to(tl.int32)
        t_end = tl.load(off_ptr + s_idx + 1).to(tl.int32)
        na_s = t_end - t_start
        t_base = tl.program_id(1) * BT
        if t_base < na_s:
            t_loc = t_base + tl.arange(0, BT)
            tm = t_loc < na_s
            t_glob = tl.minimum(t_start + t_loc, N_tot - 1).to(tl.int64)
            fill_g = tl.load(fill_s_ptr + sg).to(tl.int32)
            row_off = sg * K
            out_off = g * N_tot + t_glob
            acc = tl.zeros([BT], dtype=tl.int1)
            if fill_g > 0:
                v = tl.load(v_t_ptr + out_off, mask=tm, other=0.0)
                f = tl.load(near_t_ptr + out_off, mask=tm, other=-1).to(tl.int32)
                lo = tl.zeros([BT], dtype=tl.int32)
                hi = tl.zeros([BT], dtype=tl.int32) + fill_g
                for _ in tl.static_range(LOG):
                    act = lo < hi
                    mid = lo + ((hi - lo) >> 1)
                    mf = tl.load(fs_s_ptr + row_off + tl.minimum(mid, K - 1), mask=act & tm, other=0).to(tl.int32)
                    right = act & (mf < f)
                    lo = tl.where(right, mid + 1, lo)
                    hi = tl.where(act & ~right, mid, hi)
                s = lo
                in_b = (s < fill_g) & tm
                cur_f = tl.load(fs_s_ptr + row_off + tl.minimum(s, K - 1), mask=in_b, other=-1).to(tl.int32)
                hit = in_b & (cur_f == f)
                near_c = tl.zeros([BT], dtype=tl.int32)
                fin_c = tl.zeros([BT], dtype=tl.int32)
                any_hit = tl.max(hit.to(tl.int32), axis=0) != 0
                while any_hit:
                    gv = tl.load(gv_s_ptr + row_off + tl.minimum(s, K - 1), mask=hit, other=0.0)
                    dist = tl.abs(v - gv)
                    acc = acc | (hit & (dist < eps))
                    near_c += (hit & (tl.abs(dist - eps) < band)).to(tl.int32)
                    fin_c += (hit & (dist < float('inf'))).to(tl.int32)
                    s = s + hit.to(tl.int32)
                    in_b = (s < fill_g) & tm
                    cur_f = tl.load(fs_s_ptr + row_off + tl.minimum(s, K - 1), mask=in_b & hit, other=-1).to(tl.int32)
                    hit = hit & in_b & (cur_f == f)
                    any_hit = tl.max(hit.to(tl.int32), axis=0) != 0
                nc = tl.sum(near_c, axis=0)
                fc = tl.sum(fin_c, axis=0)
                if nc > 0:
                    tl.atomic_add(cnt_ptr + sg * 2, nc)
                if fc > 0:
                    tl.atomic_add(cnt_ptr + sg * 2 + 1, fc)
            tl.store(acc_t_ptr + out_off, acc.to(tl.int8), mask=tm)

    @triton.jit
    def _update_gates_batched_kernel(
        cand_ptr, near_ptr, nv_ptr, acc_ptr,
        gates_ptr, feat_ptr, fill_in_ptr, fill_out_ptr,
        copy_mask_ptr, changed_ptr,
        S, G, P, K, eps, BG: tl.constexpr,
    ):
        # 4.7 (exact): replaces 32x31/2 eager Python loop (~930k launches/step) with 1 Triton kernel per layer.
        # Grid = (S, cdiv(G, BG)). Each thread owns one (s, g) neuron and checks newly added slots [old_fill, cur_fill)
        # directly in gates_ptr/feat_ptr (L1-resident, per-thread coherent).
        s_idx = tl.program_id(0).to(tl.int64)
        g = tl.program_id(1) * BG + tl.arange(0, BG)
        gm = g < G
        g64 = g.to(tl.int64)
        sg64 = s_idx * G + g64
        old_fill = tl.load(fill_in_ptr + sg64, mask=gm, other=0).to(tl.int32)
        cur_fill = old_fill
        sp_base = s_idx * P * G

        for r in range(0, P):
            off = sp_base + r * G + g64
            cand = (tl.load(cand_ptr + off, mask=gm, other=0) != 0) & gm
            nr = tl.load(near_ptr + off, mask=gm, other=0).to(tl.int32)
            nv = tl.load(nv_ptr + off, mask=gm, other=0.0)
            acc = (tl.load(acc_ptr + off, mask=gm, other=0) != 0) & gm
            k_chk = old_fill
            has_chk = (k_chk < cur_fill) & cand & (~acc)
            any_chk = tl.max(has_chk.to(tl.int32), axis=0) != 0
            while any_chk:
                k64 = tl.minimum(k_chk, K - 1).to(tl.int64)
                fv = tl.load(feat_ptr + sg64 * K + k64, mask=has_chk, other=-1).to(tl.int32)
                vv = tl.load(gates_ptr + sg64 * K + k64, mask=has_chk, other=0.0)
                acc = acc | (has_chk & (fv == nr) & (tl.abs(nv - vv) < eps))
                k_chk = k_chk + has_chk.to(tl.int32)
                has_chk = (k_chk < cur_fill) & cand & (~acc)
                any_chk = tl.max(has_chk.to(tl.int32), axis=0) != 0
            added = cand & (~acc) & (cur_fill < K) & (nv != 0.0)
            slot_k = tl.minimum(cur_fill, K - 1).to(tl.int64)
            tl.store(feat_ptr + sg64 * K + slot_k, nr.to(feat_ptr.dtype.element_ty), mask=added)
            tl.store(gates_ptr + sg64 * K + slot_k, nv.to(gates_ptr.dtype.element_ty), mask=added)
            tl.store(copy_mask_ptr + off, added.to(tl.int8), mask=gm)
            cur_fill = cur_fill + added.to(tl.int32)

        tl.store(fill_out_ptr + sg64, cur_fill.to(fill_out_ptr.dtype.element_ty), mask=gm)
        tl.store(changed_ptr + sg64, (cur_fill != old_fill).to(tl.int8), mask=gm)

    @triton.jit
    def _apply_donor_weights_kernel(
        weight_ptr, donor_init_ptr, gat_idx_ptr, donor_g_ptr,
        copy_mask_ptr, copy_cols_ptr,
        M_pend, Gg, I, nb, BG: tl.constexpr,
    ):
        # 4.7 (exact): 1-launch zero-sync donor weight copy + bitwise-OR donor_init update.
        # Each lane owns a unique gated neuron g -> zero races on weight[gat_idx[g], :] and donor_init[g, :].
        g = tl.program_id(0) * BG + tl.arange(0, BG)
        gm = g < Gg
        g64 = g.to(tl.int64)
        gi_row = tl.load(gat_idx_ptr + g64, mask=gm, other=0).to(tl.int64)
        dg_row = tl.load(donor_g_ptr + g64, mask=gm, other=0).to(tl.int64)
        for m in range(0, M_pend):
            off = m.to(tl.int64) * Gg + g64
            cm = (tl.load(copy_mask_ptr + off, mask=gm, other=0) != 0) & gm
            if tl.max(cm.to(tl.int32), axis=0) != 0:
                f = tl.load(copy_cols_ptr + off, mask=cm, other=0).to(tl.int64)
                byte_idx = f >> 3
                bit_mask = (1 << (f & 7)).to(tl.uint8)
                b_off = g64 * nb + byte_idx
                bval = tl.load(donor_init_ptr + b_off, mask=cm, other=0)
                do_copy = cm & ((bval & bit_mask) == 0)
                if tl.max(do_copy.to(tl.int32), axis=0) != 0:
                    dw = tl.load(weight_ptr + dg_row * I + f, mask=do_copy, other=0.0)
                    tl.store(weight_ptr + gi_row * I + f, dw, mask=do_copy)
                    tl.store(donor_init_ptr + b_off, bval | bit_mask, mask=do_copy)

    @triton.jit
    def _dexat_dep_min_kernel(
        ts_ptr, tl_ptr, used_ptr, dc_ptr, fill_ptr,
        sb_ptr, lb_ptr, stc_ptr, ltc_ptr, dv_ptr,
        out_ts_ptr, out_tl_ptr, out_u_ptr, out_dc_ptr,
        Gg, K, dep_base_f, KP: tl.constexpr,
    ):
        # 4.7 (exact): 1-pass argmin over K slots for DEXAT depreciation STE (eliminates 8x15 eager 25MB ops/layer).
        sg = tl.program_id(0).to(tl.int64)
        g = sg % Gg
        k = tl.arange(0, KP)
        fill_g = tl.load(fill_ptr + sg).to(tl.int32)
        occ = (k < fill_g) & (k < K)
        row_off = sg * K
        sb = tl.load(sb_ptr + g)
        lb = tl.load(lb_ptr + g)
        stc = tl.load(stc_ptr + g)
        ltc = tl.load(ltc_ptr + g)
        dv = tl.load(dv_ptr + g)
        ts_v = tl.load(ts_ptr + row_off + k, mask=occ, other=0.0).to(tl.float32)
        tl_v = tl.load(tl_ptr + row_off + k, mask=occ, other=0.0).to(tl.float32)
        u_v = (tl.load(used_ptr + row_off + k, mask=occ, other=0) != 0) & occ
        dc_v = tl.load(dc_ptr + row_off + k, mask=occ, other=0).to(tl.float32)
        ts_n = tl.where(u_v, (ts_v + dv) * stc, (ts_v - dv) * stc + (1.0 - stc))
        tl_n = tl.where(u_v, (tl_v + dv) * ltc, (tl_v - dv) * ltc + (1.0 - ltc))
        new_thr = dep_base_f + sb * ts_n + lb * tl_n
        m_raw = new_thr - (dc_v + 1.0)
        margin = tl.where(occ, tl.where(m_raw != m_raw, float('-inf'), m_raw), float('inf'))
        k_min = tl.minimum(tl.argmin(margin, axis=0), K - 1).to(tl.int64)
        tl.store(out_ts_ptr + sg, tl.load(ts_ptr + row_off + k_min).to(tl.float32))
        tl.store(out_tl_ptr + sg, tl.load(tl_ptr + row_off + k_min).to(tl.float32))
        tl.store(out_u_ptr + sg, (tl.load(used_ptr + row_off + k_min) != 0).to(tl.int8))
        tl.store(out_dc_ptr + sg, tl.load(dc_ptr + row_off + k_min).to(tl.float32))

    @triton.jit
    def _nmda_ret_fwd_kernel(w1_ptr, nv_ptr, na_ptr, ret_ptr, invs_ptr, Kn, KP: tl.constexpr):
        # 4.7 (exact): 1-pass NMDA retained weighted sum (zero 201MB intermediates / saved tensors).
        row = tl.program_id(0).to(tl.int64)
        k = tl.arange(0, KP)
        km = k < Kn
        off = row * Kn + k
        na = tl.load(na_ptr + off, mask=km, other=0)
        act = (na > 0) & km
        n_act = tl.sum(act.to(tl.int32), axis=0)
        inv_s = tl.math.rsqrt(tl.maximum(n_act, 1).to(tl.float32))
        if n_act > 0:
            w1 = tl.load(w1_ptr + off, mask=act, other=0.0).to(tl.float32)
            nv = tl.load(nv_ptr + off, mask=act, other=0.0).to(tl.float32)
            ret = tl.sum(tl.where(act, w1 * nv, 0.0), axis=0) * inv_s
        else:
            ret = (row * 0).to(tl.float32)
        tl.store(ret_ptr + row, ret)
        tl.store(invs_ptr + row, inv_s)

    @triton.jit
    def _nmda_ret_bwd_kernel(gout_ptr, nv_ptr, na_ptr, invs_ptr, gw1_ptr, Kn, KP: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        k = tl.arange(0, KP)
        km = k < Kn
        off = row * Kn + k
        na = tl.load(na_ptr + off, mask=km, other=0)
        act = (na > 0) & km
        go = tl.load(gout_ptr + row).to(tl.float32) * tl.load(invs_ptr + row).to(tl.float32)
        nv = tl.load(nv_ptr + off, mask=act, other=0.0).to(tl.float32)
        tl.store(gw1_ptr + off, tl.where(act, go * nv, 0.0), mask=km)

    @triton.jit
    def _apply_births_kernel(
        born_ptr, rows_ptr, nmda_idx_ptr, nmda_w1_ptr, m_ptr, v_ptr, t_ptr,
        weight_ptr, donor_init_ptr, gat_idx_ptr, donor_g_ptr,
        Gg, Kn, I, nb, KP: tl.constexpr, HAS_ADAM: tl.constexpr,
    ):
        # 4.7 (exact): 1-launch zero-sync NMDA birth weight init & Adam slot reset.
        rg = tl.program_id(0).to(tl.int64)
        r_loc = rg // Gg
        g = rg % Gg
        k = tl.arange(0, KP)
        km = k < Kn
        b = (tl.load(born_ptr + rg * Kn + k, mask=km, other=0) != 0) & km
        if tl.max(b.to(tl.int32), axis=0) != 0:
            sr = tl.load(rows_ptr + r_loc).to(tl.int64)
            s_off = (sr * Gg + g) * Kn + k
            f = tl.load(nmda_idx_ptr + s_off, mask=b, other=0).to(tl.int64)
            bval = tl.load(donor_init_ptr + g * nb + (f >> 3), mask=b, other=0)
            is_init = ((bval >> (f & 7).to(tl.uint8)) & 1) != 0
            g_full = tl.load(gat_idx_ptr + g).to(tl.int64)
            d_full = tl.load(donor_g_ptr + g).to(tl.int64)
            src = tl.where(is_init, g_full, d_full)
            bw = tl.load(weight_ptr + src * I + f, mask=b, other=0.0).to(tl.float32)
            tl.store(nmda_w1_ptr + s_off, bw.to(nmda_w1_ptr.dtype.element_ty), mask=b)
            if HAS_ADAM:
                zf = tl.zeros([KP], dtype=tl.float32)
                zi = tl.zeros([KP], dtype=tl.int32)
                tl.store(m_ptr + s_off, zf, mask=b)
                tl.store(v_ptr + s_off, zf, mask=b)
                tl.store(t_ptr + s_off, zi, mask=b)

class NmdaRetainedSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w1, nv, na):
        # w1, nv, na: (R, Gg, Kn) -> ret (R, Gg) fp32
        R, Gg, Kn = w1.shape
        rows = R * Gg
        ret = torch.empty(rows, dtype=torch.float32, device=w1.device)
        invs = torch.empty(rows, dtype=torch.float32, device=w1.device)
        if rows > 0 and Kn > 0:
            KP = max(16, triton.next_power_of_2(Kn))
            nw = 1 if KP <= 64 else (2 if KP <= 256 else 4)
            _nmda_ret_fwd_kernel[(rows,)](
                w1.contiguous(), nv.contiguous(), na.contiguous(), ret, invs, Kn, KP=KP, num_warps=nw)
        else:
            ret.zero_()
            invs.fill_(1.0)
        ctx.save_for_backward(nv, na, invs)
        ctx.shape = (R, Gg, Kn)
        return ret.view(R, Gg)

    @staticmethod
    def backward(ctx, gout):
        nv, na, invs = ctx.saved_tensors
        R, Gg, Kn = ctx.shape
        rows = R * Gg
        gw1 = torch.empty(rows, Kn, dtype=torch.float32, device=nv.device)
        if rows > 0 and Kn > 0:
            KP = max(16, triton.next_power_of_2(Kn))
            nw = 1 if KP <= 64 else (2 if KP <= 256 else 4)
            _nmda_ret_bwd_kernel[(rows,)](
                gout.contiguous(), nv.contiguous(), na.contiguous(), invs, gw1, Kn, KP=KP, num_warps=nw)
        return gw1.view(R, Gg, Kn), None, None

def nmda_retained_sum(w1, nv, na):
    # 4.7: 1-pass Triton autograd on CUDA (Kn <= 2048), exact PyTorch fallback otherwise
    Kn = w1.size(-1)
    if w1.is_cuda and triton is not None and w1.dtype == torch.float32 and not nv.requires_grad and 0 < Kn <= 2048:
        return NmdaRetainedSum.apply(w1, nv, na)
    n_act = (na > 0).sum(dim=-1)
    return (w1 * (nv * (na > 0))).sum(dim=-1) * torch.rsqrt(n_act.clamp(min=1).float())

def pack_bool_mask(m):
    # Bit-pack bool tensor along last dim (8x VRAM savings for checkpointed Stage 2 active_all replay)
    shape = m.shape
    n = m.numel()
    pad = (-n) & 7
    flat = F.pad(m.reshape(-1), (0, pad)) if pad else m.reshape(-1)
    bits = (1 << torch.arange(8, dtype=torch.uint8, device=m.device))
    packed = (flat.view(-1, 8).to(torch.uint8) * bits).sum(dim=-1, dtype=torch.uint8).contiguous()
    return packed, shape

def unpack_bool_mask(packed, shape):
    n = 1
    for d in shape:
        n *= d
    shifts = torch.arange(8, dtype=torch.uint8, device=packed.device)
    return (((packed.unsqueeze(-1) >> shifts) & 1) != 0).reshape(-1)[:n].view(shape)

@torch.no_grad()
def _dexat_dep_min_batched(theta_s, theta_l, used, dep_count, gate_fill, dp_gated):
    # 4.7 (exact): batched argmin over (S, Gg, K) -> ts_k, tl_k, u_k, dc_k each (S, Gg)
    S, Gg, K = theta_s.shape
    SG = S * Gg
    dev = theta_s.device
    if theta_s.is_cuda and triton is not None and SG > 0 and 0 < K <= 2048:
        out_ts = torch.empty(SG, dtype=torch.float32, device=dev)
        out_tl = torch.empty(SG, dtype=torch.float32, device=dev)
        out_u = torch.empty(SG, dtype=torch.int8, device=dev)
        out_dc = torch.empty(SG, dtype=torch.float32, device=dev)
        sb, lb, s_int, l_int, dv = (p.detach().float().contiguous() for p in dp_gated)
        stc = time_constant(s_int).float().contiguous()
        ltc = time_constant(l_int).float().contiguous()
        KP = max(16, triton.next_power_of_2(K))
        nw = 1 if KP <= 64 else (2 if KP <= 256 else 4)
        _dexat_dep_min_kernel[(SG,)](
            theta_s.reshape(SG, K).contiguous(), theta_l.reshape(SG, K).contiguous(),
            used.reshape(SG, K).to(torch.int8).contiguous(), dep_count.reshape(SG, K).contiguous(),
            gate_fill.reshape(SG).contiguous(), sb, lb, stc, ltc, dv,
            out_ts, out_tl, out_u, out_dc, Gg, K, effective_dep_base(), KP=KP, num_warps=nw, enable_fp_fusion=False)
        return out_ts.view(S, Gg), out_tl.view(S, Gg), out_u.view(torch.bool).view(S, Gg), out_dc.view(S, Gg)
    # PyTorch exact fallback
    dp_b = [p.detach()[None, :, None] for p in dp_gated]
    _, _, new_thr_ng = dexat_step(theta_s, theta_l, used, *dp_b)
    occupied = torch.arange(K, device=dev)[None, None, :] < gate_fill.long()[:, :, None]
    k_min = torch.where(occupied, new_thr_ng - (dep_count.float() + 1.0), float('inf')).argmin(dim=2) # (S,Gg)
    o_s = torch.arange(S, device=dev)[:, None]
    o_g = torch.arange(Gg, device=dev)[None, :]
    return theta_s[o_s, o_g, k_min].float(), theta_l[o_s, o_g, k_min].float(), used[o_s, o_g, k_min], dep_count[o_s, o_g, k_min].float()

@torch.no_grad()
def _pot_aux_sorted_batched(nearest_all, next_a_all, in_a_all, seq_off, gv_s, fs_s, fill_s, weight, gat_idx,
                            donor_g, donor_init_packed, can_pot_S, nmda_room_a, nmda_scale_a, act_b_all):
    # 4.7 (exact): batched multi-stream _pot_aux_sorted across all S streams (1 launch/layer instead of 8).
    # nearest_all: (N_tot, Gg), next_a_all/in_a_all: (N_tot, I), gv_s/fs_s: (S, Gg, K), fill_s: (S, Gg),
    # can_pot_S: (S, Gg) bool, nmda_room_a/nmda_scale_a: (N_tot, Gg), act_b_all: (N_tot,) long
    N_tot, Gg = nearest_all.shape
    S, _, K = gv_s.shape
    dev = nearest_all.device
    v_next = next_a_all.gather(-1, nearest_all) # (N_tot, Gg)
    max_na = max((seq_off[s + 1] - seq_off[s] for s in range(S)), default=0)
    if N_tot == 0 or Gg == 0 or K == 0 or max_na == 0:
        acc = torch.zeros(N_tot, Gg, dtype=torch.bool, device=dev)
        cnt = torch.zeros(2, dtype=torch.int64, device=dev)
    elif nearest_all.is_cuda and triton is not None:
        v_t = v_next.float().t().contiguous() # (Gg, N_tot)
        n_t = nearest_all.to(torch.int32).t().contiguous() # (Gg, N_tot)
        acc_t = torch.empty(Gg, N_tot, dtype=torch.int8, device=dev)
        cnt_sg = torch.zeros(S * Gg, 2, dtype=torch.int32, device=dev)
        off_t = torch.tensor(seq_off, dtype=torch.int32, device=dev)
        BT, nw = _nc_cfg(max_na)
        log_k = max(1, K.bit_length())
        _pot_accepts_sorted_batched_kernel[(S * Gg, triton.cdiv(max_na, BT))](
            v_t, n_t, off_t, gv_s.reshape(S * Gg, K).contiguous(), fs_s.reshape(S * Gg, K).contiguous(),
            fill_s.reshape(S * Gg).contiguous(), acc_t, cnt_sg,
            N_tot, Gg, K, gate_eps, near_band, LOG=log_k, BT=BT, num_warps=nw, enable_fp_fusion=False)
        acc = acc_t.t().contiguous().view(torch.bool)
        cnt = cnt_sg.sum(dim=0, dtype=torch.int64)
    else:
        acc_parts = []
        cnt = torch.zeros(2, dtype=torch.int64, device=dev)
        for s_i in range(S):
            s0, s1 = seq_off[s_i], seq_off[s_i + 1]
            if s0 == s1:
                continue
            gi_i = gate_slots_inf(gv_s[s_i], fill_s[s_i])
            nd = (v_next[s0:s1].unsqueeze(-1) - gi_i[None]).abs()
            sf = (fs_s[s_i].long() == nearest_all[s0:s1].unsqueeze(-1)) & (torch.arange(K, device=dev)[None, None, :] < fill_s[s_i][None, :, None])
            d = nd.masked_fill(~sf, float('inf'))
            cnt += torch.stack([((d - gate_eps).abs() < near_band).sum(), torch.isfinite(d).sum()])
            acc_parts.append((aligned(nd) & sf).any(dim=-1))
        acc = torch.cat(acc_parts, dim=0) if acc_parts else torch.zeros(N_tot, Gg, dtype=torch.bool, device=dev)
    can_pot_a = can_pot_S.index_select(0, act_b_all) # (N_tot, Gg)
    if isinstance(weight, SplitOnlineWeight):
        gain = _pot_aux_gain_split(nearest_all.unsqueeze(0), v_next.unsqueeze(0), in_a_all.unsqueeze(0), acc.unsqueeze(0),
                                   weight.wgat.detach(), weight.wgen, weight.donor_gen_loc, donor_init_packed,
                                   can_pot_a.unsqueeze(0), nmda_room_a.unsqueeze(0), nmda_scale_a.unsqueeze(0))[0]
    else:
        gain = _pot_aux_gain(nearest_all.unsqueeze(0), v_next.unsqueeze(0), in_a_all.unsqueeze(0), acc.unsqueeze(0),
                             weight, gat_idx, donor_g, donor_init_packed, can_pot_a.unsqueeze(0),
                             nmda_room_a.unsqueeze(0), nmda_scale_a.unsqueeze(0))[0]
    return acc, cnt, gain

_NC_CFG = (128, 4) # 9B4.3: (BT, num_warps) for BG=1 L1-resident _nearest_cand_kernel (1 thread per token)

def _nc_cfg(n):
    # 4.5: adaptive token tile size so per-stream Na ~ 170 wastes ~11% instead of ~34% of CTAs
    if n <= 64:
        return 32, 1
    if n <= 256:
        return 64, 2
    return _NC_CFG

@torch.no_grad()
def _cand_sort_cached(cache, gate_vals, gate_fill, max_entries=None):
    # 9B4.3/4.5: sort gate_vals into (Kc, sv, ms, fill_i32), caching across steps for live earlier layers whose long-term
    # gates never change (saves int(gate_fill.max()) host sync + 6.3M sort + scatter_reduce on every live-NMDA step).
    if max_entries is None:
        max_entries = max(16, 2 * batch_size)
    if cache is not None:
        key = (gate_vals.data_ptr(), gate_vals._version, gate_fill.data_ptr(), gate_fill._version,
               gate_vals.shape, gate_vals.stride())
        hit = cache.get(key)
        if hit is not None:
            return hit[1]
    G = gate_vals.size(0)
    Kc = min(int(gate_fill.max()), gate_vals.size(1)) if G > 0 else 0
    if Kc == 0:
        res = (0, None, None, None)
    else:
        fill = gate_fill.long().clamp(0, Kc)
        gi = gate_slots_inf(gate_vals[:, :Kc].float(), fill) # (G,Kc) unoccupied slots +inf
        sv, sidx = torch.sort(gi, dim=1, stable=True) # sv (G,Kc) ascending contiguous
        new = torch.ones_like(sv, dtype=torch.bool)
        new[:, 1:] = sv[:, 1:] != sv[:, :-1]
        rid = new.long().cumsum(dim=1) - 1
        ms_dt = torch.int16 if Kc < 32767 else torch.int32
        ms = torch.full_like(sidx, Kc).scatter_reduce_(1, rid, sidx, reduce='amin').gather(1, rid).to(ms_dt).contiguous()
        res = (Kc, sv.contiguous(), ms, fill.to(torch.int32).contiguous())
    if cache is not None:
        if len(cache) >= max_entries:
            cache.pop(next(iter(cache)))
        cache[key] = ((gate_vals, gate_fill), res)
    return res

@torch.no_grad()
def nearest_gate_tokens_cand(gate_vals, gate_fill, ref, cand, cand_cache=None, cand_len=None, presorted=None):
    # 9B3/9B4.3/4.5/4.7: candidate-feature nearest search for gated neurons: gate_vals (Gg,K) fp32, gate_fill (Gg,) int16/long,
    # ref (B,T,I) fp32, cand (Gg,m) int16/long, optional cand_len (Gg,), optional presorted=(Kc, sv, ms, fill_i32)
    # -> slot (B,T,Gg) long, input index (B,T,Gg) long.
    B, T, I = ref.shape
    G, m = cand.shape
    N = B * T
    dev = ref.device
    if N == 0 or G == 0 or m == 0:
        z = torch.zeros(B, T, G, dtype=torch.long, device=dev)
        return z, z.clone()
    if presorted is not None:
        Kc, sv, ms, fill_i32 = presorted
    else:
        Kc, sv, ms, fill_i32 = _cand_sort_cached(cand_cache, gate_vals, gate_fill)
    if Kc == 0:
        z = torch.zeros(B, T, G, dtype=torch.long, device=dev)
        return z, z.clone()
    cl_i32 = (torch.full((G,), m, dtype=torch.int32, device=dev) if cand_len is None
              else cand_len.to(torch.int32).clamp(0, m).contiguous())
    x = ref.reshape(N, I).to(sv.dtype)
    if x.is_cuda and sv.dtype == torch.float32 and m > 0:
        ext = _get_sixeyes_cuda_ext()
        if ext is not None and Kc <= 1024 and ms.dtype in (torch.int16, torch.int32):
            off_t = torch.tensor([0, N], dtype=torch.int32, device=dev)
            slot, near = ext.nearest_cand_batched_cuda(
                x.t().contiguous(), off_t, cand.contiguous(), cl_i32,
                sv.contiguous(), ms.contiguous(), fill_i32.contiguous(), int(N))
            return slot.view(B, T, G), near.view(B, T, G)
        if triton is not None:
            slot_t = torch.empty(G, N, dtype=torch.long, device=dev)
            near_t = torch.empty(G, N, dtype=torch.long, device=dev)
            BT, nw = _nc_cfg(N)
            # Static LOG for training (1 compile); exact Kc.bit_length() when cached on live earlier layers
            log_k = max(1, (Kc if (cand_cache is not None or presorted is not None) else gate_vals.size(1)).bit_length())
            _nearest_cand_kernel[(G, triton.cdiv(N, BT))](
                x.t().contiguous(), cand.contiguous(), cl_i32, sv, ms, fill_i32,
                slot_t, near_t, N, G, m, Kc, LOG=log_k, BT=BT, num_warps=nw,
                enable_fp_fusion=False)
            return slot_t.t().contiguous().view(B, T, G), near_t.t().contiguous().view(B, T, G)
    nu = fill_i32.long()[:, None] # (G,1)
    ms_i32 = ms.to(torch.int32)
    cand_l = cand.long()
    cl_l = cl_i32.long()
    ar_j = torch.arange(m, dtype=torch.int32, device=dev)[None, :, None] # (1,m,1)
    cand_ok = ar_j < cl_l[:, None, None] # (G,m,1)
    step = max(1, nearest_chunk // max(1, G * m)) # (token, neuron, candidate) values per chunk <= nearest_chunk
    slots, nears = [], []
    for n0 in range(0, N, step):
        xt = x[n0:n0 + step].t().contiguous() # (I,nc)
        nc = xt.size(1)
        v = xt[cand_l].view(G, m * nc) # (G,m,nc) -> (G,m*nc): v[g, j*nc + t] = x[n0 + t, cand[g, j]]
        p = torch.searchsorted(sv, v) # (G,m*nc) long, in [0, fill]
        ok_lo = p > 0
        ok_hi = p < nu
        c = (p - 1).clamp_(min=0)
        d_lo = torch.where(ok_lo, (sv.gather(1, c) - v).abs(), float('inf'))
        s_lo = ms_i32.gather(1, c)
        c = p.clamp_(max=Kc - 1) # in place: p is not needed any more
        d_hi = torch.where(ok_hi, (sv.gather(1, c) - v).abs(), float('inf'))
        s_hi = ms_i32.gather(1, c)
        del p, c, v, ok_lo, ok_hi
        d = torch.minimum(d_lo, d_hi)
        s = torch.where(d_lo < d_hi, s_lo, torch.where(d_hi < d_lo, s_hi, torch.minimum(s_lo, s_hi))) # equidistant: lower slot
        del d_lo, d_hi, s_lo, s_hi
        d = torch.where(cand_ok, d.view(G, m, nc), float('inf'))
        s = s.view(G, m, nc)
        tie = d == d.amin(dim=1, keepdim=True) # min distance over the active candidates
        smin = torch.where(tie, s, Kc).amin(dim=1, keepdim=True) # then the lowest slot
        tie &= s == smin
        j = torch.where(tie, ar_j, m).amin(dim=1) # then the lowest candidate rank, (G,nc) int32
        del d, s, tie
        slots.append(smin.squeeze(1).clamp_(max=Kc - 1))
        nears.append(cand_l.gather(1, j.clamp_(max=m - 1).long()))
    has = ((gate_fill > 0) & (cl_l > 0))[:, None]
    slot = torch.where(has, torch.cat(slots, dim=1).long(), 0) # (G,N)
    nearest = torch.where(has, torch.cat(nears, dim=1), 0)
    return slot.t().reshape(B, T, G), nearest.t().reshape(B, T, G)

@torch.no_grad()
def nearest_gate_tokens_cand_batched(gates_S, fill_S, ref_all, seq_off, cand, cand_cache=None, cand_len=None, presorted=None):
    # 4.5/4.7 (exact): batched multi-stream candidate-feature nearest search for shared_gates=False.
    # gates_S (S,Gg,K), fill_S (S,Gg), ref_all (Na_total,I), seq_off list[int] of len S+1 -> slot (Na_total,Gg), nearest (Na_total,Gg)
    S, G, K = gates_S.shape
    N_tot = ref_all.size(0)
    m = cand.size(1)
    dev = ref_all.device
    if N_tot == 0 or G == 0 or S == 0 or m == 0:
        z = torch.zeros(N_tot, G, dtype=torch.long, device=dev)
        return z, z.clone()
    max_na = max(seq_off[s + 1] - seq_off[s] for s in range(S))
    if max_na == 0:
        z = torch.zeros(N_tot, G, dtype=torch.long, device=dev)
        return z, z.clone()
    if ref_all.is_cuda:
        if presorted is not None:
            Kc, sv, ms, fill_i32 = presorted
        else:
            Kc, sv, ms, fill_i32 = _cand_sort_cached(cand_cache, gates_S.reshape(S * G, K), fill_S.reshape(S * G))
        if Kc == 0:
            z = torch.zeros(N_tot, G, dtype=torch.long, device=dev)
            return z, z.clone()
        cl_i32 = (torch.full((G,), m, dtype=torch.int32, device=dev) if cand_len is None
                  else cand_len.to(torch.int32).clamp(0, m).contiguous())
        x = ref_all.to(sv.dtype)
        if sv.dtype == torch.float32:
            off_t = torch.tensor(seq_off, dtype=torch.int32, device=dev)
            ext = _get_sixeyes_cuda_ext()
            if ext is not None and Kc <= 1024 and ms.dtype in (torch.int16, torch.int32):
                return ext.nearest_cand_batched_cuda(
                    x.t().contiguous(), off_t, cand.contiguous(), cl_i32,
                    sv.contiguous(), ms.contiguous(), fill_i32.contiguous(), int(max_na))
            if triton is not None:
                slot_t = torch.empty(G, N_tot, dtype=torch.long, device=dev)
                near_t = torch.empty(G, N_tot, dtype=torch.long, device=dev)
                BT, nw = _nc_cfg(max_na)
                log_k = max(1, (Kc if (cand_cache is not None or presorted is not None) else K).bit_length())
                _nearest_cand_batched_kernel[(S * G, triton.cdiv(max_na, BT))](
                    x.t().contiguous(), off_t, cand.contiguous(), cl_i32, sv, ms, fill_i32,
                    slot_t, near_t, N_tot, G, m, Kc, LOG=log_k, BT=BT, num_warps=nw,
                    enable_fp_fusion=False)
                return slot_t.t().contiguous(), near_t.t().contiguous()
    # CPU / non-Triton fallback: exact per-stream delegation
    slot_out = torch.zeros(N_tot, G, dtype=torch.long, device=dev)
    near_out = torch.zeros(N_tot, G, dtype=torch.long, device=dev)
    for s_i in range(S):
        s0, s1 = seq_off[s_i], seq_off[s_i + 1]
        if s0 == s1:
            continue
        ps_i = (presorted[0], presorted[1][s_i * G:(s_i + 1) * G], presorted[2][s_i * G:(s_i + 1) * G],
                presorted[3][s_i * G:(s_i + 1) * G]) if presorted is not None else None
        sl, nr = nearest_gate_tokens_cand(gates_S[s_i], fill_S[s_i], ref_all[s0:s1].unsqueeze(0), cand,
                                          cand_cache=cand_cache, cand_len=cand_len, presorted=ps_i)
        slot_out[s0:s1] = sl[0]
        near_out[s0:s1] = nr[0]
    return slot_out, near_out

def soft_gate_match_tokens(gate_vals_g, gate_fill_g, ctx, eps, temp, cand, cand_cache=None, need_score=True, cand_len=None,
                           pre_match=None, return_slot=False):
    # 9B4.1 / 9B4.3 / 4.5 / 4.6: gated-only per-token soft gate match: gate_vals_g (Gg,K) fp32, gate_fill_g (Gg,) int16/long,
    # ctx (B,T,I) fp32, eps scalar or (Gg,), cand (Gg,m) int16/long, optional cand_len (Gg,),
    # pre_match optional (slot (B,T,Gg), nearest (B,T,Gg)) -> score, nearest, hard, dist (plus slot if return_slot).
    Gg = gate_vals_g.size(0)
    B, T, _ = ctx.shape
    ref = ctx.detach()
    if Gg == 0:
        z_f = ctx.new_zeros(B, T, 0)
        z_l = torch.zeros(B, T, 0, dtype=torch.long, device=ctx.device)
        z_b = torch.zeros(B, T, 0, dtype=torch.bool, device=ctx.device)
        if return_slot:
            return (z_f if need_score else None), z_l, z_b, z_f, z_l
        return (z_f if need_score else None), z_l, z_b, z_f
    if pre_match is not None:
        slot, nearest = pre_match
    else:
        with torch.no_grad():
            slot, nearest = nearest_gate_tokens_cand(gate_vals_g, gate_fill_g, ref, cand, cand_cache=cand_cache, cand_len=cand_len)
    g = gate_vals_g[torch.arange(Gg, device=slot.device), slot] # (B,T,Gg)
    c = ctx.gather(-1, nearest) # (B,T,Gg) with grad
    dist = (g - c).abs()
    has_gate = (gate_fill_g > 0)[None, None, :]
    score = torch.sigmoid((eps - dist) / temp) * has_gate if need_score else None
    hard = (dist.detach() < eps) & has_gate
    if return_slot:
        return score, nearest, hard, dist.detach(), slot
    return score, nearest, hard, dist.detach()

def retain_significant(nmda_vals, nmda_idx, nmda_age, lifetime, new_val, new_idx, potentiated):
    # every retained value ages by one update step and expires at 0; a potentiated neuron retains up to pot_per_step
    # significant values in empty slots (only into empty slots, blocked once every slot is in use).
    # 9B4.1/4.5: 1-pass Triton kernel on CUDA (eliminates 412 MB int64 cumsum/gather at Kn=512); preserves idx/age dtypes
    idx_dt, age_dt = nmda_idx.dtype, nmda_age.dtype
    if potentiated.ndim == 1:
        potentiated = potentiated[:, None]
        new_val = new_val[:, None]
        new_idx = new_idx[:, None]
    R, Kn = nmda_vals.shape
    P = potentiated.size(1)
    if P == 0:
        age_i = (nmda_age.to(torch.int16) - 1).clamp_(min=0)
        return nmda_vals, nmda_idx, age_i.to(age_dt), torch.zeros_like(nmda_age, dtype=torch.bool)
    age_max = 255 if age_dt == torch.uint8 else 32767 if age_dt == torch.int16 else (1 << 30)
    if nmda_vals.is_cuda and triton is not None and R > 0 and 0 < Kn <= 2048:
        out_vals = torch.empty_like(nmda_vals, memory_format=torch.contiguous_format)
        out_idx = torch.empty_like(nmda_idx, memory_format=torch.contiguous_format)
        out_age = torch.empty_like(nmda_age, memory_format=torch.contiguous_format)
        out_slot = torch.empty(R, Kn, dtype=torch.int8, device=nmda_vals.device)
        n_pot = potentiated.sum(dim=1, dtype=torch.int32).contiguous()
        KP = max(16, triton.next_power_of_2(Kn))
        nw = 1 if KP <= 64 else (2 if KP <= 256 else 4)
        _retain_significant_kernel[(R,)](
            nmda_vals.contiguous(), nmda_idx.contiguous(), nmda_age.contiguous(), lifetime.contiguous(),
            new_val.to(nmda_vals.dtype).contiguous(), new_idx.to(idx_dt).contiguous(), n_pot,
            out_vals, out_idx, out_age, out_slot, Kn, P, age_max, KP=KP, num_warps=nw)
        return out_vals, out_idx, out_age, out_slot.view(torch.bool)
    age_i = (nmda_age.to(torch.int16) - 1).clamp_(min=0)
    empty = age_i == 0
    rank = empty.cumsum(dim=1, dtype=torch.int32).sub_(1)
    n_pot = potentiated.sum(dim=1, dtype=torch.int32)
    slot = empty & (rank < n_pot[:, None])
    r_idx = rank.clamp_(0, P - 1).long()
    nmda_vals = torch.where(slot, new_val.to(nmda_vals.dtype).gather(1, r_idx), nmda_vals)
    nmda_idx = torch.where(slot, new_idx.to(idx_dt).gather(1, r_idx), nmda_idx)
    life_i = lifetime.to(torch.int16).clamp(min=0, max=age_max)
    nmda_age = torch.where(slot, life_i[:, None], age_i).to(age_dt)
    return nmda_vals, nmda_idx, nmda_age, slot # 9B3.1: slot (rows, Kn) bool, where a new value was written (a birth)

def dexat_step(theta_s, theta_l, used, s_bias, l_bias, s_int, l_int, dev):
    # one step of the gate depreciation DEXAT equation, shared by depreciate (no grad) and GatedLinear.forward (surrogate)
    theta_s = theta_s.float()
    theta_l = theta_l.float()
    s_tc = time_constant(s_int)
    l_tc = time_constant(l_int)
    theta_s = torch.where(used, (theta_s + dev) * s_tc, (theta_s - dev) * s_tc + (1 - s_tc))
    theta_l = torch.where(used, (theta_l + dev) * l_tc, (theta_l - dev) * l_tc + (1 - l_tc))
    return theta_s, theta_l, effective_dep_base() + s_bias * theta_s + l_bias * theta_l

def depreciate(gates, fill, used, dep_count, theta_s, theta_l, thr, s_bias, l_bias, s_int, l_int, dev, feat):
    # fasterv4 / 9B4.1 / 4.5: gated-only (Gg,K); handles compressed live dtypes (int16 fill/dep_count/feat, fp16 theta_*/thr)
    # 4.5: 1-pass Triton kernel on CUDA (eliminates 50M sort + 6x int64 gather for shared_gates=False)
    G, K = gates.shape
    fill_dt, dc_dt, th_dt = fill.dtype, dep_count.dtype, theta_s.dtype
    dc_max = 32767 if dc_dt == torch.int16 else (1 << 30)
    db = effective_dep_base()
    if gates.is_cuda and triton is not None and G > 0 and 0 < K <= 2048 and gates.dtype == torch.float32:
        og = torch.empty_like(gates, memory_format=torch.contiguous_format)
        of = torch.empty_like(fill, memory_format=torch.contiguous_format)
        odc = torch.empty_like(dep_count, memory_format=torch.contiguous_format)
        ots = torch.empty_like(theta_s, memory_format=torch.contiguous_format)
        otl = torch.empty_like(theta_l, memory_format=torch.contiguous_format)
        othr = torch.empty_like(thr, memory_format=torch.contiguous_format)
        oft = torch.empty_like(feat, memory_format=torch.contiguous_format)
        s_tc = time_constant(s_int).float().contiguous()
        l_tc = time_constant(l_int).float().contiguous()
        KP = max(16, triton.next_power_of_2(K))
        nw = 1 if KP <= 64 else (2 if KP <= 256 else 4)
        _depreciate_kernel[(G,)](
            gates.contiguous(), fill.contiguous(), used.to(torch.int8).contiguous(),
            dep_count.contiguous(), theta_s.contiguous(), theta_l.contiguous(), thr.contiguous(), feat.contiguous(),
            s_bias.float().contiguous(), l_bias.float().contiguous(), s_tc, l_tc, dev.float().contiguous(),
            og, of, odc, ots, otl, othr, oft,
            K, dc_max, db, int(gate_min_fill), KP=KP, CLAMP_FP16=(th_dt == torch.float16),
            num_warps=nw, enable_fp_fusion=False)
        return (og, of, odc, ots, otl, othr, oft)
    fill_l = fill.long()
    slot = torch.arange(K, device=gates.device)[None, :]
    occupied = slot < fill_l[:, None]
    dc_i = torch.where(used, torch.zeros(dep_count.shape, dtype=torch.int32, device=gates.device),
                       dep_count.to(torch.int32) + 1).clamp_(max=dc_max)
    ts_f, tl_f, new_thr = dexat_step(theta_s, theta_l, used, s_bias[:, None], l_bias[:, None], s_int[:, None], l_int[:, None], dev[:, None])
    thr_f = thr.float()
    expired = (dc_i.float() >= thr_f) & ~used & occupied
    keep = occupied & ~expired
    newest_rank = fill_l[:, None] - 1 - slot
    short = keep.sum(dim=1) < gate_min_fill
    keep = keep | (occupied & short[:, None] & (newest_rank < gate_min_fill))
    thr_f = torch.where(expired | (thr_f == db), new_thr, thr_f)
    dc_i = torch.where(expired, torch.zeros_like(dc_i), dc_i)
    order = torch.sort((~keep).to(torch.int8), dim=1, stable=True).indices
    gates, dc_i, ts_f, tl_f, thr_f, feat = (t.gather(1, order) for t in (gates, dc_i, ts_f, tl_f, thr_f, feat))
    fill_new = keep.sum(dim=1)
    empty = slot >= fill_new[:, None]
    gates = gates.masked_fill(empty, 0.0)
    dc_i = dc_i.masked_fill(empty, 0)
    ts_f = ts_f.masked_fill(empty, 0.0)
    tl_f = tl_f.masked_fill(empty, 0.0)
    thr_f = thr_f.masked_fill(empty, db)
    feat = feat.masked_fill(empty, 0)
    if th_dt == torch.float16:
        ts_f = ts_f.clamp(-65504.0, 65504.0)
        tl_f = tl_f.clamp(-65504.0, 65504.0)
        thr_f = thr_f.clamp(-65504.0, 65504.0)
    return (gates, fill_new.to(fill_dt), dc_i.to(dc_dt), ts_f.to(th_dt), tl_f.to(th_dt), thr_f.to(th_dt), feat)

@torch.no_grad()
def _pot_aux_gain_split(nearest, v_next, in_a, accepts_next, w_gat, w_gen, donor_gen_loc, donor_init_packed,
                        can_pot, nmda_room, nmda_scale):
    # prod-online: SplitOnlineWeight companion to _pot_aux_gain (tensor-only, zero dynamo break)
    Gg = w_gat.size(0)
    o_loc = torch.arange(Gg, device=w_gat.device)
    w_near = w_gat[o_loc, nearest].float()
    w_donor = w_gen[donor_gen_loc, nearest].float()
    adds = ~accepts_next & (v_next != 0)
    donor_new = ~get_donor_init(donor_init_packed, o_loc, nearest)
    copies = donor_new & adds & can_pot
    w_after = torch.where(copies, w_donor, w_near)
    w_birth = torch.where(donor_new, w_donor, w_near)
    v_near = in_a.gather(-1, nearest)
    gain = v_next * w_after * adds * can_pot
    gain = gain + v_near * w_birth * nmda_room * nmda_scale
    return gain

@torch.compile(dynamic=True)
@torch.no_grad()
def _pot_aux_gain(nearest, v_next, in_a, accepts_next, weight, gat_idx, donor_g, donor_init_packed, can_pot,
                  nmda_room, nmda_scale):
    # 4.5: O(Na*Gg) post-lookup gain computation (paired with _pot_accepts_sorted_kernel)
    Gg = gat_idx.size(0)
    o_loc = torch.arange(Gg, device=weight.device)
    w_near = weight[gat_idx, nearest].float()
    w_donor = weight[donor_g, nearest].float()
    adds = ~accepts_next & (v_next != 0) # featurev11: a value of exactly 0 is never added
    donor_new = ~get_donor_init(donor_init_packed, o_loc, nearest)
    copies = donor_new & adds & can_pot
    w_after = torch.where(copies, w_donor, w_near)
    w_birth = torch.where(donor_new, w_donor, w_near)
    v_near = in_a.gather(-1, nearest)
    gain = v_next * w_after * adds * can_pot
    gain = gain + v_near * w_birth * nmda_room * nmda_scale
    return gain

@torch.no_grad()
def _pot_aux_sorted(nearest, next_a, in_a, gv_s, fs_s, fill_s, weight, gat_idx, donor_g, donor_init_packed,
                    can_pot, nmda_room, nmda_scale):
    # 4.5 (exact): binary-search lookup into sorted (gv_s, fs_s, fill_s) instead of scanning all K=512 slots
    _, Na, Gg = nearest.shape
    K = gv_s.size(1)
    dev = nearest.device
    v_next = next_a.gather(-1, nearest) # (1,Na,Gg)
    if Na == 0 or Gg == 0 or K == 0:
        acc = torch.zeros(1, Na, Gg, dtype=torch.bool, device=dev)
        cnt = torch.zeros(2, dtype=torch.int64, device=dev)
    else:
        v_t = v_next[0].float().t().contiguous() # (Gg,Na)
        n_t = nearest[0].to(torch.int32).t().contiguous() # (Gg,Na)
        acc_t = torch.empty(Gg, Na, dtype=torch.int8, device=dev)
        cnt_g = torch.zeros(Gg, 2, dtype=torch.int32, device=dev)
        BT, nw = _nc_cfg(Na)
        log_k = max(1, K.bit_length())
        _pot_accepts_sorted_kernel[(Gg, triton.cdiv(Na, BT))](
            v_t, n_t, gv_s, fs_s, fill_s, acc_t, cnt_g,
            Na, K, gate_eps, near_band, LOG=log_k, BT=BT, num_warps=nw, enable_fp_fusion=False)
        acc = acc_t.t().contiguous().view(torch.bool).unsqueeze(0)
        cnt = cnt_g.sum(dim=0, dtype=torch.int64)
    if isinstance(weight, SplitOnlineWeight):
        gain = _pot_aux_gain_split(nearest, v_next, in_a, acc, weight.wgat.detach(), weight.wgen, weight.donor_gen_loc,
                                   donor_init_packed, can_pot, nmda_room, nmda_scale)
    else:
        gain = _pot_aux_gain(nearest, v_next, in_a, acc, weight, gat_idx, donor_g, donor_init_packed,
                             can_pot, nmda_room, nmda_scale)
    return acc, cnt, gain

@torch.no_grad()
def _pot_aux_split(nearest, next_a, in_a, gi, gate_feat, w_gat, w_gen, donor_gen_loc, donor_init_packed,
                   can_pot, nmda_room, nmda_scale):
    v_next = next_a.gather(-1, nearest)
    next_dist = (v_next.unsqueeze(-1) - gi).abs()
    same_feat = gate_feat.long() == nearest.unsqueeze(-1)
    d = next_dist.masked_fill(~same_feat, float('inf'))
    counts = torch.stack([((d - gate_eps).abs() < near_band).sum(), torch.isfinite(d).sum()])
    accepts_next = (aligned(next_dist) & same_feat).any(dim=-1)
    gain = _pot_aux_gain_split(nearest, v_next, in_a, accepts_next, w_gat, w_gen, donor_gen_loc, donor_init_packed,
                               can_pot, nmda_room, nmda_scale)
    return accepts_next, counts, gain

@torch.compile(dynamic=True)
@torch.no_grad()
def _pot_aux(nearest, next_a, in_a, gi, gate_feat, weight, gat_idx, donor_g, donor_init_packed, can_pot, nmda_room,
             nmda_scale):
    # 9B4.1: gated-only (Gg rows): nearest (1,Na,Gg), next_a / in_a (1,Na,I), gi (Gg,K), gate_feat (Gg,K) int16/long,
    # weight (G,I), gat_idx (Gg,), donor_g (Gg,), donor_init_packed (Gg,ceil(I/8)) uint8, can_pot (Gg,),
    # nmda_room (1,Na,Gg) or (Gg,), nmda_scale (1,Na,Gg) or (Gg,) -> accepts_next (1,Na,Gg), counts (2,), gain (1,Na,Gg)
    Gg = gat_idx.size(0)
    o_loc = torch.arange(Gg, device=weight.device)
    v_next = next_a.gather(-1, nearest)
    next_dist = (v_next.unsqueeze(-1) - gi).abs()
    same_feat = gate_feat.long() == nearest.unsqueeze(-1)
    d = next_dist.masked_fill(~same_feat, float('inf'))
    counts = torch.stack([((d - gate_eps).abs() < near_band).sum(), torch.isfinite(d).sum()])
    accepts_next = (aligned(next_dist) & same_feat).any(dim=-1)
    w_near = weight[gat_idx, nearest].float()
    w_donor = weight[donor_g, nearest].float()
    adds = ~accepts_next & (v_next != 0) # featurev11: a value of exactly 0 is never added
    donor_new = ~get_donor_init(donor_init_packed, o_loc, nearest)
    copies = donor_new & adds & can_pot
    w_after = torch.where(copies, w_donor, w_near)
    w_birth = torch.where(donor_new, w_donor, w_near)
    v_near = in_a.gather(-1, nearest)
    gain = v_next * w_after * adds * can_pot
    gain = gain + v_near * w_birth * nmda_room * nmda_scale
    return accepts_next, counts, gain

# ---------------- the flagging DEXAT on the grafted layer's attention ----------------

@torch.no_grad()
def _dexat_fire_loop(diffs, base, bias1, bias2, tc1, tc2, dev, state=None):
    # featurev8: the position loop of dexat_scan, the fallback (CPU / no Triton / non-float32); featurev3 swapped equations
    # 9B3.8 KV cache: state (a dict, or None) carries the scan across calls: theta1 / theta2 (B,H) float32 and count (B,H)
    # long are read from it when present (else zeros, as a scan from position 0) and the final values are written back
    B, H, T = diffs.shape
    if state is not None and 'theta1' in state:
        theta1, theta2, count = state['theta1'], state['theta2'], state['count'].long()
    else:
        theta1 = diffs.new_zeros(B, H)
        theta2 = diffs.new_zeros(B, H)
        count = torch.zeros(B, H, dtype=torch.long, device=diffs.device)
    fired_all, allowed_all = [], []
    for t in range(T):
        threshold = base + bias1 * theta1 + bias2 * theta2
        margin = diffs[:, :, t] - threshold
        allowed = count >= 2
        fired = (margin < 0) & allowed
        fired_all.append(fired)
        allowed_all.append(allowed)
        theta1 = torch.where(fired, (theta1 - dev) * tc1 + (1 - tc1), (theta1 + dev) * tc1)
        theta2 = torch.where(fired, (theta2 - dev) * tc2 + (1 - tc2), (theta2 + dev) * tc2)
        count = torch.where(fired, torch.zeros_like(count), count + 1)
    if state is not None:
        state.update(theta1=theta1, theta2=theta2, count=count)
    return torch.stack(fired_all, dim=-1), torch.stack(allowed_all, dim=-1)

if triton is not None:
    @triton.jit
    def _dexat_scan_kernel(diffs_ptr, base_ptr, bias1_ptr, bias2_ptr, tc1_ptr, tc2_ptr, dev_ptr, fired_ptr, allowed_ptr,
                           th1_ptr, th2_ptr, cnt_ptr, L, H, T, BLOCK: tl.constexpr, LOAD_STATE: tl.constexpr,
                           STORE_STATE: tl.constexpr):
        # featurev8: one lane per (batch, head), the same float32 operations in the same order as _dexat_fire_loop
        # 9B3.8 KV cache: LOAD_STATE starts the scan from th1 / th2 / cnt (L,) (else zeros), STORE_STATE writes the
        # final values back to them (the scan state carried from one generation step to the next)
        lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = lane < L
        h = lane % H
        base = tl.load(base_ptr + h, mask=m, other=0.0)
        bias1 = tl.load(bias1_ptr + h, mask=m, other=0.0)
        bias2 = tl.load(bias2_ptr + h, mask=m, other=0.0)
        tc1 = tl.load(tc1_ptr + h, mask=m, other=0.0)
        tc2 = tl.load(tc2_ptr + h, mask=m, other=0.0)
        dev = tl.load(dev_ptr + h, mask=m, other=0.0)
        one_m_tc1 = 1.0 - tc1
        one_m_tc2 = 1.0 - tc2
        if LOAD_STATE:
            theta1 = tl.load(th1_ptr + lane, mask=m, other=0.0)
            theta2 = tl.load(th2_ptr + lane, mask=m, other=0.0)
            count = tl.load(cnt_ptr + lane, mask=m, other=0)
        else:
            theta1 = tl.zeros([BLOCK], dtype=tl.float32)
            theta2 = tl.zeros([BLOCK], dtype=tl.float32)
            count = tl.zeros([BLOCK], dtype=tl.int32)
        row = lane.to(tl.int64) * T
        for t in range(T):
            d = tl.load(diffs_ptr + row + t, mask=m, other=0.0)
            threshold = (base + bias1 * theta1) + bias2 * theta2
            margin = d - threshold
            allowed = count >= 2
            fired = (margin < 0) & allowed
            tl.store(fired_ptr + row + t, fired.to(tl.int8), mask=m)
            tl.store(allowed_ptr + row + t, allowed.to(tl.int8), mask=m)
            theta1 = tl.where(fired, (theta1 - dev) * tc1 + one_m_tc1, (theta1 + dev) * tc1)
            theta2 = tl.where(fired, (theta2 - dev) * tc2 + one_m_tc2, (theta2 + dev) * tc2)
            count = tl.where(fired, 0, count + 1)
        if STORE_STATE:
            tl.store(th1_ptr + lane, theta1, mask=m)
            tl.store(th2_ptr + lane, theta2, mask=m)
            tl.store(cnt_ptr + lane, count, mask=m)

def _dexat_fire_triton(diffs, base, bias1, bias2, tc1, tc2, dev, state=None):
    # state: as _dexat_fire_loop's (the count is kept as int32 here; at most the tokens since the last firing)
    B, H, T = diffs.shape
    d = diffs.detach().contiguous()
    hp = [x.detach().to(torch.float32).contiguous() for x in (base, bias1, bias2, tc1, tc2, dev)]
    fired = torch.empty(B, H, T, dtype=torch.int8, device=d.device)
    allowed = torch.empty(B, H, T, dtype=torch.int8, device=d.device)
    L = B * H
    BLOCK = 32
    load = state is not None and 'theta1' in state
    if state is not None:
        th1 = state['theta1'].to(torch.float32).contiguous().clone() if load else d.new_zeros(B, H)
        th2 = state['theta2'].to(torch.float32).contiguous().clone() if load else d.new_zeros(B, H)
        cnt = state['count'].to(torch.int32).contiguous().clone() if load else torch.zeros(B, H, dtype=torch.int32, device=d.device)
    else:
        th1 = th2 = cnt = fired # unused (LOAD_STATE / STORE_STATE False)
    _dexat_scan_kernel[(triton.cdiv(L, BLOCK),)](d, *hp, fired, allowed, th1, th2, cnt, L, H, T, BLOCK=BLOCK,
                                                 LOAD_STATE=load, STORE_STATE=state is not None, num_warps=1,
                                                 enable_fp_fusion=False)
    if state is not None:
        state.update(theta1=th1, theta2=th2, count=cnt)
    return fired.view(torch.bool), allowed.view(torch.bool)

def dexat_scan(diffs, base, bias1, bias2, tc1, tc2, dev, state=None):
    # diffs (B,H,T) float32, every other tensor (H,) -> activated (B,H,T): hard 0/1 in the forward pass, the sigmoid
    # surrogate (recomputed thresholds, one matmul per exponential) in the backward pass
    # 9B3.8 KV cache: state (dict) continues the scan from an earlier call and is updated (no gradient only: the
    # surrogate below assumes a scan from position 0)
    B, H, T = diffs.shape
    if state is not None and torch.is_grad_enabled():
        raise RuntimeError('dexat_scan: a carried scan state (KV-cached generation) is for no-grad forwards only')
    with torch.no_grad():
        if triton is not None and diffs.is_cuda and diffs.dtype == torch.float32 and all(x.dtype == torch.float32 for x in (base, bias1, bias2, tc1, tc2, dev)):
            fired, allowed = _dexat_fire_triton(diffs, base, bias1, bias2, tc1, tc2, dev, state=state)
        else:
            fired, allowed = _dexat_fire_loop(diffs, base, bias1, bias2, tc1, tc2, dev, state=state)
    # 9B4.3: skip O(T^2) surrogate matmuls when no DEXAT parameter needs grad (live earlier layers in distill & heal)
    if not torch.is_grad_enabled() or not any(p.requires_grad for p in (base, bias1, bias2, tc1, tc2, dev)):
        return fired.float()
    # featurev3: theta[t] = sum_{s<t} tc^(t-1-s) * c[s], with c[s] = (1 - tc) - dev*tc if position s fired, else dev*tc
    ar = torch.arange(T, device=diffs.device)
    expo = ar[:, None] - 1 - ar[None, :]
    lower = expo >= 0
    expo = expo.clamp(min=0).to(diffs.dtype)
    def theta_seq(tc):
        P = torch.where(lower, tc[:, None, None] ** expo, 0.0) # (H,T,T)
        c = torch.where(fired, ((1 - tc) - dev * tc)[:, None], (dev * tc)[:, None]) # (B,H,T)
        return torch.einsum('hts,bhs->bht', P, c)
    threshold = base[:, None] + bias1[:, None] * theta_seq(tc1) + bias2[:, None] * theta_seq(tc2)
    soft = torch.sigmoid(-(diffs - threshold) / ste_temp) * allowed
    return fired.float() + soft - soft.detach()

def _head_rows(q, k, x, h, n_rep, t0, t1, scaling):
    # rows t0..t1-1 of head h's causal softmax attention applied to x: q (B,H,T,D), k (B,Hkv,T,D), x (B,T,I) -> (B,t1-t0,I)
    # (float32; the same scores Qwen attends with: q and k after QK-norm and RoPE, query head h reads kv head h // n_rep)
    qh = q[:, h, t0:t1].float() # (B,c,D)
    kh = k[:, h // n_rep, :t1].float() # (B,t1,D)
    s = (qh @ kh.transpose(1, 2)) * scaling # (B,c,t1)
    causal = torch.arange(t0, t1, device=q.device)[:, None] >= torch.arange(t1, device=q.device)[None, :]
    s = s.masked_fill(~causal, float('-inf'))
    return torch.softmax(s, dim=-1) @ x[:, :t1] # (B,c,I)

def _head_rows_at(q, k, x, h, n_rep, b, ts, t_end, scaling):
    # 9B: the rows ts (c,) (ascending, all < t_end) of sequence b's head h causal softmax attention applied to x ->
    # (c,I); the same scores as _head_rows, only the requested query rows are computed, against keys 0..t_end-1
    qh = q[b, h].index_select(0, ts).float() # (c,D)
    kh = k[b, h // n_rep, :t_end].float() # (t_end,D)
    s = (qh @ kh.t()) * scaling # (c,t_end)
    causal = torch.arange(t_end, device=q.device)[None, :] <= ts[:, None]
    s = s.masked_fill(~causal, float('-inf'))
    return torch.softmax(s, dim=-1) @ x[b, :t_end] # (c,I)

class HeadMixContext(torch.autograd.Function):
    # 4.7: vectorized over all H heads per chunk (eliminates 8x16 Python loops/layer) + optional prob caching in Stage 1
    # (saves backward recomputation of q@k and softmax when only 1 layer is live).
    @staticmethod
    def forward(ctx, w, q, k, x, scaling, rows_b, rows_t, cache_probs=False):
        B, H, T = w.shape
        Hkv = k.size(1)
        n_rep = H // Hkv
        out = torch.zeros(rows_t.numel(), x.size(-1), dtype=torch.float32, device=x.device)
        wd = w.detach()
        bt = torch.stack([rows_b, rows_t]).cpu()
        key = bt[0] * T + bt[1]
        if key.numel() > 1 and not bool((key[1:] > key[:-1]).all()):
            raise ValueError('HeadMixContext: rows must be in row-major order without repeats')
        plan = []
        for b in range(B):
            idx = (bt[0] == b).nonzero().flatten()
            if idx.numel() == 0:
                continue
            s, e = int(idx[0]), int(idx[-1]) + 1
            for c0 in range(s, e, ctx_chunk):
                c1 = min(c0 + ctx_chunk, e)
                plan.append((b, c0, c1, int(bt[1, c1 - 1]) + 1))
        save_p = bool(cache_probs and ctx.needs_input_grad[0])
        probs_list = [] if save_p else None
        with torch.no_grad():
            for b, c0, c1, t_end in plan:
                ts = rows_t[c0:c1]
                c = ts.numel()
                causal = torch.arange(t_end, device=q.device)[None, :] <= ts[:, None] # (c, t_end)
                qh = q[b].index_select(1, ts).float().view(Hkv, n_rep, c, -1) # (Hkv, n_rep, c, D)
                kh = k[b, :, :t_end].float().unsqueeze(1) # (Hkv, 1, t_end, D)
                s = (torch.matmul(qh, kh.transpose(-1, -2)) * scaling).reshape(H, c, t_end)
                s = s.masked_fill(~causal[None], float('-inf'))
                probs = torch.softmax(s, dim=-1) # (H, c, t_end)
                wb = wd[b].index_select(1, ts) # (H, c)
                a_mix = (probs * wb[:, :, None]).sum(dim=0) # (c, t_end)
                out[c0:c1] = a_mix @ x[b, :t_end]
                if save_p:
                    probs_list.append(probs)
        if save_p:
            ctx.save_for_backward(x, rows_t, *probs_list)
            ctx.dims = (B, H, T, Hkv, n_rep, scaling, plan, True)
        else:
            ctx.save_for_backward(q, k, x, rows_t)
            ctx.dims = (B, H, T, Hkv, n_rep, scaling, plan, False)
        return out

    @staticmethod
    def backward(ctx, gout):
        B, H, T, Hkv, n_rep, scaling, plan, has_p = ctx.dims
        if has_p:
            x, rows_t = ctx.saved_tensors[0], ctx.saved_tensors[1]
            probs_list = ctx.saved_tensors[2:]
        else:
            q, k, x, rows_t = ctx.saved_tensors
            probs_list = None
        gw = torch.zeros(B, H, T, dtype=torch.float32, device=x.device)
        with torch.no_grad():
            for pi, (b, c0, c1, t_end) in enumerate(plan):
                ts = rows_t[c0:c1]
                gx = gout[c0:c1].float() @ x[b, :t_end].t() # (c, t_end)
                if has_p:
                    probs = probs_list[pi]
                else:
                    c = ts.numel()
                    causal = torch.arange(t_end, device=q.device)[None, :] <= ts[:, None]
                    qh = q[b].index_select(1, ts).float().view(Hkv, n_rep, c, -1)
                    kh = k[b, :, :t_end].float().unsqueeze(1)
                    s = (torch.matmul(qh, kh.transpose(-1, -2)) * scaling).reshape(H, c, t_end)
                    probs = torch.softmax(s.masked_fill(~causal[None], float('-inf')), dim=-1)
                gw[b, :, ts] = (probs * gx[None]).sum(dim=-1)
        return gw, None, None, None, None, None, None, None

class DeltaHeadMixContext(torch.autograd.Function):
    # 4.7: vectorized over all Hv=32 heads per chunk (eliminates ~120k-180k Python loop launches/step)
    # + optional prob caching in Stage 1 (only ~184 MB for the 1 live layer; eliminates backward recomputation).
    @staticmethod
    def forward(ctx, w, q, k, g, x, rows_b, rows_t, cache_probs=False):
        B, Hv, T = w.shape
        Hk = q.size(1)
        n_rep = Hv // Hk
        logit_scale = math.sqrt(q.size(-1))
        cum_g = g.double().cumsum(dim=-1) # (B,Hv,T) float64 avoids cancellation in cum_g[t] - cum_g[s]
        out = torch.zeros(rows_t.numel(), x.size(-1), dtype=torch.float32, device=x.device)
        wd = w.detach()
        bt = torch.stack([rows_b, rows_t]).cpu()
        key = bt[0] * T + bt[1]
        if key.numel() > 1 and not bool((key[1:] > key[:-1]).all()):
            raise ValueError('DeltaHeadMixContext: rows must be in row-major order without repeats')
        plan = []
        for b in range(B):
            idx = (bt[0] == b).nonzero().flatten()
            if idx.numel() == 0:
                continue
            s, e = int(idx[0]), int(idx[-1]) + 1
            for c0 in range(s, e, ctx_chunk):
                c1 = min(c0 + ctx_chunk, e)
                plan.append((b, c0, c1, int(bt[1, c1 - 1]) + 1))
        save_p = bool(cache_probs and ctx.needs_input_grad[0])
        probs_list = [] if save_p else None
        with torch.no_grad():
            for b, c0, c1, t_end in plan:
                ts = rows_t[c0:c1]
                c = ts.numel()
                causal = torch.arange(t_end, device=q.device)[None, :] <= ts[:, None] # (c, t_end)
                qh = q[b].index_select(1, ts).float() # (Hk, c, D_k)
                kh = k[b, :, :t_end].float() # (Hk, t_end, D_k)
                base_s = torch.bmm(qh, kh.transpose(1, 2)) * logit_scale # (Hk, c, t_end)
                cg = cum_g[b] # (Hv, T)
                decay = (cg.index_select(1, ts)[:, :, None] - cg[:, None, :t_end]).float() # (Hv, c, t_end)
                s = (base_s.unsqueeze(1).expand(Hk, n_rep, c, t_end).reshape(Hv, c, t_end) + decay)
                s = s.masked_fill(~causal[None], float('-inf'))
                probs = torch.softmax(s, dim=-1) # (Hv, c, t_end)
                wb = wd[b].index_select(1, ts) # (Hv, c)
                a_mix = (probs * wb[:, :, None]).sum(dim=0) # (c, t_end)
                out[c0:c1] = a_mix @ x[b, :t_end]
                if save_p:
                    probs_list.append(probs)
        if save_p:
            ctx.save_for_backward(x, rows_t, *probs_list)
            ctx.dims = (B, Hv, Hk, T, n_rep, logit_scale, plan, True)
        else:
            ctx.save_for_backward(q, k, cum_g, x, rows_t)
            ctx.dims = (B, Hv, Hk, T, n_rep, logit_scale, plan, False)
        return out

    @staticmethod
    def backward(ctx, gout):
        B, Hv, Hk, T, n_rep, logit_scale, plan, has_p = ctx.dims
        if has_p:
            x, rows_t = ctx.saved_tensors[0], ctx.saved_tensors[1]
            probs_list = ctx.saved_tensors[2:]
        else:
            q, k, cum_g, x, rows_t = ctx.saved_tensors
            probs_list = None
        gw = torch.zeros(B, Hv, T, dtype=torch.float32, device=x.device)
        with torch.no_grad():
            for pi, (b, c0, c1, t_end) in enumerate(plan):
                ts = rows_t[c0:c1]
                gx = gout[c0:c1].float() @ x[b, :t_end].t() # (c, t_end)
                if has_p:
                    probs = probs_list[pi]
                else:
                    c = ts.numel()
                    causal = torch.arange(t_end, device=q.device)[None, :] <= ts[:, None]
                    qh = q[b].index_select(1, ts).float()
                    kh = k[b, :, :t_end].float()
                    base_s = torch.bmm(qh, kh.transpose(1, 2)) * logit_scale
                    cg = cum_g[b]
                    decay = (cg.index_select(1, ts)[:, :, None] - cg[:, None, :t_end]).float()
                    s = (base_s.unsqueeze(1).expand(Hk, n_rep, c, t_end).reshape(Hv, c, t_end) + decay)
                    probs = torch.softmax(s.masked_fill(~causal[None], float('-inf')), dim=-1)
                gw[b, :, ts] = (probs * gx[None]).sum(dim=-1)
        return gw, None, None, None, None, None, None, None

class Tap:
    # what the grafted layer's DEXAT produced for this forward pass: act (B,1,T) the combined head's flags (hard forward
    # value, surrogate gradient), tok_act (B,T) = the same without the head dimension, flagged (B,T) = it fired, and
    # q / k (plus log-decay g for DeltaNet layers) to build the potentiation context of any input
    def __init__(self, q, k, act, scaling, g=None):
        self.q, self.k, self.act, self.scaling, self.g = q, k, act, scaling, g
        self.tok_act = act.squeeze(1)
        self.flagged = self.tok_act.detach() > 0

    def row(self, i):
        # per-sequence gates: the Tap of sequence i alone (act keeps its gradient to the DEXAT parameters)
        return Tap(self.q[i:i + 1], self.k[i:i + 1], self.act[i:i + 1], self.scaling,
                   g=None if self.g is None else self.g[i:i + 1])

    def context(self, input, rows_b, rows_t, cache_probs=False):
        # the mean of all heads' attention (full softmax or DeltaNet decay-weighted softmax) applied to input, for the
        # flagged tokens (rows_b, rows_t) only -> (n_flagged, I). act / its detached value is 1 in the forward pass and
        # carries the gradient to the DEXAT parameters
        if self.g is not None:
            B, Hv, T = self.g.shape
            denom = torch.where(self.flagged, self.tok_act.detach(), torch.ones_like(self.tok_act)) # (B,T)
            w = (self.act / (Hv * denom[:, None, :])).expand(B, Hv, T)
            return DeltaHeadMixContext.apply(w, self.q, self.k, self.g, input.detach().float(), rows_b, rows_t, cache_probs)
        B, H, T, _ = self.q.shape
        denom = torch.where(self.flagged, self.tok_act.detach(), torch.ones_like(self.tok_act)) # (B,T)
        w = (self.act / (H * denom[:, None, :])).expand(B, H, T)
        return HeadMixContext.apply(w, self.q, self.k, input.detach().float(), self.scaling, rows_b, rows_t, cache_probs)

class DexatFlags(nn.Module):
    """ the flagging DEXAT of the grafted layer: one set of parameters, run on one combined head (each token's
    attention score averaged over all heads: q.k*scaling for full attention, beta*(q.k)*scaling for Gated DeltaNet) """

    def __init__(self):
        super().__init__()
        self.bias1 = nn.Parameter(torch.full((1,), dexat_bias_init))
        self.bias2 = nn.Parameter(torch.full((1,), dexat_bias_init))
        self.interval1 = nn.Parameter(torch.full((1,), inv_softplus(dexat_short_tau)))
        self.interval2 = nn.Parameter(torch.full((1,), inv_softplus(dexat_long_tau)))
        self.deviation = nn.Parameter(torch.full((1,), dexat_dev_init))
        self.register_buffer('baseThreshold', torch.zeros(1))
        self.register_buffer('base_set', torch.tensor(False))
        # 9B3.8 KV-cached generation: None (every forward is a whole sequence from position 0), or a dict carrying the
        # scan across forwards of one sequence (the last position's score 'sa' and the scan's theta1 / theta2 / count), so
        # a forward over only the new token(s) flags them exactly as a rerun of the whole sequence would. A plain
        # attribute, not a buffer (the state_dict layout is unchanged); set by stream_dexat()
        self.stream = None

    def forward(self, q, k, scaling, beta=None, g=None):
        # full attention: q (B,H,T,D), k (B,Hkv,T,D), beta=None, g=None
        # Gated DeltaNet: q (B,Hk,T,Dk), k (B,Hk,T,Dk) L2-normalized, beta (B,Hv,T), g (B,Hv,T) -> Tap
        B, H, T, D = q.shape
        st = self.stream
        with torch.no_grad():
            if beta is not None:
                # 9B4.0: DeltaNet diagonal self-attention weight scaled to match full-attention RMSNorm'd q.k/sqrt(D):
                # L2-normalized q, k have ||q||=||k||=1 (sqrt(D) smaller per vector than RMSNorm), so sqrt(D)*(q.k) has
                # unit variance, and 2*sqrt(D) offsets beta ~ 0.5 so diffs sit on the O(1) scale of DEXAT bias1/bias2
                Hv = beta.size(1)
                qk_diag = (q.float() * k.float()).sum(dim=-1) * (2.0 * math.sqrt(D)) # (B,Hk,T)
                sa = (beta.float().reshape(B, H, Hv // H, T) * qk_diag[:, :, None]).reshape(B, Hv, T)
                sa = sa.mean(dim=1, keepdim=True) # (B,1,T)
            else:
                # query head h reads kv head h // n_rep; broadcast instead of repeat_interleave (no (B,H,T,D) copy of k)
                Hkv = k.size(1)
                sa = (q.float().reshape(B, Hkv, H // Hkv, T, D) * k.float()[:, :, None]).sum(dim=-1).reshape(B, H, T) * scaling
                sa = sa.mean(dim=1, keepdim=True) # (B,1,T) the combined head
            prev = st.get('sa') if st is not None else None
            if prev is not None and prev.shape != (B, 1, 1):
                raise RuntimeError(f'DEXAT stream state is for {tuple(prev.shape[:2])} (B,1), this forward has {(B, 1)}')
            # (B,1,T) |sa[t] - sa[t-1]| (0 at position 0; continued stream diffs against previous call's last score),
            # so diffs < threshold fires on strict stability in attention rather than only negative drops
            diffs = torch.diff(sa, dim=-1, prepend=sa[..., :1] if prev is None else prev).abs()
            if st is not None:
                st['sa'] = sa[..., -1:].clone()
            # featurev8: reading base_set waits on the GPU, so once it has been seen True that is remembered here
            seen = self.__dict__.get('_base_set_seen')
            if T > 1 and not (seen is not None and seen[0] is self.base_set and seen[1] == self.base_set._version):
                if not self.base_set:
                    # interpolation='lower': an actual score change, never an average of two, so 0.5 is exactly .median()
                    self.baseThreshold.copy_(torch.quantile(diffs[:, :, 1:].reshape(1, -1),
                                                            dexat_base_quantile, dim=1, interpolation='lower'))
                    self.base_set.fill_(True)
                self.__dict__['_base_set_seen'] = (self.base_set, self.base_set._version)
        b1 = self.bias1 if dexat_bias is None else torch.full_like(self.bias1, float(dexat_bias))
        b2 = self.bias2 if dexat_bias is None else torch.full_like(self.bias2, float(dexat_bias))
        i1 = (self.interval1 if dexat_short_tau_override is None
              else torch.full_like(self.interval1, inv_softplus(max(float(dexat_short_tau_override), 1e-3))))
        dv = self.deviation if dexat_dev is None else torch.full_like(self.deviation, float(dexat_dev))
        act = dexat_scan(diffs, self.baseThreshold, b1, b2,
                         time_constant(i1), time_constant(self.interval2), dv, state=st)
        return Tap(q, k, act, scaling, g=g)

# ---------------- the gated layer (gpt_featurev11.py GatedLinear, input from a Tap) ----------------

class GatedLinear(nn.Module):
    """ linear layer whose neurons only process the inputs their gate values accept """

    def __init__(self, in_features, out_features, bias=True, zero_init=False, general=None, donor=None,
                 pot_cand_range=None, pot_per_step_n=None):
        # 9B2: general (out,) bool and donor (out,) long may be given (GatedBranch gives linear1 one flag and one donor
        # unit per SwiGLU hidden unit); None: drawn here as before
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.pot_per_step = pot_per_step if pot_per_step_n is None else int(pot_per_step_n)
        if pot_cand_range is None:
            lo, hi = pot_cand_low, pot_cand_high
        elif isinstance(pot_cand_range, int):
            lo = hi = pot_cand_range
        else:
            lo, hi = int(pot_cand_range[0]), int(pot_cand_range[1])
        lo = max(1, min(lo, in_features))
        hi = max(lo, min(hi, in_features))
        self.pot_cand_range = (lo, hi)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter('bias', None)
        if general is None:
            general = torch.zeros(out_features, dtype=torch.bool)
            general[torch.randperm(out_features)[:int(general_frac * out_features)]] = True
        self.register_buffer('general', general.clone())
        if donor is None:
            # 9B: salted with in_features too; at branch_inter 2048 both layers have 4096 outputs, and with the seed
            # 1337 + out_features alone they would pick the same donor positions in their general lists (v1 had this too)
            gen = torch.Generator().manual_seed(1337 + out_features + 7919 * in_features)
            general_idx = general.nonzero().squeeze(1)
            donor = general_idx[torch.randint(0, general_idx.numel(), (out_features,), generator=gen)]
            donor = torch.where(general, torch.arange(out_features), donor)
        if bool((general[donor] == False).any()) or bool((donor[general] != general.nonzero().squeeze(1)).any()):
            raise ValueError('every donor must be a general neuron, and every general neuron its own donor')
        self.register_buffer('donor', donor.clone())
        self.n_gated = int((~self.general).sum())
        # per-neuron candidate feature count (fixed int when lo == hi, or random in [lo, hi] like depot_low..depot_high)
        cand_len_dt = torch.int16 if in_features <= 32767 else torch.int32
        if lo == hi:
            cand_len = torch.full((self.n_gated,), lo, dtype=cand_len_dt)
        else:
            cand_len = torch.randint(lo, hi + 1, (self.n_gated,), dtype=cand_len_dt)
        self.register_buffer('pot_cand_len', cand_len)
        # 9B4.1: bit-packed donor_init on gated rows only: (Gg, ceil(I/8)) uint8 (6 MiB vs 96 MiB in 9B4.0)
        self.register_buffer('donor_init', torch.zeros(self.n_gated, (in_features + 7) // 8, dtype=torch.uint8))
        self.pending = [] # multipot: list of (copy_mask (Gg,), cols (Gg,)) pairs
        self._pending_batched = [] # 4.7: list of (copy_mask (M,Gg) bool/int8, cols (M,Gg) int32/int16) pairs
        self.dep_s_bias = nn.Parameter(torch.full((out_features,), dexat_bias_init))
        self.dep_l_bias = nn.Parameter(torch.full((out_features,), dexat_bias_init))
        self.dep_s_int = nn.Parameter(torch.full((out_features,), inv_softplus(dexat_short_tau)))
        self.dep_l_int = nn.Parameter(torch.full((out_features,), inv_softplus(dexat_long_tau)))
        self.dep_dev = nn.Parameter(torch.full((out_features,), dexat_dev_init))
        # 9B3.6: the gated rows' output gain, exp(log_gain) (general rows: exactly 1.0, see gated_scale); a buffer when not
        # learnable, so the state_dict layout is the same either way
        g0 = math.sqrt(in_features / gated_open_slots) if gated_gain == 'auto' else float(gated_gain)
        if not g0 > 0:
            raise ValueError(f'gated_gain must be positive, got {g0!r}')
        log_gain = torch.full((out_features,), math.log(g0))
        if gated_gain_learnable:
            self.log_gain = nn.Parameter(log_gain)
        else:
            self.register_buffer('log_gain', log_gain)
        self.last_open_cnt = None # 9B3.7-sparse: (N,G) int16 first-open slots per (token, row) of the last forward
        self._decode_select = None # 9B3.8 decode path: set by GatedBranch.forward for one call (select(g, cnt2) -> active)
        self.last_retain_tok = None # 9B4.1: (B,T,Gg) bool, where the last training forward applied term2 on gated rows
        self.last_decode_active = None # (N,inter) bool, the active units the decode path selected in the last call
        self.collect_open = False # 9B3.6: eval diagnostic, set by GatedBranch: accumulate first-open slot counts
        self.open_stats = None # (2,) float64: first-open slots summed over (token, gated neuron) pairs, number of pairs
        # v11's _init_weights: normal(0, 0.02) weights, zero bias; zero_init: all 0 (the branch's output layer)
        with torch.no_grad():
            if zero_init:
                self.weight.zero_()
            else:
                self.weight.normal_(0.0, 0.02)
            if self.bias is not None:
                self.bias.zero_()

    @torch.no_grad()
    def init_gates(self, input):
        # 9B4.1: gated-only: initializes (Gg, K) fp32 gate_vals, (Gg,) int16 gate_fill, (Gg, K) int16 gate_feat
        B, T, _ = input.shape
        dev = input.device
        Gg = self.n_gated
        fill_dt = torch.int16 if gate_slots <= 32767 else torch.int32
        feat_dt = torch.int16 if self.in_features <= 32767 else torch.int32
        if Gg == 0:
            return (input.new_zeros(0, gate_slots), torch.zeros(0, dtype=fill_dt, device=dev),
                    torch.zeros(0, gate_slots, dtype=feat_dt, device=dev))
        b = torch.randint(0, B, (Gg,), device=dev)
        t = torch.randint(0, T, (Gg,), device=dev)
        idx = torch.randint(0, self.in_features, (Gg,), device=dev)
        init_redraws = 100
        for _ in range(init_redraws):
            zero = input[b, t, idx] == 0
            if not bool(zero.any()):
                break
            b = torch.where(zero, torch.randint(0, B, (Gg,), device=dev), b)
            t = torch.where(zero, torch.randint(0, T, (Gg,), device=dev), t)
            idx = torch.where(zero, torch.randint(0, self.in_features, (Gg,), device=dev), idx)
        gate_vals = input.new_zeros(Gg, gate_slots)
        gate_vals[:, 0] = input[b, t, idx]
        gate_fill = torch.ones(Gg, dtype=fill_dt, device=dev)
        gate_feat = torch.zeros(Gg, gate_slots, dtype=feat_dt, device=dev)
        gate_feat[:, 0] = idx.to(feat_dt)
        return gate_vals, gate_fill, gate_feat

    @torch.no_grad()
    def _extract_per_seq_nmda(self, B, act_b, hard_0, pot_dist_0, nearest_0, in_a):
        # 9B4.1 / 9B4.2: extract per-stream top-pot_per_step NMDA births (B, Gg, P) from batched flagged tokens (Na, Gg).
        # act_b is non-decreasing (from flagged.nonzero on (B,T)), so one tiny bincount sync yields zero-copy contiguous
        # slices per sequence instead of B separate .nonzero() GPU->CPU syncs and fancy-index copies
        Gg = hard_0.size(1)
        dev = hard_0.device
        P = self.pot_per_step
        pot_k = torch.zeros(B, Gg, P, dtype=torch.bool, device=dev)
        sig_val_k = torch.zeros(B, Gg, P, dtype=in_a.dtype, device=dev)
        sig_idx_k = torch.zeros(B, Gg, P, dtype=torch.long, device=dev)
        if P == 0 or Gg == 0 or hard_0.size(0) == 0:
            return pot_k, sig_val_k, sig_idx_k
        o = torch.arange(Gg, device=dev)
        if B == 1:
            slices = [(0, 0, hard_0.size(0))]
        else:
            counts = torch.bincount(act_b, minlength=B).tolist()
            slices, off = [], 0
            for b, c in enumerate(counts):
                if c > 0:
                    slices.append((b, off, off + c))
                off += c
        dist_all = pot_dist_0.masked_fill(~hard_0, float('inf'))
        for b, s, e in slices:
            hb, db, nb, ib = hard_0[s:e], dist_all[s:e], nearest_0[s:e], in_a[s:e]
            k = min(P, e - s)
            if k == 1:
                order = db.argmin(dim=0, keepdim=True)
            else:
                order = db.sort(dim=0, stable=True).indices[:k]
            cand_k = hb[order, o] # (k,Gg)
            idx_k = nb[order, o] # (k,Gg)
            val_k = ib[order, idx_k] * cand_k # (k,Gg)
            pot_k[b, :, :k] = cand_k.t()
            sig_idx_k[b, :, :k] = idx_k.t()
            sig_val_k[b, :, :k] = val_k.t()
        return pot_k, sig_val_k, sig_idx_k

    @torch.no_grad()
    def update_gates(self, pot_tok, pot_dist, nearest, accepts_next, next_input, gate_vals, gate_fill, gate_feat, can_pot,
                     defer_pending=False):
        # 9B4.1/4.5/4.6: gated-only gate update on (1, Na, Gg); adds up to pot_per_step new gate values per gated neuron.
        # 4.5: clones gate_vals/gate_feat once and writes in-place at slot=gate_fill (eliminates 2x K-wide shift +
        # F.one_hot int64 allocations per iteration — huge win at pot_per_step=64).
        # 4.6: when defer_pending=True (checkpointed forward Pass 1), returns copies instead of mutating self.pending.
        _, Na, Gg = pot_tok.shape
        pps = self.pot_per_step
        if Gg == 0 or Na == 0 or pps == 0:
            if defer_pending:
                return gate_vals, gate_fill, gate_feat, []
            return gate_vals, gate_fill, gate_feat
        dev = next_input.device
        o = torch.arange(Gg, device=dev)
        dist_f = pot_dist.masked_fill(~pot_tok, float('inf')).view(Na, Gg)
        k = min(pps, Na)
        if k == 1:
            order = dist_f.argmin(dim=0, keepdim=True)
        else:
            order = dist_f.sort(dim=0, stable=True).indices[:k]
        pot_f = pot_tok.view(Na, Gg)
        near_f = nearest.view(Na, Gg)
        acc_f = accepts_next.view(Na, Gg)
        next_f = next_input.reshape(Na, -1)
        gate_vals = gate_vals.clone()
        gate_feat = gate_feat.clone()
        fill_dt = gate_fill.dtype
        fill_l = gate_fill.long().clone()
        added_this_step = []
        copies = []
        for r in range(k):
            tok = order[r]
            cand = pot_f[tok, o]
            near_r = near_f[tok, o]
            new_vals = next_f[tok, near_r]
            accepts = acc_f[tok, o]
            for v, f, m in added_this_step:
                accepts = accepts | (m & (f == near_r) & aligned((new_vals - v).abs()))
            room = (can_pot & (fill_l < gate_slots)) if r == 0 else (fill_l < gate_slots)
            added = cand & ~accepts & room & (new_vals != 0)
            slot_idx = fill_l.clamp(max=gate_slots - 1)
            cur_f = gate_feat[o, slot_idx]
            cur_v = gate_vals[o, slot_idx]
            gate_feat[o, slot_idx] = torch.where(added, near_r.to(gate_feat.dtype), cur_f)
            gate_vals[o, slot_idx] = torch.where(added, new_vals.to(gate_vals.dtype), cur_v)
            fill_l = fill_l + added.to(torch.long)
            added_this_step.append((new_vals, near_r, added))
            copies.append((added & ~get_donor_init(self.donor_init, o, near_r), near_r))
        if defer_pending:
            return gate_vals, fill_l.to(fill_dt), gate_feat, copies
        self.pending.extend(copies)
        return gate_vals, fill_l.to(fill_dt), gate_feat

    @torch.no_grad()
    def _update_gates_and_nmda_batched(self, pot_tok, pot_dist, nearest, accepts_next, in_a, next_a, seq_off,
                                       gates_S, fill_S, feat_S, defer_pending=False):
        # 4.7 (exact): single top-k sort per stream (reused by both gate update & NMDA extraction) + 1-launch
        # Triton _update_gates_batched_kernel (replaces 930k eager launches/step).
        # pot_tok/pot_dist/nearest/accepts_next: (N_tot, Gg), in_a/next_a: (N_tot, I), gates_S/feat_S: (S,Gg,K), fill_S: (S,Gg)
        S, Gg, K = gates_S.shape
        dev = gates_S.device
        P = self.pot_per_step
        pot_k = torch.zeros(S, Gg, P, dtype=torch.bool, device=dev)
        sig_val_k = torch.zeros(S, Gg, P, dtype=in_a.dtype, device=dev)
        sig_idx_k = torch.zeros(S, Gg, P, dtype=torch.long, device=dev)
        if P == 0 or Gg == 0 or K == 0 or pot_tok.size(0) == 0:
            changed = torch.zeros(S, Gg, dtype=torch.bool, device=dev)
            return gates_S, fill_S, feat_S, changed, None, pot_k, sig_val_k, sig_idx_k
        o = torch.arange(Gg, device=dev)
        dist_all = pot_dist.masked_fill(~pot_tok, float('inf'))
        cand_sp = torch.zeros(S, P, Gg, dtype=torch.bool, device=dev)
        near_sp = torch.zeros(S, P, Gg, dtype=torch.int32, device=dev)
        nv_sp = torch.zeros(S, P, Gg, dtype=torch.float32, device=dev)
        acc_sp = torch.zeros(S, P, Gg, dtype=torch.bool, device=dev)
        max_k = 0
        for s_i in range(S):
            s0, s1 = seq_off[s_i], seq_off[s_i + 1]
            if s0 == s1:
                continue
            k = min(P, s1 - s0)
            if k > max_k:
                max_k = k
            db = dist_all[s0:s1]
            if k == 1:
                order = db.argmin(dim=0, keepdim=True)
            else:
                order = db.sort(dim=0, stable=True).indices[:k]
            hb = pot_tok[s0:s1]
            nb = nearest[s0:s1]
            ab = accepts_next[s0:s1]
            ib = in_a[s0:s1]
            nxb = next_a[s0:s1]
            ck = hb[order, o] # (k, Gg)
            nk = nb[order, o] # (k, Gg)
            cand_sp[s_i, :k] = ck
            near_sp[s_i, :k] = nk.to(torch.int32)
            nv_sp[s_i, :k] = nxb[order, nk].float()
            acc_sp[s_i, :k] = ab[order, o]
            pot_k[s_i, :, :k] = ck.t()
            sig_idx_k[s_i, :, :k] = nk.t()
            sig_val_k[s_i, :, :k] = (ib[order, nk] * ck).t()
        if max_k == 0:
            changed = torch.zeros(S, Gg, dtype=torch.bool, device=dev)
            return gates_S, fill_S, feat_S, changed, None, pot_k, sig_val_k, sig_idx_k
        cand_sp = cand_sp[:, :max_k].contiguous()
        near_sp = near_sp[:, :max_k].contiguous()
        nv_sp = nv_sp[:, :max_k].contiguous()
        acc_sp = acc_sp[:, :max_k].contiguous()
        gates_out = gates_S.clone().contiguous()
        feat_out = feat_S.clone().contiguous()
        fill_out = torch.empty_like(fill_S, memory_format=torch.contiguous_format)
        copy_mask = torch.empty(S, max_k, Gg, dtype=torch.int8, device=dev)
        changed_i8 = torch.empty(S, Gg, dtype=torch.int8, device=dev)
        if gates_out.is_cuda and triton is not None and gates_out.dtype == torch.float32:
            BG = 128
            _update_gates_batched_kernel[(S, triton.cdiv(Gg, BG))](
                cand_sp.to(torch.int8).contiguous(), near_sp, nv_sp, acc_sp.to(torch.int8).contiguous(),
                gates_out, feat_out, fill_S.contiguous(), fill_out, copy_mask, changed_i8,
                S, Gg, max_k, K, gate_eps, BG=BG, num_warps=4, enable_fp_fusion=False)
            changed = changed_i8.view(torch.bool)
            pend_pair = (copy_mask.reshape(S * max_k, Gg).contiguous(), near_sp.reshape(S * max_k, Gg).contiguous())
        else:
            # Exact PyTorch fallback for CPU / non-Triton
            fill_l = fill_S.long().clone()
            old_fill_l = fill_S.long()
            cm_list = []
            for s_i in range(S):
                added_prev = []
                fl = fill_l[s_i]
                for r in range(max_k):
                    cand = cand_sp[s_i, r]
                    nr = near_sp[s_i, r].long()
                    nv = nv_sp[s_i, r]
                    acc = acc_sp[s_i, r]
                    for v_p, f_p, m_p in added_prev:
                        acc = acc | (m_p & (f_p == nr) & aligned((nv - v_p).abs()))
                    added = cand & ~acc & (fl < K) & (nv != 0)
                    slot_idx = fl.clamp(max=K - 1)
                    feat_out[s_i, o, slot_idx] = torch.where(added, nr.to(feat_out.dtype), feat_out[s_i, o, slot_idx])
                    gates_out[s_i, o, slot_idx] = torch.where(added, nv.to(gates_out.dtype), gates_out[s_i, o, slot_idx])
                    fl = fl + added.to(torch.long)
                    added_prev.append((nv, nr, added))
                    cm_list.append(added)
                fill_l[s_i] = fl
            fill_out.copy_(fill_l.to(fill_S.dtype))
            changed = (fill_l != old_fill_l)
            pend_pair = (torch.stack(cm_list, dim=0).to(torch.int8).contiguous(), near_sp.reshape(S * max_k, Gg).contiguous())
        if not defer_pending:
            self._pending_batched.append(pend_pair)
            pend_pair = None
        return gates_out, fill_out, feat_out, changed, pend_pair, pot_k, sig_val_k, sig_idx_k

    @torch.no_grad()
    def apply_donor_weights(self):
        # v4 / 9B4.1 / 4.5 / 4.7 / prod-online: gated-only donor copy + bitwise-OR update on bit-packed donor_init
        if not self.pending and not self._pending_batched:
            return
        gat_idx = _row_split(self.general)[1]
        donor_g = self.donor[gat_idx]
        Gg = self.n_gated
        is_split = isinstance(self.weight, SplitOnlineWeight)
        if self._pending_batched and Gg > 0:
            if len(self._pending_batched) == 1:
                cm_all, cc_all = self._pending_batched[0]
            else:
                cm_all = torch.cat([c for c, _ in self._pending_batched], dim=0)
                cc_all = torch.cat([f for _, f in self._pending_batched], dim=0)
            self._pending_batched = []
            M_pend = cm_all.size(0)
            if M_pend > 0:
                if (not is_split and self.weight.is_cuda and triton is not None and self.weight.is_contiguous()
                        and self.donor_init.is_contiguous() and not isinstance(self.weight, CompactGatedWeight)):
                    BG = 64
                    _apply_donor_weights_kernel[(triton.cdiv(Gg, BG),)](
                        self.weight.detach(), self.donor_init, gat_idx.contiguous(), donor_g.contiguous(),
                        cm_all.to(torch.int8).contiguous(), cc_all.to(torch.int32).contiguous(),
                        M_pend, Gg, self.in_features, self.donor_init.size(1), BG=BG, num_warps=2)
                    self.__dict__.pop('_fused_cache', None)
                else:
                    o_loc = torch.arange(Gg, device=self.weight.device)
                    for m in range(M_pend):
                        cm = cm_all[m].bool()
                        cols_l = cc_all[m].long()
                        do_c = cm & ~get_donor_init(self.donor_init, o_loc, cols_l)
                        if bool(do_c.any()):
                            if is_split:
                                w_don = self.weight.wgen[self.weight.donor_gen_loc, cols_l].to(self.weight_gat.dtype)
                                self.weight_gat[o_loc, cols_l] = torch.where(do_c, w_don, self.weight_gat[o_loc, cols_l])
                            else:
                                self.weight[gat_idx, cols_l] = torch.where(do_c, self.weight[donor_g, cols_l], self.weight[gat_idx, cols_l])
                            set_donor_init_(self.donor_init, o_loc, cols_l, do_c)
        if not self.pending:
            return
        o_loc = torch.arange(Gg, device=self.weight.device)
        if len(self.pending) == 1:
            copy, cols = self.pending[0]
            cols_l = cols.long()
            if is_split:
                w_don = self.weight.wgen[self.weight.donor_gen_loc, cols_l].to(self.weight_gat.dtype)
                self.weight_gat[o_loc, cols_l] = torch.where(copy, w_don, self.weight_gat[o_loc, cols_l])
            else:
                self.weight[gat_idx, cols_l] = torch.where(copy, self.weight[donor_g, cols_l], self.weight[gat_idx, cols_l])
            set_donor_init_(self.donor_init, o_loc, cols_l, copy)
        else:
            all_copy = torch.stack([c for c, _ in self.pending], dim=0)
            all_cols = torch.stack([f for _, f in self.pending], dim=0)
            m_idx, g_idx = all_copy.nonzero(as_tuple=True)
            if g_idx.numel() > 0:
                f_idx = all_cols[m_idx, g_idx].long()
                if is_split:
                    self.weight_gat[g_idx, f_idx] = self.weight.wgen[self.weight.donor_gen_loc[g_idx], f_idx].to(self.weight_gat.dtype)
                else:
                    self.weight[gat_idx[g_idx], f_idx] = self.weight[donor_g[g_idx], f_idx]
                for m in m_idx.unique().tolist():
                    set_donor_init_(self.donor_init, o_loc, all_cols[m], all_copy[m])
        self.pending = []

    @torch.no_grad()
    def birth_weight(self, g_loc, f):
        # 9B4.1 / prod-online: starting term weight of newly retained NMDA values
        if isinstance(self.weight, CompactGatedWeight):
            return self.weight.birth_weight(g_loc, f, self.donor)
        if isinstance(self.weight, SplitOnlineWeight):
            return self.weight.birth_weight(g_loc, f, self.donor_init)
        gat_idx = _row_split(self.general)[1]
        g_full = gat_idx[g_loc]
        f_l = f.long()
        src = torch.where(~get_donor_init(self.donor_init, g_loc, f_l), self.donor[g_full], g_full)
        return self.weight[src, f_l].float()

    def dexat_params(self):
        sb = self.dep_s_bias if dexat_bias is None else torch.full_like(self.dep_s_bias, float(dexat_bias))
        lb = self.dep_l_bias if dexat_bias is None else torch.full_like(self.dep_l_bias, float(dexat_bias))
        si = (self.dep_s_int if dexat_short_tau_override is None
              else torch.full_like(self.dep_s_int, inv_softplus(max(float(dexat_short_tau_override), 1e-3))))
        dv = self.dep_dev if dexat_dev is None else torch.full_like(self.dep_dev, float(dexat_dev))
        return sb, lb, si, self.dep_l_int, dv

    def dexat_params_gated(self):
        gat_idx = _row_split(self.general)[1]
        return tuple(p.index_select(0, gat_idx) for p in self.dexat_params())

    def gated_scale(self):
        # 9B3.6: (out,) the output gain of every row: exp(log_gain) on gated rows, exactly 1.0 on general rows
        return torch.where(self.general, torch.ones_like(self.log_gain), self.log_gain.exp())

    @torch.no_grad()
    def _pot_cand_aux(self):
        cl = self.pot_cand_len
        key = (cl.data_ptr(), cl._version, cl.device)
        hit = self.__dict__.get('_pot_cand_aux_cache')
        if hit is not None and hit[0] == key:
            return hit[1], hit[2]
        cl_i32 = cl.to(torch.int32).clamp(1, self.in_features).contiguous()
        eps_g = (pot_eps * self.in_features / cl_i32.float()).contiguous()
        self.__dict__['_pot_cand_aux_cache'] = (key, cl_i32, eps_g)
        return cl_i32, eps_g

    @torch.no_grad()
    def pot_candidates(self):
        # 9B3/9B4.1/4.7: gated rows (Gg,) long and their candidate input features cand (Gg, max(pot_cand_len)) int16.
        # 4.7: caches (donors, inv) permanently (eliminates 32 torch.unique syncs/step), skips recompute while donor
        # general weights are frozen (exact: uniform AdamW decay preserves |w| order), and supports pot_cand_interval.
        if isinstance(self.weight, CompactGatedWeight):
            return self.weight.cand_rows, self.weight.cand
        if isinstance(self.weight, SplitOnlineWeight):
            hit = self.__dict__.get('_pot_cand')
            cl = self.pot_cand_len
            cl_key = (cl.data_ptr(), cl._version)
            wgen = self.weight.wgen
            key = (id(wgen), wgen.data_ptr(), wgen._version, cl_key[0], cl_key[1])
            if hit is not None and hit[0] == key:
                return hit[1], hit[2]
            rows = _row_split(self.general)[1]
            m = min(int(cl.max()), self.in_features) if cl.numel() else 0
            donors_loc, inv = torch.unique(self.weight.donor_gen_loc, return_inverse=True)
            cand_dt = torch.int16 if self.in_features <= 32767 else torch.int64
            top = wgen.index_select(0, donors_loc).float().abs_().topk(m, dim=1).indices.to(cand_dt)
            cand = top.index_select(0, inv)
            self.__dict__['_pot_cand'] = (key, rows, cand)
            return rows, cand
        w = self.weight
        cl = self.pot_cand_len
        cl_key = (cl.data_ptr(), cl._version)
        key = (id(w), w.data_ptr(), w._version, cl_key[0], cl_key[1])
        hit = self.__dict__.get('_pot_cand')
        stale = self.__dict__.get('_pot_cand_stale', False)
        if hit is not None and hit[0] == key and (not stale or self.training):
            return hit[1], hit[2]
        if hit is not None and hit[0][3:] == cl_key and hit[0][0] == id(w) and hit[0][1] == w.data_ptr():
            if self.__dict__.get('_donors_frozen', False) and not stale:
                self.__dict__['_pot_cand'] = (key, hit[1], hit[2])
                return hit[1], hit[2]
            if self.training and pot_cand_interval > 1:
                c_age = self.__dict__.get('_pot_cand_age', 0) + 1
                if c_age < pot_cand_interval:
                    self.__dict__['_pot_cand_age'] = c_age
                    self.__dict__['_pot_cand_stale'] = True
                    self.__dict__['_pot_cand'] = (key, hit[1], hit[2])
                    return hit[1], hit[2]
        rows = _row_split(self.general)[1]
        m_hit = self.__dict__.get('_cand_max')
        if m_hit is not None and m_hit[0] == cl_key:
            m = m_hit[1]
        else:
            m = min(int(cl.max()), self.in_features) if cl.numel() else 0
            self.__dict__['_cand_max'] = (cl_key, m)
        d_key = (self.donor.data_ptr(), self.donor._version, self.general.data_ptr(), self.general._version, w.device)
        d_hit = self.__dict__.get('_pot_donors')
        if d_hit is not None and d_hit[0] == d_key:
            donors, inv = d_hit[1], d_hit[2]
        else:
            donors, inv = torch.unique(self.donor.index_select(0, rows), return_inverse=True)
            self.__dict__['_pot_donors'] = (d_key, donors, inv)
        cand_dt = torch.int16 if self.in_features <= 32767 else torch.int64
        top = w.detach().index_select(0, donors).float().abs_().topk(m, dim=1).indices.to(cand_dt)
        cand = top.index_select(0, inv) # (Gg,m) int16
        self.__dict__['_pot_cand_age'] = 0
        self.__dict__['_pot_cand_stale'] = False
        self.__dict__['_pot_cand'] = (key, rows, cand)
        return rows, cand

    @torch.no_grad()
    def compact_(self, gate_fill, gate_feat, nmda_idx, nmda_age):
        # 9B3.8 / 9B4.1: compact frozen layer's gated rows. gate_fill (Sg,Gg), gate_feat (Sg,Gg,K), nmda_idx/age (S,Gg,Kn)
        if self.training or self.weight.requires_grad:
            raise RuntimeError('compact_ is for frozen layers only (eval mode, no weight gradient)')
        if isinstance(self.weight, CompactGatedWeight):
            return 0
        I = self.in_features
        Gg = self.n_gated
        cand_rows, cand = self.pot_candidates()
        K = gate_feat.size(-1)
        occ = torch.arange(K, device=gate_feat.device) < gate_fill.long()[..., None] # (Sg,Gg,K)
        feats = torch.where(occ, gate_feat.long(), I).permute(1, 0, 2).reshape(Gg, -1) # (Gg,Sg*K)
        nm = torch.where(nmda_age > 0, nmda_idx.long(), I).permute(1, 0, 2).reshape(Gg, -1) # (Gg,S*Kn)
        old = self.weight.numel() * self.weight.element_size() + self.donor_init.numel() * self.donor_init.element_size()
        cw = CompactGatedWeight(self.weight, self.general, cand_rows, cand, [feats, nm],
                                donor_init_packed=self.donor_init, cand_len=self.pot_cand_len)
        del self._parameters['weight']
        del self._buffers['donor_init']
        self.__dict__['weight'] = cw
        self.__dict__['donor_init'] = None
        self.__dict__.pop('_pot_cand', None)
        return old - cw.nbytes()

    @torch.no_grad()
    def enable_frozen_bf16_(self):
        # 9B4.1: cast frozen linear1 dense weights to bfloat16 (tensor-core GEMMs, -192 MiB/layer)
        if self.training or self.weight.requires_grad:
            raise RuntimeError('enable_frozen_bf16_ is for frozen layers only')
        if isinstance(self.weight, CompactGatedWeight):
            return self.weight.enable_bf16_()
        old = self.weight.numel() * self.weight.element_size()
        # precompute pot_candidates in fp32 before casting to bf16 so top-k candidate order is identical
        self.pot_candidates()
        w_bf16 = self.weight.detach().to(torch.bfloat16).contiguous()
        self.weight = nn.Parameter(w_bf16, requires_grad=False)
        # update _pot_cand key to the new weight tensor so it stays cached without recomputing from bf16
        hit = self.__dict__.get('_pot_cand')
        if hit is not None:
            cl = self.pot_cand_len
            self.__dict__['_pot_cand'] = ((id(self.weight), self.weight.data_ptr(), self.weight._version,
                                           cl.data_ptr(), cl._version), hit[1], hit[2])
        return old - self.weight.numel() * self.weight.element_size()

    @torch.no_grad()
    def enable_split_online_(self):
        # prod-online: split weight into frozen bf16 general buffer (weight_gen) + trainable fp32 gated parameter (weight_gat).
        if isinstance(self.weight, SplitOnlineWeight):
            return 0
        if isinstance(self.weight, CompactGatedWeight):
            raise RuntimeError('enable_split_online_ requires dense weights (cannot split CompactGatedWeight)')
        # Precompute fp32 pot_candidates BEFORE casting general rows to bf16 so candidate order matches fp32 exactly
        cand_rows, cand = self.pot_candidates()
        w_full = self.weight.detach()
        old_bytes = w_full.numel() * w_full.element_size()
        gen_idx, gat_idx = _row_split(self.general)
        w_gen = w_full.index_select(0, gen_idx).to(torch.bfloat16).contiguous()
        w_gat = w_full.index_select(0, gat_idx).float().contiguous()
        del self._parameters['weight']
        self.register_buffer('weight_gen', w_gen)
        self.weight_gat = nn.Parameter(w_gat, requires_grad=True)
        sw = SplitOnlineWeight(self)
        self.__dict__['weight'] = sw
        cl = self.pot_cand_len
        self.__dict__['_pot_cand'] = ((id(w_gen), w_gen.data_ptr(), w_gen._version, cl.data_ptr(), cl._version), cand_rows, cand)
        self.__dict__['_donors_frozen'] = True
        if self.bias is not None:
            self.bias = nn.Parameter(self.bias.detach().float().contiguous(), requires_grad=True)
            gen_b = self.general.clone()
            self.bias.register_hook(lambda g, m=gen_b: g.masked_fill(m, 0.0))
        self.__dict__.pop('_fused_cache', None)
        self.__dict__.pop('_event_cache', None)
        return old_bytes - (w_gen.numel() * w_gen.element_size() + w_gat.numel() * w_gat.element_size())

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        if isinstance(self.weight, CompactGatedWeight):
            raise RuntimeError('a compact (frozen) GatedLinear cannot be saved: its gated rows are not stored densely')
        super()._save_to_state_dict(destination, prefix, keep_vars)

    def forward(self, input, tap, gate_vals, gate_fill, nmda_state, dep_state, gate_feat, init=False, nmda_live=False,
                retained=None, dense_pre=None, w_gat_pre=None, ctx_pack=None, pot_match_pre=None,
                ckpt_phase=None, ckpt_pot=None):
        # 9B4.1/4.5/4.6: gated-only (Gg rows) and supports B >= 1 (batched shared_gates=True) as well as B == 1 (shared_gates=False).
        # Optional precomputed inputs for shared_gates=False hoisting: dense_pre (B,T,Gd), w_gat_pre (Gg,I),
        # ctx_pack (False or (act_b, act_t, ctx, in_a, next_a)), pot_match_pre ((slot, nearest) each (1,Na,Gg)).
        # 4.6 checkpoint-safe training: ckpt_phase='stage' defers pending copies and caches (slot, nearest, gain) on
        # self._last_ckpt_pot; ckpt_phase='replay' replays exact autograd math using ckpt_pot without mutating state or stats.
        # Returns: output (B,T,G), gate_vals (Gg,K), gate_fill (Gg,), (sig_val (B,Gg,P), sig_idx (B,Gg,P)),
        #          potentiated (B,Gg,P), used_count (Gg,K) int32, gate_feat (Gg,K)
        global near_stats
        if isinstance(self.weight, CompactGatedWeight) and (self.training or init):
            raise RuntimeError('a compact (frozen) GatedLinear runs in eval mode only, on initialised gates')
        grad_on = torch.is_grad_enabled() and (input.requires_grad or getattr(self.weight, 'requires_grad', False))
        gat_idx = _row_split(self.general)[1]
        Gg = self.n_gated
        kern = gated_kernel if (self.training or frozen_gated_kernel is None) else frozen_gated_kernel
        is_replay = ckpt_phase == 'replay'
        is_stage = ckpt_phase == 'stage'
        track_stats = self.training and not is_replay
        B, T, _ = input.shape
        dense_flat = dense_pre.reshape(B * T, dense_pre.size(-1)) if dense_pre is not None else None
        sorted_plan = None
        if is_stage:
            self._last_ckpt_pot = False
            self._last_ckpt_pending = []
        with torch.no_grad():
            if init:
                gate_vals, gate_fill, gate_feat = self.init_gates(input)
            x2 = input.detach().reshape(B * T, self.in_features).contiguous()
            use_fused = kern == 'fused' and fused_ok(x2, gate_vals)
            fused_cache = self.__dict__.setdefault('_fused_cache', {}) if (use_fused and not self.training) else None
            gi = None if fused_cache is not None else gate_slots_inf(gate_vals, gate_fill) # (Gg,K) fp32
            flagged = tap.flagged # (B,T)
            term1_f = None
            if kern == 'event': # 9B3.8 / 9B4.1 Stage B (gated-only)
                decode = self._decode_select is not None and not self.training and not grad_on
                cache = self.__dict__.setdefault('_event_cache', {}) if (event_cache_frozen and not self.training) else None
                with torch.set_grad_enabled(grad_on):
                    term1_f, cnt, open_any_g, used_g, counts = gated_open_matmul(
                        input.reshape(B * T, self.in_features), self.weight, gi, gate_feat, self.general,
                        flagged=flagged.flatten() if self.training else None, track=track_stats, kernel='event',
                        cache=cache, gate_state=(gate_vals, gate_fill, gate_feat), rows=gat_idx if decode else None,
                        dense_pre=dense_flat if not decode else None, w_gat_pre=w_gat_pre)
                if counts is not None and track_stats:
                    near_stats = counts if near_stats is None else near_stats + counts
                if decode:
                    lpos = torch.full((self.out_features,), -1, dtype=torch.long, device=gi.device)
                    lpos[gat_idx] = torch.arange(Gg, device=gi.device)
                    open_slot, term1_f = EventSlots((term1_f, lpos)), None
                else:
                    open_slot = None
                if unit_sparse:
                    self.last_open_cnt = cnt # (N,G) int16, general rows 0
                if self.collect_open and not is_replay:
                    st = torch.stack([cnt.sum(dtype=torch.int64).double(), torch.tensor(float(Gg * B * T), dtype=torch.float64, device=gi.device)])
                    self.open_stats = st if self.open_stats is None else self.open_stats + st
            elif use_fused: # 9B3.8 / 9B4.3 / 4.5 Stage A (coalesced sorted gated-only + live-layer cache)
                decode = self._decode_select is not None and not self.training and not grad_on
                with torch.set_grad_enabled(grad_on):
                    term1_f, open_any_g, used_g, cnt, sorted_plan = fused_open_linear(
                        input.reshape(B * T, self.in_features), self.weight, gi, gate_feat, self.general,
                        flagged.flatten(), self.training, track_stats, unit_sparse or (self.collect_open and not is_replay),
                        want_term1=not decode, cache=fused_cache, gate_state=(gate_vals, gate_fill, gate_feat),
                        dense_pre=dense_flat if not decode else None, w_gat_pre=w_gat_pre, return_plan=True)
                open_slot = FusedSlots((gate_slots_inf(gate_vals, gate_fill) if gi is None else gi,)) if decode else None
                if unit_sparse:
                    self.last_open_cnt = cnt
                if self.collect_open and not is_replay:
                    st = torch.stack([cnt.sum(dtype=torch.int64).double(), torch.tensor(float(Gg * B * T), dtype=torch.float64, device=gate_vals.device)])
                    self.open_stats = st if self.open_stats is None else self.open_stats + st
            else: # 'scan' (also CPU fallback for 'fused'): chunk over B when B > 1 so OpenFirst.first stays (T,Gg,K)
                if B > 1 and not (self._decode_select is not None and not self.training and not grad_on):
                    t1_parts, oa_parts, cnt_parts = [], [], []
                    used_g = torch.zeros(gi.shape, dtype=torch.int32, device=gi.device) if self.training else None
                    for b_i in range(B):
                        xb2 = x2[b_i * T:(b_i + 1) * T]
                        fb = flagged[b_i]
                        os_b, oa_b, u_b = gate_open_slots(xb2, gi, gate_feat, track=track_stats,
                                                          flagged=fb if self.training else None, general=self.general)
                        if self.training:
                            used_g = used_g + u_b
                        if unit_sparse:
                            cnt_parts.append(first_open_counts(os_b, gate_feat, self.general))
                        if self.collect_open and not is_replay and isinstance(os_b, OpenFirst):
                            first_b = os_b.first
                            rows_c = max(1, (1 << 26) // max(Gg * first_b.size(2), 1))
                            tot_b = torch.zeros((), dtype=torch.int64, device=first_b.device)
                            for n0 in range(0, first_b.size(0), rows_c):
                                tot_b += first_b[n0:n0 + rows_c].sum(dim=-1, dtype=torch.int32).sum()
                            st = torch.stack([tot_b.double(), torch.tensor(float(Gg * first_b.size(0)), dtype=torch.float64, device=first_b.device)])
                            self.open_stats = st if self.open_stats is None else self.open_stats + st
                        with torch.set_grad_enabled(grad_on):
                            dp_b = dense_pre[b_i] if dense_pre is not None else None
                            t1_parts.append(gated_feature_matmul(input[b_i], self.weight, gate_feat, self.general, os_b,
                                                                 dense_pre=dp_b, w_gat_pre=w_gat_pre))
                        oa_parts.append(oa_b)
                    with torch.set_grad_enabled(grad_on):
                        term1_f = torch.cat(t1_parts, dim=0)
                    open_any_g = torch.cat(oa_parts, dim=0)
                    if unit_sparse:
                        self.last_open_cnt = torch.cat(cnt_parts, dim=0)
                    open_slot = None
                else:
                    open_slot, open_any_g, used_g = gate_open_slots(
                        x2, gi, gate_feat, track=track_stats, flagged=flagged.flatten() if self.training else None,
                        general=self.general)
                    if unit_sparse:
                        self.last_open_cnt = first_open_counts(open_slot, gate_feat, self.general)
            open_any_g = open_any_g.view(B, T, Gg)
            if self.collect_open and not is_replay and isinstance(open_slot, OpenFirst):
                first = open_slot.first # (N,Gg,K)
                N_f, G_f, K_f = first.shape
                rows_c = max(1, (1 << 26) // max(G_f * K_f, 1))
                total = torch.zeros((), dtype=torch.int64, device=first.device)
                for n0 in range(0, N_f, rows_c):
                    total += first[n0:n0 + rows_c].sum(dim=-1, dtype=torch.int32).sum()
                st = torch.stack([total.double(), torch.tensor(float(Gg * N_f), dtype=torch.float64, device=first.device)])
                self.open_stats = st if self.open_stats is None else self.open_stats + st
            if self.training:
                used_count = used_g
                used = used_count >= use_required(flagged.sum(), B * T, 1)
            else:
                used_count = torch.zeros(gate_vals.shape, dtype=torch.int32, device=gate_vals.device)
                used = torch.zeros(gate_vals.shape, dtype=torch.bool, device=gate_vals.device)
        self.last_decode_active = None
        if term1_f is not None:
            term1 = term1_f.view(B, T, self.out_features)
        elif self._decode_select is not None and not self.training and not torch.is_grad_enabled():
            term1, self.last_decode_active = decode_linear1_term1(
                self, x2, gate_feat, open_slot, open_any_g.view(B * T, Gg), flagged.flatten(),
                nmda_state, self._decode_select, retained=retained)
            term1 = term1.view(B, T, self.out_features)
        else:
            term1 = gated_feature_matmul(input.reshape(B * T, self.in_features), self.weight, gate_feat, self.general,
                                         open_slot, dense_pre=dense_flat, w_gat_pre=w_gat_pre).view(B, T, self.out_features)
        scale = self.gated_scale()
        scale_g = scale.index_select(0, gat_idx)
        if self.training and Gg > 0:
            dep_count, theta_s, theta_l = dep_state
            dp = self.dexat_params_gated()
            # 4.5: find winning argmin slot in no_grad, then recompute dexat_step with grad on ONLY that 1 slot per neuron
            # (512x smaller autograd graph; bit-identical forward & backward when unique min / tied identical state)
            with torch.no_grad():
                _, _, new_thr_ng = dexat_step(theta_s, theta_l, used, *[p.detach()[:, None] for p in dp])
                occupied = torch.arange(gate_slots, device=input.device)[None, :] < gate_fill.long()[:, None]
                has_occ = gate_fill > 0
                k_min = torch.where(occupied, new_thr_ng - (dep_count.float() + 1.0), float('inf')).argmin(dim=1)
                o_g = torch.arange(Gg, device=input.device)
                ts_k, tl_k, u_k, dc_k = theta_s[o_g, k_min], theta_l[o_g, k_min], used[o_g, k_min], dep_count[o_g, k_min].float()
            _, _, thr_k = dexat_step(ts_k, tl_k, u_k, *dp)
            margin = torch.where(has_occ, thr_k - (dc_k + 1.0), float('inf'))
            soft = torch.sigmoid(margin / dep_ste_temp)
            keep_g = 1.0 + (soft - soft.detach())
            # 9B4.2: combine keep * scale in 1D (96 KiB) instead of two 768 MiB full-tensor multiplies
            scale_eff = scale.index_copy(0, gat_idx, scale_g * keep_g.to(scale.dtype))
            term1 = term1 * scale_eff
        else:
            term1 = term1 * scale
        term1_gated = term1
        if self.bias is not None:
            term1 = term1 + self.bias
        nmda_vals, nmda_idx, nmda_age = nmda_state # each (B,Gg,Kn)
        nmda_active = nmda_age > 0
        n_active = nmda_active.sum(dim=-1) # (B,Gg)
        if retained is None:
            ret_list = []
            for b_i in range(B):
                wg_n = _gather_gated_weight(self.weight, gat_idx, nmda_idx[b_i], w_gat=w_gat_pre)
                ret_list.append((wg_n * nmda_vals[b_i] * nmda_active[b_i]).sum(dim=-1) * torch.rsqrt(n_active[b_i].clamp(min=1).float()))
            retained = torch.stack(ret_list, dim=0) # (B,Gg)
        elif retained.ndim == 1:
            retained = retained.unsqueeze(0).expand(B, -1)
        retain_tok_g = flagged.unsqueeze(-1) & open_any_g # (B,T,Gg)
        self.last_retain_tok = retain_tok_g if self.training else None
        term2_g = retain_tok_g * (retained.unsqueeze(1) * scale_g) # (B,T,Gg)
        pps = self.pot_per_step
        potentiated = torch.zeros(B, Gg, pps, dtype=torch.bool, device=input.device)
        sig_val = torch.zeros(B, Gg, pps, dtype=input.dtype, device=input.device)
        sig_idx = torch.zeros(B, Gg, pps, dtype=torch.long, device=input.device)
        need_pot = (self.training or nmda_live) and Gg > 0
        act_b = act_t = None
        if not need_pot:
            has_flag = False
        elif ctx_pack is False:
            has_flag = False
        elif ctx_pack is not None:
            has_flag = True
            act_b, act_t = ctx_pack[0], ctx_pack[1]
        else:
            has_flag = bool(flagged.any())
            if has_flag:
                act_b, act_t = flagged.nonzero(as_tuple=True)
        if track_stats and Gg > 0:
            # 9B4.2: retain_tok_g is only True on flagged tokens (act_b, act_t), so slice before index_select (~7x less traffic)
            if has_flag:
                record_terms(term1_gated.detach()[act_b, act_t].index_select(-1, gat_idx),
                             term2_g.detach()[act_b, act_t], retain_tok_g[act_b, act_t], n_active)
            else:
                z_f = term2_g.new_zeros(0, Gg)
                record_terms(z_f, z_f, retain_tok_g.new_zeros(0, Gg), n_active)
        if self.training and has_flag and Gg > 0:
            if is_replay:
                # 4.6 checkpoint recompute pass: replay exact STE using Pass 1's cached (slot, nearest, gain)
                if ckpt_pot is not None and ckpt_pot is not False:
                    slot_c, nearest_c, gain_c = ckpt_pot
                    ctx_a = ctx_pack[2].unsqueeze(0) if (ctx_pack is not None and ctx_pack is not False) else tap.context(input, act_b, act_t).unsqueeze(0)
                    cand_len_i32, pot_eps_g = self._pot_cand_aux()
                    pot_score, _, _, _ = soft_gate_match_tokens(
                        gate_vals, gate_fill, ctx_a, pot_eps_g, pot_ste_temp, None, cand_len=cand_len_i32,
                        pre_match=(slot_c.long(), nearest_c.long()))
                    ste_g = ((pot_score - pot_score.detach()) * gain_c * scale_g)[0]
                    term2_g = term2_g.index_put((act_b, act_t), ste_g.to(term2_g.dtype), accumulate=True)
            else:
                if ctx_pack is not None and ctx_pack is not False:
                    ctx_a = ctx_pack[2].unsqueeze(0) # (1,Na,I)
                    in_a = ctx_pack[3].unsqueeze(0) # (1,Na,I)
                    next_a = ctx_pack[4].unsqueeze(0) # (1,Na,I)
                else:
                    ctx_a = tap.context(input, act_b, act_t).unsqueeze(0) # (1,Na,I)
                    in_a = input.detach()[act_b, act_t].unsqueeze(0) # (1,Na,I)
                    # compute next_t on (B,T) before flattening so next token never bleeds across sequence boundaries
                    next_t = (act_t + 1).clamp(max=T - 1)
                    next_a = input.detach()[act_b, next_t].unsqueeze(0) # (1,Na,I)
                _, cand = self.pot_candidates() # (Gg, max(pot_cand_len)) int16
                cand_len_i32, pot_eps_g = self._pot_cand_aux()
                if is_stage:
                    pot_score, nearest, hard, pot_dist, pot_slot = soft_gate_match_tokens(
                        gate_vals, gate_fill, ctx_a, pot_eps_g, pot_ste_temp, cand, cand_len=cand_len_i32,
                        pre_match=pot_match_pre, return_slot=True)
                else:
                    pot_score, nearest, hard, pot_dist = soft_gate_match_tokens(
                        gate_vals, gate_fill, ctx_a, pot_eps_g, pot_ste_temp, cand, cand_len=cand_len_i32,
                        pre_match=pot_match_pre)
                with torch.no_grad():
                    record_pot(hard)
                    can_pot = (gate_fill.long() < gate_slots) if pps > 0 else torch.zeros(Gg, dtype=torch.bool, device=input.device)
                    # per-stream nmda_room and nmda_scale indexed by act_b so shared_gates=True stays exact per stream
                    n_free = (nmda_age <= 1).sum(dim=-1) # (B,Gg)
                    nmda_room_b = (n_free > 0) if pps > 0 else torch.zeros_like(n_free, dtype=torch.bool)
                    hard_per_b = torch.zeros(B, Gg, dtype=torch.long, device=input.device)
                    hard_per_b.index_add_(0, act_b, hard[0].long())
                    n_add = hard_per_b.clamp(min=1, max=max(pps, 1)).minimum(n_free.clamp(min=1))
                    nmda_scale_b = torch.rsqrt((nmda_age > 1).sum(dim=-1).float() + n_add.float()) # (B,Gg)
                    nmda_room_a = nmda_room_b.index_select(0, act_b).unsqueeze(0) # (1,Na,Gg)
                    nmda_scale_a = nmda_scale_b.index_select(0, act_b).unsqueeze(0) # (1,Na,Gg)
                    donor_g = self.donor.index_select(0, gat_idx)
                    if sorted_plan is not None and nearest.is_cuda and triton is not None:
                        accepts_next, pcounts, gain = _pot_aux_sorted(
                            nearest, next_a, in_a, *sorted_plan, self.weight.detach(),
                            gat_idx, donor_g, self.donor_init, can_pot, nmda_room_a, nmda_scale_a)
                    elif isinstance(self.weight, SplitOnlineWeight):
                        accepts_next, pcounts, gain = _pot_aux_split(
                            nearest, next_a, in_a, gi, gate_feat, self.weight.wgat.detach(), self.weight.wgen,
                            self.weight.donor_gen_loc, self.donor_init, can_pot, nmda_room_a, nmda_scale_a)
                    else:
                        accepts_next, pcounts, gain = _pot_aux(nearest, next_a, in_a, gi, gate_feat, self.weight.detach(),
                                                               gat_idx, donor_g, self.donor_init, can_pot, nmda_room_a, nmda_scale_a)
                    near_stats = pcounts if near_stats is None else near_stats + pcounts
                    if is_stage:
                        sl_dt = torch.int16 if gate_slots <= 32767 else torch.int32
                        nr_dt = torch.int16 if self.in_features <= 32767 else torch.int32
                        self._last_ckpt_pot = (pot_slot.to(sl_dt), nearest.to(nr_dt), gain.detach())
                        gate_vals, gate_fill, gate_feat, self._last_ckpt_pending = self.update_gates(
                            hard, pot_dist, nearest, accepts_next, next_a, gate_vals, gate_fill, gate_feat, can_pot,
                            defer_pending=True)
                    else:
                        gate_vals, gate_fill, gate_feat = self.update_gates(
                            hard, pot_dist, nearest, accepts_next, next_a, gate_vals, gate_fill, gate_feat, can_pot)
                    potentiated, sig_val, sig_idx = self._extract_per_seq_nmda(B, act_b, hard[0], pot_dist[0], nearest[0], in_a[0])
                # 9B4.2: fold ste_g into gated-only term2_g (384 MiB) before one index_add, avoiding ste_full + 768 MiB output clone
                ste_g = ((pot_score - pot_score.detach()) * gain * scale_g)[0] # (Na,Gg)
                term2_g = term2_g.index_put((act_b, act_t), ste_g.to(term2_g.dtype), accumulate=True)
        elif nmda_live and has_flag and Gg > 0:
            # live NMDA in an already-replaced layer: gated-only potentiation search with cached sorted gates, no score sigmoid
            with torch.no_grad():
                if ctx_pack is not None and ctx_pack is not False:
                    ctx_a = ctx_pack[2].unsqueeze(0)
                    in_a = ctx_pack[3] # (Na,I)
                else:
                    ctx_a = tap.context(input, act_b, act_t).unsqueeze(0)
                    in_a = input.detach()[act_b, act_t] # (Na,I)
                stats = near_stats
                _, cand = self.pot_candidates()
                cand_len_i32, pot_eps_g = self._pot_cand_aux()
                cand_cache = self.__dict__.setdefault('_cand_cache', {})
                _, nearest, hard, pot_dist = soft_gate_match_tokens(
                    gate_vals, gate_fill, ctx_a, pot_eps_g, pot_ste_temp, cand,
                    cand_cache=cand_cache, need_score=False, cand_len=cand_len_i32, pre_match=pot_match_pre)
                near_stats = stats
                potentiated, sig_val, sig_idx = self._extract_per_seq_nmda(B, act_b, hard[0], pot_dist[0], nearest[0], in_a)
        output = term1.index_add(-1, gat_idx, term2_g.to(term1.dtype)) if Gg > 0 else term1
        return output, gate_vals, gate_fill, (sig_val, sig_idx), potentiated, used_count, gate_feat

    def forward_batched(self, input, tap_all, gates_S, fill_S, nmda_state, dep_state, feat_S,
                        sorted_plan_all, nmda_live=False, retained=None, dense_all=None, w_gat_pre=None,
                        ckpt_phase=None, ckpt_pot=None, want_cnt=True, cache_attn_probs=False, gsc=None):
        # 4.7 (exact): fully batched multi-stream forward for shared_gates=False (eliminates 8-iteration Python loop).
        # input: (B,T,I), gates_S/feat_S: (B,Gg,K), fill_S: (B,Gg), sorted_plan_all: (gv_s, fs_s, ord_s, fill_s, sv, ms).
        # Returns: output (B,T,G), gates_new (B,Gg,K), fill_new (B,Gg), (sig_val, sig_idx), potentiated (B,Gg,P),
        #          used_count (B,Gg,K) int32, feat_new (B,Gg,K), changed (B,Gg) bool, cnt (B,T,G) int16 or None.
        global near_stats
        B, T, _ = input.shape
        gen_idx, gat_idx = _row_split(self.general)
        Gg = self.n_gated
        G = self.out_features
        K = gates_S.size(-1)
        dev = input.device
        grad_on = torch.is_grad_enabled() and (input.requires_grad or getattr(self.weight, 'requires_grad', False))
        is_replay = (ckpt_phase == 'replay')
        is_stage = (ckpt_phase == 'stage')
        track_stats = self.training and not is_replay
        gv_s, fs_s, ord_s, fill_s, sv, ms = sorted_plan_all
        if is_stage:
            self._last_ckpt_pot = False
            self._last_ckpt_pending_batched = []

        if w_gat_pre is None:
            w_gat_pre = self.weight.index_select(0, gat_idx)
        if dense_all is None:
            dense_all = _dense_linear_rows(input.reshape(B * T, self.in_features), self.weight, gen_idx).view(B, T, gen_idx.numel())

        flag_i8 = tap_all.flagged.to(torch.int8).contiguous() if self.training else None
        need_cnt = bool(want_cnt or (self.collect_open and not is_replay))
        if Gg > 0:
            if grad_on:
                s_g, open_any_g, used_g, near_g, cnt_g = BatchedFusedOpenSum.apply(
                    input.contiguous(), w_gat_pre, gv_s, fs_s, ord_s, fill_s, flag_i8, track_stats, need_cnt, gsc)
            else:
                with torch.no_grad():
                    xt = input.detach().transpose(1, 2).contiguous()
                    r_g = _open_sum_sorted_batched(xt, gv_s, fs_s, ord_s, fill_s, w_gat=w_gat_pre, flag=flag_i8,
                                                   want_sum=True, want_cnt=need_cnt, want_any=True, track=track_stats)
                    s_g, open_any_g, used_g, near_g, cnt_g = r_g['sum'], r_g['any'], r_g.get('used'), r_g.get('near'), r_g.get('cnt')
            if track_stats:
                near_stats = near_g if near_stats is None else near_stats + near_g
            if self.collect_open and not is_replay:
                st = torch.stack([cnt_g.sum(dtype=torch.int64).double(),
                                  torch.tensor(float(Gg * B * T), dtype=torch.float64, device=dev)])
                self.open_stats = st if self.open_stats is None else self.open_stats + st
            cnt = torch.zeros(B, T, G, dtype=torch.int16, device=dev).index_copy_(2, gat_idx, cnt_g) if want_cnt else None
            if self.training:
                used_count = used_g
                need_u = use_required(tap_all.flagged.sum(dim=1), T, 1)
                if torch.is_tensor(need_u):
                    need_u = need_u[:, None, None]
                used = used_count >= need_u
            else:
                used_count = torch.zeros(B, Gg, K, dtype=torch.int32, device=dev)
                used = torch.zeros(B, Gg, K, dtype=torch.bool, device=dev)
        else:
            s_g = input.new_zeros(B, T, 0)
            open_any_g = torch.zeros(B, T, 0, dtype=torch.bool, device=dev)
            used_count = torch.zeros(B, 0, K, dtype=torch.int32, device=dev)
            used = torch.zeros(B, 0, K, dtype=torch.bool, device=dev)
            cnt = torch.zeros(B, T, G, dtype=torch.int16, device=dev) if want_cnt else None

        # Scale gated rows ONLY (general rows have exact scale 1.0 -> saves 402 MB saved tensor/layer in Stage 2!)
        scale_g = self.log_gain.index_select(0, gat_idx).exp() # (Gg,)
        if self.training and Gg > 0:
            dc_S, ts_S, tl_S = dep_state
            dp = self.dexat_params_gated()
            ts_k, tl_k, u_k, dc_k = _dexat_dep_min_batched(ts_S, tl_S, used, dc_S, fill_S, dp)
            _, _, thr_k = dexat_step(ts_k, tl_k, u_k, *(p[None, :] for p in dp))
            margin = torch.where(fill_S > 0, thr_k - (dc_k + 1.0), float('inf'))
            soft = torch.sigmoid(margin / dep_ste_temp)
            keep_g = 1.0 + (soft - soft.detach()) # (B, Gg)
            s_g_scaled = s_g * (scale_g[None, :] * keep_g.to(s_g.dtype))[:, None, :]
        else:
            s_g_scaled = s_g * scale_g[None, None, :]

        dt = torch.result_type(dense_all, s_g_scaled)
        term1 = input.new_empty(B, T, G, dtype=dt).index_copy(2, gen_idx, dense_all.to(dt)).index_copy(2, gat_idx, s_g_scaled.to(dt))
        if self.bias is not None:
            term1 = term1 + self.bias

        nmda_vals, nmda_idx, nmda_age = nmda_state # each (B, Gg, Kn)
        nmda_active = nmda_age > 0
        n_active = nmda_active.sum(dim=-1) # (B, Gg)
        if retained is None:
            ret_list = []
            for b_i in range(B):
                wg_n = _gather_gated_weight(self.weight, gat_idx, nmda_idx[b_i], w_gat=w_gat_pre)
                ret_list.append((wg_n * nmda_vals[b_i] * nmda_active[b_i]).sum(dim=-1) * torch.rsqrt(n_active[b_i].clamp(min=1).float()))
            retained = torch.stack(ret_list, dim=0)
        retain_tok_g = tap_all.flagged.unsqueeze(-1) & open_any_g # (B, T, Gg)
        self.last_retain_tok = retain_tok_g if self.training else None
        term2_g = retain_tok_g * (retained.unsqueeze(1) * scale_g[None, None, :]) # (B, T, Gg)

        pps = self.pot_per_step
        potentiated = torch.zeros(B, Gg, pps, dtype=torch.bool, device=dev)
        sig_val = torch.zeros(B, Gg, pps, dtype=input.dtype, device=dev)
        sig_idx = torch.zeros(B, Gg, pps, dtype=torch.long, device=dev)
        gates_new, fill_new, feat_new = gates_S, fill_S, feat_S
        changed_gates = torch.zeros(B, Gg, dtype=torch.bool, device=dev)

        need_pot = (self.training or nmda_live) and Gg > 0
        has_flag = bool(tap_all.flagged.any()) if need_pot else False
        act_b = act_t = None
        if has_flag:
            act_b, act_t = tap_all.flagged.nonzero(as_tuple=True)
        if track_stats and Gg > 0:
            if has_flag:
                record_terms(s_g_scaled.detach()[act_b, act_t], term2_g.detach()[act_b, act_t],
                             retain_tok_g[act_b, act_t], n_active)
            else:
                z_f = term2_g.new_zeros(0, Gg)
                record_terms(z_f, z_f, retain_tok_g.new_zeros(0, Gg), n_active)

        if self.training and has_flag and Gg > 0:
            o_g = torch.arange(Gg, device=dev)
            if is_replay:
                if ckpt_pot is not None and ckpt_pot is not False:
                    slot_c, nearest_c, gain_c = ckpt_pot
                    ctx_all = tap_all.context(input, act_b, act_t, cache_probs=False)
                    _, pot_eps_g = self._pot_cand_aux()
                    g_val = gates_S[act_b[:, None], o_g[None, :], slot_c.long()]
                    c_val = ctx_all.gather(-1, nearest_c.long())
                    dist = (g_val - c_val).abs()
                    has_gate = (fill_S[act_b] > 0)
                    pot_score = torch.sigmoid((pot_eps_g[None, :] - dist) / pot_ste_temp) * has_gate
                    ste_g = (pot_score - pot_score.detach()) * gain_c * scale_g[None, :]
                    term2_g = term2_g.index_put((act_b, act_t), ste_g.to(term2_g.dtype), accumulate=True)
            else:
                ctx_all = tap_all.context(input, act_b, act_t, cache_probs=cache_attn_probs)
                in_a_all = input.detach()[act_b, act_t]
                next_a_all = input.detach()[act_b, (act_t + 1).clamp(max=T - 1)]
                counts = torch.bincount(act_b, minlength=B).tolist()
                seq_off = [0]
                for c in counts:
                    seq_off.append(seq_off[-1] + c)
                _, cand = self.pot_candidates()
                cand_len_i32, pot_eps_g = self._pot_cand_aux()
                fill_cand = fill_S.reshape(B * Gg).to(torch.int32).clamp(0, K).contiguous()
                presorted = (K, sv.reshape(B * Gg, K), ms.reshape(B * Gg, K), fill_cand)
                slot_all, near_all = nearest_gate_tokens_cand_batched(
                    gates_S, fill_S, ctx_all.detach(), seq_off, cand, cand_len=cand_len_i32, presorted=presorted)
                g_val = gates_S[act_b[:, None], o_g[None, :], slot_all]
                c_val = ctx_all.gather(-1, near_all)
                dist = (g_val - c_val).abs()
                has_gate = (fill_S[act_b] > 0)
                pot_score = torch.sigmoid((pot_eps_g[None, :] - dist) / pot_ste_temp) * has_gate
                hard = (dist.detach() < pot_eps_g[None, :]) & has_gate
                pot_dist = dist.detach()
                with torch.no_grad():
                    record_pot(hard)
                    can_pot_S = (fill_S.long() < gate_slots) if pps > 0 else torch.zeros(B, Gg, dtype=torch.bool, device=dev)
                    n_free = (nmda_age <= 1).sum(dim=-1)
                    nmda_room_b = (n_free > 0) if pps > 0 else torch.zeros_like(n_free, dtype=torch.bool)
                    hard_per_b = torch.zeros(B, Gg, dtype=torch.long, device=dev)
                    hard_per_b.index_add_(0, act_b, hard.long())
                    n_add = hard_per_b.clamp(min=1, max=max(pps, 1)).minimum(n_free.clamp(min=1))
                    nmda_scale_b = torch.rsqrt((nmda_age > 1).sum(dim=-1).float() + n_add.float())
                    nmda_room_a = nmda_room_b.index_select(0, act_b)
                    nmda_scale_a = nmda_scale_b.index_select(0, act_b)
                    donor_g = self.donor.index_select(0, gat_idx)
                    accepts_next, pcounts, gain = _pot_aux_sorted_batched(
                        near_all, next_a_all, in_a_all, seq_off, gv_s, fs_s, fill_s,
                        self.weight.detach(), gat_idx, donor_g, self.donor_init,
                        can_pot_S, nmda_room_a, nmda_scale_a, act_b)
                    near_stats = pcounts if near_stats is None else near_stats + pcounts
                    gates_new, fill_new, feat_new, changed_gates, pend_pair, potentiated, sig_val, sig_idx = (
                        self._update_gates_and_nmda_batched(
                            hard, pot_dist, near_all, accepts_next, in_a_all, next_a_all, seq_off,
                            gates_S, fill_S, feat_S, defer_pending=is_stage))
                    if is_stage:
                        sl_dt = torch.int16 if gate_slots <= 32767 else torch.int32
                        nr_dt = torch.int16 if self.in_features <= 32767 else torch.int32
                        self._last_ckpt_pot = (slot_all.to(sl_dt), near_all.to(nr_dt), gain.detach())
                        if pend_pair is not None:
                            self._last_ckpt_pending_batched = [pend_pair]
                ste_g = (pot_score - pot_score.detach()) * gain * scale_g[None, :]
                term2_g = term2_g.index_put((act_b, act_t), ste_g.to(term2_g.dtype), accumulate=True)
        elif nmda_live and has_flag and Gg > 0:
            with torch.no_grad():
                ctx_all = tap_all.context(input, act_b, act_t, cache_probs=False)
                in_a_all = input.detach()[act_b, act_t]
                counts = torch.bincount(act_b, minlength=B).tolist()
                seq_off = [0]
                for c in counts:
                    seq_off.append(seq_off[-1] + c)
                _, cand = self.pot_candidates()
                cand_len_i32, pot_eps_g = self._pot_cand_aux()
                fill_cand = fill_S.reshape(B * Gg).to(torch.int32).clamp(0, K).contiguous()
                presorted = (K, sv.reshape(B * Gg, K), ms.reshape(B * Gg, K), fill_cand)
                slot_all, near_all = nearest_gate_tokens_cand_batched(
                    gates_S, fill_S, ctx_all.detach(), seq_off, cand, cand_len=cand_len_i32, presorted=presorted)
                o_g = torch.arange(Gg, device=dev)
                g_val = gates_S[act_b[:, None], o_g[None, :], slot_all]
                c_val = ctx_all.gather(-1, near_all)
                dist = (g_val - c_val).abs()
                has_gate = (fill_S[act_b] > 0)
                hard = (dist < pot_eps_g[None, :]) & has_gate
                potentiated, sig_val, sig_idx = self._extract_per_seq_nmda(B, act_b, hard, dist, near_all, in_a_all)

        output = term1.index_add(-1, gat_idx, term2_g.to(term1.dtype)) if Gg > 0 else term1
        return output, gates_new, fill_new, (sig_val, sig_idx), potentiated, used_count, feat_new, changed_gates, cnt

# ---------------- the branch (v11 FeedFoward + Block state, SwiGLU) ----------------

class GatedBranch(nn.Module):
    """ SwiGLU feed-forward: a GatedLinear up projection (linear1, with gated-only state) and a dense down projection """

    # 9B4.1: gate/depreciation buffers have leading dim S_gate = 1 (shared_gates=True) or S (shared_gates=False) and row
    # dim Gg (gated rows only), with compressed live dtypes; short-term NMDA buffers stay per-stream (S, Gg, Kn)
    _gate_bufs = ('gates', 'gates_fill', 'gates_feat', 'used', 'dep_count', 'dep_theta_s', 'dep_theta_l', 'dep_thr')
    _nmda_bufs = ('nmda_vals', 'nmda_idx', 'nmda_age')

    def __init__(self, hidden, inter, n_seq, shared_gates_flag=None, nmda_slots_n=None,
                 pot_cand_range=None, pot_per_step_n=None):
        super().__init__()
        n1 = 2 * inter
        S = n_seq
        self.inter, self.n_seq = inter, n_seq
        self.shared_gates = shared_gates if shared_gates_flag is None else bool(shared_gates_flag)
        self.nmda_slots = nmda_slots if nmda_slots_n is None else int(nmda_slots_n)
        Kn = self.nmda_slots
        Sg = 1 if self.shared_gates else S
        self.n_gate_seq = Sg
        unit = torch.zeros(inter, dtype=torch.bool)
        unit[torch.randperm(inter)[:int(general_frac * inter)]] = True
        gen = torch.Generator().manual_seed(1337 + n1 + 7919 * hidden)
        unit_idx = unit.nonzero().squeeze(1)
        donor_unit = unit_idx[torch.randint(0, unit_idx.numel(), (inter,), generator=gen)]
        donor_unit = torch.where(unit, torch.arange(inter), donor_unit)
        self.linear1 = GatedLinear(hidden, n1, general=torch.cat([unit, unit]),
                                   donor=torch.cat([donor_unit, donor_unit + inter]),
                                   pot_cand_range=pot_cand_range, pot_per_step_n=pot_per_step_n)
        self.linear2 = nn.Linear(inter, hidden)
        with torch.no_grad():
            self.linear2.weight.zero_()
            self.linear2.bias.zero_()
        self.dexat = DexatFlags()
        self.register_buffer('in_scale', torch.ones(hidden))
        self.register_buffer('scale_set', torch.tensor(False))
        self.register_buffer('out_scale', torch.ones(hidden))
        self.register_buffer('out_set', torch.tensor(False))
        Gg = self.linear1.n_gated
        fill_dt = torch.int16 if gate_slots <= 32767 else torch.int32
        feat_dt = torch.int16 if hidden <= 32767 else torch.int32
        age_dt = torch.uint8 if depot_high <= 255 else torch.int16
        B_eff = S if self.shared_gates else 1
        used_dt = torch.int16 if (B_eff * block_size * gate_update_interval) <= 32767 else torch.int32
        for j, ng in ((1, Gg),):
            self.register_buffer(f'gates{j}', torch.zeros(Sg, ng, gate_slots, dtype=torch.float32))
            self.register_buffer(f'gates{j}_fill', torch.zeros(Sg, ng, dtype=fill_dt))
            self.register_buffer(f'gates{j}_feat', torch.zeros(Sg, ng, gate_slots, dtype=feat_dt))
            self.register_buffer(f'nmda_vals{j}', torch.zeros(S, ng, Kn, dtype=torch.float32))
            self.register_buffer(f'nmda_idx{j}', torch.zeros(S, ng, Kn, dtype=feat_dt))
            self.register_buffer(f'nmda_age{j}', torch.zeros(S, ng, Kn, dtype=age_dt))
            self.register_buffer(f'interval{j}', torch.randint(depot_low, depot_high + 1, (ng,), dtype=torch.int16))
            self.register_buffer(f'used{j}', torch.zeros(Sg, ng, gate_slots, dtype=used_dt))
            self.register_buffer(f'dep_count{j}', torch.zeros(Sg, ng, gate_slots, dtype=torch.int16))
            self.register_buffer(f'dep_theta_s{j}', torch.zeros(Sg, ng, gate_slots, dtype=torch.float16))
            self.register_buffer(f'dep_theta_l{j}', torch.zeros(Sg, ng, gate_slots, dtype=torch.float16))
            self.register_buffer(f'dep_thr{j}', torch.full((Sg, ng, gate_slots), float(dep_base), dtype=torch.float16))
        self.nmda_w1 = nn.Parameter(torch.zeros(S, Gg, Kn, dtype=torch.float32))
        self.nmda_w1_m = self.nmda_w1_v = self.nmda_w1_t = None
        self._w1_mask = None # (S,Gg,Kn) bool
        self._w1_births = None # (rows, born (R,Gg,Kn) bool)
        self.register_buffer('use_flagged', torch.zeros(Sg, dtype=torch.long))
        self.register_buffer('use_tokens', torch.zeros(Sg, dtype=torch.long))
        self.register_buffer('rows_init', torch.zeros(Sg, dtype=torch.bool))
        self._rows_ready = set()
        self.state_rows = None
        self.nmda_live = False
        self._nmda_pending = None
        self.collect_diag = False
        self.ablate_gated = False
        self.active_stats = None
        self.last_unit_cnt = self.last_score = self.last_active = self.last_h = None
        self.mask_off = False
        self.sparse_diag = None
        self.energy_stats = None
        self.count = 0
        self.step_id = None
        self._ran_step = None
        self.ckpt_mode = False # 4.6: checkpoint-safe training (stage state on Pass 1, replay read-only on Pass 2)
        self._ckpt_stage = None
        self._cache_attn_probs = False # 4.7: cache HeadMixContext/DeltaHeadMixContext probs in Stage 1 (only 1 layer live)
        self.__dict__['_gate_sort_cache'] = GateSortCache() if persist_gate_sort_cache else None
        self.decode_calls = [0, 0]

    @torch.no_grad()
    def calibrate(self, x):
        x = x.reshape(-1, x.size(-1)).float()
        med = x.median(dim=0).values
        sd = 1.4826 * (x - med).abs().median(dim=0).values
        sd = sd.clamp(min=1e-2 * float(sd.median())).clamp(min=1e-8)
        self.in_scale.copy_(sd)
        self.scale_set.fill_(True)
        self.__dict__['_scale_seen'] = True
        step = x.abs().median(dim=0).values * 2.0 ** -7 / sd
        coarse = int((step > gate_eps).sum())
        print(f'calibrated branch input: spread median {float(sd.median()):.4g}, '
              f'{coarse}/{x.size(1)} features where one bf16 step exceeds gate_eps')

    @torch.no_grad()
    def calibrate_out(self, target):
        t = target.reshape(-1, target.size(-1)).float()
        rms = t.pow(2).mean(dim=0).sqrt()
        rms = rms.clamp(min=1e-2 * float(rms.median())).clamp(min=1e-8)
        self.out_scale.copy_(rms)
        self.out_set.fill_(True)
        print(f'calibrated branch output: RMS median {float(rms.median()):.4g}, max {float(rms.max()):.4g} '
              f'({float(rms.max() / rms.median()):.1f}x the median)')

    def _buf(self, name, j):
        return {'gates': f'gates{j}', 'gates_fill': f'gates{j}_fill', 'gates_feat': f'gates{j}_feat'}.get(name, f'{name}{j}')

    @staticmethod
    def _put(buf, rows, new):
        if rows == list(range(buf.size(0))):
            return new.to(buf.dtype)
        buf = buf.clone()
        buf[torch.tensor(rows, device=buf.device)] = new.to(buf.dtype)
        return buf

    @torch.no_grad()
    def retain(self, nmda_rows, gate_rows, st1, n_flagged, n_tokens, changed_gates=None):
        # 9B4.1/4.7: gate_rows indexes S_gate (e.g. [0] when shared_gates=True); nmda_rows indexes S (per-stream NMDA).
        # st1: gates (Rg,Gg,K), fill (Rg,Gg), sig (vals (R,Gg,P), idx (R,Gg,P)), pot (R,Gg,P), used (Rg,Gg,K) int32, feat (Rg,Gg,K)
        # n_flagged (Rg,) long; n_tokens int (B*T when shared_gates=True, else T)
        gsc = self.__dict__.get('_gate_sort_cache')
        old_sig = GateSortCache._sig(self.gates1, self.gates1_fill, self.gates1_feat, self.linear1.in_features) if gsc is not None else None
        for j, (gates, fill, sig, pot, used, feat) in ((1, st1),):
            setattr(self, f'gates{j}', self._put(getattr(self, f'gates{j}'), gate_rows, gates))
            setattr(self, f'gates{j}_fill', self._put(getattr(self, f'gates{j}_fill'), gate_rows, fill))
            setattr(self, f'gates{j}_feat', self._put(getattr(self, f'gates{j}_feat'), gate_rows, feat))
        if gsc is not None:
            if changed_gates is not None and gate_rows == list(range(self.n_gate_seq)):
                gsc.mark_dirty(self.gates1, self.gates1_fill, self.gates1_feat, self.linear1.in_features,
                               changed_gates, old_sig=old_sig)
            else:
                gsc.invalidate()
        if not self.training:
            return
        g_ridx = torch.tensor(gate_rows, device=n_flagged.device)
        self.use_flagged = self.use_flagged.index_add(0, g_ridx, n_flagged.to(self.use_flagged.dtype))
        self.use_tokens = self.use_tokens.index_add(0, g_ridx, torch.full_like(g_ridx, n_tokens))
        for j, (gates, fill, sig, pot, used, feat) in ((1, st1),):
            u_buf = getattr(self, f'used{j}')
            if u_buf.dtype == torch.int16:
                u_sum = (u_buf.index_select(0, g_ridx).to(torch.int32) + used.to(torch.int32)).clamp_(max=32767).to(torch.int16)
                setattr(self, f'used{j}', self._put(u_buf, gate_rows, u_sum))
            else:
                setattr(self, f'used{j}', u_buf.index_add(0, g_ridx, used.to(u_buf.dtype)))
        new, born = self._nmda_next(nmda_rows, st1)
        self._nmda_write(nmda_rows, new)
        self._w1_births = (nmda_rows, born[1])

    @torch.no_grad()
    def _nmda_next(self, rows, st1):
        ridx = torch.tensor(rows, device=self.nmda_age1.device)
        new, born = {}, {}
        for j, (gates, fill, sig, pot, used, feat) in ((1, st1),):
            vals, idx, age = (getattr(self, f'nmda_{n}{j}')[ridx] for n in ('vals', 'idx', 'age'))
            R, Gg, Kn = vals.shape
            P = pot.size(-1)
            life = getattr(self, f'interval{j}').repeat(R)
            vals, idx, age, slot = retain_significant(vals.reshape(R * Gg, Kn), idx.reshape(R * Gg, Kn), age.reshape(R * Gg, Kn),
                                                      life, sig[0].reshape(R * Gg, P), sig[1].reshape(R * Gg, P),
                                                      pot.reshape(R * Gg, P))
            new[j] = (vals.view(R, Gg, Kn), idx.view(R, Gg, Kn), age.view(R, Gg, Kn))
            born[j] = slot.view(R, Gg, Kn)
        return new, born

    @torch.no_grad()
    def _apply_births(self, rows, born):
        # 9B4.1/4.7: born (R,Gg,Kn) bool; g is local gated row index 0..Gg-1 (zero-sync Triton kernel on CUDA)
        R, Gg, Kn = born.shape
        lin = self.linear1
        adam_ok = (self.nmda_w1_m is None or (self.nmda_w1_m.is_contiguous()
                                              and self.nmda_w1_v.is_contiguous() and self.nmda_w1_t.is_contiguous()))
        if (born.is_cuda and triton is not None and R > 0 and Gg > 0 and 0 < Kn <= 2048
                and not isinstance(lin.weight, CompactGatedWeight) and lin.weight.is_contiguous()
                and self.nmda_w1.is_contiguous() and self.nmda_idx1.is_contiguous() and lin.donor_init.is_contiguous()
                and adam_ok):
            gat_idx = _row_split(lin.general)[1]
            donor_g = lin.donor[gat_idx]
            rows_t = torch.tensor(rows, dtype=torch.int32, device=born.device)
            has_adam = self.nmda_w1_m is not None
            dummy = self.nmda_w1.detach()
            KP = max(16, triton.next_power_of_2(Kn))
            nw = 1 if KP <= 64 else (2 if KP <= 256 else 4)
            _apply_births_kernel[(R * Gg,)](
                born.to(torch.int8).contiguous(), rows_t, self.nmda_idx1, self.nmda_w1.detach(),
                self.nmda_w1_m if has_adam else dummy, self.nmda_w1_v if has_adam else dummy,
                self.nmda_w1_t if has_adam else dummy,
                lin.weight.detach(), lin.donor_init, gat_idx.contiguous(), donor_g.contiguous(),
                Gg, Kn, lin.in_features, lin.donor_init.size(1), KP=KP, HAS_ADAM=has_adam, num_warps=nw)
            return
        r, g, s = born.nonzero(as_tuple=True)
        if r.numel() == 0:
            return
        sr = torch.tensor(rows, device=born.device)[r]
        f = self.nmda_idx1[sr, g, s]
        self.nmda_w1[sr, g, s] = lin.birth_weight(g, f).to(self.nmda_w1.dtype)
        if self.nmda_w1_m is not None:
            self.nmda_w1_m[sr, g, s] = 0
            self.nmda_w1_v[sr, g, s] = 0
            self.nmda_w1_t[sr, g, s] = 0

    @torch.no_grad()
    def nmda_step(self, lr):
        b1, b2 = nmda_adam_betas
        g, m = self.nmda_w1.grad, self._w1_mask
        if self.nmda_w1_m is None:
            self.reset_nmda_adam()
        if g is not None and m is not None:
            N = self.nmda_w1.numel()
            if (self.nmda_w1.is_cuda and triton is not None and N > 0 and self.nmda_w1.dtype == torch.float32
                    and b1 > 0.0 and b2 > 0.0 and self.nmda_w1.is_contiguous() and self.nmda_w1_m.is_contiguous()
                    and self.nmda_w1_v.is_contiguous() and self.nmda_w1_t.is_contiguous()):
                BLOCK = 1024
                _nmda_adam_kernel[(triton.cdiv(N, BLOCK),)](
                    self.nmda_w1, g.contiguous(), self.nmda_w1_m, self.nmda_w1_v, self.nmda_w1_t,
                    m.to(torch.int8).contiguous(), N, float(lr), float(b1), float(b2),
                    math.log(b1), math.log(b2), float(nmda_adam_eps), BLOCK=BLOCK, num_warps=4)
            else:
                g = torch.where(m, g, 0.0)
                self.nmda_w1_m.copy_(torch.where(m, b1 * self.nmda_w1_m + (1 - b1) * g, self.nmda_w1_m))
                self.nmda_w1_v.copy_(torch.where(m, b2 * self.nmda_w1_v + (1 - b2) * g * g, self.nmda_w1_v))
                self.nmda_w1_t.add_(m.to(torch.int32))
                t = self.nmda_w1_t.clamp(min=1).float()
                upd = (self.nmda_w1_m / (1 - b1 ** t)) / ((self.nmda_w1_v / (1 - b2 ** t)).sqrt() + nmda_adam_eps)
                self.nmda_w1.sub_(torch.where(m, lr * upd, 0.0))
        self._w1_mask = None
        self.nmda_w1.grad = None
        if self._w1_births is not None:
            self._apply_births(*self._w1_births)
            self._w1_births = None

    @torch.no_grad()
    def reset_nmda_adam(self):
        self.nmda_w1_m = torch.zeros_like(self.nmda_w1, dtype=torch.float32)
        self.nmda_w1_v = torch.zeros_like(self.nmda_w1, dtype=torch.float32)
        self.nmda_w1_t = torch.zeros_like(self.nmda_w1, dtype=torch.int32)

    @torch.no_grad()
    def free_nmda_adam(self):
        # 4.6: release nmda_w1 Adam buffers between stages / heal groups (saves ~604 MB/layer VRAM & boundary disk)
        self.nmda_w1_m = self.nmda_w1_v = self.nmda_w1_t = None

    def clear_eval_caches(self):
        # 4.6 / prod-online: drop eval-only sorted-gate / candidate / event / linear2-T caches
        for k in ('_fused_cache', '_cand_cache', '_event_cache'):
            self.linear1.__dict__.pop(k, None)
        if isinstance(self.linear2, SplitOnlineLinear2):
            self.linear2._w2_gat_t_cache = None
        self.__dict__.pop('_w2t', None)

    @torch.no_grad()
    def _nmda_write(self, rows, new):
        for j, ts in new.items():
            for n, t in zip(('vals', 'idx', 'age'), ts):
                setattr(self, f'nmda_{n}{j}', self._put(getattr(self, f'nmda_{n}{j}'), rows, t))

    @torch.no_grad()
    def commit_nmda(self):
        if self._nmda_pending is not None:
            rows, new, born = self._nmda_pending
            self._nmda_write(rows, new)
            self._apply_births(rows, born[1])
            self._nmda_pending = None

    @torch.no_grad()
    def clear_nmda_pending(self):
        # 9B4.1: safety helper so an exception mid-step never leaves _nmda_pending stuck non-None
        self._nmda_pending = None

    @torch.no_grad()
    def commit_ckpt_step(self):
        # 4.6/4.7: commit gate/NMDA/pending updates staged during Pass 1 of a gradient-checkpointed training step
        if self._ckpt_stage is None:
            return
        st = self._ckpt_stage
        self._ckpt_stage = None
        if st.get('pending'):
            self.linear1.pending.extend(st['pending'])
        if st.get('pending_batched'):
            self.linear1._pending_batched.extend(st['pending_batched'])
        self.retain(st['rows'], st['gate_rows'], st['st1'], st['n_flagged'], st['n_tokens'],
                    changed_gates=st.get('changed_gates'))

    @torch.no_grad()
    def clear_ckpt_stage(self):
        # 4.6/4.7: cleanup helper on exception during a gradient-checkpointed training step
        self._ckpt_stage = None
        self._w1_mask = None
        self._w1_births = None
        self._ran_step = None
        self.linear1._last_ckpt_pot = None
        self.linear1._last_ckpt_pending = None
        self.linear1._last_ckpt_pending_batched = None
        self.linear1.pending = []
        self.linear1._pending_batched = []
        gsc = self.__dict__.get('_gate_sort_cache')
        if gsc is not None:
            gsc._in_flight = 0

    @torch.no_grad()
    def enable_frozen_bf16_(self):
        # 9B4.1: convert frozen branch's dense linear weights to bfloat16 (tensor-core GEMMs & VRAM savings)
        if self.training:
            raise RuntimeError('enable_frozen_bf16_ is for frozen layers only')
        freed = self.linear1.enable_frozen_bf16_()
        old2 = self.linear2.weight.numel() * self.linear2.weight.element_size()
        self.linear2.weight = nn.Parameter(self.linear2.weight.detach().to(torch.bfloat16).contiguous(), requires_grad=False)
        if self.linear2.bias is not None:
            old2 += self.linear2.bias.numel() * self.linear2.bias.element_size()
            self.linear2.bias = nn.Parameter(self.linear2.bias.detach().to(torch.bfloat16).contiguous(), requires_grad=False)
        new2 = self.linear2.weight.numel() * self.linear2.weight.element_size() + (
            self.linear2.bias.numel() * self.linear2.bias.element_size() if self.linear2.bias is not None else 0)
        self.__dict__.pop('_w2t', None)
        return freed + (old2 - new2)

    @torch.no_grad()
    def load_from_legacy_state_dict(self, sd):
        # 9B4.1: migrate a legacy '9B3.8w-1h' state_dict (full G=2*inter rows, S=batch_size gates, fp32/int64) into 9B4.1
        general = sd['linear1.general']
        gat_idx = (~general).nonzero().squeeze(1)
        new_sd = {}
        for k, v in sd.items():
            if k == 'linear1.donor_init':
                new_sd[k] = pack_donor_init(v.index_select(0, gat_idx))
            elif k in ('nmda_vals1', 'nmda_idx1', 'nmda_age1', 'nmda_w1'):
                t = v.index_select(1, gat_idx)
                dst = getattr(self, k)
                if dst.dtype == torch.uint8:
                    t = t.clamp(0, 255)
                elif dst.dtype == torch.int16:
                    t = t.clamp(-32768, 32767)
                new_sd[k] = t.to(dst.dtype)
            elif k == 'interval1':
                new_sd[k] = v.index_select(0, gat_idx).to(self.interval1.dtype)
            elif k in ('gates1', 'gates1_fill', 'gates1_feat', 'used1', 'dep_count1', 'dep_theta_s1', 'dep_theta_l1', 'dep_thr1'):
                t = v.index_select(1, gat_idx)
                if self.shared_gates:
                    t = t[:1] # row 0 -> single shared gate bank
                dst = getattr(self, k)
                if dst.dtype == torch.int16:
                    t = t.clamp(-32768, 32767)
                elif dst.dtype == torch.float16:
                    t = t.clamp(-65504.0, 65504.0)
                new_sd[k] = t.to(dst.dtype)
            elif k in ('use_flagged', 'use_tokens', 'rows_init'):
                t = v[:1] if self.shared_gates else v
                new_sd[k] = t.to(getattr(self, k).dtype)
            else:
                new_sd[k] = v
        if 'linear1.pot_cand_len' not in new_sd:
            new_sd['linear1.pot_cand_len'] = self.linear1.pot_cand_len
        self.load_state_dict(new_sd)
        gsc = self.__dict__.get('_gate_sort_cache')
        if gsc is not None:
            gsc.invalidate()
        for k_c in ('_pot_cand', '_pot_cand_stale', '_pot_donors', '_cand_max', '_pot_cand_aux_cache'):
            self.linear1.__dict__.pop(k_c, None)

    def forward(self, x_raw, q, k, scaling, beta=None, g=None):
        ckpt_phase = None
        ckpt_pot_cache = None
        ckpt_active_packed = None
        if self.training:
            if self.ckpt_mode:
                if self.step_id is None:
                    raise RuntimeError('GatedBranch: ckpt_mode requires step_id to be set on every training step')
                if self._ran_step != self.step_id:
                    if self._ckpt_stage is not None:
                        raise RuntimeError('GatedBranch: previous checkpointed step was not committed (call commit_ckpt_step)')
                    ckpt_phase = 'stage'
                    self._ran_step = self.step_id
                else:
                    if self._ckpt_stage is None or self._ckpt_stage['replayed']:
                        raise RuntimeError('GatedBranch: checkpointed layer ran more than twice in one training step')
                    ckpt_phase = 'replay'
                    ckpt_pot_cache = self._ckpt_stage.pop('pot_cache')
                    ckpt_active_packed = self._ckpt_stage.pop('active_packed', None)
                    self._ckpt_stage['replayed'] = True
            else:
                if self.step_id is not None and self._ran_step == self.step_id:
                    raise RuntimeError('the grafted layer ran twice in one training step (is it gradient-checkpointed?); '
                                       'its gate updates would be applied twice')
                self._ran_step = self.step_id
        if not self.__dict__.get('_scale_seen'):
            if not bool(self.scale_set):
                self.calibrate(x_raw)
            self.__dict__['_scale_seen'] = True
        B, T, _ = x_raw.shape
        rows = list(range(B)) if self.state_rows is None else list(self.state_rows)
        if len(rows) != B or len(set(rows)) != B or min(rows) < 0 or max(rows) >= self.n_seq:
            raise ValueError(f'{B} sequences but state rows {rows} (the branch holds {self.n_seq} rows)')
        # 9B4.1: healing grad_ckpt dedup — skip duplicate potentiation search if _nmda_pending already exists for this step
        live = self.nmda_live and not self.training and self._nmda_pending is None
        if self.dexat.stream is not None and (self.training or live or torch.is_grad_enabled()):
            raise RuntimeError('GatedBranch: DEXAT streaming (KV-cached generation) is for no-grad eval forwards only')
        tap_all = self.dexat(q, k, scaling, beta=beta, g=g)
        x = x_raw.float() / self.in_scale
        if self.training and self._w1_mask is not None and ckpt_phase != 'replay':
            raise RuntimeError('a training forward ran before nmda_step applied the last one (call branch.nmda_step '
                               'after every optimizer step)')
        if self.training and self._w1_births is not None and ckpt_phase != 'replay':
            with torch.no_grad():
                self._apply_births(*self._w1_births)
            self._w1_births = None
        ridx = torch.tensor(rows, device=x.device)
        all_rows = (rows == list(range(self.n_seq)))
        nv, na = (self.nmda_vals1, self.nmda_age1) if all_rows else (self.nmda_vals1[ridx], self.nmda_age1[ridx]) # (R,Gg,Kn)
        w1 = self.nmda_w1 if all_rows else self.nmda_w1[ridx]
        ret_all = nmda_retained_sum(w1, nv, na) # (R,Gg)
        masking = unit_sparse and not self.mask_off
        frac = resolve_unit_active_frac(self) if masking else None
        decode = (masking and decode_sparse and not self.training and not torch.is_grad_enabled() and T <= decode_max_tokens
                  and unit_rank != 'h' and frac is not None)
        if not self.training:
            self.decode_calls[0] += int(decode)
            self.decode_calls[1] += 1
        unit_general = self.linear1.general[:self.inter]
        gat_idx = _row_split(self.linear1.general)[1]

        if self.shared_gates:
            # 9B4.1: batched forward over all B sequences sharing gates1[0] (1 sort, 1 event-index build, 1 kernel launch)
            init = 0 not in self._rows_ready and not bool(self.rows_init[0])
            if ckpt_phase is not None and init:
                raise RuntimeError('GatedBranch: cannot run checkpointed training before gate initialization')
            self.linear1._decode_select = (lambda gg, c2: unit_select(gg, c2, self._unit_general(), frac)) if decode and not init else None
            try:
                out1, g1, f1, sig1, pot1, u1, ft1 = self.linear1(
                    x, tap_all, self.gates1[0], self.gates1_fill[0],
                    (self.nmda_vals1[ridx], self.nmda_idx1[ridx], self.nmda_age1[ridx]),
                    (self.dep_count1[0], self.dep_theta_s1[0], self.dep_theta_l1[0]),
                    self.gates1_feat[0], init=init, nmda_live=live, retained=ret_all,
                    ckpt_phase=ckpt_phase, ckpt_pot=ckpt_pot_cache)
            finally:
                self.linear1._decode_select = None
            g, u = out1.split(self.inter, dim=-1) # (B,T,inter)
            h = F.silu(g) * u
            active_all = None
            if masking:
                ug = self._unit_general()
                cnt = self.linear1.last_open_cnt.view(B, T, -1)
                self.linear1.last_open_cnt = None
                dec_a = self.linear1.last_decode_active
                active_all = (dec_a.view(B, T, -1) if dec_a is not None
                              else unit_select(g.reshape(B * T, -1), cnt.reshape(B * T, -1), ug, frac,
                                               h=h.reshape(B * T, -1)).view(B, T, -1))
                if not self.training:
                    unit_cnt_all = cnt[:, :, :self.inter].int() + cnt[:, :, self.inter:].int()
                    uc_last = unit_cnt_all[-1]
                    score_last = {'h': lambda: h[-1].detach().abs(), 'gate': lambda: F.silu(g[-1].detach()).abs(),
                                  'count': lambda: uc_last.float()}[unit_rank]()
                    self.last_unit_cnt, self.last_score = uc_last, score_last
                    self.last_active, self.last_h = active_all[-1].detach(), h[-1].detach()
                    if self.sparse_diag is not None and dec_a is None:
                        for b_i in range(B):
                            self.sparse_diag.update(h[b_i], unit_cnt_all[b_i], active_all[b_i],
                                                    ug if unit_scope == 'gated' else None)
                h = h * active_all
                if ckpt_phase != 'replay':
                    with torch.no_grad():
                        comp = ~ug if unit_scope == 'gated' else torch.ones_like(ug)
                        st = torch.stack([(active_all & comp).sum(), comp.sum() * (B * T)]).double()
                        self.active_stats = st if self.active_stats is None else self.active_stats + st
            ret_any_t = None
            if self.training:
                with torch.no_grad():
                    rt = self.linear1.last_retain_tok # (B,T,Gg)
                    if ckpt_phase != 'replay':
                        if masking:
                            act_g = torch.cat([active_all, active_all], dim=-1).index_select(-1, gat_idx)
                            rt = rt & act_g
                        ret_any_t = rt.any(dim=1) # (B,Gg)
                    self.linear1.last_retain_tok = rt = None
            if self.collect_diag and ckpt_phase != 'replay':
                with torch.no_grad():
                    h2 = h.detach().pow(2)
                    st = torch.stack([(h2 * ~unit_general).sum(), h2.sum()]).double()
                    self.energy_stats = st if self.energy_stats is None else self.energy_stats + st
            h = h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            if self.ablate_gated:
                h = h * unit_general
            H_cat = h
            A_cat = active_all.reshape(B * T, self.inter) if active_all is not None else None
            if ckpt_phase != 'replay':
                u1_store = u1.clamp(max=32767).to(torch.int16) if (ckpt_phase == 'stage' and self.used1.dtype == torch.int16) else u1
                st1 = (g1.unsqueeze(0).detach(), f1.unsqueeze(0), sig1, pot1, u1_store.unsqueeze(0), ft1.unsqueeze(0))
                gate_rows = [0]
                if self.training and torch.is_grad_enabled():
                    mask = torch.zeros(self.nmda_w1.shape, dtype=torch.bool, device=x.device)
                    mask[ridx] = (na > 0) & (nv != 0) & ret_any_t[:, :, None]
                    self._w1_mask = mask
                if ckpt_phase == 'stage':
                    self._ckpt_stage = dict(
                        rows=rows, gate_rows=gate_rows, st1=st1,
                        n_flagged=tap_all.flagged.sum().unsqueeze(0), n_tokens=B * T,
                        pending=self.linear1._last_ckpt_pending, pot_cache=self.linear1._last_ckpt_pot,
                        replayed=False)
                    self.linear1._last_ckpt_pot = None
                    self.linear1._last_ckpt_pending = None
                elif self.training or init:
                    self.retain(rows, gate_rows, st1, tap_all.flagged.sum().unsqueeze(0), B * T)
                if live:
                    self._nmda_pending = (rows, *self._nmda_next(rows, st1))
                if init:
                    self.rows_init[0] = True
                    self._rows_ready.add(0)
        else:
            # 4.5/4.6: Per-stream gates (shared_gates=False) with hoisted stream-independent work:
            # 1x dense general GEMM, 1x gated weight slice, 1x batched tap.context, 1x batched candidate search, 1x unit_select.
            if decode:
                hs, res1, ret_any, actives = [], [], [], []
                for i, r in enumerate(rows):
                    init = r not in self._rows_ready and not bool(self.rows_init[r])
                    tap = tap_all.row(i)
                    self.linear1._decode_select = (lambda gg, c2: unit_select(gg, c2, self._unit_general(), frac)) if not init else None
                    try:
                        out1, g1, f1, sig1, pot1, u1, ft1 = self.linear1(
                            x[i:i + 1], tap, self.gates1[r], self.gates1_fill[r],
                            (self.nmda_vals1[r:r + 1], self.nmda_idx1[r:r + 1], self.nmda_age1[r:r + 1]),
                            (self.dep_count1[r], self.dep_theta_s1[r], self.dep_theta_l1[r]),
                            self.gates1_feat[r], init=init, nmda_live=live, retained=ret_all[i:i + 1])
                    finally:
                        self.linear1._decode_select = None
                    g, u = out1.split(self.inter, dim=-1)
                    h = F.silu(g) * u
                    if masking:
                        ug = self._unit_general()
                        cnt = self.linear1.last_open_cnt.view(T, -1)
                        self.linear1.last_open_cnt = None
                        dec_a = self.linear1.last_decode_active
                        active = (dec_a.view(1, T, -1) if dec_a is not None else unit_select(g[0], cnt, ug, frac, h=h[0])[None])
                        if not self.training:
                            unit_cnt = cnt[:, :self.inter].int() + cnt[:, self.inter:].int()
                            score = {'h': lambda: h[0].detach().abs(), 'gate': lambda: F.silu(g[0].detach()).abs(),
                                     'count': lambda: unit_cnt.float()}[unit_rank]()
                            self.last_unit_cnt, self.last_score = unit_cnt, score
                            self.last_active, self.last_h = active[0].detach(), h[0].detach()
                            if self.sparse_diag is not None and dec_a is None:
                                self.sparse_diag.update(h[0], unit_cnt, active[0], ug if unit_scope == 'gated' else None)
                        h = h * active
                        actives.append(active[0])
                        with torch.no_grad():
                            comp = ~ug if unit_scope == 'gated' else torch.ones_like(ug)
                            st = torch.stack([(active & comp).sum(), comp.sum() * T]).double()
                            self.active_stats = st if self.active_stats is None else self.active_stats + st
                    if self.collect_diag:
                        with torch.no_grad():
                            h2 = h.detach().pow(2)
                            st = torch.stack([(h2 * ~unit_general).sum(), h2.sum()]).double()
                            self.energy_stats = st if self.energy_stats is None else self.energy_stats + st
                    h = h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                    if self.ablate_gated:
                        h = h * unit_general
                    hs.append(h)
                    res1.append((g1, f1, (sig1[0][0], sig1[1][0]), pot1[0], u1, ft1))
                H_cat = torch.cat(hs, dim=0)
                A_cat = torch.cat(actives, dim=0) if actives else None
                ret_any_t = None
                stage_pot_list = None
                stage_pending = []
            else:
                gen_idx, _ = _row_split(self.linear1.general)
                Gg = self.linear1.n_gated
                init_flags = [r not in self._rows_ready and not bool(self.rows_init[r]) for r in rows]
                if ckpt_phase is not None and any(init_flags):
                    raise RuntimeError('GatedBranch: cannot run checkpointed training before gate initialization')
                dense_all = _dense_linear_rows(x.reshape(B * T, self.linear1.in_features), self.linear1.weight, gen_idx).view(B, T, gen_idx.numel())
                grad_on = torch.is_grad_enabled() and (x.requires_grad or getattr(self.linear1.weight, 'requires_grad', False))
                if isinstance(self.linear1.weight, SplitOnlineWeight):
                    w_gat_pre = self.linear1.weight_gat
                else:
                    w_gat_pre = (self.linear1.weight.index_select(0, gat_idx)
                                 if (not isinstance(self.linear1.weight, CompactGatedWeight) and (self.training or grad_on)) else None)
                kern = gated_kernel if (self.training or frozen_gated_kernel is None) else frozen_gated_kernel
                full_rows = (rows == list(range(self.n_seq)))
                gates_S = self.gates1 if full_rows else self.gates1[ridx]
                fill_S = self.gates1_fill if full_rows else self.gates1_fill[ridx]
                feat_S = self.gates1_feat if full_rows else self.gates1_feat[ridx]
                use_batched = (kern == 'fused' and not any(init_flags)
                               and not isinstance(self.linear1.weight, CompactGatedWeight)
                               and fused_ok(x, gates_S))
                if use_batched:
                    # 4.7: single batched multi-stream forward (eliminates 8-iter Python loop, 930k update_gates launches,
                    # redundant gate sorts via persistent dirty-tracked GateSortCache, and replay unit_select).
                    I_in = self.linear1.in_features
                    K_g = gates_S.size(-1)
                    gsc = self.__dict__.get('_gate_sort_cache')
                    if gsc is not None:
                        gv_s_all, fs_s_all, ord_s_all, fill_s_all, sv_all, ms_all = gsc.ensure(
                            self.gates1, self.gates1_fill, self.gates1_feat, I_in)
                        if full_rows:
                            sorted_plan_all = (gv_s_all, fs_s_all, ord_s_all, fill_s_all, sv_all, ms_all)
                        else:
                            sorted_plan_all = tuple(t.index_select(0, ridx).contiguous()
                                                    for t in (gv_s_all, fs_s_all, ord_s_all, fill_s_all, sv_all, ms_all))
                    else:
                        R_b = B * Gg
                        gi_flat = gate_slots_inf(gates_S.reshape(R_b, K_g), fill_S.reshape(R_b))
                        gv_u, fs_u, ord_u, fl_u = _sorted_gate_plan(gi_flat, feat_S.reshape(R_b, K_g), I_in)
                        sv_u, sidx = torch.sort(gi_flat, dim=1, stable=True)
                        new_r = torch.ones_like(sv_u, dtype=torch.bool)
                        new_r[:, 1:] = sv_u[:, 1:] != sv_u[:, :-1]
                        rid = new_r.long().cumsum(dim=1) - 1
                        ms_dt = torch.int16 if K_g < 32767 else torch.int32
                        ms_u = torch.full_like(sidx, K_g).scatter_reduce_(1, rid, sidx, reduce='amin').gather(1, rid).to(ms_dt).contiguous()
                        sorted_plan_all = (gv_u.view(B, Gg, K_g), fs_u.view(B, Gg, K_g), ord_u.view(B, Gg, K_g),
                                           fl_u.view(B, Gg), sv_u.contiguous().view(B, Gg, K_g), ms_u.view(B, Gg, K_g))
                    dc_S = self.dep_count1 if full_rows else self.dep_count1[ridx]
                    ts_S = self.dep_theta_s1 if full_rows else self.dep_theta_s1[ridx]
                    tl_S = self.dep_theta_l1 if full_rows else self.dep_theta_l1[ridx]
                    nmda_st = (nv, self.nmda_idx1 if full_rows else self.nmda_idx1[ridx], na)
                    need_cnt_b = masking and not (ckpt_phase == 'replay' and ckpt_active_packed is not None)
                    out1, g_new, f_new, sig_new, pot_new, u_new, ft_new, changed_gates, cnt = self.linear1.forward_batched(
                        x, tap_all, gates_S, fill_S, nmda_st, (dc_S, ts_S, tl_S), feat_S,
                        sorted_plan_all, nmda_live=live, retained=ret_all, dense_all=dense_all, w_gat_pre=w_gat_pre,
                        ckpt_phase=ckpt_phase, ckpt_pot=ckpt_pot_cache, want_cnt=need_cnt_b,
                        cache_attn_probs=bool(self._cache_attn_probs and ckpt_phase is None),
                        gsc=(gsc if (full_rows and ckpt_phase != 'replay') else None))
                    g, u = out1.split(self.inter, dim=-1)
                    h = F.silu(g) * u
                    active_all = None
                    if masking:
                        ug = self._unit_general()
                        if ckpt_phase == 'replay' and ckpt_active_packed is not None:
                            active_all = unpack_bool_mask(*ckpt_active_packed)
                        else:
                            active_all = unit_select(g.reshape(B * T, -1), cnt.reshape(B * T, -1), ug, frac,
                                                     h=h.reshape(B * T, -1)).view(B, T, -1)
                            if not self.training:
                                unit_cnt_all = cnt[:, :, :self.inter].int() + cnt[:, :, self.inter:].int()
                                uc_last = unit_cnt_all[-1]
                                score_last = {'h': lambda: h[-1].detach().abs(), 'gate': lambda: F.silu(g[-1].detach()).abs(),
                                              'count': lambda: uc_last.float()}[unit_rank]()
                                self.last_unit_cnt, self.last_score = uc_last, score_last
                                self.last_active, self.last_h = active_all[-1].detach(), h[-1].detach()
                                if self.sparse_diag is not None:
                                    for b_i in range(B):
                                        self.sparse_diag.update(h[b_i], unit_cnt_all[b_i], active_all[b_i],
                                                                ug if unit_scope == 'gated' else None)
                        h = h * active_all
                        if ckpt_phase != 'replay':
                            with torch.no_grad():
                                comp = ~ug if unit_scope == 'gated' else torch.ones_like(ug)
                                st = torch.stack([(active_all & comp).sum(), comp.sum() * (B * T)]).double()
                                self.active_stats = st if self.active_stats is None else self.active_stats + st
                    ret_any_t = None
                    if self.training:
                        if ckpt_phase != 'replay':
                            with torch.no_grad():
                                rt = self.linear1.last_retain_tok # (B,T,Gg)
                                if masking:
                                    act_g = torch.cat([active_all, active_all], dim=-1).index_select(-1, gat_idx)
                                    rt = rt & act_g
                                ret_any_t = rt.any(dim=1) # (B,Gg)
                        self.linear1.last_retain_tok = None
                    if self.collect_diag and ckpt_phase != 'replay':
                        with torch.no_grad():
                            h2 = h.detach().pow(2)
                            st = torch.stack([(h2 * ~unit_general).sum(), h2.sum()]).double()
                            self.energy_stats = st if self.energy_stats is None else self.energy_stats + st
                    h = h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                    if self.ablate_gated:
                        h = h * unit_general
                    H_cat = h
                    A_cat = active_all.reshape(B * T, self.inter) if active_all is not None else None
                    if ckpt_phase != 'replay':
                        u_store = u_new.clamp(max=32767).to(torch.int16) if (ckpt_phase == 'stage' and self.used1.dtype == torch.int16) else u_new
                        st1 = (g_new.detach(), f_new, sig_new, pot_new, u_store, ft_new)
                        if self.training and torch.is_grad_enabled():
                            mask = torch.zeros(self.nmda_w1.shape, dtype=torch.bool, device=x.device)
                            mask[ridx] = (na > 0) & (nv != 0) & ret_any_t[:, :, None]
                            self._w1_mask = mask
                        if ckpt_phase == 'stage':
                            self._ckpt_stage = dict(
                                rows=rows, gate_rows=rows, st1=st1,
                                n_flagged=tap_all.flagged.sum(dim=1), n_tokens=T,
                                pending=[], pending_batched=self.linear1._last_ckpt_pending_batched,
                                pot_cache=self.linear1._last_ckpt_pot,
                                changed_gates=changed_gates,
                                active_packed=pack_bool_mask(active_all) if masking else None,
                                replayed=False)
                            self.linear1._last_ckpt_pot = None
                            self.linear1._last_ckpt_pending_batched = None
                        else:
                            if self.training:
                                self.retain(rows, rows, st1, tap_all.flagged.sum(dim=1), T, changed_gates=changed_gates)
                            if live:
                                self._nmda_pending = (rows, *self._nmda_next(rows, st1))
                else:
                    ctx_packs = None
                    pot_matches = None
                    if (self.training or live) and Gg > 0:
                        has_flag_all = bool(tap_all.flagged.any())
                        if not has_flag_all:
                            ctx_packs = [False] * B
                        else:
                            act_b_all, act_t_all = tap_all.flagged.nonzero(as_tuple=True)
                            if self.training:
                                ctx_all = tap_all.context(x, act_b_all, act_t_all,
                                                          cache_probs=bool(self._cache_attn_probs and ckpt_phase is None))
                            else:
                                with torch.no_grad():
                                    ctx_all = tap_all.context(x, act_b_all, act_t_all)
                            in_a_all = x.detach()[act_b_all, act_t_all]
                            next_a_all = x.detach()[act_b_all, (act_t_all + 1).clamp(max=T - 1)] if (self.training and ckpt_phase != 'replay') else None
                            counts = torch.bincount(act_b_all, minlength=B).tolist()
                            seq_off = [0]
                            for c in counts:
                                seq_off.append(seq_off[-1] + c)
                            ctx_packs = []
                            for i in range(B):
                                s0, s1 = seq_off[i], seq_off[i + 1]
                                if s0 == s1:
                                    ctx_packs.append(False)
                                else:
                                    zb = torch.zeros(s1 - s0, dtype=act_b_all.dtype, device=x.device)
                                    ctx_packs.append((zb, act_t_all[s0:s1], ctx_all[s0:s1], in_a_all[s0:s1],
                                                      next_a_all[s0:s1] if next_a_all is not None else None))
                            if B > 1 and not any(init_flags) and ckpt_phase != 'replay':
                                with torch.no_grad():
                                    _, cand = self.linear1.pot_candidates()
                                    cand_len_i32, _ = self.linear1._pot_cand_aux()
                                    ccache = (self.linear1.__dict__.setdefault('_cand_cache', {})
                                              if (live and not self.training and full_rows) else None)
                                    slot_all, near_all = nearest_gate_tokens_cand_batched(
                                        gates_S, fill_S, ctx_all.detach(), seq_off, cand, cand_cache=ccache, cand_len=cand_len_i32)
                                    pot_matches = [
                                        None if seq_off[i] == seq_off[i + 1]
                                        else (slot_all[seq_off[i]:seq_off[i + 1]].unsqueeze(0),
                                              near_all[seq_off[i]:seq_off[i + 1]].unsqueeze(0))
                                        for i in range(B)
                                    ]
                    out1_parts, cnt_parts, rt_parts, res1 = [], [], [], []
                    stage_pot_list = [] if ckpt_phase == 'stage' else None
                    stage_pending = []
                    for i, r in enumerate(rows):
                        tap = tap_all.row(i)
                        out1_i, g1, f1, sig1, pot1, u1, ft1 = self.linear1(
                            x[i:i + 1], tap, self.gates1[r], self.gates1_fill[r],
                            (self.nmda_vals1[r:r + 1], self.nmda_idx1[r:r + 1], self.nmda_age1[r:r + 1]),
                            (self.dep_count1[r], self.dep_theta_s1[r], self.dep_theta_l1[r]),
                            self.gates1_feat[r], init=init_flags[i], nmda_live=live, retained=ret_all[i:i + 1],
                            dense_pre=dense_all[i:i + 1], w_gat_pre=w_gat_pre,
                            ctx_pack=None if ctx_packs is None else ctx_packs[i],
                            pot_match_pre=None if pot_matches is None else pot_matches[i],
                            ckpt_phase=ckpt_phase, ckpt_pot=None if ckpt_pot_cache is None else ckpt_pot_cache[i])
                        out1_parts.append(out1_i)
                        if masking:
                            cnt_parts.append(self.linear1.last_open_cnt.view(1, T, -1))
                        if self.training:
                            if ckpt_phase != 'replay':
                                rt_parts.append(self.linear1.last_retain_tok)
                            self.linear1.last_retain_tok = None
                        if ckpt_phase == 'stage':
                            stage_pot_list.append(self.linear1._last_ckpt_pot)
                            stage_pending.extend(self.linear1._last_ckpt_pending)
                            self.linear1._last_ckpt_pot = None
                            self.linear1._last_ckpt_pending = None
                        if ckpt_phase != 'replay':
                            u1_s = u1.clamp(max=32767).to(torch.int16) if (ckpt_phase == 'stage' and self.used1.dtype == torch.int16) else u1
                            res1.append((g1, f1, (sig1[0][0], sig1[1][0]), pot1[0], u1_s, ft1))
                    out1 = torch.cat(out1_parts, dim=0) # (B,T,2*inter)
                    del out1_parts
                    g, u = out1.split(self.inter, dim=-1)
                    h = F.silu(g) * u
                    active_all = None
                    if masking:
                        ug = self._unit_general()
                        cnt = torch.cat(cnt_parts, dim=0) # (B,T,2*inter)
                        del cnt_parts
                        self.linear1.last_open_cnt = None
                        if ckpt_phase == 'replay' and ckpt_active_packed is not None:
                            active_all = unpack_bool_mask(*ckpt_active_packed)
                        else:
                            active_all = unit_select(g.reshape(B * T, -1), cnt.reshape(B * T, -1), ug, frac,
                                                     h=h.reshape(B * T, -1)).view(B, T, -1)
                        if not self.training:
                            unit_cnt_all = cnt[:, :, :self.inter].int() + cnt[:, :, self.inter:].int()
                            uc_last = unit_cnt_all[-1]
                            score_last = {'h': lambda: h[-1].detach().abs(), 'gate': lambda: F.silu(g[-1].detach()).abs(),
                                          'count': lambda: uc_last.float()}[unit_rank]()
                            self.last_unit_cnt, self.last_score = uc_last, score_last
                            self.last_active, self.last_h = active_all[-1].detach(), h[-1].detach()
                            if self.sparse_diag is not None:
                                for b_i in range(B):
                                    self.sparse_diag.update(h[b_i], unit_cnt_all[b_i], active_all[b_i],
                                                            ug if unit_scope == 'gated' else None)
                        h = h * active_all
                        if ckpt_phase != 'replay':
                            with torch.no_grad():
                                comp = ~ug if unit_scope == 'gated' else torch.ones_like(ug)
                                st = torch.stack([(active_all & comp).sum(), comp.sum() * (B * T)]).double()
                                self.active_stats = st if self.active_stats is None else self.active_stats + st
                    ret_any_t = None
                    if self.training and ckpt_phase != 'replay':
                        with torch.no_grad():
                            rt = torch.cat(rt_parts, dim=0) # (B,T,Gg)
                            if masking:
                                act_g = torch.cat([active_all, active_all], dim=-1).index_select(-1, gat_idx)
                                rt = rt & act_g
                            ret_any_t = rt.any(dim=1) # (B,Gg)
                            rt = None
                    if self.collect_diag and ckpt_phase != 'replay':
                        with torch.no_grad():
                            h2 = h.detach().pow(2)
                            st = torch.stack([(h2 * ~unit_general).sum(), h2.sum()]).double()
                            self.energy_stats = st if self.energy_stats is None else self.energy_stats + st
                    h = h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                    if self.ablate_gated:
                        h = h * unit_general
                    H_cat = h
                    A_cat = active_all.reshape(B * T, self.inter) if active_all is not None else None
                    if ckpt_phase != 'replay':
                        def stack(res):
                            g_s, f_s, sig_s, pot_s, u_s, ft_s = zip(*res)
                            return (torch.stack(g_s).detach(), torch.stack(f_s),
                                    (torch.stack([s[0] for s in sig_s]), torch.stack([s[1] for s in sig_s])),
                                    torch.stack(pot_s), torch.stack(u_s), torch.stack(ft_s))
                        st1 = stack(res1)
                        if self.training and torch.is_grad_enabled():
                            mask = torch.zeros(self.nmda_w1.shape, dtype=torch.bool, device=x.device)
                            mask[ridx] = (na > 0) & (nv != 0) & ret_any_t[:, :, None]
                            self._w1_mask = mask
                        if ckpt_phase == 'stage':
                            self._ckpt_stage = dict(
                                rows=rows, gate_rows=rows, st1=st1,
                                n_flagged=tap_all.flagged.sum(dim=1), n_tokens=T,
                                pending=stage_pending, pot_cache=stage_pot_list,
                                active_packed=pack_bool_mask(active_all) if masking else None,
                                replayed=False)
                        else:
                            new_rows = any(r not in self._rows_ready for r in rows)
                            if self.training or new_rows:
                                self.retain(rows, rows, st1, tap_all.flagged.sum(dim=1), T)
                            if live:
                                self._nmda_pending = (rows, *self._nmda_next(rows, st1))
                            for r in rows:
                                if r not in self._rows_ready:
                                    self.rows_init[r] = True
                                    self._rows_ready.add(r)
            if decode and ckpt_phase != 'replay':
                def stack(res):
                    g_s, f_s, sig_s, pot_s, u_s, ft_s = zip(*res)
                    return (torch.stack(g_s).detach(), torch.stack(f_s),
                            (torch.stack([s[0] for s in sig_s]), torch.stack([s[1] for s in sig_s])),
                            torch.stack(pot_s), torch.stack(u_s), torch.stack(ft_s))
                st1 = stack(res1)
                new_rows = any(r not in self._rows_ready for r in rows)
                if self.training or new_rows:
                    self.retain(rows, rows, st1, tap_all.flagged.sum(dim=1), T)
                if live:
                    self._nmda_pending = (rows, *self._nmda_next(rows, st1))
                for r in rows:
                    if r not in self._rows_ready:
                        self.rows_init[r] = True
                        self._rows_ready.add(r)

        if decode:
            H = H_cat.reshape(B * T, self.inter)
            return embedding_bag_linear2(H, A_cat, self.linear2, linear2_t(self)).view(B, T, -1) * self.out_scale
        if isinstance(self.linear2, SplitOnlineLinear2):
            return self.linear2(H_cat).float() * self.out_scale
        if masking and sparse_linear2:
            H = H_cat.reshape(B * T, self.inter)
            dense_units = self._unit_general() if unit_scope == 'gated' else self._no_units()
            y = block_dispatch_linear2(H, A_cat, self.linear2, dense_units, sparse_block)
            return y.view(B, T, -1) * self.out_scale
        w2_dt = self.linear2.weight.dtype
        if w2_dt == torch.float32 and branch_matmul_precision == 'bf16' and H_cat.is_cuda:
            b2 = None if self.linear2.bias is None else self.linear2.bias.to(torch.bfloat16)
            return F.linear(H_cat.to(torch.bfloat16), self.linear2.weight.to(torch.bfloat16), b2).float() * self.out_scale
        H_in = H_cat.to(w2_dt) if H_cat.dtype != w2_dt else H_cat
        return self.linear2(H_in).float() * self.out_scale

    @torch.no_grad()
    def compact_frozen_(self):
        if not bool(self.rows_init.all()):
            raise RuntimeError('compact_frozen_: some gate-state rows were never initialised')
        gsc = self.__dict__.get('_gate_sort_cache')
        if gsc is not None:
            gsc.clear()
        return self.linear1.compact_(self.gates1_fill, self.gates1_feat, self.nmda_idx1, self.nmda_age1)

    def _unit_general(self):
        g = self.linear1.general
        hit = self.__dict__.get('_ug')
        if hit is None or hit[0] != (g.device, g._version, g.data_ptr()):
            hit = ((g.device, g._version, g.data_ptr()), g[:self.inter].clone())
            self.__dict__['_ug'] = hit
        return hit[1]

    def _no_units(self):
        ug = self._unit_general()
        hit = self.__dict__.get('_nu')
        if hit is None or hit.device != ug.device:
            hit = torch.zeros_like(ug)
            self.__dict__['_nu'] = hit
        return hit

    def active_report(self):
        st, self.active_stats = self.active_stats, None
        return None if st is None else float(st[0] / st[1].clamp(min=1))

    @torch.no_grad()
    def update_gates(self):
        # v11 / 9B4.1: gated-only (Sg, Gg, K) depreciation
        self.linear1.apply_donor_weights()
        self.count += 1
        if self.count < gate_update_interval:
            return
        self.count = 0
        need = use_required(self.use_flagged, self.use_tokens, gate_update_interval) # (Sg,)
        need = need[:, None, None] if torch.is_tensor(need) else need
        Sg = self.n_gate_seq
        for j, lin in ((1, self.linear1),):
            Gg = lin.n_gated
            if Gg == 0:
                continue
            gsc = self.__dict__.get('_gate_sort_cache')
            old_fill = getattr(self, f'gates{j}_fill')
            old_sig = GateSortCache._sig(self.gates1, self.gates1_fill, self.gates1_feat, lin.in_features) if gsc is not None else None
            used = getattr(self, f'used{j}').float() >= need # (Sg,Gg,K)
            prot = self.__dict__.get('_protect_slots_mask')
            if prot is not None and prot.shape == used.shape:
                used = used | prot.to(device=used.device, dtype=torch.bool)
            flat = lambda name: getattr(self, self._buf(name, j)).reshape(Sg * Gg, -1)
            params = [p.repeat(Sg) for p in lin.dexat_params_gated()]
            # Option 3: compute exact compaction order before depreciate() so slot_protect_score stays aligned with slots
            sps = self.__dict__.get('_buffers', {}).get('slot_protect_score') if j == 1 else None
            sps_order = None
            if sps is not None and sps.shape == used.shape:
                K_sp = sps.size(-1)
                f_old = old_fill.reshape(Sg * Gg).long()
                u_flat = used.reshape(Sg * Gg, K_sp)
                dc_old = flat('dep_count')
                dc_max = 32767 if dc_old.dtype == torch.int16 else (1 << 30)
                slot_ar = torch.arange(K_sp, device=sps.device)[None, :]
                occ_sp = slot_ar < f_old[:, None]
                dc_sp = torch.where(u_flat, torch.zeros(dc_old.shape, dtype=torch.int32, device=sps.device),
                                    dc_old.to(torch.int32) + 1).clamp_(max=dc_max)
                exp_sp = (dc_sp.float() >= flat('dep_thr').float()) & ~u_flat & occ_sp
                keep_sp = occ_sp & ~exp_sp
                newest_sp = f_old[:, None] - 1 - slot_ar
                short_sp = keep_sp.sum(dim=1) < gate_min_fill
                keep_sp = keep_sp | (occ_sp & short_sp[:, None] & (newest_sp < gate_min_fill))
                sps_order = torch.sort((~keep_sp).to(torch.int8), dim=1, stable=True).indices
            out = depreciate(flat('gates'), old_fill.reshape(Sg * Gg), used.reshape(Sg * Gg, -1),
                             flat('dep_count'), flat('dep_theta_s'), flat('dep_theta_l'), flat('dep_thr'), *params, flat('gates_feat'))
            names = ('gates', 'gates_fill', 'dep_count', 'dep_theta_s', 'dep_theta_l', 'dep_thr', 'gates_feat')
            for name, t in zip(names, out):
                old = getattr(self, self._buf(name, j))
                setattr(self, self._buf(name, j), t.reshape(old.shape))
            if sps_order is not None and sps is not None:
                K_sp = sps.size(-1)
                slot_ar = torch.arange(K_sp, device=sps.device)[None, :]
                new_f = getattr(self, f'gates{j}_fill').reshape(Sg * Gg).long()
                sps_new = sps.reshape(Sg * Gg, K_sp).gather(1, sps_order).masked_fill(slot_ar >= new_f[:, None], 0.0)
                sps.copy_(sps_new.reshape(sps.shape))
            setattr(self, f'used{j}', torch.zeros_like(getattr(self, f'used{j}')))
            if gsc is not None:
                gsc.mark_dirty(self.gates1, self.gates1_fill, self.gates1_feat, lin.in_features,
                               self.gates1_fill != old_fill, old_sig=old_sig)
        self.use_flagged = torch.zeros_like(self.use_flagged)
        self.use_tokens = torch.zeros_like(self.use_tokens)

    @torch.no_grad()
    def gate_report(self):
        # 9B4.1: gates1_fill already stores gated rows only: (Sg, Gg)
        f1 = self.gates1_fill.float()
        if f1.numel() == 0:
            return 'gates1 fill n/a (no gated rows)'
        return f'gates1 fill (gated neurons) {f1.mean() / gate_slots:.3f} (full {(f1 == gate_slots).float().mean():.3f})'

    @torch.no_grad()
    def gain_report(self):
        gn = self.linear1.log_gain[~self.linear1.general].exp()
        if gn.numel() == 0:
            return 'gated gain n/a (no gated rows)'
        return f'gated gain mean {float(gn.mean()):.2f} (min {float(gn.min()):.2f}, max {float(gn.max()):.2f})'

    def set_diag(self, collect=False, ablate=False):
        self.collect_diag = collect
        self.ablate_gated = ablate
        if collect and unit_sparse:
            self.sparse_diag = SparseDiag(self.inter)
        self.linear1.collect_open = collect
        if collect:
            self.energy_stats = None
            self.linear1.open_stats = None

    @torch.no_grad()
    def gate_fill_counts(self):
        f1 = self.gates1_fill.float()
        if f1.numel() == 0:
            return f'{self.gate_report()}, values per gated neuron n/a'
        return f'{self.gate_report()}, values per gated neuron mean {f1.mean():.1f} / max {int(f1.max())} of {gate_slots}'

    @torch.no_grad()
    def enable_split_online_(self, stream_idx=0):
        # prod-online: slice to 1 active stream (n_seq=1) + split linear1/linear2 into frozen bf16 general + trainable
        # fp32 gated weights so live online RL + 8-bit AdamW fits in ~40-46 GiB VRAM across all 32 layers.
        s = min(max(0, int(stream_idx)), max(0, self.n_seq - 1))
        sg = min(s, max(0, self.n_gate_seq - 1))
        if self.n_seq != 1 or self.n_gate_seq != 1:
            for name in self._gate_bufs:
                buf = getattr(self, self._buf(name, 1))
                setattr(self, self._buf(name, 1), buf[sg:sg + 1].detach().clone().contiguous())
            for name in ('use_flagged', 'use_tokens', 'rows_init'):
                buf = getattr(self, name)
                setattr(self, name, buf[sg:sg + 1].detach().clone().contiguous())
            for name in self._nmda_bufs:
                buf = getattr(self, self._buf(name, 1))
                setattr(self, self._buf(name, 1), buf[s:s + 1].detach().clone().contiguous())
            self.nmda_w1 = nn.Parameter(self.nmda_w1.detach()[s:s + 1].float().clone().contiguous(), requires_grad=True)
            self.nmda_w1_m = self.nmda_w1_v = self.nmda_w1_t = None
            self.n_seq = 1
            self.n_gate_seq = 1
            self.shared_gates = False
            self.state_rows = [0]
            self._rows_ready = {0} if bool(self.rows_init[0]) else set()
        self.linear1.enable_split_online_()
        if not isinstance(self.linear2, SplitOnlineLinear2):
            self.linear2 = SplitOnlineLinear2(self.linear2, self._unit_general())
        if not hasattr(self, 'slot_protect_score') or self.slot_protect_score.shape != self.gates1.shape:
            self.register_buffer('slot_protect_score', torch.zeros(self.gates1.shape, dtype=torch.float16, device=self.gates1.device))
        self.__dict__['_protect_slots_mask'] = None
        self.__dict__.pop('_w2t', None)
        gsc = self.__dict__.get('_gate_sort_cache')
        if gsc is not None:
            gsc.clear()
        self.clear_eval_caches()

    def online_trainable_parameters(self):
        # Returns (gated_params, dexat_params) for 8-bit AdamW (excludes frozen general buffers and nmda_w1)
        dexat_names = {'bias1', 'bias2', 'interval1', 'interval2', 'deviation',
                       'dep_s_bias', 'dep_l_bias', 'dep_s_int', 'dep_l_int', 'dep_dev', 'log_gain'}
        dexat_p, gated_p = [], []
        for n, p in self.named_parameters():
            if n == 'nmda_w1' or not p.requires_grad:
                continue
            if n.rsplit('.', 1)[-1] in dexat_names:
                dexat_p.append(p)
            else:
                gated_p.append(p)
        return gated_p, dexat_p

    @torch.no_grad()
    def online_state_dict(self):
        # Compact CPU snapshot of ONLY mutable online weights + 1-stream gates/NMDA/slot_protect_score
        if not isinstance(self.linear1.weight, SplitOnlineWeight) or not isinstance(self.linear2, SplitOnlineLinear2):
            raise RuntimeError('online_state_dict requires enable_split_online_()')
        d = {
            'linear1.weight_gat': self.linear1.weight_gat.detach().cpu(),
            'linear1.donor_init': self.linear1.donor_init.detach().cpu(),
            'linear1.dep_s_bias': self.linear1.dep_s_bias.detach().cpu(),
            'linear1.dep_l_bias': self.linear1.dep_l_bias.detach().cpu(),
            'linear1.dep_s_int': self.linear1.dep_s_int.detach().cpu(),
            'linear1.dep_l_int': self.linear1.dep_l_int.detach().cpu(),
            'linear1.dep_dev': self.linear1.dep_dev.detach().cpu(),
            'linear1.log_gain': self.linear1.log_gain.detach().cpu(),
            'linear2.weight_gat': self.linear2.weight_gat.detach().cpu(),
            'dexat.bias1': self.dexat.bias1.detach().cpu(),
            'dexat.bias2': self.dexat.bias2.detach().cpu(),
            'dexat.interval1': self.dexat.interval1.detach().cpu(),
            'dexat.interval2': self.dexat.interval2.detach().cpu(),
            'dexat.deviation': self.dexat.deviation.detach().cpu(),
            'dexat.baseThreshold': self.dexat.baseThreshold.detach().cpu(),
            'dexat.base_set': self.dexat.base_set.detach().cpu(),
            'gates1': self.gates1.detach().cpu(),
            'gates1_fill': self.gates1_fill.detach().cpu(),
            'gates1_feat': self.gates1_feat.detach().cpu(),
            'used1': self.used1.detach().cpu(),
            'dep_count1': self.dep_count1.detach().cpu(),
            'dep_theta_s1': self.dep_theta_s1.detach().cpu(),
            'dep_theta_l1': self.dep_theta_l1.detach().cpu(),
            'dep_thr1': self.dep_thr1.detach().cpu(),
            'use_flagged': self.use_flagged.detach().cpu(),
            'use_tokens': self.use_tokens.detach().cpu(),
            'rows_init': self.rows_init.detach().cpu(),
            'interval1': self.interval1.detach().cpu(),
            'nmda_vals1': self.nmda_vals1.detach().cpu(),
            'nmda_idx1': self.nmda_idx1.detach().cpu(),
            'nmda_age1': self.nmda_age1.detach().cpu(),
            'nmda_w1': self.nmda_w1.detach().cpu(),
            'slot_protect_score': self.slot_protect_score.detach().cpu(),
            'count': int(self.count),
        }
        if self.linear1.bias is not None:
            d['linear1.bias'] = self.linear1.bias.detach().cpu()
        if self.linear2.bias is not None:
            d['linear2.bias'] = self.linear2.bias.detach().cpu()
        if self.nmda_w1_m is not None:
            d['nmda_adam'] = {
                'm': self.nmda_w1_m.detach().cpu(),
                'v': self.nmda_w1_v.detach().cpu(),
                't': self.nmda_w1_t.detach().cpu(),
            }
        return d

    @torch.no_grad()
    def load_online_state_dict(self, d, dev=None):
        if dev is None:
            dev = self.linear1.weight_gat.device
        self.linear1.weight_gat.copy_(d['linear1.weight_gat'].to(dev, dtype=self.linear1.weight_gat.dtype))
        if self.linear1.bias is not None and 'linear1.bias' in d:
            self.linear1.bias.copy_(d['linear1.bias'].to(dev, dtype=self.linear1.bias.dtype))
        self.linear1.donor_init.copy_(d['linear1.donor_init'].to(dev))
        for nm in ('dep_s_bias', 'dep_l_bias', 'dep_s_int', 'dep_l_int', 'dep_dev', 'log_gain'):
            getattr(self.linear1, nm).copy_(d[f'linear1.{nm}'].to(dev, dtype=getattr(self.linear1, nm).dtype))
        self.linear2.weight_gat.copy_(d['linear2.weight_gat'].to(dev, dtype=self.linear2.weight_gat.dtype))
        if self.linear2.bias is not None and 'linear2.bias' in d:
            self.linear2.bias.copy_(d['linear2.bias'].to(dev, dtype=self.linear2.bias.dtype))
        for nm in ('bias1', 'bias2', 'interval1', 'interval2', 'deviation', 'baseThreshold', 'base_set'):
            getattr(self.dexat, nm).copy_(d[f'dexat.{nm}'].to(dev, dtype=getattr(self.dexat, nm).dtype))
        for nm in ('gates1', 'gates1_fill', 'gates1_feat', 'used1', 'dep_count1', 'dep_theta_s1', 'dep_theta_l1',
                   'dep_thr1', 'use_flagged', 'use_tokens', 'rows_init', 'interval1',
                   'nmda_vals1', 'nmda_idx1', 'nmda_age1', 'nmda_w1'):
            dst = getattr(self, nm)
            src_t = d[nm]
            if nm == 'nmda_age1' and dst.dtype == torch.uint8:
                src_t = src_t.clamp(0, 255)
            elif dst.dtype == torch.int16:
                src_t = src_t.clamp(-32768, 32767)
            dst.copy_(src_t.to(dev, dtype=dst.dtype))
        if 'slot_protect_score' in d:
            self.slot_protect_score.copy_(d['slot_protect_score'].to(dev, dtype=self.slot_protect_score.dtype))
        else:
            self.slot_protect_score.zero_()
        self.count = int(d.get('count', 0))
        na = d.get('nmda_adam')
        if na is not None:
            self.nmda_w1_m = na['m'].to(dev, dtype=torch.float32).contiguous()
            self.nmda_w1_v = na['v'].to(dev, dtype=torch.float32).contiguous()
            self.nmda_w1_t = na['t'].to(dev, dtype=torch.int32).contiguous()
        else:
            self.nmda_w1_m = self.nmda_w1_v = self.nmda_w1_t = None
        self.linear1.pending = []
        self.linear1._pending_batched = []
        self.__dict__.pop('_orig_interval1', None)
        self._rows_ready = {0} if bool(self.rows_init[0]) else set()
        self.__dict__['_protect_slots_mask'] = None
        self.linear2._w2_gat_t_cache = None
        gsc = self.__dict__.get('_gate_sort_cache')
        if gsc is not None:
            gsc._in_flight = 0
            gsc.invalidate()
        self.clear_eval_caches()

    @torch.no_grad()
    def reload_from_original_checkpoint(self, ck, stream_idx=0, dev=None):
        # Fast in-place reset of ONLY mutable online weights/state from read-only original layerNN_vK.pt (zero backbone reload)
        if dev is None:
            dev = self.linear1.weight_gat.device
        sd = ck['state_dict']
        gen_idx, gat_idx = _row_split(self.linear1.general)
        _, gat_u = _row_split(self._unit_general())
        w1 = sd['linear1.weight'].to(dev)
        self.linear1.weight_gat.copy_(w1.index_select(0, gat_idx).float())
        if self.linear1.bias is not None and 'linear1.bias' in sd:
            self.linear1.bias.copy_(sd['linear1.bias'].to(dev, dtype=self.linear1.bias.dtype))
        if 'linear1.donor_init' in sd:
            self.linear1.donor_init.copy_(sd['linear1.donor_init'].to(dev))
        for nm in ('dep_s_bias', 'dep_l_bias', 'dep_s_int', 'dep_l_int', 'dep_dev', 'log_gain'):
            if f'linear1.{nm}' in sd:
                getattr(self.linear1, nm).copy_(sd[f'linear1.{nm}'].to(dev, dtype=getattr(self.linear1, nm).dtype))
        w2 = sd['linear2.weight'].to(dev)
        self.linear2.weight_gat.copy_(w2.index_select(1, gat_u).float())
        if self.linear2.bias is not None and 'linear2.bias' in sd:
            self.linear2.bias.copy_(sd['linear2.bias'].to(dev, dtype=self.linear2.bias.dtype))
        for nm in ('bias1', 'bias2', 'interval1', 'interval2', 'deviation', 'baseThreshold', 'base_set'):
            if f'dexat.{nm}' in sd:
                getattr(self.dexat, nm).copy_(sd[f'dexat.{nm}'].to(dev, dtype=getattr(self.dexat, nm).dtype))
        s = min(max(0, int(stream_idx)), sd['nmda_vals1'].size(0) - 1)
        sg = min(s, sd['gates1'].size(0) - 1)
        for nm in ('gates1', 'gates1_fill', 'gates1_feat', 'used1', 'dep_count1', 'dep_theta_s1', 'dep_theta_l1',
                   'dep_thr1', 'use_flagged', 'use_tokens', 'rows_init'):
            if nm in sd:
                dst = getattr(self, nm)
                dst.copy_(sd[nm][sg:sg + 1].to(dev, dtype=dst.dtype))
        if 'interval1' in sd:
            self.interval1.copy_(sd['interval1'].to(dev, dtype=self.interval1.dtype))
        for nm in ('nmda_vals1', 'nmda_idx1', 'nmda_age1', 'nmda_w1'):
            if nm in sd:
                dst = getattr(self, nm)
                dst.copy_(sd[nm][s:s + 1].to(dev, dtype=dst.dtype))
        self.slot_protect_score.zero_()
        self.count = 0
        self.nmda_w1_m = self.nmda_w1_v = self.nmda_w1_t = None
        self._w1_mask = None
        self._w1_births = None
        self._ckpt_stage = None
        self._ran_step = None
        self.linear1.pending = []
        self.linear1._pending_batched = []
        self.__dict__.pop('_orig_interval1', None)
        self._rows_ready = {0} if bool(self.rows_init[0]) else set()
        self.__dict__['_protect_slots_mask'] = None
        self.linear2._w2_gat_t_cache = None
        gsc = self.__dict__.get('_gate_sort_cache')
        if gsc is not None:
            gsc._in_flight = 0
            gsc.invalidate()
        self.clear_eval_caches()

# ---------------- the swap: any layer's MLP (full-attention or Gated DeltaNet), original or gated branch ----------------

class StopForward(Exception):
    # raised by the layer being distilled once its target and prediction exist, so the layers above it never run
    pass

def _get_conv_state(cache, layer_idx):
    # 9B4.0: read a Gated DeltaNet layer's conv_state across transformers 5.x cache APIs without mutating it
    if cache is None:
        return None
    if hasattr(cache, 'get_conv_state'):
        return cache.get_conv_state(layer_idx, state_idx=0)
    cs = getattr(cache, 'conv_states', None)
    return cs[layer_idx] if cs is not None and layer_idx < len(cs) else None

def _is_deltanet_layer(layer):
    # 9B4.0: auto-detect whether a decoder layer is a Gated DeltaNet ('linear_attention') layer or full attention
    if hasattr(layer, 'linear_attn') and not hasattr(layer, 'self_attn'):
        return True
    return getattr(layer, 'block_type', None) == 'linear_attention'

class SwappableMLP(nn.Module):
    """ takes the place of a layer's mlp (full-attention or Gated DeltaNet): original MLP or gated branch """

    # mode 'teacher': the original MLP; 'student': the branch replaces it (the original is not run);
    # 'capture' / 'teacher_capture': captures (x, orig(x), h_mid) and raises StopForward without running the branch;
    # 'teacher_capture_all': captures (h_mid, orig(x)) without stopping (for all-layer simultaneous distillation);
    # 'distill': computes pred = branch(x, ...), target = error-corrected teacher target (if _teacher_ref is set) or
    # orig(x), stores them in self.out and raises StopForward;
    # 'distill_teacher_forced': v5 single-pass teacher-forced distillation — computes y_t_orig = orig(x) and
    # pred = branch(x, ...) on clean teacher inputs, invokes self._distill_cb if set, and returns y_t_orig so higher
    # layers stay strictly on the teacher manifold with zero upstream drift (and half the backbone forwards);
    # 'distill_all' / 'eval_distill_all': computes pred & error-corrected target, invokes self._distill_cb if set,
    # and returns pred.detach().to(x.dtype) to continue the forward pass to higher layers.
    # Auto-detects full-attention (layer.self_attn) vs Gated DeltaNet (layer.linear_attn) layers; hooks
    # layer.post_attention_layernorm to capture h_mid (the post-attention residual stream) for error-corrected targets.

    def __init__(self, layer_idx, layer, rope_fn):
        super().__init__()
        self.is_deltanet = _is_deltanet_layer(layer)
        self.orig = layer.mlp
        self.__dict__['branch'] = None
        self.layer_idx = layer_idx
        self.mode = 'teacher'
        self.detach_input = True # 4.6: False for higher training layers during multi-layer healing so grads reach lower branches
        self.rope_fn = rope_fn
        self.qk = None
        self.h_mid = None
        self._teacher_ref = None # optional (h_t_mid, y_t_orig) supplied by distill_forward / teacher_capture_all
        self._distill_cb = None # optional callback(layer_idx, pred, target, h_s_mid, h_t_mid, y_t_orig) for distill_all
        self.out = None
        self._chk = None
        self._checked = False
        if self.is_deltanet:
            attn = layer.linear_attn
            self.scaling = attn.head_k_dim ** -0.5
            self.__dict__['_delta_norm'] = attn.norm # kept out of module tree (does not duplicate base params)
            self.h1 = attn.register_forward_pre_hook(self._delta_pre, with_kwargs=True)
            self.h3 = attn.out_proj.register_forward_pre_hook(self._delta_o_pre)
        else:
            attn = layer.self_attn
            self.scaling = getattr(attn, 'scaling', attn.head_dim ** -0.5)
            self.h1 = attn.register_forward_pre_hook(self._attn_pre, with_kwargs=True)
            self.h3 = attn.o_proj.register_forward_pre_hook(self._o_pre)
        self.h_ln = layer.post_attention_layernorm.register_forward_pre_hook(self._ln_pre)
        layer.mlp = self

    def set_branch(self, branch):
        self.__dict__['branch'] = branch # not registered as a submodule (see above)
        if branch is not None:
            branch.__dict__['layer_idx'] = self.layer_idx # 9B3.7-sparse: for per-layer unit_active_frac

    def uses_branch(self):
        return self.branch is not None and self.mode not in ('teacher', 'capture', 'teacher_capture', 'teacher_capture_all')

    @torch.no_grad()
    def _ln_pre(self, ln, args):
        # 9B4.0 / 4.6: input to post_attention_layernorm is the exact post-attention residual stream h_mid
        if self.mode in ('distill', 'capture', 'teacher_capture', 'teacher_capture_all', 'distill_all', 'eval_distill_all'):
            self.h_mid = args[0].detach()
        else:
            self.h_mid = None
        return None

    @torch.no_grad()
    def _attn_pre(self, attn, args, kwargs):
        if not self.uses_branch():
            self.qk = None
            return None
        x = kwargs['hidden_states'] if 'hidden_states' in kwargs else args[0]
        cos, sin = kwargs['position_embeddings'] if 'position_embeddings' in kwargs else args[1]
        shape = x.shape[:-1]
        hd = attn.head_dim
        # the same computation as Qwen3_5Attention.forward: q_proj emits [q | gate] per head
        qg = attn.q_proj(x).view(*shape, -1, hd * 2)
        q, gate = torch.chunk(qg, 2, dim=-1)
        q = attn.q_norm(q.reshape(*shape, -1, hd)).transpose(1, 2) # (B,H,T,D)
        k = attn.k_norm(attn.k_proj(x).view(*shape, -1, hd)).transpose(1, 2) # (B,Hkv,T,D)
        q, k = self.rope_fn(q, k, cos, sin)
        self.qk = (q, k)
        # 9B3.8 KV cache: on a forward that continues a cache, the earlier tokens' k / v are in the cache, not captured
        # here, so the one-time self-check waits for a forward from position 0
        pkv = kwargs.get('cache') or kwargs.get('past_key_values')
        cached = pkv is not None and hasattr(pkv, 'get_seq_length') and pkv.get_seq_length(attn.layer_idx) > 0
        if not self._checked and not cached: # the one-time self-check (_o_pre)
            self._checked = True
            v = attn.v_proj(x).view(*shape, -1, hd).transpose(1, 2)
            self._chk = (q, k, v, gate.reshape(*shape, -1))
        return None

    @torch.no_grad()
    def _delta_pre(self, attn, args, kwargs):
        # 9B4.0: Gated DeltaNet pre-hook: computes post-conv1d L2-normalized (q, k) plus write gate beta and log-decay g
        # without mutating the cache's conv_state (which linear_attn.forward updates right after this hook)
        if not self.uses_branch():
            self.qk = None
            return None
        x = kwargs['hidden_states'] if 'hidden_states' in kwargs else args[0]
        attention_mask = kwargs.get('attention_mask')
        if attention_mask is not None and attention_mask.ndim == 2:
            x = (x * attention_mask[:, -x.shape[1]:, None]).to(x.dtype)
        B, T, _ = x.shape
        cache = kwargs.get('cache') or kwargs.get('cache_params') or kwargs.get('past_key_values')
        conv_state = _get_conv_state(cache, attn.layer_idx)
        recording = cache is not None and hasattr(cache, 'is_recording_past') and cache.is_recording_past(attn.layer_idx)

        mixed_qkv = attn.in_proj_qkv(x).transpose(1, 2) # (B, conv_dim, T)
        b_proj = attn.in_proj_b(x) # (B, T, Hv)
        a_proj = attn.in_proj_a(x) # (B, T, Hv)
        w_conv = attn.conv1d.weight # (conv_dim, 1, K)
        b_conv = attn.conv1d.bias

        if conv_state is not None and T == 1 and not recording:
            # Single-token cached decode: exact out-of-place match to causal_conv1d_update
            win = torch.cat([conv_state, mixed_qkv], dim=-1).to(w_conv.dtype)
            mixed_qkv = F.conv1d(win, w_conv, b_conv, padding=0, groups=attn.conv_dim)[:, :, -1:]
        elif conv_state is not None:
            # Continuation against existing conv_state (including record_past=True in transformers 5.24+)
            k_prev = attn.conv_kernel_size - 1
            win = torch.cat([conv_state[:, :, -k_prev:], mixed_qkv], dim=-1).to(w_conv.dtype) if k_prev > 0 else mixed_qkv.to(w_conv.dtype)
            mixed_qkv = F.conv1d(win, w_conv, b_conv, padding=0, groups=attn.conv_dim)[:, :, -T:]
        else:
            mixed_qkv = F.conv1d(mixed_qkv.to(w_conv.dtype), w_conv, b_conv,
                                 padding=attn.conv_kernel_size - 1, groups=attn.conv_dim)[:, :, :T]
        mixed_qkv = F.silu(mixed_qkv).to(x.dtype).transpose(1, 2) # (B, T, conv_dim)

        q, k, v = torch.split(mixed_qkv, [attn.key_dim, attn.key_dim, attn.value_dim], dim=-1)
        q = q.reshape(B, T, attn.num_k_heads, attn.head_k_dim).transpose(1, 2).float() # (B, Hk, T, Dk)
        k = k.reshape(B, T, attn.num_k_heads, attn.head_k_dim).transpose(1, 2).float() # (B, Hk, T, Dk)
        # Match Qwen3_5GatedDeltaNet's l2norm(x, dim=-1, eps=1e-6)
        q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6)
        k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
        beta = b_proj.float().sigmoid().transpose(1, 2) # (B, Hv, T)
        g = (-attn.A_log.float().exp() * F.softplus(a_proj.float() + attn.dt_bias.float())).transpose(1, 2) # (B, Hv, T)
        self.qk = (q, k, beta, g)

        cached = conv_state is not None
        if not self._checked and not cached: # one-time self-check (_delta_o_pre)
            self._checked = True
            n = min(64, T)
            bs = sorted({0, B - 1})
            v_sub = v[bs, :n].reshape(len(bs), n, attn.num_v_heads, attn.head_v_dim).float()
            z_sub = attn.in_proj_z(x[bs, :n]).reshape(len(bs), n, attn.num_v_heads, attn.head_v_dim)
            self._chk = (bs, q[bs, :, :n], k[bs, :, :n], v_sub, beta[bs, :, :n], g[bs, :, :n], z_sub)
        return None

    @torch.no_grad()
    def _o_pre(self, o_proj, args):
        # SixEyes_9B's self-check: o_proj's input is softmax(q k^T * scaling + causal) v, times sigmoid(gate), per head;
        # rebuilt in float32 from the captured q / k (plus v and gate) for the first and last sequence, at the first and
        # last positions, and compared; runs on this layer's first forward that uses the branch, then removes itself
        if self._chk is None:
            return None
        q, k, v, gate = self._chk
        self._chk = None
        B, H, T, hd = q.shape
        Hkv = k.size(1)
        n = min(64, T)
        err = 0.0
        for b in sorted({0, B - 1}):
            for t0 in sorted({0, T - n}):
                qf = q[b:b + 1, :, t0:t0 + n].float()
                kf = k[b:b + 1, :, :t0 + n].float().repeat_interleave(H // Hkv, dim=1)
                vf = v[b:b + 1, :, :t0 + n].float().repeat_interleave(H // Hkv, dim=1)
                s = (qf @ kf.transpose(-1, -2)) * self.scaling # (1,H,n,t0+n)
                causal = torch.arange(t0, t0 + n, device=s.device)[:, None] >= torch.arange(t0 + n, device=s.device)[None, :]
                o = torch.softmax(s.masked_fill(~causal, float('-inf')), dim=-1) @ vf # (1,H,n,hd)
                o = o.transpose(1, 2).reshape(1, n, H * hd) * torch.sigmoid(gate[b:b + 1, t0:t0 + n].float())
                ref = args[0][b:b + 1, t0:t0 + n].float()
                err = max(err, float((o - ref).norm() / ref.norm().clamp(min=1e-12)))
        print(f'layer {self.layer_idx} (full_attention) self-check: captured q/k reproduce the attention output to {err:.2e} (relative)')
        if not err < 5e-2: # bf16 attention vs a float32 rebuild is ~1e-2 at most; a wrong layout gives ~1
            raise RuntimeError(f'the captured q / k do not match the attention of layer {self.layer_idx} (relative error '
                               f'{err:.3f}); the Qwen3_5Attention layout differs from what SwappableMLP._attn_pre assumes')
        self.h3.remove()
        return None

    @torch.no_grad()
    def _delta_o_pre(self, out_proj, args):
        # 9B4.0: one-time self-check for Gated DeltaNet layers: rebuilds the first n <= 64 positions via the exact
        # recurrent gated delta rule + Qwen3_5RMSNormGated and compares against out_proj's input
        if self._chk is None:
            return None
        bs, q, k, v, beta, g, z = self._chk
        self._chk = None
        R, Hk, n, Dk = q.shape
        Hv, Dv = v.size(2), v.size(3)
        n_rep = Hv // Hk
        qf = q.repeat_interleave(n_rep, dim=1) * self.scaling # (R,Hv,n,Dk)
        kf = k.repeat_interleave(n_rep, dim=1) # (R,Hv,n,Dk)
        vf = v.transpose(1, 2) # (R,Hv,n,Dv)
        state = torch.zeros(R, Hv, Dk, Dv, dtype=torch.float32, device=q.device)
        out = torch.zeros(R, Hv, n, Dv, dtype=torch.float32, device=q.device)
        for t in range(n):
            state = state * g[:, :, t].exp()[..., None, None]
            kt = kf[:, :, t] # (R,Hv,Dk)
            kv_mem = (state * kt.unsqueeze(-1)).sum(dim=-2) # (R,Hv,Dv)
            delta = (vf[:, :, t] - kv_mem) * beta[:, :, t].unsqueeze(-1)
            state = state + kt.unsqueeze(-1) * delta.unsqueeze(-2)
            out[:, :, t] = (state * qf[:, :, t].unsqueeze(-1)).sum(dim=-2)
        out = out.transpose(1, 2).contiguous() # (R,n,Hv,Dv)
        norm = self.__dict__['_delta_norm']
        normed = norm(out.reshape(-1, Dv).to(z.dtype), z.reshape(-1, Dv)).reshape(R, n, Hv * Dv).float()
        err = 0.0
        for ri, b in enumerate(bs):
            ref = args[0][b, :n].float()
            err = max(err, float((normed[ri] - ref).norm() / ref.norm().clamp(min=1e-12)))
        print(f'layer {self.layer_idx} (DeltaNet) self-check: captured q/k/beta/g reproduce linear_attn output to {err:.2e} (relative)')
        if not err < 5e-2:
            raise RuntimeError(f'the captured q / k / beta / g do not match Gated DeltaNet of layer {self.layer_idx} '
                               f'(relative error {err:.3f}); the Qwen3_5GatedDeltaNet layout differs from _delta_pre')
        self.h3.remove()
        return None

    def forward(self, x):
        if self.mode in ('capture', 'teacher_capture'):
            with torch.no_grad():
                self.out = (x.detach(), self.orig(x).float(), self.h_mid)
            self.h_mid = None
            raise StopForward
        if self.mode == 'teacher_capture_all':
            with torch.no_grad():
                y = self.orig(x)
            self._teacher_ref = (self.h_mid, y.detach())
            self.h_mid = None
            return y
        if not self.uses_branch():
            return self.orig(x)
        if self.qk is None:
            raise RuntimeError(f'layer {self.layer_idx}: no q / k captured for the branch (attention pre-hook did not run)')
        qk = self.qk
        self.qk = None
        if len(qk) == 4:
            q, k, beta, g = qk
        else:
            q, k = qk
            beta = g = None
        if self.mode == 'distill_teacher_forced':
            h_mid = self.h_mid
            self.h_mid = None
            with torch.no_grad():
                y_t_orig = self.orig(x)
                target = y_t_orig.float()
            if not self.branch.__dict__.get('_out_seen'):
                if not bool(self.branch.out_set):
                    self.branch.calibrate_out(target)
                self.branch.__dict__['_out_seen'] = True
            pred = self.branch(x.detach(), q, k, self.scaling, beta=beta, g=g)
            cb = self._distill_cb
            if cb is not None:
                cb(self.layer_idx, pred, target, h_mid, h_mid, y_t_orig)
            del pred, target, h_mid
            return y_t_orig
        if self.mode in ('distill', 'distill_all', 'eval_distill_all'):
            h_s_mid = self.h_mid
            self.h_mid = None
            t_ref = self._teacher_ref
            if self.mode != 'distill':
                self._teacher_ref = None
            if t_ref is not None:
                h_t_mid, y_t_orig = t_ref
                with torch.no_grad():
                    if target_error_corr != 0.0 and h_s_mid is not None and h_t_mid is not None:
                        target = y_t_orig.float() - float(target_error_corr) * (h_s_mid.float() - h_t_mid.float())
                    else:
                        target = self.orig(x).float()
            else:
                with torch.no_grad():
                    target = self.orig(x).float()
                h_t_mid, y_t_orig = h_s_mid, target
            if not self.branch.__dict__.get('_out_seen'):
                if not bool(self.branch.out_set):
                    self.branch.calibrate_out(target)
                self.branch.__dict__['_out_seen'] = True
            pred = self.branch(x.detach(), q, k, self.scaling, beta=beta, g=g)
            if self.mode == 'distill':
                self.out = (pred, target, h_s_mid, h_t_mid, y_t_orig)
                raise StopForward
            out_x = pred.detach().to(x.dtype)
            cb = self._distill_cb
            if cb is not None:
                cb(self.layer_idx, pred, target, h_s_mid, h_t_mid, y_t_orig)
            del pred, target, h_s_mid, h_t_mid, y_t_orig, t_ref
            return out_x
        # a training branch with detach_input=True gets a detached input (nothing below it trains); a frozen replaced
        # layer or a higher training layer in multi-layer healing (detach_input=False) passes the gradient through to
        # its input, as the original MLP would, so healing reaches trained layers below it through the MLP path too
        inp = x.detach() if (self.branch.training and self.detach_input) else x
        return self.branch(inp, q, k, self.scaling, beta=beta, g=g).to(x.dtype)

def resolve_unit_active_frac(branch, layer_idx=None):
    # 9B4.0: per-branch unit_active_frac takes priority (auto-picked during calibration or restored from branch_config);
    # falls back to global unit_active_frac (dict / float / None) or _LEGACY_UNIT_ACTIVE_FRAC when unit_active_frac=='auto'
    if branch is not None and 'unit_active_frac' in branch.__dict__:
        return branch.__dict__['unit_active_frac']
    l = branch.__dict__.get('layer_idx') if (layer_idx is None and branch is not None) else layer_idx
    if isinstance(unit_active_frac, dict):
        return unit_active_frac.get(l)
    if unit_active_frac == 'auto':
        return _LEGACY_UNIT_ACTIVE_FRAC.get(l)
    return unit_active_frac

def _needs_auto_frac(branch, layer_idx=None):
    if not unit_sparse:
        return False
    if branch is not None and 'unit_active_frac' in branch.__dict__:
        return False
    if unit_active_frac == 'auto':
        return True
    if isinstance(unit_active_frac, dict):
        l = branch.__dict__.get('layer_idx') if (layer_idx is None and branch is not None) else layer_idx
        return l not in unit_active_frac
    return False

def _unpack_cal_io(res):
    # accepts (x_s, tgt) or (x_s, tgt, x_t, y_t_orig)
    if len(res) == 2:
        x_s, tgt = res
        return x_s, tgt, x_s, tgt
    return res

@torch.no_grad()
def auto_pick_unit_active_frac(branch, orig, cal_xbs, capture_io, layer_idx=None, target_err=None, grid=None, max_batches=2):
    # 9B4.0: measures the teacher MLP's CATS (unit_rank 'gate' or 'h') relative output error across every fraction in
    # `grid` (via disjoint rank bands -> 1x down_proj total work per sequence) and picks the smallest fraction achieving
    # <= target_err; stores the chosen fraction on branch.__dict__['unit_active_frac'] so branch_config saves it
    if not cal_xbs:
        raise ValueError('auto_pick_unit_active_frac needs at least one calibration batch')
    layer_idx = branch.__dict__.get('layer_idx') if layer_idx is None else layer_idx
    target_err = unit_cats_target if target_err is None else float(target_err)
    grid = tuple(sorted(unit_active_grid if grid is None else grid))
    dev = orig.down_proj.weight.device
    wd = orig.down_proj.weight # (hidden, orig_inter)
    hidden, orig_inter = wd.shape
    ks = [max(1, min(orig_inter, int(round(f * orig_inter)))) for f in grid]
    err_num = torch.zeros(len(grid), dtype=torch.float64, device=dev)
    err_den = torch.zeros((), dtype=torch.float64, device=dev)

    for item in cal_xbs[:max(1, max_batches)]:
        _, _, x_t, y_t_orig = _unpack_cal_io(capture_io(item))
        y_t_orig = y_t_orig.float()
        for b in range(x_t.size(0)):
            xb_in = x_t[b]
            g_o = orig.gate_proj(xb_in).float()
            u_o = orig.up_proj(xb_in).float()
            h_o = F.silu(g_o) * u_o # (T, orig_inter)
            y_ref = y_t_orig[b] # (T, hidden)
            sc = h_o.abs() if unit_rank == 'h' else F.silu(g_o).abs()
            order = torch.argsort(sc, dim=-1, descending=True) # (T, orig_inter)
            y_cum = torch.zeros(h_o.size(0), hidden, dtype=torch.float32, device=dev)
            h_band = torch.zeros_like(h_o)
            prev_k = 0
            for gi, k in enumerate(ks):
                if k > prev_k:
                    h_band.zero_()
                    sel = order[:, prev_k:k]
                    h_band.scatter_(1, sel, h_o.gather(1, sel))
                    y_cum.add_(F.linear(h_band.to(wd.dtype), wd).float())
                    prev_k = k
                err_num[gi] += (y_cum - y_ref).pow(2).sum(dtype=torch.float64)
            err_den += y_ref.pow(2).sum(dtype=torch.float64)
        del x_t, y_t_orig

    errs = (err_num / err_den.clamp(min=1e-12)).tolist()
    picked, picked_err = float(grid[-1]), float(errs[-1])
    for f, e in zip(grid, errs):
        if e <= target_err:
            picked, picked_err = float(f), float(e)
            break
    branch.__dict__['unit_active_frac'] = picked
    tag = f'layer {layer_idx} ' if layer_idx is not None else ''
    print(f'auto-picked unit_active_frac = {picked:.2f} for {tag}'
          f'(teacher CATS err {picked_err:.4f}, target <= {target_err:.2f}; '
          f'err@0.30={errs[grid.index(0.30)]:.4f}, err@0.50={errs[grid.index(0.50)]:.4f})'
          if (0.30 in grid and 0.50 in grid) else
          f'auto-picked unit_active_frac = {picked:.2f} for {tag}(teacher CATS err {picked_err:.4f}, target <= {target_err:.2f})')
    return picked, dict(zip(grid, errs))

@torch.no_grad()
def init_general_weights(branch, orig, cal_xbs, capture_io, layer_idx=None, ridge_rel=None):
    # 9B3.9w / 9B4.0: amalgamate the original Qwen SwiGLU MLP into the branch's general units while leaving the gated
    # units at their randomized init (linear1 ~ N(0, 0.02), linear2[:, gated] = 0):
    #   Pass 1: calibrate in_scale (on x_s) and out_scale (on error-corrected tgt), rank all original units by teacher
    #           output energy ||W_d[:,i]||^2 * E[h_orig(x_t)^2], and auto-pick unit_active_frac if requested
    #   Copy the top M general units' gate_proj / up_proj rows into linear1 (multiplied by in_scale)
    #   Pass 2: closed-form fp64 ridge regression for linear2[:, gen_idx] (+ bias) on GatedBranch's exact post-k-WTA,
    #           post-RMSNorm general activations from x_s directly to tgt / out_scale (canceling incoming drift at step 0)
    if not cal_xbs:
        raise ValueError('init_general_weights needs at least one calibration batch')
    layer_idx = branch.__dict__.get('layer_idx') if layer_idx is None else layer_idx
    ridge_rel = init_ridge_rel if ridge_rel is None else float(ridge_rel)
    dev = branch.linear1.weight.device
    hidden = branch.linear1.in_features
    inter = branch.inter
    ug = branch._unit_general()
    gen_idx = ug.nonzero(as_tuple=True)[0] # (M,) ascending
    M = gen_idx.numel()
    if M == 0:
        return None
    orig_inter = orig.gate_proj.out_features
    if M > orig_inter:
        raise ValueError(f'{M} general units requested, but original MLP only has {orig_inter}')

    # Auto-pick unit_active_frac (on teacher inputs) before Pass 2 so the ridge solve uses the exact k-WTA mask
    picked_frac = None
    if _needs_auto_frac(branch, layer_idx):
        picked_frac, _ = auto_pick_unit_active_frac(branch, orig, cal_xbs, capture_io, layer_idx=layer_idx)

    # ---- Pass 1: calibrate scales (x_s / error-corrected tgt) and score every original SwiGLU unit (on x_t) ----
    h2_sum = torch.zeros(orig_inter, dtype=torch.float64, device=dev)
    for bi, item in enumerate(cal_xbs):
        x_s, tgt, x_t, _ = _unpack_cal_io(capture_io(item))
        tgt = tgt.float()
        if bi == 0:
            branch.calibrate(x_s)
            branch.calibrate_out(tgt)
            branch.__dict__['_out_seen'] = True
        for b in range(x_t.size(0)): # per sequence keeps peak temp small (~48 MB at T=1024, inter=12288)
            xb_in = x_t[b]
            h_orig = F.silu(orig.gate_proj(xb_in).float()) * orig.up_proj(xb_in).float()
            h2_sum += h_orig.pow(2).sum(dim=0, dtype=torch.float64)
        del x_s, tgt, x_t

    wd_norm2 = orig.down_proj.weight.float().pow(2).sum(dim=0).double() # (orig_inter,)
    score = wd_norm2 * h2_sum
    keep = score.topk(M, largest=True).indices.sort().values # (M,) ascending
    energy_kept = float(score.index_select(0, keep).sum() / score.sum().clamp(min=1e-12))

    # ---- Copy gate_proj / up_proj into linear1 general rows (absorbing in_scale) ----
    # Indexed assignment writes in-place and bumps weight._version, keeping pot_candidates()'s cache coherent
    s_in = branch.in_scale.float() # (hidden,)
    W1 = branch.linear1.weight
    W1[gen_idx] = orig.gate_proj.weight.index_select(0, keep).float() * s_in[None, :]
    W1[gen_idx + inter] = orig.up_proj.weight.index_select(0, keep).float() * s_in[None, :]
    if branch.linear1.bias is not None:
        branch.linear1.bias[gen_idx] = 0.0
        branch.linear1.bias[gen_idx + inter] = 0.0

    # ---- Pass 2: streaming fp64 ridge solve for linear2[:, gen_idx] (+ bias) on post-norm general h ----
    G = torch.zeros(M + 1, M + 1, dtype=torch.float64, device=dev)
    C = torch.zeros(M + 1, hidden, dtype=torch.float64, device=dev)
    Wg_gen = W1.index_select(0, gen_idx)
    Wu_gen = W1.index_select(0, gen_idx + inter)
    frac = resolve_unit_active_frac(branch, layer_idx) if unit_sparse else None
    use_k = unit_sparse and unit_scope == 'all' and frac is not None and unit_rank in ('h', 'gate')
    k_sparse = min(M, max(1, int(round(frac * inter)))) if use_k else M

    for item in cal_xbs:
        x_s, tgt, _, _ = _unpack_cal_io(capture_io(item))
        y_norm = tgt.float() / branch.out_scale # (B, T, hidden)
        for b in range(x_s.size(0)):
            xb_s = x_s[b].float() / s_in # (T, hidden)
            g_gen = F.linear(xb_s, Wg_gen) # (T, M)
            u_gen = F.linear(xb_s, Wu_gen) # (T, M)
            h_gen = F.silu(g_gen) * u_gen  # (T, M)
            if k_sparse < M:
                sc = h_gen.abs() if unit_rank == 'h' else F.silu(g_gen).abs()
                top = sc.topk(k_sparse, dim=-1, sorted=False).indices
                mask = torch.zeros_like(h_gen, dtype=torch.bool).scatter_(-1, top, True)
                h_gen = h_gen * mask
            # Match GatedBranch.forward's per-token RMSNorm over all `inter` units (gated h ~ 0 at step 0)
            h_norm = h_gen * torch.rsqrt(h_gen.pow(2).sum(dim=-1, keepdim=True) / inter + 1e-6)
            Hb = torch.cat([h_norm, h_norm.new_ones(h_norm.size(0), 1)], dim=-1).double() # (T, M+1)
            Yb = y_norm[b].double() # (T, hidden)
            G.addmm_(Hb.t(), Hb)
            C.addmm_(Hb.t(), Yb)
        del x_s, tgt, y_norm

    lam = ridge_rel * float(G[:M, :M].diagonal().mean().clamp(min=1e-12))
    G[:M, :M].diagonal().add_(lam)
    G[M, M] += 1e-6 # tiny stabilizer for the unpenalized bias term
    try:
        sol = torch.cholesky_solve(C, torch.linalg.cholesky(G))
    except RuntimeError:
        sol = torch.linalg.solve(G, C)
    branch.linear2.weight[:, gen_idx] = sol[:M].t().float()
    if branch.linear2.bias is not None:
        branch.linear2.bias.copy_(sol[M].float())

    w_rms = float(Wg_gen.pow(2).mean().sqrt())
    k_diag = min(int(branch.linear1.pot_cand_len.float().mean().round()) if branch.linear1.pot_cand_len.numel() else pot_cand_high, hidden)
    top_cand_rms = float(Wg_gen.abs().topk(max(k_diag, 1), dim=1).values.pow(2).mean().sqrt())
    tag = f'layer {layer_idx} ' if layer_idx is not None else ''
    print(f'initialized {M}/{inter} general units from {tag}orig MLP '
          f'({energy_kept:.1%} teacher unit energy, ridge lam {lam:.2e}, '
          f'general W1 RMS {w_rms:.4f}, top-{k_diag} |w| RMS {top_cand_rms:.4f})')

    del G, C, sol, Wg_gen, Wu_gen
    for k_c in ('_pot_cand', '_pot_cand_stale', '_pot_donors', '_cand_max', '_pot_cand_aux_cache'):
        branch.linear1.__dict__.pop(k_c, None)
    if dev.type == 'cuda':
        torch.cuda.empty_cache()
    return {'M': M, 'keep': keep, 'energy_kept': energy_kept, 'lam': lam, 'w_rms': w_rms,
            'top_cand_rms': top_cand_rms, 'unit_active_frac': resolve_unit_active_frac(branch, layer_idx)}

def attach_general_freeze_hooks(branch):
    # 9B3.9w/4.7: zero gradients on general rows of linear1 and general columns of linear2 while the gated half fills its
    # gates and fits the residual; also sets _donors_frozen so pot_candidates() skips redundant topk (exact).
    gen_row_mask = branch.linear1.general[:, None] # (2*inter, 1)
    gen_col_mask = branch._unit_general()[None, :] # (1, inter)
    branch.linear1.__dict__['_donors_frozen'] = True
    class _UnfreezeFlagHandle:
        def __init__(self, lin):
            self._lin = lin
        def remove(self):
            self._lin.__dict__['_donors_frozen'] = False
    hooks = [
        branch.linear1.weight.register_hook(lambda g: g.masked_fill(gen_row_mask, 0.0)),
        branch.linear2.weight.register_hook(lambda g: g.masked_fill(gen_col_mask, 0.0)),
        _UnfreezeFlagHandle(branch.linear1),
    ]
    if branch.linear1.bias is not None:
        gen_b_mask = branch.linear1.general
        hooks.append(branch.linear1.bias.register_hook(lambda g: g.masked_fill(gen_b_mask, 0.0)))
    return hooks

@torch.no_grad()
def revive_gated_half(branch, scale=0.75):
    # v5.1 Option A: re-seed collapsed gated linear1 rows from their general donor rows at `scale`, zero gated
    # linear2 columns so step-0 output stays cleanly anchored to the general half, and sync active nmda_w1 slots.
    lin = branch.linear1
    _, gat_idx = _row_split(lin.general)
    if gat_idx.numel() == 0:
        return 0.0, 0.0
    w1 = lin.weight
    donor_g = lin.donor.index_select(0, gat_idx)
    old_rms = float(w1.index_select(0, gat_idx).pow(2).mean().sqrt())
    w1[gat_idx] = w1.index_select(0, donor_g) * float(scale)
    if lin.bias is not None:
        lin.bias[gat_idx] = 0.0
    # Mark donor_init as initialized everywhere so future potentiation keeps learned gated weights
    lin.donor_init.fill_(0xFF)
    ug = branch._unit_general()
    gat_u = (~ug).nonzero().squeeze(1)
    branch.linear2.weight[:, gat_u] = 0.0
    # Sync active NMDA weights to the revived gated linear1 weights so term2 starts on-scale
    w_gat = w1.index_select(0, gat_idx) # (Gg, I)
    f_idx = branch.nmda_idx1.long().clamp(0, lin.in_features - 1)
    w_exp = w_gat.unsqueeze(0).expand(branch.nmda_idx1.size(0), -1, -1)
    synced = w_exp.gather(2, f_idx).to(branch.nmda_w1.dtype)
    branch.nmda_w1.copy_(torch.where(branch.nmda_age1 > 0, synced, torch.zeros_like(synced)))
    gsc = branch.__dict__.get('_gate_sort_cache')
    if gsc is not None:
        gsc.invalidate()
    for k_c in ('_pot_cand', '_pot_cand_stale', '_pot_donors', '_cand_max',
                '_pot_cand_aux_cache', '_fused_cache', '_cand_cache', '_event_cache'):
        lin.__dict__.pop(k_c, None)
    new_rms = float(w1.index_select(0, gat_idx).pow(2).mean().sqrt())
    return old_rms, new_rms

def _rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def _apply_rotary_fallback(q, k, cos, sin, unsqueeze_dim=1):
    # a copy of the qwen3_5 apply_rotary_pos_emb (partial RoPE: only the first cos.shape[-1] dims rotate)
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    rotary_dim = cos.shape[-1]
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
    q_embed = torch.cat([(q_rot * cos) + (_rotate_half(q_rot) * sin), q_pass], dim=-1)
    k_embed = torch.cat([(k_rot * cos) + (_rotate_half(k_rot) * sin), k_pass], dim=-1)
    return q_embed, k_embed

# ---------------- data: sequential streams of FineWeb-Edu ----------------

class TokenStreams:
    # batch_size streams, each a continuous run of documents (separated by <|endoftext|>); every call advances each stream
    # by block_size tokens, so consecutive steps continue the same text (as get_batch_sequential did)
    def __init__(self, docs, tokenizer, eos_id, B, T):
        self.docs, self.tok, self.eos, self.B, self.T = docs, tokenizer, eos_id, B, T
        self.it = iter(docs)
        self.bufs = [[] for _ in range(B)]
        self.docs_read = 0

    def _next_doc(self):
        try:
            doc = next(self.it)['text']
        except StopIteration: # the end of the dataset: start again
            self.it = iter(self.docs)
            self.docs_read = 0
            doc = next(self.it)['text']
        self.docs_read += 1
        return doc

    def state_dict(self):
        return {'docs_read': int(self.docs_read), 'bufs': [list(b) for b in self.bufs]}

    def load_state_dict(self, st):
        self.close()
        n = int(st.get('docs_read', 0))
        if n > 0 and hasattr(self.docs, 'skip'):
            self.it = iter(self.docs.skip(n))
        else:
            self.it = iter(self.docs)
            for _ in range(n):
                try:
                    next(self.it)
                except StopIteration:
                    self.it = iter(self.docs)
        self.docs_read = n
        bufs = st.get('bufs')
        if bufs is not None and len(bufs) == self.B:
            self.bufs = [list(b) for b in bufs]
        else:
            self.bufs = [[] for _ in range(self.B)]

    def close(self):
        # 9B3.8: finish the dataset stream while the interpreter is still up (an open streaming generator left to the
        # garbage collector at exit makes datasets' parquet reader print an ignored AttributeError traceback)
        close = getattr(self.it, 'close', None)
        if close is not None:
            close()

    def next(self):
        xs, ys = [], []
        for buf in self.bufs:
            while len(buf) < self.T + 1:
                buf.extend(self.tok(self._next_doc(), add_special_tokens=False)['input_ids'] + [self.eos])
            xs.append(buf[:self.T])
            ys.append(buf[1:self.T + 1])
            del buf[:self.T]
        return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)

class PrefetchTokenStreams:
    """ 4.7: lazy background-thread 2-batch prefetch wrapper for TokenStreams with exact checkpoint-resume state_dict. """
    def __init__(self, base, max_prefetch=2):
        import threading
        import queue
        self._base = base
        self._threading = threading
        self._queue_mod = queue
        self._max_prefetch = max(1, int(max_prefetch))
        self._last_state = base.state_dict()
        self._q = None
        self._stop = None
        self._thr = None
        self._err = None

    def _start(self):
        if self._thr is not None:
            return
        self._err = None
        self._q = self._queue_mod.Queue(maxsize=self._max_prefetch)
        self._stop = self._threading.Event()
        q, stop, base = self._q, self._stop, self._base
        def _worker():
            while not stop.is_set():
                try:
                    item = base.next()
                    st = base.state_dict()
                except Exception as e:
                    while not stop.is_set():
                        try:
                            q.put(('err', e), timeout=0.1)
                            return
                        except self._queue_mod.Full:
                            pass
                    return
                while not stop.is_set():
                    try:
                        q.put(('ok', (item, st)), timeout=0.1)
                        break
                    except self._queue_mod.Full:
                        pass
        self._thr = self._threading.Thread(target=_worker, daemon=True)
        self._thr.start()

    def _stop_worker(self):
        if self._stop is not None:
            self._stop.set()
        if self._q is not None:
            try:
                while True:
                    self._q.get_nowait()
            except self._queue_mod.Empty:
                pass
        if self._thr is not None:
            self._thr.join()
        self._thr = None
        self._stop = None
        self._q = None

    def next(self):
        if self._err is not None:
            raise self._err
        if self._thr is None:
            self._start()
        kind, payload = self._q.get()
        if kind == 'err':
            self._err = payload
            raise payload
        item, st = payload
        self._last_state = st
        return item

    def state_dict(self):
        return {'docs_read': int(self._last_state['docs_read']),
                'bufs': [list(b) for b in self._last_state['bufs']]}

    def load_state_dict(self, st):
        self._stop_worker()
        self._err = None
        self._base.load_state_dict(st)
        self._last_state = self._base.state_dict()

    def close(self):
        self._stop_worker()
        self._base.close()

class ChunkedKLCE(torch.autograd.Function):
    """ 4.7 (exact): single-pass chunked lm_head + KL(teacher||student) + student CE with analytical d_hs_s.
    Eliminates 2x checkpoint recomputation of lm_head(hs_s) and lm_head(hs_t) in Stage 2 healing (zero host syncs). """
    @staticmethod
    def forward(ctx, hs_s, hs_t, ys, lm_weight, lm_bias, temperature, w_kl, w_ce, chunk_sz):
        if any(ctx.needs_input_grad[1:]):
            raise RuntimeError('ChunkedKLCE only supports gradients w.r.t. hs_s (lm_head/teacher must be frozen)')
        N_tok = ys.numel()
        T = float(temperature)
        w_kl = float(w_kl)
        w_ce = float(w_ce)
        d_hs_s = torch.empty_like(hs_s) if ctx.needs_input_grad[0] else None
        kl_sum = hs_s.new_zeros((), dtype=torch.float32)
        ce_s_sum = hs_s.new_zeros((), dtype=torch.float32)
        with torch.no_grad():
            for i in range(0, N_tok, chunk_sz):
                sl = slice(i, min(i + chunk_sz, N_tok))
                hs_sc = hs_s[sl].detach()
                ys_c = ys[sl]
                ls = F.linear(hs_sc, lm_weight, lm_bias).float()
                lt = F.linear(hs_t[sl].detach(), lm_weight, lm_bias).float()
                log_pt = F.log_softmax(lt if T == 1.0 else lt / T, dim=-1)
                del lt
                pt = log_pt.exp()
                log_qs = F.log_softmax(ls if T == 1.0 else ls / T, dim=-1)
                kl_sum = kl_sum + (pt * (log_pt - log_qs)).sum() * (T * T)
                ce_s_sum = ce_s_sum + F.cross_entropy(ls, ys_c, reduction='sum')
                if d_hs_s is not None:
                    if T == 1.0:
                        d_ls = log_qs.exp()
                        if w_ce != 0.0:
                            valid_f = (ys_c != -100).to(d_ls.dtype).unsqueeze(1)
                            d_ls.mul_((w_kl / N_tok) + valid_f * (w_ce / N_tok))
                            if w_kl != 0.0:
                                d_ls.add_(pt, alpha=-w_kl / N_tok)
                            safe_y = ys_c.clamp(min=0).unsqueeze(1)
                            d_ls.scatter_add_(1, safe_y, valid_f * (-w_ce / N_tok))
                        else:
                            d_ls.mul_(w_kl / N_tok)
                            if w_kl != 0.0:
                                d_ls.add_(pt, alpha=-w_kl / N_tok)
                    else:
                        d_ls = log_qs.exp()
                        d_ls.sub_(pt).mul_(w_kl * T / N_tok)
                        if w_ce != 0.0:
                            qs1 = F.softmax(ls, dim=-1)
                            valid_f = (ys_c != -100).to(d_ls.dtype).unsqueeze(1)
                            d_ls.add_(qs1 * (valid_f * (w_ce / N_tok)))
                            del qs1
                            safe_y = ys_c.clamp(min=0).unsqueeze(1)
                            d_ls.scatter_add_(1, safe_y, valid_f * (-w_ce / N_tok))
                    d_hs_s[sl] = (d_ls.to(lm_weight.dtype) @ lm_weight).to(hs_s.dtype)
                    del d_ls
                del ls, log_pt, pt, log_qs
        kl_m = kl_sum / max(N_tok, 1)
        ce_m = ce_s_sum / max(N_tok, 1)
        loss = w_kl * kl_m + w_ce * ce_m
        ctx.save_for_backward(d_hs_s)
        ctx.mark_non_differentiable(kl_m, ce_m)
        return loss, kl_m, ce_m

    @staticmethod
    def backward(ctx, grad_loss, _gkl, _gce):
        (d_hs_s,) = ctx.saved_tensors
        gx = None if d_hs_s is None else d_hs_s * grad_loss.to(d_hs_s.dtype)
        return gx, None, None, None, None, None, None, None, None

# ---------------- the registry of replaced layers: distill_dir/manifest.json ----------------

def manifest_path():
    return os.path.join(distill_dir, 'manifest.json')

def layer_path(l, suffix=''):
    return os.path.join(distill_dir, f'layer{l:02d}{suffix}.pt')

def read_manifest_from(d):
    p = os.path.join(d, 'manifest.json')
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return {'layers': {}, 'next_version': 1}

def read_manifest():
    return read_manifest_from(distill_dir)

def collect_layer_sources(own_manifest, own_dir, extra_dirs=()):
    # 9B4.0: build {layer_key: (source_dir, manifest_entry, is_imported)} combining own_dir's manifest with read-only
    # imports from extra_dirs (e.g. SixEyes_9B3.9w_sparse_distill) for any layer not yet present in own_dir
    sources = {}
    missing = set()
    for key, e in own_manifest.get('layers', {}).items():
        if os.path.exists(os.path.join(own_dir, e['file'])):
            sources[key] = (own_dir, e, False)
        else:
            missing.add(key)
    for src_dir in (extra_dirs or ()):
        if not src_dir or os.path.abspath(src_dir) == os.path.abspath(own_dir):
            continue
        if not os.path.exists(os.path.join(src_dir, 'manifest.json')):
            continue
        src_man = read_manifest_from(src_dir)
        for key, e in src_man.get('layers', {}).items():
            if key in sources or key in missing:
                continue
            if os.path.exists(os.path.join(src_dir, e['file'])):
                sources[key] = (src_dir, e, True)
    return sources, missing

def write_manifest(man, base_dir=None):
    mp = manifest_path() if base_dir is None else os.path.join(base_dir, 'manifest.json')
    tmp = mp + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(man, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, mp)

def stale_layers(man):
    # (layer, lower layer) pairs: the layer was distilled on inputs from a different version of the lower layer (or the
    # lower layer was not replaced yet then, or no longer is), so the inputs it learned on have changed
    out = []
    for l, e in man['layers'].items():
        tw = e.get('trained_with', {})
        lower = {o for o in man['layers'] if int(o) < int(l)} | {o for o in tw if int(o) < int(l)}
        for o in sorted(lower, key=int):
            cur = man['layers'].get(o)
            if cur is None or tw.get(o) != cur['version']:
                out.append((int(l), int(o)))
    return sorted(out)

# ---------------- 4.6: crash-safe training snapshot & resume (every ckpt_interval steps + stage boundaries) ----------------

TRAIN_CKPT_FORMAT = '4.6-train-ckpt-v1'

def train_ckpt_latest_path(base_dir=None):
    return os.path.join(distill_dir if base_dir is None else base_dir, 'train_ckpt_latest.json')

def train_ckpt_slot_dir(slot, base_dir=None):
    return os.path.join(distill_dir if base_dir is None else base_dir, 'train_ckpt', f'ckpt_{int(slot)}')

def _atomic_torch_save(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)

def _atomic_json_write(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)

def read_train_ckpt_pointer(base_dir=None):
    p = train_ckpt_latest_path(base_dir)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)

def save_train_ckpt_files(stage, heal_group, next_step, train_layers, branches, branch_cfg_fn,
                          optimizers=None, stream=None, first_batch=None, meta_extra=None,
                          hyper=None, dev=None, base_dir=None, keep_prev_slot=False):
    # Crash-safe alternating-slot per-layer snapshot:
    #   1) Write every layerNN.pt and meta.pt into the alternate slot (ckpt_{1 - prev_slot}) with atomic .tmp + fsync + replace.
    #   2) Atomically switch train_ckpt_latest.json to point at the new slot.
    #   3) Remove the old slot directory (unless keep_prev_slot=True) so steady-state disk footprint stays 1x.
    import shutil
    prev = read_train_ckpt_pointer(base_dir)
    prev_slot = int(prev['slot']) if (prev is not None and 'slot' in prev) else None
    new_slot = 0 if prev_slot is None else (1 - prev_slot)
    slot_dir = train_ckpt_slot_dir(new_slot, base_dir)
    if os.path.exists(slot_dir):
        shutil.rmtree(slot_dir)
    os.makedirs(slot_dir, exist_ok=True)
    t0 = time.time()
    for l in train_layers:
        br = branches[l]
        opt = None if optimizers is None else optimizers.get(l)
        nmda_adam = None
        if br.nmda_w1_m is not None:
            nmda_adam = {'m': br.nmda_w1_m, 'v': br.nmda_w1_v, 't': br.nmda_w1_t}
        layer_obj = {
            'config': branch_cfg_fn(l, br),
            'state_dict': br.state_dict(),
            'count': int(br.count),
            'unit_active_frac': br.__dict__.get('unit_active_frac'),
            'nmda_adam': nmda_adam,
            'opt_state': opt.state_dict() if opt is not None else None,
        }
        _atomic_torch_save(layer_obj, os.path.join(slot_dir, f'layer{int(l):02d}.pt'))
        del layer_obj
    meta = {
        'format': TRAIN_CKPT_FORMAT,
        'stage': stage,
        'heal_group': int(heal_group),
        'next_step': int(next_step),
        'train_layers': [int(l) for l in train_layers],
        'hyper': dict(hyper or {}),
        'stream_state': stream.state_dict() if stream is not None else None,
        'first_batch': (first_batch[0].cpu(), first_batch[1].cpu()) if first_batch is not None else None,
        'rng_cpu': torch.get_rng_state(),
        'rng_cuda': torch.cuda.get_rng_state(dev) if (dev is not None and getattr(dev, 'type', None) == 'cuda') else None,
        'extra': dict(meta_extra or {}),
        'time': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    _atomic_torch_save(meta, os.path.join(slot_dir, 'meta.pt'))
    ptr = {
        'format': TRAIN_CKPT_FORMAT,
        'slot': new_slot,
        'stage': stage,
        'heal_group': int(heal_group),
        'next_step': int(next_step),
        'n_layers': len(train_layers),
        'time': meta['time'],
    }
    _atomic_json_write(ptr, train_ckpt_latest_path(base_dir))
    if not keep_prev_slot and prev_slot is not None and prev_slot != new_slot:
        old_dir = train_ckpt_slot_dir(prev_slot, base_dir)
        if os.path.exists(old_dir):
            shutil.rmtree(old_dir, ignore_errors=True)
    dt = time.time() - t0
    print(f'saved training snapshot: stage={stage}, heal_group={heal_group}, next_step={next_step} '
          f'(slot {new_slot}, {len(train_layers)} layers, {dt:.1f}s)')
    return ptr

def load_train_ckpt_meta(expected_hyper=None, base_dir=None):
    ptr = read_train_ckpt_pointer(base_dir)
    if ptr is None:
        return None
    slot = int(ptr['slot'])
    slot_dir = train_ckpt_slot_dir(slot, base_dir)
    meta_path = os.path.join(slot_dir, 'meta.pt')
    if not os.path.exists(meta_path):
        raise RuntimeError(f'train_ckpt_latest.json points to slot {slot}, but {meta_path} is missing')
    meta = torch.load(meta_path, map_location='cpu', weights_only=False)
    if meta.get('format') != TRAIN_CKPT_FORMAT:
        raise ValueError(f'unsupported training snapshot format {meta.get("format")!r} (expected {TRAIN_CKPT_FORMAT!r})')
    for l in meta['train_layers']:
        lp = os.path.join(slot_dir, f'layer{int(l):02d}.pt')
        if not os.path.exists(lp):
            raise RuntimeError(f'training snapshot slot {slot} is incomplete: missing {lp}')
    if expected_hyper is not None:
        saved_h = meta.get('hyper', {})
        for k, want in expected_hyper.items():
            if k == 'heal_groups' and (meta['stage'] != 'heal' or (meta['heal_group'] == 0 and meta['next_step'] == 0)):
                continue
            if k in saved_h and saved_h[k] != want:
                raise ValueError(f'training snapshot mismatch on {k}: snapshot has {saved_h[k]!r}, current run has {want!r}')
    return slot_dir, meta

def restore_branch_from_ckpt(br, ck, dev, optimizer=None):
    sd = ck['state_dict']
    if 'linear1.pot_cand_len' not in sd:
        sd = dict(sd)
        sd['linear1.pot_cand_len'] = br.linear1.pot_cand_len
    br.load_state_dict(sd)
    br.count = int(ck.get('count', 0))
    if ck.get('unit_active_frac') is not None:
        br.__dict__['unit_active_frac'] = ck['unit_active_frac']
    br._rows_ready = {i for i in range(br.n_gate_seq) if bool(br.rows_init[i])}
    br.__dict__['_scale_seen'] = bool(br.scale_set)
    br.__dict__['_out_seen'] = bool(br.out_set)
    gsc = br.__dict__.get('_gate_sort_cache')
    if gsc is not None:
        gsc.invalidate()
    for k_c in ('_pot_cand', '_pot_cand_stale', '_pot_donors', '_cand_max', '_pot_cand_aux_cache'):
        br.linear1.__dict__.pop(k_c, None)
    na = ck.get('nmda_adam')
    if na is not None:
        br.nmda_w1_m = na['m'].to(device=dev, dtype=torch.float32)
        br.nmda_w1_v = na['v'].to(device=dev, dtype=torch.float32)
        br.nmda_w1_t = na['t'].to(device=dev, dtype=torch.int32)
    else:
        br.nmda_w1_m = br.nmda_w1_v = br.nmda_w1_t = None
    if optimizer is not None and ck.get('opt_state') is not None:
        want_fused = [bool(g.get('fused', False)) for g in optimizer.param_groups]
        optimizer.load_state_dict(ck['opt_state'])
        for pg, wf in zip(optimizer.param_groups, want_fused):
            pg['fused'] = wf
            for p in pg['params']:
                st = optimizer.state.get(p)
                if st and 'step' in st and torch.is_tensor(st['step']):
                    st['step'] = st['step'].to(device=(p.device if wf else 'cpu'), dtype=torch.float32)

def cleanup_train_ckpt(base_dir=None):
    import shutil
    p = train_ckpt_latest_path(base_dir)
    if os.path.exists(p):
        os.remove(p)
    d = os.path.join(distill_dir if base_dir is None else base_dir, 'train_ckpt')
    if os.path.exists(d):
        shutil.rmtree(d, ignore_errors=True)

# ---------------- setup ----------------

if __name__ == '__main__':
    import transformers
    from transformers import AutoTokenizer, AutoModelForImageTextToText
    from datasets import load_dataset
    print('transformers', transformers.__version__, '| torch', torch.__version__, '| triton', None if triton is None else triton.__version__)
    if int(transformers.__version__.split('.')[0]) < 5:
        raise RuntimeError('Qwen3.5 (qwen3_5) needs transformers >= 5.2')
    if not 0 <= gen_state_stream < batch_size:
        raise ValueError(f'gen_state_stream {gen_state_stream} must be a training stream (0..{batch_size - 1})')
    torch.manual_seed(seed)

    # ---- base model weights: download once into weights_dir, then always load from there ----
    weights_dir = os.path.normpath(weights_dir)
    _done_marker = os.path.join(weights_dir, '.download_complete')
    if not os.path.exists(_done_marker):
        # every file of the repo is resolved by its hash: copied from the HF cache's blob when that blob is there and
        # complete, otherwise downloaded over plain HTTP. (Not snapshot_download: a cache snapshot left with 0-byte
        # placeholder files by an earlier failed download is served as-is, and its chmod fails on this filesystem.)
        # Each file is written as .part, size-checked, then renamed; the marker is written only when all are complete
        import shutil
        import requests
        from huggingface_hub import HfApi, hf_hub_url, get_token
        from huggingface_hub.constants import HF_HUB_CACHE
        print(f'downloading {base_repo} into {weights_dir} (first run only)')
        info = HfApi().model_info(base_repo, files_metadata=True)
        blobs = os.path.join(HF_HUB_CACHE, 'models--' + base_repo.replace('/', '--'), 'blobs')
        token = get_token()
        for f in info.siblings:
            dst = os.path.join(weights_dir, f.rfilename)
            want = f.lfs.size if f.lfs else f.size
            if os.path.exists(dst) and os.path.getsize(dst) == want:
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            part = dst + '.part'
            src = os.path.join(blobs, f.lfs.sha256 if f.lfs else f.blob_id)
            if os.path.isfile(src) and os.path.getsize(src) == want:
                print(f'  {f.rfilename}: from the HF cache')
                shutil.copyfile(src, part) # content only, no chmod
            else:
                print(f'  {f.rfilename}: downloading ({want / 1e9:.2f} GB)')
                url = hf_hub_url(base_repo, f.rfilename, revision=info.sha)
                with requests.get(url, stream=True, timeout=60, allow_redirects=True,
                                  headers={'Authorization': f'Bearer {token}'} if token else {}) as r:
                    r.raise_for_status()
                    with open(part, 'wb') as out:
                        for chunk in r.iter_content(chunk_size=1 << 24):
                            out.write(chunk)
            if os.path.getsize(part) != want:
                raise RuntimeError(f'{f.rfilename}: got {os.path.getsize(part)} of {want} bytes; rerun to retry')
            os.replace(part, dst)
        open(_done_marker, 'w').close()
    else:
        print(f'loading {base_repo} from {weights_dir}')
    base_path = weights_dir

    tokenizer = AutoTokenizer.from_pretrained(base_path)
    tokenizer.model_max_length = 1 << 30 # documents are split into blocks here, not by the tokenizer
    eos_id = tokenizer.convert_tokens_to_ids('<|endoftext|>') # 248044, the document separator
    stop_ids = {eos_id, tokenizer.convert_tokens_to_ids('<|im_end|>')}

    # ---- which layer this run trains, decided from the config and the manifest before the model is loaded ----
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(base_path)
    cfg = getattr(cfg, 'text_config', cfg)
    replaceable = [i for i, t in enumerate(cfg.layer_types) if t in replace_layer_types]
    replaceable_set = set(replaceable)
    full_layers = [i for i, t in enumerate(cfg.layer_types) if t == 'full_attention']
    n_delta = sum(1 for i in replaceable if cfg.layer_types[i] == 'linear_attention')
    n_full = sum(1 for i in replaceable if cfg.layer_types[i] == 'full_attention')
    print(f'replaceable layers ({len(replaceable)}): {n_delta} DeltaNet + {n_full} full-attention')
    os.makedirs(distill_dir, exist_ok=True)
    manifest = read_manifest()
    layer_sources, missing = collect_layer_sources(manifest, distill_dir, import_from_dirs)
    for key in sorted(missing, key=int):
        print(f'warning: layer {key} is in the manifest but {manifest["layers"][key]["file"]} is missing; not loaded')
    skipped_saved = sorted(int(k) for k in layer_sources if int(k) not in replaceable_set)
    for l in skipped_saved:
        print(f'warning: saved layer {l} is not in replace_layer_types {replace_layer_types}; skipped')
    layer_sources = {k: v for k, v in layer_sources.items() if int(k) in replaceable_set}
    active_entries = {k: e for k, (_, e, _) in layer_sources.items()}
    replaced = sorted(int(l) for l in layer_sources)
    imported_list = sorted(int(l) for l, (_, _, imp) in layer_sources.items() if imp)
    if imported_list:
        print(f'imported from earlier distill_dir(s): {imported_list}')
    print(f'replaced so far: {replaced if replaced else "none"}')
    train_layers = []
    resume_ckpt = None
    if eval_only:
        target = None
    elif train_all_layers:
        target = None
        ckpt_ptr = read_train_ckpt_pointer()
        if ckpt_ptr is not None:
            print(f'found training snapshot in {distill_dir}: stage={ckpt_ptr.get("stage")}, '
                  f'heal_group={ckpt_ptr.get("heal_group")}, next_step={ckpt_ptr.get("next_step")} '
                  f'(slot {ckpt_ptr.get("slot")}); will resume after loading base model')
            train_layers = list(replaceable)
        else:
            own_done = [l for l in replaceable if str(l) in layer_sources and not layer_sources[str(l)][2]]
            if len(own_done) == len(replaceable) and not force_reheal:
                print(f'every replaceable layer is already replaced ({len(replaceable)}) in {distill_dir}; '
                      f'set eval_only = True to evaluate, or force_reheal = True / change distill_dir to re-heal')
                sys.exit(0)
            train_layers = list(replaceable)
            if own_done:
                print(f'note: {len(own_done)} layers already exist in {distill_dir} without an active training snapshot; '
                      f'force_reheal = True will re-run Stage 2 on all {len(train_layers)} layers (old files moved to .prev on save)')
    elif replace_layer is None:
        todo = [l for l in replaceable if l not in replaced]
        if not todo:
            print(f'every replaceable layer is replaced ({len(replaceable)}); set replace_layer to retrain one, or eval_only = True')
            sys.exit(0)
        target = todo[0]
    else:
        if replace_layer not in replaceable:
            raise ValueError(f'replace_layer {replace_layer} is not in replaceable layers {replaceable}')
        target = replace_layer
    train_layers_set = set(train_layers)

    # the checkpoint is a vision-language model; only its text model (model.language_model) and lm_head are used
    outer = AutoModelForImageTextToText.from_pretrained(base_path, dtype=torch.bfloat16, device_map=device_map)
    offloaded = {k: v for k, v in (getattr(outer, 'hf_device_map', None) or {}).items() if str(v) in ('cpu', 'disk')}
    if offloaded:
        raise RuntimeError(f'parts of the model were offloaded ({offloaded}); the hooks need every layer on the GPU')
    for p in outer.parameters():
        p.requires_grad_(False)
    text_model = outer.model.language_model if hasattr(outer.model, 'language_model') else outer.model
    lm_head = outer.lm_head
    cfg = getattr(outer.config, 'text_config', outer.config)
    if getattr(outer.model, 'visual', None) is not None: # never called; ~0.9 GB freed
        outer.model.visual = None
        torch.cuda.empty_cache()
    dev = text_model.embed_tokens.weight.device
    hidden = cfg.hidden_size

    # every replaceable layer's MLP is wrapped (auto-detects full_attention vs Gated DeltaNet per layer)
    if full_layers:
        attn0 = text_model.layers[full_layers[0]].self_attn
        rope_fn = getattr(sys.modules[type(attn0).__module__], 'apply_rotary_pos_emb', _apply_rotary_fallback)
    else:
        rope_fn = _apply_rotary_fallback
    slots = {l: SwappableMLP(l, text_model.layers[l], rope_fn) for l in replaceable}

    def new_branch(inter, shared_gates_flag=None, nmda_slots_n=None, pot_cand_range=None, pot_per_step_n=None):
        return GatedBranch(hidden, inter, batch_size, shared_gates_flag=shared_gates_flag,
                           nmda_slots_n=nmda_slots_n, pot_cand_range=pot_cand_range,
                           pot_per_step_n=pot_per_step_n).to(dev)

    def branch_config(l, inter, br=None):
        # 9B4.1: also records shared_gates and nmda_live_cadence in config
        ltype = 'linear_attention' if slots[l].is_deltanet else 'full_attention'
        uaf = resolve_unit_active_frac(br, l) if unit_sparse else None
        sg = br.shared_gates if br is not None else shared_gates
        ns = br.nmda_slots if br is not None else nmda_slots
        lo, hi = br.linear1.pot_cand_range if br is not None else (pot_cand_low, pot_cand_high)
        pc = lo if lo == hi else [lo, hi]
        pec = (pot_eps * hidden / lo) if lo == hi else [pot_eps * hidden / hi, pot_eps * hidden / lo]
        pps = br.linear1.pot_per_step if br is not None else pot_per_step
        return dict(base_repo=base_repo, layer=l, layer_type=ltype, hidden_size=hidden, branch_inter=inter,
                    batch_size=batch_size, gate_slots=gate_slots, nmda_slots=ns, general_frac=general_frac,
                    block_size=block_size, branch_format=BRANCH_FORMAT, shared_gates=sg,
                    nmda_live_cadence=nmda_live_cadence, gate_eps=gate_eps, pot_eps=pot_eps,
                    pot_cand=pc, pot_eps_cand=pec, pot_per_step=pps, gated_gain=gated_gain,
                    gated_open_slots=gated_open_slots, gated_gain_learnable=gated_gain_learnable,
                    init_general_from_orig=init_general_from_orig, target_error_corr=target_error_corr,
                    unit_active_frac=uaf, unit_scope=unit_scope)

    def load_layer(l, entry, base_dir=None, for_training=False):
        # 9B4.1 / v5.1: loads '9B4.1' checkpoints natively and auto-migrates legacy '9B3.8w-1h' checkpoints.
        # for_training=True keeps fp32 dense weights (skips compact_frozen_ and enable_frozen_bf16_) for Stage 2 re-healing.
        src_dir = distill_dir if base_dir is None else base_dir
        ck = torch.load(os.path.join(src_dir, entry['file']), map_location=dev, weights_only=True)
        c = ck['config']
        fmt = c.get('branch_format')
        if fmt not in (BRANCH_FORMAT, '9B3.8w-1h'):
            raise ValueError(f'layer {l} ({entry["file"]}) was saved with branch format {fmt!r}, this '
                             f'script supports {BRANCH_FORMAT!r} and legacy \'9B3.8w-1h\'; retrain layer {l}')
        for key, want in (('layer', l), ('base_repo', base_repo), ('hidden_size', hidden), ('batch_size', batch_size),
                          ('gate_slots', gate_slots)):
            if c[key] != want:
                raise ValueError(f'layer {l} was saved with {key} = {c[key]!r}, this run has {want!r}; '
                                 f'the gate state shapes depend on it (set it back, or retrain layer {l})')
        layer_nmda_slots = int(c['nmda_slots'])
        if layer_nmda_slots <= 0:
            raise ValueError(f'layer {l} has invalid nmda_slots = {layer_nmda_slots!r}')
        layer_pot_cand = c.get('pot_cand', pot_cand)
        layer_pot_per_step = int(c.get('pot_per_step', pot_per_step))
        diffs = []
        if layer_nmda_slots != nmda_slots:
            diffs.append(f'nmda_slots={layer_nmda_slots}')
        cur_pc = pot_cand_low if pot_cand_low == pot_cand_high else [pot_cand_low, pot_cand_high]
        if (list(layer_pot_cand) if isinstance(layer_pot_cand, tuple) else layer_pot_cand) != cur_pc:
            diffs.append(f'pot_cand={layer_pot_cand}')
        if layer_pot_per_step != pot_per_step:
            diffs.append(f'pot_per_step={layer_pot_per_step}')
        saved_scope = c.get('unit_scope')
        if not for_training and saved_scope is not None and saved_scope != unit_scope:
            print(f'warning: layer {l} was saved with unit_scope={saved_scope!r}, current script has unit_scope={unit_scope!r}')
        if diffs:
            print(f'layer {l}: using saved {", ".join(diffs)}')
        sg_flag = c.get('shared_gates', shared_gates) if fmt == BRANCH_FORMAT else shared_gates
        br = new_branch(c['branch_inter'], shared_gates_flag=sg_flag, nmda_slots_n=layer_nmda_slots,
                        pot_cand_range=layer_pot_cand, pot_per_step_n=layer_pot_per_step)
        if fmt == '9B3.8w-1h':
            sg_note = ', shared_gates=True from stream 0' if br.shared_gates else ''
            print(f'layer {l}: migrating legacy \'9B3.8w-1h\' checkpoint to {BRANCH_FORMAT!r} '
                  f'(gated-only buffers, compressed dtypes, bit-packed donor_init{sg_note}; general-row NMDA dropped)')
            br.load_from_legacy_state_dict(ck['state_dict'])
        else:
            sd = ck['state_dict']
            if 'linear1.pot_cand_len' not in sd:
                sd = dict(sd)
                sd['linear1.pot_cand_len'] = br.linear1.pot_cand_len
            br.load_state_dict(sd)
        br.requires_grad_(False)
        br.eval()
        if 'unit_active_frac' in c:
            br.__dict__['unit_active_frac'] = c['unit_active_frac']
        elif unit_sparse:
            br.__dict__['unit_active_frac'] = _LEGACY_UNIT_ACTIVE_FRAC.get(l)
        if not for_training:
            if compact_frozen:
                freed = br.compact_frozen_()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                print(f'layer {l}: gated rows stored compactly ({freed / 2**20:.0f} MB freed)')
            if frozen_bf16_gemm:
                freed_bf = br.enable_frozen_bf16_()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                print(f'layer {l}: frozen dense GEMMs cast to bfloat16 ({freed_bf / 2**20:.0f} MB freed)')
        br._rows_ready = {i for i in range(br.n_gate_seq) if bool(br.rows_init[i])}
        br.__dict__['_scale_seen'] = bool(br.scale_set)
        br.__dict__['_out_seen'] = bool(br.out_set)
        gsc = br.__dict__.get('_gate_sort_cache')
        if gsc is not None:
            gsc.invalidate()
        for k_c in ('_pot_cand', '_pot_cand_stale', '_pot_donors', '_cand_max', '_pot_cand_aux_cache'):
            br.linear1.__dict__.pop(k_c, None)
        return br

    # ---- the replaced layers this run builds on ----
    if not train_layers:
        for l in replaced:
            if l == target:
                src_dir, _, is_imp = layer_sources[str(l)]
                if is_imp:
                    print(f'layer {l} was imported from {src_dir}: retraining it from scratch and saving into {distill_dir}')
                else:
                    print(f'layer {l} was replaced before: retraining it from scratch (its earlier weights are not loaded; the '
                          f'old file is kept as {os.path.basename(layer_path(l, ".prev"))} when this run saves)')
                continue
            if l not in slots:
                print(f'warning: saved layer {l} is not in replace_layer_types {replace_layer_types}; skipped')
                continue
            src_dir, entry, is_imp = layer_sources[str(l)]
            br_l = load_layer(l, entry, base_dir=src_dir)
            slots[l].set_branch(br_l)
            m = entry.get('metrics', {})
            tag = f'imported from {src_dir}' if is_imp else 'loaded'
            uaf_s = f', unit_active_frac {resolve_unit_active_frac(br_l, l)}' if unit_sparse else ''
            print(f'{tag} replaced layer {l} ({"DeltaNet" if slots[l].is_deltanet else "full_attn"}, '
                  f'version {entry["version"]}{uaf_s}, '
                  f'distill error {m.get("val_distill_err", float("nan")):.4f}, KL {m.get("val_kl", float("nan")):.4f})')
        merged_man = {'layers': active_entries}
        for l, o in stale_layers(merged_man):
            if l != target:
                print(f'warning: layer {l} was distilled on inputs from a different version of layer {o} (or before/without '
                      f'it); its inputs have changed since, retraining layer {l} is recommended')
    branch = None
    has_lower_replaced = False
    if target is not None:
        branch = new_branch(branch_inter)
        slots[target].set_branch(branch)
        has_lower_replaced = any(l < target and slots[l].branch is not None for l in slots)
        n_branch = sum(p.numel() for n, p in branch.named_parameters() if n != 'nmda_w1')
        lkind = 'Gated DeltaNet' if slots[target].is_deltanet else 'full attention'
        corr_s = f', target_error_corr {target_error_corr:g}' if has_lower_replaced else ' (no lower replaced layers yet)'
        print(f'this run replaces layer {target} ({lkind}{corr_s}): a {n_branch / 1e6:.1f} M parameter gated branch '
              f'(branch_inter {branch_inter}), plus {branch.nmda_w1.numel() / 1e6:.1f} M per-value NMDA term weights')

    def set_modes(target_mode):
        # every replaced layer is a student; the layer(s) being trained get target_mode ('teacher' = still the original)
        for l, s in slots.items():
            if s.branch is None:
                s.mode = 'teacher'
            elif l == target or l in train_layers_set:
                s.mode = target_mode
            else:
                s.mode = 'student'

    def all_teacher():
        for s in slots.values():
            s.mode = 'teacher'

    frozen = [s.branch for l, s in slots.items() if s.branch is not None and l != target and l not in train_layers_set]

    def frozen_live_for(frozen_list, on, step=0, commit=True):
        # 9B4.1: synced live-NMDA cadence across frozen layers (nmda_live_cadence >= 1; 1 = every step, 0 = off).
        # On skipped steps, frozen layers run read-only NMDA (term1 + existing term2, no tap.context/search, no aging).
        should_update = frozen_nmda_live and nmda_live_cadence > 0 and (step % nmda_live_cadence == 0)
        for fb in frozen_list:
            if on:
                fb.nmda_live = should_update
            else:
                if commit:
                    fb.commit_nmda()
                else:
                    fb.clear_nmda_pending()
                fb.nmda_live = False

    def frozen_live(on, step=0, commit=True):
        frozen_live_for(frozen, on, step=step, commit=commit)

    # ---- data: the first val_docs documents are the validation set, training streams start after them ----
    try:
        ds = load_dataset(dataset_name, name=dataset_config, split='train', streaming=True)
    except ValueError as e:
        # the config list comes from the dataset's README; a broken cached README (0-byte placeholder from an earlier
        # failed download) hides every config. Fall back to the config's files directly (fineweb-edu's 'sample-10BT'
        # is data_files sample/10BT/*): the same documents in the same order
        if 'BuilderConfig' not in str(e):
            raise
        files = f'hf://datasets/{dataset_name}/{dataset_config.replace("-", "/", 1)}/*.parquet'
        print(f'warning: {e}; streaming {files} directly instead')
        ds = load_dataset('parquet', data_files={'train': files}, split='train', streaming=True)
    val_tokens = []
    val_it = iter(ds)
    for i, ex in enumerate(val_it):
        if i >= val_docs:
            break
        val_tokens.extend(tokenizer(ex['text'], add_special_tokens=False)['input_ids'] + [eos_id])
    if hasattr(val_it, 'close'): # 9B3.8: closed now, not by the garbage collector at exit (see TokenStreams.close)
        val_it.close()
    del val_it
    val_tokens = torch.tensor(val_tokens, dtype=torch.long)
    assert len(val_tokens) > block_size + 1, 'not enough validation tokens'
    gval = torch.Generator().manual_seed(seed)
    val_ix = torch.randint(len(val_tokens) - block_size - 1, (eval_batches, batch_size), generator=gval)
    _train_raw = TokenStreams(ds.skip(val_docs), tokenizer, eos_id, batch_size, block_size)
    train = PrefetchTokenStreams(_train_raw) if async_data_prefetch else _train_raw
    print(f'validation: {len(val_tokens)} tokens from {val_docs} documents, {eval_batches} fixed batches of {batch_size} x {block_size}')

    def val_batch(j):
        ix = val_ix[j]
        return (torch.stack([val_tokens[i:i + block_size] for i in ix]),
                torch.stack([val_tokens[i + 1:i + block_size + 1] for i in ix]))

    # ---- the losses ----
    def _teacher_capture_target(xb):
        # 9B4.0: run layers 0..target in teacher mode (no grad) -> (x_t, y_t_orig, h_t_mid)
        slot = slots[target]
        all_teacher()
        slot.mode = 'teacher_capture'
        slot.out = None
        with torch.no_grad():
            try:
                text_model(input_ids=xb.to(dev), use_cache=False)
            except StopForward:
                pass
        if slot.out is None:
            raise RuntimeError(f'layer {target} did not run in teacher_capture mode')
        out = slot.out
        slot.out = None
        return out

    def distill_forward(xb, return_drift=False, teacher_ref=None):
        # runs the model up to the layer being replaced (StopForward skips the rest). When any layer below `target`
        # has been replaced, runs a no-grad teacher pass first (unless teacher_ref is provided) so SwappableMLP forms
        # the error-corrected target y_t_orig - target_error_corr * (h_s_mid - h_t_mid)
        slot = slots[target]
        t_ref = teacher_ref
        if t_ref is None and has_lower_replaced and (target_error_corr != 0.0 or return_drift):
            _, y_t_orig, h_t_mid = _teacher_capture_target(xb)
            t_ref = (h_t_mid, y_t_orig)
        set_modes('distill')
        slot._teacher_ref = t_ref
        slot.out = None
        try:
            try:
                text_model(input_ids=xb.to(dev), use_cache=False)
            except StopForward:
                pass
            if slot.out is None:
                raise RuntimeError(f'layer {target} did not run in distill mode')
            out = slot.out
        finally:
            slot._teacher_ref = None
            slot.out = None
        pred, tgt, h_s_mid, h_t_mid, y_t_orig = out
        if return_drift:
            return pred, tgt, h_s_mid, h_t_mid, y_t_orig
        return pred, tgt

    def distill_err(pred, tgt, mode='relative', br=None):
        # relative squared error: 0 = the original MLP exactly, 1 = no better than outputting 0; 'channel': every channel
        # divided by its RMS first (see distill_loss)
        if mode == 'channel':
            s = (slots[target].branch if br is None else br).out_scale
            pred, tgt = pred / s, tgt / s
        return (pred - tgt).pow(2).sum() / tgt.pow(2).sum().clamp(min=1e-12)

    def final_hidden(xb):
        hs = text_model(input_ids=xb.to(dev), use_cache=False).last_hidden_state
        return hs.reshape(-1, hs.size(-1))

    def kl_ce_sum(hs_s, hs_t, ys, teacher_ce=False):
        # one chunk: [KL(teacher || student) summed over tokens, student CE sum, teacher CE sum (0 unless teacher_ce:
        # only evaluation reports it, so training does not pay for it)]; the teacher side carries no gradient
        T = heal_temperature
        ls = lm_head(hs_s).float()
        with torch.no_grad():
            lt = lm_head(hs_t).float()
            log_pt = F.log_softmax(lt if T == 1.0 else lt / T, dim=-1)
            ce_t = F.cross_entropy(lt, ys, reduction='sum') if teacher_ce else lt.new_zeros(())
            del lt
        log_qs = F.log_softmax(ls if T == 1.0 else ls / T, dim=-1)
        kl = (log_pt.exp() * (log_pt - log_qs)).sum() * T ** 2
        ce_s = F.cross_entropy(ls, ys, reduction='sum')
        return torch.stack([kl, ce_s, ce_t])

    def e2e_losses(xb, yb, return_loss=False):
        # 4.7: when grad is enabled and return_loss=True, uses single-pass analytical ChunkedKLCE (zero recomputation);
        # otherwise preserves exact (KL, student CE, teacher CE) tuple.
        all_teacher()
        with torch.no_grad():
            hs_t = final_hidden(xb)
        set_modes('student')
        hs_s = final_hidden(xb)
        ys = yb.reshape(-1).to(dev)
        if torch.is_grad_enabled() and return_loss:
            loss, kl_m, ce_m = ChunkedKLCE.apply(
                hs_s, hs_t, ys, lm_head.weight, lm_head.bias,
                heal_temperature, heal_kl_weight, heal_ce_weight, ce_chunk)
            return loss, kl_m, ce_m, kl_m.new_zeros(())
        total = torch.zeros(3, device=dev)
        for i in range(0, ys.numel(), ce_chunk):
            sl = slice(i, i + ce_chunk)
            if torch.is_grad_enabled():
                total = total + checkpoint(kl_ce_sum, hs_s[sl], hs_t[sl], ys[sl], use_reentrant=False)
            else:
                total = total + kl_ce_sum(hs_s[sl], hs_t[sl], ys[sl], True)
        total = total / ys.numel()
        if return_loss:
            return heal_kl_weight * total[0] + heal_ce_weight * total[1], total[0], total[1], total[2]
        return total[0], total[1], total[2]

    def train_mode(on):
        # the base model is only put in train mode for gradient checkpointing (its dropout is 0); frozen branches stay eval
        outer.train(on)
        if branch is not None:
            branch.train(on)
        for l in train_layers:
            if slots[l].branch is not None:
                slots[l].branch.train(on)

    @torch.no_grad()
    def estimate_distill():
        was, was_outer = branch.training, outer.training
        outer.eval()
        branch.eval()
        set_modes('distill')
        s = branch.out_scale
        acc = torch.zeros(6, dtype=torch.float64, device=dev) # rel num/den, channel num/den, rel-without-position-0 num/den
        drift = torch.zeros(4, dtype=torch.float64, device=dev) # in_num, in_den, out_num, out_den
        has_drift = False
        cos = 0.0
        branch.set_diag(collect=True) # 9B3.6: open-slot counts and the gated energy share, on the normal pass
        branch.active_report() # 9B3.7-sparse: drop the training steps' counts, measure the eval pass only
        need_extra_pass = eval_gated_ablation or (unit_sparse and eval_mask_off)
        cached_refs = [] if (has_lower_replaced and need_extra_pass) else None
        try:
            for j in range(eval_batches):
                pred, tgt, h_s_mid, h_t_mid, y_t_orig = distill_forward(val_batch(j)[0], return_drift=True)
                if cached_refs is not None:
                    cached_refs.append((h_t_mid.cpu() if h_t_mid is not None else None, y_t_orig.cpu()))
                e2, t2 = (pred - tgt).pow(2), tgt.pow(2)
                acc += torch.stack([e2.sum(), t2.sum(), (e2 / s.pow(2)).sum(), (t2 / s.pow(2)).sum(),
                                    e2[:, 1:].sum(), t2[:, 1:].sum()]).double()
                cos += float(F.cosine_similarity(pred, tgt, dim=-1).mean())
                if h_s_mid is not None and h_t_mid is not None:
                    has_drift = True
                    hs_m, ht_m = h_s_mid.float(), h_t_mid.float()
                    ht_o = ht_m + y_t_orig.float()
                    hs_o = hs_m + pred.float()
                    drift += torch.stack([(hs_m - ht_m).pow(2).sum(), ht_m.pow(2).sum(),
                                          (hs_o - ht_o).pow(2).sum(), ht_o.pow(2).sum()]).double()
            open_st, energy_st = branch.linear1.open_stats, branch.energy_stats
            active_frac = branch.active_report() # 9B3.7-sparse (None unless unit_sparse)
            sd, branch.sparse_diag = branch.sparse_diag, None # 9B3.8 (ethan-8b): the normal pass's sparsity diagnostics
            sd_rep = sd.report() if sd is not None else {}
            abl = None
            if eval_gated_ablation: # 9B3.6: the same batches with the gated units' h zeroed
                branch.set_diag(ablate=True)
                acc_a = torch.zeros(2, dtype=torch.float64, device=dev)
                for j in range(eval_batches):
                    t_ref = (None if cached_refs[j][0] is None else cached_refs[j][0].to(dev),
                             cached_refs[j][1].to(dev)) if cached_refs is not None else None
                    pred, tgt = distill_forward(val_batch(j)[0], teacher_ref=t_ref)
                    acc_a += torch.stack([(pred - tgt).pow(2).sum(), tgt.pow(2).sum()]).double()
                abl = acc_a.tolist()
            rel_off = None
            if unit_sparse and eval_mask_off: # 9B3.8 (ethan-8b): the same batches without the k-WTA mask
                branch.set_diag()
                branch.mask_off = True
                acc_m = torch.zeros(2, dtype=torch.float64, device=dev)
                try:
                    for j in range(eval_batches):
                        t_ref = (None if cached_refs[j][0] is None else cached_refs[j][0].to(dev),
                                 cached_refs[j][1].to(dev)) if cached_refs is not None else None
                        pred, tgt = distill_forward(val_batch(j)[0], teacher_ref=t_ref)
                        acc_m += torch.stack([(pred - tgt).pow(2).sum(), tgt.pow(2).sum()]).double()
                finally:
                    branch.mask_off = False
                rel_off = acc_m.tolist()
        finally:
            cached_refs = None
            branch.set_diag()
            branch.sparse_diag = None
        branch.train(was)
        outer.train(was_outer)
        a = acc.tolist()
        r = lambda n, d: n / max(d, 1e-12)
        m = {'rel': r(a[0], a[1]), 'channel': r(a[2], a[3]), 'rel_no_pos0': r(a[4], a[5]), 'cos': cos / eval_batches}
        if has_drift:
            dr = drift.tolist()
            m['drift_in'] = math.sqrt(r(dr[0], dr[1]))
            m['drift_out'] = math.sqrt(r(dr[2], dr[3]))
        if open_st is not None:
            o = open_st.tolist()
            m['open_slots'] = r(o[0], o[1])
        if energy_st is not None:
            e = energy_st.tolist()
            m['gated_energy'] = r(e[0], e[1])
        if abl is not None:
            m['rel_ablate'] = r(abl[0], abl[1])
        if active_frac is not None:
            m['active'] = active_frac
        m.update(sd_rep) # 9B3.8 (ethan-8b): corr_cnt_h, fire rates, ... (empty unless unit_sparse)
        if rel_off is not None:
            m['rel_mask_off'] = r(rel_off[0], rel_off[1])
        return m

    def distill_report(m):
        out = (f'distill error {m["rel"]:.4f} (per-channel {m["channel"]:.4f}, without position 0 '
               f'{m["rel_no_pos0"]:.4f}, cosine {m["cos"]:.4f})')
        # 9B3.6 diagnostics
        if 'rel_ablate' in m:
            out += f', with gated units zeroed {m["rel_ablate"]:.4f} (gated contribution {m["rel_ablate"] - m["rel"]:+.4f})'
        if 'gated_energy' in m:
            out += f', gated share of h energy {m["gated_energy"]:.4f}'
        if 'open_slots' in m:
            out += f', open slots per gated neuron {m["open_slots"]:.2f}'
        elif 'gated_energy' in m: # diagnostics ran, but the open count needs the Triton OpenFirst path (CUDA, float32)
            out += ', open slots per gated neuron n/a (no Triton OpenFirst path)'
        if 'active' in m: # 9B3.7-sparse / 9B4.0
            frac = resolve_unit_active_frac(branch, target)
            out += (f', active {"gated " if unit_scope == "gated" else ""}units {m["active"]:.4f} (min_open {unit_min_open}, '
                    f'budget {frac}, rank {unit_rank}, scope {unit_scope})')
        if 'drift_in' in m: # 9B4.0: residual-stream relative RMS drift entering vs leaving layer `target`
            out += f', residual drift {m["drift_in"]:.4f} -> {m["drift_out"]:.4f}'
        if 'rel_mask_off' in m: # 9B3.8 (ethan-8b): > 0 the branch is still better without the mask (not adapted yet)
            out += f', mask off {m["rel_mask_off"]:.4f} (mask cost {m["rel"] - m["rel_mask_off"]:+.4f})'
        if 'corr_cnt_h' in m: # 9B3.8 (ethan-8b)
            out += ', ' + SparseDiag.format(m)
        return out

    @torch.no_grad()
    def estimate_distill_all():
        # 4.6: evaluate all training layers simultaneously (1 teacher pass + 1 student pass per val batch, plus optional
        # gated ablation and mask-off passes), returning per-layer and aggregated diagnostics
        was_outer = outer.training
        was_br = {l: slots[l].branch.training for l in train_layers}
        outer.eval()
        for l in train_layers:
            slots[l].branch.eval()
        acc = {l: torch.zeros(6, dtype=torch.float64, device=dev) for l in train_layers}
        drift = {l: torch.zeros(4, dtype=torch.float64, device=dev) for l in train_layers}
        has_drift = {l: False for l in train_layers}
        cos_sum = {l: 0.0 for l in train_layers}
        acc_a = {l: torch.zeros(2, dtype=torch.float64, device=dev) for l in train_layers} if eval_gated_ablation else None
        acc_m = {l: torch.zeros(2, dtype=torch.float64, device=dev) for l in train_layers} if (unit_sparse and eval_mask_off) else None
        for l in train_layers:
            br_l = slots[l].branch
            br_l.set_diag(collect=True)
            br_l.active_report()

        def _run_eval_pass(cb):
            for j in range(eval_batches):
                xb = val_batch(j)[0].to(dev)
                all_teacher()
                for l in train_layers:
                    slots[l].mode = 'teacher_capture_all'
                    slots[l]._teacher_ref = None
                    slots[l]._distill_cb = None
                text_model(input_ids=xb, use_cache=False)
                for l in train_layers:
                    slots[l].mode = 'eval_distill_all'
                    slots[l]._distill_cb = cb
                try:
                    text_model(input_ids=xb, use_cache=False)
                finally:
                    for l in train_layers:
                        slots[l]._distill_cb = None
                        slots[l]._teacher_ref = None
                        slots[l].h_mid = None

        try:
            def _cb_normal(l, pred, tgt, h_s_mid, h_t_mid, y_t_orig):
                s = slots[l].branch.out_scale
                e2, t2 = (pred - tgt).pow(2), tgt.pow(2)
                acc[l] += torch.stack([e2.sum(), t2.sum(), (e2 / s.pow(2)).sum(), (t2 / s.pow(2)).sum(),
                                       e2[:, 1:].sum(), t2[:, 1:].sum()]).double()
                cos_sum[l] += float(F.cosine_similarity(pred, tgt, dim=-1).mean())
                if h_s_mid is not None and h_t_mid is not None:
                    has_drift[l] = True
                    hs_m, ht_m = h_s_mid.float(), h_t_mid.float()
                    ht_o = ht_m + y_t_orig.float()
                    hs_o = hs_m + pred.float()
                    drift[l] += torch.stack([(hs_m - ht_m).pow(2).sum(), ht_m.pow(2).sum(),
                                             (hs_o - ht_o).pow(2).sum(), ht_o.pow(2).sum()]).double()
            _run_eval_pass(_cb_normal)
            open_st = {l: slots[l].branch.linear1.open_stats for l in train_layers}
            energy_st = {l: slots[l].branch.energy_stats for l in train_layers}
            active_frac = {l: slots[l].branch.active_report() for l in train_layers}
            sd_rep = {}
            for l in train_layers:
                br_l = slots[l].branch
                sd, br_l.sparse_diag = br_l.sparse_diag, None
                sd_rep[l] = sd.report() if sd is not None else {}

            if eval_gated_ablation:
                for l in train_layers:
                    slots[l].branch.set_diag(ablate=True)
                def _cb_abl(l, pred, tgt, *_):
                    acc_a[l] += torch.stack([(pred - tgt).pow(2).sum(), tgt.pow(2).sum()]).double()
                _run_eval_pass(_cb_abl)

            if unit_sparse and eval_mask_off:
                for l in train_layers:
                    br_l = slots[l].branch
                    br_l.set_diag()
                    br_l.mask_off = True
                try:
                    def _cb_mask(l, pred, tgt, *_):
                        acc_m[l] += torch.stack([(pred - tgt).pow(2).sum(), tgt.pow(2).sum()]).double()
                    _run_eval_pass(_cb_mask)
                finally:
                    for l in train_layers:
                        slots[l].branch.mask_off = False
        finally:
            for l in train_layers:
                br_l = slots[l].branch
                br_l.set_diag()
                br_l.sparse_diag = None
                br_l.train(was_br[l])
                if was_br[l]:
                    br_l.clear_eval_caches()
            outer.train(was_outer)

        r = lambda n, d: n / max(d, 1e-12)
        per_layer = {}
        for l in train_layers:
            a = acc[l].tolist()
            ml = {'rel': r(a[0], a[1]), 'channel': r(a[2], a[3]), 'rel_no_pos0': r(a[4], a[5]), 'cos': cos_sum[l] / eval_batches}
            if has_drift[l]:
                dr = drift[l].tolist()
                ml['drift_in'] = math.sqrt(r(dr[0], dr[1]))
                ml['drift_out'] = math.sqrt(r(dr[2], dr[3]))
            if open_st[l] is not None:
                o = open_st[l].tolist()
                ml['open_slots'] = r(o[0], o[1])
            if energy_st[l] is not None:
                e = energy_st[l].tolist()
                ml['gated_energy'] = r(e[0], e[1])
            if acc_a is not None:
                ab = acc_a[l].tolist()
                ml['rel_ablate'] = r(ab[0], ab[1])
            if active_frac[l] is not None:
                ml['active'] = active_frac[l]
            ml.update(sd_rep[l])
            if acc_m is not None:
                am = acc_m[l].tolist()
                ml['rel_mask_off'] = r(am[0], am[1])
            per_layer[l] = ml

        nl = max(len(train_layers), 1)
        mean_m = {k: sum(per_layer[l][k] for l in train_layers) / nl for k in ('rel', 'channel', 'rel_no_pos0', 'cos')}
        for k in ('open_slots', 'gated_energy', 'rel_ablate', 'active', 'rel_mask_off'):
            vals = [per_layer[l][k] for l in train_layers if k in per_layer[l]]
            if vals:
                mean_m[k] = sum(vals) / len(vals)
        last_l = train_layers[-1]
        if 'drift_out' in per_layer[last_l]:
            mean_m['final_drift_out'] = per_layer[last_l]['drift_out']
        worst_l = max(train_layers, key=lambda l: per_layer[l]['rel'])
        best_l = min(train_layers, key=lambda l: per_layer[l]['rel'])
        return {'per_layer': per_layer, 'mean': mean_m,
                'worst_layer': worst_l, 'worst_rel': per_layer[worst_l]['rel'],
                'best_layer': best_l, 'best_rel': per_layer[best_l]['rel']}

    def distill_all_report(dm_all):
        m = dm_all['mean']
        out = (f'mean distill error {m["rel"]:.4f} (min L{dm_all["best_layer"]}={dm_all["best_rel"]:.4f}, '
               f'max L{dm_all["worst_layer"]}={dm_all["worst_rel"]:.4f}; per-channel {m["channel"]:.4f}, '
               f'no-pos0 {m["rel_no_pos0"]:.4f}, cosine {m["cos"]:.4f})')
        if 'rel_ablate' in m:
            out += f', gated zeroed {m["rel_ablate"]:.4f} (contrib {m["rel_ablate"] - m["rel"]:+.4f})'
        if 'gated_energy' in m:
            out += f', gated h energy {m["gated_energy"]:.4f}'
        if 'open_slots' in m:
            out += f', open slots {m["open_slots"]:.2f}'
        if 'active' in m:
            out += f', active units {m["active"]:.4f}'
        if 'final_drift_out' in m:
            out += f', final drift {m["final_drift_out"]:.4f}'
        if 'rel_mask_off' in m:
            out += f', mask off {m["rel_mask_off"]:.4f} (cost {m["rel"] - m["rel_mask_off"]:+.4f})'
        return out

    def all_gates_summary():
        fills = [float(slots[l].branch.gates1_fill.float().mean()) for l in train_layers if slots[l].branch.gates1_fill.numel()]
        gains = [float(slots[l].branch.linear1.log_gain[~slots[l].branch.linear1.general].exp().mean())
                 for l in train_layers if (~slots[l].branch.linear1.general).any()]
        fs = f'gates1 fill mean {sum(fills) / len(fills) / gate_slots:.3f} ({sum(fills) / len(fills):.1f}/{gate_slots})' if fills else 'gates1 n/a'
        gs = f'gated gain mean {sum(gains) / len(gains):.2f}' if gains else 'gain n/a'
        return f'{fs} | {gs}'

    @torch.no_grad()
    def estimate_e2e(target_mode='student'):
        # target_mode 'teacher': the student without this run's layer(s) (the replaced layers from earlier runs only)
        was_outer = outer.training
        was_br = {l: s.branch.training for l, s in slots.items() if s.branch is not None}
        outer.eval()
        for l in was_br:
            slots[l].branch.eval()
        kl = ce_s = ce_t = 0.0
        try:
            for j in range(eval_batches):
                xb, yb = val_batch(j)
                all_teacher()
                hs_t = final_hidden(xb)
                set_modes(target_mode)
                hs_s = final_hidden(xb)
                ys = yb.reshape(-1).to(dev)
                tot = torch.zeros(3, device=dev)
                for i in range(0, ys.numel(), ce_chunk):
                    sl = slice(i, i + ce_chunk)
                    tot += kl_ce_sum(hs_s[sl], hs_t[sl], ys[sl], True)
                tot = (tot / ys.numel()).tolist()
                kl, ce_s, ce_t = kl + tot[0], ce_s + tot[1], ce_t + tot[2]
        finally:
            outer.train(was_outer)
            for l, w in was_br.items():
                slots[l].branch.train(w)
                if w:
                    slots[l].branch.clear_eval_caches()
        n = eval_batches
        return kl / n, ce_s / n, ce_t / n

    def e2e_report(tag, res):
        kl, ce_s, ce_t = res
        return f'{tag}: KL(teacher||student) {kl:.4f}, student loss {ce_s:.4f}, teacher loss {ce_t:.4f} (delta {ce_s - ce_t:+.4f})'

    def make_optimizer(lr, br=None, reset_nmda=True, weight_decay=None):
        # only the branch trains; no weight decay on the DEXAT parameters (as in v11), nor on 9B3.6's log_gain (decay would
        # pull every gain towards 1)
        br = branch if br is None else br
        dexat_names = {'bias1', 'bias2', 'interval1', 'interval2', 'deviation', 'dep_s_bias', 'dep_l_bias', 'dep_s_int', 'dep_l_int', 'dep_dev',
                       'log_gain'}
        # 9B3.1: nmda_w1 is not in it (GatedBranch.nmda_step trains it with a masked Adam), and its Adam state starts fresh
        dexat_params = [p for n, p in br.named_parameters() if n.rsplit('.', 1)[-1] in dexat_names]
        other_params = [p for n, p in br.named_parameters() if n.rsplit('.', 1)[-1] not in dexat_names | {'nmda_w1'}]
        if reset_nmda:
            br.reset_nmda_adam()
        use_fused = (dev.type == 'cuda')
        other_grp = {'params': other_params} if weight_decay is None else {'params': other_params, 'weight_decay': float(weight_decay)}
        groups = [other_grp, {'params': dexat_params, 'weight_decay': 0.0}]
        try:
            return torch.optim.AdamW(groups, lr=lr, fused=use_fused)
        except (TypeError, RuntimeError):
            return torch.optim.AdamW(groups, lr=lr)

    def save_layer(path, metrics, l=None, br=None):
        l_idx = target if l is None else l
        br_obj = branch if br is None else br
        tmp = path + '.tmp'
        with open(tmp, 'wb') as f:
            torch.save({'state_dict': br_obj.state_dict(), 'config': branch_config(l_idx, branch_inter, br_obj), 'metrics': metrics}, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)

    if train_layers:
        # ---- 4.6: all-layer simultaneous distillation + 1 final end-to-end healing pass + 500-step snapshot/resume ----
        expected_hyper = dict(
            base_repo=base_repo, hidden_size=hidden, branch_inter=branch_inter,
            batch_size=batch_size, block_size=block_size, gate_slots=gate_slots,
            nmda_slots=nmda_slots, shared_gates=shared_gates, unit_sparse=unit_sparse,
            unit_scope=unit_scope,
            general_frac=general_frac, branch_format=BRANCH_FORMAT, heal_groups=heal_groups,
            pot_cand=(pot_cand_low, pot_cand_high), pot_per_step=pot_per_step,
            replace_layer_types=tuple(replace_layer_types),
        )
        n_groups = max(1, min(int(heal_groups), len(train_layers)))
        heal_layer_groups = [train_layers[i * len(train_layers) // n_groups:(i + 1) * len(train_layers) // n_groups]
                             for i in range(n_groups)]

        def _save_snapshot(stage, heal_group, next_step, optimizers=None, fb=None):
            save_train_ckpt_files(
                stage=stage, heal_group=heal_group, next_step=next_step,
                train_layers=train_layers,
                branches={l: slots[l].branch for l in train_layers},
                branch_cfg_fn=lambda l, br: branch_config(l, branch_inter, br),
                optimizers=optimizers, stream=train, first_batch=fb,
                meta_extra={'res0': res0, 'dm1': dm1, 'res1': res1},
                hyper=expected_hyper, dev=dev,
            )

        res0 = None
        dm1 = None
        res1 = None
        first_batch = None
        resume_stage = 'distill'
        start_distill_step = 0
        start_heal_group = 0
        start_heal_step = 0
        resumed_distill_opts = None
        resumed_heal_opts = None

        loaded_ckpt = load_train_ckpt_meta(expected_hyper=expected_hyper)
        if loaded_ckpt is not None:
            slot_dir, meta = loaded_ckpt
            if list(meta['train_layers']) != list(train_layers):
                raise ValueError(f'training snapshot train_layers {meta["train_layers"]} != current {train_layers}')
            resume_stage = meta['stage']
            if resume_stage == 'distill':
                start_distill_step = int(meta['next_step'])
            elif resume_stage == 'heal':
                start_distill_step = distill_iters
                start_heal_group = int(meta['heal_group'])
                start_heal_step = int(meta['next_step'])
            else:
                raise ValueError(f'unknown training snapshot stage {resume_stage!r}')
            extra = meta.get('extra', {})
            res0 = extra.get('res0')
            dm1 = extra.get('dm1')
            res1 = extra.get('res1')
            first_batch = meta.get('first_batch')
            if meta.get('stream_state') is not None:
                train.load_state_dict(meta['stream_state'])
            print(f'resuming from snapshot ({slot_dir}): stage={resume_stage}, '
                  f'heal_group={meta["heal_group"]}, next_step={meta["next_step"]}')
            # Instantiate all branches and load one layer file at a time from CPU (zero peak VRAM spike)
            for l in train_layers:
                slots[l].set_branch(new_branch(branch_inter))
            if resume_stage == 'distill' and start_distill_step > 0:
                resumed_distill_opts = {l: make_optimizer(distill_lr, br=slots[l].branch, reset_nmda=False, weight_decay=distill_weight_decay)
                                        for l in train_layers}
                opt_map = resumed_distill_opts
            elif resume_stage == 'heal' and start_heal_step > 0 and start_heal_group < len(heal_layer_groups):
                resumed_heal_opts = {l: make_optimizer(heal_lr, br=slots[l].branch, reset_nmda=False, weight_decay=heal_weight_decay)
                                     for l in heal_layer_groups[start_heal_group]}
                opt_map = resumed_heal_opts
            else:
                opt_map = {}
            for l in train_layers:
                lp = os.path.join(slot_dir, f'layer{int(l):02d}.pt')
                ck = torch.load(lp, map_location='cpu', weights_only=False)
                restore_branch_from_ckpt(slots[l].branch, ck, dev, optimizer=opt_map.get(l))
                del ck
            if meta.get('rng_cpu') is not None:
                torch.set_rng_state(meta['rng_cpu'])
            if meta.get('rng_cuda') is not None and dev.type == 'cuda':
                torch.cuda.set_rng_state(meta['rng_cuda'], dev)
            if dev.type == 'cuda':
                torch.cuda.empty_cache()
        elif import_source_dir:
            # ---- v5.1 Option A: import all 32 layers from import_source_dir (read-only), skip Stage 1, run Stage 2 ----
            src_dir = import_source_dir
            if not os.path.isdir(src_dir):
                raise FileNotFoundError(f'import_source_dir {src_dir!r} does not exist (expected saved layers from Stage 1 / v5)')
            src_ckpt = load_train_ckpt_meta(expected_hyper=None, base_dir=src_dir)
            if src_ckpt is not None:
                src_slot_dir, src_meta = src_ckpt
                if list(src_meta['train_layers']) != list(train_layers):
                    raise ValueError(f'source snapshot train_layers {src_meta["train_layers"]} != current {train_layers}')
                print(f'v5.1: importing {len(train_layers)} layers from snapshot {src_slot_dir} '
                      f'(stage={src_meta["stage"]}, next_step={src_meta["next_step"]})')
                for l in train_layers:
                    slots[l].set_branch(new_branch(branch_inter))
                    lp = os.path.join(src_slot_dir, f'layer{int(l):02d}.pt')
                    ck = torch.load(lp, map_location='cpu', weights_only=False)
                    restore_branch_from_ckpt(slots[l].branch, ck, dev, optimizer=None)
                    slots[l].branch.free_nmda_adam()
                    del ck
                if src_meta.get('stream_state') is not None:
                    train.load_state_dict(src_meta['stream_state'])
            else:
                src_man = read_manifest_from(src_dir)
                src_layers = src_man.get('layers', {})
                missing_src = [l for l in train_layers if str(l) not in src_layers
                               or not os.path.exists(os.path.join(src_dir, src_layers[str(l)]['file']))]
                if missing_src:
                    raise FileNotFoundError(f'import_source_dir {src_dir!r} is missing layers {missing_src} '
                                            f'(neither a train_ckpt snapshot nor a complete manifest.json was found)')
                print(f'v5.1: importing all {len(train_layers)} layers from {src_dir}/manifest.json (fp32, read-only)')
                for l in train_layers:
                    entry = src_layers[str(l)]
                    br_l = load_layer(l, entry, base_dir=src_dir, for_training=True)
                    slots[l].set_branch(br_l)
            if revive_gated:
                old_rms_l, new_rms_l = [], []
                for l in train_layers:
                    o_r, n_r = revive_gated_half(slots[l].branch, scale=gated_revive_scale)
                    old_rms_l.append(o_r)
                    new_rms_l.append(n_r)
                print(f'v5.1 Option A: revived gated half across {len(train_layers)} layers '
                      f'(scale={gated_revive_scale}, gated W1 RMS {sum(old_rms_l)/len(old_rms_l):.4f} -> '
                      f'{sum(new_rms_l)/len(new_rms_l):.4f}; gated linear2 cols zeroed; active NMDA synced)')
            if dev.type == 'cuda':
                torch.cuda.empty_cache()
            res0 = estimate_e2e('teacher')
            dm1 = estimate_distill_all()
            res1 = estimate_e2e('student')
            for l in train_layers:
                slots[l].branch.clear_eval_caches()
            if dev.type == 'cuda':
                torch.cuda.empty_cache()
            print(e2e_report('teacher baseline', res0))
            print(f'before v5.1 healing: val {distill_all_report(dm1)} | {all_gates_summary()}')
            print(e2e_report('before v5.1 healing', res1))
            resume_stage = 'heal'
            start_distill_step = distill_iters
            start_heal_group = 0
            start_heal_step = 0
        else:
            # ---- fresh run: teacher baseline + sequential all-layer general init & gate init ----
            res0 = estimate_e2e('teacher')
            print(e2e_report(f'before replacing all {len(train_layers)} layers', res0))

            cal_xbs = [train.next() for _ in range(init_cal_batches)] if (init_general_from_orig or unit_sparse) else None
            first_batch = train.next()
            tf_cal = (distill_teacher_forced_steps > 0)
            # Capture teacher references for first_batch once across all layers (only needed for student-chained init)
            first_teacher_refs = {l: None for l in train_layers}
            if not tf_cal and target_error_corr != 0.0 and len(train_layers) > 1:
                outer.eval()
                all_teacher()
                for l in train_layers:
                    slots[l].mode = 'teacher_capture_all'
                    slots[l]._teacher_ref = None
                with torch.no_grad():
                    text_model(input_ids=first_batch[0].to(dev), use_cache=False)
                for l in train_layers:
                    ref = slots[l]._teacher_ref
                    slots[l]._teacher_ref = None
                    slots[l].h_mid = None
                    if ref is not None and l > train_layers[0]:
                        first_teacher_refs[l] = (ref[0].cpu() if ref[0] is not None else None, ref[1].cpu())

            outer.eval()
            for l in train_layers:
                br_l = new_branch(branch_inter)
                br_l.eval()
                slots[l].set_branch(br_l)
                need_cal = init_general_from_orig or _needs_auto_frac(br_l, l)
                if need_cal:
                    slot = slots[l]
                    has_lower = l > train_layers[0]
                    cal_cache_l = []
                    with torch.no_grad():
                        for item in cal_xbs:
                            xb = item[0].to(dev)
                            if tf_cal:
                                # v5: teacher-forced calibration (1 pass/batch, clean teacher x_t -> y_t_orig)
                                all_teacher()
                                slot.mode = 'capture'
                                slot.out = None
                                try:
                                    text_model(input_ids=xb, use_cache=False)
                                except StopForward:
                                    pass
                                if slot.out is None:
                                    raise RuntimeError(f'layer {l} did not run in capture mode')
                                x_t, y_t_orig, _ = slot.out
                                slot.out = None
                                cal_cache_l.append((x_t.cpu(), y_t_orig.cpu()))
                                del x_t, y_t_orig
                            elif has_lower and target_error_corr != 0.0:
                                all_teacher()
                                slot.mode = 'teacher_capture'
                                slot.out = None
                                try:
                                    text_model(input_ids=xb, use_cache=False)
                                except StopForward:
                                    pass
                                if slot.out is None:
                                    raise RuntimeError(f'layer {l} did not run in teacher_capture mode')
                                x_t, y_t_orig, h_t_mid = slot.out
                                slot.out = None
                                for k, s in slots.items():
                                    s.mode = 'student' if (k < l and s.branch is not None) else 'teacher'
                                slot.mode = 'capture'
                                slot.out = None
                                try:
                                    text_model(input_ids=xb, use_cache=False)
                                except StopForward:
                                    pass
                                if slot.out is None:
                                    raise RuntimeError(f'layer {l} did not run in capture mode')
                                x_s, _, h_s_mid = slot.out
                                slot.out = None
                                if h_s_mid is not None and h_t_mid is not None:
                                    tgt = y_t_orig.float() - float(target_error_corr) * (h_s_mid.float() - h_t_mid.float())
                                else:
                                    tgt = y_t_orig.float()
                                cal_cache_l.append((x_s.cpu(), tgt.cpu(), x_t.cpu(), y_t_orig.cpu()))
                                del x_t, y_t_orig, h_t_mid, x_s, h_s_mid, tgt
                            else:
                                for k, s in slots.items():
                                    s.mode = 'student' if (k < l and s.branch is not None) else 'teacher'
                                slot.mode = 'capture'
                                slot.out = None
                                try:
                                    text_model(input_ids=xb, use_cache=False)
                                except StopForward:
                                    pass
                                if slot.out is None:
                                    raise RuntimeError(f'layer {l} did not run in capture mode')
                                x_s, y_orig, _ = slot.out
                                slot.out = None
                                cal_cache_l.append((x_s.cpu(), y_orig.cpu()))
                                del x_s, y_orig
                    cal_idx = list(range(len(cal_cache_l)))
                    _cap_cached = lambda idx: tuple(t.to(dev) for t in cal_cache_l[idx])
                    if init_general_from_orig:
                        init_general_weights(br_l, slot.orig, cal_idx, _cap_cached, layer_idx=l)
                    elif _needs_auto_frac(br_l, l):
                        auto_pick_unit_active_frac(br_l, slot.orig, cal_idx, _cap_cached, layer_idx=l)
                    del cal_cache_l

                if not tf_cal:
                    # One-time gate + DEXAT base-threshold init for layer l on first_batch (no grad, lower layers in student mode)
                    for k, s in slots.items():
                        s.mode = 'student' if (k < l and s.branch is not None) else 'teacher'
                    slot = slots[l]
                    slot.mode = 'distill'
                    t_ref_cpu = first_teacher_refs[l]
                    first_teacher_refs[l] = None
                    slot._teacher_ref = ((None if t_ref_cpu[0] is None else t_ref_cpu[0].to(dev), t_ref_cpu[1].to(dev))
                                         if t_ref_cpu is not None else None)
                    slot.out = None
                    with torch.no_grad():
                        try:
                            text_model(input_ids=first_batch[0].to(dev), use_cache=False)
                        except StopForward:
                            pass
                    slot._teacher_ref = None
                    slot.out = None
                    slot.h_mid = None
            if tf_cal:
                # v5: single teacher-forced pass initializes gates + DEXAT baseThreshold across all layers at once
                all_teacher()
                for l in train_layers:
                    slots[l].mode = 'distill_teacher_forced'
                    slots[l]._distill_cb = None
                    slots[l]._teacher_ref = None
                with torch.no_grad():
                    text_model(input_ids=first_batch[0].to(dev), use_cache=False)
                for l in train_layers:
                    slots[l].h_mid = None
            del cal_xbs, first_teacher_refs
            for l in train_layers:
                slots[l].branch.clear_eval_caches()
            if dev.type == 'cuda':
                torch.cuda.empty_cache()

        n_branch_one = sum(p.numel() for n, p in slots[train_layers[0]].branch.named_parameters() if n != 'nmda_w1')
        print(f'all-layer training ({len(train_layers)} layers): {n_branch_one / 1e6:.1f} M params + '
              f'{slots[train_layers[0]].branch.nmda_w1.numel() / 1e6:.1f} M NMDA weights per layer '
              f'(ckpt_interval={ckpt_interval}, heal_groups={n_groups}, grad_ckpt={grad_ckpt})')

        # ---- stage 1: simultaneous all-layer local error-corrected MSE distillation ----
        if resume_stage == 'distill':
            if resumed_distill_opts is not None:
                optimizers = resumed_distill_opts
                resumed_distill_opts = None
                for l in train_layers:
                    if slots[l].branch.nmda_w1_m is None:
                        slots[l].branch.reset_nmda_adam()
            else:
                optimizers = {l: make_optimizer(distill_lr, br=slots[l].branch, reset_nmda=True, weight_decay=distill_weight_decay)
                              for l in train_layers}
            gen_hooks = []
            if init_general_from_orig and init_general_freeze_steps > 0 and start_distill_step < init_general_freeze_steps:
                for l in train_layers:
                    gen_hooks.extend(attach_general_freeze_hooks(slots[l].branch))
                print(f'distill: freezing general weights across {len(train_layers)} layers until step {init_general_freeze_steps}')
            outer.eval()
            for l in train_layers:
                slots[l].branch.requires_grad_(True)
                slots[l].branch.train()
                slots[l].branch.ckpt_mode = False
                slots[l].branch._cache_attn_probs = True
                slots[l].detach_input = True
            loss_sum = torch.zeros(len(train_layers), device=dev)
            loss_n = 0
            train_time = 0.0
            win_time = 0.0
            speed_time = 0.0
            speed_n = 0
            steps_done_this_run = 0
            layer_pos = {l: idx for idx, l in enumerate(train_layers)}
            opt_clip_params = {l: [p for g in opt_l.param_groups for p in g['params']] for l, opt_l in optimizers.items()}

            def _distill_lr_at(step_i):
                u0 = init_general_freeze_steps if (init_general_from_orig and init_general_freeze_steps > 0) else 0
                uw = max(0, int(distill_unfreeze_warmup)) if u0 > 0 else 0
                if uw > 0 and u0 <= step_i < u0 + uw:
                    frac = (step_i - u0 + 1) / uw
                    return distill_lr * (0.05 + 0.95 * frac)
                if distill_warmup > 0 and step_i < distill_warmup:
                    return distill_lr * (step_i + 1) / distill_warmup
                if not distill_lr_decay:
                    return distill_lr
                decay_start = max(distill_warmup, u0 + uw)
                total_decay = max(distill_iters - decay_start, 1)
                prog = min(max((step_i - decay_start) / total_decay, 0.0), 1.0)
                return distill_min_lr + 0.5 * (distill_lr - distill_min_lr) * (1.0 + math.cos(math.pi * prog))

            tf_steps = max(0, int(distill_teacher_forced_steps))
            if tf_steps > 0 and distill_iters > 0:
                lr_s = f'{distill_lr:.1e}->{distill_min_lr:.1e}' if distill_lr_decay else f'{distill_lr:.1e} (flat)'
                print(f'distill v5.1 schedule: teacher-forced steps 0..{min(tf_steps, distill_iters) - 1}'
                      + (f', student-chained tail {tf_steps}..{distill_iters - 1} (target_error_corr={target_error_corr})'
                         if tf_steps < distill_iters else '')
                      + f' | lr {lr_s} (wd={distill_weight_decay}, unfreeze_warmup={distill_unfreeze_warmup}, grad_clip={distill_grad_clip})')
            try:
                for step in range(start_distill_step, distill_iters):
                    if step == init_general_freeze_steps and gen_hooks:
                        for h in gen_hooks:
                            h.remove()
                        gen_hooks.clear()
                        print(f'distill step {step}: unfroze general weights (all {len(train_layers)} layers'
                              + (f', re-warming lr over {distill_unfreeze_warmup} steps' if distill_unfreeze_warmup > 0 else '') + ')')
                    if tf_steps > 0 and step == tf_steps:
                        print(f'distill step {step}: switching from teacher-forced to student-chained (target_error_corr={target_error_corr}, lr={_distill_lr_at(step):.2e})')
                    if distill_eval_interval > 0 and step % distill_eval_interval == 0:
                        dm_cur = estimate_distill_all()
                        print(f'distill step {step}: val {distill_all_report(dm_cur)} | {all_gates_summary()}')
                        print(f'  near threshold: {near_threshold_report()}')
                        print(f'  potentiation: {pot_report()}')
                        print(f'  terms: {term_report()}')
                    t_step0 = time.time()
                    xb, _ = first_batch if (step == 0 and first_batch is not None) else train.next()
                    if step == 0:
                        first_batch = None
                    xb_dev = xb.to(dev)
                    lr = _distill_lr_at(step)
                    for opt_l in optimizers.values():
                        for group in opt_l.param_groups:
                            group['lr'] = lr
                    for l in train_layers:
                        slots[l].branch.step_id = ('distill', step)

                    use_tf = (step < tf_steps)
                    step_losses = torch.zeros(len(train_layers), device=dev)
                    def _step_layer_cb(l, pred, tgt, h_s_mid, h_t_mid, y_t_orig):
                        br_l = slots[l].branch
                        opt_l = optimizers[l]
                        loss_l = distill_err(pred, tgt, distill_loss, br=br_l)
                        opt_l.zero_grad(set_to_none=True)
                        loss_l.backward()
                        if distill_grad_clip and distill_grad_clip > 0:
                            torch.nn.utils.clip_grad_norm_(opt_clip_params[l], distill_grad_clip)
                        opt_l.step()
                        opt_l.zero_grad(set_to_none=True) # keep peak .grad VRAM at 1 layer (~0.8 GB), not 32 (~26 GB)
                        br_l.nmda_step(lr)
                        br_l.update_gates()
                        step_losses[layer_pos[l]] = loss_l.detach()

                    if use_tf:
                        # v5: single teacher-forced pass — every layer trains on clean teacher (x_t, y_t_orig) & passes y_t_orig upward
                        all_teacher()
                        for l in train_layers:
                            slots[l].mode = 'distill_teacher_forced'
                            slots[l]._teacher_ref = None
                            slots[l]._distill_cb = _step_layer_cb
                        try:
                            text_model(input_ids=xb_dev, use_cache=False)
                        finally:
                            for l in train_layers:
                                slots[l]._distill_cb = None
                                slots[l]._teacher_ref = None
                                slots[l].h_mid = None
                    else:
                        # Pass 1: single teacher forward capturing (h_t_mid, y_t_orig) for every training layer
                        all_teacher()
                        for l in train_layers:
                            slots[l].mode = 'teacher_capture_all'
                            slots[l]._teacher_ref = None
                            slots[l]._distill_cb = None
                        with torch.no_grad():
                            text_model(input_ids=xb_dev, use_cache=False)

                        # Pass 2: single student forward updating each layer locally & freeing its graph/grads immediately
                        for l in train_layers:
                            slots[l].mode = 'distill_all'
                            slots[l]._distill_cb = _step_layer_cb
                        try:
                            text_model(input_ids=xb_dev, use_cache=False)
                        finally:
                            for l in train_layers:
                                slots[l]._distill_cb = None
                                slots[l]._teacher_ref = None
                                slots[l].h_mid = None

                    loss_sum += step_losses
                    loss_n += 1
                    steps_done_this_run += 1
                    dt_step = time.time() - t_step0
                    train_time += dt_step
                    win_time += dt_step
                    speed_time += dt_step
                    speed_n += 1
                    full_log = (loss_n == train_log_interval or step == distill_iters - 1)
                    if log_step_speed and speed_n == 10:
                        if not full_log:
                            vram_s = (f', VRAM {torch.cuda.memory_allocated(dev) / 2**30:.1f}/{torch.cuda.max_memory_allocated(dev) / 2**30:.1f} GB'
                                      if dev.type == 'cuda' else '')
                            phase_s = 'tf' if use_tf else 'sc'
                            print(f'distill step {step} [{phase_s}]: {speed_time / speed_n:.2f} s/step '
                                  f'(last {speed_n} steps, avg {train_time / steps_done_this_run:.2f}, lr {lr:.2e}{vram_s})')
                        speed_time = 0.0
                        speed_n = 0
                    if full_log:
                        ml = (loss_sum / loss_n).tolist()
                        mean_l = sum(ml) / len(ml)
                        worst_i = max(range(len(ml)), key=lambda i: ml[i])
                        phase_s = 'teacher-forced' if use_tf else 'student-chained'
                        print(f'distill step {step} [{phase_s}]: train mean ({distill_loss}) {mean_l:.4f} '
                              f'(max L{train_layers[worst_i]}={ml[worst_i]:.4f}, last {loss_n} steps, lr {lr:.2e}), '
                              f'{win_time / loss_n:.2f} s/step (avg {train_time / steps_done_this_run:.2f}) | {all_gates_summary()}')
                        loss_sum.zero_()
                        loss_n = 0
                        win_time = 0.0
                    if ckpt_interval > 0 and (step + 1) % ckpt_interval == 0 and (step + 1) < distill_iters:
                        _save_snapshot('distill', 0, step + 1, optimizers=optimizers)
            finally:
                for h in gen_hooks:
                    h.remove()
                gen_hooks.clear()
                for l in train_layers:
                    slots[l].branch._cache_attn_probs = False
            del optimizers
            for l in train_layers:
                slots[l].branch.free_nmda_adam()
            if dev.type == 'cuda':
                torch.cuda.empty_cache()
            dm1 = estimate_distill_all()
            res1 = estimate_e2e('student')
            for l in train_layers:
                slots[l].branch.clear_eval_caches()
            if dev.type == 'cuda':
                torch.cuda.empty_cache()
            print(f'after distillation: val {distill_all_report(dm1)}')
            print(e2e_report('after distillation', res1))
            if save_stage1_dir:
                if res0 is None:
                    res0 = estimate_e2e('teacher')
                s1_dir = f'{distill_dir}_stage1'
                os.makedirs(s1_dir, exist_ok=True)
                s1_man = read_manifest_from(s1_dir)
                s1_ver = max(s1_man.get('next_version', 1),
                             max((e['version'] for e in s1_man.get('layers', {}).values()), default=0) + 1)
                s1_now = time.strftime('%Y-%m-%d %H:%M:%S')
                for l in train_layers:
                    br_l = slots[l].branch
                    dml = dm1['per_layer'][l]
                    metrics_s1 = {
                        'val_distill_err': dml['rel'], 'val_distill_err_channel': dml['channel'],
                        'val_distill_err_no_pos0': dml['rel_no_pos0'], 'val_cosine': dml['cos'],
                        'val_kl': res1[0], 'val_loss': res1[1], 'teacher_val_loss': res1[2],
                        'val_kl_before': res0[0], 'val_loss_before': res0[1],
                    }
                    if 'drift_in' in dml:
                        metrics_s1['val_drift_in'] = dml['drift_in']
                        metrics_s1['val_drift_out'] = dml['drift_out']
                    s1_file = f'layer{int(l):02d}_v{s1_ver}.pt'
                    save_layer(os.path.join(s1_dir, s1_file), metrics_s1, l=l, br=br_l)
                    s1_man['layers'][str(l)] = {
                        'file': s1_file, 'version': s1_ver,
                        'layer_type': 'linear_attention' if slots[l].is_deltanet else 'full_attention',
                        'unit_active_frac': resolve_unit_active_frac(br_l, l) if unit_sparse else None,
                        'unit_scope': unit_scope if unit_sparse else None,
                        'target_error_corr': target_error_corr if l > train_layers[0] else 0.0,
                        'trained_with': {str(o): s1_ver for o in train_layers if o < l},
                        'branch_inter': branch_inter, 'distill_iters': distill_iters, 'heal_iters': 0,
                        'train_all_layers': True, 'heal_groups': n_groups,
                        'metrics': metrics_s1, 'time': s1_now,
                    }
                s1_man['next_version'] = s1_ver + 1
                write_manifest(s1_man, base_dir=s1_dir)
                print(f'saved permanent post-distillation checkpoint ({len(train_layers)} layers, version {s1_ver}) to {s1_dir}')
            if heal_iters > 0:
                _save_snapshot('heal', 0, 0, optimizers=None)

        # ---- stage 2: 1 final end-to-end healing pass (optionally split into heal_groups contiguous groups) ----
        dm2 = dm1
        res2 = res1
        if heal_iters > 0:
            try:
                for g_idx in range(start_heal_group, len(heal_layer_groups)):
                    group_layers = heal_layer_groups[g_idx]
                    group_set = set(group_layers)
                    min_g = min(group_layers)
                    g_start_step = start_heal_step if (resume_stage == 'heal' and g_idx == start_heal_group) else 0
                    frozen_group = [slots[l].branch for l in train_layers if l not in group_set]
                    def _should_ckpt(li):
                        if not grad_ckpt or grad_ckpt_every == 0:
                            return False
                        if grad_ckpt_every <= 1:
                            return li >= min_g
                        return (li >= min_g) and (((li - min_g) % grad_ckpt_every) == 0)
                    any_ckpt = any(_should_ckpt(li) for li in range(len(text_model.layers)))
                    n_ckpt_layers = sum(1 for li in range(len(text_model.layers)) if _should_ckpt(li))
                    for l in train_layers:
                        br_l = slots[l].branch
                        br_l.clear_eval_caches()
                        if l in group_set:
                            br_l.requires_grad_(True)
                            br_l.train()
                            br_l.ckpt_mode = _should_ckpt(l)
                            br_l.nmda_live = False
                            slots[l].detach_input = (l <= min_g)
                        else:
                            br_l.requires_grad_(False)
                            br_l.eval()
                            br_l.ckpt_mode = False
                            slots[l].detach_input = False
                    if any_ckpt:
                        outer.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
                        for li, layer_mod in enumerate(text_model.layers):
                            layer_mod.gradient_checkpointing = _should_ckpt(li)
                        if (getattr(outer, '_require_grads_hooks', None) or hasattr(outer, '_require_grads_hook')) and hasattr(outer, 'disable_input_require_grads'):
                            outer.disable_input_require_grads()
                    else:
                        if hasattr(outer, 'gradient_checkpointing_disable'):
                            outer.gradient_checkpointing_disable()
                        for layer_mod in text_model.layers:
                            layer_mod.gradient_checkpointing = False
                    if resumed_heal_opts is not None and g_idx == start_heal_group:
                        optimizers = resumed_heal_opts
                        resumed_heal_opts = None
                        for l in group_layers:
                            if slots[l].branch.nmda_w1_m is None:
                                slots[l].branch.reset_nmda_adam()
                    else:
                        optimizers = {l: make_optimizer(heal_lr, br=slots[l].branch, reset_nmda=True, weight_decay=heal_weight_decay)
                                      for l in group_layers}
                    opt_clip_params = {l: [p for g in opt_l.param_groups for p in g['params']] for l, opt_l in optimizers.items()}
                    heal_gen_hooks = []
                    if freeze_general_in_heal:
                        for l in group_layers:
                            heal_gen_hooks.extend(attach_general_freeze_hooks(slots[l].branch))

                    def _heal_lr_at(step_i):
                        if heal_warmup > 0 and step_i < heal_warmup:
                            return heal_lr * (step_i + 1) / heal_warmup
                        if not heal_lr_decay:
                            return heal_lr
                        decay_start = max(0, int(heal_warmup))
                        total_decay = max(heal_iters - decay_start, 1)
                        prog = min(max((step_i - decay_start) / total_decay, 0.0), 1.0)
                        return heal_min_lr + 0.5 * (heal_lr - heal_min_lr) * (1.0 + math.cos(math.pi * prog))

                    outer.train(True)
                    hlr_s = f'{heal_lr:.1e}->{heal_min_lr:.1e}' if heal_lr_decay else f'{heal_lr:.1e} (flat)'
                    print(f'heal group {g_idx + 1}/{len(heal_layer_groups)} (layers {group_layers[0]}..{group_layers[-1]}, '
                          f'steps {g_start_step}..{heal_iters}, grad_ckpt={any_ckpt} [{n_ckpt_layers}/{len(text_model.layers)} layers, every={grad_ckpt_every}], '
                          f'unit_scope={unit_scope}, freeze_general={freeze_general_in_heal}, wd={heal_weight_decay}, '
                          f'lr={hlr_s}, grad_clip={heal_grad_clip})')
                    loss_sum = torch.zeros(3, device=dev)
                    loss_n = 0
                    train_time = 0.0
                    win_time = 0.0
                    speed_time = 0.0
                    speed_n = 0
                    steps_done_this_run = 0
                    try:
                        for step in range(g_start_step, heal_iters):
                            if heal_eval_interval > 0 and step % heal_eval_interval == 0 and step > 0:
                                print(e2e_report(f'heal g{g_idx + 1} step {step}', estimate_e2e('student')) + f' | {all_gates_summary()}')
                            t_step0 = time.time()
                            xb, yb = train.next()
                            lr = _heal_lr_at(step)
                            for opt_l in optimizers.values():
                                for group in opt_l.param_groups:
                                    group['lr'] = lr
                            for l in group_layers:
                                slots[l].branch.step_id = ('heal', g_idx, step)
                            frozen_live_for(frozen_group, True, step)
                            step_ok = False
                            try:
                                loss, kl, ce_s, ce_t = e2e_losses(xb, yb, return_loss=True)
                                loss.backward()
                                for l in group_layers:
                                    br_l = slots[l].branch
                                    opt_l = optimizers[l]
                                    if heal_grad_clip and heal_grad_clip > 0:
                                        torch.nn.utils.clip_grad_norm_(opt_clip_params[l], heal_grad_clip)
                                    opt_l.step()
                                    opt_l.zero_grad(set_to_none=True)
                                    br_l.commit_ckpt_step()
                                    br_l.nmda_step(lr)
                                    br_l.update_gates()
                                step_ok = True
                            finally:
                                if not step_ok:
                                    for l in group_layers:
                                        br_l = slots[l].branch
                                        br_l.clear_ckpt_stage()
                                        optimizers[l].zero_grad(set_to_none=True)
                                        br_l.nmda_w1.grad = None
                                        br_l._w1_mask = None
                                frozen_live_for(frozen_group, False, commit=step_ok)
                            loss_sum += torch.stack([kl.detach(), ce_s.detach(), ce_t.detach()])
                            loss_n += 1
                            steps_done_this_run += 1
                            dt_step = time.time() - t_step0
                            train_time += dt_step
                            win_time += dt_step
                            speed_time += dt_step
                            speed_n += 1
                            full_log = (loss_n == train_log_interval or step == heal_iters - 1)
                            if log_step_speed and speed_n == 10:
                                if not full_log:
                                    vram_s = (f', VRAM {torch.cuda.memory_allocated(dev) / 2**30:.1f}/{torch.cuda.max_memory_allocated(dev) / 2**30:.1f} GB'
                                              if dev.type == 'cuda' else '')
                                    print(f'heal g{g_idx + 1} step {step}: {speed_time / speed_n:.2f} s/step '
                                          f'(last {speed_n} steps, avg {train_time / steps_done_this_run:.2f}, lr {lr:.2e}{vram_s})')
                                speed_time = 0.0
                                speed_n = 0
                            if full_log:
                                m = (loss_sum / loss_n).tolist()
                                print(f'heal g{g_idx + 1} step {step}: train KL {m[0]:.4f}, student loss {m[1]:.4f} '
                                      f'(last {loss_n} steps, lr {lr:.2e}), {win_time / loss_n:.2f} s/step '
                                      f'(avg {train_time / steps_done_this_run:.2f}) | {all_gates_summary()}')
                                loss_sum.zero_()
                                loss_n = 0
                                win_time = 0.0
                            if ckpt_interval > 0 and (step + 1) % ckpt_interval == 0 and (step + 1) < heal_iters:
                                _save_snapshot('heal', g_idx, step + 1, optimizers=optimizers)
                    finally:
                        for h in heal_gen_hooks:
                            h.remove()
                        heal_gen_hooks.clear()
                    del optimizers
                    for l in group_layers:
                        slots[l].branch.ckpt_mode = False
                        slots[l].branch.free_nmda_adam()
                    for l in train_layers:
                        slots[l].branch.clear_eval_caches()
                    if dev.type == 'cuda':
                        torch.cuda.empty_cache()
                    if g_idx + 1 < len(heal_layer_groups):
                        _save_snapshot('heal', g_idx + 1, 0, optimizers=None)
            finally:
                for layer_mod in text_model.layers:
                    layer_mod.gradient_checkpointing = False
                outer.eval()
                for l in train_layers:
                    slots[l].detach_input = True
                    slots[l].branch.ckpt_mode = False
                    slots[l].branch.requires_grad_(False)
                    slots[l].branch.eval()
            dm2 = estimate_distill_all()
            res2 = estimate_e2e('student')
            print(f'after healing: val {distill_all_report(dm2)}')
            print(e2e_report('after healing', res2))
        else:
            outer.eval()
            for l in train_layers:
                slots[l].detach_input = True
                slots[l].branch.ckpt_mode = False
                slots[l].branch.requires_grad_(False)
                slots[l].branch.eval()

        # ---- final crash-safe save of all trained layers + atomic manifest switch + cleanup train_ckpt ----
        if res0 is None:
            res0 = estimate_e2e('teacher')
        if dm2 is None:
            dm2 = estimate_distill_all()
        if res2 is None:
            res2 = estimate_e2e('student')
        max_ver = max((e['version'] for e in active_entries.values()), default=0)
        version = max(manifest['next_version'], max_ver + 1)
        old_entries = {l: manifest['layers'].get(str(l)) for l in train_layers}
        saved_paths = {}
        now_s = time.strftime('%Y-%m-%d %H:%M:%S')
        for l in train_layers:
            br_l = slots[l].branch
            dml = dm2['per_layer'][l]
            metrics_l = {
                'val_distill_err': dml['rel'], 'val_distill_err_channel': dml['channel'],
                'val_distill_err_no_pos0': dml['rel_no_pos0'], 'val_cosine': dml['cos'],
                'val_kl': res2[0], 'val_loss': res2[1], 'teacher_val_loss': res2[2],
                'val_kl_before': res0[0], 'val_loss_before': res0[1],
            }
            if 'drift_in' in dml:
                metrics_l['val_drift_in'] = dml['drift_in']
                metrics_l['val_drift_out'] = dml['drift_out']
            final_l = layer_path(l, f'_v{version}')
            save_layer(final_l, metrics_l, l=l, br=br_l)
            saved_paths[l] = final_l
            trained_with = {str(o): version for o in train_layers if o < l}
            manifest['layers'][str(l)] = {
                'file': os.path.basename(final_l), 'version': version,
                'layer_type': 'linear_attention' if slots[l].is_deltanet else 'full_attention',
                'unit_active_frac': resolve_unit_active_frac(br_l, l) if unit_sparse else None,
                'unit_scope': unit_scope if unit_sparse else None,
                'target_error_corr': target_error_corr if l > train_layers[0] else 0.0,
                'trained_with': trained_with,
                'branch_inter': branch_inter, 'distill_iters': distill_iters, 'heal_iters': heal_iters,
                'train_all_layers': True, 'heal_groups': n_groups,
                'metrics': metrics_l, 'time': now_s,
            }
        manifest['next_version'] = version + 1
        write_manifest(manifest)
        for l in train_layers:
            active_entries[str(l)] = manifest['layers'][str(l)]
            old_e = old_entries[l]
            if old_e is not None:
                old_file = os.path.join(distill_dir, old_e['file'])
                if os.path.exists(old_file) and os.path.abspath(old_file) != os.path.abspath(saved_paths[l]):
                    os.replace(old_file, layer_path(l, '.prev'))
        cleanup_train_ckpt()
        print(f'saved all {len(train_layers)} layers to {distill_dir} (version {version}) and cleaned up temporary training snapshots')
    elif target is not None:
        # ---- before: the student without this layer ----
        res0 = estimate_e2e('teacher')
        print(e2e_report(f'before replacing layer {target}', res0))

        # 9B3.9w / 9B4.0: warm-start general SwiGLU units (with error-corrected target when lower layers are replaced)
        # and/or auto-pick unit_active_frac on teacher CATS error
        need_cal = init_general_from_orig or _needs_auto_frac(branch, target)
        if need_cal:
            cal_xbs = [train.next() for _ in range(init_cal_batches)]
            train_mode(False)
            slot = slots[target]
            def _capture_io(item):
                xb = item[0]
                if has_lower_replaced and target_error_corr != 0.0:
                    x_t, y_t_orig, h_t_mid = _teacher_capture_target(xb)
                    set_modes('capture')
                    slot.out = None
                    with torch.no_grad():
                        try:
                            text_model(input_ids=xb.to(dev), use_cache=False)
                        except StopForward:
                            pass
                    if slot.out is None:
                        raise RuntimeError(f'layer {target} did not run in capture mode')
                    x_s, _, h_s_mid = slot.out
                    slot.out = None
                    if target_error_corr != 0.0 and h_s_mid is not None and h_t_mid is not None:
                        tgt = y_t_orig - float(target_error_corr) * (h_s_mid.float() - h_t_mid.float())
                    else:
                        tgt = y_t_orig
                    return x_s, tgt, x_t, y_t_orig
                set_modes('capture')
                slot.out = None
                with torch.no_grad():
                    try:
                        text_model(input_ids=xb.to(dev), use_cache=False)
                    except StopForward:
                        pass
                if slot.out is None:
                    raise RuntimeError(f'layer {target} did not run in capture mode')
                x_s, y_orig, _ = slot.out
                slot.out = None
                return x_s, y_orig
            if init_general_from_orig:
                init_general_weights(branch, slot.orig, cal_xbs, _capture_io, layer_idx=target)
            elif _needs_auto_frac(branch, target):
                auto_pick_unit_active_frac(branch, slot.orig, cal_xbs, _capture_io, layer_idx=target)
            del cal_xbs

        # the branch's one-time setup (input and output calibration if not already done above, the DEXAT base
        # thresholds, every sequence's first gate values) on the first training batch, without grad; that batch is then
        # the first step's
        first_batch = train.next()
        train_mode(False)
        set_modes('distill')
        with torch.no_grad():
            distill_forward(first_batch[0])

        # ---- stage 1: distillation ----
        optimizer = make_optimizer(distill_lr)
        gen_hooks = []
        if init_general_from_orig and init_general_freeze_steps > 0:
            gen_hooks = attach_general_freeze_hooks(branch)
            print(f'distill: freezing general weights for the first {init_general_freeze_steps} steps while gates fill')
        outer.eval() # only the layers up to the replaced one run, and none of them needs gradient checkpointing
        branch.train()
        branch._cache_attn_probs = True
        loss_sum = torch.zeros((), device=dev)
        loss_n = 0
        train_time = 0.0
        win_time = 0.0
        speed_time = 0.0
        speed_n = 0
        try:
            for step in range(distill_iters):
                if step == init_general_freeze_steps and gen_hooks:
                    for h in gen_hooks:
                        h.remove()
                    gen_hooks.clear()
                    print(f'distill step {step}: unfroze general weights')
                if step % distill_eval_interval == 0: # (the final evaluation follows the loop)
                    print(f'distill step {step}: val {distill_report(estimate_distill())} | {branch.gate_report()} | {branch.gain_report()}')
                    print(f'  near threshold: {near_threshold_report()}')
                    print(f'  potentiation: {pot_report()}')
                    print(f'  terms: {term_report()}')
                t_step0 = time.time()
                xb, _ = first_batch if step == 0 else train.next()
                for group in optimizer.param_groups:
                    group['lr'] = distill_lr * min(1.0, (step + 1) / distill_warmup)
                branch.step_id = ('distill', step)
                set_modes('distill')
                frozen_live(True, step)
                step_ok = False
                try:
                    pred, tgt = distill_forward(xb)
                    loss = distill_err(pred, tgt, distill_loss)
                    del pred, tgt
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    branch.nmda_step(optimizer.param_groups[0]['lr']) # 9B3.1: the NMDA term weights, then the new values' weights
                    branch.update_gates()
                    step_ok = True
                finally:
                    frozen_live(False, commit=step_ok)
                loss_sum += loss.detach()
                loss_n += 1
                dt_step = time.time() - t_step0
                train_time += dt_step
                win_time += dt_step
                speed_time += dt_step
                speed_n += 1
                full_log = (loss_n == train_log_interval or step == distill_iters - 1)
                if log_step_speed and speed_n == 10:
                    if not full_log:
                        vram_s = (f', VRAM {torch.cuda.memory_allocated(dev) / 2**30:.1f}/{torch.cuda.max_memory_allocated(dev) / 2**30:.1f} GB'
                                  if dev.type == 'cuda' else '')
                        print(f'distill step {step}: {speed_time / speed_n:.2f} s/step '
                              f'(last {speed_n} steps, avg {train_time / (step + 1):.2f}{vram_s})')
                    speed_time = 0.0
                    speed_n = 0
                if full_log:
                    print(f'distill step {step}: train distill error ({distill_loss}) {loss_sum.item() / loss_n:.4f} (mean of last {loss_n} steps), '
                          f'{win_time / loss_n:.2f} s/step (avg {train_time / (step + 1):.2f}) | {branch.gate_fill_counts()} | {branch.gain_report()}')
                    loss_sum.zero_()
                    loss_n = 0
                    win_time = 0.0
        finally:
            branch._cache_attn_probs = False
            for h in gen_hooks:
                h.remove()
            gen_hooks.clear()
        del optimizer
        torch.cuda.empty_cache()
        dm = estimate_distill()
        res1 = estimate_e2e('student')
        print(f'after distillation: val {distill_report(dm)}')
        print(e2e_report('after distillation', res1))
        # a partial save, in case healing fails (not in the manifest, so later runs do not load it)
        save_layer(layer_path(target, '.partial'), {'val_distill_err': dm['rel'], 'val_distill_err_channel': dm['channel'],
                                                     'val_cosine': dm['cos'], 'val_kl': res1[0]})

        # ---- stage 2: healing, end to end ----
        res2 = res1
        if heal_iters > 0:
            if grad_ckpt:
                # the layers above the replaced one only pass the gradient through, so they are recomputed in the backward
                # pass; the replaced layer and everything below it are not (its forward updates gate state)
                outer.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
                for l in text_model.layers[:target + 1]:
                    l.gradient_checkpointing = False
                if (getattr(outer, '_require_grads_hooks', None) or hasattr(outer, '_require_grads_hook')) and hasattr(outer, 'disable_input_require_grads'):
                    outer.disable_input_require_grads()
            optimizer = make_optimizer(heal_lr)
            train_mode(True)
            loss_sum = torch.zeros(3, device=dev)
            loss_n = 0
            train_time = 0.0
            win_time = 0.0
            speed_time = 0.0
            speed_n = 0
            for step in range(heal_iters):
                if step % heal_eval_interval == 0 and step > 0:
                    print(e2e_report(f'heal step {step}', estimate_e2e('student')) + f' | {branch.gate_report()} | {branch.gain_report()}')
                t_step0 = time.time()
                xb, yb = train.next()
                for group in optimizer.param_groups:
                    group['lr'] = heal_lr * min(1.0, (step + 1) / heal_warmup)
                branch.step_id = ('heal', step)
                frozen_live(True, step)
                step_ok = False
                try:
                    loss, kl, ce_s, ce_t = e2e_losses(xb, yb, return_loss=True)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward() # (a frozen layer above the trained one skips duplicate nmda_live via _nmda_pending dedup)
                    optimizer.step()
                    branch.nmda_step(optimizer.param_groups[0]['lr']) # 9B3.1: the NMDA term weights, then the new values' weights
                    branch.update_gates()
                    step_ok = True
                finally:
                    frozen_live(False, commit=step_ok)
                loss_sum += torch.stack([kl.detach(), ce_s.detach(), ce_t.detach()])
                loss_n += 1
                dt_step = time.time() - t_step0
                train_time += dt_step
                win_time += dt_step
                speed_time += dt_step
                speed_n += 1
                full_log = (loss_n == train_log_interval or step == heal_iters - 1)
                if log_step_speed and speed_n == 10:
                    if not full_log:
                        vram_s = (f', VRAM {torch.cuda.memory_allocated(dev) / 2**30:.1f}/{torch.cuda.max_memory_allocated(dev) / 2**30:.1f} GB'
                                  if dev.type == 'cuda' else '')
                        print(f'heal step {step}: {speed_time / speed_n:.2f} s/step '
                              f'(last {speed_n} steps, avg {train_time / (step + 1):.2f}{vram_s})')
                    speed_time = 0.0
                    speed_n = 0
                if full_log:
                    m = (loss_sum / loss_n).tolist()
                    print(f'heal step {step}: train KL {m[0]:.4f}, student loss {m[1]:.4f} '
                          f'(mean of last {loss_n} steps), {win_time / loss_n:.2f} s/step (avg {train_time / (step + 1):.2f}) | {branch.gate_fill_counts()} | {branch.gain_report()}')
                    loss_sum.zero_()
                    loss_n = 0
                    win_time = 0.0
            del optimizer
            torch.cuda.empty_cache()
            dm = estimate_distill()
            res2 = estimate_e2e('student')
            print(f'after healing: val {distill_report(dm)}')
            print(e2e_report('after healing', res2))

        # ---- save, and record it in the manifest ----
        metrics = {'val_distill_err': dm['rel'], 'val_distill_err_channel': dm['channel'],
                   'val_distill_err_no_pos0': dm['rel_no_pos0'], 'val_cosine': dm['cos'], 'val_kl': res2[0], 'val_loss': res2[1],
                   'teacher_val_loss': res2[2], 'val_kl_before': res0[0], 'val_loss_before': res0[1]}
        if 'drift_in' in dm:
            metrics['val_drift_in'] = dm['drift_in']
            metrics['val_drift_out'] = dm['drift_out']
        # crash-safe order: the new file is written under its own versioned name first, then the manifest is switched to
        # it, and only then is the old file moved to .prev; a crash at any point leaves the manifest pointing at a
        # complete file (the old one or the new one). Keep version strictly above any imported layer's version so
        # stale_layers always detects when an imported layer is retrained.
        max_ver = max((e['version'] for e in active_entries.values()), default=0)
        version = max(manifest['next_version'], max_ver + 1)
        final = layer_path(target, f'_v{version}')
        save_layer(final, metrics)
        old_entry = manifest['layers'].get(str(target))
        manifest['next_version'] = version + 1
        manifest['layers'][str(target)] = {
            'file': os.path.basename(final), 'version': version,
            'layer_type': 'linear_attention' if slots[target].is_deltanet else 'full_attention',
            'unit_active_frac': resolve_unit_active_frac(branch, target) if unit_sparse else None,
            'target_error_corr': target_error_corr if has_lower_replaced else 0.0,
            'trained_with': {str(l): active_entries[str(l)]['version'] for l in replaced if l != target and str(l) in active_entries},
            'branch_inter': branch_inter, 'distill_iters': distill_iters, 'heal_iters': heal_iters,
            'metrics': metrics, 'time': time.strftime('%Y-%m-%d %H:%M:%S')}
        write_manifest(manifest)
        active_entries[str(target)] = manifest['layers'][str(target)]
        if old_entry is not None:
            old_file = os.path.join(distill_dir, old_entry['file'])
            if os.path.exists(old_file) and os.path.abspath(old_file) != os.path.abspath(final):
                os.replace(old_file, layer_path(target, '.prev'))
        if os.path.exists(layer_path(target, '.partial')):
            os.remove(layer_path(target, '.partial'))
        print(f'saved layer {target} to {final} (version {version}); replaced layers (own + imported): '
              f'{sorted(int(l) for l in active_entries)}')
        for l, o in stale_layers({'layers': active_entries}):
            if o == target:
                print(f'note: layer {l} was distilled on the earlier layer {target}; retraining layer {l} is recommended')
        todo = [l for l in replaceable if str(l) not in active_entries]
        print(f'next: {"layer " + str(todo[0]) + " (replace_layer = None picks it)" if todo else "every replaceable layer is replaced"}')
    else:
        print(e2e_report('student (every replaced layer)', estimate_e2e('student')))

    # ---------------- generation: no reasoning loop, teacher vs student ----------------
    def sample_next(hs):
        # hs (1,hidden) the last position's final hidden state -> the sampled next token (1,1) long, on the CPU
        logits = lm_head(hs).float() / gen_temperature
        top = torch.topk(logits, gen_top_k, dim=-1)
        probs = torch.softmax(top.values, dim=-1)
        sp, si = torch.sort(probs, descending=True, dim=-1)
        keep = (sp.cumsum(-1) - sp) < gen_top_p # top-p over the top-k
        sp = sp * keep
        choice = si.gather(-1, torch.multinomial(sp / sp.sum(-1, keepdim=True), 1))
        return top.indices.gather(-1, choice).cpu()

    @torch.no_grad()
    def generate(ids, n_new):
        # sampling without a KV cache: every step reruns the whole (cropped) sequence, because the replaced layers' DEXAT
        # flags depend on the full sequence; slow, but exact (the reference for generate_cached)
        for _ in range(n_new):
            hs = text_model(input_ids=ids[:, -block_size:].to(dev), use_cache=False).last_hidden_state[:, -1]
            nxt = sample_next(hs)
            ids = torch.cat([ids, nxt], dim=1)
            if int(nxt) in stop_ids:
                break
        return ids

    def stream_dexat(on):
        # 9B3.8 KV cache: every replaced layer's DEXAT scan carries its state across forwards (a fresh, empty state when
        # on: the next forward starts the scan at position 0), or not (off: every forward is a whole sequence)
        for sl in slots.values():
            if sl.branch is not None:
                sl.branch.dexat.stream = {} if on else None

    def kv_prefill(window):
        # a new KV cache and DEXAT scan from the tokens `window` (1,P) -> (cache, last hidden state (1,hidden), P)
        stream_dexat(True)
        out = text_model(input_ids=window.to(dev), use_cache=True)
        return out.past_key_values, out.last_hidden_state[:, -1], window.size(1)

    def kv_step(nxt, past):
        # one new token (1,1) against the cache -> (cache, last hidden state)
        out = text_model(input_ids=nxt.to(dev), past_key_values=past, use_cache=True)
        return out.past_key_values, out.last_hidden_state[:, -1]

    @torch.no_grad()
    def generate_cached(ids, n_new):
        # 9B3.8: generate's sampling with a KV cache: the window is run once (prefill), then each step runs only the new
        # token (T = 1: the 4b decode path). Exact up to the base model's float rounding (cached vs full attention, bf16),
        # with the DEXAT scan carried per layer; when the window would exceed block_size the cache is rebuilt from the
        # last gen_kv_refill tokens, where the uncached generator would crop to the last block_size every step
        try:
            past, hs, cur = kv_prefill(ids[:, -block_size:])
            for i in range(n_new):
                nxt = sample_next(hs)
                ids = torch.cat([ids, nxt], dim=1)
                if int(nxt) in stop_ids or i == n_new - 1:
                    break
                if cur + 1 > block_size:
                    del past
                    past, hs, cur = kv_prefill(ids[:, -gen_kv_refill:])
                else:
                    past, hs = kv_step(nxt, past)
                    cur += 1
        finally:
            stream_dexat(False)
        return ids

    @torch.no_grad()
    def kv_check(ids, n):
        # greedy: n tokens with the cache, then every prefix of the same sequence rerun without it; the largest next-token
        # logit difference (relative to the largest |logit|), and on how many steps the argmax agrees
        lc = []
        try:
            past, hs, _ = kv_prefill(ids)
            seq = ids
            for i in range(n):
                lc.append(lm_head(hs).float())
                if i == n - 1:
                    break
                nxt = lc[-1].argmax(dim=-1, keepdim=True).cpu()
                seq = torch.cat([seq, nxt], dim=1)
                past, hs = kv_step(nxt, past)
        finally:
            stream_dexat(False)
        del past
        err, agree, tie = 0.0, 0, 0.0
        for i in range(n):
            lu = lm_head(text_model(input_ids=seq[:, :ids.size(1) + i].to(dev), use_cache=False).last_hidden_state[:, -1]).float()
            err = max(err, float((lc[i] - lu).abs().max() / lu.abs().max().clamp(min=1e-12)))
            if int(lc[i].argmax()) == int(lu.argmax()):
                agree += 1
            else: # the uncached logit gap between the two picks: a near-tie that bf16 rounding can flip
                tie = max(tie, float(lu[0, lu.argmax()] - lu[0, lc[i].argmax()]))
        if not all(math.isfinite(float(x.abs().max())) for x in lc):
            raise RuntimeError('KV-cached generation produced non-finite logits')
        return err, agree, tie

    train_mode(False)
    if gen_mode == 'chat':
        prompt = tokenizer.apply_chat_template([{'role': 'user', 'content': gen_prompt}], tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False)
    else:
        prompt = gen_prompt
    ids = torch.tensor([tokenizer(prompt, add_special_tokens=False)['input_ids']], dtype=torch.long)
    for s in slots.values():
        if s.branch is not None:
            s.branch.state_rows = [gen_state_stream] # per-sequence gates: training stream gen_state_stream's gates
    for name in ('teacher', 'student'):
        if name == 'teacher':
            all_teacher()
        else:
            set_modes('student')
        branches = [sl.branch for sl in slots.values() if sl.branch is not None and sl.mode != 'teacher']
        if gen_kv_cache and gen_kv_check > 0 and ids.size(1) + gen_kv_check <= block_size:
            err, agree, tie = kv_check(ids, gen_kv_check)
            print(f'{name}: KV-cached vs uncached greedy, {gen_kv_check} tokens: max logit difference {err:.2e} '
                  f'(relative), argmax agrees on {agree}/{gen_kv_check}' +
                  (f' (where they differ, the uncached logits of the two picks are within {tie:.3f}: a near-tie bf16 rounding can flip)' if agree < gen_kv_check else ''))
        for br in branches:
            br.decode_calls = [0, 0]
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.time()
        out = (generate_cached if gen_kv_cache else generate)(ids, gen_tokens)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        n_out = out.size(1) - ids.size(1)
        print(f'---- {name} ({"KV-cached" if gen_kv_cache else "uncached"}: {n_out} tokens, '
              f'{n_out / max(time.time() - t0, 1e-9):.2f} tokens/s) ----')
        print(tokenizer.decode(out[0, ids.size(1):].tolist(), skip_special_tokens=True))
        if branches:
            dec, tot = sum(br.decode_calls[0] for br in branches), sum(br.decode_calls[1] for br in branches)
            print(f'4b decode path: {dec} of {tot} replaced-layer forwards' +
                  (' (off: needs unit_sparse and decode_sparse)' if not (unit_sparse and decode_sparse)
                   else ' (uncached generator: every forward is the whole window, the masked path)' if not gen_kv_cache
                   else ' (prefills of the whole window take the masked path)'))
    train.close()
