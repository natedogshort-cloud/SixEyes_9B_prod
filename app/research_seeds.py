from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class FieldSeedPack:
    """Compact, tightly scoped seed pack for specializing SixEyes in a single technical field."""

    pack_id: str
    name: str
    field: str
    description: str
    domain_keywords: tuple[str, ...]
    recommended_sources: tuple[str, ...]
    seeds: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "pack_id": self.pack_id,
            "name": self.name,
            "field": self.field,
            "description": self.description,
            "domain_keywords": list(self.domain_keywords),
            "recommended_sources": list(self.recommended_sources),
            "seeds": list(self.seeds),
        }


SPECIALIZED_SEED_PACKS: dict[str, FieldSeedPack] = {
    "bio-continual-learning": FieldSeedPack(
        pack_id="bio-continual-learning",
        name="Bio-Inspired Continual Learning",
        field="Continual Learning & Neuromodulated Plasticity",
        description=(
            "Focused specialization on synaptic consolidation, neuromodulatory RL (DA/5-HT), "
            "sparse k-WTA gating, fast-weight linear attention, and compression-progress curiosity."
        ),
        domain_keywords=(
            "plasticity", "consolidation", "synaptic", "forgetting", "continual",
            "dopamine", "serotonin", "homeostatic", "gating", "sparse", "kwta",
            "nmda", "metaplasticity", "deltanet", "fast-weight", "curiosity",
            "compression", "regularization", "ewc", "replay", "neuromodulation",
            "stability", "interference", "routing", "eligibility", "trace",
        ),
        recommended_sources=("arxiv", "wiki", "local", "python", "search"),
        seeds=(
            "How do synaptic consolidation mechanisms like EWC, Synaptic Intelligence, and metaplasticity bound catastrophic forgetting without halting new learning?",
            "What mathematical role do phasic dopamine TD-errors and tonic serotonin stability signals play in opponent-process reinforcement learning?",
            "How does k-winners-take-all (k-WTA) sparse unit selection prevent representation interference compared to dense MLP routing, and what causes dead-unit collapse?",
            "How do gated linear-attention and DeltaNet fast-weight updates compress long-range context compared to softmax attention, and what are their exact memory capacity limits?",
            "How can compression-progress intrinsic motivation avoid Noisy-TV traps numerically when combining prediction surprisal with learning progress?",
        ),
    ),
    "mechanistic-interpretability": FieldSeedPack(
        pack_id="mechanistic-interpretability",
        name="Mechanistic Interpretability",
        field="Neural Circuit Discovery & Feature Geometry",
        description=(
            "Focused specialization on superposition, sparse autoencoders, induction circuits, "
            "causal mediation analysis, and phase transitions during training."
        ),
        domain_keywords=(
            "superposition", "polysemantic", "autoencoder", "sae", "circuit",
            "induction", "grokking", "patching", "ablation", "steering",
            "representation", "attention", "sink", "rope", "manifold",
            "causal", "faithfulness", "feature", "dictionary", "sparsity",
            "mlp", "residual", "stream", "transcoder", "attribution",
        ),
        recommended_sources=("arxiv", "wiki", "python", "search", "local"),
        seeds=(
            "What geometric conditions govern feature superposition in neural networks, and how do L1 or Top-K sparse autoencoders separate polysemantic neurons?",
            "How do induction heads emerge during transformer training, and what empirical signatures distinguish circuit phase transitions like grokking?",
            "Why do attention sinks form in softmax transformers, and how does rotary positional embedding (RoPE) frequency scaling affect long-context retrieval?",
            "What are the mathematical differences between activation patching, path patching, and causal scrubbing for measuring circuit faithfulness?",
            "Under what conditions does the linear representation hypothesis fail, and how can nonlinear feature manifolds be detected quantitatively?",
        ),
    ),
    "gpu-systems-and-kernels": FieldSeedPack(
        pack_id="gpu-systems-and-kernels",
        name="GPU Systems & Custom Kernels",
        field="High-Performance Deep Learning Systems",
        description=(
            "Focused specialization on IO-aware attention tiling, CUDA/Triton memory hierarchy, "
            "low-bit quantization & 8-bit optimizers, activation checkpointing, and sparse selection kernels."
        ),
        domain_keywords=(
            "cuda", "triton", "sram", "hbm", "warp", "occupancy", "tiling",
            "flashattention", "quantization", "fp8", "bf16", "adamw", "memory",
            "bandwidth", "roofline", "kernel", "coalesced", "shared", "bank",
            "radix", "bitonic", "checkpointing", "tensor", "core", "gemm",
        ),
        recommended_sources=("arxiv", "wiki", "python", "local", "search"),
        seeds=(
            "How does IO-aware SRAM tiling in FlashAttention reduce HBM reads/writes from O(N^2) to O(N^2 d / M), and where does the compute-vs-memory roofline shift?",
            "How do shared-memory bank conflicts and warp divergence degrade CUDA kernel throughput, and what indexing layouts eliminate 32-bank conflicts?",
            "How does block-wise dynamic quantization in 8-bit AdamW preserve optimizer state precision while cutting VRAM by ~75%?",
            "What is the exact memory-vs-recomputation Pareto frontier for selective gradient checkpointing across deep transformer layers?",
            "Why does O(N) radix top-k selection outperform full sorting on GPUs for sparse k-WTA gating, and how is deterministic tie-breaking implemented?",
        ),
    ),
    "algorithmic-math-and-crypto": FieldSeedPack(
        pack_id="algorithmic-math-and-crypto",
        name="Algorithmic Math & Post-Quantum Crypto",
        field="Applied Number Theory, Lattices & Proof Systems",
        description=(
            "Focused specialization on lattice cryptography (LWE/NTT), zero-knowledge proof systems, "
            "randomized numerical linear algebra, and spectral graph bounds."
        ),
        domain_keywords=(
            "lattice", "lwe", "ntt", "polynomial", "zk", "snark", "stark",
            "fri", "prime", "factoring", "modular", "sketching", "svd",
            "johnson", "lindenstrauss", "spectral", "expander", "cheeger",
            "eigenvalue", "cryptography", "soundness", "complexity", "bound",
        ),
        recommended_sources=("arxiv", "wiki", "python", "search", "local"),
        seeds=(
            "How does the Number Theoretic Transform (NTT) accelerate polynomial multiplication in Module-LWE post-quantum schemes like ML-KEM?",
            "How does the FRI (Fast Reed-Solomon Interactive Oracle Proof of Proximity) protocol achieve logarithmic verification time in STARKs?",
            "What error bounds govern randomized SVD and Johnson-Lindenstrauss sketching when approximating low-rank matrices numerically?",
            "How does the Cheeger inequality relate a graph's second-smallest Laplacian eigenvalue to its edge expansion and random-walk mixing time?",
            "How do Miller-Rabin deterministic witness sets and Pollard's rho algorithm behave empirically on 64-bit composite integers?",
        ),
    ),
    "computational-neuroscience": FieldSeedPack(
        pack_id="computational-neuroscience",
        name="Computational Neuroscience",
        field="Biophysical Credit Assignment & Cortical Microcircuits",
        description=(
            "Focused specialization on dendritic NMDA coincidence detection, predictive coding, "
            "hippocampal replay consolidation, and adaptive firing thresholds."
        ),
        domain_keywords=(
            "dendritic", "nmda", "spike", "cortical", "predictive", "coding",
            "hippocampal", "replay", "ripple", "consolidation", "adaptation",
            "threshold", "stdp", "neuron", "synapse", "theta", "gamma",
            "oscillation", "hebbian", "attractor", "homeostasis", "excitatory",
        ),
        recommended_sources=("arxiv", "wiki", "python", "search", "local"),
        seeds=(
            "How do dendritic NMDA spikes act as nonlinear coincidence detectors in cortical pyramidal neurons, and how does this compare to point-neuron models?",
            "Under what mathematical conditions does predictive coding approximate backpropagation gradients using strictly local synaptic updates?",
            "How does hippocampal sharp-wave ripple replay coordinate complementary learning systems between fast episodic encoding and slow neocortical consolidation?",
            "How do dual-timescale adaptive firing thresholds (short + long exponential decay) stabilize firing rates under non-stationary input bursts?",
            "How does theta-gamma phase coupling bound discrete working-memory item capacity in recurrent attractor networks?",
        ),
    ),
    "quantum-error-correction": FieldSeedPack(
        pack_id="quantum-error-correction",
        name="Quantum Error Correction",
        field="Fault-Tolerant Quantum Codes & Decoders",
        description=(
            "Focused specialization on surface codes vs. qLDPC codes, MWPM & BP+OSD decoders, "
            "biased-noise qubits, and fault-tolerant lattice surgery."
        ),
        domain_keywords=(
            "surface", "code", "qldpc", "stabilizer", "syndrome", "decoder",
            "mwpm", "osd", "threshold", "logical", "qubit", "magic",
            "distillation", "transversal", "lattice", "surgery", "biased",
            "xzzx", "bivariate", "bicycle", "pauli", "clifford", "fault",
        ),
        recommended_sources=("arxiv", "wiki", "python", "search", "local"),
        seeds=(
            "How do bivariate bicycle qLDPC codes improve logical encoding rate over planar surface codes, and what connectivity overhead do they require?",
            "How does minimum-weight perfect matching (MWPM) compare in threshold and runtime complexity against belief propagation plus OSD decoding?",
            "Why does the XZZX surface code achieve a higher error threshold under Z-biased noise than the standard CSS surface code?",
            "What determines the spacetime overhead of magic state distillation for non-Clifford T gates in fault-tolerant quantum computation?",
            "How does fault-tolerant lattice surgery execute logical CNOT gates between surface-code patches without long-range physical couplers?",
        ),
    ),
}

DEFAULT_PACK_ID = "bio-continual-learning"

# Compact fixed anchor probes for the Coherence Watchdog (read-only NLL drift check).
# These are NEVER trained on; they measure whether general fluency, factual precision,
# and direct technical clarity remain intact across unattended online RL updates.
WATCHDOG_ANCHOR_PROBES: tuple[tuple[str, str], ...] = (
    (
        "Explain the difference between precision and recall in binary classification in one direct sentence.\nAnswer: ",
        "Precision is the fraction of predicted positives that are truly positive, while recall is the fraction of actual positives that are correctly identified.",
    ),
    (
        "Compute the sum of the first 10 positive integers directly.\nAnswer: ",
        "Using n(n + 1)/2 for n = 10 gives 10 * 11 / 2 = 55.",
    ),
    (
        "What is the time complexity of binary search on a sorted array of N elements?\nAnswer: ",
        "Binary search runs in O(log N) time because each comparison halves the remaining search interval.",
    ),
    (
        "Why does gradient clipping help stabilize recurrent and deep neural network training?\nAnswer: ",
        "Gradient clipping caps the norm of parameter updates to prevent exploding gradients from destabilizing optimization.",
    ),
)


def list_seed_packs() -> list[dict[str, Any]]:
    return [pack.to_dict() for pack in SPECIALIZED_SEED_PACKS.values()]


def get_seed_pack(pack_id: str) -> FieldSeedPack:
    key = (pack_id or DEFAULT_PACK_ID).strip().lower()
    if key in SPECIALIZED_SEED_PACKS:
        return SPECIALIZED_SEED_PACKS[key]
    raise ValueError(
        f"Unknown seed pack {pack_id!r}. Available packs: {', '.join(sorted(SPECIALIZED_SEED_PACKS))}"
    )
