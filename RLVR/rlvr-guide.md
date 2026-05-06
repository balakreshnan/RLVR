# Reinforcement Learning with Verifiable Rewards (RLVR)

A hands-on guide: the concept, why it beats RLHF for reasoning tasks, the end-to-end workflow, and runnable sample code for fine-tuning a small model.

---

## 1. What is RLVR?

**Reinforcement Learning with Verifiable Rewards (RLVR)** is a post-training method where an LLM is updated using rewards produced by a **deterministic, programmatic verifier** — not by a learned reward model.

Instead of training a separate "reward model" on human preference data (the way RLHF does), RLVR uses tasks whose answers can be **mechanically checked**:

- A math problem has a known correct answer → grade with exact match.
- A code problem has unit tests → reward = tests passed.
- A structured-output task → regex / JSON-schema check.
- A theorem proof → Lean / Coq accepts or rejects.

The reward is typically **binary** (`1.0` correct, `0.0` wrong), often combined with a small **format reward** (e.g., the model wrapped its reasoning in `<reasoning>…</reasoning>` and its answer in `<answer>…</answer>`).

### Origin and lineage

| Date | Milestone | What it contributed |
|---|---|---|
| **Feb 2024** | DeepSeekMath ([arXiv:2402.03300](https://arxiv.org/abs/2402.03300)) | Introduced **GRPO** (Group Relative Policy Optimization) and verifiable math rewards. |
| **Nov 2024** | Tülu 3 from AI2 ([arXiv:2411.15124](https://arxiv.org/abs/2411.15124)) | Coined the term **"RLVR"** as a named post-training stage. |
| **Jan 2025** | DeepSeek‑R1 ([arXiv:2501.12948](https://arxiv.org/abs/2501.12948)) | Showed pure RLVR (no SFT) on a base model can produce a frontier reasoning model — the famous "aha moment." |

---

## 2. How it works (mechanism)

The training loop is short and elegant:

1. **Sample prompts** from a verifiable dataset (e.g., GSM8K math problems).
2. For each prompt, **generate G completions** from the current policy (typically G = 4–16, often via vLLM for speed).
3. **Score every completion** with one or more reward functions (correctness + format + length penalty).
4. **Compute advantages.** GRPO normalizes within the group of G samples for a given prompt:

   ```
   A_i = (R_i − mean(R_1..R_G)) / std(R_1..R_G)
   ```

   No critic / value model required — that's GRPO's headline simplification over PPO.
5. **Apply a clipped policy-gradient loss with a KL penalty** against a frozen reference model (the pre-RL checkpoint), to prevent distribution collapse.
6. **Backprop, optimizer step**, optionally broadcast new weights to the inference engine, and repeat.

### Algorithm landscape

| Algorithm | Critic? | Notes |
|---|---|---|
| PPO | ✔ value head | Classic; what original RLHF papers used. |
| **GRPO** | ✘ | Dominant choice for RLVR. Group-normalized advantages. Default in TRL, Unsloth, verl. |
| RLOO | ✘ | "REINFORCE leave-one-out" baseline. |
| REINFORCE++ | ✘ | REINFORCE with normalization tricks. |
| DAPO | ✘ | Decoupled clipping + dynamic sampling, often paired with GRPO. |

A November 2025 review of these six algorithms found they perform **comparably** under verifiable rewards, so algorithm choice is mostly a memory-budget decision. ([source](https://jianyuh.github.io/rlvr/2025/11/22/RLVR-Limit.html))

### Reward shaping in practice

Real RLVR runs almost always combine multiple lightweight reward functions:

| Reward | Typical weight | Purpose |
|---|---|---|
| `correctness_reward` | 2.0 | Final answer matches ground truth. |
| `strict_format_reward` | 0.5 | Output exactly matches expected XML/JSON shape. |
| `soft_format_reward` | 0.5 | Looser regex match — partial credit. |
| `int_reward` | 0.5 | Answer is an integer (anti-hallucinated-prose). |
| `xml_tag_count_reward` | up to 0.5 | Small partial credit per required tag (helps cold-start). |
| `overlong_penalty` | negative | Discourages length blow-up — a common failure mode. |

---

## 3. Why RLVR beats RLHF (and where it doesn't)

| Dimension | RLHF | **RLVR** |
|---|---|---|
| Reward source | Learned reward model trained on human preferences | Deterministic verifier function |
| Labeling cost | High (pairwise prefs at scale) | Near-zero (just need ground-truth answers) |
| Reward hacking | Real risk; policy gaming RM artifacts | Eliminated for the verifier itself |
| GPU footprint | Policy + RM + (PPO) critic | Policy + (GRPO) **no critic, no RM** |
| Stability | Fragile; hard KL-β tuning | Generally more stable in published recipes |
| Domain coverage | Universal in principle | **Restricted to verifiable tasks** |

### Why this matters

- **No preference data.** You don't need an army of annotators producing pairwise comparisons.
- **No reward hacking against a frozen scorer.** The verifier *is* the ground truth — there's nothing to game.
- **Cheaper compute.** GRPO drops the value model; the policy + frozen reference is enough.
- **Stronger reasoning.** Most state‑of‑the‑art math/code reasoning models in 2025 (DeepSeek‑R1, Tülu 3, Qwen‑Math, etc.) are RLVR‑trained.

### Honest limitations

1. **Bounded domain.** RLVR doesn't apply to creative writing, dialogue helpfulness, or nuanced safety judgment. No oracle → no RLVR.
2. **Sharpens, doesn't expand.** Recent work shows RLVR mostly **concentrates** the base model's existing capability onto the verifier, rather than discovering novel reasoning. On AIME24, one study reports ~13% of base‑solvable problems become *unsolvable* post‑RLVR, with **0%** solved exclusively by the RLVR model. ([source](https://jianyuh.github.io/rlvr/2025/11/22/RLVR-Limit.html))
3. **Reward gaming via shortcuts.** Models can find ways to satisfy the verifier without performing the intended reasoning (e.g., memorized shortcuts on Activity Scheduling tasks). ([arXiv:2510.27044](https://arxiv.org/pdf/2510.27044))

---

## 4. Workflow sequence

The diagram below shows one training step. Repeat thousands of times.

```mermaid
sequenceDiagram
    autonumber
    participant DL as DataLoader
    participant T as GRPOTrainer
    participant POL as Policy (LLM)
    participant REF as Reference model (frozen)
    participant VLLM as vLLM rollout engine
    participant RF as Reward functions
    participant OPT as Optimizer

    DL->>T: batch of B prompts (+ ground-truth answers)
    T->>VLLM: send prompts, request G samples each
    VLLM->>POL: forward pass with current weights
    POL-->>VLLM: token logits
    VLLM-->>T: B*G completions + log-probs
    T->>REF: forward pass on completions (no grad)
    REF-->>T: reference log-probs (for KL penalty)
    T->>RF: score each completion
    RF->>RF: correctness check (extract answer, compare)
    RF->>RF: format check (regex / schema)
    RF->>RF: length / overlong penalty
    RF-->>T: list of rewards r_1..r_(B*G)
    T->>T: aggregate weighted reward R_i
    T->>T: group-relative advantage A_i = (R_i - μ_g) / σ_g
    T->>T: PPO-clipped surrogate loss + β · KL(π || π_ref)
    T->>OPT: backward + step
    OPT-->>POL: updated weights
    T->>VLLM: NCCL broadcast new weights
    T->>T: log mean reward, KL, completion length, format-pass rate
```

### Step list (for diagrams that don't render Mermaid)

1. **DataLoader → Trainer** — yield batch of B prompts with ground-truth answers.
2. **Trainer → vLLM** — request G samples per prompt (B × G total).
3. **vLLM → Trainer** — return completions and log-probabilities.
4. **Trainer → Reference model** — compute reference log-probs (for KL).
5. **Trainer → Reward functions** — correctness + format + length checks.
6. **Trainer** — aggregate `R_i = Σ wₖ · rₖ,ᵢ`.
7. **Trainer** — compute group-normalized advantages `A_i = (R_i − μ_g) / σ_g`.
8. **Trainer** — clipped surrogate loss + `β · KL(π || π_ref)`; backward; optimizer step.
9. **Trainer → vLLM** — NCCL-broadcast updated weights.
10. **Logging** — mean reward, KL, completion length, format-pass rate; periodic eval.
11. **Repeat from step 1** until `max_steps` or convergence.

---

## 5. End-to-end sample code (small model + GSM8K)

This is a complete, runnable RLVR fine-tuning script using HuggingFace **TRL**'s `GRPOTrainer`. It uses **Qwen2.5‑0.5B‑Instruct** so it fits in modest GPU memory; bump to 3B for stronger results if you have a 24 GB GPU.

### 5.1 Install

```bash
pip install "transformers>=4.45" "trl>=0.12" "datasets" "accelerate" "peft" "math-verify" "vllm"
```

### 5.2 Dataset prep

GSM8K answers are strings like `"...natalia sold 48/2 = <<48/2=24>>24 ... #### 72"`. Ground truth is the text after `####`.

```python
# data.py
from datasets import load_dataset

SYSTEM_PROMPT = """You are a careful math tutor.
Respond in EXACTLY this format:

<reasoning>
Step-by-step thinking here.
</reasoning>
<answer>
Final numeric answer here.
</answer>"""


def extract_hash_answer(text: str) -> str:
    return text.split("####")[-1].strip().replace(",", "")


def get_gsm8k(split: str = "train"):
    ds = load_dataset("openai/gsm8k", "main")[split]
    return ds.map(lambda r: {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": r["question"]},
        ],
        "answer": extract_hash_answer(r["answer"]),
    })
```

### 5.3 Reward functions

```python
# rewards.py
import re

ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL)
STRICT_RE = re.compile(
    r"^<reasoning>\n.*?\n</reasoning>\n<answer>\n.*?\n</answer>\s*$",
    re.DOTALL,
)
SOFT_RE = re.compile(r"<reasoning>.*?</reasoning>.*?<answer>.*?</answer>", re.DOTALL)


def _completion_text(c):
    # TRL gives chat-format completions: list of {"role","content"} dicts.
    return c[0]["content"] if isinstance(c, list) else c


def _extract(text: str) -> str:
    m = ANSWER_RE.search(text)
    return m.group(1).strip().replace(",", "") if m else ""


def correctness_reward(prompts, completions, answer, **kwargs):
    """+2.0 if extracted answer equals ground truth, else 0.0."""
    out = []
    for c, gt in zip(completions, answer):
        pred = _extract(_completion_text(c))
        out.append(2.0 if pred == gt else 0.0)
    return out


def int_reward(completions, **kwargs):
    """+0.5 if the answer is an integer — discourages prose answers."""
    out = []
    for c in completions:
        pred = _extract(_completion_text(c))
        out.append(0.5 if pred.lstrip("-").isdigit() else 0.0)
    return out


def strict_format_reward(completions, **kwargs):
    """+0.5 for exact XML shape."""
    return [
        0.5 if STRICT_RE.match(_completion_text(c)) else 0.0
        for c in completions
    ]


def soft_format_reward(completions, **kwargs):
    """+0.25 for looser shape match — gives gradient during cold-start."""
    return [
        0.25 if SOFT_RE.search(_completion_text(c)) else 0.0
        for c in completions
    ]


def xml_tag_count_reward(completions, **kwargs):
    """Small partial credit per required tag, max 0.5."""
    out = []
    for c in completions:
        text = _completion_text(c)
        score = 0.0
        for tag in ("<reasoning>", "</reasoning>", "<answer>", "</answer>"):
            score += 0.125 if tag in text else 0.0
        out.append(score)
    return out
```

The TRL contract: a custom reward function receives `prompts`, `completions`, plus every dataset column as a kwarg (so `answer` is auto-passed). It must return a `list[float]` of the same length as `completions`.

### 5.4 Training script

```python
# train_grpo.py
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from data import get_gsm8k
from rewards import (
    correctness_reward,
    int_reward,
    strict_format_reward,
    soft_format_reward,
    xml_tag_count_reward,
)

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"   # try 3B if you have 24+ GB
OUTPUT_DIR = "outputs/qwen2_5-0_5b-grpo-gsm8k"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype="bfloat16",
    device_map="auto",
)

train_ds = get_gsm8k("train").select(range(2000))   # subset for a quick run

lora = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

config = GRPOConfig(
    output_dir=OUTPUT_DIR,
    learning_rate=5e-6,
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    weight_decay=0.01,

    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    gradient_checkpointing=True,
    bf16=True,

    # GRPO-specific
    num_generations=8,             # G — group size per prompt
    max_prompt_length=512,
    max_completion_length=384,
    beta=0.04,                     # KL coefficient
    epsilon=0.2,                   # PPO-clip
    reward_weights=[1.0, 1.0, 1.0, 1.0, 1.0],

    # Faster rollout (optional — needs vllm installed)
    use_vllm=True,
    vllm_gpu_memory_utilization=0.5,

    max_steps=300,
    logging_steps=5,
    save_steps=100,
    report_to="none",
)

trainer = GRPOTrainer(
    model=model,
    processing_class=tokenizer,
    args=config,
    train_dataset=train_ds,
    peft_config=lora,
    reward_funcs=[
        correctness_reward,
        int_reward,
        strict_format_reward,
        soft_format_reward,
        xml_tag_count_reward,
    ],
)

trainer.train()
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
```

Launch with:

```bash
accelerate launch train_grpo.py
```

On a single 24 GB GPU with the 0.5B model, 300 steps run in roughly 30–60 minutes.

### 5.5 Evaluation

```python
# eval.py
import re
from data import SYSTEM_PROMPT, get_gsm8k
from rewards import _extract
from transformers import pipeline

CKPT = "outputs/qwen2_5-0_5b-grpo-gsm8k"

gen = pipeline("text-generation", model=CKPT, device_map="auto", torch_dtype="bfloat16")
test = get_gsm8k("test")

correct = 0
N = 200  # subset
for row in test.select(range(N)):
    prompt = gen.tokenizer.apply_chat_template(
        row["prompt"], tokenize=False, add_generation_prompt=True
    )
    out = gen(prompt, max_new_tokens=384, do_sample=False)[0]["generated_text"]
    completion = out[len(prompt):]
    pred = _extract(completion)
    if pred == row["answer"]:
        correct += 1

print(f"Accuracy: {correct}/{N} = {correct/N:.1%}")
```

A successful run typically lifts a tiny base model by **5–15 percentage points** on GSM8K. For larger lifts, scale up to Qwen2.5-3B and run for 1–2k steps.

---

## 6. Practical tips

- **Cold-start matters.** A pure correctness-only reward gives near-zero gradient at the start because almost no completion is correct. The format / partial-credit rewards bridge this gap. Drop them once correctness mean reward is rising steadily.
- **Watch completion length.** The classic RLVR failure mode is completions ballooning to satisfy length-correlated format rewards while accuracy degrades. Cap `max_completion_length` and consider adding `get_soft_overlong_punishment` from `trl.rewards`.
- **KL coefficient β.** 0.01–0.05 is the usual range. Too low → policy drifts and collapses. Too high → no learning.
- **Group size G = 8** is a good default. Higher G gives better advantage estimates at the cost of compute.
- **vLLM rollout is ~3–5× faster** than HF generation; install it whenever possible.
- **Start small.** Verify the pipeline runs end-to-end on a 0.5B model with a 200-row subset before scaling.

---

## 7. Further reading

- Tülu 3 paper — coined RLVR: <https://arxiv.org/abs/2411.15124>
- DeepSeekMath / GRPO: <https://arxiv.org/abs/2402.03300>
- DeepSeek-R1: <https://arxiv.org/abs/2501.12948>
- TRL `GRPOTrainer` docs: <https://huggingface.co/docs/trl/grpo_trainer>
- TRL built-in reward functions: <https://huggingface.co/docs/trl/rewards>
- Unsloth GRPO Colab notebook (T4-friendly): <https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Qwen2.5_%283B%29-GRPO.ipynb>
- verl framework (production): <https://github.com/verl-project/verl>
- "Limits of generalization in RLVR" (NeurIPS 2025): <https://arxiv.org/pdf/2510.27044>
