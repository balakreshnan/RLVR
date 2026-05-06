# Reinforcement Learning with Verifiable Rewards (RLVR): A Technical Guide

> **Key Finding:** RLVR is a post-training paradigm where a policy LLM is updated with rewards from a deterministic verifier (exact-match math grader, unit-test runner, regex format check) instead of from a learned reward model. The term was coined by AI2 in the Tülu 3 paper (arXiv:2411.15124, 22 Nov 2024). It is now standard practice for reasoning-style fine-tunes, typically paired with the GRPO algorithm from DeepSeekMath (arXiv:2402.03300).
> **Confidence:** HIGH — corroborated by primary papers, AI2 blog, and the canonical implementation in HuggingFace TRL.
> **Action:** Use this document as a reference for code targeting `trl.GRPOTrainer` (or the Unsloth GRPO wrapper) on small models such as Qwen2.5-0.5B/3B or Llama-3.2-1B with GSM8K-style data.

## Executive Summary

Reinforcement Learning with Verifiable Rewards (RLVR) is the simplest possible flavor of RL fine-tuning for LLMs: prompts are chosen so that correctness is *programmatically checkable*, and a hand-written verifier emits a scalar reward (typically `1.0` for correct, `0.0` otherwise, with optional shaped sub-rewards for output format). The policy is then updated with a policy-gradient algorithm — most commonly Group Relative Policy Optimization (GRPO), occasionally PPO, RLOO, REINFORCE++, or DAPO. The technique was named in AI2's Tülu 3 release ([arXiv:2411.15124](https://arxiv.org/abs/2411.15124)); GRPO itself was published earlier by DeepSeek in DeepSeekMath ([arXiv:2402.03300](https://arxiv.org/abs/2402.03300)), and the same recipe powered DeepSeek-R1's "aha moment" reasoning ([arXiv:2501.12948](https://arxiv.org/abs/2501.12948)).

RLVR's appeal is operational, not just methodological. There is no preference-data labeling, no learned reward model to train, no PPO-style critic to host, and no reward-hacking surface against a frozen scorer ([AI2 Tülu page](https://allenai.org/tulu)). The cost is domain narrowness: it only works where ground truth is mechanically checkable — math, code, structured extraction, instruction-following with regex constraints, theorem proving — and recent NeurIPS 2025 work shows it tends to sharpen capabilities already in the base model rather than discover new reasoning ([arXiv:2510.27044](https://arxiv.org/pdf/2510.27044)).

For a builder, the path of least resistance is `trl.GRPOTrainer` ([HF docs](https://huggingface.co/docs/trl/grpo_trainer)) or the Unsloth GRPO Colab notebooks ([Unsloth catalog](https://unsloth.ai/docs/get-started/unsloth-notebooks)) on a small Qwen/Llama base model with GSM8K. A working training run fits on a single Tesla T4 ([machine.dev recipe](https://machine.dev/docs/use-cases/grpo-fine-tuning/)).

## 1. Definition and Origin

**RLVR** is a fine-tuning regime where the reward signal for a sampled completion is produced by a deterministic, programmatic verifier rather than by a learned reward model. The verifier maps a prompt-completion pair to a real-valued reward — usually binary `{0, 1}` for "did the answer match the ground truth?" plus optional auxiliary rewards for format, length, or partial credit.

The term was introduced by the Allen Institute for AI in **Tülu 3: Pushing Frontiers in Open Language Model Post-Training**, first posted to arXiv on 22 November 2024 ([arXiv:2411.15124](https://arxiv.org/abs/2411.15124)). The paper's abstract is explicit: "The training algorithms for our models include supervised finetuning (SFT), Direct Preference Optimization (DPO), and a novel method we call Reinforcement Learning with Verifiable Rewards (RLVR)" ([arXiv abstract](https://arxiv.org/abs/2411.15124)). AI2's official Tülu page reinforces the same lineage and describes RLVR as the fourth stage of its post-training recipe — used "to enhance specific skills with verifiable rewards" after SFT and DPO ([allenai.org/tulu](https://allenai.org/tulu)).

While Tülu 3 supplied the *name*, the *technique* of using rule-based, ground-truth rewards to train LLMs predates the term. DeepSeek's **DeepSeekMath** (arXiv:2402.03300, 5 Feb 2024) trained DeepSeekMath-RL with binary correctness rewards on math problems and introduced the GRPO algorithm in the process ([arXiv:2402.03300](https://arxiv.org/abs/2402.03300)). DeepSeek then scaled the same idea in **DeepSeek-R1** (arXiv:2501.12948, 22 Jan 2025), demonstrating that "the reasoning abilities of LLMs can be incentivized through pure reinforcement learning (RL), obviating the need for human-labeled reasoning trajectories" — a striking validation of verifier-only training. The R1-Zero variant used only rule-based verifiable rewards (accuracy + format) directly on a base model with no SFT step.

So a concise lineage is: **DeepSeekMath (Feb 2024) introduced GRPO and verifiable math rewards → Tülu 3 (Nov 2024) coined "RLVR" → DeepSeek-R1 (Jan 2025) showed RLVR alone can produce a frontier reasoning model.**

## 2. How RLVR Works (Mechanism)

### 2.1 Core idea — replace the reward model

In standard RLHF (e.g., InstructGPT, ChatGPT), a *learned reward model* is trained on human preference comparisons and then used to score policy completions. RLVR removes that step. Instead, "models are trained on tasks with deterministic, verifiable rewards. … RLVR uses a deterministic reward mechanism where model outputs are automatically verified against known solutions" ([Vinija's Tülu 3 primer](https://vinija.ai/models/allenai-Tulu3/)). This eliminates two failure modes at once: (a) the cost and noise of preference labeling and (b) reward-model exploitation, where the policy learns to game artifacts of the learned scorer.

### 2.2 What "verifiable" means in practice

Tasks are *verifiable* when correctness can be checked by a small piece of code:

- **Math problems with known final answer** — extract `\boxed{...}` or the substring after `####` and compare ([Unsloth GRPO notebook](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Qwen2.5_%283B%29-GRPO.ipynb); [TRL `accuracy_reward`](https://huggingface.co/docs/trl/rewards)).
- **Code that must pass unit tests** — execute completion, run tests, reward = pass ratio.
- **Structured output / format checking** — regex match for required tags, JSON schema validity, instruction-following constraints (Tülu 3 uses IFEval-style verifiers).
- **Theorem proving** — Lean/Coq accepts the proof or rejects it.
- **Logic/games** — Sudoku validity, 2048 win condition (Unsloth ships notebooks for both).

If a task admits no such mechanical check (open-ended dialogue, creative writing, helpfulness in general chat), RLVR does not apply directly.

### 2.3 The RL loop

For each training step ([TRL grpo_trainer.md](https://github.com/huggingface/trl/blob/main/docs/source/grpo_trainer.md); [AI2 blog Tülu 3 405B](https://allenai.org/blog/tulu-3-405B)):

1. **Sample a batch of prompts** from the verifiable dataset.
2. **Generate G completions per prompt** from the current policy (typically G = 4–16; vLLM is used in TRL/Unsloth/verl for fast rollout).
3. **Score each completion** with one or more reward functions (correctness + format).
4. **Compute advantages.** GRPO normalizes within the group: `A_i = (r_i − mean(r_1..r_G)) / std(r_1..r_G)`. PPO instead trains a value head and computes GAE.
5. **Compute the clipped policy-gradient loss with a KL penalty** to a frozen reference model (the pre-RL checkpoint), preventing distribution collapse.
6. **Backprop and step the optimizer.**
7. **(Optional) sync weights to the inference engine** (NCCL broadcast to vLLM in AI2's recipe — "after each RLVR iteration, the weights are synchronized to the vLLM engine using NCCL broadcast" — [AI2 blog](https://allenai.org/blog/tulu-3-405B)).

### 2.4 Algorithms used

| Algorithm | Source | Key property |
|---|---|---|
| **PPO** | Schulman et al. 2017 | Requires a learned value/critic model; clipped surrogate objective. Tülu 3 8B/70B used PPO-style RLVR. |
| **GRPO** | DeepSeekMath, Feb 2024 ([arXiv:2402.03300](https://arxiv.org/abs/2402.03300)) | Drops the value model; advantage = group-normalized reward over G samples per prompt. Memory-friendly. Default in TRL, Unsloth, verl. |
| **REINFORCE++** | open-source variant | REINFORCE with normalization tricks; lighter than PPO. |
| **RLOO** | "REINFORCE Leave-One-Out" | Baseline = mean reward of the *other* completions in the group. TRL ships `RLOOTrainer`. |
| **DAPO** | DeepSeek-VL/follow-up | Decoupled clip + dynamic sampling; often paired with GRPO. |

A November 2025 review of six algorithms — "PPO, GRPO, RLOO, ReMax, Reinforce++, and DAPO" — concludes they perform comparably under verifiable rewards ([Jianyu Huang summary](https://jianyuh.github.io/rlvr/2025/11/22/RLVR-Limit.html)), so algorithm choice is mostly an implementation/memory-budget decision.

### 2.5 Reward shaping

Practical RLVR runs almost always combine **multiple reward functions** ([Unsloth notebook](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Qwen2.5_%283B%29-GRPO.ipynb)):

- `correctness_reward_func` → 2.0 if the extracted answer equals ground truth, else 0.0.
- `int_reward_func` → 0.5 if the extracted answer is numeric.
- `strict_format_reward_func` → 0.5 if the completion exactly matches the `<reasoning>…</reasoning><answer>…</answer>` regex.
- `soft_format_reward_func` → 0.5 for a looser regex match.
- `count_xml` → small partial credit for each present tag (0.125 each).

TRL ships first-class versions: `accuracy_reward` (math-verify based), `reasoning_accuracy_reward` (strips `<think>…</think>` then checks), `think_format_reward` (1.0 if `<think>` tags well-formed, else 0.0), and `get_soft_overlong_punishment` for length penalties ([TRL Reward Functions docs](https://huggingface.co/docs/trl/rewards)). Multi-reward weighting is configured via `GRPOConfig.reward_weights` (default 1.0 each) per [DeepWiki TRL](https://deepwiki.com/huggingface/trl/5.1-grpo-reward-functions).

## 3. Why RLVR is Better Than RLHF (and Where It Isn't)

| Dimension | RLHF | RLVR |
|---|---|---|
| Reward source | Learned RM trained on human preferences | Deterministic verifier function |
| Data labeling cost | High (pairwise human prefs at scale) | Near-zero (only need (prompt, ground-truth answer)) |
| Reward hacking | Real risk; models exploit RM artifacts | Eliminated for the verifier itself |
| Compute footprint | Policy + RM (and PPO critic) on GPU | Policy + (with GRPO) no critic, no RM |
| Domain coverage | Universal in principle | Restricted to verifiable tasks |
| Stability | Fragile; KL beta tuning hard | Generally more stable in published recipes |

The Tülu 3 team explicitly contrasts these: traditional RLHF "depends on a learned reward model, which introduces biases and inconsistencies. … RLVR ensures that reward signals are accurate and non-biased" ([Vinija's primer](https://vinija.ai/models/allenai-Tulu3/), summarizing the original paper).

**Limitations.** Two recent results temper the optimism:

1. **Generalization is shallow.** "RLVR improves evaluation metrics but often by reinforcing superficial heuristics rather than acquiring new reasoning strategies" ([arXiv:2510.27044](https://arxiv.org/pdf/2510.27044), NeurIPS 2025 MATH-AI workshop). On Activity Scheduling and Longest Increasing Subsequence, RLVR-trained models often resort to shortcuts that pass the verifier without reconstructing the intended algorithm.
2. **It rarely introduces *novel* reasoning patterns.** A widely cited investigation found that on AIME24, "13.3% of problems were solvable by the base model but not by the RLVR model, while 0.0% were solvable exclusively by the RLVR model" ([Reasoning Limits of LLMs Under RLVR](https://jianyuh.github.io/rlvr/2025/11/22/RLVR-Limit.html)). RLVR sharpens the prior; it does not expand it. Distillation can.
3. **No applicability to open-ended tasks.** Creative writing, dialogue helpfulness, nuanced safety judgments — these still need RLHF/RLAIF or constitutional methods because there is no automatic correctness oracle.

## 4. Key Implementations and Papers

| Resource | What it is | URL |
|---|---|---|
| Tülu 3 paper | Coins RLVR; full recipe for 8B/70B/405B | [arXiv:2411.15124](https://arxiv.org/abs/2411.15124) |
| AI2 Tülu 3 405B blog | Engineering details; vLLM + NCCL weight sync; iteration timings | [allenai.org/blog/tulu-3-405B](https://allenai.org/blog/tulu-3-405B) |
| DeepSeekMath paper | GRPO algorithm; binary math reward; 51.7% on MATH | [arXiv:2402.03300](https://arxiv.org/abs/2402.03300) |
| DeepSeek-Math GitHub | Reference implementation | [github.com/deepseek-ai/DeepSeek-Math](https://github.com/deepseek-ai/DeepSeek-Math) |
| DeepSeek-R1 paper | Pure-RL reasoning model; rule-based accuracy + format rewards | [arXiv:2501.12948](https://arxiv.org/abs/2501.12948) |
| TRL `GRPOTrainer` | Canonical Python API; contributed by Quentin Gallouédec | [huggingface.co/docs/trl/grpo_trainer](https://huggingface.co/docs/trl/grpo_trainer) |
| TRL Reward Functions | Built-in `accuracy_reward`, `think_format_reward`, etc. | [huggingface.co/docs/trl/rewards](https://huggingface.co/docs/trl/rewards) |
| Unsloth GRPO notebooks | Free-tier T4 fine-tunes for Qwen, Llama-3.2-1B, Gemma 4, gpt-oss-20B | [unsloth.ai/docs/get-started/unsloth-notebooks](https://unsloth.ai/docs/get-started/unsloth-notebooks) |
| verl (Volcano Engine) | Production-grade RL post-training framework, GRPO/PPO/multi-turn | [github.com/verl-project/verl](https://github.com/verl-project/verl) |
| OpenRLHF | Earlier alternative full-featured RLHF/RLVR framework | github.com/OpenRLHF/OpenRLHF |

**Notable benchmark results.** DeepSeekMath 7B reached **51.7% on MATH** (60.9% with self-consistency over 64 samples) — competitive with Gemini-Ultra and GPT-4 at the time of publication ([arXiv:2402.03300](https://arxiv.org/abs/2402.03300)). Tülu 3 405B with RLVR matched or surpassed DeepSeek V3 and GPT-4o on safety/reasoning benchmarks; AI2 specifically reports that "the RLVR framework improved the MATH performance more significantly at a larger scale" ([AI2 blog](https://allenai.org/blog/tulu-3-405B)). Common training datasets are GSM8K (8.5K grade-school word problems), MATH (12.5K competition problems), DeepMath-103K (TRL's default), and IFEval for instruction-following.

## 5. End-to-End Fine-Tuning Workflow

The standard small-model recipe targets a 0.5B–3B parameter base model and the GSM8K dataset. The Unsloth Qwen2.5-3B-GRPO Colab and TRL's quickstart converge on the same shape; below is the consolidated reference.

### 5.1 Dataset format

Each row = (prompt, verifiable answer). For GSM8K:

```python
from datasets import load_dataset
data = load_dataset("openai/gsm8k", "main")["train"]
# row["question"] is the word problem
# row["answer"] ends with "#### <number>"; ground truth = text after "####"
```

The trainer expects either chat-formatted prompts (list of `{"role", "content"}`) or raw strings; you typically map to:

```python
{"prompt": [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": row["question"]}],
 "answer": extract_hash_answer(row["answer"])}
```

### 5.2 Base model choice

Recommended for single-GPU experiments (per [Unsloth catalog](https://unsloth.ai/docs/get-started/unsloth-notebooks)):

- **Qwen2.5-0.5B-Instruct** — TRL's official quickstart model on `trl-lib/DeepMath-103K`.
- **Qwen2.5-3B-Instruct** — Unsloth's most popular GRPO demo target.
- **Llama-3.2-1B / 3B** — Unsloth ships an Advanced GRPO LoRA notebook.
- **SmolLM2-1.7B**, **Gemma 3 (1B/4B)**, **Phi-4 14B** — also covered.

Smaller models train faster but may lack the capability headroom for hard MATH problems. Qwen2.5 base models are widely reported as the strongest "small" starting point for math RLVR.

### 5.3 Reward function design

Three cooperating rewards work well for math reasoning ([Unsloth notebook](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Qwen2.5_%283B%29-GRPO.ipynb)):

```python
def extract_xml_answer(text: str) -> str:
    return text.split("<answer>")[-1].split("</answer>")[0].strip()

def correctness_reward_func(prompts, completions, answer, **kwargs):
    responses = [c[0]["content"] for c in completions]
    extracted = [extract_xml_answer(r) for r in responses]
    return [2.0 if e == a else 0.0 for e, a in zip(extracted, answer)]

def strict_format_reward_func(completions, **kwargs):
    pattern = r"^<reasoning>\n.*?\n</reasoning>\n<answer>\n.*?\n</answer>\n$"
    responses = [c[0]["content"] for c in completions]
    return [0.5 if re.match(pattern, r) else 0.0 for r in responses]

def int_reward_func(completions, **kwargs):
    extracted = [extract_xml_answer(c[0]["content"]) for c in completions]
    return [0.5 if e.isdigit() else 0.0 for e in extracted]
```

The custom reward function contract per TRL is: **kwargs include `prompts`, `completions`, `completion_ids`, `trainer_state`, plus every dataset column except `prompt`**, and the function must return `list[float]` (or `None` per-sample for multi-task skipping) — see [DeepWiki: GRPO Reward Functions](https://deepwiki.com/huggingface/trl/5.1-grpo-reward-functions).

### 5.4 Training loop with GRPO (TRL canonical pattern)

The minimum viable script from TRL's docs ([grpo_trainer.md](https://github.com/huggingface/trl/blob/main/docs/source/grpo_trainer.md)):

```python
# train_grpo.py
from datasets import load_dataset
from trl import GRPOTrainer
from trl.rewards import accuracy_reward

dataset = load_dataset("trl-lib/DeepMath-103K", split="train")
trainer = GRPOTrainer(
    model="Qwen/Qwen2-0.5B-Instruct",
    reward_funcs=accuracy_reward,
    train_dataset=dataset,
)
trainer.train()
```

For the Unsloth + LoRA pattern (T4-compatible, 4-bit quantized):

```python
from unsloth import FastLanguageModel
from trl import GRPOConfig, GRPOTrainer

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen2.5-3B-Instruct",
    max_seq_length=1024,
    load_in_4bit=True,
    fast_inference=True,           # vLLM rollout
    max_lora_rank=64,
    gpu_memory_utilization=0.9,
)
model = FastLanguageModel.get_peft_model(
    model, r=64, lora_alpha=64,
    target_modules=["q_proj","k_proj","v_proj","o_proj",
                    "gate_proj","up_proj","down_proj"],
    use_gradient_checkpointing="unsloth",
    random_state=3407,
)

training_args = GRPOConfig(
    learning_rate=5e-6,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    num_generations=8,             # G — group size
    max_prompt_length=256,
    max_completion_length=200,
    max_steps=250,
    save_steps=50,
    output_dir="outputs",
)

trainer = GRPOTrainer(
    model=model,
    processing_class=tokenizer,
    reward_funcs=[
        correctness_reward_func,
        strict_format_reward_func,
        soft_format_reward_func,
        int_reward_func,
        xmlcount_reward_func,
    ],
    args=training_args,
    train_dataset=dataset,
)
trainer.train()
```

Distributed launch is `accelerate launch train_grpo.py` ([TRL docs](https://huggingface.co/docs/trl/grpo_trainer)). On 8 GPUs the DeepMath-103K quickstart takes ~1 day. On a single T4 with LoRA, the Qwen2.5-3B / GSM8K run completes ~250 steps in roughly 30 minutes ([machine.dev](https://machine.dev/docs/use-cases/grpo-fine-tuning/)).

### 5.5 Evaluation

Standard practice:

- **GSM8K test split** — extract the `<answer>` and compare to the `####` ground truth (exact-match accuracy).
- **MATH test split** — use `math_verify` library for symbolic equality, since `\frac{1}{2}` and `0.5` are both correct.
- **pass@1 vs pass@k** — RLVR typically lifts pass@1 substantially while sometimes *reducing* pass@k for large k, so include both ([RLVR limits review](https://jianyuh.github.io/rlvr/2025/11/22/RLVR-Limit.html)).
- Optional: hold out a contamination-checked eval set (Tülu 3 invests heavily in this).

## 6. Sample Code References

The most practically useful reference implementations, in increasing order of customization:

1. **TRL Quickstart** — minimal `GRPOTrainer(model=..., reward_funcs=accuracy_reward, train_dataset=...)`. Source: [grpo_trainer.md](https://github.com/huggingface/trl/blob/main/docs/source/grpo_trainer.md).
2. **TRL built-in rewards module** — `from trl.rewards import accuracy_reward, reasoning_accuracy_reward, think_format_reward, get_soft_overlong_punishment` ([rewards docs](https://huggingface.co/docs/trl/rewards)). Use these to avoid hand-writing math parsers.
3. **Unsloth Qwen2.5-3B-GRPO notebook** — canonical end-to-end small-model RLVR walkthrough; uses willccbb's reward stack on GSM8K with LoRA + 4-bit quant; runs on free Colab T4. URL: [Colab notebook](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Qwen2.5_%283B%29-GRPO.ipynb).
4. **Unsloth Llama-3.2-1B advanced GRPO LoRA notebook** — same recipe at the smallest practical scale (~1B params).
5. **HuggingFace cookbook VLM GRPO recipe** — extends to vision-language models with `lmms-lab/multimodal-open-r1-8k-verified`. Useful pattern for multimodal RLVR.
6. **verl** ([github.com/verl-project/verl](https://github.com/verl-project/verl)) — production framework when you outgrow single-node TRL; supports GRPO, PPO, multi-turn agentic RL, vLLM/SGLang rollout.

**Exact API patterns to copy:**

- `GRPOTrainer(model=<str|PreTrainedModel>, reward_funcs=<callable|list[callable]|str>, train_dataset=<Dataset>, args=<GRPOConfig>, processing_class=<Tokenizer>)`
- Custom reward function: `def fn(prompts, completions, completion_ids=None, trainer_state=None, **dataset_columns) -> list[float]` ([DeepWiki](https://deepwiki.com/huggingface/trl/5.1-grpo-reward-functions)).
- Dataset must contain a `"prompt"` column (chat-formatted list or string); other columns are forwarded to reward functions as kwargs.
- Important `GRPOConfig` knobs: `num_generations` (G), `learning_rate` (~5e-6 to 1e-5 for small models), `beta` (KL coefficient), `max_prompt_length`, `max_completion_length`, `reward_weights`, `epsilon` (PPO-clip), `use_vllm`.

## 7. Workflow Sequence (for a Sequence Diagram)

The RLVR training loop, in discrete steps suitable for a UML/sequence diagram:

1. **DataLoader → Trainer**: yield batch of `B` prompts (with ground-truth answers).
2. **Trainer → InferenceEngine (vLLM)**: send prompts, request `G` samples each (so `B × G` completions total).
3. **InferenceEngine → Trainer**: return completions and per-token log-probabilities.
4. **Trainer → ReferenceModel**: forward pass on completions to get reference log-probs (for KL).
5. **Trainer → RewardFunctions** (one or many, called sequentially or async):
   - **Correctness verifier**: parse answer, compare to ground truth → `r_correct`.
   - **Format verifier**: regex match → `r_format`.
   - **Length / overlong penalty** (optional) → `r_len`.
6. **Trainer**: aggregate `R_i = Σ w_k · r_{k,i}` per completion using `reward_weights`.
7. **Trainer**: compute group-relative advantages `A_i = (R_i − μ_g) / σ_g` over each group of G.
8. **Trainer**: compute clipped surrogate loss + β·KL(policy ‖ reference); backward; optimizer step.
9. **Trainer → InferenceEngine**: NCCL-broadcast updated weights to vLLM (every step or every N steps).
10. **Trainer**: log metrics (mean reward, KL, completion length, format-pass rate); periodically run eval on held-out set.
11. Repeat from step 1 until `max_steps` or convergence.

A pre-mortem on this pipeline: the most common failure is **completion-length blow-up driven by reward shaping** — models discover that long pseudo-reasoning gets partial format credit, KL diverges, and quality collapses. Mitigations: cap with `max_completion_length`, add `get_soft_overlong_punishment`, raise the KL coefficient, and monitor mean completion length as a first-class metric (the AI2 Tülu 3 405B blog explicitly tracks "verifiable rewards, KL divergence, and response length over episodes" — [AI2 blog](https://allenai.org/blog/tulu-3-405B)).

## Conclusion

RLVR is, mechanically, the simplest possible RL recipe for LLMs and now produces the strongest open math/reasoning models. **The reason it works is not algorithmic novelty — GRPO is a 2024 PPO variant, the rewards are a few dozen lines of Python — but the alignment between the reward signal and the actual task: when correctness is mechanically checkable, the verifier is unhackable in a way that learned reward models never are.** This is also exactly why RLVR's domain is bounded: any task with no oracle (creative writing, nuanced helpfulness, conversational tone) still needs RLHF/RLAIF. And recent NeurIPS work shows even within-domain, RLVR mostly *concentrates* the base model's existing capability onto the verifier rather than discovering new reasoning, which has implications for benchmark interpretation but not for the practical recipe.

For a writer building executable code: target `trl.GRPOTrainer` (canonical) or Unsloth's wrapper (T4-friendly), pair `correctness_reward + format_reward + length_penalty`, start with Qwen2.5-0.5B/3B-Instruct on GSM8K, evaluate with both pass@1 and pass@8, and watch completion length. The published recipes converge on these defaults for good reason.

**Confidence:** HIGH on definitions, mechanism, algorithms, and the API patterns (every load-bearing claim has at least two primary sources, including the original papers and HuggingFace's official docs/source). MODERATE on specific hyperparameter values (these are demo defaults; real runs need tuning). MODERATE on RLVR's reasoning-vs-sampling-efficiency limitation — supported by NeurIPS 2025 work but the literature is still rapidly evolving.

## Sources

1. Lambert, N., et al. *Tülu 3: Pushing Frontiers in Open Language Model Post-Training*. arXiv:2411.15124, Nov 2024 / Apr 2025. https://arxiv.org/abs/2411.15124
2. Allen Institute for AI. *Tülu 3 model family page*. https://allenai.org/tulu
3. Allen Institute for AI. *Scaling the Tülu 3 post-training recipes to surpass DeepSeek V3* (Tülu 3 405B blog). 30 Jan 2025. https://allenai.org/blog/tulu-3-405B
4. Shao, Z., et al. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*. arXiv:2402.03300, Feb 2024. https://arxiv.org/abs/2402.03300
5. DeepSeek-AI. *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*. arXiv:2501.12948, Jan 2025. https://arxiv.org/abs/2501.12948
6. DeepSeek-AI. *DeepSeek-Math GitHub repository*. https://github.com/deepseek-ai/DeepSeek-Math
7. HuggingFace. *GRPO Trainer documentation*. https://huggingface.co/docs/trl/grpo_trainer
8. HuggingFace. *TRL Reward Functions documentation*. https://huggingface.co/docs/trl/rewards
9. HuggingFace. *trl/docs/source/grpo_trainer.md (GitHub source)*. https://github.com/huggingface/trl/blob/main/docs/source/grpo_trainer.md
10. DeepWiki. *GRPO Reward Functions reference (huggingface/trl source code analysis)*. https://deepwiki.com/huggingface/trl/5.1-grpo-reward-functions
11. Unsloth AI. *Qwen2.5 (3B) GRPO Colab notebook*. https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Qwen2.5_%283B%29-GRPO.ipynb
12. Unsloth AI. *Unsloth Notebooks index*. https://unsloth.ai/docs/get-started/unsloth-notebooks
13. Paniego, S. *Post training a VLM for reasoning with GRPO using TRL* (HuggingFace cookbook). https://colab.research.google.com/github/huggingface/cookbook/blob/main/notebooks/en/fine_tuning_vlm_grpo_trl.ipynb
14. verl Project. *verl/HybridFlow: A Flexible and Efficient RL Post-Training Framework*. https://github.com/verl-project/verl
15. Alam, M. T., & Rastogi, N. *Limits of Generalization in RLVR: Two Case Studies in Mathematical Reasoning*. arXiv:2510.27044, NeurIPS 2025 MATH-AI Workshop. https://arxiv.org/pdf/2510.27044
16. Huang, J. *Reasoning Limits of LLMs Under RLVR* (review of "Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?"). 22 Nov 2025. https://jianyuh.github.io/rlvr/2025/11/22/RLVR-Limit.html
17. Ak, A. *The Allen Institute for AI Releases Tülu 3 405B*. MarkTechPost, 31 Jan 2025. https://www.marktechpost.com/2025/01/31/the-allen-institute-for-ai-ai2-releases-tulu-3-405b-scaling-open-weight-post-training-with-reinforcement-learning-from-verifiable-rewards-rlvr-to-surpass-deepseek-v3-and-gpt-4o-in-key-benchmarks/
18. Vinija's Notes. *Primers • Tülu 3*. https://vinija.ai/models/allenai-Tulu3/
19. machine.dev. *GRPO Fine-Tuning use case docs (Qwen 2.5 3B + GSM8K)*. https://machine.dev/docs/use-cases/grpo-fine-tuning/
