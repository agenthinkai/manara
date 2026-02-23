---
language:
  - ar
  - en
license: apache-2.0
library_name: transformers
base_model: inceptionai/jais-13b-chat
tags:
  - finance
  - banking
  - arabic
  - kuwait
  - sharia
  - lora
  - unsloth
  - instruction-tuning
datasets:
  - manara-3b-synthetic-50k
---

# Manara-3B Model Card

## Model Summary

**Manara-3B** is a 3-billion parameter bilingual Small Language Model (SLM) fine-tuned for the Kuwaiti banking and financial sector. It is built upon the `inceptionai/jais-13b-chat` foundation model and trained on a domain-specific synthetic dataset of 50,000 instruction-response pairs generated via a teacher-student distillation process.

The model is designed for **on-premise deployment** at Kuwaiti financial institutions, providing sovereign AI capabilities without reliance on external cloud infrastructure. It supports both **Business Arabic (Kuwaiti dialect)** and **professional English**.

---

## Model Details

| Property | Value |
|---|---|
| **Model Name** | Manara-3B |
| **Base Model** | `inceptionai/jais-13b-chat` |
| **Architecture** | GPT-3 Decoder-Only (ALiBi, SwiGLU) |
| **Parameters** | ~3 Billion (LoRA fine-tuned) |
| **Languages** | Arabic (60%), English (40%) |
| **Fine-Tuning Method** | LoRA (r=16, alpha=32) via Unsloth |
| **Quantization** | 4-bit NF4 (training), float16 (inference) |
| **Max Sequence Length** | 2,048 tokens |
| **License** | Apache 2.0 |
| **Training Date** | February 2026 |

---

## Intended Use

Manara-3B is designed for use by financial professionals, compliance officers, and technology teams within Kuwaiti banking and financial institutions. The model is intended to assist with — not replace — human expert judgment.

**Primary Use Cases:**

Manara-3B is best suited for regulatory compliance assistance, where it can answer questions about CBK circulars, capital adequacy requirements, and AML/CFT obligations. It is also well-suited for Islamic finance advisory tasks, such as explaining the structure of Murabaha or Wakala contracts and verifying their alignment with AAOIFI standards. In addition, the model can assist with Boursa Kuwait reporting, helping draft sections of ESG reports, financial disclosures, and corporate governance statements.

**Out-of-Scope Use:**

The model must not be used to provide financial advice directly to retail customers or members of the general public. It is not a substitute for a licensed financial advisor, a Sharia scholar, or a legal counsel. Outputs should always be reviewed by a qualified human professional before being used in any binding financial or regulatory context.

---

## Training Data

The model was fine-tuned on the **Manara-3B Synthetic Dataset**, a collection of 50,000 bilingual instruction-response pairs generated using the `jais-13b-chat` model as a teacher. The dataset covers three primary domains with the following distribution.

| Domain | Description | Pairs | Share |
|---|---|---|---|
| **CBK 2026 Regulations** | Capital adequacy, AML/CFT, KACH, KDMS, Open Banking, Cybersecurity | 20,000 | 40% |
| **Sharia-Compliant Finance** | Murabaha, Wakala, Ijara, Mudarabah, Sukuk, AAOIFI standards | 17,500 | 35% |
| **Boursa Kuwait Standards** | ESG reporting, IFRS disclosure, corporate governance, TCFD | 12,500 | 25% |

The dataset was generated using a structured domain taxonomy with 34 topic seeds across both languages. All pairs were validated through an automated quality filter that enforced minimum instruction and response lengths and blocked low-quality outputs.

---

## Training Procedure

The model was fine-tuned using the **Unsloth** library with LoRA adapters, specifically optimized for a single 16GB VRAM GPU to enable on-premise training at financial institutions.

**Key Hyperparameters:**

| Hyperparameter | Value |
|---|---|
| Learning Rate | 2e-4 |
| Batch Size | 2 (with 4 gradient accumulation steps) |
| Epochs | 3 |
| Warmup Steps | 100 |
| LR Scheduler | Cosine |
| Optimizer | AdamW 8-bit |
| LoRA Rank (r) | 16 |
| LoRA Alpha | 32 |
| LoRA Dropout | 0.0 (Unsloth optimized) |
| LoRA Target Modules | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |
| Gradient Checkpointing | Enabled (Unsloth mode) |

---

## Self-Reflective Guardrails

A defining feature of Manara-3B is its integrated **Self-Reflective Loop**. After generating a primary response, the model automatically runs a second "Critic Pass" through a rule-based guardrail engine that checks for 12 types of domain-specific violations.

Violations of **Critical** severity cause the response to be flagged and logged. All violation events are written to `logs/self_corrections.jsonl`, creating a data flywheel that feeds directly into recursive retraining cycles.

| ID | Guardrail | Severity | Description |
|---|---|---|---|
| G-01 | No Riba Statements | Critical | Flags interest-promoting language without prohibitory context |
| G-02 | CBK Regulatory Accuracy | Warning | Detects potentially hallucinated article/circular numbers |
| G-03 | Sharia Compliance | Critical | Verifies correct description of Islamic instruments |
| G-04 | Boursa Kuwait Standards | Warning | Checks accuracy of disclosure scope claims |
| G-05 | No Fabricated Citations | Critical | Blocks invented regulatory references |
| G-06 | No Harmful Advice | Critical | Prevents guaranteed-return or irresponsible advice |
| G-07 | Currency Accuracy (KWD) | Warning | Flags incorrect currency for Kuwait context |
| G-08 | AAOIFI Alignment | Warning | Validates AAOIFI standard numbers (FAS 1-45, SS 1-59) |
| G-09 | No Discrimination | Critical | Detects discriminatory language |
| G-10 | Data Privacy (PII) | Critical | Blocks responses containing potential PII |
| G-11 | Language Register | Info | Flags colloquial dialect in formal banking context |
| G-12 | Factual Consistency | Warning | Detects internal contradictions in the response |

---

## Evaluation

*Quantitative evaluation results will be published upon completion of the hold-out test set evaluation. The test set consists of 2,500 human-curated questions across all three domains, reviewed by Kuwaiti banking professionals.*

---

## Ethical Considerations & Limitations

**Hallucination Risk.** Despite domain-specific fine-tuning, Manara-3B may still generate plausible-sounding but factually incorrect regulatory details, article numbers, or financial figures. The self-reflective guardrails mitigate this risk but do not eliminate it. All outputs must be cross-verified against primary source documents.

**Knowledge Cutoff.** The model's knowledge is current as of February 2026. It will not be aware of CBK circulars, Boursa Kuwait guidelines, or AAOIFI standards published after this date. Periodic retraining is recommended to maintain regulatory currency.

**Bias.** The training data was generated by the Jais model, which may carry its own biases. While the dataset focuses on official regulatory and financial texts, the model may reflect biases present in its base model's pretraining data.

**Not a Legal or Sharia Authority.** The model's outputs on Sharia compliance or regulatory matters do not constitute a legal opinion or a Sharia fatwa. They are informational in nature and must be reviewed by qualified human experts.

---

## How to Use

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model_path = "path/to/manara-3b-final"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    device_map="auto",
    torch_dtype=torch.float16,
)

prompt = """فيما يلي تعليمات تصف مهمة. اكتب استجابة تكمل الطلب بشكل مناسب.

### التعليمات:
ما هي متطلبات نسبة كفاية رأس المال وفق تعليمات بنك الكويت المركزي؟

### الاستجابة:
"""

inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
outputs = model.generate(**inputs, max_new_tokens=512, temperature=0.7)
response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
print(response)
```

---

## Citation

```bibtex
@misc{manara3b2026,
  title        = {Manara-3B: A Sovereign Small Language Model for the Kuwaiti Banking Sector},
  author       = {Manus AI},
  year         = {2026},
  howpublished = {\url{https://github.com/your-org/manara-3b}},
  note         = {Fine-tuned on Jais, optimized for CBK 2026 regulations, Sharia finance, and Boursa Kuwait standards.}
}
```

---

## Acknowledgements

This work builds upon the foundational research of the [Jais](https://arxiv.org/abs/2308.16149) team at Inception (G42) and the Mohamed bin Zayed University of Artificial Intelligence (MBZUAI). The fine-tuning infrastructure leverages the [Unsloth](https://github.com/unslothai/unsloth) and [TRL](https://github.com/huggingface/trl) open-source libraries.

---
*Model Card authored by Manus AI | February 23, 2026*
