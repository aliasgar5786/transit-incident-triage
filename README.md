# TransitTriage: fine-tuning a 0.5B open-source LLM to triage real transit safety incidents

## Results in plain English

- **Headline:** the fine-tuned small model gets **88.5%** (macro-F1) on 2026 transit safety incidents it never saw, up from **15%** before fine-tuning.
- **What it means:** a free, 0.5-billion-parameter model running on a laptop CPU can read an incident write-up and fill in the category, injury and fatality fields about as well as a frontier model, in about 0.4 seconds per report.
- **Compared with:** a standard keyword model (TF-IDF) got the whole record right 80.9% of the time; the fine-tuned model 87.2% (a real difference, p < 0.001). A frontier-model reference got 85.5%.
- **Caveat:** on the category field alone, the gain over the keyword model is borderline (p = 0.053), and the README says so.

> **TL;DR** I fine-tuned **Qwen2.5-0.5B-Instruct** with **LoRA** (8.8M trainable params, CPU-only, 2 h 3 min) to turn free-text transit incident reports into structured triage JSON. On **2026 incidents the model never saw**, it goes from **0.15 → 0.885 macro-F1** over the base model, gets the full record right more often than a strong TF-IDF baseline (0.872 vs 0.809 exact match, p < 0.001), and matches a frontier-model reference (0.855 exact match) while running locally in ~0.4 s per report on a 4-core CPU.

![results by system](results/figures/macro_f1.png)

## Why this problem

I spent two years in bus operations at the MBTA (Boston). Every safety or security event (a bus clipping a car, an operator assault, a smoke condition on a train) gets written up as a free-text narrative, then someone has to classify it, flag injuries and fatalities, and route it. Federal law requires agencies to report these to the FTA's **National Transit Database (NTD)**, which publishes them, so there is a large, real, labeled corpus to learn from.

The task: given the narrative, output

```json
{"category": "assault_on_worker", "injury": true, "fatality": false}
```

across an 11-class operational taxonomy (collisions, derailments, fires, assaults on workers vs. the public, robbery/theft, self-harm, homicide, security threats, other).

## Data

* **Source:** [NTD Major Safety & Security Events](https://data.transportation.gov/d/9ivb-8ae9), US DOT open data (public domain). 39,813 events from 2023 to 2026, from every US transit agency.
* **Labels:** I collapsed NTD's 40+ `event_type` values into 11 triage classes (mapping in [`src/prepare_data.py`](src/prepare_data.py)). Injury/fatality flags come from the reported counts. The ambiguous 2023-only "Assault" type is dropped.
* **Temporal split (no leakage from the future):**

| Split | Period | n | Notes |
|---|---|---|---|
| train | Jan 2023 – Jun 2025 | 2833 | capped at 300/class |
| val | Jul – Dec 2025 | 266 | capped at 25/class, used for early-stopping signal only |
| **test** | **2026** | **580** | capped at 60/class → balanced, macro-F1 is meaningful |
| test_natural | 2026 | 300 | real-world class mix (66% bus collisions) |

## Systems compared

| System | What it is |
|---|---|
| `majority` | always predicts the most common class |
| `tfidf_logreg` | TF-IDF (1–2 grams) + class-balanced logistic regression, one model per field. **The baseline to beat.** |
| `qwen2.5-0.5b_zeroshot` | base model, same prompt with label definitions |
| `qwen2.5-0.5b_fewshot11` | base model + one example per class in context |
| `qwen2.5-1.5b_zeroshot` | 3× larger base model, zero-shot |
| **`qwen2.5-0.5b_lora`** | **base 0.5B + my LoRA adapter** |
| `claude-sonnet_agent-preview` | frontier model reference, same instructions, blind to labels (see caveat) |

## Results

### Held-out 2026 test set (balanced)

| System | Accuracy | Macro-F1 [95% CI] | Injury F1 | Fatality F1 | Exact match | Valid JSON | Latency/report |
|---|---|---|---|---|---|---|---|
| majority | 0.103 | 0.017 [0.013-0.021] | 0.695 | 0.000 | 0.078 | 100.0% | 0 ms |
| qwen2.5-0.5b_zeroshot | 0.188 | 0.152 [0.120-0.181] | 0.826 | 0.000 | 0.117 | 99.0% | 980 ms |
| qwen2.5-0.5b_fewshot11 | 0.328 | 0.250 [0.219-0.281] | 0.710 | 0.331 | 0.217 | 99.0% | 1342 ms |
| qwen2.5-1.5b_zeroshot | 0.498 | 0.418 [0.379-0.453] | 0.802 | 0.271 | 0.317 | 99.8% | 1209 ms |
| tfidf_logreg | 0.867 | 0.854 [0.819-0.883] | 0.942 | 0.819 | 0.809 | 100.0% | 0 ms |
| qwen2.5-0.5b_lora | 0.890 | 0.885 [0.856-0.911] | 0.979 | 0.953 | 0.872 | 100.0% | 424 ms |
| claude-sonnet_agent-preview | 0.917 | 0.906 [0.877-0.930] | 0.938 | 0.961 | 0.855 | 100.0% | 0 ms |

### Per-class F1 (2026 test)

| Class | majority | qwen2.5-0.5b_zeroshot | qwen2.5-0.5b_fewshot11 | qwen2.5-1.5b_zeroshot | tfidf_logreg | qwen2.5-0.5b_lora | claude-sonnet_agent-preview |
|---|---|---|---|---|---|---|---|
| assault_on_public | 0.00 | 0.37 | 0.46 | 0.41 | 0.81 | 0.90 | 0.89 |
| assault_on_worker | 0.00 | 0.03 | 0.15 | 0.50 | 0.86 | 0.90 | 0.97 |
| derailment | 0.00 | 0.03 | 0.50 | 0.69 | 0.96 | 0.95 | 1.00 |
| fire | 0.00 | 0.21 | 0.63 | 0.89 | 0.92 | 0.93 | 0.90 |
| homicide | 0.00 | 0.00 | 0.00 | 0.09 | 0.71 | 0.86 | 0.89 |
| non_rail_collision | 0.19 | 0.17 | 0.29 | 0.68 | 0.89 | 0.96 | 0.97 |
| other | 0.00 | 0.00 | 0.03 | 0.06 | 0.80 | 0.76 | 0.80 |
| rail_collision | 0.00 | 0.23 | 0.37 | 0.24 | 0.84 | 0.80 | 0.88 |
| robbery_theft | 0.00 | 0.27 | 0.03 | 0.32 | 0.89 | 0.93 | 0.97 |
| security_threat | 0.00 | 0.22 | 0.29 | 0.61 | 0.83 | 0.84 | 0.76 |
| self_harm | 0.00 | 0.12 | 0.00 | 0.12 | 0.89 | 0.90 | 0.92 |

### Natural class mix (2026, 300 reports)

|---|---|---|---|---|---|---|---|
| majority | 0.663 | 0.073 [0.069-0.076] | 0.830 | 0.000 | 0.467 | 100.0% | 0 ms |
| qwen2.5-0.5b_zeroshot | 0.353 | 0.156 [0.090-0.197] | 0.887 | 0.000 | 0.217 | 100.0% | 469 ms |
| tfidf_logreg | 0.920 | 0.551 [0.430-0.625] | 0.950 | 0.667 | 0.857 | 100.0% | 0 ms |
| qwen2.5-0.5b_lora | 0.907 | 0.561 [0.444-0.634] | 0.981 | 0.889 | 0.880 | 100.0% | 438 ms |

(The few-shot, 1.5B and frontier systems were run on the balanced test set only.)

Macro-F1 on the natural split is noisy because several classes have only 1–5 examples; accuracy is the more meaningful number there.

![confusion matrix](results/figures/confusion_matrix.png)

## What the results say

1. **Fine-tuning is what makes the small model useful.** The same 0.5B model goes from 0.15 to **0.885 macro-F1** and from 12% to **87% exact match**. Prompting harder does not get there: 11 in-context examples only reach 0.25, and a 3× larger model zero-shot reaches 0.42.
2. **The fine-tuned 0.5B model has the best full-record accuracy of any system (0.872 exact match).** It beats TF-IDF by **+6.3 pts (paired bootstrap p < 0.001)** and edges the frontier reference (+1.7 pts, not significant, p = 0.19).
3. **The biggest gains are on the safety-critical fields.** Fatality F1 rises from 0.82 (TF-IDF) to **0.95**, and injury F1 from 0.94 to **0.98**, the best of all systems. These fields depend on reading the narrative ("pronounced deceased at scene", "refused medical"), which bag-of-words models handle poorly.
4. **On category alone, a classic baseline is a strong competitor.** The fine-tuned model is +3.1 macro-F1 over TF-IDF, but that gap is borderline (p = 0.053), and the frontier model is about 2 points higher still (not significant). I report this instead of hiding it: if you only need the category and want zero GPU, TF-IDF is a very reasonable choice.
5. **Many remaining errors are label ambiguity, not model failure.** The most common confusion is `rail_collision → other` on people struck after falling to the tracks, and `other → fire` on fire alarm activations with no fire. See [`results/error_analysis.md`](results/error_analysis.md).
6. **TF-IDF and the LLM make different mistakes** (49 reports only the LLM gets right, 36 only TF-IDF gets right), which suggests an ensemble or confidence-based cascade would push accuracy further.

![training curve](results/figures/training_curve.png)

## Evaluation methodology

* **Same prompt, same parser, same metrics for every system.** [`src/common.py`](src/common.py) holds the one system prompt and the one JSON parser; invalid outputs fall back to `other` and count against the model.
* **95% bootstrap confidence intervals** (1,000 resamples) on accuracy and macro-F1.
* **Paired bootstrap** of the fine-tuned model against every other system on identical reports (`p_ref_not_better` in [`results/metrics.json`](results/metrics.json)).
* **Schema validity rate** and **latency per report** tracked alongside quality, because a triage model that emits broken JSON or takes 10 s is not deployable.
* **Error analysis** in [`results/error_analysis.md`](results/error_analysis.md): top confusions with example narratives, and where the LLM and TF-IDF disagree.

## Training details

| | |
|---|---|
| Base model | Qwen/Qwen2.5-0.5B-Instruct |
| Method | LoRA r=16, α=32, dropout 0.05 on all attention + MLP projections |
| Trainable params | 8.8M (1.75%) |
| Loss | cross-entropy on the assistant JSON tokens only (prompt masked) |
| Schedule | 1 epoch, AdamW lr 2e-4, cosine, 5% warmup, batch 8, length-bucketed |
| Hardware | 4-core Xeon CPU, bf16 autocast (no GPU), 2 h 3 min |
| Tracking | JSONL logs in `runs/`; `--wandb` flag streams to Weights & Biases |

Training curve: [`results/train_log.jsonl`](results/train_log.jsonl).

## Reproduce

```bash
pip install -r requirements.txt
python src/prepare_data.py                      # downloads NTD data, builds splits
python src/baseline_classic.py                  # majority + TF-IDF/LogReg
python src/eval_llm.py --model Qwen/Qwen2.5-0.5B-Instruct --name qwen2.5-0.5b_zeroshot --bf16
python src/train_lora.py --out runs/qwen2.5-0.5b-lora
python src/eval_llm.py --model Qwen/Qwen2.5-0.5B-Instruct --adapter runs/qwen2.5-0.5b-lora --name qwen2.5-0.5b_lora --bf16
python src/metrics.py && python src/error_analysis.py
```

Or open [`notebooks/transit_triage_colab.ipynb`](notebooks/transit_triage_colab.ipynb) on a free Colab GPU. The trained adapter is in [`adapter/`](adapter/) (34 MB).

## Caveats and honest limitations

* **Frontier reference is a preview.** No API key was available in my build environment, so the Claude row was produced by Claude Sonnet reading the same blind inputs and instructions through an agent harness, not a clean API call with fixed decoding. `src/eval_llm.py --provider anthropic` runs the proper version.
* **Label noise.** NTD labels are entered by agency staff; some narratives genuinely support two classes (e.g. a robbery that becomes an assault). Some "errors" are defensible answers.
* **Injury/fatality are partly not in the text.** Some narratives are written before injury counts are known, which caps achievable F1 on those fields.
* **Single seed.** CIs capture test-set sampling variance, not training variance.

## What I'd do next

1. Cascade: route to the LLM only when TF-IDF confidence is low, which keeps most of the accuracy at a fraction of the compute.
2. DPO / preference tuning on the confusable pairs (assault on worker vs. public, rail vs. non-rail collision).
3. Add a routing field (police / EMS / maintenance / safety dept) and severity level, labeled with a frontier model and spot-checked by hand.
4. Serve the adapter behind a small FastAPI endpoint with a latency budget and drift monitoring on monthly NTD releases.

---
Built by **Aliasgar Ahmedali** · ex-MBTA Bus Operations analyst · [LinkedIn](https://www.linkedin.com/in/ali5786) · MIT License · Data: US DOT / FTA (public domain)
