# Results

- **Headline:** the fine-tuned small model gets **88.5%** (macro-F1) on 2026 transit safety incidents it never saw, up from **15%** before fine-tuning.
- **What it means:** a free, 0.5-billion-parameter model running on a laptop CPU can read an incident write-up and fill in the category, injury and fatality fields about as well as a frontier model, in about 0.4 seconds per report.
- **Compared with:** a standard keyword model (TF-IDF) got the whole record right 80.9% of the time; the fine-tuned model 87.2% (a real difference, p < 0.001). A frontier-model reference got 85.5%.
- **Caveat:** on the category field alone, the gain over the keyword model is borderline (p = 0.053), and the README says so.

Full write-up: [README](../README.md#results-in-plain-english). The files in this folder are the raw outputs behind these numbers.
