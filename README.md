# 🛠️ UnlearnForge: Unlearning Toolkit for LLMs


## 📖 Overview

UnlearnForge is designed to be easily extendable to support unlearning research for LLMs. Based on previous research progress and open-source code in community, this toolkit is available for different variants of unlearning methods, datasets, evaluation metrics and LLM architectures. 

Specifically, users can utilize different external tools to track unlearning process and compare different methods. We also provide a framework for using current unlearning methods for downstream tasks, which enables future explorations for unlearning application. 


## ✅ Available Components


| **Component**          | **Available Options** |
|------------------------|----------------------|
| **Benchmarks & Datasets**        | TOFU, MUSE, WMDP, RETURN |
| **Unlearning Methods** | GradAscent, GradDiff, NPO, SimNPO, DPO, RGD, RMU, UNDIAL, AltPO, PDU, ICUL |
| **Evaluation Metrics** | Verbatim Probability, Verbatim ROUGE, Knowledge QA-ROUGE, Model Utility, Forget Quality, TruthRatio, Extraction Strength, Exact Memorization, 6 MIA attacks, [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) |
| **Model Families**    | LLaMA-3.2, LLaMA-3.1, LLaMA-2; Phi-3.5, Phi-1.5; Gemma; Zephyr |
| **Unlearning Applications**    | Safety: SafeUnlearning; Fairness: PCGU |


## ⚡ Quickstart

```bash
# Environment setup
conda create -n unlearning python=3.11
conda activate unlearning
pip install -r requirements.txt
pip install .[lm_eval]
pip install --no-build-isolation flash-attn==2.6.3
source scripts/tofu_unlearn.sh
```



## 🤝 Acknowledgements

- This repo is inspired from [Open-Unlearning](https://github.com/locuslab/open-unlearning). We thank the contributers for their pioneer work.



## 📜 License
This project is licensed under the MIT License. 

