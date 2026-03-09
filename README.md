# LLM Inference and Serving with HuggingFace and vLLM

This repository accompanies the lecture:

**LLM Inference and Serving with HuggingFace and vLLM**

The goal of this material is to explain how modern LLM inference works, both conceptually and in practice, focusing on:

* Autoregressive decoding
* KV caching
* Memory management during inference
* Continuous batching
* PagedAttention
* Efficient serving with vLLM

The repository contains:

- **Lecture slides** explaining the concepts behind modern LLM inference
- **Hands-on notebooks** demonstrating inference and serving using **HuggingFace** and **vLLM**

The notebooks provide practical examples of LLM inference mechanisms and modern serving systems.

---

# Repository Structure

```

.
├── LLM_Inference.pdf
├── README.md
└── notebooks
    ├── 1.Tokenizer and BasicGeneration.ipynb
    ├── 2.Batching with HuggingFace.ipynb
    ├── 3.Dynamic Batching with HuggingFace.ipynb
    ├── 4.Batching with vLLM.ipynb
    ├── 5.vLLM OpenAI serving.ipynb
    └── utils.py

```

---

# Installation

It is recommended to use a **Python virtual environment**.

```bash
python -m venv llm-inference-env
source llm-inference-env/bin/activate
````

Install the required dependencies:

```bash
pip install trl[vllm] openai matplotlib jupyter tqdm datasets
```

The `trl[vllm]` package installs most core dependencies used in the notebooks, including:

* `torch`
* `transformers`
* `vllm`
* `fastapi`
* `numpy`

Additional libraries used:

* `matplotlib`
* `datasets`
* `tqdm`
* `openai`
* `jupyter`

---

# Hardware Requirements

* A **GPU is strongly recommended** for running the HuggingFace inference examples.
* **vLLM requires a GPU** and will not run on CPU-only systems.

# Notes
* The notebooks use HuggingFace models and the **vLLM runtime** for efficient inference and serving.
* Some experiments use **math reasoning prompts** for evaluating model outputs.