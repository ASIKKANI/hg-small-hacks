# 🗺️ AI & LLM Developer Learning Roadmap

This document outlines the structured learning pathway, the best video courses/resources, and the career roles you will be qualified for upon completion.

---

## 📅 The 4-Phase Learning Pathway

```mermaid
graph LR
    P1[Phase 1: Foundations] --> P2[Phase 2: Applications]
    P2 --> P3[Phase 3: Fine-Tuning]
    P3 --> P4[Phase 4: Full-Stack AI]
```

### 🧠 Phase 1: Under the Hood Foundations
Learn how neural networks and transformers calculate text representations and generate tokens from scratch.

* **Primary Course**: 🎥 **[Neural Networks: Zero to Hero by Andrej Karpathy](https://karpathy.ai/zero-to-hero.html)**
* **Key Takeaways**:
  * Write a basic GPT model from scratch using PyTorch.
  * Understand tokenization algorithms (Byte-Pair Encoding).
  * Learn how backpropagation and attention mechanisms function under the hood.

---

### 🛠️ Phase 2: Practical NLP & Application Building
Learn how to program with modern open-source models, interact with APIs, and build smart agents.

* **Primary Courses**:
  * 🌐 **[Hugging Face NLP Course](https://huggingface.co/learn/nlp-course)** (Interactive guides & code)
  * 🎥 **[A Hacker's Guide to Language Models by Jeremy Howard](https://www.youtube.com/watch?v=jkrNMKz9pWU)** (90-min masterclass)
  * 💻 **[A Hacker's Guide companion GitHub Repository](https://github.com/fastai/lm-hackers)** (Jupyter notebooks)
* **Key Takeaways**:
  * Master Hugging Face `transformers` and `datasets` APIs.
  * Learn prompting techniques, structured JSON schema generation, and tool/function calling.
  * Learn the concepts of RAG (Retrieval-Augmented Generation).

---

### 🧬 Phase 3: Fine-Tuning & GPU Cloud Training (SFT & PEFT)
Learn how to adapt models to specific domains or personalities (like radio hosts) and run serverless GPU pipelines.

* **Primary Course**: 🎓 **[Generative AI with Large Language Models by DeepLearning.AI](https://www.coursera.org/learn/generative-ai-with-llms)** (Partnered with AWS)
* **Key Resources**:
  * 📰 **[Philipp Schmid's AI Blog](https://www.philschmid.de/)** (Practical guides on QLoRA)
  * ☁️ **[Modal Serverless Examples](https://modal.com/docs/examples)** (Spinning up on-demand cloud GPUs)
* **Key Takeaways**:
  * Understand QLoRA (Quantized Low-Rank Adaptation) and parameter-efficient fine-tuning (PEFT).
  * Use TRL (`SFTTrainer`) to run fine-tuning jobs.
  * Leverage serverless providers (Modal, RunPod) to rent on-demand GPUs for cost-effective training.

---

### 🎨 Phase 4: Full-Stack AI Integration & UI
Bridge python machine learning backends with beautiful interactive frontends.

* **Primary Resources**:
  * 🖥️ **[Gradio Quickstart Guide](https://www.gradio.app/guides/quickstart)** (Fast Python UI demos)
  * 🎨 **[Three.js Journey by Bruno Simon](https://threejs-journey.com/)** (The industry standard for 3D web graphics)
* **Key Takeaways**:
  * Build stateful chatbot UIs in Gradio or Streamlit.
  * Bridge Python state and WebGL/JS interactions (like triggering Three.js renders from LLM outputs).
  * Serve models locally or deploy to Hugging Face Spaces.

---

## 💼 Targeted Professional Roles

| Role | Core Focus | Salary Range (Est.) |
| :--- | :--- | :--- |
| **AI Application Engineer** | Building products, APIs, RAG systems, and user interfaces on top of LLMs. | $130K - $180K |
| **Machine Learning Engineer (MLE)** | Curating training datasets, running fine-tuning (QLoRA) pipelines, and optimizing weights. | $150K - $220K |
| **AI Solutions Architect** | Designing large-scale AI integrations, database pipelines, and proof-of-concept demos. | $140K - $190K |

---

## 🐙 Useful GitHub & Developer Profile Resources

* 🛠️ **[Official GitHub Achievements documentation](https://docs.github.com/en/github/setting-up-and-managing-your-github-profile/customizing-your-profile/personalizing-your-profile#about-achievements)**
* 🏆 **[GitHub Achievements Repository](https://github.com/drknzz/GitHub-Achievements)** (A comprehensive guide to all badges)

