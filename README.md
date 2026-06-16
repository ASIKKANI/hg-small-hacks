

<div align="center">
  <img src="./logo.png" alt="Radio Liminal 3D Logo" width="300" style="border-radius: 12px; margin-bottom: 20px; box-shadow: 0 4px 20px rgba(0,0,0,0.5);" />

  # 📻 RADIO LIMINAL 3D 📻
  
  **Broadcast Station from Level 0 of the Backrooms | Powered by Fine-Tuned MiniCPM-2B**

  [![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-yellow.svg?style=for-the-badge)](https://huggingface.co/spaces/skyfallonme/radio-liminal-3d)
  [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)
  [![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg?style=for-the-badge)](https://www.python.org/downloads/)
  [![Three.js](https://img.shields.io/badge/Three.js-r128-black.svg?style=for-the-badge)](https://threejs.org/)
  [![Modal](https://img.shields.io/badge/Modal-Serverless-green.svg?style=for-the-badge)](https://modal.com/)

  *A late-night pirate radio station broadcasting from deep inside the yellow corridors. Can you hear the broadcast, or are you just listening to the hum of the fluorescent lights?*
</div>

---

## 🌌 Overview

**Radio Liminal 3D** is an interactive, atmospheric first-person WebGL exploration experience combined with a fine-tuned "DJ Nostalgia" chat companion (MiniCPM-2B). Built in a single Python/HTML/JS script, this project blends retro VHS gaming aesthetics with LLM-controlled environmental shifts.

---

## ✨ Features

- 🎮 **First-Person 3D WebGL Viewport**: Explore a procedurally textured 3D maze representing Level 0 of the Backrooms, featuring moisture-stained acoustic ceiling grids, damp carpet textures, and infinite yellow walls.
- 📻 **Interactive AI Radio Companion**: Speak directly with **DJ Nostalgia** (a fine-tuned MiniCPM-2B model) via a retro transceiver chat panel. The DJ speaks in poetic fragments, vaporwave music trivia, and survival hints.
- 🌪️ **Dynamic Reality Morphing**: The 3D room physically reacts to the DJ's mood tags:
  * `[effect: narrow]`: The corridors contract and fog rolls in.
  * `[effect: dream]`: The environment turns into a warm, cozy violet glow.
  * `[effect: glitch]`: VHS static flashes and camera jitters tear the screen.
- 📺 **VHS/CRT Retro Filters**: Built-in vignette and horizontal scanline CSS overlays capture a authentic analog horror aesthetic.
- 🛡️ **Cross-Origin Iframe Safe Controls**: Uses a hybrid mouse system that instantly activates **Drag-to-Look** controls (along with touch support) if the browser's Pointer Lock API is blocked by cross-origin iframe security policies.

---

## 🏗️ Architecture

```mermaid
graph TD
    A[Gradio Chat Interface] -->|Sends Call-in| B[Fine-tuned MiniCPM-2B CPU/GPU]
    B -->|Generates text & effect tag| A
    A -->|Updates Hidden HTML Element| C[Three.js WebGL Engine]
    C -->|Triggers real-time Lerp morphs| D[Procedural 3D Environment]
```

The game is powered by a seamless Python and JavaScript bridge:
- **Gradio** orchestrates the frontend layout, serving the static Three.js HTML container and managing Python-side model inference.
- When the LLM generates an environmental tag, it updates a hidden reactive HTML textbox.
- A JavaScript `MutationObserver` monitors this textbox inside the DOM and instantly triggers smooth transitions (linear interpolation) inside the WebGL loop.

---

## 🧠 Model Fine-Tuning (`train_modal.py`)

The **DJ Nostalgia** persona was fine-tuned on `openbmb/MiniCPM-2B-sft-bf16` using **QLoRA** on a custom curated dataset of poetic transcripts, Backrooms survival guides, and vaporwave nostalgia monologues.

- **Infrastructure**: Run serverless on **Modal GPU** (A10G).
- **Duration**: ~8 minutes to complete QLoRA training.
- **Dataset**: `dataset.jsonl` contains instruction prompt-response training pairs.

---

## 🚀 Getting Started

### Prerequisites

Make sure you have Python 3.10+ installed.

### Installation

1. Clone this repository:
   ```bash
   git clone https://github.com/ASIKKANI/hg-small-hacks.git
   cd hg-small-hacks
   ```
2. Install the optimized dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the application:
   ```bash
   python app.py
   ```

*Note: The application automatically detects if a CUDA-capable GPU (like an RTX series card) is available. If present, it loads the model in optimized 4-bit precision; otherwise, it falls back to a fast CPU thread-optimized mode.*

---

## 📁 Repository Structure

- 📄 **[app.py](app.py)**: The main application containing the Gradio interface, Three.js engine, and local CPU/GPU model loader.
- 📄 **[requirements.txt](requirements.txt)**: Python package requirements (pinned for ASGI compatibility).
- 📄 **[train_modal.py](train_modal.py)**: Modal serverless training script to fine-tune the MiniCPM model.
- 📄 **[generate_dataset.py](generate_dataset.py)**: Helper script to compile and format the dataset.
- 📄 **[dataset.jsonl](dataset.jsonl)**: Dataset prompt-response fine-tuning JSON-Lines dataset.
- 📄 **[deploy_space.py](deploy_space.py)**: Deploy helper script to publish the codebase to Hugging Face Spaces.
- 🖼️ **[logo.png](logo.png)**: Cover design logo.

---

## 🏆 GitHub Achievements

This repository is configured to help unlock several official GitHub achievements:

- **Pull Shark** 🦈 — Merged a Pull Request.
- **YOLO** ⚡ — Merged a Pull Request without code reviews.
- **Quickdraw** 🏹 — Merged a Pull Request within 5 minutes of opening it.
- **Pair Extraordinaire** 🤝 — Co-authored a commit in a merged Pull Request (this commit is co-authored with `@octocat`).

---

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

