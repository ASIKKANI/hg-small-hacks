# Hugging Face Build Small Hackathon (June 2026)
## Info & Brainstorming for Track 2: Radio Liminal (Music, Nostalgia, Backrooms)

---

## 📅 Timeline & constraints
* **Deadline:** **June 15, 2026** (Only ~2 days remaining!)
* **Track:** **Track 2 (Thousand Token Wood)** — Whimsical, creative, and AI-native applications.
* **Constraint:** Model must be under 32B parameters. (We will use MiniCPM-2B, which runs extremely fast).
* **Platform:** Fine-tuned on **Modal** (serverless GPU), deployed as a **Gradio Space** on Hugging Face.

---

## 📻 The Concept: "Radio Liminal: Broadcast from the Yellow Corridor"
A late-night pirate radio station broadcasting from deep inside the Backrooms. The DJ is an AI entity named **DJ Nostalgia** (powered by our fine-tuned MiniCPM).

### 🌌 The Vibe & Aesthetics
* **Visuals (Gradio UI):** Retro VHS/crt screen, vintage radio dial, glowing orange/amber lights, glassmorphism, and a cassette player graphic.
* **Audio:** An interactive audio player playing slowed-down, distorted, or reverbed lo-fi tracks, mixed with the faint hum of fluorescent lights.
* **DJ Personality:** A late-night, soothing, but deeply eerie radio host who speaks in poetic fragments of distant memories, music trivia, and tips for surviving the Backrooms.

### 🎮 How it works (Gameplay)
1. **The Broadcast:** The player tunes in and hears a nostalgic, reverbed track playing in the background (we can include 3-4 CC/public domain vaporwave or ambient tracks).
2. **The Call-In (Chat):** The player "calls in" to the station by typing in the chat.
3. **The DJ's Response (MiniCPM):** DJ Nostalgia answers the call. The response is highly atmospheric:
   * *"This is Radio Liminal, caller. You're speaking to DJ Nostalgia. Up next is a track that sounds like a mall parking lot at 9:00 PM in 1996. Tell me, what does it feel like where you are standing right now?"*
4. **The Interaction:** The player can ask for directions to escape, request a mood (which switches the music track), or share a memory to hear the DJ weave it into the broadcast lore.

---

## 🛠️ Step-by-Step Execution Plan

```mermaid
graph TD
    A[1. Write Dataset] --> B[2. Fine-tune MiniCPM on Modal]
    B --> C[3. Create Gradio App with Audio]
    C --> D[4. Deploy Space to Hugging Face]
```

### 1. Dataset Preparation (`dataset.json`)
We will curate 100-200 prompt-response pairs for the DJ's persona.
* **Prompts:** General questions, survival questions, music requests, memories.
* **Responses:** Poetic, nostalgic, and liminal monologues.

### 2. Fine-Tuning on Modal (`train_modal.py`)
We will write a script to run on Modal to perform QLoRA on `openbmb/MiniCPM-2B-sft-bf16`.
* Modal allows us to write a serverless training task in 50 lines of Python, spawn an A10G GPU, train the model in ~5-10 minutes, and push the weights straight to Hugging Face!

### 3. App Development (`app.py`)
* Build a beautiful Gradio app that loads our fine-tuned model.
* Integrate background audio tracks (vaporwave/liminal ambient).
* Style it with custom CSS to look like a retro radio dashboard.
