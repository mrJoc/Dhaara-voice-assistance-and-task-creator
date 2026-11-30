# Dhaara (धारा) — Voice Assistance & Task Creator

**Dhaara** ek Alexa-style, hands-free **Hindi Female AI Voice Assistant & Task Automation Companion** hai jo standalone **Robotic Sci-Fi Windows Desktop HUD** ke roop me chalti hai — bina kisi browser window ke.

---

## 1. Key Capabilities & Features

1. **Hands-Free Wake Word (`"Dhaara"` / `"धारा"`):**
   - `sounddevice` + `numpy` se continuous **Auto-VAD (Voice Activity Detection)** mic streaming.
   - Room noise auto-calibration, echo shield, aur 25-second anti-repeat shield.
   - `F4` hotkey se mic ko Pause / Resume kar sakte hain.

2. **Robotic Sci-Fi Native Desktop HUD (`engine/dhaara_hud.py`):**
   - Pure `tkinter` Canvas par standalone `.exe`-style desktop window (`#030712` cyber theme).
   - 3 rotating segmented reticle rings, 48 radial frequency bars, aur central voice visor waveform (`standby`, `listening`, `thinking`, `speaking`).
   - Right-side **Commands & Live Telemetry Log** drawer by default hidden rehta hai (`☰ COMMANDS & LOGS` button se toggle hota hai).

3. **Local Neural Network & Semantic Memory (`engine/dhaara_neural.py`):**
   - **Speaker Voiceprint Recognition:** Aapki aawaz se `32-dim` log-spectral + ZCR embedding nikal kar `engine/dhaara_memory/voiceprint.npz` me online-learn karti hai aur unknown/noise inputs filter karti hai.
   - **Semantic Memory & Fast Recall (`< 1ms`):** `128-dim` character-trigram vector memory (`neural_memory.json`) me pasandida commands aur preferences yaad rakhti hai.

4. **Realistic Pure Hindi Female Voice (`engine/voice_agent_live.py` + `engine/voice_gen.py`):**
   - **Priority 1:** Google AI Studio Gemini TTS (`Aoede` → `Kore`, optional separate `GEMINI_TTS_API_KEY`).
   - **Quota (`429`) Fallback:** `Edge-TTS (hi-IN-SwaraNeural)` + `master_rj_asmr_audio` warm broadcast mastering (`voice_speed=0.90`).

5. **Direct Alexa-Style Background Music Player (Zero Browser):**
   - `yt-dlp -g` + `ffmpeg` (`CREATE_NO_WINDOW`) se audio direct `sounddevice` par stream hota hai.
   - Era/Mood/Artist filters (*"90s ke Bollywood romantic gaane chalao"*), queue (`next`), `pause`, `resume`, `stop`, `awaz 50%` volume control, aur Dhaara ke bolte waqt **automatic music ducking (18%)**.

6. **Live Data Tools & Task Automation:**
   - **MCX Gold & Silver:** Indian INR rate (per 10g Gold / per 1kg Silver) + Today's High/Low & Up/Down %.
   - **Share Market:** Live NSE/BSE stocks & indices (`^NSEI`, `^BSESN`, `.NS`).
   - **Weather, India News & Trends:** `wttr.in`, Google News India Hindi RSS, aur Google Trends India RSS / Gemini Search.
   - **YouTube Task Creator (`auto_publisher.py`):** Confirmation ke baad Shorts/Long video batch start karti hai aur **upload complete hone par khud bolkar notify** karti hai.
   - **Safety Lock & Extensions:** Core project code edit blocked hai; naye live extensions `engine/dynamic_tools.json` me safe tarike se add hote hain.

---

## 2. Tech Stack & Modules Used

| Component | File / Library | Role |
| :--- | :--- | :--- |
| Live Voice Brain & Tools | `engine/voice_agent_live.py` | Auto-VAD loop, Gemini Flash brain, live tools, music player, safety gate |
| Robotic Desktop UI | `engine/dhaara_hud.py` | Native Windows `tkinter` HUD canvas + collapsible drawer |
| Local Neural Network | `engine/dhaara_neural.py` | NumPy speaker voiceprint + semantic vector memory |
| TTS & Warm Mastering | `engine/voice_gen.py`, `engine/audio_mastering.py` | Gemini TTS (`Aoede`/`Kore`), Edge-TTS (`hi-IN-SwaraNeural`), FFmpeg mastering |
| Launcher | `start_voice_agent.bat` | Zero-console `pythonw` desktop launch |
| Dependencies | `google-genai`, `requests`, `numpy`, `sounddevice`, `edge-tts`, `yt-dlp`, `imageio-ffmpeg`, `keyboard`, `python-dotenv` | Audio I/O, AI, streaming & hotkeys |

---

## 3. Step-by-Step Setup & Run Guide

### Step 1: Clone Repository
```bash
git clone https://github.com/mrJoc/Dhaara-voice-assistance-and-task-creator.git
cd Dhaara-voice-assistance-and-task-creator
```

### Step 2: Install Python Dependencies
```bash
pip install numpy requests sounddevice edge-tts yt-dlp imageio-ffmpeg keyboard python-dotenv
```

### Step 3: Configure `.env`
Project root me `.env` file banayein:
```env
GEMINI_API_KEY=your_google_ai_studio_key
GEMINI_TTS_API_KEY=optional_separate_tts_key
JARVIS_OWNER_NAME=Pawan Joshi
```

### Step 4: Launch Dhaara Desktop App
- Double-click **`start_voice_agent.bat`** (ya Desktop shortcut `Dhaara Voice Agent.lnk`)
- Ya terminal se test karein:
```bash
python -u engine/voice_agent_live.py
```

### Step 5: Basic Voice Commands
- *"Dhaara, aaj bahar ka mausam kaisa hai?"*
- *"Dhaara, gold aur silver ka MCX bhav batao"*
- *"Dhaara, 90s ke Bollywood romantic gaane chalao"* → *"Dhaara, gaana pause karo"* / *"next song"* / *"awaz 50 par kar do"*
- *"Dhaara, 1 shorts video banao"* → *"Haan, kar do"* (upload complete hone par khud batayegi)
