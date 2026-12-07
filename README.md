# MiniLLM - Offline AI Assistant (Ollama + RAG + Voice)

MiniLLM is a fully offline AI assistant. Chat with a local Large Language Model via
**Ollama**, ask questions about your own PDFs, text and Markdown files (answers are
grounded in your documents and cite file and page), and talk to it with your voice.

## 🌟 Features

- **Offline by default**: chat, document indexing, speech recognition and speech synthesis all run locally. No API keys.
- **Document Q&A (RAG)**: PDF, TXT and Markdown files, or whole folders (recursive), are chunked,
  embedded with SentenceTransformers and searched with ChromaDB. Answers cite their sources
  (`report.pdf (pp. 4, 16)`).
- **Fast**: the model is loaded onto the GPU (if any) at startup, so answers start in well under a second
  on a laptop GPU; follow-up questions about documents ("summarize that") retrieve the right passages.
- **Conversation memory** and **saved chats**: follow-up questions work; chats are kept in
  `~/.minillm` and can be reopened, renamed, deleted or exported to Markdown (desktop and web share them).
- **Streaming answers rendered as Markdown**: headings, lists, tables, code blocks, links.
- **Stop, regenerate, copy, read aloud** on every answer.
- **Voice chat**
  - Push-to-talk (**F2** or 🎤): recording starts when you speak and stops when you pause, with a live level meter.
  - Natural **Piper** neural voices (11 voices, several languages), downloaded in-app; system voice as fallback.
  - Replies are **spoken while they stream**, sentence by sentence — no waiting for the full answer.
  - **Hands-free mode**: after each spoken reply MiniLLM listens again, for a real back-and-forth conversation.
  - Speech recognition with **Whisper** (faster-whisper), fully offline. No PortAudio/PyAudio needed on Linux.
- **Looks like your desktop**: follows the operating system's theme. On GNOME/Ubuntu it reads the
  installed GTK theme (e.g. Yaru, Adwaita), accent colour, **icon theme** (symbolic icons, tinted like
  GTK does), **corner radii**, fonts and text size, and updates live
  when you change them in Settings. Dark and light themes are also built in (**Ctrl+T** cycles system → dark → light).
- **Three interfaces**: desktop app (Tkinter), web app (Gradio, with mic and spoken replies; also themed
  after the desktop), terminal chat.

## 🚀 Quick Start

### 1. Prerequisites
- **Python 3.10+** (desktop app also needs Tk: `sudo apt-get install python3-tk` on Debian/Ubuntu)
- **Ollama**: [install it](https://ollama.com/) (Linux: `curl -fsSL https://ollama.com/install.sh | sh`).
  MiniLLM starts the Ollama server itself and offers to download the model (`llama3.2`, ~2 GB) on first run.

### 2. Run (easiest)
```bash
./run_minillm.sh          # desktop app
./run_minillm.sh web      # web app at http://127.0.0.1:7860
./run_minillm.sh cli      # terminal chat
./run_minillm.sh voice    # install voice support + download the default voice
./run_minillm.sh shortcut # add MiniLLM to your applications menu (Linux)
./run_minillm.sh test     # run the tests
```
On first run (do it once from a terminal) the script creates `.venv/`, installs CPU-only PyTorch
and `requirements.txt`, starts `ollama serve` if needed and pulls the model if it's missing.

### 3. Or install manually
```bash
python3 -m venv .venv && source .venv/bin/activate
# CPU-only machines: the CPU build of PyTorch is much smaller
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -r requirements-voice.txt     # optional: voice

python chatgpt_ui.py                      # desktop
python web_app.py [--port 7860]           # web
python universal_chatbot.py --doc data/   # terminal, with a folder preloaded
```

> One-time downloads (then everything works without internet — once cached, MiniLLM loads these
> models without contacting the network at all): the embedding model
> (`all-MiniLM-L6-v2`, ~90 MB) when you first index a document, the Whisper model
> (`base.en`, ~140 MB) when you first talk, and a Piper voice (~60 MB).

## 🎙️ Voice

| | Linux | Windows / macOS |
|---|---|---|
| Microphone | `arecord` (alsa-utils) or `pw-record` — no compiled libraries | `sounddevice` |
| Playback | `pw-play` / `paplay` / `aplay` | `sounddevice` / `winsound` / `afplay` |
| Recognition | faster-whisper (offline) | faster-whisper (offline) |
| Voice | Piper neural, or system voice (espeak-ng) | Piper neural, or system voice |

In the desktop app:
- **F2** or 🎤 — start talking; pause (or click ✓ Done) to send. **Esc** cancels / stops speech.
- **🔊 Read replies** — read every answer aloud. **🔁 Hands-free** — keep the conversation going by voice.
- **⚙ Settings** — choose and download voices, speed, volume, microphone, recognition model and language; **▶ Test voice**.
  Also: theme (System / Dark / Light), creativity, document chunks and conversation memory.
- If the microphone input is overloaded or muted, the voice bar says so straight away (see Troubleshooting).

In the web app, record with the 🎤 box (stopping the recording sends it) and tick **Read replies aloud**.

## ⌨️ Desktop shortcuts

| Key | Action | Key | Action |
|---|---|---|---|
| Enter | send | Shift+Enter | new line |
| F2 | talk | Esc | stop generating / speaking / listening |
| Ctrl+N | new chat | Ctrl+R | regenerate last answer |
| Ctrl+O | open file | Ctrl+Shift+O | open folder |
| Ctrl+E | export chat | Ctrl+T | theme: system → dark → light |
| Ctrl+, | settings | Ctrl+L | focus the input |

Right-click a chat in the sidebar to rename, export or delete it; right-click (or double-click) your own message to copy or edit & resend it.

## 🖥️ Interfaces at a glance

| Action | Desktop | Web | Terminal |
|---|---|---|---|
| Load a file / folder | 📄 Open file… / 📁 Open folder… | Upload, or type a path | `/load <path>` |
| Chat about documents | 📄 Documents (auto after loading) | Document chat | `/mode doc` |
| Normal chat | 💬 Chat | General chat | `/mode general` |
| New conversation | ＋ New chat | ＋ New chat | `/clear` |
| Switch model | Model dropdown (or *Other model…* to type any name; missing models are offered for download) | Model dropdown + Download | `--model mistral` |

## 🛠️ Configuration

Preferences changed in the app are saved to `~/.minillm/settings.json` (set `MINILLM_HOME` to move it).
Defaults can also be set in a `.env` file (copy `.env.example`):

| Variable | Default | Meaning |
|---|---|---|
| `OLLAMA_MODEL` | `llama3.2` | Ollama model to chat with |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server |
| `TEMPERATURE` | `0.3` | Creativity of answers |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | SentenceTransformers model for retrieval |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `200` | Document chunking (characters) |
| `TOP_K` | `5` | Chunks retrieved per question |
| `HISTORY_MESSAGES` | `10` | Previous messages sent as memory |
| `NUM_CTX` | `8192` | Model context window (tokens) |
| `STT_ENGINE` | auto | `whisper`, `sphinx` or `google` (online, needs `ALLOW_ONLINE_STT=true`) |
| `MINILLM_HOME` | `~/.minillm` | Settings, saved chats and downloaded voices |

## 📂 Project Structure

```
universal_chatbot.py   Core: Ollama chat (streaming, memory, stop), document loading, ChromaDB retrieval, terminal chat
chatgpt_ui.py          Desktop app (Tkinter): chats sidebar, Markdown answers, voice bar, settings dialog
markdown_render.py     Markdown parser + self-sizing Tk text widget
voice_chat.py          Mic capture + voice activity detection, Whisper STT, Piper/system TTS, streaming speech
app_state.py           Saved settings and conversations (~/.minillm)
system_theme.py        Reads the desktop theme (GTK colours, accent, radii, icon theme, fonts, text scale) and watches for changes
ui_kit.py              Desktop icon-theme loader (SVG → cached PNG) and anti-aliased rounded buttons/cards for Tk
web_app.py             Web app (Gradio 5/6) with voice
run_minillm.sh         Launcher (venv, CPU PyTorch, Ollama start + model pull, voice setup, menu shortcut)
assets/                App icon
tests/                 Pytest suite (fake models and audio; no Ollama or microphone needed)
data/                  Sample document (a cryptography textbook chapter)
```

## 🧪 Tests
```bash
pip install -r requirements-dev.txt
pytest -q
```

## ❓ Troubleshooting

- **"Ollama is not installed"**: install it from https://ollama.com (no admin rights? unpack the
  Linux release into `~/.local/ollama` and link `~/.local/bin/ollama` — MiniLLM finds it there).
- **"Cannot reach Ollama"**: MiniLLM tries `ollama serve` itself; if that fails, run it manually and check its output.
- **"Model 'x' is not installed"**: accept the download prompt, `ollama pull x`, or pick an installed model.
- **Slow answers**: try a smaller model (`ollama pull llama3.2:1b`, then pick it in the dropdown).
- **"No text could be extracted"**: the PDF is probably scanned images; run OCR on it first.
- **🎤 is greyed out**: hover it to see what's missing; usually `./run_minillm.sh voice`
  (and on Linux `sudo apt-get install alsa-utils`).
- **"No speech detected"**: check the microphone in ⚙ Settings; speak within 8 seconds of pressing F2.
- **"Your microphone is overloaded"**: the input gain is so high that the mic records full-scale
  noise even in silence (common on laptops at 100 % input volume, where the hardware mic boost
  is maxed out). Lower the input volume to about 40–60 % in Settings → Sound → Input, or run
  `wpctl set-volume @DEFAULT_AUDIO_SOURCE@ 0.45`. If the level meter then barely moves when you talk, raise it a little.
- **"The microphone sends no sound"**: the input is muted or the wrong device is selected
  (Settings → Sound → Input, and the microphone choice in MiniLLM's ⚙ Settings).
- **Robotic voice**: choose *Piper neural voice* in Settings and download a voice.
- **Icons look wrong after changing the icon theme**: delete `~/.cache/minillm/icons` (rendered
  icons are cached there) and restart. Without an icon theme (Windows/macOS) text symbols are used.
- Logs are written to `universal_chatbot.log` next to the app.

## 📝 License
MIT License. Free to use and modify.
