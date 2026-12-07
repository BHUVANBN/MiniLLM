# MiniLLM - Offline AI Assistant (Ollama + RAG + Voice)

MiniLLM is a fully offline AI assistant. Chat with a local Large Language Model via
**Ollama**, ask questions about your own PDFs, text and Markdown files (answers are
grounded in your documents and cite file and page), and talk to it with your voice.

## Demo

![MiniLLM demo: chat, document Q&A with page citations, voice chat, hands-free mode, themes and settings](docs/demo.gif)

*The web app (`./run_minillm.sh web`) running `llama3.2` locally: a chat with a streamed code
answer, loading a PDF and asking about it (answers cite their pages), a follow-up question,
asking by voice with spoken replies, a hands-free conversation, saved chats, light/dark themes
and settings. The preview above is silent and runs at 2× speed.
**[▶ Download the narrated video with sound (MP4, 2:51, 5.8 MB)](https://github.com/BHUVANBN/MiniLLM/raw/main/docs/demo.mp4)**.*

## Features

- **Offline by default**: chat, document indexing, speech recognition and speech synthesis all run locally. No API keys.
- **Document Q&A (RAG)**: PDF, TXT and Markdown files, or whole folders (recursive), are chunked,
  embedded with SentenceTransformers and searched with ChromaDB. Answers cite their sources
  (`report.pdf (pp. 4, 16)`).
- **Low latency**: the model is loaded into memory (GPU when available) at startup; on a laptop GPU,
  answers begin in under one second. Follow-up questions about documents ("summarize that") are
  resolved against the previous question for retrieval.
- **Conversation memory and saved chats**: chats are stored in `~/.minillm` and can be reopened,
  renamed, deleted or exported to Markdown. The desktop and web interfaces share them.
- **Streaming answers rendered as Markdown**: headings, lists, tables, code blocks, links.
- **Answer actions**: stop, regenerate, copy and read aloud.
- **Voice chat**
  - Push-to-talk (**F2** or the microphone button): recording starts when you speak and stops when you pause, with a live level meter.
  - Natural **Piper** neural voices (11 voices, several languages), downloaded in-app; system voice as fallback.
  - Replies are spoken sentence by sentence while they are generated.
  - **Hands-free mode**: after each spoken reply, MiniLLM listens again for the next question
    (also after typed questions when replies are read aloud).
  - Speech recognition with **Whisper** (faster-whisper), fully offline. No PortAudio/PyAudio needed on Linux.
- **System theme integration**: the desktop and web apps follow the operating system's appearance.
  On GNOME/Ubuntu they read the installed GTK theme (e.g. Yaru, Adwaita): colours, accent colour,
  corner radii, icon theme, fonts and text scaling, and apply changes while running. Built-in
  dark and light themes are also available (**Ctrl+T** in the desktop app, the theme button in the
  web app).
- **Three interfaces**: desktop app (Tkinter), web app (Gradio) with the same layout, theme, icons
  and voice features as the desktop app, and a terminal chat.

## Quick Start

### 1. Prerequisites
- **Python 3.10+** (desktop app also needs Tk: `sudo apt-get install python3-tk` on Debian/Ubuntu)
- **Ollama**: [install it](https://ollama.com/) (Linux: `curl -fsSL https://ollama.com/install.sh | sh`).
  MiniLLM starts the Ollama server itself and offers to download the model (`llama3.2`, ~2 GB) on first run.

### 2. Run with the launcher (recommended)
```bash
./run_minillm.sh          # desktop app
./run_minillm.sh web      # web app at http://127.0.0.1:7860
./run_minillm.sh cli      # terminal chat
./run_minillm.sh voice    # install voice support + download the default voice
./run_minillm.sh shortcut # add MiniLLM to your applications menu (Linux)
./run_minillm.sh test     # run the tests
```
The first run should be started from a terminal. The script creates `.venv/`, installs CPU-only
PyTorch and `requirements.txt`, starts `ollama serve` if required and downloads the model if it is
not installed.

### 3. Manual installation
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

> **One-time downloads.** The embedding model (`all-MiniLM-L6-v2`, ~90 MB) is downloaded when the
> first document is indexed, the Whisper model (`base.en`, ~140 MB) on first voice input, and a Piper
> voice (~60 MB) on first speech output. Once cached, these models are loaded without any network access.

## Voice

| | Linux | Windows / macOS |
|---|---|---|
| Microphone | `arecord` (alsa-utils) or `pw-record`; no compiled libraries required | `sounddevice` |
| Playback | `pw-play` / `paplay` / `aplay` | `sounddevice` / `winsound` / `afplay` |
| Recognition | faster-whisper (offline) | faster-whisper (offline) |
| Voice | Piper neural, or system voice (espeak-ng) | Piper neural, or system voice |

Desktop app:
- **F2** or the microphone button starts recording; recording ends after a pause or when **Done**
  is clicked. **Esc** cancels recording or stops speech output.
- **Read replies** reads every answer aloud. **Hands-free** listens again after each spoken reply,
  so a conversation can continue without touching the keyboard.
- **Settings** (**Ctrl+,**) provides voice selection and download, speech rate, volume, microphone,
  recognition model and language, a voice test, the theme (System, Dark or Light), and answer
  settings (creativity, document chunks, conversation memory). Sliders accept typed values and
  can be reset to the value they had when the dialog was opened.
- Microphone problems (overloaded or muted input) are reported in the voice bar; see Troubleshooting.

The web app offers the same controls: the microphone button or **F2** records in the browser
(recording ends after a pause or with **Done**), the recording is transcribed offline on the
server, and **Read replies** and **Hands-free** work as in the desktop app. Browsers allow
microphone access only on `http://localhost`/`127.0.0.1` or over HTTPS. Web shortcuts: Enter,
Shift+Enter, F2, Esc, **Alt+N** (new chat) and **Ctrl+,** (settings).

## Desktop Shortcuts

| Key | Action | Key | Action |
|---|---|---|---|
| Enter | send | Shift+Enter | new line |
| F2 | talk | Esc | stop generating / speaking / listening |
| Ctrl+N | new chat | Ctrl+R | regenerate last answer |
| Ctrl+O | open file | Ctrl+Shift+O | open folder |
| Ctrl+E | export chat | Ctrl+T | cycle theme (system, dark, light) |
| Ctrl+, | settings | Ctrl+L | focus the input |

Each saved chat in the sidebar has a three-dot menu (also available by right-click) to rename, export or delete it. In the web app, the three-dot menu offers Rename and Delete. Right-click (or double-click) one of your own messages to copy it or to edit and resend it.

## Interfaces at a Glance

| Action | Desktop | Web | Terminal |
|---|---|---|---|
| Load a file / folder | Open file… / Open folder… | Open file… / Open folder… (upload) | `/load <path>` |
| Chat about documents | Documents (automatic after loading) | Documents (automatic after loading) | `/mode doc` |
| Normal chat | Chat | Chat | `/mode general` |
| New conversation | New chat | New chat | `/clear` |
| Rename / delete a chat | Three-dot menu or right-click on the chat | Three-dot menu on the chat | (not available) |
| Export a chat | Three-dot menu, or **Ctrl+E** | Export button in the header (Markdown) | (not available) |
| Switch model | Model drop-down (*Other model…* accepts any name; missing models are offered for download) | Model drop-down and Download | `--model mistral` |

## Configuration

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

## Project Structure

```
universal_chatbot.py   Core: Ollama chat (streaming, memory, stop), document loading, ChromaDB retrieval, terminal chat
chatgpt_ui.py          Desktop app (Tkinter): chats sidebar, Markdown answers, voice bar, settings dialog
markdown_render.py     Markdown parser + self-sizing Tk text widget
voice_chat.py          Mic capture + voice activity detection, Whisper STT, Piper/system TTS, streaming speech
app_state.py           Saved settings and conversations (~/.minillm)
system_theme.py        Reads the desktop theme (GTK colours, accent, radii, icon theme, fonts, text scale) and watches for changes
ui_kit.py              Icon-theme loader (SVG rendered to cached PNG; data URIs for the web) and anti-aliased Tk
                       widgets: rounded frames and buttons, sliders, number boxes, radio/check options, drop-downs
web_app.py             Web app (Gradio 5/6): desktop layout, browser voice input, spoken replies
web_theme.py           Builds the web app's stylesheet from the desktop theme (palettes, radii, fonts, icons)
assets/web_client.js   Web app browser script: theme mode, microphone recording, replies, shortcuts
run_minillm.sh         Launcher (venv, CPU PyTorch, Ollama start + model pull, voice setup, menu shortcut)
assets/                App icon (also the web app's tab icon) and the web app's browser script
tests/                 Pytest suite (fake models and audio; no Ollama or microphone needed)
data/                  Sample document (a cryptography textbook chapter)
```

## Tests
```bash
pip install -r requirements-dev.txt
pytest -q
```

## Troubleshooting

- **"Ollama is not installed"**: install it from https://ollama.com. Without administrator rights,
  unpack the Linux release into `~/.local/ollama` and link `~/.local/bin/ollama`; MiniLLM looks there.
- **"Cannot reach Ollama"**: MiniLLM starts `ollama serve` automatically. If that fails, run it manually and check its output.
- **"Model 'x' is not installed"**: accept the download prompt, run `ollama pull x`, or select an installed model.
- **Slow answers**: use a smaller model (`ollama pull llama3.2:1b`, then select it in the drop-down).
- **"No text could be extracted"**: the PDF most likely contains scanned images; apply OCR first.
- **The microphone button is disabled**: its tooltip names the missing component. Usually
  `./run_minillm.sh voice` resolves it (on Linux, also `sudo apt-get install alsa-utils`).
- **"No speech detected"**: check the microphone selection in Settings and start speaking within 8 seconds.
- **"Your microphone is overloaded"**: the input gain is so high that the microphone records
  full-scale noise even in silence. This is common on laptops at 100 % input volume, where the
  hardware microphone boost is at its maximum. Lower the input volume to 40–60 % (GNOME:
  Settings > Sound > Input) or run `wpctl set-volume @DEFAULT_AUDIO_SOURCE@ 0.45`. If the level
  meter then barely responds to speech, raise the volume slightly.
- **"The microphone sends no sound"**: the input is muted or the wrong device is selected
  (GNOME: Settings > Sound > Input; in MiniLLM: Settings > Microphone).
- **Synthetic-sounding voice**: select *Piper neural voice* in Settings and download a voice.
- **Web app: microphone access denied**: allow the microphone for the page in the browser's site
  settings. Browsers allow microphone access only on `localhost`/`127.0.0.1` or over HTTPS.
- **Web app: replies are not spoken**: browsers block audio until the page has been clicked once;
  click anywhere on the page, then use **Read aloud** or enable **Read replies**.
- **Web app shows an old layout after an update**: the stylesheet and page script are built when
  the server starts. Stop the server (Ctrl+C), start it again, then reload the page
  (Ctrl+Shift+R).
- **Outdated icons after an icon theme change**: delete the icon cache `~/.cache/minillm/icons`
  and restart. Where no icon theme is available (Windows, macOS), text symbols are used.
- **Logs**: written to `universal_chatbot.log` in the application directory.

## License
Released under the MIT License.
