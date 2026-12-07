#!/usr/bin/env bash
# MiniLLM launcher — sets everything up on first run, then starts the app.
#   ./run_minillm.sh          desktop app (default)
#   ./run_minillm.sh web      web interface (http://127.0.0.1:7860)
#   ./run_minillm.sh cli      terminal chat
#   ./run_minillm.sh voice    install offline voice support + download the default voice
#   ./run_minillm.sh shortcut add MiniLLM to the desktop app menu (Linux)
#   ./run_minillm.sh test     run the test suite
# Extra arguments are passed through, e.g. ./run_minillm.sh cli --doc data/
set -euo pipefail

cd "$(dirname "$0")"
MODE="${1:-gui}"
[[ $# -gt 0 ]] && shift

# User-level installs (pip --user, Ollama in ~/.local) may not be on PATH yet.
export PATH="$HOME/.local/bin:$PATH"

# Settings from .env (only the ones this script needs).
if [[ -f .env ]]; then
    OLLAMA_MODEL="${OLLAMA_MODEL:-$(grep -E '^OLLAMA_MODEL=' .env | tail -1 | cut -d= -f2- || true)}"
    OLLAMA_BASE_URL="${OLLAMA_BASE_URL:-$(grep -E '^OLLAMA_BASE_URL=' .env | tail -1 | cut -d= -f2- || true)}"
fi
MODEL="${OLLAMA_MODEL:-llama3.2}"
OLLAMA_URL="${OLLAMA_BASE_URL:-http://localhost:11434}"

echo "🚀 Starting MiniLLM Offline AI Assistant..."

# --- Python ------------------------------------------------------------
PY=python3
command -v "$PY" >/dev/null || { echo "❌ python3 not found. Install Python 3.10+."; exit 1; }
if ! "$PY" -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then
    echo "❌ Python 3.10+ is required (found $("$PY" --version))."; exit 1
fi

if [[ ! -d .venv ]]; then
    echo "📦 Creating virtual environment in .venv ..."
    "$PY" -m venv .venv || { echo "❌ Could not create a venv. On Debian/Ubuntu: sudo apt-get install python3-venv"; exit 1; }
fi
# shellcheck disable=SC1091
source .venv/bin/activate

if ! python -c "import langchain_ollama, langchain_chroma, langchain_huggingface, chromadb, gradio, pypdf, sentence_transformers" 2>/dev/null; then
    echo "📦 Installing requirements (first run takes a few minutes)..."
    python -m pip install --upgrade pip >/dev/null
    if ! python -c "import torch" 2>/dev/null && [[ "$(uname)" != "Darwin" ]]; then
        # MiniLLM runs embeddings on the CPU: the CPU build is ~10x smaller than the CUDA one.
        echo "   Installing CPU-only PyTorch (small download)..."
        pip install torch --index-url https://download.pytorch.org/whl/cpu
    fi
    pip install -r requirements.txt
fi

# --- Ollama ------------------------------------------------------------
ollama_up() { curl -sf "$OLLAMA_URL/api/tags" >/dev/null 2>&1; }

if [[ "$MODE" != "test" && "$MODE" != "shortcut" ]]; then
    if ! command -v ollama >/dev/null 2>&1 && ! ollama_up; then
        echo "⚠️  Ollama is not installed. Get it from https://ollama.com (Linux: curl -fsSL https://ollama.com/install.sh | sh)"
        echo "   MiniLLM will start, but can't answer until Ollama runs."
    else
        if ! ollama_up; then
            echo "▶️  Starting Ollama in the background..."
            nohup ollama serve >"${TMPDIR:-/tmp}/ollama-minillm.log" 2>&1 &
            for _ in $(seq 1 30); do ollama_up && break; sleep 0.5; done
            ollama_up || echo "⚠️  Ollama did not start; see ${TMPDIR:-/tmp}/ollama-minillm.log"
        fi
        if ollama_up && command -v ollama >/dev/null 2>&1; then
            # Pull the model on first use ("llama3.2" means "llama3.2:latest").
            want="$MODEL"; [[ "$want" == *:* ]] || want="$want:latest"
            if ! ollama list 2>/dev/null | awk 'NR>1 {print $1}' | grep -qx "$want"; then
                echo "⤓ Downloading the language model '$MODEL' (one time, ~2 GB)..."
                ollama pull "$MODEL" || echo "⚠️  Could not pull $MODEL; pick another model in the app."
            fi
        fi
    fi
fi

# --- Launch ------------------------------------------------------------
case "$MODE" in
    gui|desktop)
        python -c "import tkinter" 2>/dev/null || {
            echo "❌ Tkinter is missing. Install it (Debian/Ubuntu: sudo apt-get install python3-tk)"
            echo "   or use the web app: ./run_minillm.sh web"; exit 1; }
        exec python chatgpt_ui.py "$@" ;;
    web)         exec python web_app.py "$@" ;;
    cli)         exec python universal_chatbot.py "$@" ;;
    voice)
        if [[ "$(uname)" == "Linux" ]] && ! command -v arecord >/dev/null && ! command -v pw-record >/dev/null; then
            echo "⚠️  No recorder found. Install one: sudo apt-get install alsa-utils"
        fi
        pip install -r requirements-voice.txt
        python - <<'PY'
from voice_chat import PiperTTS
p = PiperTTS()
if not p.is_installed():
    print("⤓ Downloading the default natural voice (en_US-lessac-medium, ~60 MB)...")
    p.download(progress=lambda f: print(f"\r  {f:5.0%}", end="", flush=True))
    print()
print("✅ Voice ready. Start the app and press F2 (or 🎤) to talk.")
PY
        ;;
    shortcut)
        apps="$HOME/.local/share/applications"
        mkdir -p "$apps"
        cat >"$apps/minillm.desktop" <<DESKTOP
[Desktop Entry]
Type=Application
Name=MiniLLM
Comment=Offline AI assistant (chat, documents, voice)
Exec="$PWD/run_minillm.sh"
Icon=$PWD/assets/minillm.png
Terminal=false
Categories=Utility;Education;
StartupWMClass=Tk
DESKTOP
        chmod +x "$apps/minillm.desktop"
        command -v update-desktop-database >/dev/null && update-desktop-database "$apps" >/dev/null 2>&1 || true
        echo "✅ Added MiniLLM to your applications menu." ;;
    test)
        python -c "import pytest" 2>/dev/null || pip install pytest
        exec python -m pytest -q "$@" ;;
    *) echo "Usage: $0 [gui|web|cli|voice|shortcut|test] [args...]"; exit 2 ;;
esac
