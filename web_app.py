#!/usr/bin/env python3
"""
MiniLLM web interface (Gradio 5 or 6).

The same assistant, layout and look as the desktop app, in the browser: chats sidebar,
Chat/Documents switch, model drop-down, spoken replies and hands-free mode, document
Q&A with cited sources, and voice input recorded in the browser and transcribed
offline (Whisper). Colours, accent, corner radii, fonts and icons come from the
desktop theme (see web_theme.py) and follow it live. Chats are shared with the
desktop app.

    python web_app.py [--host 127.0.0.1] [--port 7860] [--no-browser]
"""

import argparse
import base64
import inspect
import json
import logging
import os
import shutil
import sys
import tempfile
import threading
from pathlib import Path

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import gradio as gr

import system_theme
import web_theme
from app_state import Conversation, ConversationStore, UserSettings, make_title
from universal_chatbot import SUPPORTED_EXTENSIONS, Settings, UniversalChatbot, setup_logging

logger = logging.getLogger("minillm.web")

ROOT = Path(__file__).resolve().parent
MODE_GENERAL = "Chat"
MODE_DOCS = "Documents"
GENERAL_SUGGESTIONS = [
    ("explain", "Explain a concept", "Explain how neural networks learn, in simple terms."),
    ("write", "Help me write", "Write a short, friendly email asking to reschedule a meeting."),
    ("code", "Write code", "Write a Python function that checks whether a string is a palindrome."),
    ("brainstorm", "Brainstorm", "Give me 5 creative ideas for a weekend project."),
]
DOC_SUGGESTIONS = [
    ("summarize", "Summarize", "Summarize the main ideas of the document."),
    ("key-points", "Key points", "List the key points and definitions in the document."),
    ("quiz", "Quiz me", "Write 5 quiz questions (with answers) based on the document."),
    ("search", "Explain", "Explain the most difficult concept in the document simply."),
]
VOICEBAR_HTML = ('<div id="mi-voicebar"><span class="ico mi-ic mi-ic-mic"></span>'
                 '<span class="msg"></span><span class="meter">' + "<i></i>" * 16 +
                 '</span><span class="grow"></span>'
                 '<button class="done"><span class="mi-ic mi-ic-done"></span>Done</button>'
                 '<button class="cancel"><span class="mi-ic mi-ic-close"></span>Cancel</button>'
                 '</div>')
HINT = "Enter to send · Shift+Enter new line · F2 talk · Esc stop · Alt+N new chat"


def _supported(fn, name):
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


# Gradio 6 moved theme/css/head from Blocks() to launch() and changed Chatbot arguments.
STYLE_ON_LAUNCH = _supported(gr.Blocks.launch, "theme")


def chatbot_kwargs():
    kw = {}
    if _supported(gr.Chatbot.__init__, "type"):  # Gradio 5
        kw["type"] = "messages"
    if _supported(gr.Chatbot.__init__, "show_copy_button"):  # Gradio 5
        kw["show_copy_button"] = True
    elif _supported(gr.Chatbot.__init__, "buttons"):  # Gradio 6
        kw["buttons"] = ["copy"]
    return kw


def base_theme():
    """A Gradio theme with only local fonts (no Google Fonts: the app is offline)."""
    look = system_theme.SystemAppearance()
    try:
        look = system_theme.detect()
    except Exception:
        pass
    fonts = [f for f in (look.font_family, "Ubuntu Sans", "Cantarell") if f]
    mono = [f for f in (look.mono_family, "Ubuntu Sans Mono", "Ubuntu Mono") if f]
    return gr.themes.Base(font=fonts + ["system-ui", "sans-serif"],
                          font_mono=mono + ["monospace"])


def head_html():
    js = (ROOT / "assets" / "web_client.js").read_text(encoding="utf-8")
    icon = web_theme.logo_data_uri(64)  # tab icon: the same logo as in the page
    link = f'<link rel="icon" type="image/png" href="{icon}">' if icon else ""
    return f"{link}<script>{js}</script>"


def _dot(color_var, text):
    return (f'<div id="mi-status"><span class="dot" style="background:var({color_var})"></span>'
            f"<span>{text}</span></div>")


class WebApp:
    """Single-user web front end (state is shared by all browser tabs)."""

    def __init__(self, voice=None):
        self.prefs = UserSettings.load()
        settings = Settings()
        if self.prefs.model:
            settings.ollama_model = self.prefs.model
        settings.temperature = self.prefs.temperature
        settings.top_k = self.prefs.top_k
        settings.history_messages = self.prefs.history_messages
        self.chatbot = UniversalChatbot(settings)
        self.store = ConversationStore()
        self.conv = Conversation(model=self.chatbot.ollama_model)
        self.chat_mode = "general"
        self.stop_event = threading.Event()
        self.busy = False
        self._upload_dir = None
        self._theme_fp = None

        self.voice = voice
        if self.voice is None:
            try:
                from voice_chat import VoiceChat
                self.voice = VoiceChat(self.prefs)
            except Exception as e:  # voice is optional
                logger.warning(f"Voice disabled: {e}")

        self.ready = self.chatbot.setup_local_models()
        if self.ready:
            self.chatbot.warm_up()
        else:
            print(f"Warning: {self.chatbot.last_error}")

    # ------------------------------------------------------------------ #
    # State helpers
    # ------------------------------------------------------------------ #
    @property
    def can_listen(self):
        return bool(self.voice and self.voice.stt.available)

    @property
    def can_speak(self):
        return bool(self.voice and self.voice.tts is not None)

    def status_html(self):
        if self.busy:
            return _dot("--mi-warning", "Generating…")
        if self.ready:
            return _dot("--mi-success", f"Ready · {self.chatbot.ollama_model}")
        return _dot("--mi-danger", self.chatbot.last_error or "Connecting to Ollama…")

    def doc_status(self):
        return self.chatbot.get_pdf_info() if self.chatbot.pdf_loaded else "No documents loaded"

    def banner_text(self):
        if not self.chatbot.pdf_loaded:
            return ""
        files = self.chatbot.loaded_files
        if len(files) > 1:
            what = f"{len(files)} files"
        else:
            what = Path(files[0] if files else self.chatbot.current_pdf_path or "").name
        return (f'<span class="mi-ic mi-ic-documents"></span> {what} · '
                f"{len(self.chatbot.documents)} pages/sections · "
                f"{len(self.chatbot.character_split_docs)} chunks indexed")

    def available_models(self):
        try:
            return self.chatbot.list_ollama_models()
        except Exception:
            return []

    def current_model_choice(self, models=None):
        models = self.available_models() if models is None else models
        cur = self.chatbot.ollama_model
        return f"{cur}:latest" if cur not in models and f"{cur}:latest" in models else cur

    def messages(self, pending=None):
        """Chat history for the UI (server-side conversation is the source of truth)."""
        out = []
        for m in self.conv.messages:
            content = m["content"]
            if m.get("sources"):
                content += f"\n\n*Sources: {m['sources']}*"
            out.append({"role": m["role"], "content": content})
        if pending is not None:
            out.append({"role": "assistant", "content": pending or "…"})
        return out

    def chat_choices(self):
        return [(c["title"], c["id"]) for c in self.store.list()]

    # ------------------------------------------------------------------ #
    # Models / documents / settings
    # ------------------------------------------------------------------ #
    def change_model(self, model):
        if model and model != self.chatbot.ollama_model or not self.ready:
            self.ready = self.chatbot.setup_local_models(model or None)
            if self.ready and model:
                self.prefs.model = model
                self.prefs.save()
        return self.ready

    def download_model(self, progress=None):
        model = self.chatbot.missing_model or self.chatbot.ollama_model
        report = progress or (lambda *a, **k: None)
        report(0, desc=f"Downloading {model}…")
        ok = self.chatbot.pull_model(
            model, lambda frac, status: report(frac or 0, desc=f"{model}: {status}"))
        self.ready = ok and self.chatbot.setup_local_models(model)
        return self.ready

    def _load(self, path, label):
        if self.chatbot.process_path(path):
            self.chat_mode = "pdf"
            return True, f"Loaded {label}. Document chat is on."
        return False, self.chatbot.last_error or f"Could not load {label}"

    def upload_files(self, files):
        """Index uploaded files (or an uploaded folder) together. Returns (ok, message)."""
        if not files:
            return False, "No files selected"
        files = files if isinstance(files, list) else [files]
        if self._upload_dir:
            shutil.rmtree(self._upload_dir, ignore_errors=True)
        self._upload_dir = tempfile.mkdtemp(prefix="minillm_upload_")
        names = []
        for f in files:
            src = Path(f if isinstance(f, str) else getattr(f, "name", str(f)))
            if src.suffix.lower() in SUPPORTED_EXTENSIONS:
                dest = Path(self._upload_dir) / src.name
                n = 1
                while dest.exists():  # same file name in different sub-folders
                    dest = Path(self._upload_dir) / f"{src.stem}_{n}{src.suffix}"
                    n += 1
                shutil.copy(src, dest)
                names.append(src.name)
        if not names:
            return False, "Unsupported file type. Use " + ", ".join(sorted(SUPPORTED_EXTENSIONS))
        return self._load(self._upload_dir, names[0] if len(names) == 1 else f"{len(names)} files")

    def load_path(self, path):
        path = (path or "").strip().strip('"').strip("'")
        if not path:
            return False, "Enter the path of a file or folder"
        return self._load(os.path.expanduser(path), Path(path).name)

    def unload(self):
        self.chatbot.clear_pdf_context()
        self.chat_mode = "general"

    def set_mode(self, mode):
        """Returns (ok, message)."""
        if mode == MODE_DOCS and not self.chatbot.pdf_loaded:
            self.chat_mode = "general"
            return False, "Load a document first (Open file… or Open folder…)"
        self.chat_mode = "pdf" if mode == MODE_DOCS else "general"
        return True, ""

    def save_settings(self, temperature, top_k, history, voice_label, rate):
        self.prefs.temperature, self.prefs.top_k = float(temperature), int(top_k)
        self.prefs.history_messages, self.prefs.speech_rate = int(history), float(rate)
        if self.voice:
            from voice_chat import PIPER_VOICES
            voice = next((k for k, v in PIPER_VOICES.items() if v == voice_label), None)
            if voice:
                self.prefs.piper_voice = voice
            self.voice.configure(self.prefs)
        self.prefs.save()
        self.chatbot.update_settings(temperature=self.prefs.temperature, top_k=self.prefs.top_k,
                                     history_messages=self.prefs.history_messages)

    # ------------------------------------------------------------------ #
    # Chat
    # ------------------------------------------------------------------ #
    def chat(self, message, _history=None):
        """Stream the reply. Yields (chat messages, cleared input)."""
        message = (message or "").strip()
        if not message:
            yield self.messages(), ""
            return
        if not self.ready:
            self.ready = self.chatbot.setup_local_models()  # Ollama may have started since
        self.conv.model = self.chatbot.ollama_model
        self.conv.add("user", message)
        yield from self._stream(message)

    def _stream(self, message):
        self.stop_event = threading.Event()
        stop = self.stop_event
        mode = self.chat_mode
        answer = ""
        self.busy = True
        try:
            yield self.messages(pending=""), ""
            try:
                for chunk in self.chatbot.stream_chat(message, mode, stop):
                    answer += chunk
                    yield self.messages(pending=answer), ""
            except Exception as e:
                logger.exception("Chat error")
                answer += f"\n\nError: {e}"
            if stop.is_set() and not answer.rstrip().endswith("[stopped]*"):
                answer = (answer.strip() + " …*[stopped]*").strip()
            sources = self.chatbot.format_sources() if mode == "pdf" else ""
            self.conv.add("assistant", answer.strip() or "(empty response)", sources)
            self.store.save(self.conv)
        finally:
            self.busy = False
        yield self.messages(), ""

    def stop(self):
        self.stop_event.set()

    def regenerate(self):
        if len(self.conv.messages) < 2 or self.conv.messages[-1]["role"] != "assistant":
            yield self.messages(), ""
            return
        self.conv.messages.pop()
        question = self.chatbot.pop_last_exchange() or self.conv.messages[-1]["content"]
        yield from self._stream(question)

    def speak_last(self, enabled=True):
        """Synthesise the last reply for the browser to play. Returns a WAV path or None."""
        if not enabled or not self.can_speak or not self.conv.messages:
            return None
        last = self.conv.messages[-1]
        if last["role"] != "assistant":
            return None
        try:
            return self.voice.synthesize_to_file(last["content"])
        except Exception as e:
            logger.error(f"Speech synthesis failed: {e}")
            return None

    def transcribe(self, audio_path):
        """Recording (file path) -> text."""
        if not audio_path:
            return ""
        if not self.can_listen:
            gr.Warning("Voice input is unavailable: run ./run_minillm.sh voice")
            return ""
        try:
            return self.voice.stt.transcribe_file(audio_path).strip()
        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            gr.Warning(f"Could not transcribe the recording: {e}")
            return ""

    def transcribe_b64(self, data):
        """Recording sent by the page (base64 WAV) -> text."""
        if not data:
            return ""
        fd, path = tempfile.mkstemp(suffix=".wav", prefix="minillm_mic_")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(base64.b64decode(data.split(",")[-1]))
            text = self.transcribe(path)
        except (ValueError, OSError) as e:
            logger.error(f"Bad recording: {e}")
            text = ""
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass
        if not text and self.can_listen:
            gr.Warning("No words recognised. Please try again.")
        return text

    # ------------------------------------------------------------------ #
    # Conversations
    # ------------------------------------------------------------------ #
    def new_chat(self):
        self.stop_event.set()
        self.conv = Conversation(model=self.chatbot.ollama_model)
        self.chatbot.clear_history()
        return self.messages()

    def open_chat(self, conv_id):
        conv = self.store.load(conv_id) if conv_id else None
        if conv is not None and conv.id != self.conv.id:
            self.conv = conv
            self.chatbot.set_history(conv.history())
        return self.messages()

    def rename_chat(self, title):
        title = make_title(title or "")
        if title and self.conv.messages:
            self.conv.title = title
            self.store.save(self.conv)

    def delete_chat(self):
        self.store.delete(self.conv.id)
        return self.new_chat()

    def rename_chat_id(self, conv_id, title):
        """Rename any saved chat (from its menu)."""
        title = make_title(title or "")
        if not title or not conv_id:
            return
        if conv_id == self.conv.id:
            self.rename_chat(title)
        else:
            self.store.rename(conv_id, title)

    def delete_chat_id(self, conv_id):
        """Delete any saved chat (from its menu); deleting the open chat starts a new one."""
        if not conv_id:
            return
        if conv_id == self.conv.id:
            self.delete_chat()
        else:
            self.store.delete(conv_id)

    def chat_action(self, data):
        """Menu action sent by the page: {"action": "rename"|"delete", "id": ..., "title": ...}."""
        try:
            req = json.loads(data or "{}")
        except ValueError:
            return
        if req.get("action") == "rename":
            self.rename_chat_id(req.get("id"), req.get("title"))
        elif req.get("action") == "delete":
            self.delete_chat_id(req.get("id"))

    def export_path(self):
        if not self.conv.messages:
            return None
        folder = Path(tempfile.mkdtemp(prefix="minillm_export_"))
        safe = "".join(c if c.isalnum() or c in " -_" else "_" for c in self.conv.title)[:60]
        path = folder / f"{safe.strip() or 'chat'}.md"
        path.write_text(self.conv.to_markdown(), encoding="utf-8")
        return str(path)

    # ------------------------------------------------------------------ #
    # Theme (follows the desktop live)
    # ------------------------------------------------------------------ #
    def theme_tick(self):
        try:
            fp = system_theme.fingerprint()
        except Exception:
            return gr.update()
        if fp == self._theme_fp:
            return gr.update()
        self._theme_fp = fp
        logger.info("Desktop theme changed: updating the web page")
        return gr.update(value=web_theme.theme_html())

    def _voice_summary(self):
        """Voice engines, without the desktop-only recorder and player."""
        if not self.voice:
            return "Voice unavailable"
        parts = [p for p in self.voice.describe().split(" · ")
                 if not p.startswith(("mic:", "player:"))]
        return " · ".join(parts)

    def _hero_html(self, logo):
        docs = self.chatbot.pdf_loaded and self.chat_mode == "pdf"
        title = ("What would you like to know about your documents?" if docs
                 else "How can I help you today?")
        return (f'<div id="mi-hero"><img src="{logo}" alt=""><h1>{title}</h1>'
                f"<p>Running locally with {self.chatbot.ollama_model} · "
                f"nothing leaves your computer</p></div>")

    # ------------------------------------------------------------------ #
    # Layout
    # ------------------------------------------------------------------ #
    def create_interface(self):
        from voice_chat import PIPER_VOICES

        models = self.available_models()
        current = self.current_model_choice(models)
        try:
            self._theme_fp = system_theme.fingerprint()
        except Exception:
            self._theme_fp = None
        logo = web_theme.logo_data_uri(96)
        style = {} if STYLE_ON_LAUNCH else {"theme": base_theme(), "head": head_html()}

        with gr.Blocks(title="MiniLLM", fill_height=True, **style) as ui:
            theme_box = gr.HTML(web_theme.theme_html(), elem_id="mi-theme", container=False)
            timer = gr.Timer(3) if hasattr(gr, "Timer") else None

            with gr.Row(elem_id="mi-app", equal_height=False):
                # ---------------- sidebar ----------------
                with gr.Column(elem_id="mi-sidebar", scale=0, min_width=270):
                    gr.HTML(f'<div id="mi-brand"><img src="{logo}" alt="">MiniLLM</div>',
                            container=False)
                    new_btn = gr.Button("New chat", elem_id="mi-new", elem_classes=["mi-i-new"])
                    gr.HTML('<div class="mi-section">CHATS</div>', container=False)
                    chats = gr.Radio(choices=self.chat_choices(), value=None,
                                     elem_id="mi-chats", show_label=False, container=False)
                    with gr.Column(elem_id="mi-docs-section"):
                        gr.HTML('<div class="mi-section">DOCUMENTS</div>', container=False)
                        open_file = gr.UploadButton(
                            "Open file…", file_count="multiple",
                            file_types=sorted(SUPPORTED_EXTENSIONS),
                            elem_classes=["mi-nav", "mi-i-open-file"])
                        open_dir = gr.UploadButton("Open folder…", file_count="directory",
                                                   elem_classes=["mi-nav", "mi-i-open-folder"])
                        status = gr.HTML(self.status_html(), container=False)
                        settings_btn = gr.Button("Settings", elem_id="mi-settings-btn",
                                                 elem_classes=["mi-nav", "mi-i-settings"])

                # ---------------- main area ----------------
                with gr.Column(elem_id="mi-main", scale=1):
                    with gr.Row(elem_id="mi-header"):
                        mode = gr.Radio([MODE_GENERAL, MODE_DOCS], value=MODE_GENERAL,
                                        elem_id="mi-mode", show_label=False, container=False)
                        gr.HTML("", elem_classes=["mi-spacer"], container=False)
                        model_dd = gr.Dropdown(choices=models, value=current, elem_id="mi-model",
                                               show_label=False, container=False,
                                               allow_custom_value=True, interactive=True)
                        download_btn = gr.Button("Download model", elem_id="mi-download",
                                                 elem_classes=["mi-i-download"], size="sm",
                                                 variant="primary", visible=False)
                        speak_chip = gr.Checkbox(label="Read replies", value=self.prefs.auto_speak,
                                                 elem_id="mi-speak", elem_classes=["mi-chip"],
                                                 container=False, interactive=self.can_speak)
                        hf_chip = gr.Checkbox(label="Hands-free", value=self.prefs.hands_free,
                                              elem_id="mi-handsfree", elem_classes=["mi-chip"],
                                              container=False, interactive=self.can_listen)
                        export_btn = gr.DownloadButton("", value=None, elem_id="mi-export",
                                                       elem_classes=["mi-icon-btn", "mi-i-export"])
                        theme_btn = gr.Button("", elem_id="mi-theme-btn",
                                              elem_classes=["mi-icon-btn", "mi-i-theme"])
                        settings_btn2 = gr.Button("", elem_id="mi-settings-btn2",
                                                  elem_classes=["mi-icon-btn", "mi-i-settings"])

                    with gr.Row(elem_id="mi-banner", visible=self.chatbot.pdf_loaded) as banner:
                        banner_text = gr.HTML(self.banner_text(), elem_id="mi-banner-text",
                                              container=False)
                        unload_btn = gr.Button("Unload", size="sm",
                                               elem_classes=["mi-link", "mi-i-close"])

                    with gr.Column(elem_id="mi-body"):
                        has_msgs = bool(self.conv.messages)
                        with gr.Column(elem_id="mi-empty", visible=not has_msgs) as empty:
                            hero = gr.HTML(self._hero_html(logo), container=False)
                            with gr.Row(elem_id="mi-cards") as cards_general:
                                general_cards = [
                                    gr.Button(f"{title}\n{prompt}",
                                              elem_classes=["mi-card", f"mi-i-{icon}"])
                                    for icon, title, prompt in GENERAL_SUGGESTIONS]
                            with gr.Row(elem_id="mi-cards-docs", elem_classes=["mi-cards"],
                                        visible=False) as cards_docs:
                                doc_cards = [
                                    gr.Button(f"{title}\n{prompt}",
                                              elem_classes=["mi-card", f"mi-i-{icon}"])
                                    for icon, title, prompt in DOC_SUGGESTIONS]
                        chat_ui = gr.Chatbot(value=self.messages(), elem_id="mi-chat",
                                             show_label=False, visible=has_msgs,
                                             avatar_images=(None, str(web_theme.APP_ICON)),
                                             height="100%", **chatbot_kwargs())
                        with gr.Row(elem_id="mi-actions", visible=False) as actions:
                            read_btn = gr.Button("Read aloud", size="sm", visible=self.can_speak,
                                                 elem_classes=["mi-link", "mi-i-speaker"])
                            regen_btn = gr.Button("Regenerate", size="sm",
                                                  elem_classes=["mi-link", "mi-i-regenerate"])

                    gr.HTML(VOICEBAR_HTML, elem_id="mi-voice", container=False)
                    with gr.Row(elem_id="mi-input"):
                        msg = gr.Textbox(placeholder="Message MiniLLM…", elem_id="mi-msg",
                                         show_label=False, container=False, lines=1,
                                         max_lines=8, autofocus=True, scale=1)
                        mic_btn = gr.Button("", elem_id="mi-mic", visible=self.can_listen,
                                            elem_classes=["mi-icon-btn", "mi-i-mic"])
                        send_btn = gr.Button("", elem_id="mi-send",
                                             elem_classes=["mi-icon-btn", "mi-i-send"])
                        stop_btn = gr.Button("", elem_id="mi-stop", visible=False,
                                             elem_classes=["mi-icon-btn", "mi-i-stop"])
                    gr.HTML(f'<div id="mi-hint">{HINT}</div>', container=False)

            # ---------------- settings dialog ----------------
            with gr.Column(elem_id="mi-settings", visible=False) as settings_panel:
                with gr.Column(elem_id="mi-settings-card"):
                    gr.HTML('<div id="mi-settings-title">Settings</div>', container=False)
                    theme_radio = gr.Radio(["System", "Dark", "Light"], value="System",
                                           label="Theme", elem_id="mi-theme-radio")
                    temperature = gr.Slider(0.0, 1.5, value=self.prefs.temperature, step=0.05,
                                            label="Creativity (temperature)")
                    top_k = gr.Slider(1, 20, value=self.prefs.top_k, step=1,
                                      label="Document chunks per question")
                    history = gr.Slider(0, 40, value=self.prefs.history_messages, step=1,
                                        label="Conversation memory (messages)")
                    voice_dd = gr.Dropdown(
                        list(PIPER_VOICES.values()),
                        value=PIPER_VOICES.get(self.prefs.piper_voice,
                                               next(iter(PIPER_VOICES.values()))),
                        label="Natural voice (Piper, downloaded on first use)",
                        interactive=self.can_speak)
                    rate = gr.Slider(0.5, 2.0, value=self.prefs.speech_rate, step=0.05,
                                     label="Speech rate", interactive=self.can_speak)
                    gr.HTML('<div style="color:var(--mi-muted);font-size:.85em">'
                            + self._voice_summary()
                            + ". The browser chooses the microphone.</div>", container=False)
                    with gr.Row(elem_id="mi-settings-buttons"):
                        close_btn = gr.Button("Cancel", elem_id="mi-close-settings")
                        save_btn = gr.Button("Save", variant="primary")

            # hidden helpers
            voice_data = gr.Textbox(elem_id="mi-voice-data", elem_classes=["mi-hidden"],
                                    show_label=False, container=False)
            voice_submit = gr.Button("voice", elem_id="mi-voice-submit",
                                     elem_classes=["mi-hidden"])
            action_box = gr.Textbox(elem_id="mi-chat-action-data", elem_classes=["mi-hidden"],
                                    show_label=False, container=False)
            action_btn = gr.Button("chat action", elem_id="mi-chat-action",
                                   elem_classes=["mi-hidden"])
            reply_audio = gr.Audio(elem_id="mi-reply-audio", elem_classes=["mi-hidden"],
                                   autoplay=False, interactive=False, type="filepath",
                                   show_label=False)

            # ---------------- event wiring ----------------
            view_outputs = [chat_ui, empty, actions, chats, status, banner, banner_text, mode,
                            export_btn, cards_general, cards_docs, hero, download_btn]

            def view():
                msgs = self.messages()
                has = bool(msgs)
                docs = self.chatbot.pdf_loaded and self.chat_mode == "pdf"
                idle = not self.busy
                missing = None if self.ready else self.chatbot.missing_model
                return [
                    gr.update(value=msgs, visible=has),
                    gr.update(visible=not has),
                    gr.update(visible=has and msgs[-1]["role"] == "assistant" and idle),
                    gr.update(choices=self.chat_choices(), value=self.conv.id if has else None),
                    self.status_html(),
                    gr.update(visible=self.chatbot.pdf_loaded),
                    self.banner_text(),
                    gr.update(value=MODE_DOCS if self.chat_mode == "pdf" else MODE_GENERAL),
                    gr.update(value=self.export_path() if has and idle else None),
                    gr.update(visible=not docs),
                    gr.update(visible=docs),
                    self._hero_html(logo),
                    gr.update(visible=bool(missing),
                              value=f"Download {missing}" if missing else "Download model"),
                ]

            def streaming(gen):
                """While streaming only the conversation changes; refresh the rest at the end."""
                first = True
                for msgs, cleared in gen:
                    if first:
                        first = False
                        yield [*view(), cleared]
                    else:
                        yield [gr.update(value=msgs, visible=True), *([gr.update()] *
                               (len(view_outputs) - 1)), cleared]
                yield [*view(), ""]

            chat_outputs = view_outputs + [msg]
            busy_ui = [send_btn, stop_btn]

            def show_stop():
                return gr.update(visible=False), gr.update(visible=True)

            def show_send():
                return gr.update(visible=True), gr.update(visible=False)

            def run_chat(message):
                yield from streaming(self.chat(message))

            def run_regenerate():
                yield from streaming(self.regenerate())

            def wire(trigger, fn, inputs, speak_always=False):
                ev = trigger(show_stop, None, busy_ui, queue=False)
                ev = ev.then(fn, inputs, chat_outputs)
                ev = ev.then(show_send, None, busy_ui, queue=False)
                if speak_always:
                    ev.then(lambda: self.speak_last(True), None, [reply_audio])
                else:
                    ev.then(self.speak_last, [speak_chip], [reply_audio])
                return ev

            wire(msg.submit, run_chat, [msg])
            wire(send_btn.click, run_chat, [msg])
            wire(regen_btn.click, run_regenerate, None)
            for (_icon, _title, prompt), card in zip(GENERAL_SUGGESTIONS + DOC_SUGGESTIONS,
                                                     general_cards + doc_cards):
                def run_card(p=prompt):
                    yield from run_chat(p)
                wire(card.click, run_card, None)
            stop_btn.click(self.stop, None, None, queue=False)
            read_btn.click(lambda: self.speak_last(True), None, [reply_audio])

            # Voice: the page records and sends a base64 WAV; transcribe, answer, speak.
            def voice_turn(data):
                return self.transcribe_b64(data), ""
            v = voice_submit.click(voice_turn, [voice_data], [msg, voice_data])
            wire(v.then, run_chat, [msg], speak_always=True)
            mic_btn.click(None, None, None, js="() => window.MiniLLM.toggleMic()")

            # Chats
            def do_new():
                self.new_chat()
                return view()
            new_btn.click(do_new, None, view_outputs)

            def do_open(conv_id):
                self.open_chat(conv_id)
                return view()
            chats.input(do_open, [chats], view_outputs)

            # Chat menu (three dots on each chat): the page sends the action as JSON.
            def do_chat_action(data):
                self.chat_action(data)
                return [*view(), ""]
            action_btn.click(do_chat_action, [action_box], view_outputs + [action_box])

            # Documents
            def do_upload(files):
                ok, message = self.upload_files(files)
                (gr.Info if ok else gr.Warning)(message)
                return view()
            open_file.upload(do_upload, [open_file], view_outputs)
            open_dir.upload(do_upload, [open_dir], view_outputs)

            def do_unload():
                self.unload()
                return view()
            unload_btn.click(do_unload, None, view_outputs)

            def do_mode(value):
                ok, message = self.set_mode(value)
                if not ok:
                    gr.Warning(message)
                return view()
            mode.input(do_mode, [mode], view_outputs)

            # Model
            def do_model(model):
                self.change_model(model)
                if not self.ready and self.chatbot.missing_model:
                    gr.Warning(f"Model '{self.chatbot.missing_model}' is not installed. "
                               "Use Download to get it.")
                return view()
            model_dd.input(do_model, [model_dd], view_outputs)

            def do_download(progress=gr.Progress()):
                ok = self.download_model(progress)
                (gr.Info if ok else gr.Warning)(
                    "Model ready" if ok else f"Download failed: {self.chatbot.last_error}")
                models_now = self.available_models()
                return [*view(), gr.update(choices=models_now,
                                           value=self.current_model_choice(models_now))]
            download_btn.click(do_download, None, view_outputs + [model_dd])

            # Toggles
            def save_toggle(attr):
                def save(value):
                    setattr(self.prefs, attr, bool(value))
                    self.prefs.save()
                return save
            speak_chip.input(save_toggle("auto_speak"), [speak_chip], None)
            hf_chip.input(save_toggle("hands_free"), [hf_chip], None)
            theme_btn.click(None, None, None, js="() => { window.MiniLLM.cycleTheme(); }")

            # Settings dialog
            open_settings_js = ("() => { const m = (window.MiniLLM && window.MiniLLM.mode) || "
                                "'system'; return m.charAt(0).toUpperCase() + m.slice(1); }")
            for b in (settings_btn, settings_btn2):
                b.click(lambda t: (gr.update(visible=True), t), [theme_radio],
                        [settings_panel, theme_radio], js=open_settings_js)
            close_btn.click(lambda: gr.update(visible=False), None, [settings_panel])
            theme_radio.input(None, [theme_radio], None,
                              js="(m) => { window.MiniLLM.setTheme(m.toLowerCase()); }")

            def do_save(t, k, h, voice, r):
                self.save_settings(t, k, h, voice, r)
                gr.Info("Settings saved")
                return gr.update(visible=False)
            save_btn.click(do_save, [temperature, top_k, history, voice_dd, rate],
                           [settings_panel])

            if timer is not None:
                timer.tick(self.theme_tick, None, [theme_box], show_progress="hidden")

            def on_load():
                if not self.ready:
                    self.change_model(None)  # Ollama may have been started meanwhile
                return view()
            ui.load(on_load, None, view_outputs)

            # API endpoints (scripts and tests use these names)
            gr.api(self.api_chat, api_name="chat")
            gr.api(self.api_transcribe, api_name="transcribe")
            gr.api(self.api_upload_files, api_name="upload_files")
            gr.api(self.api_speak_last, api_name="speak_last")
        return ui

    # Plain endpoints for scripts (gradio_client)
    def api_chat(self, message: str) -> str:
        """Ask a question and return the full reply."""
        last = self.messages()
        for last, _ in self.chat(message):
            pass
        return last[-1]["content"] if last else ""

    def api_transcribe(self, audio_path: str) -> str:
        """Transcribe an audio file on the server."""
        return self.transcribe(audio_path)

    def api_speak_last(self, enabled: bool = True) -> str:
        """Synthesise the last reply; returns the WAV path ("" if none)."""
        return self.speak_last(enabled) or ""

    def api_upload_files(self, files: list) -> str:
        """Index files by path; returns the status message."""
        ok, message = self.upload_files(files)
        return message


def main(argv=None):
    parser = argparse.ArgumentParser(description="MiniLLM web interface")
    parser.add_argument("--host", default=os.getenv("WEB_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("WEB_PORT", "7860")))
    parser.add_argument("--no-browser", action="store_true", help="don't open a browser tab")
    args = parser.parse_args(argv)

    setup_logging()
    print("Starting MiniLLM web interface...")
    app = WebApp()
    ui = app.create_interface()
    ui.queue(default_concurrency_limit=1)  # one generation at a time
    style = {"theme": base_theme(), "head": head_html()} if STYLE_ON_LAUNCH else {}
    ui.launch(server_name=args.host, server_port=args.port, share=False, show_error=True,
              inbrowser=not args.no_browser, allowed_paths=[str(ROOT / "assets")],
              favicon_path=str(web_theme.APP_ICON), **style)  # tab icon = app logo


if __name__ == "__main__":
    main()
