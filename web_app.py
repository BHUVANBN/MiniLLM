#!/usr/bin/env python3
"""
MiniLLM web interface (Gradio 5 or 6).

Chat in the browser with a local Ollama model, ask questions about uploaded documents
with cited sources, talk with the microphone (offline Whisper transcription) and hear
replies (Piper neural voice). Chats are saved to the same store as the desktop app.

    python web_app.py [--host 127.0.0.1] [--port 7860] [--no-browser]
"""

import argparse
import inspect
import logging
import os
import shutil
import sys
import tempfile
import threading
from pathlib import Path

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import gradio as gr

from app_state import Conversation, ConversationStore, UserSettings
from universal_chatbot import SUPPORTED_EXTENSIONS, Settings, UniversalChatbot, setup_logging

logger = logging.getLogger("minillm.web")

MODE_GENERAL = "💬 General chat"
MODE_DOCS = "📄 Document chat"
WELCOME = ("Hello! I'm your offline AI assistant powered by Ollama. Upload documents on the "
           "left to chat about them, or press the 🎤 to talk to me. How can I help you today?")
EXAMPLES = [
    "Explain how neural networks learn, in simple terms.",
    "Write a Python function that checks whether a string is a palindrome.",
    "Summarize the main ideas of the document.",
]

def _shades(accent: str) -> "gr.themes.Color":
    """A Gradio colour ramp (50…950) around the desktop's accent colour."""
    from system_theme import mix
    steps = {"c50": mix(accent, "#ffffff", 0.9), "c100": mix(accent, "#ffffff", 0.8),
             "c200": mix(accent, "#ffffff", 0.6), "c300": mix(accent, "#ffffff", 0.4),
             "c400": mix(accent, "#ffffff", 0.2), "c500": accent,
             "c600": mix(accent, "#000000", 0.15), "c700": mix(accent, "#000000", 0.3),
             "c800": mix(accent, "#000000", 0.45), "c900": mix(accent, "#000000", 0.6),
             "c950": mix(accent, "#000000", 0.75)}
    return gr.themes.Color(name="system-accent", **steps)


def build_theme():
    """Gradio theme in the operating system's look (accent, fonts, dark/light colours)."""
    try:
        import system_theme
        look = system_theme.detect()
        pal = system_theme.build_palette(look)
    except Exception as e:  # theming must never stop the app
        logger.warning(f"System theme unavailable: {e}")
        return gr.themes.Soft(primary_hue="violet", neutral_hue="zinc"), False
    fonts = [f for f in (look.font_family, "Ubuntu Sans", "Cantarell", "Segoe UI") if f]
    mono = [f for f in (look.mono_family, "Ubuntu Sans Mono", "Ubuntu Mono") if f]
    theme = gr.themes.Soft(primary_hue=_shades(look.accent), neutral_hue="zinc",
                           font=fonts + ["system-ui", "sans-serif"],
                           font_mono=mono + ["monospace"], radius_size="md")
    mode = "_dark" if look.dark else ""
    theme = theme.set(**{
        f"body_background_fill{mode}": pal["bg"],
        f"background_fill_primary{mode}": pal["chat_bg"],
        f"background_fill_secondary{mode}": pal["sidebar"],
        f"block_background_fill{mode}": pal["chat_bg"],
        f"block_border_color{mode}": pal["border"],
        f"border_color_primary{mode}": pal["border"],
        f"input_background_fill{mode}": pal["input_bg"],
        f"body_text_color{mode}": pal["text"],
        f"body_text_color_subdued{mode}": pal["muted"],
        f"button_primary_background_fill{mode}": pal["button"],
        f"button_primary_background_fill_hover{mode}": pal["button_hover"],
        f"button_primary_text_color{mode}": pal["button_text"],
        f"button_secondary_background_fill{mode}": pal["user_bubble"],
        "color_accent": pal["highlight"],
        f"link_text_color{mode}": pal["link"],
    })
    return theme, look.dark


THEME, SYSTEM_DARK = build_theme()
# Follow the desktop's dark/light choice instead of the browser's.
FORCE_MODE_JS = """() => {
  const url = new URL(window.location);
  if (url.searchParams.get('__theme') !== '%s') {
    url.searchParams.set('__theme', '%s'); window.location.replace(url);
  }
}""" % (("dark",) * 2 if SYSTEM_DARK else ("light",) * 2)
CSS = """
.gradio-container {max-width: 100% !important; padding: 16px 24px !important;}
#chat-col {min-height: 80vh;}
footer {display: none !important;}
"""


def _supported(fn, name):
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


# Gradio 6 moved theme/css from Blocks() to launch() and changed Chatbot arguments.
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
        self._upload_dir = None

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
            print(f"⚠️  {self.chatbot.last_error}")

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    @property
    def can_listen(self):
        return bool(self.voice and self.voice.stt.available)

    @property
    def can_speak(self):
        return bool(self.voice and self.voice.tts is not None)

    def model_status(self):
        if self.ready:
            return f"🟢 Ollama ready · **{self.chatbot.ollama_model}**"
        return f"🔴 {self.chatbot.last_error}"

    def doc_status(self):
        return self.chatbot.get_pdf_info() if self.chatbot.pdf_loaded else "No documents loaded"

    def available_models(self):
        try:
            return self.chatbot.list_ollama_models()
        except Exception:
            return []

    def messages(self, pending=None):
        """Chat history for the UI (server-side conversation is the source of truth)."""
        if not self.conv.messages and pending is None:
            return [{"role": "assistant", "content": WELCOME}]
        out = []
        for m in self.conv.messages:
            content = m["content"]
            if m.get("sources"):
                content += f"\n\n📎 *Sources: {m['sources']}*"
            out.append({"role": m["role"], "content": content})
        if pending is not None:
            out.append({"role": "assistant", "content": pending or "…"})
        return out

    def chat_choices(self):
        return [(f"{c['title']}", c["id"]) for c in self.store.list()]

    # ------------------------------------------------------------------ #
    # Settings / documents
    # ------------------------------------------------------------------ #
    def change_model(self, model):
        if model and model != self.chatbot.ollama_model or not self.ready:
            self.ready = self.chatbot.setup_local_models(model or None)
            if self.ready and model:
                self.prefs.model = model
                self.prefs.save()
        return self.model_status(), self.download_button()

    def download_button(self):
        missing = None if self.ready else self.chatbot.missing_model
        return gr.update(visible=bool(missing), value=f"⤓ Download {missing}" if missing else "")

    def download_model(self, progress=gr.Progress()):
        model = self.chatbot.missing_model or self.chatbot.ollama_model
        progress(0, desc=f"Downloading {model}…")
        ok = self.chatbot.pull_model(
            model, lambda frac, status: progress(frac or 0, desc=f"{model}: {status}"))
        self.ready = ok and self.chatbot.setup_local_models(model)
        models = self.available_models()
        return (self.model_status(), self.download_button(),
                gr.update(choices=models, value=model if self.ready else None))

    def _load(self, path, label):
        if self.chatbot.process_path(path):
            self.chat_mode = "pdf"
            return (f"✅ Loaded **{label}** — switched to Document chat",
                    self.doc_status(), gr.update(value=MODE_DOCS))
        return f"❌ {self.chatbot.last_error}", self.doc_status(), gr.update()

    def upload_files(self, files):
        """Index uploaded files together (copied into one temp folder)."""
        if not files:
            return "❌ No files selected", self.doc_status(), gr.update()
        if self._upload_dir:
            shutil.rmtree(self._upload_dir, ignore_errors=True)
        self._upload_dir = tempfile.mkdtemp(prefix="minillm_upload_")
        names = []
        for f in files:
            src = Path(f if isinstance(f, str) else getattr(f, "name", str(f)))
            if src.suffix.lower() in SUPPORTED_EXTENSIONS:
                shutil.copy(src, Path(self._upload_dir) / src.name)
                names.append(src.name)
        if not names:
            return ("❌ Unsupported file type. Use " + ", ".join(sorted(SUPPORTED_EXTENSIONS)),
                    self.doc_status(), gr.update())
        return self._load(self._upload_dir, names[0] if len(names) == 1 else f"{len(names)} files")

    def load_path(self, path):
        path = (path or "").strip().strip('"').strip("'")
        if not path:
            return "❌ Enter the path of a file or folder", self.doc_status(), gr.update()
        return self._load(os.path.expanduser(path), Path(path).name)

    def unload(self):
        self.chatbot.clear_pdf_context()
        self.chat_mode = "general"
        return "Documents unloaded", self.doc_status(), gr.update(value=MODE_GENERAL)

    def set_mode(self, mode):
        if mode == MODE_DOCS and not self.chatbot.pdf_loaded:
            self.chat_mode = "general"
            return "❌ Load a document first to use Document chat", gr.update(value=MODE_GENERAL)
        self.chat_mode = "pdf" if mode == MODE_DOCS else "general"
        return "", gr.update()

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
        yield self.messages(pending=""), ""
        try:
            for chunk in self.chatbot.stream_chat(message, mode, stop):
                answer += chunk
                yield self.messages(pending=answer), ""
        except Exception as e:
            logger.exception("Chat error")
            answer += f"\n\n⚠️ Error: {e}"
        if stop.is_set():
            answer = (answer.strip() + " …*[stopped]*").strip()
        sources = self.chatbot.format_sources() if mode == "pdf" else ""
        self.conv.add("assistant", answer.strip() or "(empty response)", sources)
        self.store.save(self.conv)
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

    def speak_last(self, enabled):
        """After a reply: synthesise it for the browser to play (if enabled)."""
        if not enabled or not self.can_speak or not self.conv.messages:
            return gr.update(value=None)
        last = self.conv.messages[-1]
        if last["role"] != "assistant":
            return gr.update(value=None)
        try:
            path = self.voice.synthesize_to_file(last["content"])
            return gr.update(value=path, visible=True)
        except Exception as e:
            logger.error(f"Speech synthesis failed: {e}")
            return gr.update(value=None)

    def transcribe(self, audio_path):
        """Microphone recording -> text in the input box."""
        if not audio_path:
            return "", None
        if not self.can_listen:
            return "(voice input unavailable: pip install faster-whisper)", None
        try:
            text = self.voice.stt.transcribe_file(audio_path).strip()
        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            gr.Warning(f"Could not transcribe the recording: {e}")
            text = ""
        return text, None

    # ------------------------------------------------------------------ #
    # Conversations
    # ------------------------------------------------------------------ #
    def new_chat(self):
        self.conv = Conversation(model=self.chatbot.ollama_model)
        self.chatbot.clear_history()
        return self.messages(), gr.update(choices=self.chat_choices(), value=None)

    def open_chat(self, conv_id):
        conv = self.store.load(conv_id) if conv_id else None
        if conv is not None:
            self.conv = conv
            self.chatbot.set_history(conv.history())
        return self.messages()

    def refresh_chats(self):
        current = self.conv.id if self.conv.messages else None
        return gr.update(choices=self.chat_choices(), value=current)

    def delete_chat(self):
        self.store.delete(self.conv.id)
        return self.new_chat()

    def export(self):
        if not self.conv.messages:
            return gr.update(value=None, visible=False)
        folder = Path(tempfile.mkdtemp(prefix="minillm_export_"))
        safe = "".join(c if c.isalnum() or c in " -_" else "_" for c in self.conv.title)[:60]
        path = folder / f"{safe.strip() or 'chat'}.md"
        path.write_text(self.conv.to_markdown(), encoding="utf-8")
        return gr.update(value=str(path), visible=True)

    # ------------------------------------------------------------------ #
    # Layout
    # ------------------------------------------------------------------ #
    def create_interface(self):
        models = self.available_models()
        current = self.chatbot.ollama_model
        if models and current not in models and f"{current}:latest" in models:
            current = f"{current}:latest"

        style = {} if STYLE_ON_LAUNCH else {"theme": THEME, "css": CSS, "js": FORCE_MODE_JS}
        with gr.Blocks(title="MiniLLM AI Assistant", **style) as ui:
            with gr.Row():
                with gr.Column(scale=1, min_width=290):
                    gr.Markdown("## 🤖 MiniLLM\nOffline chat & document Q&A")
                    new_btn = gr.Button("＋ New chat", variant="primary")
                    chats = gr.Dropdown(choices=self.chat_choices(), value=None,
                                        label="Saved chats", interactive=True)
                    with gr.Row():
                        export_btn = gr.Button("⤓ Export", size="sm")
                        delete_btn = gr.Button("🗑 Delete", size="sm", variant="stop")
                    export_file = gr.File(label="Exported chat", visible=False,
                                          interactive=False)

                    with gr.Accordion("🧠 Model", open=True):
                        model_dd = gr.Dropdown(choices=models, value=current, show_label=False,
                                               allow_custom_value=True, interactive=True)
                        model_status = gr.Markdown(self.model_status())
                        download_btn = gr.Button(variant="primary", size="sm",
                                                 **{k: v for k, v in self.download_button().items()
                                                    if k in ("visible", "value")})

                    with gr.Accordion("📄 Documents", open=True):
                        mode_radio = gr.Radio(choices=[MODE_GENERAL, MODE_DOCS],
                                              value=MODE_GENERAL, show_label=False)
                        files = gr.File(label="Upload PDF / TXT / MD", file_count="multiple",
                                        file_types=sorted(SUPPORTED_EXTENSIONS),
                                        type="filepath")
                        upload_btn = gr.Button("📤 Index uploaded files")
                        content_path = gr.Textbox(label="…or a file / folder path on this computer",
                                                  placeholder="/home/me/Documents/papers")
                        with gr.Row():
                            path_btn = gr.Button("📂 Index path", size="sm")
                            unload_btn = gr.Button("✕ Unload", size="sm")
                        doc_info = gr.Textbox(label="Loaded content", value=self.doc_status(),
                                              interactive=False, lines=4)
                        status_msg = gr.Markdown("")

                    with gr.Accordion("🎙 Voice", open=False):
                        speak_cb = gr.Checkbox(
                            label="🔊 Read replies aloud", value=self.prefs.auto_speak,
                            interactive=self.can_speak,
                            info=(self.voice.tts_description() if self.can_speak
                                  else "Unavailable — pip install piper-tts"))
                        gr.Markdown("Speech recognition: "
                                    + (self.voice.stt.describe() if self.can_listen
                                       else "unavailable — `pip install faster-whisper`"))

                with gr.Column(scale=3, elem_id="chat-col"):
                    chat_ui = gr.Chatbot(value=self.messages(), height="68vh", show_label=False,
                                         **chatbot_kwargs())
                    reply_audio = gr.Audio(label="Spoken reply", autoplay=True, visible=False,
                                           interactive=False, type="filepath")
                    with gr.Row(equal_height=True):
                        msg_input = gr.Textbox(
                            placeholder="Message MiniLLM…  (Enter to send, Shift+Enter for a new line)",
                            lines=2, max_lines=8, scale=6, show_label=False, container=False,
                            autofocus=True)
                        send_btn = gr.Button("Send ➤", variant="primary", scale=1, min_width=90)
                        stop_btn = gr.Button("■ Stop", variant="stop", scale=1, min_width=80)
                    with gr.Row():
                        mic = gr.Audio(sources=["microphone"], type="filepath",
                                       label="🎤 Talk (stop recording to send)",
                                       visible=self.can_listen, scale=3)
                        with gr.Column(scale=1, min_width=160):
                            regen_btn = gr.Button("↻ Regenerate", size="sm")
                            clear_btn = gr.Button("🧹 New chat", size="sm")
                    gr.Examples(EXAMPLES, inputs=msg_input, label="Try")

            # ---- events -------------------------------------------------
            chat_out = [chat_ui, msg_input]
            for trigger in (send_btn.click, msg_input.submit):
                ev = trigger(self.chat, [msg_input], chat_out)
                ev.then(self.speak_last, [speak_cb], [reply_audio]).then(
                    self.refresh_chats, None, [chats])
            stop_btn.click(self.stop, None, None, queue=False)
            regen = regen_btn.click(self.regenerate, None, chat_out)
            regen.then(self.speak_last, [speak_cb], [reply_audio])

            # Voice: transcribe the recording, then send it like a typed message.
            mic.stop_recording(self.transcribe, [mic], [msg_input, mic]).then(
                self.chat, [msg_input], chat_out).then(
                lambda: self.speak_last(True), None, [reply_audio]).then(
                self.refresh_chats, None, [chats])

            for b in (new_btn, clear_btn):
                b.click(self.new_chat, None, [chat_ui, chats])
            chats.input(self.open_chat, [chats], [chat_ui])
            delete_btn.click(self.delete_chat, None, [chat_ui, chats])
            export_btn.click(self.export, None, [export_file])

            def save_speak(v):
                self.prefs.auto_speak = bool(v)
                self.prefs.save()
            speak_cb.change(save_speak, [speak_cb], None)

            model_dd.change(self.change_model, [model_dd], [model_status, download_btn])
            download_btn.click(self.download_model, None, [model_status, download_btn, model_dd])
            mode_radio.change(self.set_mode, [mode_radio], [status_msg, mode_radio])
            upload_btn.click(self.upload_files, [files], [status_msg, doc_info, mode_radio])
            path_btn.click(self.load_path, [content_path], [status_msg, doc_info, mode_radio])
            content_path.submit(self.load_path, [content_path], [status_msg, doc_info, mode_radio])
            unload_btn.click(self.unload, None, [status_msg, doc_info, mode_radio])

            # Refresh state on page load (Ollama may have been started meanwhile).
            def on_load():
                status, button = self.change_model(None) if not self.ready \
                    else (self.model_status(), self.download_button())
                return status, button, self.doc_status(), self.messages()

            ui.load(on_load, None, [model_status, download_btn, doc_info, chat_ui])
        return ui


def main(argv=None):
    parser = argparse.ArgumentParser(description="MiniLLM web interface")
    parser.add_argument("--host", default=os.getenv("WEB_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("WEB_PORT", "7860")))
    parser.add_argument("--no-browser", action="store_true", help="don't open a browser tab")
    args = parser.parse_args(argv)

    setup_logging()
    print("🚀 Starting MiniLLM Web Interface...")
    app = WebApp()
    ui = app.create_interface()
    ui.queue(default_concurrency_limit=1)  # one generation at a time
    style = {"theme": THEME, "css": CSS, "js": FORCE_MODE_JS} if STYLE_ON_LAUNCH else {}
    ui.launch(server_name=args.host, server_port=args.port, share=False, show_error=True,
              inbrowser=not args.no_browser, **style)


if __name__ == "__main__":
    main()
