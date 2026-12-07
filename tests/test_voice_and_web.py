"""Voice pipeline (no audio hardware needed), persistence, Markdown parsing and the web UI."""

import math
import struct
import sys
import threading
import time
import wave
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import voice_chat as vc
from app_state import Conversation, ConversationStore, UserSettings, make_title
from markdown_render import parse_markdown, to_plain_text
from voice_chat import SentenceBuffer, clean_for_speech, record_utterance, split_sentences


# ---------------------------------------------------------------------- #
# Speech text helpers
# ---------------------------------------------------------------------- #
def test_clean_for_speech_strips_markdown():
    text = "## Title\n- **bold** item\n`code` and [link](http://x)\n```py\nprint(1)\n```\n🤖 done!"
    cleaned = clean_for_speech(text)
    for bad in ("#", "*", "`", "http", "print", "🤖", "!."):
        assert bad not in cleaned
    assert "bold item" in cleaned and "link" in cleaned and cleaned.endswith("done!")


def test_split_sentences():
    assert split_sentences("One. Two! Three? ") == ["One.", "Two!", "Three?"]


def test_sentence_buffer_streams_complete_sentences():
    buf = SentenceBuffer()
    out = []
    for chunk in ["Hel", "lo there. How ", "are you? I am", " fine\n\n```py\nx = 1. y\n", "```\nEnd"]:
        out += buf.feed(chunk)
    assert out[:3] == ["Hello there.", "How are you?", "I am fine"]
    out += buf.flush()
    assert out[-1] == "End" and not any("x = 1" in s for s in out)  # code is never spoken


# ---------------------------------------------------------------------- #
# Voice activity detection
# ---------------------------------------------------------------------- #
def _frame(amplitude):
    samples = [int(amplitude * math.sin(i / 3)) for i in range(vc.FRAME_SAMPLES)]
    return struct.pack(f"<{len(samples)}h", *samples)


def test_record_utterance_detects_speech_and_pause():
    frames = [_frame(50)] * 15 + [_frame(5000)] * 30 + [_frame(50)] * 60 + [_frame(5000)] * 50
    levels = []
    audio = record_utterance(iter(frames), cancel=threading.Event(), finish=threading.Event(),
                             on_level=levels.append, end_silence=0.6)
    seconds = len(audio) / (vc.SAMPLE_RATE * 2)
    assert 0.9 < seconds < 2.0  # speech + lead-in + trailing pause, not the 2nd burst
    assert max(levels) > 0.6 and min(levels) < 0.3


def test_record_utterance_timeout_and_cancel():
    quiet = (_frame(40) for _ in range(100000))
    with pytest.raises(vc.NoSpeechError):
        record_utterance(quiet, cancel=threading.Event(), finish=threading.Event(),
                         start_timeout=0.01)
    cancel = threading.Event()
    cancel.set()
    assert record_utterance(iter([_frame(5000)] * 50), cancel=cancel,
                            finish=threading.Event()) is None


def test_record_utterance_finish_early():
    finish = threading.Event()

    def frames():
        for i in range(10000):
            if i == 40:
                finish.set()  # user pressed "Done" while still talking
            yield _frame(50 if i < 12 else 5000)

    audio = record_utterance(frames(), cancel=threading.Event(), finish=finish)
    assert audio and len(audio) < 2 * vc.SAMPLE_RATE * 2


# ---------------------------------------------------------------------- #
# Speech output pipeline (fake engine + fake player)
# ---------------------------------------------------------------------- #
class FakeTTS:
    name = "fake"

    def __init__(self):
        self.texts = []

    def synth(self, text, path, rate=1.0, volume=1.0):
        self.texts.append(text)
        with wave.open(path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(b"\0\0" * 1600)  # 0.1 s


@pytest.fixture
def voice(monkeypatch):
    played = []

    def fake_play(path, player, should_stop):
        played.append(path)
        end = time.time() + 0.15
        while time.time() < end:
            if should_stop():
                played.append("STOPPED")
                return
            time.sleep(0.01)

    monkeypatch.setattr(vc, "play_wav", fake_play)
    v = vc.VoiceChat()
    v.tts, v.player = FakeTTS(), "fake"
    v.played = played
    return v


def _wait(pred, timeout=5):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.02)
    return False


def test_streamed_speech_in_order_with_events(voice):
    events = []
    voice.set_callbacks(on_speaking_start=lambda: events.append("start"),
                        on_speaking_stop=lambda: events.append("stop"))
    assert voice.begin_speech()
    for chunk in ["First sentence. Sec", "ond one! **Third**", " part"]:
        voice.feed_speech(chunk)
    voice.end_speech()
    assert _wait(lambda: events == ["start", "stop"])
    assert voice.tts.texts == ["First sentence.", "Second one!", "Third part"]
    assert len(voice.played) == 3 and not voice.speaking


def test_stop_speaking_interrupts_and_drops_queue(voice):
    stops = []
    voice.set_callbacks(on_speaking_stop=lambda: stops.append(1))
    voice.speak("One. Two. Three. Four. Five.")
    assert _wait(lambda: voice.speaking)
    voice.stop_speaking()
    voice.feed_speech("Late chunk after stop. ")  # must be ignored
    assert _wait(lambda: stops and not voice.speaking)
    time.sleep(0.3)
    # synthesis may run ahead, but playback stops at once and nothing else is played
    assert voice.played[-1] == "STOPPED" and len(voice.played) == 2
    assert "Late chunk after stop." not in voice.tts.texts


def test_voice_reports_missing_pieces(monkeypatch):
    monkeypatch.setattr(vc, "detect_mic_backend", lambda: None)
    v = vc.VoiceChat()
    assert not v.can_listen and "microphone" in v.reason_unavailable


# ---------------------------------------------------------------------- #
# Persistence
# ---------------------------------------------------------------------- #
def test_settings_roundtrip_and_bad_values():
    s = UserSettings.load()
    assert s.theme == "system"
    s.theme, s.speech_rate = "light", 1.3
    s.save()
    assert UserSettings.load().theme == "light" and UserSettings.load().speech_rate == 1.3
    UserSettings.path().write_text('{"top_k": "7", "unknown": 1, "volume": "loud"}')
    loaded = UserSettings.load()
    assert loaded.top_k == 7 and loaded.volume == 0.9  # bad value falls back to default


def test_conversation_store():
    store = ConversationStore()
    conv = Conversation(model="llama3.2")
    store.save(conv)
    assert store.list() == []  # empty chats are not saved
    conv.add("user", "What is the capital of France? " * 3)
    conv.add("assistant", "**Paris**", sources="atlas.pdf (p. 3)")
    store.save(conv)
    items = store.list()
    assert len(items) == 1 and items[0]["title"].endswith("…")
    loaded = store.load(conv.id)
    assert loaded.history() == [{"role": "user", "content": conv.messages[0]["content"]},
                                {"role": "assistant", "content": "**Paris**"}]
    md = loaded.to_markdown()
    assert "**Paris**" in md and "atlas.pdf (p. 3)" in md
    store.rename(conv.id, "Geography")
    assert store.list()[0]["title"] == "Geography"
    store.delete(conv.id)
    assert store.list() == []


def test_make_title():
    assert make_title("  hello\n world ") == "hello world"


# ---------------------------------------------------------------------- #
# Markdown
# ---------------------------------------------------------------------- #
def test_markdown_parsing():
    segs = parse_markdown("# Title\nSome **bold**, *it* and `x` [site](http://a.b)\n"
                          "- item\n1. first\n```\ncode\n```\n| a | b |\n|---|---|\n| 1 | 2 |")
    tags = {t: tg for t, tg, _ in segs}
    assert tags["Title"] == ("h1",) and tags["bold"] == ("bold",) and tags["it"] == ("italic",)
    assert tags["x"] == ("code",) and tags["code\n"] == ("codeblock",)
    assert any(h == "http://a.b" for _, _, h in segs)
    plain = to_plain_text("- item\n1. first\n| a | b |\n|---|---|")
    assert "•  item" in plain and "1.  first" in plain and "a  │  b" in plain and "---" not in plain


def test_markdown_unclosed_code_block_while_streaming():
    assert parse_markdown("text\n```py\nprint(1)")[-1] == ("print(1)\n", ("codeblock",), None)


# ---------------------------------------------------------------------- #
# Web UI
# ---------------------------------------------------------------------- #
@pytest.fixture
def web(monkeypatch):
    pytest.importorskip("gradio")
    pytest.importorskip("chromadb")
    from langchain_core.embeddings import DeterministicFakeEmbedding
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    import web_app
    from universal_chatbot import UniversalChatbot

    def fake_setup(self, model_name=None):
        self.llm = FakeListChatModel(responses=["hi there", "second", "third", "fourth"])
        self.embedding_function = DeterministicFakeEmbedding(size=32)
        return True

    monkeypatch.setattr(UniversalChatbot, "setup_local_models", fake_setup)
    monkeypatch.setattr(UniversalChatbot, "list_ollama_models", lambda self: ["llama3.2:latest"])
    app = web_app.WebApp(voice=None)
    app.voice = None
    return web_app, app


def test_web_interface_builds_and_chats(web):
    web_app, app = web
    assert app.create_interface() is not None
    outputs = list(app.chat("hello"))
    assert outputs[-1][0][-1] == {"role": "assistant", "content": "hi there"}
    assert len(app.store.list()) == 1  # chat saved

    ok, msg = app.set_mode(web_app.MODE_DOCS)
    assert not ok and "Load a document" in msg and app.chat_mode == "general"

    ok, status = app.upload_files([str(ROOT / "README.md")])
    assert ok and status.startswith("Loaded") and app.chat_mode == "pdf"
    assert "README.md" in app.banner_text()
    final = list(app.chat("what is this?"))[-1][0][-1]["content"]
    assert "Sources: README.md" in final


def test_web_regenerate_new_chat_and_export(web):
    _, app = web
    list(app.chat("hello"))
    out = list(app.regenerate())[-1][0]
    assert [m["content"] for m in out] == ["hello", "second"]
    assert len(app.chatbot.history) == 2

    path = app.export_path()
    assert Path(path).read_text().count("hello") >= 1

    conv_id = app.conv.id
    assert app.new_chat() == [] and app.chatbot.history == []
    reopened = app.open_chat(conv_id)
    assert [m["content"] for m in reopened] == ["hello", "second"]
    assert len(app.chatbot.history) == 2


def test_web_stop(web, monkeypatch):
    _, app = web
    gen = app.chat("hello")
    next(gen)
    next(gen)  # streaming started
    app.stop()
    last = list(gen)[-1][0][-1]["content"]
    assert "[stopped]" in last


# ---------------------------------------------------------------------- #
# System theme
# ---------------------------------------------------------------------- #
def test_system_theme_parsing_and_palette():
    import system_theme as st
    css = """@define-color theme_fg_color #F7F7F7;
@define-color theme_bg_color #2c2c2c;
@define-color theme_base_color #272727;
@define-color accent_color #637769;
/* Sidebar */ .sidebar { background-color: #2a2a2a; }
headerbar { background: #131313 linear-gradient(to top, #222222, #222222); }
link { color: #91a996; }"""
    colors = st.parse_gtk_colors(css)
    assert colors["sidebar"] == "#2a2a2a" and colors["headerbar"] == "#222222"
    look = st.SystemAppearance(dark=True, accent=colors["accent_color"], gtk=colors)
    pal = st.build_palette(look)
    import chatgpt_ui
    assert set(chatgpt_ui.THEMES["dark"]) <= set(pal)  # every colour the UI needs
    assert pal["bg"] == "#2c2c2c" and pal["highlight"] == "#637769"
    assert st.contrast(pal["chat_bg"], pal["text"]) >= 4.5
    assert st.contrast(pal["button"], pal["button_text"]) >= 3
    light = st.build_palette(st.SystemAppearance(dark=False, accent="#3584e4"))
    assert st.luminance(light["chat_bg"]) > 0.8 and st.contrast(light["chat_bg"], light["text"]) > 7


def test_markdown_setext_headings_and_tables():
    segs = parse_markdown("Title\n=====\n\n| **A** | B |\n|---|---|\n| 1 | 2 |")
    assert segs[0] == ("Title", ("h1",), None)
    header = [(t, tg) for t, tg, _ in segs if "th" in tg and t.strip()]
    assert [t for t, _ in header] == ["A", "B"] and "bold" in header[0][1]


def test_saturated_microphone_is_reported():
    loud = struct.pack(f"<{vc.FRAME_SAMPLES}h", *([32767, -32768] * (vc.FRAME_SAMPLES // 2)))
    with pytest.raises(vc.MicTooLoudError):
        record_utterance(iter([loud] * 50), cancel=threading.Event(), finish=threading.Event())
    # a constant DC offset is not sound
    assert vc.frame_rms(struct.pack(f"<{vc.FRAME_SAMPLES}h", *([12000] * vc.FRAME_SAMPLES))) == 0


def test_symbolic_icons_are_whitened_for_tinting():
    from ui_kit import ICONS, IconTheme, _whiten_svg
    svg = '<svg xmlns="x"><path fill="#2e3436" d="M0"/><path style="fill:#bebebe;opacity:.3"/></svg>'
    out = _whiten_svg(svg)
    assert "#2e3436" not in out and "#bebebe" not in out and out.count("#ffffff") == 3
    assert all(glyph for _, glyph in ICONS.values())  # every icon has a text fallback
    assert IconTheme.glyph("mic") == "🎤"


def test_mic_startup_blip_is_skipped_but_dead_or_pinned_input_is_reported():
    pinned = struct.pack(f"<{vc.FRAME_SAMPLES}h", *([32767] * vc.FRAME_SAMPLES))
    silent = b"\0\0" * vc.FRAME_SAMPLES
    # 0.4 s of pinned start-up frames, then normal speech: works
    frames = [pinned] * 13 + [_frame(50)] * 15 + [_frame(5000)] * 30 + [_frame(50)] * 60
    assert record_utterance(iter(frames), cancel=threading.Event(), finish=threading.Event(),
                            end_silence=0.6)
    with pytest.raises(vc.MicTooLoudError):  # pinned for good: saturated input
        record_utterance(iter([pinned] * 100), cancel=threading.Event(), finish=threading.Event())
    with pytest.raises(vc.NoSpeechError, match="no sound"):  # dead / muted input
        record_utterance(iter([silent] * 100), cancel=threading.Event(), finish=threading.Event())


def test_web_theme_css_uses_both_palettes_and_icons():
    import system_theme as st
    import web_theme
    dark = st.SystemAppearance(dark=True, accent="#637769", button_radius=6, card_radius=12)
    light = st.SystemAppearance(dark=False, accent="#657b69", button_radius=6, card_radius=12)
    css = web_theme.build_css({"dark": dark, "light": light, "system": dark})
    assert "body.dark" in css and "body:not(.dark)" in css
    assert st.build_palette(dark)["chat_bg"] in css and st.build_palette(light)["chat_bg"] in css
    assert "--mi-r: 6px" in css and "--mi-rc: 12px" in css
    assert ".mi-i-mic::before" in css and ".mi-i-send::before" in css
    assert "fonts.googleapis" not in css  # offline: local fonts only
    html = web_theme.theme_html({"dark": dark, "light": light, "system": dark})
    assert html.startswith('<style id="mi-style">') and 'data-dark="1"' in html


def test_web_theme_follows_desktop_changes(web, monkeypatch):
    _, app = web
    import system_theme
    import web_theme
    app.create_interface()
    fp = {"v": "a"}
    monkeypatch.setattr(system_theme, "fingerprint", lambda: fp["v"])
    monkeypatch.setattr(web_theme, "theme_html", lambda: "<style>new</style>")
    app._theme_fp = "a"
    assert "value" not in app.theme_tick()  # unchanged: no update
    fp["v"] = "b"
    assert app.theme_tick()["value"] == "<style>new</style>"


def test_web_voice_recording_is_transcribed(web, monkeypatch, tmp_path):
    import base64
    _, app = web

    class FakeSTT:
        available = True
        def transcribe_file(self, path):
            assert Path(path).read_bytes().startswith(b"RIFF")
            return " hello there "

    class FakeVoice:
        stt = FakeSTT()
        tts = None
    app.voice = FakeVoice()
    data = base64.b64encode(b"RIFF" + b"\0" * 40).decode()
    assert app.transcribe_b64(data) == "hello there"
    assert app.transcribe_b64("") == ""


def test_web_chat_menu_rename_and_delete(web):
    import json
    _, app = web
    list(app.chat("first chat"))
    first = app.conv.id
    app.new_chat()
    list(app.chat("second chat"))
    second = app.conv.id

    app.chat_action(json.dumps({"action": "rename", "id": first, "title": "Renamed"}))
    titles = {c["id"]: c["title"] for c in app.store.list()}
    assert titles[first] == "Renamed" and app.conv.id == second  # other chat stays open

    app.chat_action(json.dumps({"action": "rename", "id": second, "title": "Current"}))
    assert app.conv.title == "Current"

    app.chat_action(json.dumps({"action": "delete", "id": first}))
    assert [c["id"] for c in app.store.list()] == [second] and app.conv.id == second
    app.chat_action(json.dumps({"action": "delete", "id": second}))
    assert app.store.list() == [] and app.conv.messages == []
    app.chat_action("not json")  # ignored
