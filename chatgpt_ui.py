#!/usr/bin/env python3
"""
MiniLLM desktop app — a clean, ChatGPT-style chat window built with tkinter.

Highlights
  • Streaming answers rendered as Markdown (code blocks, lists, tables, links)
  • Saved conversations in the sidebar (rename / delete / export to Markdown)
  • Document chat over PDF / TXT / Markdown files and folders, with cited sources
  • Voice: push-to-talk (F2) with live level meter, natural Piper voices, replies spoken
    while they stream, and a hands-free conversation mode
  • Stop / regenerate / copy / read-aloud, light & dark themes, settings dialog
"""

import copy
import datetime
import logging
import os
import sys
import threading
import tkinter as tk
import tkinter.font as tkfont
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app_state import Conversation, ConversationStore, UserSettings
from markdown_render import MarkdownText
from universal_chatbot import Settings, UniversalChatbot, setup_logging
import system_theme
from ui_kit import (ICONS, ChoiceButton, Dropdown, IconTheme, NumberBox, RoundButton,
                    RoundedFrame, Slider, app_icon, bind_tree)
from voice_chat import PIPER_VOICES, WHISPER_MODELS, VoiceChat

logger = logging.getLogger("minillm.ui")

THEMES = {
    "dark": {
        "bg": "#09090b", "sidebar": "#111113", "sidebar_hover": "#1f1f23",
        "sidebar_active": "#27272a", "chat_bg": "#09090b", "user_bubble": "#27272a",
        "text": "#fafafa", "text_dim": "#a1a1aa", "muted": "#71717a",
        "input_bg": "#18181b", "border": "#27272a", "button": "#fafafa",
        "button_text": "#09090b", "button_hover": "#d4d4d8", "highlight": "#3b82f6",
        "link": "#60a5fa", "code_bg": "#18181b", "code_fg": "#e4e4e7",
        "danger": "#ef4444", "success": "#22c55e", "warning": "#f59e0b",
        "listen": "#2563eb", "speak": "#16a34a", "meter_bg": "#27272a",
        "chip": "#18181b", "chip_hover": "#27272a", "select_bg": "#3b82f6",
        "select_fg": "#ffffff", "tooltip_bg": "#fafafa", "tooltip_fg": "#09090b",
    },
    "light": {
        "bg": "#ffffff", "sidebar": "#f4f4f5", "sidebar_hover": "#e4e4e7",
        "sidebar_active": "#d4d4d8", "chat_bg": "#ffffff", "user_bubble": "#f4f4f5",
        "text": "#18181b", "text_dim": "#52525b", "muted": "#71717a",
        "input_bg": "#ffffff", "border": "#d4d4d8", "button": "#18181b",
        "button_text": "#fafafa", "button_hover": "#3f3f46", "highlight": "#2563eb",
        "link": "#2563eb", "code_bg": "#f4f4f5", "code_fg": "#18181b",
        "danger": "#dc2626", "success": "#16a34a", "warning": "#d97706",
        "listen": "#2563eb", "speak": "#16a34a", "meter_bg": "#e4e4e7",
        "chip": "#f4f4f5", "chip_hover": "#e4e4e7", "select_bg": "#2563eb",
        "select_fg": "#ffffff", "tooltip_bg": "#18181b", "tooltip_fg": "#fafafa",
    },
}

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
APP_ICON = Path(__file__).resolve().parent / "assets" / "minillm.png"
LANGUAGES = ["auto", "en", "de", "fr", "es", "it", "pt", "nl", "hi", "ja", "zh"]
COLUMN_MAX = 860


class Tooltip:
    """Small hover tooltip."""

    def __init__(self, widget, text_fn, ui):
        self.widget, self.text_fn, self.ui = widget, text_fn, ui
        self.tip = None
        self._after = None
        bind_tree(widget, "<Enter>", self._schedule)
        bind_tree(widget, "<Leave>", self._hide)
        bind_tree(widget, "<ButtonPress>", self._hide)

    def _schedule(self, _e=None):
        if self._after is None and self.tip is None:
            self._after = self.widget.after(450, self._show)

    def _show(self):
        self._after = None
        text = self.text_fn() if callable(self.text_fn) else self.text_fn
        if not text or not self.widget.winfo_exists():
            return
        c = self.ui.colors
        self.tip = tk.Toplevel(self.widget)
        self.tip.wm_overrideredirect(True)
        x = self.widget.winfo_rootx() + 10
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 6
        self.tip.wm_geometry(f"+{x}+{y}")
        tk.Label(self.tip, text=text, bg=c["tooltip_bg"], fg=c["tooltip_fg"], padx=8, pady=4,
                 font=(self.ui.font, 9), justify="left", wraplength=320).pack()

    def _hide(self, _e=None):
        if self._after:
            self.widget.after_cancel(self._after)
            self._after = None
        if self.tip:
            self.tip.destroy()
            self.tip = None


class AssistantView:
    """One assistant message: avatar, Markdown body, sources and action links."""

    DOTS = ["●  ○  ○", "○  ●  ○", "○  ○  ●"]

    def __init__(self, ui, text="", sources="", time="", streaming=False):
        self.ui = ui
        c = ui.colors
        self.text = text
        self._render_pending = False
        self._dot = 0

        self.frame = tk.Frame(ui.column, bg=c["chat_bg"])
        self.frame.pack(fill="x", pady=(4, 14))
        avatar = ui.avatar(30)
        tk.Label(self.frame, image=avatar, text="" if avatar else "🤖", bg=c["chat_bg"],
                 font=(ui.font, 15)).pack(side="left", anchor="n", padx=(0, 12), pady=(2, 0))
        self.body = tk.Frame(self.frame, bg=c["chat_bg"])
        self.body.pack(side="left", fill="x", expand=True)
        self.header = tk.Label(self.body, text=f"MiniLLM  ·  {time}" if time else "MiniLLM",
                               bg=c["chat_bg"], fg=c["muted"], font=(ui.font, 9, "bold"))
        self.header.pack(anchor="w", pady=(2, 2))

        self.md = MarkdownText(self.body, c, ui.font, ui.mono, size=ui.base_size)
        self.typing = None
        if streaming:
            self.typing = tk.Label(self.body, text=self.DOTS[0], bg=c["chat_bg"],
                                   fg=c["text_dim"], font=(ui.font, 11))
            self.typing.pack(anchor="w")
            self._animate()
        else:
            self.md.pack(fill="x")
            self.md.set_markdown(text)

        att = ui.icon("attachment", c["muted"], small=True)
        self.sources_lbl = tk.Label(self.body, bg=c["chat_bg"], fg=c["muted"], justify="left",
                                    font=(ui.font, 9), anchor="w", image=att or "",
                                    compound="left")
        self._sources_prefix = "  Sources: " if att else "📎 Sources: "
        self.actions = tk.Frame(self.body, bg=c["chat_bg"])
        ui.link_button(self.actions, "Copy", self.copy, icon="copy").pack(
            side="left", padx=(0, 6))
        if ui.voice.can_speak:
            ui.link_button(self.actions, "Read aloud", lambda: ui.read_aloud(self.text),
                           icon="speaker").pack(side="left", padx=(0, 6))
        self.regen_btn = ui.link_button(self.actions, "Regenerate", ui.regenerate,
                                        icon="regenerate")
        if not streaming:
            self.finalize(text, sources)

    def _animate(self):
        if self.typing is None or not self.typing.winfo_exists():
            return
        self._dot = (self._dot + 1) % 3
        self.typing.configure(text=self.DOTS[self._dot])
        self.typing.after(300, self._animate)

    def _first_content(self):
        if self.typing is not None:
            self.typing.destroy()
            self.typing = None
            self.md.pack(fill="x")

    def append(self, chunk):
        self.text += chunk
        if not self._render_pending:
            self._render_pending = True
            self.frame.after(60, self._render)

    def _render(self):
        self._render_pending = False
        if not self.frame.winfo_exists():
            return
        self._first_content()
        follow = self.ui.near_bottom()
        self.md.set_markdown(self.text)
        if follow:
            self.ui.scroll_to_bottom()

    def finalize(self, text, sources=""):
        self.text = text
        self._first_content()
        self.md.set_markdown(text or "_(empty response)_")
        if sources:
            self.sources_lbl.configure(text=f"{self._sources_prefix}{sources}",
                                       wraplength=self.ui.column_width() - 60)
            self.sources_lbl.pack(anchor="w", pady=(6, 0))
        self.actions.pack(anchor="w", pady=(6, 0))

    def show_regenerate(self, show):
        if show:
            self.regen_btn.pack(side="left")
        else:
            self.regen_btn.pack_forget()

    def copy(self):
        self.ui.root.clipboard_clear()
        self.ui.root.clipboard_append(self.text)
        self.ui.flash_status("Copied to clipboard")


class UserView:
    def __init__(self, ui, text, time=""):
        c = ui.colors
        self.text = text
        self.frame = tk.Frame(ui.column, bg=c["chat_bg"])
        self.frame.pack(fill="x", pady=(10, 4))
        self.bubble = RoundedFrame(self.frame, fill=c["user_bubble"], radius=ui.card_radius)
        self.bubble.pack(anchor="e")
        self.label = tk.Label(self.bubble.inner, text=text, bg=c["user_bubble"], fg=c["text"],
                              font=(ui.font, ui.base_size), justify="left", padx=16, pady=10,
                              wraplength=ui.user_wrap())
        self.label.pack()
        if time:
            tk.Label(self.frame, text=time, bg=c["chat_bg"], fg=c["muted"],
                     font=(ui.font, 8)).pack(anchor="e", pady=(2, 0))
        menu = tk.Menu(self.frame, tearoff=0, bg=c["input_bg"], fg=c["text"],
                                activebackground=c["select_bg"], activeforeground=c["select_fg"], bd=0)
        menu.add_command(label="Copy", command=lambda: ui.copy_text(text))
        menu.add_command(label="Edit & resend", command=lambda: ui.set_input(text))
        self.label.bind("<Button-3>", lambda e: menu.tk_popup(e.x_root, e.y_root))
        self.label.bind("<Double-Button-1>", lambda e: ui.set_input(text))


class ChatGPTUI:
    def __init__(self):
        self.prefs = UserSettings.load()
        self.store = ConversationStore()

        settings = Settings()
        if self.prefs.model:
            settings.ollama_model = self.prefs.model
        settings.temperature = self.prefs.temperature
        settings.top_k = self.prefs.top_k
        settings.history_messages = self.prefs.history_messages
        self.chatbot = UniversalChatbot(settings)
        self.voice = VoiceChat(self.prefs)
        if self.voice.can_listen:
            self.voice.stt.preload()

        self.conv = Conversation(model=self.chatbot.ollama_model)
        self.chat_mode = "general"
        self.busy = False
        self.model_ready = False
        self.models = []
        self.stop_event = None
        self.views = []  # (role, view) in display order
        self.empty_state = None
        self._relisten_after_speech = False
        self._relisten_token = 0
        self._status_after = None
        self._voice_bar_after = None

        self.root = tk.Tk()
        self.root.title("MiniLLM")
        self.root.minsize(860, 600)
        self.root.update_idletasks()
        self._initial_geometry = True
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        icon = Path(__file__).resolve().parent / "assets" / "minillm.png"
        if icon.exists():
            try:
                self._icon = tk.PhotoImage(file=str(icon))
                self.root.iconphoto(True, self._icon)
            except tk.TclError:
                pass
        self.system = system_theme.detect()
        self.system_palette = system_theme.build_palette(self.system)
        logger.info(f"System appearance: {self.system.describe()}")
        self._pick_fonts()
        self._load_icons()
        if self._initial_geometry:  # bigger desktop text needs a bigger window
            grow = max(1.0, min(self.system.text_scale if self.follows_system else 1.0, 1.5))
            sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
            w = min(int(1180 * grow ** 0.6), sw - 80)
            h = min(int(800 * grow ** 0.4), sh - 100)
            self.root.geometry(f"{w}x{h}+{max(0, (sw - w) // 2)}+{max(0, (sh - h) // 3)}")
        self._theme_watcher = system_theme.watch(lambda: self.ui(self.on_system_theme_changed))
        self._theme_change_pending = False

        self.build_ui()
        self.bind_shortcuts()
        self.voice.set_callbacks(
            on_listening_start=lambda: self.ui(self.on_listening_start),
            on_listening_stop=lambda: self.ui(self.on_listening_stop),
            on_level=lambda lv: self.ui(self.on_level, lv),
            on_transcribing=lambda: self.ui(self.on_transcribing),
            on_speech_recognized=lambda t: self.ui(self.on_speech_recognized, t),
            on_speaking_start=lambda: self.ui(self.on_speaking_start),
            on_speaking_stop=lambda: self.ui(self.on_speaking_stop),
            on_error=lambda m: self.ui(self.on_voice_error, m),
        )
        threading.Thread(target=self.initialize_chatbot, daemon=True).start()

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def ui(self, fn, *args):
        """Run fn on the Tk main thread (safe from worker threads)."""
        try:
            self.root.after(0, lambda: fn(*args))
        except (RuntimeError, tk.TclError):
            pass  # window closed

    @property
    def follows_system(self) -> bool:
        return self.prefs.theme == "system"

    def _pick_fonts(self):
        """Use the desktop's fonts and text size when following the system theme."""
        families = set(tkfont.families(self.root))
        sysfont = self.system.font_family if self.follows_system else ""
        sysmono = self.system.mono_family if self.follows_system else ""
        self.font = next((f for f in (sysfont, "Segoe UI", "Inter", "SF Pro Text",
                                      "Helvetica Neue", "Ubuntu", "Cantarell", "Noto Sans",
                                      "DejaVu Sans") if f and f in families), "TkDefaultFont")
        def monospaced(f):  # some desktops set a proportional "monospace" font
            return f in families and tkfont.Font(root=self.root, family=f).metrics("fixed")
        self.mono = next((f for f in (sysmono, "Ubuntu Sans Mono", "Cascadia Code",
                                      "JetBrains Mono", "Fira Code", "Consolas", "Menlo",
                                      "Ubuntu Mono", "DejaVu Sans Mono")
                          if f and monospaced(f)), "TkFixedFont")
        self.base_size = 11
        # GNOME's "Large text" / text scaling factor: Tk ignores it, so apply it ourselves.
        if not hasattr(self, "_tk_scaling"):
            self._tk_scaling = float(self.root.tk.call("tk", "scaling"))
        scale = self.system.text_scale if self.follows_system else 1.0
        self.root.tk.call("tk", "scaling", self._tk_scaling * max(0.8, min(scale, 2.5)))

    def _load_icons(self):
        """Icons from the desktop's icon theme, sized to match the text scale."""
        scale = self.system.text_scale if self.follows_system else 1.0
        scale = max(1.0, min(scale, 1.6))
        self.icon_px = round(16 * scale)
        self.icon_small_px = round(14 * scale)
        self.button_radius = self.system.button_radius
        self.card_radius = self.system.card_radius
        self.icons = IconTheme(self.root, self.system.icon_theme)
        try:
            self.icons.prepare(ICONS, (self.icon_px, self.icon_small_px))
        except Exception as e:  # icons are a nicety; never fail on them
            logger.warning(f"Icon theme unavailable: {e}")
            self.icons.available = False
        self._avatars = {}

    def icon(self, role, color, small=False):
        return self.icons.get(role, color, self.icon_small_px if small else self.icon_px)

    def avatar(self, size):
        if size not in self._avatars:
            self._avatars[size] = app_icon(self.root, APP_ICON, size)
        return self._avatars[size]

    @property
    def colors(self):
        if self.follows_system:
            return self.system_palette
        return THEMES.get(self.prefs.theme, THEMES["dark"])

    def on_system_theme_changed(self):
        """The desktop's theme, accent, font or text size changed: follow it."""
        if self._theme_change_pending:
            return
        self._theme_change_pending = True
        # gsettings reports several keys for one change; let them settle first.
        self.root.after(400, self._apply_system_theme)

    def _apply_system_theme(self):
        if self.busy:  # don't rebuild under a streaming reply
            self.root.after(1000, self._apply_system_theme)
            return
        self._theme_change_pending = False
        self.system = system_theme.detect()
        self.system_palette = system_theme.build_palette(self.system)
        logger.info(f"System appearance changed: {self.system.describe()}")
        if self.follows_system:
            self._pick_fonts()
            self._load_icons()
            self.build_ui()

    def link_button(self, parent, text, command, size=9, icon=None):
        """A small flat, rounded text button (message actions, Unload, Cancel…)."""
        c = self.colors
        return RoundButton(parent, self.icons, text=text, icon=icon, command=command,
                           fill=parent.cget("bg"), hover=c["chip_hover"], fg=c["muted"],
                           muted=c["muted"], font=(self.font, size), radius=self.button_radius,
                           icon_size=self.icon_small_px, padx=6, pady=2)

    def flat_button(self, parent, text, command, bg=None, fg=None, hover=None, size=10,
                    anchor="w", padx=12, pady=7, bold=False, icon=None, stretch=None,
                    border=None, radius=None, compound="left"):
        """A rounded button in the theme's style (GTK-like corner radius)."""
        c = self.colors
        return RoundButton(parent, self.icons, text=text, icon=icon, command=command,
                           fill=bg or parent.cget("bg"), hover=hover or c["sidebar_hover"],
                           fg=fg or c["text"], muted=c["muted"],
                           font=(self.font, size, "bold" if bold else "normal"),
                           radius=self.button_radius if radius is None else radius,
                           icon_size=self.icon_px, padx=padx, pady=pady, anchor=anchor,
                           stretch=(anchor == "w") if stretch is None else stretch,
                           border=border, compound=compound)

    def icon_button(self, parent, icon, command, hover=None, fg=None, bg=None, pad=4):
        """A round, icon-only button."""
        c = self.colors
        return RoundButton(parent, self.icons, icon=icon, command=command,
                           fill=bg or parent.cget("bg"), hover=hover or c["chip_hover"],
                           fg=fg or c["text"], muted=c["muted"], font=(self.font, 12),
                           radius=99, icon_size=self.icon_px, padx=pad, pady=pad)

    def set_btn_bg(self, btn, bg):
        btn.set_fill(bg)

    def set_btn_enabled(self, btn, enabled):
        btn.set_enabled(enabled)

    def copy_text(self, text):
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.flash_status("Copied to clipboard")

    # ------------------------------------------------------------------ #
    # Layout
    # ------------------------------------------------------------------ #
    def build_ui(self):
        """(Re)build every widget from the current theme and state."""
        for child in self.root.winfo_children():
            child.destroy()
        c = self.colors
        self.root.configure(bg=c["bg"])
        self._style_ttk()

        self.main = tk.Frame(self.root, bg=c["bg"])
        self.main.pack(fill="both", expand=True)
        self.build_sidebar()
        tk.Frame(self.main, bg=c["border"], width=1).pack(side="left", fill="y")
        self.build_chat_area()

        self.refresh_conversation_list()
        self.render_conversation()
        self.update_mode_buttons()
        self.update_doc_banner()
        self.update_model_combo()
        self.update_toggle_chips()
        self.update_status()

    def _style_ttk(self):
        c = self.colors
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("M.TCombobox", fieldbackground=c["input_bg"], background=c["input_bg"],
                        foreground=c["text"], arrowcolor=c["text_dim"], bordercolor=c["border"],
                        lightcolor=c["border"], darkcolor=c["border"], padding=4)
        style.map("M.TCombobox", fieldbackground=[("readonly", c["input_bg"])],
                  foreground=[("readonly", c["text"])],
                  selectbackground=[("readonly", c["input_bg"])],
                  selectforeground=[("readonly", c["text"])])
        style.configure("M.Vertical.TScrollbar", background=c["sidebar_active"],
                        troughcolor=c["chat_bg"], bordercolor=c["chat_bg"],
                        arrowcolor=c["text_dim"], lightcolor=c["sidebar_active"],
                        darkcolor=c["sidebar_active"], gripcount=0)
        for kind in ("M.TRadiobutton", "M.TCheckbutton"):
            style.configure(kind, background=c["bg"], foreground=c["text"],
                            font=(self.font, 10), indicatorbackground=c["input_bg"],
                            indicatorforeground=c["select_fg"], indicatorsize=14,
                            upperbordercolor=c["border"], lowerbordercolor=c["border"],
                            focuscolor=c["bg"], padding=(0, 2))
            style.map(kind, background=[("active", c["bg"])],
                      indicatorbackground=[("selected", c["select_bg"]),
                                           ("active", c["chip_hover"])],
                      upperbordercolor=[("selected", c["select_bg"])],
                      lowerbordercolor=[("selected", c["select_bg"])])
        style.configure("M.Horizontal.TProgressbar", background=c["highlight"],
                        troughcolor=c["meter_bg"], bordercolor=c["meter_bg"])
        self.root.option_add("*TCombobox*Listbox.background", c["input_bg"])
        self.root.option_add("*TCombobox*Listbox.foreground", c["text"])
        self.root.option_add("*TCombobox*Listbox.selectBackground", c["select_bg"])
        self.root.option_add("*TCombobox*Listbox.selectForeground", c["select_fg"])
        self.root.option_add("*TCombobox*Listbox.font", (self.font, 10))
        self.root.option_add("*selectBackground", c["select_bg"])
        self.root.option_add("*selectForeground", c["select_fg"])

    def build_sidebar(self):
        c = self.colors
        side = tk.Frame(self.main, bg=c["sidebar"], width=260)
        side.pack(side="left", fill="y")
        side.pack_propagate(False)
        inner = tk.Frame(side, bg=c["sidebar"])
        inner.pack(fill="both", expand=True, padx=10, pady=12)

        logo = self.avatar(26)
        tk.Label(inner, text=("  MiniLLM" if logo else "🤖  MiniLLM"), image=logo or "",
                 compound="left", bg=c["sidebar"], fg=c["text"],
                 font=(self.font, 13, "bold"), anchor="w").pack(fill="x", padx=4, pady=(0, 10))
        new_btn = self.flat_button(inner, "New chat", self.new_chat, bg=c["button"],
                                   fg=c["button_text"], hover=c["button_hover"], bold=True,
                                   anchor="center", pady=7, icon="new", stretch=True)
        new_btn.pack(fill="x", pady=(0, 14))
        Tooltip(new_btn, "Ctrl+N", self)

        # Bottom area first so it stays visible.
        bottom = tk.Frame(inner, bg=c["sidebar"])
        bottom.pack(side="bottom", fill="x")
        tk.Frame(bottom, bg=c["border"], height=1).pack(fill="x", pady=(0, 8))
        status_row = tk.Frame(bottom, bg=c["sidebar"])
        status_row.pack(fill="x")
        self.status_dot = tk.Label(status_row, text="●", bg=c["sidebar"], fg=c["warning"],
                                   font=(self.font, 10))
        self.status_dot.pack(side="left", padx=(4, 6))
        self.status_label = tk.Label(status_row, text="Connecting to Ollama…", bg=c["sidebar"],
                                     fg=c["text_dim"], font=(self.font, 9), anchor="w",
                                     justify="left", wraplength=200)
        self.status_label.pack(side="left", fill="x", expand=True)
        settings_btn = self.flat_button(bottom, "Settings", self.open_settings, size=10,
                                        icon="settings")
        settings_btn.pack(fill="x", pady=(8, 0))
        Tooltip(settings_btn, "Ctrl+,", self)

        # Documents
        docs = tk.Frame(inner, bg=c["sidebar"])
        docs.pack(side="bottom", fill="x", pady=(8, 8))
        tk.Label(docs, text="DOCUMENTS", bg=c["sidebar"], fg=c["muted"],
                 font=(self.font, 8, "bold"), anchor="w").pack(fill="x", padx=4, pady=(0, 4))
        self.open_file_btn = self.flat_button(docs, "Open file…", self.upload_pdf,
                                              icon="open-file")
        self.open_file_btn.pack(fill="x")
        Tooltip(self.open_file_btn, "PDF, TXT or Markdown  (Ctrl+O)", self)
        self.open_dir_btn = self.flat_button(docs, "Open folder…", self.upload_directory,
                                             icon="open-folder")
        self.open_dir_btn.pack(fill="x")
        Tooltip(self.open_dir_btn, "Index every PDF/TXT/MD file in a folder  (Ctrl+Shift+O)", self)

        # Conversations
        tk.Label(inner, text="CHATS", bg=c["sidebar"], fg=c["muted"],
                 font=(self.font, 8, "bold"), anchor="w").pack(fill="x", padx=4, pady=(0, 4))
        # Saved chats: rounded rows like a GTK navigation sidebar.
        self.conv_canvas = tk.Canvas(inner, bg=c["sidebar"], highlightthickness=0, bd=0)
        self.conv_canvas.pack(fill="both", expand=True)
        self.conv_rows = tk.Frame(self.conv_canvas, bg=c["sidebar"])
        conv_win = self.conv_canvas.create_window(0, 0, window=self.conv_rows, anchor="nw")
        self.conv_canvas.bind("<Configure>", lambda e: self.conv_canvas.itemconfigure(
            conv_win, width=e.width))
        self.conv_rows.bind("<Configure>", lambda e: self.conv_canvas.configure(
            scrollregion=self.conv_canvas.bbox("all")))
        self.conv_menu = tk.Menu(self.root, tearoff=0, bg=c["input_bg"], fg=c["text"],
                                activebackground=c["select_bg"], activeforeground=c["select_fg"], bd=0)
        self.conv_menu.add_command(label="Rename…", command=self.rename_conversation)
        self.conv_menu.add_command(label="Export to Markdown…", command=self.export_chat)
        self.conv_menu.add_separator()
        self.conv_menu.add_command(label="Delete", command=self.delete_conversation)
        self._conv_ids = []
        self._menu_conv_id = None

    def build_chat_area(self):
        c = self.colors
        area = tk.Frame(self.main, bg=c["chat_bg"])
        area.pack(side="left", fill="both", expand=True)

        # Header
        header = tk.Frame(area, bg=c["chat_bg"])
        header.pack(fill="x", padx=16, pady=(10, 6))
        seg_box = RoundedFrame(header, fill=c["input_bg"], border=c["border"],
                               radius=self.button_radius + 3, padx=3, pady=3)
        seg_box.pack(side="left")
        seg = seg_box.inner
        self.general_btn = self.flat_button(seg, "Chat", lambda: self.set_mode("general"),
                                            anchor="center", pady=4, padx=10,
                                            hover=c["chip_hover"], icon="chat", stretch=False)
        self.general_btn.pack(side="left")
        self.pdf_btn = self.flat_button(seg, "Documents", lambda: self.set_mode("pdf"),
                                        anchor="center", pady=4, padx=10,
                                        hover=c["chip_hover"], icon="documents", stretch=False)
        self.pdf_btn.pack(side="left", padx=(2, 0))
        Tooltip(self.pdf_btn, lambda: None if self.chatbot.pdf_loaded
                else "Open a file or folder first", self)

        right = tk.Frame(header, bg=c["chat_bg"])
        right.pack(side="right")
        for icon, cmd, tip in (("settings", self.open_settings, "Settings (Ctrl+,)"),
                               ("theme", self.toggle_theme,
                                "Theme: system → dark → light (Ctrl+T)"),
                               ("export", self.export_chat, "Export chat to Markdown (Ctrl+E)")):
            b = self.icon_button(right, icon, cmd)
            b.pack(side="right", padx=1)
            Tooltip(b, tip, self)
        self.handsfree_chip = self.flat_button(right, "Hands-free", self.toggle_hands_free,
                                               size=9, anchor="center", pady=5, padx=10,
                                               hover=c["chip_hover"], icon="hands-free",
                                               stretch=False, radius=99)
        self.handsfree_chip.pack(side="right", padx=4)
        Tooltip(self.handsfree_chip, "Talk back and forth: after each spoken reply, "
                                     "MiniLLM listens again automatically", self)
        self.autospeak_chip = self.flat_button(right, "Read replies", self.toggle_auto_speak,
                                               size=9, anchor="center", pady=5, padx=10,
                                               hover=c["chip_hover"], icon="speaker",
                                               stretch=False, radius=99)
        self.autospeak_chip.pack(side="right", padx=4)
        Tooltip(self.autospeak_chip, lambda: "Read every answer aloud — "
                + (self.voice.tts_description() if self.voice.can_speak
                   else "unavailable: " + self.voice.reason_unavailable), self)
        self.model_var = tk.StringVar(value=self.chatbot.ollama_model)
        # GTK-style drop-down button for the model
        self.model_btn = self.flat_button(right, self.chatbot.ollama_model, self.show_model_menu,
                                          bg=c["input_bg"], hover=c["chip_hover"],
                                          border=c["border"], size=10, anchor="center",
                                          pady=4, padx=10, icon="dropdown", stretch=False,
                                          compound="right")
        self.model_btn.pack(side="right", padx=(0, 8))
        self._chip_labels = {self.autospeak_chip: "Read replies",
                             self.handsfree_chip: "Hands-free"}
        self._header_parts = (seg_box, right)
        self._header_compact = False
        header.bind("<Configure>", self._fit_header, add="+")
        Tooltip(self.model_btn, "Choose the language model", self)
        self.model_menu = tk.Menu(self.root, tearoff=0, bg=c["input_bg"], fg=c["text"],
                                  activebackground=c["select_bg"],
                                  activeforeground=c["select_fg"], bd=0,
                                  font=(self.font, 10))
        tk.Frame(area, bg=c["border"], height=1).pack(fill="x")

        # Document banner
        self.doc_banner = tk.Frame(area, bg=c["input_bg"])
        doc_icon = self.icon("documents", c["text"], small=True)
        self.doc_banner_lbl = tk.Label(self.doc_banner, bg=c["input_bg"], fg=c["text"],
                                       font=(self.font, 9), anchor="w", image=doc_icon or "",
                                       compound="left")
        self._doc_prefix = "  " if doc_icon else "📄  "
        self.doc_banner_lbl.pack(side="left", padx=16, pady=6)
        unload = self.link_button(self.doc_banner, "Unload", self.unload_documents,
                                  icon="close")
        unload.pack(side="right", padx=12)

        # Input area (packed before messages so it never gets squeezed)
        bottom = tk.Frame(area, bg=c["chat_bg"])
        bottom.pack(side="bottom", fill="x")
        self.build_voice_bar(bottom)
        self.build_input(bottom)

        # Messages
        holder = tk.Frame(area, bg=c["chat_bg"])
        holder.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(holder, bg=c["chat_bg"], highlightthickness=0, bd=0)
        sb = ttk.Scrollbar(holder, orient="vertical", command=self.canvas.yview,
                           style="M.Vertical.TScrollbar")
        self.column = tk.Frame(self.canvas, bg=c["chat_bg"])
        self._col_win = self.canvas.create_window(0, 0, window=self.column, anchor="n")
        self.column.bind("<Configure>", lambda e: self.canvas.configure(
            scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", self._on_canvas_resize)
        self.canvas.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)

    def _fit_header(self, event):
        """Show the toggle chips as icons only when the header is too narrow."""
        seg_box, right = self._header_parts
        needed = seg_box.winfo_reqwidth() + right.winfo_reqwidth() + 24
        if not self._header_compact and needed > event.width:
            self._header_compact = True
            self._full_header_width = needed
            for chip in self._chip_labels:
                chip.set_text("")
        elif self._header_compact and event.width >= getattr(self, "_full_header_width", 0):
            self._header_compact = False
            for chip, text in self._chip_labels.items():
                chip.set_text(text)

    def build_input(self, parent):
        c = self.colors
        wrap = tk.Frame(parent, bg=c["chat_bg"])
        wrap.pack(fill="x", padx=24, pady=(4, 4))
        self.input_card = RoundedFrame(wrap, fill=c["input_bg"], border=c["border"],
                                       radius=self.card_radius, stretch=True, padx=4, pady=2)
        self.input_card.pack(fill="x")
        card = self.input_card.inner
        self.entry = tk.Text(card, height=1, wrap="word", bg=c["input_bg"],
                             fg=c["text"], font=(self.font, 12), relief="flat", bd=0,
                             highlightthickness=0, padx=14, pady=12, undo=True,
                             insertbackground=c["text"], selectbackground=c["select_bg"],
                             selectforeground=c["select_fg"], width=1)
        self.entry.bind("<Return>", self.on_enter_key)
        self.entry.bind("<KeyRelease>", self.on_key_release)
        self.entry.bind("<FocusIn>", lambda e: self.input_card.set_style(
            border=c["highlight"]))
        self.entry.bind("<FocusOut>", lambda e: self.input_card.set_style(
            border=c["border"]))
        self._placeholder = True
        self._show_placeholder()

        self.send_btn = self.icon_button(card, "send", self.on_send_button, bg=c["button"],
                                         fg=c["button_text"], hover=c["button_hover"], pad=5)
        self.send_btn.pack(side="right", padx=(4, 6), pady=6)
        Tooltip(self.send_btn, lambda: "Stop generating (Esc)" if self.busy else "Send (Enter)",
                self)

        self.mic_btn = self.icon_button(card, "mic", self.toggle_listening, pad=5)
        self.mic_btn.pack(side="right", padx=2, pady=6)
        Tooltip(self.mic_btn, lambda: ("Talk (F2) — stops automatically when you pause"
                                       if self.voice.can_listen
                                       else "Voice input unavailable: " + self.voice.reason_unavailable),
                self)
        # Pack the text box last so the buttons always keep their space.
        self.entry.pack(side="left", fill="both", expand=True)

        tk.Label(parent, text="Enter to send · Shift+Enter new line · F2 talk · Esc stop · "
                              "Ctrl+N new chat", bg=c["chat_bg"], fg=c["muted"],
                 font=(self.font, 8)).pack(pady=(0, 8))

    def build_voice_bar(self, parent):
        c = self.colors
        self.voice_bar = tk.Frame(parent, bg=c["chat_bg"])
        box = RoundedFrame(self.voice_bar, fill=c["input_bg"], border=c["border"],
                           radius=self.card_radius, stretch=True, padx=4, pady=2)
        box.pack(padx=24, pady=(4, 0), fill="x")
        inner = box.inner
        self.voice_icon = tk.Label(inner, text="", bg=c["input_bg"], fg=c["text"],
                                   font=(self.font, 13))
        self.voice_icon.pack(side="left", padx=(12, 6), pady=6)
        self.voice_msg = tk.Label(inner, text="", bg=c["input_bg"], fg=c["text"],
                                  font=(self.font, 10), anchor="w")
        self.voice_msg.pack(side="left")
        self.meter = tk.Canvas(inner, width=160, height=14, bg=c["input_bg"],
                               highlightthickness=0)
        self.meter.pack(side="left", padx=12)
        self._meter_bars = []
        for i in range(16):
            x = i * 10
            self._meter_bars.append(self.meter.create_rectangle(x, 4, x + 6, 10, width=0,
                                                                fill=c["meter_bg"]))
        self.voice_cancel = self.link_button(inner, "Cancel", self.stop_all, icon="close")
        self.voice_cancel.pack(side="right", padx=(6, 12))
        self.voice_done = self.link_button(inner, "Done", self.voice.finish_listening,
                                           icon="done")
        self.voice_done.pack(side="right", padx=6)

    # ------------------------------------------------------------------ #
    # Message column
    # ------------------------------------------------------------------ #
    def column_width(self):
        w = self.canvas.winfo_width()
        return max(400, min(COLUMN_MAX, w - 48))

    def user_wrap(self):
        return int(self.column_width() * 0.72)

    def _on_canvas_resize(self, event):
        width = max(400, min(COLUMN_MAX, event.width - 48))
        self.canvas.coords(self._col_win, event.width / 2, 0)
        self.canvas.itemconfigure(self._col_win, width=width)
        for role, view in self.views:
            if role == "user" and view.label.winfo_exists():
                view.label.configure(wraplength=int(width * 0.72))
            elif role == "assistant" and view.sources_lbl.winfo_exists():
                view.sources_lbl.configure(wraplength=width - 60)

    def near_bottom(self):
        return self.canvas.yview()[1] > 0.98

    def scroll_to_bottom(self):
        self.canvas.update_idletasks()
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        self.canvas.yview_moveto(1.0)

    def _on_mousewheel(self, event):
        if self._pointer_in_chat(event):
            target = self.canvas
        elif self._pointer_in(event, self.conv_canvas):
            target = self.conv_canvas
        else:
            return
        if getattr(event, "num", None) in (4, 5):
            step = -1 if event.num == 4 else 1
        else:
            step = -1 if event.delta > 0 else 1
            step *= max(1, abs(event.delta) // 120) if abs(event.delta) >= 120 else 1
        if target.yview() != (0.0, 1.0):
            target.yview_scroll(step * 2, "units")

    def _pointer_in(self, event, widget):
        try:
            w = self.root.winfo_containing(event.x_root, event.y_root)
        except (KeyError, tk.TclError):
            return False
        return w is not None and str(w).startswith(str(widget))

    def _pointer_in_chat(self, event):
        try:
            widget = self.root.winfo_containing(event.x_root, event.y_root)
        except (KeyError, tk.TclError):
            return False
        return widget is not None and str(widget).startswith(str(self.canvas))

    def clear_messages(self):
        for child in self.column.winfo_children():
            child.destroy()
        self.views = []
        self.empty_state = None

    def render_conversation(self):
        self.clear_messages()
        if not self.conv.messages:
            self.show_empty_state()
        for m in self.conv.messages:
            if m["role"] == "user":
                self.views.append(("user", UserView(self, m["content"], m.get("time", ""))))
            else:
                v = AssistantView(self, m["content"], m.get("sources", ""), m.get("time", ""))
                self.views.append(("assistant", v))
        self.update_regenerate()
        self.root.after(80, self.scroll_to_bottom)

    def show_empty_state(self):
        c = self.colors
        self.empty_state = tk.Frame(self.column, bg=c["chat_bg"])
        self.empty_state.pack(fill="x", pady=(70, 0))
        logo = self.avatar(76)
        tk.Label(self.empty_state, text="" if logo else "🤖", image=logo or "",
                 bg=c["chat_bg"], font=(self.font, 34)).pack()
        docs = self.chatbot.pdf_loaded and self.chat_mode == "pdf"
        title = "What would you like to know about your documents?" if docs \
            else "How can I help you today?"
        tk.Label(self.empty_state, text=title, bg=c["chat_bg"], fg=c["text"],
                 font=(self.font, 18, "bold")).pack(pady=(8, 4))
        tk.Label(self.empty_state, text=f"Running locally with {self.chatbot.ollama_model} · "
                                        "nothing leaves your computer",
                 bg=c["chat_bg"], fg=c["muted"], font=(self.font, 10)).pack(pady=(0, 22))
        grid = tk.Frame(self.empty_state, bg=c["chat_bg"])
        grid.pack()
        for i, (icon, label, prompt) in enumerate(DOC_SUGGESTIONS if docs
                                                   else GENERAL_SUGGESTIONS):
            card = RoundedFrame(grid, fill=c["chip"], border=c["border"],
                                radius=self.card_radius, stretch=True, cursor="hand2")
            card.grid(row=i // 2, column=i % 2, padx=6, pady=6, sticky="nsew")
            img = self.icon(icon, c["highlight"] if self.follows_system else c["text"])
            t = tk.Label(card.inner, text=("  " + label) if img else
                         f"{IconTheme.glyph(icon)}  {label}", image=img or "",
                         compound="left", bg=c["chip"], fg=c["text"], anchor="w",
                         font=(self.font, 10, "bold"), cursor="hand2")
            t.pack(fill="x", padx=14, pady=(12, 0))
            d = tk.Label(card.inner, text=prompt, bg=c["chip"], fg=c["muted"], anchor="w",
                         justify="left", wraplength=260, font=(self.font, 9), cursor="hand2")
            d.pack(fill="x", padx=14, pady=(4, 12))

            def leave(e, card=card):
                w = self.root.winfo_containing(e.x_root, e.y_root)
                if w is None or not str(w).startswith(str(card)):
                    card.set_style(fill=c["chip"])
            bind_tree(card, "<Button-1>", lambda e, p=prompt: self.send_message(p))
            bind_tree(card, "<Enter>", lambda e, card=card: card.set_style(fill=c["chip_hover"]))
            bind_tree(card, "<Leave>", leave)
        grid.grid_columnconfigure(0, weight=1, uniform="c")
        grid.grid_columnconfigure(1, weight=1, uniform="c")

    def update_regenerate(self):
        last_assistant = None
        for role, view in self.views:
            if role == "assistant":
                view.show_regenerate(False)
                last_assistant = view
        if last_assistant is not None and not self.busy and self.views[-1][0] == "assistant":
            last_assistant.show_regenerate(True)

    # ------------------------------------------------------------------ #
    # Status helpers
    # ------------------------------------------------------------------ #
    def update_status(self, text=None, state=None):
        """state: ready | busy | error"""
        c = self.colors
        if text is None:
            if self.busy:
                text, state = "Generating…", "busy"
            elif self.model_ready:
                text, state = f"Ready · {self.chatbot.ollama_model}", "ready"
            elif self.chatbot.last_error:
                text, state = self.chatbot.last_error, "error"
            else:
                text, state = "Connecting to Ollama…", "busy"
        color = {"ready": c["success"], "busy": c["warning"], "error": c["danger"]}.get(
            state, c["muted"])
        self.status_label.configure(text=text)
        self.status_dot.configure(fg=color)

    def flash_status(self, text):
        self.update_status(text, "ready")
        if self._status_after:
            self.root.after_cancel(self._status_after)
        self._status_after = self.root.after(2000, self.update_status)

    def update_mode_buttons(self):
        c = self.colors
        active, idle = c["sidebar_active"], c["input_bg"]
        self.set_btn_bg(self.general_btn, active if self.chat_mode == "general" else idle)
        self.set_btn_bg(self.pdf_btn, active if self.chat_mode == "pdf" else idle)
        self.pdf_btn.set_fg(c["text"] if self.chatbot.pdf_loaded else c["muted"])

    def update_doc_banner(self):
        if self.chatbot.pdf_loaded:
            files = self.chatbot.loaded_files
            name = Path(self.chatbot.current_pdf_path or "").name
            what = name if len(files) == 1 else f"{name} ({len(files)} files)"
            self.doc_banner_lbl.configure(
                text=f"{self._doc_prefix}{what}  ·  {len(self.chatbot.documents)} pages/sections  ·  "
                     f"{len(self.chatbot.character_split_docs)} chunks indexed")
            self.doc_banner.pack(fill="x", after=self.doc_banner.master.winfo_children()[1])
        else:
            self.doc_banner.pack_forget()

    def update_model_combo(self):
        if self.models:
            cur = self.chatbot.ollama_model
            self.model_var.set(cur if cur in self.models or f"{cur}:latest" not in self.models
                               else f"{cur}:latest")
        self.model_btn.set_text(self.model_var.get() or "Choose model")

    def show_model_menu(self):
        """Drop-down of installed models (plus typing any model name)."""
        m = self.model_menu
        m.delete(0, "end")
        current = self.model_var.get()
        for name in self.models:
            m.add_radiobutton(label=name, value=name, variable=self.model_var,
                              command=self.on_model_selected,
                              selectcolor=self.colors["highlight"])
        if self.models:
            m.add_separator()
        m.add_command(label="Other model…", command=self.ask_model_name)
        x = self.model_btn.winfo_rootx()
        y = self.model_btn.winfo_rooty() + self.model_btn.winfo_height() + 2
        self.model_var.set(current)
        m.tk_popup(x, y)

    def ask_model_name(self):
        name = simpledialog.askstring(
            "Model", "Ollama model name (e.g. llama3.2, mistral, qwen2.5:3b):",
            initialvalue=self.model_var.get(), parent=self.root)
        if name and name.strip():
            self.model_var.set(name.strip())
            self.on_model_selected()

    def update_toggle_chips(self):
        c = self.colors
        for chip, on, ok in ((self.autospeak_chip, self.prefs.auto_speak, self.voice.can_speak),
                             (self.handsfree_chip, self.prefs.hands_free,
                              self.voice.can_listen)):
            self.set_btn_bg(chip, c["sidebar_active"] if on and ok else c["chat_bg"])
            chip.set_fg(c["text"] if ok else c["muted"])
        if not self.voice.listening:
            self.mic_btn.set_fg(c["text"] if self.voice.can_listen else c["muted"])

    def update_send_button(self):
        c = self.colors
        self.send_btn.set_text(icon="stop" if self.busy else "send")
        self.send_btn.set_fill(c["button"])

    # ------------------------------------------------------------------ #
    # Conversations
    # ------------------------------------------------------------------ #
    def refresh_conversation_list(self):
        c = self.colors
        for row in self.conv_rows.winfo_children():
            row.destroy()
        self._conv_ids = []
        for item in self.store.list():
            conv_id = item["id"]
            current = conv_id == self.conv.id
            row = RoundButton(self.conv_rows, self.icons, text=item["title"],
                              command=lambda i=conv_id: self.open_conversation(i),
                              fill=c["sidebar_active"] if current else c["sidebar"],
                              hover=c["sidebar_active"] if current else c["sidebar_hover"],
                              fg=c["text"], muted=c["muted"], font=(self.font, 10),
                              radius=self.button_radius, padx=10, pady=6, anchor="w",
                              stretch=True)
            row.pack(fill="x", pady=1)
            self._add_row_menu_button(row, conv_id, current)
            bind_tree(row, "<Button-3>", lambda e, i=conv_id: self.on_conversation_menu(e, i))
            self._conv_ids.append(conv_id)
        self.conv_canvas.update_idletasks()
        self.conv_canvas.configure(scrollregion=self.conv_canvas.bbox("all"))

    def open_conversation(self, conv_id):
        if conv_id == self.conv.id:
            return
        if self.busy:
            self.refresh_conversation_list()
            return
        conv = self.store.load(conv_id)
        if conv is None:
            self.refresh_conversation_list()
            return
        self.stop_all()
        self.conv = conv
        self.chatbot.set_history(conv.history())
        self.render_conversation()
        self.refresh_conversation_list()

    def _add_row_menu_button(self, row, conv_id, current):
        """Three-dot button on a chat row: opens Rename / Export / Delete.
        Shown on the current chat and on the row under the pointer."""
        c = self.colors
        img = self.icon("more", c["text_dim"], small=True)
        dots = tk.Label(row.inner, bg=row.fill, bd=0, padx=8, cursor="hand2",
                        image=img or "", text="" if img else IconTheme.glyph("more"),
                        fg=c["text_dim"], font=(self.font, 10))
        dots.pack(side="right", fill="y", before=row.label)
        Tooltip(dots, "Rename, export or delete", self)

        def show(_e=None):
            dots.configure(image=img or "", text="" if img else IconTheme.glyph("more"))

        def hide(e=None):
            if current:
                return
            if e is not None:
                w = row.winfo_containing(e.x_root, e.y_root)
                if w is not None and str(w).startswith(str(row)):
                    return
            dots.configure(image="", text="")

        def open_menu(_e=None):
            self._menu_conv_id = conv_id
            x = dots.winfo_rootx()
            y = dots.winfo_rooty() + dots.winfo_height()
            self.conv_menu.tk_popup(x, y)
            return "break"

        dots.bind("<Button-1>", open_menu)
        dots.bind("<Enter>", lambda e: (row._enter(e), show()), add="+")
        dots.bind("<Leave>", lambda e: (row._leave(e), hide(e)), add="+")
        bind_tree(row, "<Enter>", show)
        bind_tree(row, "<Leave>", hide)
        if not current:
            hide()

    def on_conversation_menu(self, event, conv_id):
        self._menu_conv_id = conv_id
        self.conv_menu.tk_popup(event.x_root, event.y_root)

    def rename_conversation(self):
        conv_id = self._menu_conv_id or self.conv.id
        conv = self.conv if conv_id == self.conv.id else self.store.load(conv_id)
        if not conv:
            return
        title = simpledialog.askstring("Rename chat", "New name:", initialvalue=conv.title,
                                       parent=self.root)
        self._menu_conv_id = None
        if title and title.strip():
            conv.title = title.strip()
            self.store.save(conv)
            self.refresh_conversation_list()

    def delete_conversation(self):
        conv_id, self._menu_conv_id = self._menu_conv_id, None
        if not conv_id or not messagebox.askyesno("Delete chat", "Delete this chat permanently?",
                                                  parent=self.root):
            return
        self.store.delete(conv_id)
        if conv_id == self.conv.id:
            self.new_chat()
        self.refresh_conversation_list()

    def new_chat(self):
        if self.busy:
            self.stop_generation()
            return
        self.stop_all()
        self.conv = Conversation(model=self.chatbot.ollama_model)
        self.chatbot.clear_history()
        self.refresh_conversation_list()
        self.render_conversation()
        self.entry.focus_set()

    def export_chat(self):
        conv = self.conv
        if self._menu_conv_id and self._menu_conv_id != self.conv.id:
            conv = self.store.load(self._menu_conv_id) or self.conv
        self._menu_conv_id = None
        if not conv.messages:
            messagebox.showinfo("Export", "This chat is empty.", parent=self.root)
            return
        safe = "".join(ch if ch.isalnum() or ch in " -_" else "_" for ch in conv.title)[:60]
        path = filedialog.asksaveasfilename(
            parent=self.root, title="Export chat", defaultextension=".md",
            initialfile=f"{safe.strip() or 'chat'}.md",
            filetypes=[("Markdown", "*.md"), ("Text", "*.txt")])
        if path:
            Path(path).write_text(conv.to_markdown(), encoding="utf-8")
            self.flash_status(f"Exported to {Path(path).name}")

    # ------------------------------------------------------------------ #
    # Input
    # ------------------------------------------------------------------ #
    def _show_placeholder(self):
        if not self.entry.get("1.0", "end-1c"):
            self._placeholder = True
            self.entry.insert("1.0", "Message MiniLLM…")
            self.entry.configure(fg=self.colors["muted"])
            self.entry.bind("<FocusIn>", self._clear_placeholder, add="+")

    def _clear_placeholder(self, _e=None):
        if self._placeholder:
            self._placeholder = False
            self.entry.delete("1.0", "end")
            self.entry.configure(fg=self.colors["text"])

    def get_input(self):
        return "" if self._placeholder else self.entry.get("1.0", "end-1c").strip()

    def set_input_text(self, text):
        self._clear_placeholder()
        self.entry.delete("1.0", "end")
        self.entry.insert("1.0", text)

    def set_input(self, text):
        self.set_input_text(text)
        self.entry.focus_set()
        self.on_key_release()

    def on_enter_key(self, event):
        if event.state & 0x1:  # Shift+Enter -> newline
            return None
        self.on_send_button()
        return "break"

    def on_key_release(self, _event=None):
        if self._placeholder:
            return
        n = self.entry.count("1.0", "end-1c", "displaylines")
        n = n[0] if isinstance(n, tuple) else n
        self.entry.configure(height=min(max(int(n or 0) + 1, 1), 8))

    def on_send_button(self):
        if self.busy:
            self.stop_generation()
        else:
            self.send_message()

    # ------------------------------------------------------------------ #
    # Chat
    # ------------------------------------------------------------------ #
    def send_message(self, text=None, from_voice=False):
        if self.busy:
            return
        from_entry = text is None
        text = (self.get_input() if from_entry else text).strip()
        if not text:
            return
        if not self.model_ready:
            messagebox.showwarning("Model not ready", self.chatbot.last_error
                                   or "Still connecting to Ollama, please wait a moment.",
                                   parent=self.root)
            return
        if self.empty_state is not None:
            self.empty_state.destroy()
            self.empty_state = None

        if from_entry:
            self.entry.delete("1.0", "end")
            self.entry.configure(height=1)
        self.conv.model = self.chatbot.ollama_model
        msg = self.conv.add("user", text)
        self.views.append(("user", UserView(self, text, msg["time"])))
        self._generate(text, from_voice)

    def _generate(self, text, from_voice=False):
        mode = self.chat_mode
        view = AssistantView(self, streaming=True,
                             time=datetime.datetime.now().strftime("%H:%M"))
        self.views.append(("assistant", view))
        self.busy = True
        self.stop_event = threading.Event()
        stop_event = self.stop_event
        self.update_send_button()
        self.update_regenerate()
        self.update_status("Searching documents…" if mode == "pdf" else "Thinking…", "busy")
        self.scroll_to_bottom()

        speak = (self.prefs.auto_speak or from_voice) and self.voice.can_speak
        if speak:
            self.voice.begin_speech()
        # Hands-free: listen again after the reply is spoken (as in the web app), whether
        # the question was spoken or typed with "Read replies" on.
        self._relisten_after_speech = (from_voice or speak) and self.prefs.hands_free

        def work():
            parts = []
            try:
                for i, chunk in enumerate(self.chatbot.stream_chat(text, mode, stop_event)):
                    parts.append(chunk)
                    if i == 0:
                        self.ui(self.update_status, "Generating…", "busy")
                    self.ui(view.append, chunk)
                    if speak:
                        self.voice.feed_speech(chunk)
            except Exception as e:
                logger.exception("Chat error")
                parts.append(f"\n\n⚠️ Error: {e}")
            stopped = stop_event.is_set()
            if speak:
                if stopped:
                    self.voice.stop_speaking()
                else:
                    self.voice.end_speech()
            answer = "".join(parts).strip()
            if stopped:
                answer = (answer + " …*[stopped]*").strip()
            sources = self.chatbot.format_sources() if mode == "pdf" else ""
            self.ui(self._finish_generation, view, answer, sources, stopped, speak)

        threading.Thread(target=work, daemon=True).start()

    def _finish_generation(self, view, answer, sources, stopped, spoke):
        view.finalize(answer, sources)
        self.conv.add("assistant", answer, sources)
        self.store.save(self.conv)
        self.busy = False
        self.stop_event = None
        self.update_send_button()
        self.update_regenerate()
        self.update_status()
        self.refresh_conversation_list()
        if self.near_bottom():
            self.scroll_to_bottom()
        if stopped:
            self._relisten_after_speech = False
        elif self._relisten_after_speech and not spoke:
            self._relisten_after_speech = False
            self._schedule_relisten(400)

    def stop_generation(self):
        if self.stop_event is not None:
            self.stop_event.set()

    def _schedule_relisten(self, delay):
        """Hands-free: listen again shortly, unless something cancels it meanwhile."""
        self._relisten_token += 1
        token = self._relisten_token
        self.root.after(delay, lambda: token == self._relisten_token and self.start_listening())

    def stop_all(self):
        """Esc: stop generating, speaking and listening; ends a hands-free loop."""
        self._relisten_after_speech = False
        self._relisten_token += 1  # cancels a scheduled hands-free re-listen
        self.stop_generation()
        self.voice.cancel_listening()
        self.voice.stop_speaking()
        self.hide_voice_bar()

    def regenerate(self):
        if self.busy or not self.views or self.views[-1][0] != "assistant":
            return
        question = self.chatbot.pop_last_exchange()
        if question is None:
            # history may be shorter than the visible chat (e.g. failed turn): use the UI copy
            users = [m for m in self.conv.messages if m["role"] == "user"]
            if not users:
                return
            question = users[-1]["content"]
        self.stop_all()
        _, view = self.views.pop()
        view.frame.destroy()
        if self.conv.messages and self.conv.messages[-1]["role"] == "assistant":
            self.conv.messages.pop()
        self._generate(question)

    def read_aloud(self, text):
        if self.voice.can_speak:
            self._relisten_after_speech = False
            self.voice.speak(text)
        else:
            messagebox.showinfo("Voice output", self.voice.reason_unavailable, parent=self.root)

    # ------------------------------------------------------------------ #
    # Modes / models / documents
    # ------------------------------------------------------------------ #
    def set_mode(self, mode):
        if mode == "pdf" and not self.chatbot.pdf_loaded:
            messagebox.showinfo("No documents", "Open a PDF, text file or folder first "
                                                "(📄 Open file… in the sidebar).",
                                parent=self.root)
            return
        self.chat_mode = mode
        self.update_mode_buttons()
        if self.empty_state is not None:
            self.render_conversation()

    def on_model_selected(self, _event=None):
        model = self.model_var.get().strip()
        self.model_btn.set_text(model or "Choose model")
        if not model or (model == self.chatbot.ollama_model and self.model_ready):
            return
        self.model_ready = False
        self.update_status(f"Switching to {model}…", "busy")

        def switch():
            ok = self.chatbot.setup_local_models(model)
            models = []
            if ok:
                try:
                    models = self.chatbot.list_ollama_models()
                except Exception:
                    pass

            def done():
                self.model_ready = ok
                if models:
                    self.models = models
                    self.update_model_combo()
                if ok:
                    self.prefs.model = model
                    self.prefs.save()
                self.update_status()
                if not ok and self.chatbot.missing_model == model:
                    self.offer_model_download(model)

            self.ui(done)

        threading.Thread(target=switch, daemon=True).start()

    def upload_pdf(self):
        path = filedialog.askopenfilename(
            parent=self.root, title="Select a document",
            filetypes=[("Documents", "*.pdf *.txt *.md *.markdown"), ("PDF", "*.pdf"),
                       ("Text / Markdown", "*.txt *.md *.markdown"), ("All files", "*.*")])
        if path:
            self.process_documents(path)

    def upload_directory(self):
        path = filedialog.askdirectory(parent=self.root, title="Select a folder of documents")
        if path:
            self.process_documents(path)

    def process_documents(self, path):
        if self.busy:
            self.flash_status("Wait for the current reply to finish (or press Esc)")
            return
        name = Path(path).name
        for b in (self.open_file_btn, self.open_dir_btn):
            self.set_btn_enabled(b, False)
        self.update_status(f"Indexing {name}… (the first time also downloads the "
                           "embedding model)", "busy")

        def work():
            try:
                ok = self.chatbot.process_path(path)
                err = self.chatbot.last_error
            except Exception as e:
                logger.exception("Document processing failed")
                ok, err = False, str(e)

            def done():
                for b in (self.open_file_btn, self.open_dir_btn):
                    self.set_btn_enabled(b, True)
                if ok:
                    self.chat_mode = "pdf"
                    self.update_mode_buttons()
                    self.update_doc_banner()
                    self.update_status()
                    if self.empty_state is not None:
                        self.render_conversation()
                    self.flash_status(f"Loaded {name} — Document mode on")
                else:
                    self.update_status()
                    messagebox.showerror("Could not load documents", err or "Unknown error",
                                         parent=self.root)

            self.ui(done)

        threading.Thread(target=work, daemon=True).start()

    def unload_documents(self):
        if self.busy:
            self.flash_status("Wait for the current reply to finish (or press Esc)")
            return
        self.chatbot.clear_pdf_context()
        self.chat_mode = "general"
        self.update_mode_buttons()
        self.update_doc_banner()
        if self.empty_state is not None:
            self.render_conversation()

    # ------------------------------------------------------------------ #
    # Voice
    # ------------------------------------------------------------------ #
    def toggle_listening(self):
        if not self.voice.can_listen:
            messagebox.showinfo("Voice input unavailable", self.voice.reason_unavailable,
                                parent=self.root)
            return
        if self.voice.listening:
            self.voice.finish_listening()
        elif not self.voice.transcribing:
            self.start_listening()

    def start_listening(self):
        if self.busy or not self.voice.can_listen or self.voice.listening:
            return
        if not self.model_ready:
            self.update_status()
            return
        self.voice.start_listening()

    def toggle_auto_speak(self):
        if not self.voice.can_speak:
            messagebox.showinfo("Voice output unavailable", self.voice.reason_unavailable,
                                parent=self.root)
            return
        self.prefs.auto_speak = not self.prefs.auto_speak
        self.prefs.save()
        if not self.prefs.auto_speak:
            self.voice.stop_speaking()
        self.update_toggle_chips()

    def toggle_hands_free(self):
        if not self.voice.can_listen:
            messagebox.showinfo("Voice input unavailable", self.voice.reason_unavailable,
                                parent=self.root)
            return
        self.prefs.hands_free = not self.prefs.hands_free
        self.prefs.save()
        self.update_toggle_chips()
        if self.prefs.hands_free:
            self.flash_status("Hands-free on — press F2 (or 🎤) to start talking")
        else:
            self._relisten_after_speech = False

    def show_voice_bar(self, icon, text, color=None, meter=False, done=False, cancel=True):
        if self._voice_bar_after:
            self.root.after_cancel(self._voice_bar_after)
            self._voice_bar_after = None
        c = self.colors
        img = self.icon(icon, color or c["text"]) if icon in ICONS else None
        self.voice_icon.configure(image=img or "", fg=color or c["text"],
                                  text="" if img else IconTheme.glyph(icon))
        self.voice_msg.configure(text=text)
        if meter:
            self.meter.pack(side="left", padx=12, after=self.voice_msg)
        else:
            self.meter.pack_forget()
        self.voice_done.pack_forget()
        self.voice_cancel.pack_forget()
        if cancel:
            self.voice_cancel.pack(side="right", padx=(6, 12))
        if done:
            self.voice_done.pack(side="right", padx=6)
        if not self.voice_bar.winfo_manager():
            self.voice_bar.pack(fill="x", before=self.input_card.master)

    def hide_voice_bar(self, delay=0):
        def hide():
            self._voice_bar_after = None
            if self.voice_bar.winfo_exists():
                self.voice_bar.pack_forget()
        if delay:
            self._voice_bar_after = self.root.after(delay, hide)
        else:
            hide()

    def on_listening_start(self):
        c = self.colors
        self.mic_btn.set_text(icon="record")
        self.mic_btn.set_fg(c["danger"])
        self.show_voice_bar("mic", "Listening… speak now (pauses end the recording)",
                            c["listen"], meter=True, done=True)

    def on_level(self, level):
        if not self.voice_bar.winfo_manager():
            return
        c = self.colors
        lit = int(round(level * len(self._meter_bars)))
        for i, bar in enumerate(self._meter_bars):
            color = c["meter_bg"]
            if i < lit:
                color = c["success"] if i < 10 else (c["warning"] if i < 13 else c["danger"])
            self.meter.itemconfigure(bar, fill=color)

    def on_listening_stop(self):
        self.mic_btn.set_text(icon="mic")
        self.mic_btn.set_fg(self.colors["text"])

    def on_transcribing(self):
        self.show_voice_bar("edit", "Transcribing…", self.colors["highlight"], cancel=False)

    def on_speech_recognized(self, text):
        self.hide_voice_bar()
        if self.busy:
            self.set_input(text)
            return
        self.send_message(text, from_voice=True)

    def on_speaking_start(self):
        self.show_voice_bar("speaker", "Speaking…", self.colors["speak"])
        self.voice_cancel.set_text("Stop", icon="stop")

    def on_speaking_stop(self):
        self.voice_cancel.set_text("Cancel", icon="close")
        if self.voice_msg.cget("text") == "Speaking…":
            self.hide_voice_bar()
        if self._relisten_after_speech and self.prefs.hands_free and not self.busy:
            self._relisten_after_speech = False
            self._schedule_relisten(350)

    def on_voice_error(self, message):
        self._relisten_after_speech = False
        self.mic_btn.set_text(icon="mic")
        self.mic_btn.set_fg(self.colors["text"])
        self.show_voice_bar("warning", message, self.colors["warning"], cancel=False)
        self.hide_voice_bar(delay=12000 if len(message) > 80 else 3500)

    # ------------------------------------------------------------------ #
    # Settings
    # ------------------------------------------------------------------ #
    def toggle_theme(self):
        """Cycle: system theme → dark → light → system."""
        if self.busy:
            return
        order = ["system", "dark", "light"]
        cur = self.prefs.theme if self.prefs.theme in order else "system"
        self.prefs.theme = order[(order.index(cur) + 1) % 3]
        self.prefs.save()
        self._pick_fonts()
        self.build_ui()
        names = {"system": f"System theme — {self.system.describe()}",
                 "dark": "Dark theme", "light": "Light theme"}
        self.flash_status(names[self.prefs.theme])

    def open_settings(self):
        SettingsDialog(self)

    def apply_settings(self, old_theme):
        self.prefs.save()
        self.chatbot.update_settings(temperature=self.prefs.temperature, top_k=self.prefs.top_k,
                                     history_messages=self.prefs.history_messages)
        self.voice.configure(self.prefs)
        if self.busy:
            self.update_toggle_chips()  # don't rebuild while a reply is streaming
        elif self.prefs.theme != old_theme:
            self._pick_fonts()
            self.build_ui()
        else:
            self.update_toggle_chips()
            self.render_conversation()  # refresh "Read aloud" links

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    def bind_shortcuts(self):
        r = self.root
        r.bind_all("<MouseWheel>", self._on_mousewheel)
        r.bind_all("<Button-4>", self._on_mousewheel)
        r.bind_all("<Button-5>", self._on_mousewheel)
        r.bind("<Control-n>", lambda e: self.new_chat())
        r.bind("<Control-o>", lambda e: self.upload_pdf())
        r.bind("<Control-O>", lambda e: self.upload_directory())
        r.bind("<Control-e>", lambda e: self.export_chat())
        r.bind("<Control-comma>", lambda e: self.open_settings())
        r.bind("<Control-t>", lambda e: self.toggle_theme())
        r.bind("<Control-r>", lambda e: self.regenerate())
        r.bind("<Control-l>", lambda e: self.entry.focus_set())
        r.bind("<F2>", lambda e: self.toggle_listening())
        r.bind("<Escape>", lambda e: self.stop_all())
        r.bind("<Prior>", lambda e: self.canvas.yview_scroll(-10, "units"))
        r.bind("<Next>", lambda e: self.canvas.yview_scroll(10, "units"))

    def initialize_chatbot(self):
        try:
            ok = self.chatbot.setup_local_models()
        except Exception as e:
            ok, self.chatbot.last_error = False, str(e)
        if ok:
            self.chatbot.warm_up()
        try:
            models = self.chatbot.list_ollama_models()
        except Exception:
            models = []

        def done():
            self.model_ready = ok
            self.models = models
            self.update_model_combo()
            self.update_status()
            if not ok and self.chatbot.missing_model:
                self.offer_model_download(self.chatbot.missing_model)
                return
            if not ok and not self.conv.messages:
                if self.empty_state is not None:
                    self.empty_state.destroy()
                    self.empty_state = None
                v = AssistantView(self, f"⚠️ **I can't reach my language model yet.**\n\n"
                                        f"{self.chatbot.last_error}\n\n"
                                        "Fix that, then pick (or type) a model at the top right.")
                self.views.append(("assistant", v))

        self.ui(done)

    def offer_model_download(self, model):
        if not messagebox.askyesno(
                "Download model",
                f"The language model '{model}' isn't installed yet.\n\n"
                "Download it now? Small models are about 2 GB; this is needed only once.",
                parent=self.root):
            self.update_status()
            return
        self.update_status(f"Downloading {model}…", "busy")

        def progress(frac, status):
            text = f"Downloading {model}: {frac:.0%}" if frac is not None else f"{model}: {status}"
            self.ui(self.update_status, text, "busy")

        def work():
            ok = self.chatbot.pull_model(model, progress) and self.chatbot.setup_local_models(model)
            try:
                models = self.chatbot.list_ollama_models()
            except Exception:
                models = []

            def done():
                self.model_ready = ok
                self.models = models
                self.update_model_combo()
                self.update_status()
                if ok:
                    self.flash_status(f"{model} is ready")
                else:
                    messagebox.showerror("Download failed", self.chatbot.last_error,
                                         parent=self.root)

            self.ui(done)

        threading.Thread(target=work, daemon=True).start()

    def on_close(self):
        if self._theme_watcher:
            self._theme_watcher.terminate()
        self.stop_all()
        self.prefs.save()
        self.root.destroy()

    def run(self):
        try:
            self.root.mainloop()
        except KeyboardInterrupt:
            print("\nGoodbye!")


class SettingsDialog:
    """Settings in the same style as the web app: titled sections on rounded cards,
    labels above controls, sliders with a number box and reset, pill radio options,
    rounded drop-downs and a Cancel / Save footer."""

    def __init__(self, app: ChatGPTUI):
        self.app = app
        p = app.prefs
        c = app.colors
        self.c = c
        self.s = app.icon_px / 16  # UI scale
        self.bg = c["chat_bg"]
        self.card_bg = system_theme.mix(c["chat_bg"], c["text"], 0.035)
        self.ctl = dict(c, input_bg=c["input_bg"] if c["input_bg"] != self.card_bg
                        else system_theme.mix(c["input_bg"], c["text"], 0.05))
        self.win = tk.Toplevel(app.root)
        self.win.title("Settings")
        self.win.configure(bg=self.bg)
        self.win.transient(app.root)
        self.win.bind("<Escape>", lambda e: self.cancel())
        self.win.protocol("WM_DELETE_WINDOW", self.cancel)
        width = round(560 * self.s)

        tk.Label(self.win, text="Settings", bg=self.bg, fg=c["text"],
                 font=(app.font, 14, "bold"), anchor="w").pack(fill="x", padx=24, pady=(18, 6))

        # scrollable body
        holder = tk.Frame(self.win, bg=self.bg)
        holder.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(holder, bg=self.bg, highlightthickness=0, bd=0, width=width)
        self.scrollbar = ttk.Scrollbar(holder, orient="vertical", command=self.canvas.yview,
                                       style="M.Vertical.TScrollbar")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        body = tk.Frame(self.canvas, bg=self.bg)
        body_id = self.canvas.create_window(0, 0, window=body, anchor="nw")
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(body_id, width=e.width))
        body.bind("<Configure>", lambda e: self.canvas.configure(
            scrollregion=self.canvas.bbox("all")))
        # Bound on this window only: the chat's app-wide wheel handler must stay intact.
        for seq in ("<Button-4>", "<Button-5>", "<MouseWheel>"):
            self.win.bind(seq, self._wheel, add="+")
        self.body = body

        # -- Appearance
        card = self.section("Appearance")
        self.theme = tk.StringVar(value=p.theme)
        self.field(card, "Theme", self.radio(card, self.theme, [("System", "system"),
                                                                ("Dark", "dark"),
                                                                ("Light", "light")]))

        # -- Answers
        card = self.section("Answers")
        self.temperature = tk.DoubleVar(value=p.temperature)
        self.slider(card, "Creativity (temperature)", self.temperature, 0.0, 1.5, 0.05)
        self.top_k = tk.IntVar(value=p.top_k)
        self.slider(card, "Document chunks per question", self.top_k, 1, 20, 1)
        self.history = tk.IntVar(value=p.history_messages)
        self.slider(card, "Conversation memory (messages)", self.history, 0, 40, 1, last=True)

        # -- Voice output
        voice = app.voice
        card = self.section("Voice output")
        engines = [("Automatic", "auto"), ("Piper neural voice", "piper"),
                   ("System voice", "system")]
        self._engines = dict(engines)
        self.engine = tk.StringVar(value=dict((v, k) for k, v in engines).get(p.tts_engine,
                                                                               "Automatic"))
        self.field(card, "Engine", self.dropdown(card, self.engine, [k for k, _ in engines]))
        installed = set(voice.piper.installed_voices())
        self._piper_labels = {f"{v}{'' if k in installed else '  (download)'}": k
                              for k, v in PIPER_VOICES.items()}
        for k in installed - set(PIPER_VOICES):
            self._piper_labels[k] = k
        current = next((lbl for lbl, k in self._piper_labels.items() if k == p.piper_voice),
                       next(iter(self._piper_labels)))
        self.piper_voice = tk.StringVar(value=current)
        row = tk.Frame(card, bg=self.card_bg)
        self.voice_dd = self.dropdown(row, self.piper_voice, list(self._piper_labels))
        self.voice_dd.pack(side="left", fill="x", expand=True)
        self.download_btn = self.button(row, "Download", self.download_voice, icon="download")
        self.download_btn.pack(side="left", padx=(8, 0))
        self.field(card, "Natural voice (Piper, downloaded on first use)", row)
        self.dl_row = tk.Frame(card, bg=self.card_bg)
        self.dl_progress = ttk.Progressbar(self.dl_row, style="M.Horizontal.TProgressbar",
                                           maximum=1.0)
        self.dl_label = tk.Label(self.dl_row, text="", bg=self.card_bg, fg=c["muted"],
                                 font=(app.font, 9), anchor="w")
        self.dl_row_packed = False

        sys_voices = voice.get_voices() if voice.system_tts.available() else []
        self._sys_labels = {"Default": ""}
        self._sys_labels.update({name: vid for vid, name in sys_voices[:200]})
        cur_sys = next((n for n, v in self._sys_labels.items() if v == p.system_voice), "Default")
        self.sys_voice = tk.StringVar(value=cur_sys)
        self.field(card, "System voice", self.dropdown(card, self.sys_voice,
                                                       list(self._sys_labels)))
        self.rate = tk.DoubleVar(value=p.speech_rate)
        self.slider(card, "Speech rate", self.rate, 0.5, 2.0, 0.05)
        self.volume = tk.DoubleVar(value=p.volume)
        self.slider(card, "Volume", self.volume, 0.0, 1.0, 0.05)
        test_row = tk.Frame(card, bg=self.card_bg)
        self.button(test_row, "Test voice", self.test_voice, icon="play").pack(side="left")
        self.field(card, None, test_row, last=True)

        # -- Voice input
        card = self.section("Voice input")
        mics = voice.get_microphones() if voice.mic_backend else [("default", "System default")]
        self._mics = {label: dev for dev, label in mics}
        cur_mic = next((l for l, d in self._mics.items() if d == p.microphone), "System default")
        self.mic = tk.StringVar(value=cur_mic)
        self.field(card, "Microphone", self.dropdown(card, self.mic, list(self._mics)))
        pair = tk.Frame(card, bg=self.card_bg)
        pair.columnconfigure(0, weight=1, uniform="p")
        pair.columnconfigure(1, weight=1, uniform="p")
        self.stt_model = tk.StringVar(value=p.stt_model)
        self.language = tk.StringVar(value=p.stt_language)
        for col, (label, var, values) in enumerate((("Recognition model", self.stt_model,
                                                     WHISPER_MODELS),
                                                    ("Language", self.language, LANGUAGES))):
            cell = tk.Frame(pair, bg=self.card_bg)
            cell.grid(row=0, column=col, sticky="ew", padx=(0, 8) if col == 0 else (8, 0))
            tk.Label(cell, text=label, bg=self.card_bg, fg=c["text"], font=(app.font, 10),
                     anchor="w").pack(fill="x", pady=(0, 6))
            self.dropdown(cell, var, values).pack(fill="x")
        self.field(card, None, pair)
        self.note(card, "“.en” models are English-only but faster and more accurate. "
                        "Bigger models are more accurate but slower.", last=True)

        # -- Behaviour
        card = self.section("Behaviour")
        self.auto_speak = tk.BooleanVar(value=p.auto_speak)
        self.hands_free = tk.BooleanVar(value=p.hands_free)
        checks = tk.Frame(card, bg=self.card_bg)
        self.check(checks, self.auto_speak, "Read every answer aloud").pack(anchor="w")
        self.check(checks, self.hands_free,
                   "Hands-free: after a spoken reply, listen again").pack(anchor="w", pady=(4, 0))
        self.field(card, None, checks, last=True)

        tk.Label(body, text=voice.describe(), bg=self.bg, fg=c["muted"], font=(app.font, 8),
                 wraplength=width - 48, justify="left", anchor="w").pack(fill="x", padx=24,
                                                                       pady=(12, 4))

        # footer
        foot = tk.Frame(self.win, bg=self.bg)
        foot.pack(fill="x", padx=24, pady=(10, 18))
        app.flat_button(foot, "Save", self.save, bg=c["button"], fg=c["button_text"],
                        hover=c["button_hover"], anchor="center", bold=True, size=11,
                        padx=34, pady=9, stretch=False).pack(side="right")
        app.flat_button(foot, "Cancel", self.cancel, bg=self.bg, hover=c["chip_hover"],
                        anchor="center", bold=True, size=11, padx=30, pady=9, stretch=False,
                        border=c["border"] if c["border"] != self.bg else c["muted"]).pack(
            side="right", padx=10)

        self.win.update_idletasks()
        need = body.winfo_reqheight()
        avail = int(app.root.winfo_screenheight() * 0.75) - 150
        self.canvas.configure(height=min(need, max(240, avail)))
        if need > avail:
            self.scrollbar.pack(side="right", fill="y")
        self.win.update_idletasks()
        x = app.root.winfo_rootx() + (app.root.winfo_width() - self.win.winfo_width()) // 2
        y = app.root.winfo_rooty() + max(20, (app.root.winfo_height()
                                              - self.win.winfo_height()) // 2)
        self.win.geometry(f"+{max(0, x)}+{max(0, y)}")
        self.win.grab_set()

    # widgets -----------------------------------------------------------
    def _wheel(self, e):
        if not self.win.winfo_exists() or not self.scrollbar.winfo_ismapped():
            return
        w = self.win.winfo_containing(e.x_root, e.y_root)
        if w is None or w.winfo_toplevel() is not self.win:
            return
        step = -1 if getattr(e, "num", 0) == 4 or getattr(e, "delta", 0) > 0 else 1
        self.canvas.yview_scroll(step * 3, "units")

    def section(self, title):
        c = self.c
        tk.Label(self.body, text=title.upper(), bg=self.bg, fg=c["muted"],
                 font=(self.app.font, 8, "bold"), anchor="w").pack(fill="x", padx=26,
                                                                  pady=(14, 6))
        card = RoundedFrame(self.body, fill=self.card_bg, radius=self.app.card_radius,
                            border=c["border"] if c["border"] != self.bg else None,
                            padx=0, pady=0, stretch=True)
        card.pack(fill="x", padx=24)
        tk.Frame(card.inner, bg=self.card_bg, height=6).pack(fill="x")
        return card.inner

    def field(self, card, label, widget, last=False):
        if label:
            tk.Label(card, text=label, bg=self.card_bg, fg=self.c["text"],
                     font=(self.app.font, 10), anchor="w").pack(fill="x", padx=16, pady=(8, 6))
        widget.pack(fill="x", padx=16, pady=(0 if label else 8, 14 if last else 6))

    def note(self, card, text, last=False):
        tk.Label(card, text=text, bg=self.card_bg, fg=self.c["muted"], font=(self.app.font, 9),
                 wraplength=round(500 * self.s), justify="left", anchor="w").pack(
            fill="x", padx=16, pady=(2, 14 if last else 6))

    def slider(self, card, label, var, lo, hi, step, last=False):
        """Label with a number box and reset at the right, the slider below."""
        c, app = self.c, self.app
        head = tk.Frame(card, bg=self.card_bg)
        head.pack(fill="x", padx=16, pady=(10, 2))
        tk.Label(head, text=label, bg=self.card_bg, fg=c["text"], font=(app.font, 10),
                 anchor="w").pack(side="left")
        decimals = 0 if isinstance(var, tk.IntVar) else 2
        NumberBox(head, var, lo, hi, colors=self.ctl, font=(app.font, 10), width=5,
                  decimals=decimals, reset_to=var.get(), icons=app.icons,
                  icon_size=app.icon_small_px, radius=app.button_radius).pack(side="right")
        line = tk.Frame(card, bg=self.card_bg)
        line.pack(fill="x", padx=16, pady=(0, 14 if last else 4))
        fmt = (lambda v: str(int(v))) if decimals == 0 else (lambda v: f"{v:g}")
        tk.Label(line, text=fmt(lo), bg=self.card_bg, fg=c["muted"],
                 font=(app.font, 8)).pack(side="left")
        tk.Label(line, text=fmt(hi), bg=self.card_bg, fg=c["muted"],
                 font=(app.font, 8)).pack(side="right")
        Slider(line, var, lo, hi, step, colors=c, scale=self.s).pack(
            side="left", fill="x", expand=True, padx=6)

    def dropdown(self, parent, var, values):
        app = self.app
        return Dropdown(parent, app.icons, variable=var, values=values, colors=self.ctl,
                        font=(app.font, 10), radius=app.button_radius,
                        icon_size=app.icon_small_px)

    def button(self, parent, text, command, icon=None):
        c = self.c
        return self.app.flat_button(parent, text, command, size=10, bg=self.ctl["input_bg"],
                                    hover=c["chip_hover"], pady=7, icon=icon, stretch=False,
                                    anchor="center", border=c["border"])

    def radio(self, card, var, options):
        app = self.app
        row = tk.Frame(card, bg=self.card_bg)
        for label, value in options:
            ChoiceButton(row, app.icons, text=label, variable=var, value=value, kind="radio",
                         colors=self.ctl, font=(app.font, 10), size=app.icon_px,
                         radius=app.button_radius).pack(side="left", padx=(0, 6))
        return row

    def check(self, parent, var, text):
        app = self.app
        return ChoiceButton(parent, app.icons, text=text, variable=var, kind="check",
                            colors=self.ctl, font=(app.font, 10), size=app.icon_px,
                            radius=app.button_radius)

    # actions -----------------------------------------------------------
    def _collect(self, p=None):
        p = p or self.app.prefs
        p.theme = self.theme.get()
        p.temperature = round(float(self.temperature.get()), 2)
        try:
            p.top_k = max(1, min(20, int(self.top_k.get())))
            p.history_messages = max(0, min(40, int(self.history.get())))
        except (tk.TclError, ValueError):
            pass
        p.tts_engine = self._engines.get(self.engine.get(), "auto")
        p.piper_voice = self._piper_labels.get(self.piper_voice.get(), p.piper_voice)
        p.system_voice = self._sys_labels.get(self.sys_voice.get(), "")
        p.speech_rate = round(float(self.rate.get()), 2)
        p.volume = round(float(self.volume.get()), 2)
        p.microphone = self._mics.get(self.mic.get(), "default")
        p.stt_model = self.stt_model.get()
        p.stt_language = self.language.get()
        p.auto_speak = bool(self.auto_speak.get())
        p.hands_free = bool(self.hands_free.get())

    def test_voice(self):
        trial = copy.copy(self.app.prefs)
        self._collect(trial)
        self.app.voice.configure(trial)  # undone by cancel()
        if not self.app.voice.can_speak:
            messagebox.showinfo("Voice output", self.app.voice.reason_unavailable,
                                parent=self.win)
            return
        if self.app.voice.tts is self.app.voice.piper and not self.app.voice.piper.is_installed():
            self.download_voice(then_test=True)
            return
        self.app.voice.speak("Hello! This is how I sound. I run entirely on your computer.")

    def download_voice(self, then_test=False):
        voice = self._piper_labels.get(self.piper_voice.get())
        piper = self.app.voice.piper
        if not piper.available():
            messagebox.showinfo("Piper not installed", "Install it with:\n\npip install piper-tts",
                                parent=self.win)
            return
        if not self.dl_row_packed:
            self.dl_row.pack(fill="x", padx=16, pady=(0, 6), after=self.voice_dd.master)
            self.dl_row_packed = True
        if piper.is_installed(voice):
            self.dl_progress.pack_forget()
            self.dl_label.pack(fill="x")
            self.dl_label.configure(text="This voice is already downloaded.")
            return
        self.app.set_btn_enabled(self.download_btn, False)
        self.dl_label.pack_forget()
        self.dl_progress.pack(fill="x")

        def progress(frac):
            self.app.ui(lambda: self.win.winfo_exists() and self.dl_progress.configure(value=frac))

        def work():
            try:
                piper.download(voice, progress)
                err = None
            except Exception as e:
                err = str(e)

            def done():
                if not self.win.winfo_exists():
                    return
                self.app.set_btn_enabled(self.download_btn, True)
                self.dl_progress.pack_forget()
                self.dl_label.pack(fill="x")
                self.dl_label.configure(text=f"Download failed: {err}" if err
                                        else "Downloaded. Select Save to use it.")
                if not err:
                    old = self.piper_voice.get()
                    new_label = old.replace("  (download)", "")
                    self._piper_labels[new_label] = self._piper_labels.pop(old)
                    self.voice_dd.set_values(list(self._piper_labels))
                    self.piper_voice.set(new_label)
                    if then_test:
                        self.test_voice()

            self.app.ui(done)

        threading.Thread(target=work, daemon=True).start()

    def _close(self):
        self.win.destroy()

    def cancel(self):
        self.app.voice.configure(self.app.prefs)  # drop anything "Test voice" applied
        self._close()

    def save(self):
        old_theme = self.app.prefs.theme
        self._collect()
        self.win.grab_release()
        self._close()
        self.app.apply_settings(old_theme)


def main():
    setup_logging()
    app = ChatGPTUI()
    app.run()


if __name__ == "__main__":
    main()
