"""
Native-looking building blocks for the Tk desktop app.

* ``IconTheme`` loads icons from the desktop's icon theme (e.g. Yaru, Adwaita) by their
  freedesktop names, renders the SVGs once to a disk cache and tints them like GTK tints
  symbolic icons. Without an icon theme (Windows/macOS) it returns None and callers fall
  back to text glyphs.
* ``RoundedFrame`` / ``RoundButton`` draw anti-aliased rounded shapes (Tk has none),
  so buttons, chips, cards, bubbles and the input box get the theme's corner radii.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import tkinter as tk
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

logger = logging.getLogger("minillm.ui")

try:
    from PIL import Image, ImageDraw
except ImportError:  # pragma: no cover - Pillow ships with the requirements
    Image = ImageDraw = None

# Role -> freedesktop icon names (first found wins) and a text fallback.
ICONS: Dict[str, Tuple[Tuple[str, ...], str]] = {
    "new": (("list-add-symbolic", "tab-new-symbolic"), "＋"),
    "chat": (("chat-message-new-symbolic", "mail-unread-symbolic"), "💬"),
    "documents": (("x-office-document-symbolic", "text-x-generic-symbolic"), "📄"),
    "open-file": (("document-open-symbolic",), "📄"),
    "open-folder": (("folder-open-symbolic", "folder-symbolic"), "📁"),
    "settings": (("emblem-system-symbolic", "preferences-system-symbolic"), "⚙"),
    "theme": (("weather-clear-night-symbolic", "display-brightness-symbolic"), "◐"),
    "export": (("document-save-symbolic", "document-send-symbolic"), "⤓"),
    "speaker": (("audio-volume-high-symbolic",), "🔊"),
    "hands-free": (("media-playlist-repeat-symbolic",), "🔁"),
    "mic": (("audio-input-microphone-symbolic",), "🎤"),
    "record": (("media-record-symbolic",), "⏺"),
    "send": (("go-up-symbolic", "pan-up-symbolic"), "↑"),
    "stop": (("media-playback-stop-symbolic",), "■"),
    "copy": (("edit-copy-symbolic",), "⧉"),
    "regenerate": (("view-refresh-symbolic",), "↻"),
    "close": (("window-close-symbolic",), "✕"),
    "done": (("object-select-symbolic",), "✓"),
    "attachment": (("mail-attachment-symbolic",), "📎"),
    "dropdown": (("pan-down-symbolic",), "▾"),
    "edit": (("document-edit-symbolic", "accessories-text-editor-symbolic"), "✍"),
    "warning": (("dialog-warning-symbolic",), "⚠"),
    "explain": (("dialog-information-symbolic",), "💡"),
    "write": (("document-edit-symbolic",), "✍"),
    "code": (("utilities-terminal-symbolic",), "🐍"),
    "brainstorm": (("starred-symbolic", "emblem-favorite-symbolic"), "🧠"),
    "summarize": (("format-justify-left-symbolic", "view-list-symbolic"), "📝"),
    "key-points": (("emblem-important-symbolic",), "🔑"),
    "quiz": (("dialog-question-symbolic", "help-faq-symbolic"), "❓"),
    "search": (("edit-find-symbolic", "system-search-symbolic"), "🔍"),
    "play": (("media-playback-start-symbolic",), "▶"),
    "download": (("folder-download-symbolic", "document-save-symbolic"), "⤓"),
}

_ICON_DIRS = [Path.home() / ".local/share/icons", Path.home() / ".icons",
              Path("/usr/local/share/icons"), Path("/usr/share/icons")]

_RENDER_WITH_GI = r"""
import json, sys
import gi
gi.require_version("Rsvg", "2.0")
from gi.repository import Rsvg
import cairo
for svg, out, size in json.load(sys.stdin):
    handle = Rsvg.Handle.new_from_file(svg)
    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, size, size)
    ctx = cairo.Context(surface)
    rect = Rsvg.Rectangle()
    rect.x, rect.y, rect.width, rect.height = 0, 0, size, size
    handle.render_document(ctx, rect)
    surface.write_to_png(out)
"""


def cache_dir() -> Path:
    base = os.getenv("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "minillm" / "icons"


def _whiten_svg(svg: str) -> str:
    """Paint every colour of a symbolic icon white; the alpha becomes the mask."""
    color = r"(#[0-9a-fA-F]{3,8}|rgba?\([^)]*\)|black|white|currentColor|gray|grey)"
    svg = re.sub(r'((?:fill|stroke|stop-color|color)\s*=\s*")' + color + '"', r'\g<1>#ffffff"', svg)
    svg = re.sub(r"((?:fill|stroke|stop-color|color)\s*:\s*)" + color, r"\g<1>#ffffff", svg)
    # Paths with no fill attribute default to black: give the root a white fill.
    return re.sub(r"<svg\b", '<svg fill="#ffffff"', svg, count=1)


class IconTheme:
    """Desktop icons, tinted to any colour, as Tk PhotoImages."""

    def __init__(self, root: tk.Misc, theme: str = ""):
        self.root = root
        self.theme = theme or "Adwaita"
        self.chain = self._inheritance_chain(self.theme)
        self.available = Image is not None and bool(self.chain) and sys.platform.startswith("linux")
        self._index: Optional[Dict[str, Path]] = None
        self._photos: Dict[tuple, tk.PhotoImage] = {}
        self._masks: Dict[tuple, Optional["Image.Image"]] = {}
        key = hashlib.sha1("/".join(self.chain).encode()).hexdigest()[:10]
        self.dir = cache_dir() / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', self.theme)}-{key}"

    # -- theme lookup ----------------------------------------------------
    @staticmethod
    def _theme_dir(name: str) -> Optional[Path]:
        for base in _ICON_DIRS:
            if (base / name / "index.theme").exists():
                return base / name
        return None

    def _inheritance_chain(self, name: str) -> List[str]:
        chain: List[str] = []
        todo = [name]
        while todo:
            n = todo.pop(0)
            if n in chain:
                continue
            d = self._theme_dir(n)
            if d is None:
                continue
            chain.append(n)
            try:
                text = (d / "index.theme").read_text(errors="replace")
                m = re.search(r"^Inherits\s*=\s*(.+)$", text, re.M)
                if m:
                    todo.extend(x.strip() for x in m.group(1).split(",") if x.strip())
            except OSError:
                pass
        for fallback in ("Adwaita", "hicolor"):
            if fallback not in chain and self._theme_dir(fallback):
                chain.append(fallback)
        return chain

    def _build_index(self) -> Dict[str, Path]:
        """name -> best SVG, honouring the theme inheritance order."""
        index: Dict[str, Path] = {}
        for theme in self.chain:
            d = self._theme_dir(theme)
            found: Dict[str, Tuple[int, Path]] = {}
            for dirpath, _dirs, files in os.walk(d):
                rank = 0 if ("scalable" in dirpath or "symbolic" in dirpath) else 1
                for f in files:
                    if f.endswith(".svg"):
                        name = f[:-4]
                        if name not in found or rank < found[name][0]:
                            found[name] = (rank, Path(dirpath) / f)
            for name, (_, path) in found.items():
                index.setdefault(name, path)
        return index

    def _mask_path(self, name: str, size: int) -> Path:
        return self.dir / f"{name}@{size}.png"

    # -- rendering -------------------------------------------------------
    def prepare(self, roles: Iterable[str], sizes: Iterable[int]) -> None:
        """Render any missing icons in one go (later starts load from the cache)."""
        if not self.available:
            return
        sizes = list(sizes)
        missing: List[Tuple[str, int]] = []
        for role in roles:
            for name in ICONS.get(role, ((), ""))[0]:
                if all(self._mask_path(name, s).exists() for s in sizes):
                    break
                missing.extend((name, s) for s in sizes if not self._mask_path(name, s).exists())
        if not missing:
            return
        if self._index is None:
            self._index = self._build_index()
        jobs = []
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.dir / "src"
        tmp.mkdir(exist_ok=True)
        for name, size in missing:
            src = self._index.get(name)
            if not src:
                continue
            white = tmp / f"{name}.svg"
            if not white.exists():
                try:
                    white.write_text(_whiten_svg(src.read_text(errors="replace")))
                except OSError:
                    continue
            jobs.append((str(white), str(self._mask_path(name, size)), size))
        if jobs:
            self._render(jobs)

    def _render(self, jobs: List[Tuple[str, str, int]]) -> None:
        try:  # 1. CairoSVG, if installed
            import cairosvg  # type: ignore
            for svg, out, size in jobs:
                cairosvg.svg2png(url=svg, write_to=out, output_width=size, output_height=size)
            return
        except Exception:
            pass
        payload = json.dumps(jobs)
        pythons = [p for p in ("/usr/bin/python3", shutil.which("python3")) if p]
        for py in dict.fromkeys(pythons):  # 2. librsvg through the system Python (GNOME)
            try:
                r = subprocess.run([py, "-c", _RENDER_WITH_GI], input=payload, text=True,
                                   capture_output=True, timeout=60)
                if r.returncode == 0:
                    return
            except (OSError, subprocess.TimeoutExpired):
                continue
        if shutil.which("rsvg-convert"):  # 3. rsvg-convert
            for svg, out, size in jobs:
                subprocess.run(["rsvg-convert", "-w", str(size), "-h", str(size), "-o", out, svg],
                               capture_output=True, timeout=20)
            return
        logger.info("No SVG renderer found; using text icons")
        self.available = False

    def _mask(self, role: str, size: int):
        key = (role, size)
        if key not in self._masks:
            self._masks[key] = None
            for name in ICONS.get(role, ((), ""))[0]:
                p = self._mask_path(name, size)
                if not p.exists():
                    self.prepare([role], [size])
                if p.exists():
                    try:
                        self._masks[key] = Image.open(p).convert("RGBA").getchannel("A")
                        break
                    except OSError:
                        pass
        return self._masks[key]

    def get(self, role: str, color: str, size: int = 16) -> Optional[tk.PhotoImage]:
        """The icon for ``role`` in ``color`` (None if the theme has no such icon)."""
        if not self.available:
            return None
        key = (role, color, size)
        if key in self._photos:
            return self._photos[key]
        mask = self._mask(role, size)
        if mask is None:
            return None
        img = Image.new("RGBA", mask.size, color)
        img.putalpha(mask)
        photo = png_photo(self.root, img)
        self._photos[key] = photo
        return photo

    @staticmethod
    def glyph(role: str) -> str:
        return ICONS.get(role, ((), "•"))[1]


def png_photo(root: tk.Misc, img: "Image.Image") -> tk.PhotoImage:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return tk.PhotoImage(master=root, data=base64.b64encode(buf.getvalue()))


def app_icon(root: tk.Misc, path: Path, size: int) -> Optional[tk.PhotoImage]:
    """The app's PNG logo scaled smoothly to ``size`` pixels."""
    if Image is None or not path.exists():
        return None
    try:
        img = Image.open(path).convert("RGBA")
        img.thumbnail((size, size), Image.LANCZOS)
        return png_photo(root, img)
    except OSError:
        return None


# ---------------------------------------------------------------------- #
# Rounded shapes
# ---------------------------------------------------------------------- #
_corner_cache: Dict[tuple, Tuple[tk.PhotoImage, ...]] = {}


def _corners(root: tk.Misc, radius: int, fill: str, border: Optional[str]):
    """Four anti-aliased corner images (nw, ne, sw, se) of a rounded rectangle."""
    key = (str(root), radius, fill, border)
    if key in _corner_cache:
        return _corner_cache[key]
    ss = 4  # supersampling
    d = radius * 2 * ss
    img = Image.new("RGBA", (d, d), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    if border:
        draw.ellipse((0, 0, d - 1, d - 1), fill=border)
        if d - 1 - 2 * ss > ss:
            draw.ellipse((ss, ss, d - 1 - ss, d - 1 - ss), fill=fill)
    else:
        draw.ellipse((0, 0, d - 1, d - 1), fill=fill)
    img = img.resize((radius * 2, radius * 2), Image.LANCZOS)
    r = radius
    parts = (img.crop((0, 0, r, r)), img.crop((r, 0, 2 * r, r)),
             img.crop((0, r, r, 2 * r)), img.crop((r, r, 2 * r, 2 * r)))
    photos = tuple(png_photo(root, p) for p in parts)
    _corner_cache[key] = photos
    return photos


def recolor_tree(widget: tk.Misc, old: str, new: str) -> None:
    """Change the background of widget and its descendants that use ``old``."""
    try:
        if str(widget.cget("bg")).lower() == old.lower():
            widget.configure(bg=new)
    except tk.TclError:
        pass
    for child in widget.winfo_children():
        if not isinstance(child, RoundedFrame):
            recolor_tree(child, old, new)


def bind_tree(widget: tk.Misc, sequence: str, func: Callable) -> None:
    widget.bind(sequence, func, add="+")
    for child in widget.winfo_children():
        bind_tree(child, sequence, func)


class RoundedFrame(tk.Canvas):
    """
    A frame with rounded corners (and an optional 1 px border). Put children in
    ``.inner``. With ``stretch=True`` it fills the width it is given; otherwise it
    sizes itself to its content.
    """

    def __init__(self, parent, *, fill: str, radius: int = 8, border: Optional[str] = None,
                 padx: int = 0, pady: int = 0, stretch: bool = False,
                 outer: Optional[str] = None, **kw):
        outer = outer or parent.cget("bg")
        super().__init__(parent, bg=outer, highlightthickness=0, bd=0, width=1, height=1, **kw)
        self.fill, self.border, self.radius = fill, border, radius
        self.padx, self.pady, self.stretch = padx, pady, stretch
        self.inner = tk.Frame(self, bg=fill)
        self._win = self.create_window(padx, pady, window=self.inner, anchor="nw")
        self.inner.bind("<Configure>", self._fit, add="+")
        self.bind("<Configure>", self._on_resize, add="+")
        # The inner frame only gets <Configure> once it is visible, which needs the
        # canvas to have a size first: size it from the requested size when idle.
        self.after_idle(self._fit)

    def _insets(self):
        """Padding that keeps the (square) content off the rounded corners."""
        h = self.inner.winfo_reqheight() + 2 * self.pady
        w = self.inner.winfo_reqwidth() + 2 * self.padx
        r = min(self.radius, h / 2, w / 2)
        need = math.ceil(r * 0.3)  # a 45° point of the arc is 0.29 r in from both edges
        return max(self.padx, need), max(self.pady, need)

    def _fit(self, _e=None):
        if not self.winfo_exists():
            return
        px, py = self._insets()
        self.coords(self._win, px, py)
        h = self.inner.winfo_reqheight() + 2 * py
        # A stretching frame still asks for its content's width, so grids/packers that
        # don't stretch it never squeeze it below that.
        w = self.inner.winfo_reqwidth() + 2 * px
        if int(self.cget("height")) != h or int(self.cget("width")) != w:
            self.configure(width=w, height=h)

    def _on_resize(self, e):
        if self.stretch:
            self.itemconfigure(self._win, width=max(1, e.width - 2 * self._insets()[0]))
        self._draw(e.width, e.height)

    def _draw(self, w=None, h=None):
        w = w or self.winfo_width()
        h = h or self.winfo_height()
        self.delete("shape")
        if w < 6 or h < 6:  # not laid out yet
            return
        r = max(1, min(self.radius, w // 2, h // 2))
        nw, ne, sw, se = _corners(self, r, self.fill, self.border)
        t = "shape"
        self.create_rectangle(r, 0, w - r, h, fill=self.fill, width=0, tags=t)
        self.create_rectangle(0, r, w, h - r, fill=self.fill, width=0, tags=t)
        self.create_image(0, 0, image=nw, anchor="nw", tags=t)
        self.create_image(w, 0, image=ne, anchor="ne", tags=t)
        self.create_image(0, h, image=sw, anchor="sw", tags=t)
        self.create_image(w, h, image=se, anchor="se", tags=t)
        if self.border:
            b = self.border
            self.create_line(r, 0, w - r, 0, fill=b, tags=t)
            self.create_line(r, h - 1, w - r, h - 1, fill=b, tags=t)
            self.create_line(0, r, 0, h - r, fill=b, tags=t)
            self.create_line(w - 1, r, w - 1, h - r, fill=b, tags=t)
        self.tag_lower(t)

    def set_style(self, fill: Optional[str] = None, border: Optional[str] = "keep") -> None:
        if fill and fill != self.fill:
            recolor_tree(self.inner, self.fill, fill)
            self.fill = fill
        if border != "keep":
            self.border = border
        self._draw()


class RoundButton(RoundedFrame):
    """A rounded button with an optional theme icon, hover colour and disabled state."""

    def __init__(self, parent, icons: Optional[IconTheme], *, text: str = "",
                 icon: Optional[str] = None, command: Optional[Callable] = None,
                 fill: Optional[str] = None, hover: str = "#444444", fg: str = "#ffffff",
                 muted: str = "#888888", font=None, icon_size: int = 16, radius: int = 6,
                 padx: int = 10, pady: int = 5, stretch: bool = False, anchor: str = "center",
                 compound: str = "left", border: Optional[str] = None, **kw):
        fill = fill or parent.cget("bg")
        super().__init__(parent, fill=fill, radius=radius, border=border, padx=0, pady=0,
                         stretch=stretch, **kw)
        self.icons, self.icon_role, self.icon_size = icons, icon, icon_size
        self.command, self.hover_fill, self.fg, self.muted = command, hover, fg, muted
        self._bg = fill
        self._enabled = True
        self._hovering = False
        self.label = tk.Label(self.inner, bg=fill, fg=fg, font=font, compound=compound,
                              padx=padx, pady=pady, anchor=anchor, cursor="hand2", bd=0)
        self.label.pack(fill="both", expand=True)
        self.configure(cursor="hand2")
        self.set_text(text)
        bind_tree(self, "<Enter>", self._enter)
        bind_tree(self, "<Leave>", self._leave)
        bind_tree(self, "<Button-1>", self._click)

    # appearance --------------------------------------------------------
    def _icon_image(self):
        if not self.icon_role or not self.icons:
            return None
        return self.icons.get(self.icon_role, self.fg if self._enabled else self.muted,
                              self.icon_size)

    def set_text(self, text: str = None, icon: Optional[str] = "keep") -> None:
        if icon != "keep":
            self.icon_role = icon
        if text is not None:
            self._text = text
        img = self._icon_image()
        label = self._text
        if img is None and self.icon_role:
            glyph = IconTheme.glyph(self.icon_role)
            label = f"{glyph}  {label}" if label else glyph
        sep = "  " if img is not None and label else ""
        self.label.configure(image=img or "", text=(sep + label) if self.label.cget(
            "compound") == "left" else (label + sep))
        self.after_idle(self._fit)

    def set_fg(self, fg: str) -> None:
        self.fg = fg
        self.label.configure(fg=fg if self._enabled else self.muted)
        self.set_text()

    def set_fill(self, fill: str) -> None:
        self._bg = fill
        if not self._hovering:
            self.set_style(fill=fill)

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = enabled
        cursor = "hand2" if enabled else "arrow"
        self.configure(cursor=cursor)
        self.label.configure(fg=self.fg if enabled else self.muted, cursor=cursor)
        self.set_text()

    # events ------------------------------------------------------------
    def _enter(self, _e=None):
        if self._enabled and not self._hovering:
            self._hovering = True
            self.set_style(fill=self.hover_fill)

    def _leave(self, e=None):
        # Leaving the label for the canvas edge is not leaving the button.
        if e is not None:
            w = self.winfo_containing(e.x_root, e.y_root)
            if w is not None and (w is self or str(w).startswith(str(self) + ".")):
                return
        self._hovering = False
        self.set_style(fill=self._bg)

    def _click(self, _e=None):
        if self._enabled and self.command:
            self.command()

    # compatibility with tk.Label-style calls -----------------------------
    def cget(self, key):
        if key in ("text",):
            return self._text
        return super().cget(key)
