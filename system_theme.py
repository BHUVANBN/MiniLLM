"""
Follow the operating system's look: dark/light mode, accent colour, fonts and text size.

On GNOME (e.g. Ubuntu) the installed GTK theme itself is parsed (``Yaru-sage-dark``,
``Adwaita``, ...), so the window, sidebar, header bar, buttons, links and selection
colours match native apps exactly. Elsewhere a palette is built from the dark/light
preference and the accent colour. ``watch()`` reports theme changes while the app runs.
"""

from __future__ import annotations

import logging
import platform
import re
import shutil
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Optional

logger = logging.getLogger("minillm.theme")

# GNOME 47+ accent colours (libadwaita)
ADWAITA_ACCENTS = {
    "blue": "#3584e4", "teal": "#2190a4", "green": "#3a944a", "yellow": "#c88800",
    "orange": "#ed5b00", "red": "#e62d42", "pink": "#d56199", "purple": "#9141ac",
    "slate": "#6f8396",
}
# Ubuntu Yaru accent variants (theme name suffix -> accent)
YARU_ACCENTS = {
    "": "#E95420", "bark": "#787859", "sage": "#657B69", "olive": "#4B8501",
    "viridian": "#03875B", "prussiangreen": "#308280", "blue": "#0073E5",
    "purple": "#7764D8", "magenta": "#B34CB3", "red": "#DA3450", "yellow": "#C88800",
    "wartybrown": "#B39169",
}
DEFAULT_ACCENT = "#3584e4"


# ---------------------------------------------------------------------- #
# Colour helpers
# ---------------------------------------------------------------------- #
def _rgb(color: str):
    c = color.strip().lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


def _hex(rgb) -> str:
    return "#%02x%02x%02x" % tuple(max(0, min(255, round(v))) for v in rgb)


def mix(a: str, b: str, t: float) -> str:
    """Blend colour a towards b by t (0..1)."""
    ra, rb = _rgb(a), _rgb(b)
    return _hex(tuple(x + (y - x) * t for x, y in zip(ra, rb)))


def luminance(color: str) -> float:
    def ch(v):
        v /= 255
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    r, g, b = (ch(v) for v in _rgb(color))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: str, b: str) -> float:
    la, lb = sorted((luminance(a), luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def readable_on(bg: str, preferred: str, fallback: str, minimum: float = 4.5) -> str:
    """preferred if it contrasts enough with bg, else lighten/darken it until it does."""
    if contrast(bg, preferred) >= minimum:
        return preferred
    target = "#ffffff" if luminance(bg) < 0.5 else "#000000"
    for t in (0.2, 0.35, 0.5, 0.65, 0.8):
        c = mix(preferred, target, t)
        if contrast(bg, c) >= minimum:
            return c
    return fallback


def _normalize(value: str) -> Optional[str]:
    value = value.strip().lower()
    if value in ("white",):
        return "#ffffff"
    if value in ("black",):
        return "#000000"
    if re.fullmatch(r"#[0-9a-f]{3}|#[0-9a-f]{6}", value):
        return value if len(value) == 7 else "#" + "".join(ch * 2 for ch in value[1:])
    return None


# ---------------------------------------------------------------------- #
# Detection
# ---------------------------------------------------------------------- #
@dataclass
class SystemAppearance:
    dark: bool = True
    theme_name: str = ""
    accent: str = DEFAULT_ACCENT
    font_family: str = ""
    font_size: int = 10
    mono_family: str = ""
    text_scale: float = 1.0
    source: str = "default"           # gtk-theme | gnome | windows | macos | default
    icon_theme: str = ""
    button_radius: int = 6             # px, from the GTK theme when available
    card_radius: int = 12
    gtk: Dict[str, str] = field(default_factory=dict)  # colours parsed from the GTK theme

    def describe(self) -> str:
        mode = "dark" if self.dark else "light"
        name = self.theme_name or self.source
        font = f" · {self.font_family} {self.font_size}" if self.font_family else ""
        scale = f" · text ×{self.text_scale:g}" if abs(self.text_scale - 1) > 0.01 else ""
        return f"{name} ({mode}){font}{scale}"


def _gsettings(key: str, schema: str = "org.gnome.desktop.interface") -> Optional[str]:
    if not shutil.which("gsettings"):
        return None
    try:
        out = subprocess.run(["gsettings", "get", schema, key], capture_output=True,
                             text=True, timeout=3)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip().strip("'\"")


def _parse_font(spec: str):
    """'Google Sans Flex 10' -> ('Google Sans Flex', 10)."""
    m = re.match(r"^(.*?)[ ,]+(\d+(?:\.\d+)?)$", spec or "")
    if not m:
        return spec or "", 10
    return m.group(1).strip(), max(6, round(float(m.group(2))))


def _theme_dirs(name: str):
    for base in (Path.home() / ".local/share/themes", Path.home() / ".themes",
                 Path("/usr/local/share/themes"), Path("/usr/share/themes")):
        d = base / name
        if d.is_dir():
            yield d


def _read_theme_css(name: str) -> str:
    """CSS text of a GTK theme (GTK 4 preferred, then GTK 3); handles .gresource bundles."""
    for d in _theme_dirs(name):
        for gtk in ("gtk-4.0", "gtk-3.0"):
            folder = d / gtk
            res = folder / "gtk.gresource"
            if res.exists() and shutil.which("gresource"):
                try:
                    listing = subprocess.run(["gresource", "list", str(res)],
                                             capture_output=True, text=True, timeout=5).stdout
                    path = next((p for p in listing.split() if p.endswith("/gtk.css")), None)
                    if path:
                        css = subprocess.run(["gresource", "extract", str(res), path],
                                             capture_output=True, text=True, timeout=5).stdout
                        if "@define-color" in css:
                            return css
                except (OSError, subprocess.TimeoutExpired):
                    pass
            css_file = folder / "gtk.css"
            if css_file.exists():
                try:
                    css = css_file.read_text(encoding="utf-8", errors="replace")
                    if "@define-color" in css:
                        return css
                except OSError:
                    pass
    return ""


def parse_gtk_colors(css: str) -> Dict[str, str]:
    """Pull the colours MiniLLM needs out of a GTK theme stylesheet."""
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)  # comments hide selectors
    colors: Dict[str, str] = {}
    for name, value in re.findall(r"@define-color\s+([a-z_]+)\s+([^;]+);", css):
        if name not in colors:
            v = _normalize(value)
            if v:
                colors[name] = v

    def rule(selector: str) -> str:
        m = re.search(r"(?:^|[},])\s*" + re.escape(selector) + r"\s*\{([^{}]*)\}", css)
        return m.group(1) if m else ""

    def first_hex(text: str, prop_pattern: str) -> Optional[str]:
        m = re.search(prop_pattern + r"[^;]*?(#[0-9a-fA-F]{6}|#[0-9a-fA-F]{3})\b", text)
        return _normalize(m.group(1)) if m else None

    def last_hex(text: str, prop: str) -> Optional[str]:
        m = re.search(prop + r"([^;]+);", text)
        found = re.findall(r"#[0-9a-fA-F]{6}\b|#[0-9a-fA-F]{3}\b", m.group(1)) if m else []
        return _normalize(found[-1]) if found else None  # gradients: the visible colour

    extras = {
        "headerbar": last_hex(rule("headerbar"), r"background(?:-color|-image)?:"),
        "sidebar": first_hex(rule(".sidebar"), r"background-color:"),
        "button": first_hex(rule("button"), r"background(?:-image|-color)?:"),
        "button_hover": first_hex(rule("button:hover"), r"background-image: image\("),
        "suggested": first_hex(rule("button.suggested-action"), r"background(?:-image|-color)?:"),
        "link": first_hex(rule("link"), r"(?<![-\w])color:"),
        "entry": first_hex(rule("entry"), r"background-color:"),
        "popover": first_hex(rule("popover.background > contents"), r"background-color:"),
    }
    for key, sel in (("button_radius", "button"), ("entry_radius", "entry"),
                     ("card_radius", ".card")):
        m = re.search(r"border-radius:\s*(\d+)px", rule(sel))
        if m:
            colors[key] = m.group(1)
    # The sidebar comment block precedes ".sidebar" in Yaru; search more loosely if needed.
    if not extras["sidebar"]:
        m = re.search(r"\.sidebar\s*\{[^}]*background-color:\s*(#[0-9a-fA-F]{3,6})", css)
        extras["sidebar"] = _normalize(m.group(1)) if m else None
    colors.update({k: v for k, v in extras.items() if v})
    return colors


def detect() -> SystemAppearance:
    """Best-effort detection of the desktop's appearance."""
    app = SystemAppearance()
    system = platform.system()
    try:
        if system == "Linux":
            _detect_gnome(app)
        elif system == "Windows":
            _detect_windows(app)
        elif system == "Darwin":
            _detect_macos(app)
    except Exception as e:  # never let theming break the app
        logger.warning(f"Could not read the system theme: {e}")
    return app


def _detect_gnome(app: SystemAppearance) -> None:
    scheme = _gsettings("color-scheme")
    theme = _gsettings("gtk-theme") or ""
    if scheme is None and not theme:
        return
    app.source = "gnome"
    if scheme in ("prefer-dark",):
        app.dark = True
    elif scheme in ("prefer-light", "default"):
        app.dark = theme.lower().endswith("-dark") if scheme == "default" else False
    else:
        app.dark = theme.lower().endswith("-dark")

    # Pick the theme variant that GTK apps actually use for the current mode.
    variant = theme
    if app.dark and not theme.lower().endswith("-dark") and any(_theme_dirs(theme + "-dark")):
        variant = theme + "-dark"
    elif not app.dark and theme.lower().endswith("-dark") and any(_theme_dirs(theme[:-5])):
        variant = theme[:-5]
    app.theme_name = variant

    accent_name = _gsettings("accent-color")
    yaru = re.fullmatch(r"yaru(?:-([a-z]+))?(?:-dark)?", variant.lower())
    if yaru and yaru.group(1) in YARU_ACCENTS:
        app.accent = YARU_ACCENTS[yaru.group(1) or ""]
    elif yaru:
        app.accent = YARU_ACCENTS[""]
    elif accent_name in ADWAITA_ACCENTS:
        app.accent = ADWAITA_ACCENTS[accent_name]

    css = _read_theme_css(variant) if variant else ""
    if css:
        app.gtk = parse_gtk_colors(css)
        app.source = "gtk-theme"
        app.accent = app.gtk.get("accent_color") or app.gtk.get("theme_selected_bg_color") \
            or app.accent
        bg = app.gtk.get("theme_bg_color")
        if bg:
            app.dark = luminance(bg) < 0.3

    app.icon_theme = _gsettings("icon-theme") or ""
    for key in ("button_radius", "card_radius"):
        try:
            setattr(app, key, int(app.gtk.pop(key)))
        except (KeyError, ValueError):
            pass
    app.gtk.pop("entry_radius", None)
    app.font_family, app.font_size = _parse_font(_gsettings("font-name") or "")
    app.mono_family, _ = _parse_font(_gsettings("monospace-font-name") or "")
    try:
        app.text_scale = float(_gsettings("text-scaling-factor") or 1.0)
    except ValueError:
        app.text_scale = 1.0


def _detect_windows(app: SystemAppearance) -> None:
    import winreg  # type: ignore
    app.source = "windows"
    key = winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                         r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize")
    app.dark = winreg.QueryValueEx(key, "AppsUseLightTheme")[0] == 0
    try:
        dwm = winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\DWM")
        abgr = winreg.QueryValueEx(dwm, "AccentColor")[0]
        app.accent = "#%02x%02x%02x" % (abgr & 0xFF, (abgr >> 8) & 0xFF, (abgr >> 16) & 0xFF)
    except OSError:
        pass
    app.font_family, app.font_size = "Segoe UI", 10


def _detect_macos(app: SystemAppearance) -> None:
    app.source = "macos"
    out = subprocess.run(["defaults", "read", "-g", "AppleInterfaceStyle"],
                         capture_output=True, text=True, timeout=3)
    app.dark = "Dark" in out.stdout
    app.accent = "#007aff"
    app.font_family, app.font_size = "SF Pro Text", 13


def detect_variants() -> Dict[str, "SystemAppearance"]:
    """
    The desktop theme in both modes: {"dark": ..., "light": ..., "system": <the active one>}.
    For Yaru-sage-dark the light variant is Yaru-sage (and vice versa), so a dark/light
    switch in the app still uses the theme's own colours.
    """
    import dataclasses
    current = detect()
    name = current.theme_name
    if current.dark:
        other = name[:-5] if name.lower().endswith("-dark") else ""
    else:
        other = name + "-dark" if name and any(_theme_dirs(name + "-dark")) else ""
    counterpart = dataclasses.replace(current, dark=not current.dark, gtk={},
                                      theme_name=other or name)
    css = _read_theme_css(other) if other else ""
    if css:
        counterpart.gtk = parse_gtk_colors(css)
        for key in ("button_radius", "card_radius", "entry_radius"):
            counterpart.gtk.pop(key, None)
        counterpart.accent = (counterpart.gtk.get("accent_color")
                              or counterpart.gtk.get("theme_selected_bg_color") or current.accent)
    dark, light = (current, counterpart) if current.dark else (counterpart, current)
    return {"dark": dark, "light": light, "system": current}


def fingerprint() -> str:
    """Cheap summary of the appearance settings, to notice changes."""
    keys = [_gsettings(k) or "" for k in WATCHED_KEYS]
    return "|".join(keys)


# ---------------------------------------------------------------------- #
# Palette
# ---------------------------------------------------------------------- #
def build_palette(app: SystemAppearance) -> Dict[str, str]:
    """MiniLLM colour palette (same keys as chatgpt_ui.THEMES) for the detected appearance."""
    g = app.gtk
    dark = app.dark
    white, black = "#ffffff", "#000000"
    fg = g.get("theme_fg_color") or ("#f7f7f7" if dark else "#1e1e1e")
    window = g.get("theme_bg_color") or ("#2c2c2c" if dark else "#fafafa")
    base = g.get("theme_base_color") or g.get("content_view_bg") or (
        "#272727" if dark else "#ffffff")
    accent = app.accent or DEFAULT_ACCENT
    sel_fg = g.get("theme_selected_fg_color") or white
    border = g.get("borders") or (mix(window, black, 0.45) if dark else mix(window, black, 0.14))
    button = g.get("button") or mix(window, fg, 0.10 if dark else 0.06)
    suggested = g.get("suggested") or accent
    sidebar = g.get("sidebar") or (mix(window, black, 0.05) if dark else mix(window, black, 0.03))
    header = g.get("headerbar") or mix(window, black, 0.2 if dark else 0.03)
    if not dark and luminance(header) < 0.5:  # some light themes have dark header bars
        header = window
    muted = g.get("insensitive_fg_color") or mix(fg, base, 0.45)

    return {
        "bg": window,
        "sidebar": sidebar,
        "sidebar_hover": mix(sidebar, fg, 0.07),
        "sidebar_active": button,
        "header": header,
        "chat_bg": base,
        "user_bubble": button,
        "text": fg,
        "text_dim": mix(fg, base, 0.3),
        "muted": readable_on(base, muted, mix(fg, base, 0.35), 3.0),
        "input_bg": g.get("entry") if g.get("entry") and g.get("entry") != base
        else mix(base, fg, 0.05 if dark else 0.02),
        "border": border,
        "button": suggested,
        "button_text": readable_on(suggested, sel_fg, white if dark else black),
        "button_hover": mix(suggested, white, 0.12),
        "highlight": accent,
        "link": readable_on(base, g.get("link") or accent, fg),
        "code_bg": g.get("text_view_bg") if dark and g.get("text_view_bg")
        else mix(base, fg, 0.06 if dark else 0.04),
        "code_fg": fg,
        "danger": g.get("error_color") or "#e01b24",
        "success": g.get("success_color") or "#2ec27e",
        "warning": g.get("warning_color") or "#e5a50a",
        "listen": accent,
        "speak": g.get("success_color") or "#2ec27e",
        "meter_bg": button,
        "chip": mix(base, fg, 0.04),
        "chip_hover": mix(base, fg, 0.09),
        "select_bg": accent,
        "select_fg": readable_on(accent, sel_fg, white if dark else black, 3.0),
        "tooltip_bg": g.get("popover") or ("#1d1d1d" if dark else "#ffffff"),
        "tooltip_fg": fg,
    }


# ---------------------------------------------------------------------- #
# Change notifications
# ---------------------------------------------------------------------- #
WATCHED_KEYS = ("color-scheme", "gtk-theme", "icon-theme", "accent-color", "font-name",
                "monospace-font-name", "text-scaling-factor")


def watch(callback: Callable[[], None]) -> Optional[subprocess.Popen]:
    """Call callback() (from a worker thread) whenever the GNOME appearance changes."""
    if platform.system() != "Linux" or not shutil.which("gsettings"):
        return None
    try:
        proc = subprocess.Popen(["gsettings", "monitor", "org.gnome.desktop.interface"],
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    except OSError:
        return None

    def run():
        for line in proc.stdout:
            key = line.split(":", 1)[0].strip()
            if key in WATCHED_KEYS:
                callback()

    threading.Thread(target=run, name="theme-watch", daemon=True).start()
    return proc


if __name__ == "__main__":  # print what was detected
    a = detect()
    print(a.describe(), "| accent", a.accent, "| source", a.source)
    for k, v in build_palette(a).items():
        print(f"  {k:15s} {v}")
