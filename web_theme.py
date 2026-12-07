"""
Desktop look for the web interface.

Builds one stylesheet from the operating system's appearance (see ``system_theme``):
the GTK theme's colours for both dark and light mode, accent colour, corner radii,
fonts, and the icon theme's symbolic icons (as CSS masks, so they take the text colour
like GTK symbolic icons). The page shows the desktop's dark/light mode by default and
can be switched to dark or light. The stylesheet is re-generated when the desktop
theme changes, so an open page follows it live.
"""

from __future__ import annotations

import base64
import io
import logging
from pathlib import Path
from typing import Dict, Optional

import system_theme
from system_theme import build_palette, mix
from ui_kit import ICONS, IconTheme

logger = logging.getLogger("minillm.web")

APP_ICON = Path(__file__).resolve().parent / "assets" / "minillm.png"


def logo_data_uri(size: int = 64) -> str:
    """The app logo as a small PNG data URI."""
    try:
        from PIL import Image
        img = Image.open(APP_ICON).convert("RGBA")
        img.thumbnail((size, size), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, "PNG")
        data = buf.getvalue()
    except Exception:
        try:
            data = APP_ICON.read_bytes()
        except OSError:
            return ""
    return "data:image/png;base64," + base64.b64encode(data).decode()


def _vars(p: Dict[str, str], radius_btn: int, radius_card: int) -> str:
    """Gradio theme variables + MiniLLM variables for one palette."""
    v = {
        # Gradio's own variables
        "body-background-fill": p["chat_bg"],
        "background-fill-primary": p["chat_bg"],
        "background-fill-secondary": p["sidebar"],
        "block-background-fill": p["chat_bg"],
        "block-border-color": p["border"],
        "block-border-width": "0px",
        "block-label-background-fill": p["chat_bg"],
        "block-label-text-color": p["muted"],
        "block-title-text-color": p["text"],
        "panel-background-fill": p["chat_bg"],
        "border-color-primary": p["border"],
        "border-color-accent": p["highlight"],
        "body-text-color": p["text"],
        "body-text-color-subdued": p["muted"],
        "block-info-text-color": p["muted"],
        "input-background-fill": p["input_bg"],
        "input-background-fill-focus": p["input_bg"],
        "input-background-fill-hover": p["input_bg"],
        "input-border-color": p["border"],
        "input-border-color-focus": p["highlight"],
        "input-border-color-hover": p["border"],
        "input-placeholder-color": p["muted"],
        "input-shadow": "none",
        "input-shadow-focus": "none",
        "button-primary-background-fill": p["button"],
        "button-primary-background-fill-hover": p["button_hover"],
        "button-primary-text-color": p["button_text"],
        "button-primary-text-color-hover": p["button_text"],
        "button-primary-border-color": p["button"],
        "button-primary-border-color-hover": p["button_hover"],
        "button-secondary-background-fill": "transparent",
        "button-secondary-background-fill-hover": p["chip_hover"],
        "button-secondary-text-color": p["text"],
        "button-secondary-text-color-hover": p["text"],
        "button-secondary-border-color": "transparent",
        "button-secondary-border-color-hover": "transparent",
        "button-cancel-background-fill": p["danger"],
        "button-cancel-text-color": "#ffffff",
        "button-primary-shadow": "none", "button-primary-shadow-hover": "none",
        "button-secondary-shadow": "none", "button-secondary-shadow-hover": "none",
        "button-transform-hover": "none", "button-transform-active": "none",
        "color-accent": p["highlight"],
        "color-accent-soft": mix(p["highlight"], p["chat_bg"], 0.75),
        "link-text-color": p["link"], "link-text-color-hover": p["link"],
        "link-text-color-visited": p["link"], "link-text-color-active": p["link"],
        "code-background-fill": p["code_bg"],
        "loader-color": p["highlight"],
        "slider-color": p["highlight"],
        "checkbox-background-color": p["input_bg"],
        "checkbox-background-color-selected": p["select_bg"],
        "checkbox-border-color": p["border"],
        "checkbox-border-color-selected": p["select_bg"],
        "checkbox-label-background-fill": "transparent",
        "checkbox-label-background-fill-hover": p["chip_hover"],
        "checkbox-label-background-fill-selected": p["sidebar_active"],
        "checkbox-label-border-color": "transparent",
        "checkbox-label-text-color": p["text"],
        "checkbox-label-text-color-selected": p["text"],
        "table-border-color": p["border"],
        "table-even-background-fill": p["chat_bg"],
        "table-odd-background-fill": mix(p["chat_bg"], p["text"], 0.03),
        "shadow-drop": "none", "shadow-drop-lg": "0 8px 30px rgba(0,0,0,.35)",
        "radius-xxs": "2px", "radius-xs": "3px", "radius-sm": f"{radius_btn}px",
        "radius-md": f"{radius_btn}px", "radius-lg": f"{radius_card}px",
        "radius-xl": f"{radius_card}px", "radius-xxl": f"{radius_card}px",
        "button-large-radius": f"{radius_btn}px", "button-medium-radius": f"{radius_btn}px",
        "button-small-radius": f"{radius_btn}px", "input-radius": f"{radius_btn}px",
        "block-radius": f"{radius_card}px", "container-radius": f"{radius_card}px",
        "checkbox-border-radius": "4px",
        # MiniLLM's own
        "mi-sidebar": p["sidebar"], "mi-sidebar-hover": p["sidebar_hover"],
        "mi-sidebar-active": p["sidebar_active"], "mi-chat": p["chat_bg"],
        "mi-bubble": p["user_bubble"], "mi-input": p["input_bg"], "mi-border": p["border"],
        "mi-text": p["text"], "mi-dim": p["text_dim"], "mi-muted": p["muted"],
        "mi-accent": p["highlight"], "mi-button": p["button"],
        "mi-button-hover": p["button_hover"], "mi-button-text": p["button_text"],
        "mi-chip": p["chip"], "mi-chip-hover": p["chip_hover"], "mi-code": p["code_bg"],
        "mi-danger": p["danger"], "mi-success": p["success"], "mi-warning": p["warning"],
        "mi-meter": p["meter_bg"], "mi-select": p["select_bg"],
        "mi-select-text": p["select_fg"], "mi-tooltip": p["tooltip_bg"],
        "mi-r": f"{radius_btn}px", "mi-rc": f"{radius_card}px",
    }
    return "\n".join(f"  --{k}: {val} !important;" for k, val in v.items())


def icon_css(theme_name: str) -> str:
    """One CSS class per icon role: .mi-i-<role>::before is the theme's icon."""
    icons = IconTheme(None, theme_name)
    rules = []
    for role in ICONS:
        uri = icons.svg_data_uri(role) if icons.chain else None
        if uri:
            rules.append(f'.mi-i-{role}::before, .mi-ic-{role} {{ -webkit-mask-image: url("{uri}"); '
                         f'mask-image: url("{uri}"); }}')
        else:  # no icon theme: fall back to the text symbol
            glyph = IconTheme.glyph(role).replace('"', '\\"')
            rules.append(f'.mi-i-{role}::before {{ content: "{glyph}" !important; '
                         f'background: none !important; -webkit-mask: none !important; '
                         f'mask: none !important; width: auto !important; }}')
    return "\n".join(rules)


STATIC_CSS = r"""
/* ---- frame ---------------------------------------------------------- */
html, body { background: var(--mi-chat) !important; margin: 0 !important; padding: 0 !important; }
.gradio-container, .gradio-container > div, .gradio-container .main, .gradio-container .wrap,
.app, .contain, gradio-app { max-width: none !important; }
.gradio-container .contain > .column, .gradio-container .contain > div { padding: 0 !important; margin: 0 !important; }
footer, .show-api { display: none !important; }
.gradio-container { max-width: 100% !important; width: 100% !important; padding: 0 !important;
  margin: 0 !important; font-family: var(--font) !important; }
.gradio-container > .main, .gradio-container main, .gradio-container .wrap.main { padding: 0 !important; }
.gradio-container .contain, main.contain { padding: 0 !important; max-width: 100% !important; }
#mi-theme { display: none !important; }
* { scrollbar-width: thin; scrollbar-color: var(--mi-border) transparent; }
.mi-hidden { position: absolute !important; width: 1px !important; height: 1px !important;
  overflow: hidden !important; opacity: 0 !important; pointer-events: none !important;
  left: -9999px !important; }
#mi-app { gap: 0 !important; height: 100vh; flex-wrap: nowrap !important; align-items: stretch; }

/* ---- icons ---------------------------------------------------------- */
[class*="mi-i-"]::before { content: ""; display: inline-block; width: 1.15em; height: 1.15em;
  background-color: currentColor; -webkit-mask-size: contain; mask-size: contain;
  -webkit-mask-repeat: no-repeat; mask-repeat: no-repeat; -webkit-mask-position: center;
  mask-position: center; vertical-align: -0.2em; flex: none; }
button[class*="mi-i-"] { gap: .6em !important; }
.mi-ic { display: inline-block; width: 1.15em; height: 1.15em; background-color: currentColor;
  -webkit-mask-size: contain; mask-size: contain; -webkit-mask-repeat: no-repeat;
  mask-repeat: no-repeat; -webkit-mask-position: center; mask-position: center;
  vertical-align: -0.2em; flex: none; }

/* ---- sidebar -------------------------------------------------------- */
#mi-sidebar { background: var(--mi-sidebar) !important; border-right: 1px solid var(--mi-border);
  padding: 14px 10px 12px !important; gap: 4px !important; height: 100vh;
  min-width: 270px !important; max-width: 270px !important; flex: 0 0 270px !important;
  overflow: hidden; display: flex !important; flex-direction: column !important; }
#mi-brand { display: flex; align-items: center; gap: 10px; padding: 0 4px 10px;
  font-size: 1.3em; font-weight: 700; color: var(--mi-text); }
#mi-brand img { width: 28px; height: 28px; border-radius: 7px; }
.mi-section { font-size: .72em; font-weight: 700; letter-spacing: .04em; color: var(--mi-muted);
  padding: 12px 6px 4px; }
#mi-new { background: var(--mi-button) !important; color: var(--mi-button-text) !important;
  border-radius: var(--mi-r) !important; font-weight: 700 !important; min-height: 40px;
  justify-content: center !important; }
#mi-new:hover { background: var(--mi-button-hover) !important; }
.mi-nav { font-size: var(--text-md) !important; justify-content: flex-start !important; background: transparent !important;
  color: var(--mi-text) !important; border: none !important; border-radius: var(--mi-r) !important;
  font-weight: 400 !important; padding: 8px 12px !important; min-height: 38px; width: 100%;
  box-shadow: none !important; }
.mi-nav:hover { background: var(--mi-sidebar-hover) !important; }
#mi-chats { flex: 1 1 0 !important; overflow-y: auto !important; padding: 0 !important;
  background: transparent !important; min-height: 0 !important; }
#mi-chats .wrap { display: flex !important; flex-direction: column !important; gap: 2px !important; }
#mi-chats label { width: 100% !important; margin: 0 !important; padding: 8px 12px !important;
  border-radius: var(--mi-r) !important; background: transparent !important; border: none !important;
  box-shadow: none !important; cursor: pointer; white-space: nowrap; overflow: hidden; }
#mi-chats label span { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
#mi-chats label:hover { background: var(--mi-sidebar-hover) !important; }
#mi-chats label.selected, #mi-chats label:has(input:checked) { background: var(--mi-sidebar-active) !important; }
#mi-chats input { display: none !important; }
#mi-chats label { position: relative !important; padding-right: 38px !important; }
.mi-dots { position: absolute; right: 6px; top: 50%; transform: translateY(-50%); width: 28px;
  height: 28px; border: none; border-radius: var(--mi-r); background: transparent;
  color: var(--mi-dim); cursor: pointer; display: none; align-items: center;
  justify-content: center; padding: 0; }
#mi-chats label:hover .mi-dots, #mi-chats label.selected .mi-dots,
#mi-chats label:has(input:checked) .mi-dots, .mi-dots:focus-visible { display: inline-flex; }
.mi-dots:hover { background: var(--mi-chip-hover); color: var(--mi-text); }
#mi-chatmenu { position: fixed; z-index: 200; min-width: 170px; padding: 5px;
  background: var(--mi-input); border: 1px solid var(--mi-border); border-radius: var(--mi-rc);
  box-shadow: 0 8px 28px rgba(0,0,0,.35); display: flex; flex-direction: column; gap: 2px; }
#mi-chatmenu button { display: flex; align-items: center; gap: 10px; width: 100%; padding: 8px 12px;
  border: none; background: transparent; color: var(--mi-text); font: inherit; text-align: left;
  border-radius: var(--mi-r); cursor: pointer; }
#mi-chatmenu button:hover, #mi-chatmenu button:focus-visible { background: var(--mi-chip-hover);
  outline: none; }
#mi-chatmenu button.danger { color: var(--mi-danger); }
#mi-dialog, #mi-chatmenu, #mi-dialog *, #mi-chatmenu * { font-family: var(--font) !important; }
#mi-dialog { position: fixed; inset: 0; z-index: 300; background: rgba(0,0,0,.45);
  display: flex; align-items: center; justify-content: center; }
#mi-dialog .card { width: min(420px, 92vw); background: var(--mi-chat); color: var(--mi-text);
  border: 1px solid var(--mi-border); border-radius: var(--mi-rc); padding: 20px 22px;
  box-shadow: 0 10px 40px rgba(0,0,0,.4); display: flex; flex-direction: column; gap: 12px; }
#mi-dialog .title { font-weight: 700; font-size: 1.15em; }
#mi-dialog .text { color: var(--mi-dim); }
#mi-dialog .text:empty { display: none; }
#mi-dialog input { font: inherit; color: var(--mi-text); background: var(--mi-input);
  border: 1px solid var(--mi-border); border-radius: var(--mi-r); padding: 9px 12px; outline: none; }
#mi-dialog input:focus { border-color: var(--mi-accent); }
#mi-dialog .buttons { display: flex; justify-content: flex-end; gap: 8px; margin-top: 4px; }
#mi-dialog .buttons button { font: inherit; font-weight: 600; padding: 8px 18px; cursor: pointer;
  border-radius: var(--mi-r); border: 1px solid var(--mi-border); background: transparent;
  color: var(--mi-text); }
#mi-dialog .buttons button:hover { background: var(--mi-chip-hover); }
#mi-dialog .buttons .ok { background: var(--mi-button); color: var(--mi-button-text);
  border-color: var(--mi-button); }
#mi-dialog .buttons .ok:hover { background: var(--mi-button-hover); }
#mi-dialog .buttons .ok.danger { background: var(--mi-danger); border-color: var(--mi-danger);
  color: #ffffff; }
#mi-docs-section { flex: 0 0 auto !important; margin-top: auto !important; gap: 4px !important;
  min-height: 0 !important; }
#mi-status { border-top: 1px solid var(--mi-border); padding: 10px 6px 2px; color: var(--mi-dim);
  font-size: .9em; display: flex; gap: 8px; align-items: flex-start; }
#mi-status .dot { width: 9px; height: 9px; border-radius: 50%; margin-top: .4em; flex: none; }

/* ---- header --------------------------------------------------------- */
#mi-main { height: 100vh; display: flex !important; flex-direction: column !important;
  flex-wrap: nowrap !important; overflow: hidden !important;
  gap: 0 !important; padding: 0 !important; min-width: 0 !important; background: var(--mi-chat); }
/* Gradio columns wrap by default: a long chat would push the conversation and the input
   into a second, off-screen column. Keep every column in one line; the chat scrolls. */
#mi-sidebar, #mi-body, #mi-empty, #mi-docs-section, #mi-settings-card { flex-wrap: nowrap !important; }
#mi-header, #mi-banner, #mi-voice, #mi-input, #mi-hint, #mi-actions { flex-shrink: 0 !important; }
#mi-chat > .wrapper, #mi-chat .bubble-wrap { height: 100% !important; max-height: 100% !important;
  min-height: 0 !important; }
#mi-chat .bubble-wrap { overflow-y: auto !important; }
#mi-header { padding: 10px 16px 8px !important; border-bottom: 1px solid var(--mi-border);
  gap: 8px !important; align-items: center !important; flex-wrap: nowrap !important;
  flex: none !important; }
#mi-header > * { flex: none !important; min-width: 0 !important; }
#mi-header .mi-spacer { flex: 1 1 auto !important; }
#mi-mode { padding: 3px !important; background: var(--mi-input) !important;
  border: 1px solid var(--mi-border) !important; border-radius: calc(var(--mi-r) + 3px) !important;
  width: auto !important; }
#mi-mode .wrap { gap: 2px !important; flex-wrap: nowrap !important; }
#mi-mode label { padding: 5px 12px !important; border-radius: var(--mi-r) !important; margin: 0 !important;
  background: transparent !important; border: none !important; box-shadow: none !important;
  cursor: pointer; color: var(--mi-text) !important; }
#mi-mode label:hover { background: var(--mi-chip-hover) !important; }
#mi-mode label.selected, #mi-mode label:has(input:checked) { background: var(--mi-sidebar-active) !important; }
#mi-mode input { display: none !important; }
#mi-mode label span::before { content: ""; display: inline-block; width: 1.15em; height: 1.15em;
  background-color: currentColor; -webkit-mask-size: contain; mask-size: contain;
  -webkit-mask-repeat: no-repeat; mask-repeat: no-repeat; vertical-align: -0.2em; margin-right: .5em; }
#mi-mode label:nth-child(1) span::before { -webkit-mask-image: var(--mi-icon-chat); mask-image: var(--mi-icon-chat); }
#mi-mode label:nth-child(2) span::before { -webkit-mask-image: var(--mi-icon-documents); mask-image: var(--mi-icon-documents); }
#mi-model { width: 220px !important; background: transparent !important; }
#mi-model .wrap, #mi-model .wrap-inner { background: var(--mi-input) !important;
  border-radius: var(--mi-r) !important; }
#mi-model .wrap { border: 1px solid var(--mi-border) !important; }
#mi-model input { color: var(--mi-text) !important; }
.mi-chip { padding: 0 !important; background: transparent !important; width: auto !important; }
.mi-chip label { padding: 6px 12px !important; border-radius: 999px !important; cursor: pointer;
  gap: 0 !important; background: transparent !important; border: none !important;
  color: var(--mi-text) !important; white-space: nowrap; }
.mi-chip label:hover { background: var(--mi-chip-hover) !important; }
.mi-chip label:has(input:checked) { background: var(--mi-sidebar-active) !important; }
.mi-chip input { display: none !important; }
.mi-chip .label-text::before { content: ""; display: inline-block; width: 1.15em; height: 1.15em;
  background-color: currentColor; -webkit-mask-size: contain; mask-size: contain;
  -webkit-mask-repeat: no-repeat; mask-repeat: no-repeat; vertical-align: -0.2em; margin-right: .5em; }
#mi-speak .label-text::before { -webkit-mask-image: var(--mi-icon-speaker); mask-image: var(--mi-icon-speaker); }
#mi-handsfree .label-text::before { -webkit-mask-image: var(--mi-icon-hands-free); mask-image: var(--mi-icon-hands-free); }
.mi-icon-btn { min-width: 0 !important; width: 36px !important; height: 36px !important; padding: 0 !important;
  border-radius: 50% !important; background: transparent !important; border: none !important;
  color: var(--mi-text) !important; flex: none !important; justify-content: center !important; }
.mi-icon-btn:hover { background: var(--mi-chip-hover) !important; }
.mi-icon-btn::before { margin: 0 !important; }
#mi-download { flex: none !important; }

/* ---- document banner ------------------------------------------------ */
#mi-banner { background: var(--mi-input) !important; padding: 6px 16px !important; gap: 8px !important;
  align-items: center !important; border-bottom: 1px solid var(--mi-border); flex: none !important;
  flex-wrap: nowrap !important; }
#mi-banner-text { color: var(--mi-text); font-size: .9em; flex: 1 1 auto !important; }
#mi-banner-text .prose { display: flex; align-items: center; gap: .5em; }
.mi-link { background: transparent !important; color: var(--mi-muted) !important; border: none !important;
  padding: 3px 8px !important; min-width: 0 !important; font-weight: 400 !important;
  font-size: .9em !important; border-radius: var(--mi-r) !important; box-shadow: none !important;
  flex: none !important; width: auto !important; }
.mi-link:hover { color: var(--mi-text) !important; background: var(--mi-chip-hover) !important; }

/* ---- conversation --------------------------------------------------- */
#mi-body { flex: 1 1 auto !important; min-height: 0 !important; overflow: hidden; gap: 0 !important;
  display: flex !important; flex-direction: column !important; }
#mi-chat { flex: 1 1 auto !important; height: auto !important; min-height: 0 !important;
  background: var(--mi-chat) !important; border: none !important; }
#mi-chat .bubble-wrap { background: var(--mi-chat) !important; padding: 18px 0 8px !important; }
#mi-chat .message-wrap { max-width: 860px; margin: 0 auto !important; padding: 0 24px; }
#mi-chat .icon-button-wrapper.top-panel, #mi-chat label[data-testid="block-label"] { display: none !important; }
#mi-chat .message-row { margin: 6px 0 !important; }
#mi-chat .user .message, #mi-chat .user-row .message { background: var(--mi-bubble) !important;
  border: none !important; border-radius: var(--mi-rc) !important; padding: 10px 16px !important; }
#mi-chat .bot .message, #mi-chat .bot-row .message { background: transparent !important; border: none !important;
  padding: 2px 0 !important; box-shadow: none !important; }
#mi-chat .avatar-container { width: 32px !important; height: 32px !important; border: none !important;
  background: transparent !important; }
#mi-chat .avatar-image { border-radius: 8px !important; padding: 0 !important; }
#mi-chat .prose { font-size: 1em !important; color: var(--mi-text) !important; }
#mi-chat pre, #mi-chat code { background: var(--mi-code) !important; border-radius: var(--mi-r) !important; }
#mi-chat pre { border: none !important; }
#mi-chat pre code { font-size: .95em !important; }
#mi-chat table { border-collapse: collapse; }
#mi-chat th { font-weight: 700; }
#mi-chat th, #mi-chat td { border-color: var(--mi-border) !important; padding: 6px 14px !important; }
#mi-chat .message-buttons button { color: var(--mi-muted) !important; }
#mi-chat .message-buttons button:hover { color: var(--mi-text) !important; background: var(--mi-chip-hover) !important; }
#mi-chat .message-buttons button svg { display: none !important; }
#mi-chat .message-buttons button[aria-label*="opy"] > div::before { content: ""; display: block;
  width: 16px; height: 16px; background-color: currentColor; -webkit-mask: var(--mi-icon-copy) center/contain no-repeat;
  mask: var(--mi-icon-copy) center/contain no-repeat; }
#mi-actions { max-width: 860px; width: 100%; margin: 0 auto !important; padding: 0 24px 6px 80px !important;
  gap: 4px !important; flex: none !important; flex-wrap: nowrap !important; }
#mi-sources { max-width: 860px; margin: 0 auto; padding: 0 24px 0 80px; color: var(--mi-muted);
  font-size: .9em; flex: none !important; }
#mi-sources .prose { display: flex; gap: .4em; align-items: center; color: var(--mi-muted) !important; }

/* ---- empty state ---------------------------------------------------- */
#mi-empty { flex: 1 1 auto !important; overflow-y: auto; align-items: center !important;
  justify-content: center !important; padding: 20px !important; gap: 0 !important; }
#mi-hero { text-align: center; }
#mi-hero img { display: block; margin: 0 auto; width: 76px; height: 76px; border-radius: 18px; }
#mi-hero h1 { font-size: 1.9em; font-weight: 700; margin: 10px 0 4px; color: var(--mi-text); }
#mi-hero p { color: var(--mi-muted); margin: 0 0 22px; }
#mi-cards, .mi-cards { display: grid !important; grid-template-columns: repeat(2, minmax(0, 290px));
  gap: 12px !important; justify-content: center; width: 100%; }
#mi-cards > *, .mi-cards > * { min-width: 0 !important; }
.mi-card { display: block !important; text-align: left !important; white-space: pre-line !important;
  background: var(--mi-chip) !important; border: 1px solid var(--mi-border) !important;
  border-radius: var(--mi-rc) !important; padding: 12px 16px !important; color: var(--mi-muted) !important;
  font-weight: 400 !important; line-height: 1.45 !important; height: 100% !important;
  font-size: .92em !important; }
.mi-card::first-line { color: var(--mi-text); font-weight: 700; font-size: 1.08em; line-height: 2; }
.mi-card::before { color: var(--mi-accent); margin-right: .55em; }
.mi-card:hover { background: var(--mi-chip-hover) !important; }

/* ---- voice bar ------------------------------------------------------ */
#mi-voice { flex: none !important; padding: 0 !important; }
#mi-voicebar { display: none; align-items: center; gap: 10px; margin: 4px 24px 0;
  padding: 7px 12px; background: var(--mi-input); border: 1px solid var(--mi-border);
  border-radius: var(--mi-rc); color: var(--mi-text); }
#mi-voicebar.show { display: flex; }
#mi-voicebar .msg { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
#mi-voicebar .meter { display: flex; gap: 4px; margin-left: 8px; }
#mi-voicebar .meter i { width: 6px; height: 6px; border-radius: 1px; background: var(--mi-meter); display: block; }
#mi-voicebar .meter i.g { background: var(--mi-success); }
#mi-voicebar .meter i.y { background: var(--mi-warning); }
#mi-voicebar .meter i.r { background: var(--mi-danger); }
#mi-voicebar .grow { flex: 1; }
#mi-voicebar button { background: transparent; color: var(--mi-muted); border: none; cursor: pointer;
  border-radius: var(--mi-r); padding: 3px 8px; font: inherit; display: inline-flex; gap: .4em;
  align-items: center; }
#mi-voicebar button:hover { color: var(--mi-text); background: var(--mi-chip-hover); }

/* ---- input ---------------------------------------------------------- */
#mi-input { margin: 6px 24px 0 !important; padding: 4px 6px 4px 4px !important;
  background: var(--mi-input) !important; border: 1px solid var(--mi-border) !important;
  border-radius: var(--mi-rc) !important; align-items: flex-end !important; gap: 4px !important;
  flex-wrap: nowrap !important; flex: none !important; width: auto !important; }
#mi-input:focus-within { border-color: var(--mi-accent) !important; }
#mi-msg { background: transparent !important; flex: 1 1 auto !important; }
#mi-msg textarea { background: transparent !important; border: none !important; box-shadow: none !important;
  font-size: 1.08em !important; padding: 10px 10px !important; color: var(--mi-text) !important; }
#mi-msg label, #mi-msg .input-container { background: transparent !important; border: none !important; }
#mi-mic, #mi-send, #mi-stop { margin-bottom: 4px !important; }
#mi-mic.listening { color: var(--mi-danger) !important; }
#mi-mic.listening::before { -webkit-mask-image: var(--mi-icon-record); mask-image: var(--mi-icon-record); }
#mi-send, #mi-stop { background: var(--mi-button) !important; color: var(--mi-button-text) !important; }
#mi-send:hover, #mi-stop:hover { background: var(--mi-button-hover) !important; }
#mi-hint { text-align: center; color: var(--mi-muted); font-size: .78em; padding: 6px 0 10px; flex: none !important; }

/* ---- settings ------------------------------------------------------- */
#mi-settings { position: fixed !important; inset: 0; z-index: 100; background: rgba(0,0,0,.45) !important;
  display: flex !important; align-items: center !important; justify-content: center !important; }
#mi-settings.hidden, #mi-settings[style*="display: none"] { display: none !important; }
#mi-settings-card { background: var(--mi-chat) !important; border: 1px solid var(--mi-border) !important;
  border-radius: var(--mi-rc) !important; padding: 18px 22px !important; width: min(560px, 92vw) !important;
  max-height: 88vh; overflow-y: auto; box-shadow: 0 10px 40px rgba(0,0,0,.4); gap: 10px !important;
  flex: none !important; }
#mi-settings-card .block { background: transparent !important; }
#mi-settings-card .form { background: transparent !important; border: none !important; overflow: visible !important; }
#mi-settings-title { font-weight: 700; font-size: 1.2em; }
body.dark #mi-settings-card { --neutral-200: var(--mi-meter) !important; --neutral-700: var(--mi-meter) !important; }
#mi-settings-card input[type=number] { background: var(--mi-input) !important; color: var(--mi-text) !important;
  border: 1px solid var(--mi-border) !important; border-radius: var(--mi-r) !important; }
#mi-settings-buttons { justify-content: flex-end !important; gap: 8px !important; }
#mi-settings-buttons button { flex: none !important; width: auto !important; padding: 7px 18px !important; }
#mi-close-settings { border: 1px solid var(--mi-border) !important; }
.toast-wrap, .toast-body { border-radius: var(--mi-rc) !important; }
"""


def build_css(variants: Optional[Dict] = None) -> str:
    """The complete stylesheet for the current desktop appearance."""
    try:
        variants = variants or system_theme.detect_variants()
    except Exception as e:  # never break the page over theming
        logger.warning(f"System theme unavailable: {e}")
        variants = {"dark": system_theme.SystemAppearance(dark=True),
                    "light": system_theme.SystemAppearance(dark=False)}
        variants["system"] = variants["dark"]
    look = variants["system"]
    rb, rc = look.button_radius, look.card_radius
    dark, light = build_palette(variants["dark"]), build_palette(variants["light"])
    fonts = ", ".join(f'"{f}"' for f in (look.font_family, "Ubuntu Sans", "Cantarell")
                      if f) + ", system-ui, sans-serif"
    mono = ", ".join(f'"{f}"' for f in (look.mono_family, "Ubuntu Sans Mono", "Ubuntu Mono")
                     if f) + ", monospace"
    icons = IconTheme(None, look.icon_theme or "Adwaita")
    icon_vars = []
    for role in ("chat", "documents", "speaker", "hands-free", "copy", "record", "mic"):
        uri = icons.svg_data_uri(role) if icons.chain else None
        if uri:
            icon_vars.append(f'  --mi-icon-{role}: url("{uri}");')
    return (
        f":root, body:not(.dark), body:not(.dark) .gradio-container {{\n{_vars(light, rb, rc)}\n"
        "}\n"
        f":root, body, .gradio-container {{\n  --font: {fonts} !important;\n"
        f"  --font-mono: {mono} !important;\n" + "\n".join(icon_vars) + "\n}\n"
        f"body.dark, body.dark .gradio-container {{\n{_vars(dark, rb, rc)}\n}}\n"
        + icon_css(look.icon_theme or "Adwaita") + "\n" + STATIC_CSS)


def theme_html(variants: Optional[Dict] = None) -> str:
    """<style> block plus a marker telling the page script whether the desktop is dark."""
    try:
        variants = variants or system_theme.detect_variants()
        system_dark = variants["system"].dark
    except Exception:
        variants, system_dark = None, True
    return (f'<style id="mi-style">{build_css(variants)}</style>'
            f'<div id="mi-sys" data-dark="{1 if system_dark else 0}"></div>')
