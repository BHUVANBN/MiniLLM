"""
Lightweight Markdown rendering for the Tkinter chat UI.

``parse_markdown`` turns Markdown into (text, tags, href) segments and is pure Python
(unit-testable). ``MarkdownText`` is a read-only, self-sizing ``tk.Text`` that renders
those segments with headings, bold/italic, inline code, fenced code blocks, lists,
quotes, tables, rules and clickable links. Text stays selectable and copyable.
"""

from __future__ import annotations

import math
import re
import tkinter as tk
import tkinter.font as tkfont
import webbrowser
from typing import List, Optional, Tuple

Segment = Tuple[str, Tuple[str, ...], Optional[str]]

_INLINE = re.compile(
    r"(\*\*\*[^*\n]+\*\*\*"          # ***bold italic***
    r"|\*\*[^*\n]+\*\*"              # **bold**
    r"|__[^_\n]+__"                  # __bold__
    r"|`[^`\n]+`"                    # `code`
    r"|\*[^*\s][^*\n]*\*"            # *italic*
    r"|(?<![\w])_[^_\s][^_\n]*_(?![\w])"  # _italic_
    r"|\[[^\]\n]+\]\([^)\s]+\))"     # [text](url)
)
_HEADING = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
_HR = re.compile(r"^\s{0,3}([-*_])(\s*\1){2,}\s*$")
_BULLET = re.compile(r"^(\s*)[-*+•]\s+(.*)$")
_NUMBER = re.compile(r"^(\s*)(\d+)[.)]\s+(.*)$")
_QUOTE = re.compile(r"^\s{0,3}>\s?(.*)$")
_TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$")
_SETEXT = re.compile(r"^\s{0,3}(=+|-+)\s*$")
_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")


def parse_inline(text: str, base: Tuple[str, ...] = ()) -> List[Segment]:
    segs: List[Segment] = []
    pos = 0
    for m in _INLINE.finditer(text):
        if m.start() > pos:
            segs.append((text[pos:m.start()], base, None))
        tok = m.group(0)
        if tok.startswith("***"):
            segs.append((tok[3:-3], base + ("bold", "italic"), None))
        elif tok.startswith("**") or tok.startswith("__"):
            segs.append((tok[2:-2], base + ("bold",), None))
        elif tok.startswith("`"):
            segs.append((tok[1:-1], base + ("code",), None))
        elif tok.startswith("["):
            label, url = re.match(r"\[([^\]]+)\]\(([^)]+)\)", tok).groups()
            segs.append((label, base + ("link",), url))
        else:
            segs.append((tok[1:-1], base + ("italic",), None))
        pos = m.end()
    if pos < len(text):
        segs.append((text[pos:], base, None))
    return segs


def parse_markdown(md: str) -> List[Segment]:
    """Convert Markdown to a list of (text, tags, href) segments."""
    segs: List[Segment] = []
    in_code = False
    code: List[str] = []
    para_start = None  # index in segs where the previous plain paragraph line starts
    table_no = -1
    in_table = False

    def emit(text, tags=(), href=None):
        if text:
            segs.append((text, tuple(tags), href))

    for line in md.replace("\r\n", "\n").split("\n"):
        if line.strip().startswith("```"):
            if in_code:
                emit("\n".join(code) + "\n", ("codeblock",))
                code, in_code = [], False
            else:
                in_code = True
            continue
        if in_code:
            code.append(line)
            continue

        prev_para, para_start = para_start, None
        was_table, in_table = in_table, False
        if prev_para is not None and (m := _SETEXT.match(line)) and line.strip():
            # "Title\n=====" / "Title\n-----": the previous line is a heading
            level = "h1" if m.group(1)[0] == "=" else "h2"
            segs[prev_para:] = [(t, (level,) + tuple(x for x in tg if x != level), h)
                                for t, tg, h in segs[prev_para:]]
            continue
        if m := _HEADING.match(line):
            level = min(len(m.group(1)), 3)
            segs.extend(parse_inline(m.group(2), (f"h{level}",)))
            emit("\n", (f"h{level}",))
        elif _HR.match(line):
            emit("─" * 40 + "\n", ("hr",))
        elif _TABLE_ROW.match(line):
            in_table = True
            if not was_table:
                table_no += 1
            tbl = f"tbl{table_no}"
            if _TABLE_SEP.match(line):
                # the row above was the header: make it bold
                i = len(segs)
                while i > 0 and tbl in segs[i - 1][1]:
                    i -= 1
                segs[i:] = [(t, tg + ("th",), h) for t, tg, h in segs[i:]]
            else:
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                for n, cell in enumerate(cells):
                    if n:
                        emit("\t", ("table", tbl))
                    segs.extend(parse_inline(cell, ("table", tbl)))
                emit("\n", ("table", tbl))
        elif m := _BULLET.match(line):
            depth = len(m.group(1).replace("\t", "  ")) // 2
            emit("    " * depth + "•  ", ("bullet",))
            segs.extend(parse_inline(m.group(2), ("bullet",)))
            emit("\n", ("bullet",))
        elif m := _NUMBER.match(line):
            depth = len(m.group(1).replace("\t", "  ")) // 2
            emit("    " * depth + f"{m.group(2)}.  ", ("bullet",))
            segs.extend(parse_inline(m.group(3), ("bullet",)))
            emit("\n", ("bullet",))
        elif m := _QUOTE.match(line):
            segs.extend(parse_inline(m.group(1), ("quote",)))
            emit("\n", ("quote",))
        else:
            if line.strip():
                para_start = len(segs)
            segs.extend(parse_inline(line))
            emit("\n")

    if in_code:  # unclosed fence (e.g. while streaming): still show it as code
        emit("\n".join(code) + "\n", ("codeblock",))

    # Drop trailing newlines so the widget doesn't end with blank lines.
    while segs and segs[-1][0].strip("\n") == "" and "codeblock" not in segs[-1][1] \
            and "hr" not in segs[-1][1]:
        segs.pop()
    if segs and segs[-1][0].endswith("\n") and "codeblock" not in segs[-1][1]:
        text, tags, href = segs[-1]
        segs[-1] = (text.rstrip("\n"), tags, href)
    return segs


def to_plain_text(md: str) -> str:
    return "".join("  │  " if t == "\t" and "table" in tg else t
                   for t, tg, _ in parse_markdown(md))


class MarkdownText(tk.Text):
    """Read-only Text widget that renders Markdown and grows to fit its content."""

    def __init__(self, parent, colors: dict, font_family: str, mono_family: str,
                 size: int = 11, **kw):
        super().__init__(parent, wrap="word", relief="flat", bd=0, highlightthickness=0,
                         padx=0, pady=0, height=1, width=10, cursor="arrow",
                         bg=colors["chat_bg"], fg=colors["text"],
                         selectbackground=colors.get("select_bg", colors["highlight"]),
                         selectforeground=colors.get("select_fg", "white"),
                         inactiveselectbackground=colors.get("select_bg", colors["highlight"]),
                         font=(font_family, size), spacing1=2, spacing3=2, **kw)
        self.colors = colors
        self._links = {}
        self._last_height = 1
        # Tk sizes a Text as height × (linespace + spacing1 + spacing3)
        self._linespace = max(1, tkfont.Font(font=(font_family, size)).metrics("linespace") + 4)
        f, m = font_family, mono_family
        self.tag_configure("h1", font=(f, size + 7, "bold"), spacing1=10, spacing3=6)
        self.tag_configure("h2", font=(f, size + 4, "bold"), spacing1=8, spacing3=4)
        self.tag_configure("h3", font=(f, size + 2, "bold"), spacing1=6, spacing3=3)
        self.tag_configure("bold", font=(f, size, "bold"))
        self.tag_configure("italic", font=(f, size, "italic"))
        self.tag_configure("code", font=(m, size - 1), background=colors["code_bg"],
                           foreground=colors["code_fg"])
        self.tag_configure("codeblock", font=(m, size - 1), background=colors["code_bg"],
                           foreground=colors["code_fg"], lmargin1=12, lmargin2=12, rmargin=12,
                           spacing1=0, spacing3=0)
        self.tag_configure("bullet", lmargin1=6, lmargin2=26)
        self.tag_configure("quote", foreground=colors["text_dim"], lmargin1=14, lmargin2=14,
                           font=(f, size, "italic"))
        self.tag_configure("table", lmargin1=6, lmargin2=6, spacing1=3, spacing3=3)
        self.tag_configure("th", font=(f, size, "bold"))
        self._fonts = {"normal": tkfont.Font(font=(f, size)),
                       "bold": tkfont.Font(font=(f, size, "bold")),
                       "mono": tkfont.Font(font=(m, size - 1))}
        self.tag_configure("hr", foreground=colors["border"], spacing1=4, spacing3=4)
        self.tag_configure("link", foreground=colors["link"], underline=True)
        # bold/italic must win over block fonts inside lists etc.
        self.tag_raise("bold")
        self.tag_raise("italic")
        self.tag_raise("code")
        self.tag_raise("th")
        self.tag_bind("link", "<Enter>", lambda e: self.configure(cursor="hand2"))
        self.tag_bind("link", "<Leave>", lambda e: self.configure(cursor="arrow"))
        self.bind("<Configure>", lambda e: self.fit())
        # Read-only but selectable: swallow edits, allow copy / select-all.
        self.bind("<Key>", self._block_edits)
        self.configure(state="disabled")

    def _block_edits(self, event):
        if event.state & 0x4 and event.keysym.lower() in ("c", "a"):
            if event.keysym.lower() == "a":
                self.tag_add("sel", "1.0", "end-1c")
                return "break"
            return None
        if event.keysym in ("Left", "Right", "Up", "Down", "Home", "End", "Prior", "Next"):
            return None
        return "break"

    def set_markdown(self, md: str) -> None:
        self.configure(state="normal")
        self.delete("1.0", "end")
        self._links.clear()
        segs = parse_markdown(md)
        self._layout_tables(segs)
        for i, (text, tags, href) in enumerate(segs):
            if href:
                tag = f"link{i}"
                self._links[tag] = href
                self.tag_bind(tag, "<Button-1>", lambda e, u=href: webbrowser.open(u))
                tags = tags + (tag,)
            self.insert("end", text, tags)
        self.configure(state="disabled")
        self.fit()

    def _layout_tables(self, segs) -> None:
        """Align table columns with tab stops sized to the widest cell of each column."""
        rows = {}  # tbl -> list of rows -> list of cell widths
        for text, tags, _ in segs:
            tbl = next((t for t in tags if t.startswith("tbl")), None)
            if not tbl:
                continue
            table = rows.setdefault(tbl, [[0]])
            font = self._fonts["mono" if "code" in tags else
                               "bold" if ("bold" in tags or "th" in tags) else "normal"]
            for k, part in enumerate(re.split(r"(\t|\n)", text)):
                if part == "\t":
                    table[-1].append(0)
                elif part == "\n":
                    table.append([0])
                elif part:
                    table[-1][-1] += font.measure(part)
        for tbl, table in rows.items():
            ncols = max(len(r) for r in table)
            widths = [max((r[i] for r in table if i < len(r)), default=0) for i in range(ncols)]
            stops, x = [], 6
            for w in widths[:-1]:
                x += w + 28
                stops.append(x)
            self.tag_configure(tbl, tabs=stops or "")

    def set_plain(self, text: str, tags=()) -> None:
        self.configure(state="normal")
        self.delete("1.0", "end")
        self.insert("end", text, tags)
        self.configure(state="disabled")
        self.fit()

    def fit(self) -> None:
        """Resize height to the number of wrapped display lines."""
        try:
            count = self.count("1.0", "end", "update", "ypixels")
            pixels = (count[0] if isinstance(count, tuple) else count) or 0
            height = max(1, math.ceil(int(pixels) / self._linespace))
        except (tk.TclError, ValueError):
            return
        if height != self._last_height:
            self._last_height = height
            self.configure(height=height)

    def get_text(self) -> str:
        return self.get("1.0", "end-1c")
