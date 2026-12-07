"""
Persistent user state for MiniLLM: preferences and saved conversations.

Everything lives in one folder, ``~/.minillm`` by default (override with the
MINILLM_HOME environment variable):

    settings.json          user preferences (theme, model, voice, ...)
    conversations/*.json   one file per saved chat
    voices/                downloaded Piper neural voices
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
import os
import tempfile
import uuid
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger("minillm.state")


def minillm_home() -> Path:
    home = Path(os.getenv("MINILLM_HOME", Path.home() / ".minillm")).expanduser()
    home.mkdir(parents=True, exist_ok=True)
    return home


def _atomic_write_json(path: Path, data) -> None:
    """Write JSON so a crash never leaves a half-written file behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


# ---------------------------------------------------------------------- #
# Preferences
# ---------------------------------------------------------------------- #
@dataclass
class UserSettings:
    theme: str = "system"               # system (follow the desktop) | dark | light
    model: str = ""                     # empty = $OLLAMA_MODEL / default
    temperature: float = 0.3
    top_k: int = 5
    history_messages: int = 10

    # Voice output
    auto_speak: bool = False            # read every reply aloud
    tts_engine: str = "auto"            # auto | piper | system
    piper_voice: str = "en_US-lessac-medium"
    system_voice: str = ""              # pyttsx3 voice id
    speech_rate: float = 1.0            # 0.5 .. 2.0 (1.0 = normal)
    volume: float = 0.9                 # 0 .. 1

    # Voice input
    hands_free: bool = False            # keep listening after each spoken reply
    stt_model: str = "base.en"          # faster-whisper model size
    stt_language: str = "auto"          # auto | en | de | ...
    microphone: str = "default"

    @classmethod
    def path(cls) -> Path:
        return minillm_home() / "settings.json"

    @classmethod
    def load(cls) -> "UserSettings":
        try:
            data = json.loads(cls.path().read_text(encoding="utf-8"))
        except FileNotFoundError:
            return cls()
        except (OSError, ValueError) as e:
            logger.warning(f"Ignoring unreadable settings file: {e}")
            return cls()
        known = {f.name: f for f in fields(cls)}
        clean = {}
        default = cls()
        for k, v in data.items():
            if k in known:
                expected = type(getattr(default, k))
                try:
                    clean[k] = expected(v) if not isinstance(v, expected) else v
                except (TypeError, ValueError):
                    pass
        if clean.get("theme") not in (None, "system", "dark", "light"):
            clean.pop("theme")
        return cls(**clean)

    def save(self) -> None:
        try:
            _atomic_write_json(self.path(), asdict(self))
        except OSError as e:
            logger.error(f"Could not save settings: {e}")


# ---------------------------------------------------------------------- #
# Conversations
# ---------------------------------------------------------------------- #
def _now() -> str:
    return _dt.datetime.now().isoformat(timespec="seconds")


@dataclass
class Conversation:
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    title: str = "New chat"
    created: str = field(default_factory=_now)
    updated: str = field(default_factory=_now)
    model: str = ""
    # [{"role": "user"|"assistant", "content": str, "sources": str, "time": "HH:MM"}]
    messages: List[dict] = field(default_factory=list)

    def add(self, role: str, content: str, sources: str = "") -> dict:
        msg = {"role": role, "content": content, "sources": sources,
               "time": _dt.datetime.now().strftime("%H:%M")}
        self.messages.append(msg)
        if role == "user" and self.title == "New chat":
            self.title = make_title(content)
        self.updated = _now()
        return msg

    def history(self) -> List[dict]:
        return [{"role": m["role"], "content": m["content"]} for m in self.messages]

    def to_markdown(self) -> str:
        lines = [f"# {self.title}", "",
                 f"*Exported from MiniLLM — {self.created.replace('T', ' ')}"
                 + (f" · model {self.model}" if self.model else "") + "*", ""]
        for m in self.messages:
            who = "🧑 **You**" if m["role"] == "user" else "🤖 **MiniLLM**"
            lines += [f"### {who}  <sub>{m.get('time', '')}</sub>", "", m["content"], ""]
            if m.get("sources"):
                lines += [f"> 📎 Sources: {m['sources']}", ""]
        return "\n".join(lines).rstrip() + "\n"


def make_title(text: str, limit: int = 48) -> str:
    title = " ".join(text.split())
    return title if len(title) <= limit else title[: limit - 1].rstrip() + "…"


class ConversationStore:
    def __init__(self, folder: Optional[Path] = None):
        self.folder = folder or (minillm_home() / "conversations")
        self.folder.mkdir(parents=True, exist_ok=True)

    def _file(self, conv_id: str) -> Path:
        safe = "".join(c for c in conv_id if c.isalnum() or c in "-_")
        return self.folder / f"{safe}.json"

    def save(self, conv: Conversation) -> None:
        if not conv.messages:
            return  # don't litter the list with empty chats
        try:
            _atomic_write_json(self._file(conv.id), asdict(conv))
        except OSError as e:
            logger.error(f"Could not save conversation: {e}")

    def load(self, conv_id: str) -> Optional[Conversation]:
        try:
            data = json.loads(self._file(conv_id).read_text(encoding="utf-8"))
            known = {f.name for f in fields(Conversation)}
            return Conversation(**{k: v for k, v in data.items() if k in known})
        except (OSError, ValueError, TypeError) as e:
            logger.warning(f"Could not load conversation {conv_id}: {e}")
            return None

    def delete(self, conv_id: str) -> None:
        try:
            self._file(conv_id).unlink()
        except FileNotFoundError:
            pass

    def rename(self, conv_id: str, title: str) -> None:
        conv = self.load(conv_id)
        if conv:
            conv.title = make_title(title) or conv.title
            self.save(conv)

    def list(self) -> List[dict]:
        """Summaries (id, title, updated), most recently updated first."""
        items = []
        for f in self.folder.glob("*.json"):
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                items.append({"id": data["id"], "title": data.get("title", "Untitled"),
                              "updated": data.get("updated", "")})
            except (OSError, ValueError, KeyError):
                continue
        return sorted(items, key=lambda d: d["updated"], reverse=True)
