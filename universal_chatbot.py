#!/usr/bin/env python3
"""
MiniLLM core: an offline chat assistant with document Q&A (RAG) on top of Ollama.

- General chat with conversation memory, served by a local Ollama model.
- Document chat: PDF / TXT / Markdown files (or whole folders) are split into
  chunks, embedded locally with SentenceTransformers and indexed in ChromaDB;
  answers are grounded in the retrieved chunks and cite their sources.

Run this file directly for an interactive terminal chat:

    python universal_chatbot.py [--model llama3.2] [--doc path/to/file_or_folder]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

# Keep ChromaDB from phoning home: this app is meant to be fully offline.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:  # python-dotenv is optional
    pass

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter

APP_DIR = Path(__file__).resolve().parent
LOG_FILE = APP_DIR / "universal_chatbot.log"
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown"}

logger = logging.getLogger("minillm")


def setup_logging(console_level: int = logging.WARNING) -> None:
    """Log everything to a file next to the app, and only warnings to the console."""
    if getattr(setup_logging, "_done", False):
        return
    setup_logging._done = True  # type: ignore[attr-defined]

    fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(name)s - %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.INFO)

    try:
        file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
        file_handler.setFormatter(fmt)
        file_handler.setLevel(logging.INFO)
        root.addHandler(file_handler)
    except OSError:
        pass  # read-only install dir: console logging only

    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    console.setLevel(console_level)
    root.addHandler(console)

    for noisy in ("httpx", "httpcore", "urllib3", "chromadb", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    # "Could not reach the Hub ... using cached" is expected when running offline.
    for offline_chatter in ("huggingface_hub", "transformers", "faster_whisper"):
        logging.getLogger(offline_chatter).setLevel(logging.ERROR)


def hf_model_cached(name: str, default_org: str = "") -> bool:
    """True if a Hugging Face model is already in the local cache."""
    repo = name if "/" in name else f"{default_org}/{name}" if default_org else name
    root = os.getenv("HF_HUB_CACHE") or os.path.join(
        os.getenv("HF_HOME", os.path.join(Path.home(), ".cache", "huggingface")), "hub")
    snapshots = Path(root) / f"models--{repo.replace('/', '--')}" / "snapshots"
    return snapshots.is_dir() and any(snapshots.iterdir())


def _quiet_huggingface() -> None:
    """Hugging Face libraries reset their log level on import; silence them via their API."""
    try:
        from huggingface_hub.utils import disable_progress_bars
        from huggingface_hub.utils import logging as hf_logging
        hf_logging.set_verbosity_error()
        disable_progress_bars()
    except Exception:
        pass
    try:
        from transformers.utils import logging as tf_logging
        tf_logging.set_verbosity_error()
        tf_logging.disable_progress_bar()
    except Exception:
        pass


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


@dataclass
class Settings:
    """Runtime configuration; every field can be overridden from the environment / .env."""

    ollama_model: str = field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "llama3.2"))
    ollama_base_url: str = field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    )
    chunk_size: int = field(default_factory=lambda: _env_int("CHUNK_SIZE", 1000))
    chunk_overlap: int = field(default_factory=lambda: _env_int("CHUNK_OVERLAP", 200))
    top_k: int = field(default_factory=lambda: _env_int("TOP_K", 5))
    # Number of previous messages (user + assistant) sent along with each question.
    history_messages: int = field(default_factory=lambda: _env_int("HISTORY_MESSAGES", 10))
    temperature: float = field(
        default_factory=lambda: float(os.getenv("TEMPERATURE", "0.3") or 0.3)
    )
    # Context window in tokens. Ollama's default (4096) silently cuts off the document
    # excerpts once a conversation grows; 8192 fits small models on 4 GB GPUs.
    num_ctx: int = field(default_factory=lambda: _env_int("NUM_CTX", 8192))


GENERAL_SYSTEM_PROMPT = (
    "You are MiniLLM, a helpful, concise assistant running fully offline on the "
    "user's computer. Answer clearly and accurately. If you are not sure, say so."
)

DOCUMENT_SYSTEM_PROMPT = """You are MiniLLM, an assistant that answers questions about the user's documents.

Use ONLY the document excerpts below to answer. Each excerpt is labelled with its source.
If the excerpts do not contain the answer, say that the documents don't cover it, and do not make anything up.
When useful, mention which source (file and page) the information came from.

Document excerpts:
{context}"""


class UniversalChatbot:
    """Offline chatbot that can chat generally or answer questions about loaded documents."""

    def __init__(self, settings: Optional[Settings] = None, llm=None, embeddings=None):
        """
        Args:
            settings: configuration (defaults come from the environment).
            llm: optional pre-built LangChain chat model (used by tests).
            embeddings: optional pre-built LangChain embeddings (used by tests).
        """
        self.settings = settings or Settings()
        self.llm = llm
        self.embedding_function = embeddings
        self.vector_db = None
        self._collection_name: Optional[str] = None

        self.current_pdf_path: Optional[str] = None  # file or folder that was loaded
        self.loaded_files: List[str] = []
        self.documents: List[Document] = []
        self.character_split_docs: List[Document] = []
        self.pdf_loaded = False

        self._embed_lock = threading.Lock()
        self.missing_model: Optional[str] = None  # set when Ollama runs but lacks the model
        self.history: List[BaseMessage] = []
        self.last_sources: List[Document] = []
        self.last_error: str = ""

        logger.info("Universal Chatbot initialized")

    # ------------------------------------------------------------------ #
    # Backwards-compatible attribute aliases
    # ------------------------------------------------------------------ #
    @property
    def ollama_model(self) -> str:
        return self.settings.ollama_model

    @property
    def document_loaded(self) -> bool:
        return self.pdf_loaded

    # ------------------------------------------------------------------ #
    # Model setup
    # ------------------------------------------------------------------ #
    def list_ollama_models(self) -> List[str]:
        """Return the models installed in the local Ollama server (raises if unreachable)."""
        url = self.settings.ollama_base_url.rstrip("/") + "/api/tags"
        with urllib.request.urlopen(url, timeout=5) as resp:
            data = json.load(resp)
        return [m.get("name", "") for m in data.get("models", [])]

    @staticmethod
    def _model_matches(wanted: str, installed: List[str]) -> bool:
        if wanted in installed:
            return True
        if ":" not in wanted:  # "llama3.2" means "llama3.2:latest"
            return f"{wanted}:latest" in installed
        return False

    @staticmethod
    def find_ollama_binary() -> Optional[str]:
        found = shutil.which("ollama")
        if found:
            return found
        for candidate in (Path.home() / ".local" / "bin" / "ollama",
                          Path("/usr/local/bin/ollama"), Path("/opt/homebrew/bin/ollama"),
                          Path(os.getenv("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"):
            if candidate.is_file():
                return str(candidate)
        return None

    def start_ollama(self, wait: float = 15.0) -> bool:
        """Start `ollama serve` in the background if Ollama is installed but not running."""
        if "localhost" not in self.settings.ollama_base_url and \
                "127.0.0.1" not in self.settings.ollama_base_url:
            return False  # remote server: not ours to start
        binary = self.find_ollama_binary()
        if not binary:
            return False
        logger.info(f"Starting Ollama: {binary} serve")
        kwargs = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL,
                  "stdin": subprocess.DEVNULL}
        if os.name == "nt":
            kwargs["creationflags"] = 0x00000008  # DETACHED_PROCESS
        else:
            kwargs["start_new_session"] = True  # keep running after MiniLLM exits
        from urllib.parse import urlparse
        env = os.environ.copy()
        env["OLLAMA_HOST"] = urlparse(self.settings.ollama_base_url).netloc or "127.0.0.1:11434"
        kwargs["env"] = env
        try:
            subprocess.Popen([binary, "serve"], **kwargs)
        except OSError as e:
            logger.error(f"Could not start Ollama: {e}")
            return False
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline:
            try:
                self.list_ollama_models()
                return True
            except (urllib.error.URLError, OSError, ValueError):
                time.sleep(0.4)
        return False

    def pull_model(self, model: Optional[str] = None, progress=None) -> bool:
        """
        Download a model through the Ollama API. ``progress(fraction, status)`` is called
        as it goes. Returns True on success (``last_error`` explains a failure).
        """
        model = model or self.settings.ollama_model
        url = self.settings.ollama_base_url.rstrip("/") + "/api/pull"
        req = urllib.request.Request(url, data=json.dumps({"model": model, "stream": True}).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                for line in resp:
                    if not line.strip():
                        continue
                    msg = json.loads(line)
                    if "error" in msg:
                        self.last_error = f"Could not download '{model}': {msg['error']}"
                        return False
                    total, done = msg.get("total"), msg.get("completed")
                    if progress:
                        progress(done / total if total and done else None, msg.get("status", ""))
                    if msg.get("status") == "success":
                        return True
        except (urllib.error.URLError, OSError, ValueError) as e:
            self.last_error = f"Could not download '{model}': {e}"
            return False
        return True

    def check_ollama(self, autostart: bool = True) -> Tuple[bool, str]:
        """Check that Ollama is running (starting it if possible) and the model is installed."""
        model = self.settings.ollama_model
        try:
            installed = self.list_ollama_models()
        except (urllib.error.URLError, OSError, ValueError) as e:
            if autostart and self.start_ollama():
                return self.check_ollama(autostart=False)
            if self.find_ollama_binary() is None:
                return False, ("Ollama is not installed. Get it from https://ollama.com, "
                               f"then run `ollama pull {model}`.")
            return False, (
                f"Cannot reach Ollama at {self.settings.ollama_base_url} ({e}). "
                "Start it with `ollama serve`."
            )
        if not self._model_matches(model, installed):
            self.missing_model = model
            hint = f" Installed: {', '.join(installed)}." if installed else ""
            return False, f"Model '{model}' is not installed. Run `ollama pull {model}`.{hint}"
        self.missing_model = None
        return True, f"Ollama ready ({model})"

    def setup_local_models(self, model_name: Optional[str] = None) -> bool:
        """
        Connect to the local Ollama model. Embeddings are loaded lazily the first
        time a document is indexed, so general chat starts fast.

        Returns:
            True on success; otherwise False with the reason in ``self.last_error``.
        """
        if model_name:
            self.settings.ollama_model = model_name
        elif self.llm is not None:
            return True  # injected / already set up

        ok, message = self.check_ollama()
        if not ok:
            self.last_error = message
            logger.error(message)
            return False

        try:
            from langchain_ollama import ChatOllama

            self.llm = ChatOllama(
                model=self.settings.ollama_model,
                base_url=self.settings.ollama_base_url,
                temperature=self.settings.temperature,
                num_ctx=self.settings.num_ctx,
            )
            self.last_error = ""
            logger.info(f"Using Ollama model: {self.settings.ollama_model}")
            return True
        except Exception as e:
            self.last_error = f"Failed to initialise Ollama model: {e}"
            logger.exception(self.last_error)
            return False

    # Older entry points kept for compatibility.
    def setup_api_keys(self) -> bool:
        return self.setup_local_models()

    def initialize_apis(self) -> bool:
        return self.setup_local_models()

    def warm_up(self, embeddings: bool = True) -> None:
        """
        In the background: load the chat model into (GPU) memory and the embedding model,
        so the first question and the first document load don't wait for them.
        """
        def run():
            url = self.settings.ollama_base_url.rstrip("/") + "/api/generate"
            body = {"model": self.settings.ollama_model, "keep_alive": "10m",
                    "options": {"num_ctx": self.settings.num_ctx}}
            try:
                req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=120) as resp:
                    resp.read()
                logger.info("Chat model loaded")
            except Exception as e:
                logger.debug(f"Model warm-up skipped: {e}")
            if embeddings:
                self._ensure_embeddings()

        threading.Thread(target=run, name="warm-up", daemon=True).start()

    def _ensure_embeddings(self) -> bool:
        with self._embed_lock:
            return self._load_embeddings()

    def _load_embeddings(self) -> bool:
        if self.embedding_function is not None:
            return True
        if hf_model_cached(self.settings.embedding_model, "sentence-transformers"):
            # Already downloaded: never touch the network again (truly offline, no warnings).
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        try:
            try:
                from langchain_huggingface import HuggingFaceEmbeddings
            except ImportError:
                from langchain_community.embeddings import HuggingFaceEmbeddings

            _quiet_huggingface()
            logger.info(f"Loading embedding model: {self.settings.embedding_model}")
            self.embedding_function = HuggingFaceEmbeddings(
                model_name=self.settings.embedding_model,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
            return True
        except Exception as e:
            self.last_error = (
                f"Could not load embedding model '{self.settings.embedding_model}': "
                f"{str(e).rstrip('.')}. The model is downloaded once (needs internet the "
                "first time) and cached for offline use."
            )
            logger.error(self.last_error)
            logger.debug("Embedding load failure", exc_info=True)
            return False

    # ------------------------------------------------------------------ #
    # Document loading
    # ------------------------------------------------------------------ #
    @staticmethod
    def _read_pdf(path: Path) -> List[Document]:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        docs = []
        for i, page in enumerate(reader.pages):
            text = (page.extract_text() or "").strip()
            if text:
                docs.append(
                    Document(
                        page_content=text,
                        metadata={"source_file": path.name, "source": str(path),
                                  "page": i + 1, "file_type": "pdf"},
                    )
                )
        return docs

    @staticmethod
    def _read_text(path: Path) -> List[Document]:
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        if not text:
            return []
        return [
            Document(
                page_content=text,
                metadata={"source_file": path.name, "source": str(path),
                          "file_type": path.suffix.lstrip(".").lower()},
            )
        ]

    def _load_file(self, path: Path) -> List[Document]:
        if path.suffix.lower() == ".pdf":
            return self._read_pdf(path)
        return self._read_text(path)

    def load_documents(self, path: str) -> bool:
        """Load a supported file, or every supported file inside a folder (recursively)."""
        target = Path(path).expanduser()
        if not target.exists():
            self.last_error = f"Path not found: {path}"
            logger.error(self.last_error)
            return False

        if target.is_dir():
            files = sorted(
                p for p in target.rglob("*")
                if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
            )
            if not files:
                self.last_error = (
                    f"No supported documents ({', '.join(sorted(SUPPORTED_EXTENSIONS))}) "
                    f"found in {target}"
                )
                logger.error(self.last_error)
                return False
        elif target.suffix.lower() in SUPPORTED_EXTENSIONS:
            files = [target]
        else:
            self.last_error = f"Unsupported file type: {target.suffix or target.name}"
            logger.error(self.last_error)
            return False

        documents: List[Document] = []
        loaded: List[str] = []
        failures: List[str] = []
        for f in files:
            try:
                docs = self._load_file(f)
                if docs:
                    documents.extend(docs)
                    loaded.append(f.name)
                else:
                    failures.append(f"{f.name} (no extractable text)")
            except Exception as e:
                logger.warning(f"Failed to load {f}: {e}")
                failures.append(f"{f.name} ({e})")

        if not documents:
            self.last_error = "No text could be extracted. " + "; ".join(failures)
            logger.error(self.last_error)
            return False
        if failures:
            logger.warning("Skipped: " + "; ".join(failures))

        self.documents = documents
        self.loaded_files = loaded
        self.current_pdf_path = str(target)
        logger.info(f"Loaded {len(documents)} pages/sections from {len(loaded)} file(s)")
        return True

    # Compatibility wrappers
    def load_pdf(self, pdf_path: str) -> bool:
        return self.load_documents(pdf_path)

    def load_directory(self, directory_path: str) -> bool:
        if not Path(directory_path).expanduser().is_dir():
            self.last_error = f"Directory not found: {directory_path}"
            logger.error(self.last_error)
            return False
        return self.load_documents(directory_path)

    def create_text_chunks(self) -> bool:
        """Split the loaded documents into overlapping chunks."""
        if not self.documents:
            self.last_error = "No documents loaded."
            logger.error(self.last_error)
            return False
        splitter = RecursiveCharacterTextSplitter(
            separators=["\n\n", "\n", ". ", " ", ""],
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        self.character_split_docs = splitter.split_documents(self.documents)
        logger.info(f"Created {len(self.character_split_docs)} text chunks")
        return bool(self.character_split_docs)

    def _drop_vector_db(self) -> None:
        if self.vector_db is not None:
            try:
                self.vector_db.delete_collection()
            except Exception as e:  # pragma: no cover - best effort cleanup
                logger.debug(f"Could not delete old collection: {e}")
        self.vector_db = None
        self._collection_name = None

    def create_vector_database(self) -> bool:
        """
        Embed the chunks into a fresh in-memory Chroma collection. Any previously
        loaded documents are removed, so answers never mix in stale content.
        """
        if not self.character_split_docs:
            self.last_error = "No text chunks available."
            logger.error(self.last_error)
            return False
        if not self._ensure_embeddings():
            return False

        try:
            try:
                from langchain_chroma import Chroma
            except ImportError:
                from langchain_community.vectorstores import Chroma

            self._drop_vector_db()
            self._collection_name = f"minillm_{uuid.uuid4().hex[:12]}"
            self.vector_db = Chroma.from_documents(
                documents=self.character_split_docs,
                embedding=self.embedding_function,
                collection_name=self._collection_name,
                collection_metadata={"hnsw:space": "cosine"},
            )
            self.pdf_loaded = True
            logger.info(f"Indexed {len(self.character_split_docs)} chunks")
            return True
        except Exception as e:
            self.last_error = f"Error creating vector database: {type(e).__name__}: {e}"
            logger.exception(self.last_error)
            self.pdf_loaded = False
            return False

    def process_path(self, path: str) -> bool:
        """Full pipeline for a file or folder: load -> chunk -> index."""
        previous = (self.documents, self.loaded_files, self.current_pdf_path,
                    self.character_split_docs)
        ok = self.load_documents(path) and self.create_text_chunks() and self.create_vector_database()
        if not ok and self.pdf_loaded:
            # Keep the previously indexed documents usable if the new load failed.
            (self.documents, self.loaded_files, self.current_pdf_path,
             self.character_split_docs) = previous
        return ok

    def process_pdf(self, pdf_path: str) -> bool:
        return self.process_path(pdf_path)

    def process_directory(self, directory_path: str) -> bool:
        return self.process_path(directory_path)

    def clear_pdf_context(self) -> None:
        """Forget the loaded documents and their index."""
        self._drop_vector_db()
        self.current_pdf_path = None
        self.loaded_files = []
        self.documents = []
        self.character_split_docs = []
        self.pdf_loaded = False
        self.last_sources = []
        logger.info("Document context cleared")

    # ------------------------------------------------------------------ #
    # Chat
    # ------------------------------------------------------------------ #
    def clear_history(self) -> None:
        self.history = []
        self.last_sources = []

    @staticmethod
    def _source_label(doc: Document) -> str:
        name = doc.metadata.get("source_file", "document")
        page = doc.metadata.get("page")
        return f"{name} (p. {page})" if page else name

    def retrieve(self, query: str) -> List[Document]:
        if not self.vector_db:
            return []
        return self.vector_db.similarity_search(query, k=self.settings.top_k)

    def retrieve_for_conversation(self, query: str) -> List[Document]:
        """
        Retrieve chunks for a question that may be a follow-up ("summarize that",
        "and why?"): search with the previous question + this one, then add the best
        matches for this question alone.
        """
        previous = next((m.content for m in reversed(self.history)
                         if isinstance(m, HumanMessage)), None)
        if not previous:
            return self.retrieve(query)
        combined = self.retrieve(f"{previous}\n{query}")
        own = self.retrieve(query)
        merged: List[Document] = []
        seen = set()
        for d in combined + own:
            key = (d.metadata.get("source_file"), d.metadata.get("page"), d.page_content[:80])
            if key not in seen:
                seen.add(key)
                merged.append(d)
        return merged[: self.settings.top_k + 2]

    def _build_messages(self, query: str, mode: str) -> List[BaseMessage]:
        history = self.history[-self.settings.history_messages:] if self.settings.history_messages > 0 else []
        if mode == "pdf":
            docs = self.retrieve_for_conversation(query)
            self.last_sources = docs
            context = "\n\n".join(
                f"[Source: {self._source_label(d)}]\n{d.page_content}" for d in docs
            ) or "(no relevant excerpts found)"
            system = SystemMessage(content=DOCUMENT_SYSTEM_PROMPT.format(context=context))
        else:
            self.last_sources = []
            system = SystemMessage(content=GENERAL_SYSTEM_PROMPT)
        return [system, *history, HumanMessage(content=query)]

    def stream_chat(self, query: str, mode: str = "general",
                    stop_event: Optional[threading.Event] = None) -> Iterator[str]:
        """
        Stream the assistant's answer chunk by chunk.

        Args:
            query: the user's message.
            mode: "general" for normal chat, "pdf" to answer from the loaded documents.
            stop_event: optional event; when set, generation stops and the partial
                answer is kept (marked as stopped) in the conversation history.
        After the stream finishes, ``self.last_sources`` holds the retrieved chunks (pdf mode).
        """
        query = (query or "").strip()
        if not query:
            yield "Please enter a valid question."
            return
        if self.llm is None:
            yield f"Model not initialised. {self.last_error}".strip()
            return
        if mode == "pdf" and not self.pdf_loaded:
            yield "No document loaded. Please load a PDF, text file or folder first."
            return

        messages = self._build_messages(query, mode)
        parts: List[str] = []
        stream = None
        try:
            stream = self.llm.stream(messages)
            for chunk in stream:
                if stop_event is not None and stop_event.is_set():
                    break
                text = getattr(chunk, "content", chunk)
                if not isinstance(text, str):
                    text = str(text)
                if text:
                    parts.append(text)
                    yield text
        except Exception as e:
            logger.exception("Error while generating a response")
            msg = f"\n\n⚠️ Error talking to Ollama: {e}"
            parts.append(msg)
            yield msg
            return  # don't store failed turns in history
        finally:
            if stream is not None and hasattr(stream, "close"):
                stream.close()  # releases the HTTP connection when stopped early

        answer = "".join(parts).strip()
        if stop_event is not None and stop_event.is_set():
            answer = (answer + " …[stopped]").strip()
        self.history.extend([HumanMessage(content=query), AIMessage(content=answer)])

    # ------------------------------------------------------------------ #
    # History helpers (used to restore saved conversations / regenerate)
    # ------------------------------------------------------------------ #
    def set_history(self, messages: List[dict]) -> None:
        """Replace the memory with [{"role": "user"|"assistant", "content": str}, ...]."""
        self.history = []
        for m in messages:
            if m.get("role") == "user":
                self.history.append(HumanMessage(content=m.get("content", "")))
            elif m.get("role") == "assistant":
                self.history.append(AIMessage(content=m.get("content", "")))

    def pop_last_exchange(self) -> Optional[str]:
        """Remove the last question/answer pair from memory and return the question."""
        if len(self.history) >= 2 and isinstance(self.history[-2], HumanMessage):
            question = self.history[-2].content
            del self.history[-2:]
            return question
        return None

    def update_settings(self, **changes) -> None:
        """Change settings at runtime (e.g. temperature=0.7, top_k=4)."""
        rebuild = False
        for key, value in changes.items():
            if hasattr(self.settings, key) and value is not None:
                if getattr(self.settings, key) != value:
                    setattr(self.settings, key, value)
                    rebuild |= key in ("temperature", "ollama_base_url", "num_ctx")
        if rebuild and self.llm is not None and type(self.llm).__name__ == "ChatOllama":
            self.setup_local_models(self.settings.ollama_model)

    def chat(self, query: str, mode: str = "general") -> Tuple[str, str]:
        """Blocking chat. Returns (answer, formatted sources)."""
        answer = "".join(self.stream_chat(query, mode)).strip()
        return answer, self.format_sources()

    def format_sources(self, docs: Optional[List[Document]] = None) -> str:
        """Unique source labels of the given (default: last retrieved) chunks."""
        docs = self.last_sources if docs is None else docs
        pages: dict = {}  # file -> page numbers, in order of first appearance
        for d in docs:
            name = d.metadata.get("source_file", "document")
            page = d.metadata.get("page")
            pages.setdefault(name, [])
            if page and page not in pages[name]:
                pages[name].append(page)
        parts = []
        for name, nums in pages.items():
            nums = sorted(nums)
            if not nums:
                parts.append(name)
            elif len(nums) == 1:
                parts.append(f"{name} (p. {nums[0]})")
            else:
                parts.append(f"{name} (pp. {', '.join(map(str, nums))})")
        return ", ".join(parts)

    def chat_with_pdf(self, query: str) -> Tuple[str, str]:
        """Answer from the loaded documents. Returns (answer, retrieved context)."""
        answer = "".join(self.stream_chat(query, "pdf")).strip()
        context = "\n\n".join(d.page_content for d in self.last_sources)
        return answer, context

    def chat_general(self, query: str) -> str:
        return "".join(self.stream_chat(query, "general")).strip()

    def get_pdf_info(self) -> str:
        """Human-readable summary of the loaded content."""
        if not self.pdf_loaded:
            return "No content currently loaded."
        name = Path(self.current_pdf_path).name if self.current_pdf_path else "Unknown"
        return (
            f"📑 Source: {name}\n"
            f"📚 Files: {len(self.loaded_files)}\n"
            f"📊 Pages/sections: {len(self.documents)}\n"
            f"📝 Text chunks: {len(self.character_split_docs)}\n"
            f"🔍 Vector database: ChromaDB (in-memory, offline)"
        )


# ---------------------------------------------------------------------- #
# Terminal interface
# ---------------------------------------------------------------------- #
CLI_HELP = """Commands:
  /load <path>   load a PDF / TXT / MD file or a folder and switch to document mode
  /mode general  chat normally          /mode doc   answer from loaded documents
  /info          show loaded documents  /clear      forget conversation history
  /unload        forget loaded documents
  /help          show this help         /quit       exit"""


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="MiniLLM terminal chat (offline, Ollama)")
    parser.add_argument("--model", help="Ollama model to use (default: $OLLAMA_MODEL or llama3.2)")
    parser.add_argument("--doc", help="PDF/TXT/MD file or folder to load at start")
    args = parser.parse_args(argv)

    setup_logging(console_level=logging.CRITICAL)  # the CLI prints errors itself
    bot = UniversalChatbot()
    if not bot.setup_local_models(args.model):
        print(f"❌ {bot.last_error}")
        if not bot.missing_model:
            return 1
        try:
            answer = input(f"Download '{bot.missing_model}' now? (~2 GB for small models) [Y/n] ")
        except EOFError:
            answer = "n"
        if answer.strip().lower() not in ("", "y", "yes"):
            return 1

        def show(frac, status):
            pct = f"{frac:6.1%}" if frac is not None else "      "
            print(f"\r⤓ {pct} {status[:50]:<50}", end="", flush=True)

        ok = bot.pull_model(progress=show)
        print()
        if not ok or not bot.setup_local_models():
            print(f"❌ {bot.last_error}")
            return 1
    bot.warm_up(embeddings=bool(args.doc))
    print(f"🤖 MiniLLM ready — model: {bot.ollama_model}. Type /help for commands.")

    mode = "general"

    def load(path: str) -> None:
        nonlocal mode
        print(f"📄 Loading {path} ...")
        if bot.process_path(path):
            mode = "pdf"
            print(bot.get_pdf_info())
            print("Switched to document mode.")
        else:
            print(f"❌ {bot.last_error}")

    if args.doc:
        load(args.doc)

    while True:
        try:
            line = input(f"\n[{'doc' if mode == 'pdf' else 'chat'}] You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            return 0
        if not line:
            continue
        if line.startswith("/"):
            cmd, _, arg = line.partition(" ")
            arg = arg.strip().strip('"').strip("'")
            if cmd in ("/quit", "/exit"):
                print("Goodbye!")
                return 0
            elif cmd == "/help":
                print(CLI_HELP)
            elif cmd == "/load":
                load(arg) if arg else print("Usage: /load <path>")
            elif cmd == "/mode":
                if arg in ("doc", "pdf"):
                    if bot.pdf_loaded:
                        mode = "pdf"
                        print("Document mode.")
                    else:
                        print("Load a document first with /load <path>.")
                elif arg == "general":
                    mode = "general"
                    print("General chat mode.")
                else:
                    print("Usage: /mode general|doc")
            elif cmd == "/info":
                print(bot.get_pdf_info())
            elif cmd == "/clear":
                bot.clear_history()
                print("Conversation history cleared.")
            elif cmd == "/unload":
                bot.clear_pdf_context()
                mode = "general"
                print("Documents unloaded. General chat mode.")
            else:
                print(f"Unknown command {cmd}. Type /help.")
            continue

        print("AI: ", end="", flush=True)
        try:
            for piece in bot.stream_chat(line, mode):
                print(piece, end="", flush=True)
        except KeyboardInterrupt:
            print("\n(interrupted)")
            continue
        print()
        if mode == "pdf" and bot.last_sources:
            print(f"   📎 Sources: {bot.format_sources()}")


if __name__ == "__main__":
    sys.exit(main())
