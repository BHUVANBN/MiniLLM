"""
Tests for the MiniLLM core. They use fake LLM / embedding models, so they run
without Ollama, a GPU, or downloading any model:

    pytest -q
"""

import re
import sys
from pathlib import Path
from typing import ClassVar

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

pytest.importorskip("langchain_core")
pytest.importorskip("chromadb")

from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from universal_chatbot import Settings, UniversalChatbot

SAMPLE_PDF = ROOT / "data" / "BIS703-module-1-textbook.pdf"


class RecordingChatModel(FakeListChatModel):
    """Fake chat model that remembers the messages it was given."""

    received: ClassVar[list] = []

    def _call(self, messages, *args, **kwargs):
        type(self).received.append(messages)
        return super()._call(messages, *args, **kwargs)

    def _stream(self, messages, *args, **kwargs):
        type(self).received.append(messages)
        yield from super()._stream(messages, *args, **kwargs)


@pytest.fixture
def bot():
    RecordingChatModel.received = []
    llm = RecordingChatModel(responses=["first answer", "second answer", "third answer"])
    settings = Settings(chunk_size=200, chunk_overlap=20, top_k=3)
    return UniversalChatbot(settings=settings, llm=llm,
                            embeddings=DeterministicFakeEmbedding(size=64))


@pytest.fixture
def docs_dir(tmp_path):
    (tmp_path / "apples.txt").write_text("Apples are red fruits that grow on trees. " * 10)
    sub = tmp_path / "nested"
    sub.mkdir()
    (sub / "notes.md").write_text("# Notes\n\nBananas are yellow and rich in potassium. " * 10)
    (tmp_path / "ignored.csv").write_text("a,b\n1,2")
    return tmp_path


def test_general_chat_streams_and_keeps_history(bot):
    chunks = list(bot.stream_chat("hello", "general"))
    assert "".join(chunks) == "first answer"
    assert len(chunks) > 1  # streamed, not one blob

    assert bot.chat_general("and again?") == "second answer"
    last_call = RecordingChatModel.received[-1]
    assert isinstance(last_call[0], SystemMessage)
    # previous turn is included as conversation memory
    assert [type(m) for m in last_call[1:]] == [HumanMessage, AIMessage, HumanMessage]
    assert last_call[1].content == "hello" and last_call[2].content == "first answer"

    bot.clear_history()
    bot.chat_general("fresh")
    assert len(RecordingChatModel.received[-1]) == 2


def test_history_is_trimmed(bot):
    bot.settings.history_messages = 2
    bot.llm = RecordingChatModel(responses=["a"] * 5)
    for q in ("q1", "q2", "q3"):
        bot.chat_general(q)
    last_call = RecordingChatModel.received[-1]
    assert [m.content for m in last_call[1:]] == ["q2", "a", "q3"]


def test_empty_query_and_missing_document(bot):
    assert bot.chat_general("   ") == "Please enter a valid question."
    answer, context = bot.chat_with_pdf("anything")
    assert "No document loaded" in answer and context == ""
    assert RecordingChatModel.received == []  # the model was never called


def test_model_not_initialised():
    b = UniversalChatbot(llm=None)
    b.last_error = "Cannot reach Ollama"
    assert "Cannot reach Ollama" in b.chat_general("hi")


def test_load_folder_recursively(bot, docs_dir):
    assert bot.process_path(str(docs_dir))
    assert sorted(bot.loaded_files) == ["apples.txt", "notes.md"]  # csv skipped
    assert bot.pdf_loaded and len(bot.character_split_docs) > 2
    assert "Files: 2" in bot.get_pdf_info()


def test_document_chat_uses_context_and_reports_sources(bot, docs_dir):
    bot.process_path(str(docs_dir / "apples.txt"))
    answer, sources = bot.chat("What colour are apples?", "pdf")
    assert answer == "first answer"
    assert sources == "apples.txt"
    system = RecordingChatModel.received[-1][0].content
    assert "Apples are red" in system and "[Source: apples.txt]" in system


def test_reloading_replaces_old_documents(bot, docs_dir):
    bot.process_path(str(docs_dir / "apples.txt"))
    bot.process_path(str(docs_dir / "nested" / "notes.md"))
    retrieved = bot.retrieve("fruit")
    assert retrieved and {d.metadata["source_file"] for d in retrieved} == {"notes.md"}


def test_failed_load_keeps_previous_documents(bot, docs_dir):
    bot.process_path(str(docs_dir / "apples.txt"))
    assert not bot.process_path(str(docs_dir / "does-not-exist.pdf"))
    assert "not found" in bot.last_error
    assert bot.pdf_loaded and bot.loaded_files == ["apples.txt"]


def test_unsupported_and_empty_inputs(bot, tmp_path):
    assert not bot.process_path(str(tmp_path))  # empty folder
    assert "No supported documents" in bot.last_error
    csv = tmp_path / "x.csv"
    csv.write_text("1,2")
    assert not bot.process_path(str(csv))
    assert "Unsupported" in bot.last_error


def test_clear_context(bot, docs_dir):
    bot.process_path(str(docs_dir))
    bot.clear_pdf_context()
    assert not bot.pdf_loaded and bot.vector_db is None and bot.loaded_files == []


@pytest.mark.skipif(not SAMPLE_PDF.exists(), reason="sample PDF not present")
def test_pdf_pages_have_page_numbers(bot):
    pytest.importorskip("pypdf")
    assert bot.process_pdf(str(SAMPLE_PDF))
    pages = [d.metadata["page"] for d in bot.documents]
    assert pages[0] == 1 and len(pages) > 5
    bot.chat("What is a business information system?", "pdf")
    assert re.search(r"\(pp?\. \d", bot.format_sources())


def test_model_name_matching():
    installed = ["llama3.2:latest", "mistral:7b"]
    assert UniversalChatbot._model_matches("llama3.2", installed)
    assert UniversalChatbot._model_matches("mistral:7b", installed)
    assert not UniversalChatbot._model_matches("mistral", installed)


def test_check_ollama_unreachable(monkeypatch):
    monkeypatch.setattr(UniversalChatbot, "find_ollama_binary", staticmethod(lambda: "/x/ollama"))
    monkeypatch.setattr(UniversalChatbot, "start_ollama", lambda self, wait=15.0: False)
    b = UniversalChatbot(settings=Settings(ollama_base_url="http://127.0.0.1:9"))
    ok, msg = b.check_ollama()
    assert not ok and "ollama serve" in msg
    assert not b.setup_local_models()
    assert "Cannot reach Ollama" in b.last_error


def test_stop_event_keeps_partial_answer(bot):
    import threading
    stop = threading.Event()
    pieces = []
    for i, chunk in enumerate(bot.stream_chat("hello", "general", stop)):
        pieces.append(chunk)
        if i == 2:
            stop.set()
    assert "".join(pieces) == "fir"
    assert bot.history[-1].content == "fir …[stopped]"


def test_set_history_and_pop_last_exchange(bot):
    bot.set_history([{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"},
                     {"role": "user", "content": "q2"}, {"role": "assistant", "content": "a2"}])
    assert len(bot.history) == 4
    assert bot.pop_last_exchange() == "q2"
    assert [m.content for m in bot.history] == ["q1", "a1"]
    bot.clear_history()
    assert bot.pop_last_exchange() is None


def test_update_settings(bot):
    bot.update_settings(top_k=2, temperature=None)
    assert bot.settings.top_k == 2 and bot.settings.temperature == 0.3


def test_sources_grouped_by_file(bot):
    from langchain_core.documents import Document
    docs = [Document(page_content="x", metadata={"source_file": "a.pdf", "page": p})
            for p in (9, 2, 9)] + [Document(page_content="y", metadata={"source_file": "b.txt"})]
    assert bot.format_sources(docs) == "a.pdf (pp. 2, 9), b.txt"


def test_ollama_not_installed_message(monkeypatch):
    monkeypatch.setattr(UniversalChatbot, "find_ollama_binary", staticmethod(lambda: None))
    b = UniversalChatbot(settings=Settings(ollama_base_url="http://127.0.0.1:9"))
    ok, msg = b.check_ollama()
    assert not ok and "not installed" in msg and "ollama.com" in msg
