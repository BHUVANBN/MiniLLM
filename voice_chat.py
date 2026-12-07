#!/usr/bin/env python3
"""
Voice Chat Module for MiniLLM — offline speech in and speech out.

Speech in (microphone → text)
  * Capture: sounddevice or PyAudio if installed, otherwise ``arecord`` / ``pw-record``
    on Linux. No compiled audio library is required on Linux.
  * Built-in voice-activity detection: recording starts when you speak and stops after
    a short pause, with a live level meter callback for the UI.
  * Recognition: faster-whisper (offline, recommended); PocketSphinx (offline) or Google
    (online, opt-in with ALLOW_ONLINE_STT=true) via SpeechRecognition as fallbacks.

Speech out (text → speaker)
  * Piper neural voices (offline, natural sounding; downloaded once, ~60 MB per voice).
  * System voice via pyttsx3 (espeak / SAPI5 / NSSpeech) as a fallback.
  * Replies can be spoken *while they stream*: text is fed in, split into sentences,
    synthesised on one thread and played on another, so speech starts after the first
    sentence. Stopping is immediate.
"""

from __future__ import annotations

import logging
import math
import os
import platform
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import wave
from array import array
from collections import deque
from pathlib import Path
from typing import Callable, Iterable, Iterator, List, Optional, Tuple

logger = logging.getLogger("minillm.voice")

SAMPLE_RATE = 16000
FRAME_MS = 30
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000
FRAME_BYTES = FRAME_SAMPLES * 2

PIPER_VOICES = {
    "en_US-lessac-medium": "English (US) · Lessac — natural, default",
    "en_US-amy-medium": "English (US) · Amy",
    "en_US-hfc_female-medium": "English (US) · HFC female",
    "en_US-ryan-high": "English (US) · Ryan — male, high quality",
    "en_GB-alba-medium": "English (UK) · Alba",
    "en_GB-northern_english_male-medium": "English (UK) · Northern male",
    "de_DE-thorsten-medium": "German · Thorsten",
    "fr_FR-siwis-medium": "French · Siwis",
    "es_ES-davefx-medium": "Spanish · Davefx",
    "it_IT-paola-medium": "Italian · Paola",
    "hi_IN-pratham-medium": "Hindi · Pratham",
}
PIPER_URL = ("https://huggingface.co/rhasspy/piper-voices/resolve/main/"
             "{family}/{code}/{name}/{quality}/{voice}{ext}?download=true")

WHISPER_MODELS = ["tiny.en", "base.en", "small.en", "tiny", "base", "small", "medium"]

INSTALL_HINT = "Install voice support with:  pip install -r requirements-voice.txt"


def _has_module(name: str) -> bool:
    try:
        __import__(name)
        return True
    except Exception:  # ImportError, or OSError when a native library is missing
        return False


def _default_voices_dir() -> Path:
    try:
        from app_state import minillm_home
        return minillm_home() / "voices"
    except Exception:
        return Path.home() / ".minillm" / "voices"


# ---------------------------------------------------------------------- #
# Text helpers
# ---------------------------------------------------------------------- #
def clean_for_speech(text: str) -> str:
    """Strip markdown/code so the voice doesn't read out symbols."""
    text = re.sub(r"```.*?(```|$)", " ", text, flags=re.S)  # code blocks (even unclosed)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)  # links / images
    text = re.sub(r"https?://\S+", "link", text)
    text = re.sub(r"^\s{0,3}#{1,6}\s*", "", text, flags=re.M)  # headings
    text = re.sub(r"^\s*(?:[-*+•]|\d+[.)])\s+", "", text, flags=re.M)  # list markers
    text = re.sub(r"^\s*\|?[-:| ]{3,}\|?\s*$", "", text, flags=re.M)  # table rules
    text = text.replace("|", ", ")
    text = re.sub(r"[*_~>#]+", "", text)
    text = re.sub(r"[\U0001F300-\U0001FAFF☀-➿️]", "", text)  # emoji
    text = re.sub(r"\s*\n\s*", ". ", text.strip())
    text = re.sub(r"([.!?;:,])\s*\.(\s|$)", r"\1\2", text)  # "!." / ".." from line joins
    text = re.sub(r"(^|\s)\.\s", r"\1", text)
    return re.sub(r"\s+", " ", text).strip(" ,")


def split_sentences(text: str) -> List[str]:
    """Split text into sentence-sized pieces so speech can start early and stop quickly."""
    parts = re.split(r"(?<=[.!?;:])\s+", text)
    return [p.strip() for p in parts if p.strip(" .,")]


class SentenceBuffer:
    """Collects streamed text and hands out complete, speakable sentences."""

    _BOUNDARY = re.compile(r"[.!?](?=\s)|\n\s*\n|\n(?=\s*(?:[-*+•]|\d+[.)])\s)")

    def __init__(self):
        self.buffer = ""

    def feed(self, chunk: str) -> List[str]:
        self.buffer += chunk
        if self.buffer.count("```") % 2 == 1:
            return []  # inside a code block: wait until it closes
        # Code is never spoken; drop finished blocks so no boundary falls inside one.
        self.buffer = re.sub(r"```.*?```", "\n\n", self.buffer, flags=re.S)
        last = None
        for m in self._BOUNDARY.finditer(self.buffer):
            last = m
        if last is None:
            return []
        ready, self.buffer = self.buffer[:last.end()], self.buffer[last.end():]
        return split_sentences(clean_for_speech(ready))

    def flush(self) -> List[str]:
        ready, self.buffer = self.buffer, ""
        return split_sentences(clean_for_speech(ready))


# ---------------------------------------------------------------------- #
# Microphone capture
# ---------------------------------------------------------------------- #
def frame_rms(frame: bytes) -> float:
    samples = array("h")
    samples.frombytes(frame[: len(frame) - len(frame) % 2])
    if sys.byteorder == "big":
        samples.byteswap()
    if not samples:
        return 0.0
    # Remove any DC offset first: some mics/drivers add one, and it is not sound.
    mean = sum(samples) / len(samples)
    return math.sqrt(sum((s - mean) ** 2 for s in samples) / len(samples))


def frame_clipping(frame: bytes) -> float:
    """Fraction of samples at (or next to) full scale."""
    samples = array("h")
    samples.frombytes(frame[: len(frame) - len(frame) % 2])
    if not samples:
        return 0.0
    return sum(1 for s in samples if s >= 32000 or s <= -32000) / len(samples)


def rms_to_level(rms: float) -> float:
    """Map RMS of 16-bit audio to a 0..1 meter value (log scale, ~30–80 dB)."""
    db = 20 * math.log10(max(rms, 1.0))
    return max(0.0, min(1.0, (db - 30) / 50))


def detect_mic_backend() -> Optional[str]:
    if _has_module("sounddevice"):
        return "sounddevice"
    if _has_module("pyaudio"):
        return "pyaudio"
    if shutil.which("arecord"):
        return "arecord"
    if shutil.which("pw-record"):
        return "pw-record"
    return None


def list_microphones(backend: Optional[str] = None) -> List[Tuple[str, str]]:
    """[(device_id, label)] for the given capture backend. "default" is always first."""
    backend = backend or detect_mic_backend()
    mics = [("default", "System default")]
    try:
        if backend == "sounddevice":
            import sounddevice as sd
            for i, d in enumerate(sd.query_devices()):
                if d.get("max_input_channels", 0) > 0:
                    mics.append((str(i), d["name"]))
        elif backend == "pyaudio":
            import pyaudio
            pa = pyaudio.PyAudio()
            try:
                for i in range(pa.get_device_count()):
                    d = pa.get_device_info_by_index(i)
                    if d.get("maxInputChannels", 0) > 0:
                        mics.append((str(i), d["name"]))
            finally:
                pa.terminate()
        elif backend == "arecord":
            out = subprocess.run(["arecord", "-l"], capture_output=True, text=True,
                                 timeout=5).stdout
            for m in re.finditer(r"card (\d+): [^\[]*\[([^\]]*)\], device (\d+): [^\[]*\[([^\]]*)\]", out):
                card, card_name, dev, dev_name = m.groups()
                mics.append((f"plughw:{card},{dev}", f"{card_name} – {dev_name}"))
    except Exception as e:
        logger.warning(f"Could not list microphones: {e}")
    return mics


class MicStream:
    """Yields 30 ms frames of 16 kHz mono 16-bit PCM from the chosen backend."""

    def __init__(self, backend: str, device: str = "default"):
        self.backend = backend
        self.device = device
        self._proc = None
        self._stream = None
        self._pa = None

    def __enter__(self):
        dev = None if self.device in ("", "default") else self.device
        if self.backend == "sounddevice":
            import sounddevice as sd
            self._stream = sd.RawInputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16",
                                             blocksize=FRAME_SAMPLES,
                                             device=int(dev) if dev and dev.isdigit() else dev)
            self._stream.start()
        elif self.backend == "pyaudio":
            import pyaudio
            self._pa = pyaudio.PyAudio()
            self._stream = self._pa.open(format=pyaudio.paInt16, channels=1, rate=SAMPLE_RATE,
                                         input=True, frames_per_buffer=FRAME_SAMPLES,
                                         input_device_index=int(dev) if dev else None)
        elif self.backend == "arecord":
            cmd = ["arecord", "-q", "-t", "raw", "-f", "S16_LE", "-r", str(SAMPLE_RATE), "-c", "1"]
            if dev:
                cmd += ["-D", dev]
            self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        elif self.backend == "pw-record":
            cmd = ["pw-record", "--rate", str(SAMPLE_RATE), "--channels", "1",
                   "--format", "s16", "-"]
            if dev:
                cmd[1:1] = ["--target", dev]
            self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        else:
            raise RuntimeError("No microphone backend available")
        return self

    def frames(self) -> Iterator[bytes]:
        while True:
            if self.backend == "sounddevice":
                data, _ = self._stream.read(FRAME_SAMPLES)
                yield bytes(data)
            elif self.backend == "pyaudio":
                yield self._stream.read(FRAME_SAMPLES, exception_on_overflow=False)
            else:
                data = self._proc.stdout.read(FRAME_BYTES)
                if not data:
                    err = self._proc.stderr.read().decode(errors="replace").strip()
                    raise RuntimeError(f"Microphone stopped: {err or 'no audio data'}")
                yield data

    def __exit__(self, *exc):
        try:
            if self._proc is not None:
                self._proc.terminate()
                self._proc.wait(timeout=2)
            if self._stream is not None:
                if self.backend == "sounddevice":
                    self._stream.stop()
                self._stream.close()
            if self._pa is not None:
                self._pa.terminate()
        except Exception as e:
            logger.debug(f"Error closing microphone: {e}")
        return False


class NoSpeechError(Exception):
    pass


MIC_TOO_LOUD = ("Your microphone is overloaded: it records loud noise even in silence, so speech "
                "can't be heard. Lower the input volume (Ubuntu: Settings → Sound → Input, "
                "about 40–60%) and try again.")
NOISE_LIMIT = 6000.0  # background RMS above this (of 32768) means a saturated / broken input


class MicTooLoudError(NoSpeechError):
    pass


def record_utterance(frames: Iterable[bytes], *, cancel: threading.Event,
                     finish: threading.Event, on_level: Optional[Callable[[float], None]] = None,
                     start_timeout: float = 8.0, max_seconds: float = 30.0,
                     end_silence: float = 1.0) -> Optional[bytes]:
    """
    Voice-activity detection over a stream of 30 ms frames.

    Returns the recorded utterance (with a short lead-in) once the speaker pauses for
    ``end_silence`` seconds, ``finish`` is set, or ``max_seconds`` pass. Returns None if
    cancelled. Raises NoSpeechError if nobody speaks within ``start_timeout`` seconds.
    """
    calib, clip, preroll = [], [], deque(maxlen=10)
    flat = 0  # leading frames with no varying signal (device start-up)
    threshold = None
    voiced = silent = 0
    started = False
    audio = bytearray()
    t0 = time.monotonic()

    for frame in frames:
        if cancel.is_set():
            return None
        level = frame_rms(frame)
        if on_level:
            on_level(rms_to_level(level))

        if threshold is None:  # first ~300 ms: measure background noise
            if level < 1.0:
                # Many mics send a flat (or pinned) signal while starting: skip up to 1 s.
                flat += 1
                if flat * FRAME_MS < 1000:
                    continue
                if frame_clipping(frame) > 0.5:
                    logger.warning("Microphone saturated: signal pinned at full scale")
                    raise MicTooLoudError(MIC_TOO_LOUD)
                raise NoSpeechError("The microphone sends no sound — check that it isn't "
                                    "muted (Settings → Sound → Input) and is selected in ⚙ Settings")
            calib.append(level)
            clip.append(frame_clipping(frame))
            preroll.append(frame)
            if len(calib) >= 10:
                noise = sorted(calib)[len(calib) // 2]
                if noise > NOISE_LIMIT or sorted(clip)[len(clip) // 2] > 0.05:
                    logger.warning(f"Microphone saturated: noise {noise:.0f}, clipping {sorted(clip)[len(clip) // 2]:.0%}")
                    raise MicTooLoudError(MIC_TOO_LOUD)
                threshold = max(noise * 2.5, 300.0)
            continue

        if not started:
            preroll.append(frame)
            voiced = voiced + 1 if level > threshold else 0
            if voiced >= 3:  # ~90 ms of sound above the noise floor
                started = True
                for f in preroll:
                    audio.extend(f)
            elif finish.is_set():
                return None
            elif time.monotonic() - t0 > start_timeout:
                raise NoSpeechError("No speech detected — check the microphone in ⚙ Settings")
            continue

        audio.extend(frame)
        silent = silent + 1 if level < threshold * 0.8 else 0
        if (silent * FRAME_MS / 1000 >= end_silence or finish.is_set()
                or len(audio) >= max_seconds * SAMPLE_RATE * 2):
            break
    return bytes(audio) if started else None


# ---------------------------------------------------------------------- #
# Speech to text
# ---------------------------------------------------------------------- #
def _resample_pcm16(pcm: bytes, rate: int, channels: int, width: int) -> bytes:
    """Convert raw PCM to 16 kHz mono 16-bit."""
    import numpy as np
    dtype = {1: np.uint8, 2: np.int16, 4: np.int32}.get(width)
    if dtype is None:
        raise ValueError(f"Unsupported sample width: {width} bytes")
    a = np.frombuffer(pcm, dtype=dtype).astype(np.float32)
    if width == 1:
        a = (a - 128) * 256
    elif width == 4:
        a = a / 65536
    if channels > 1:
        a = a[: len(a) - len(a) % channels].reshape(-1, channels).mean(axis=1)
    if rate != SAMPLE_RATE and len(a):
        target = int(len(a) * SAMPLE_RATE / rate)
        a = np.interp(np.linspace(0, len(a) - 1, target), np.arange(len(a)), a)
    return np.clip(a, -32768, 32767).astype(np.int16).tobytes()


def load_audio_pcm16k(path: str) -> bytes:
    """Read an audio file as 16 kHz mono 16-bit PCM (WAV directly, anything else via ffmpeg)."""
    try:
        with wave.open(path, "rb") as w:
            return _resample_pcm16(w.readframes(w.getnframes()), w.getframerate(),
                                   w.getnchannels(), w.getsampwidth())
    except (wave.Error, EOFError):
        pass
    if not shutil.which("ffmpeg"):
        raise RuntimeError("This audio format needs ffmpeg (or record as WAV)")
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "s16le", "-ac", "1",
                          "-ar", str(SAMPLE_RATE), "-"], capture_output=True, timeout=120)
    if out.returncode != 0:
        raise RuntimeError(out.stderr.decode(errors="replace").strip() or "ffmpeg failed")
    return out.stdout

class SpeechToText:
    def __init__(self, engine: str = "auto", model: str = "base.en", language: str = "auto"):
        self.model_name = model or "base.en"
        self.language = language or "auto"
        self._whisper = None
        self._lock = threading.Lock()
        self.engine = self._pick(engine or os.getenv("STT_ENGINE", "auto"))

    @staticmethod
    def _pick(wanted: str) -> Optional[str]:
        wanted = (wanted or "auto").lower()
        allow_online = os.getenv("ALLOW_ONLINE_STT", "false").lower() in ("1", "true", "yes")
        has_sr = _has_module("speech_recognition")
        options = {
            "whisper": _has_module("faster_whisper"),
            "sphinx": has_sr and _has_module("pocketsphinx"),
            "google": has_sr,
        }
        if wanted in options and options[wanted]:
            if wanted == "google":
                logger.warning("Using Google speech recognition: audio is sent online")
            return wanted
        for engine in ("whisper", "sphinx"):
            if options[engine]:
                return engine
        if options["google"] and allow_online:
            logger.warning("Using Google speech recognition: audio is sent online")
            return "google"
        return None

    @property
    def available(self) -> bool:
        return self.engine is not None

    def describe(self) -> str:
        if self.engine == "whisper":
            return f"Whisper {self.model_name} (offline)"
        return {"sphinx": "PocketSphinx (offline)", "google": "Google (online)"}.get(
            self.engine, "unavailable")

    def _whisper_model(self):
        with self._lock:
            if self._whisper is None:
                from faster_whisper import WhisperModel
                logger.info(f"Loading faster-whisper model '{self.model_name}'")
                try:  # use the cached copy without any network access
                    self._whisper = WhisperModel(self.model_name, device="cpu",
                                                 compute_type="int8", local_files_only=True)
                except Exception:
                    logger.info("Whisper model not cached yet; downloading it once")
                    self._whisper = WhisperModel(self.model_name, device="cpu", compute_type="int8")
            return self._whisper

    def preload(self) -> None:
        """Load the model in the background so the first voice question is fast."""
        if self.engine == "whisper":
            threading.Thread(target=self._safe_preload, daemon=True).start()

    def _safe_preload(self):
        try:
            self._whisper_model()
        except Exception as e:
            logger.warning(f"Could not preload Whisper: {e}")

    def _whisper_transcribe(self, audio) -> str:
        lang = None if self.language == "auto" else self.language
        if self.model_name.endswith(".en"):
            lang = "en"
        segments, _ = self._whisper_model().transcribe(audio, beam_size=1, vad_filter=True,
                                                      language=lang)
        return " ".join(s.text.strip() for s in segments).strip()

    def transcribe_pcm(self, pcm: bytes) -> str:
        """Transcribe 16 kHz mono 16-bit PCM."""
        if self.engine == "whisper":
            import numpy as np
            samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
            return self._whisper_transcribe(samples)
        import speech_recognition as sr
        data = sr.AudioData(pcm, SAMPLE_RATE, 2)
        rec = sr.Recognizer()
        lang = "en-US" if self.language in ("auto", "en") else self.language
        if self.engine == "sphinx":
            return rec.recognize_sphinx(data)
        if self.engine == "google":
            return rec.recognize_google(data, language=lang)
        raise RuntimeError("No speech recognizer available. " + INSTALL_HINT)

    def transcribe_file(self, path: str) -> str:
        """Transcribe an audio file (WAV natively; other formats need ffmpeg)."""
        return self.transcribe_pcm(load_audio_pcm16k(str(path)))


# ---------------------------------------------------------------------- #
# Text to speech
# ---------------------------------------------------------------------- #
def _piper_module():
    for name in ("piper_tts", "piper"):
        try:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return __import__(name)
        except Exception:
            continue
    return None


class PiperTTS:
    """Piper neural text-to-speech (offline once the voice is downloaded)."""

    name = "piper"

    def __init__(self, voice: str = "en_US-lessac-medium", voices_dir: Optional[Path] = None):
        self.voice_name = voice or "en_US-lessac-medium"
        self.voices_dir = Path(voices_dir or _default_voices_dir())
        self._voice = None
        self._loaded_name = None
        self._lock = threading.Lock()

    @staticmethod
    def available() -> bool:
        return _piper_module() is not None

    def voice_path(self, voice: Optional[str] = None) -> Path:
        return self.voices_dir / f"{voice or self.voice_name}.onnx"

    def installed_voices(self) -> List[str]:
        if not self.voices_dir.exists():
            return []
        return sorted(p.stem for p in self.voices_dir.glob("*.onnx")
                      if p.with_suffix(".onnx.json").exists())

    def is_installed(self, voice: Optional[str] = None) -> bool:
        return (voice or self.voice_name) in self.installed_voices()

    def download(self, voice: Optional[str] = None,
                 progress: Optional[Callable[[float], None]] = None) -> Path:
        """Download a voice (model + config) from the Piper voice repository."""
        voice = voice or self.voice_name
        m = re.fullmatch(r"(([a-z]{2,3})_[A-Za-z]{2,3})-(.+)-(x_low|low|medium|high)", voice)
        if not m:
            raise ValueError(f"Not a Piper voice name: {voice}")
        code, family, name, quality = m.groups()
        self.voices_dir.mkdir(parents=True, exist_ok=True)
        for ext in (".onnx.json", ".onnx"):
            url = PIPER_URL.format(family=family, code=code, name=name, quality=quality,
                                   voice=voice, ext=ext)
            target = self.voices_dir / f"{voice}{ext}"
            tmp = target.with_suffix(target.suffix + ".part")
            logger.info(f"Downloading {url}")
            with urllib.request.urlopen(url, timeout=30) as resp, open(tmp, "wb") as out:
                total = int(resp.headers.get("Content-Length") or 0)
                done = 0
                while True:
                    block = resp.read(256 * 1024)
                    if not block:
                        break
                    out.write(block)
                    done += len(block)
                    if progress and total and ext == ".onnx":
                        progress(done / total)
            os.replace(tmp, target)
        if progress:
            progress(1.0)
        return self.voice_path(voice)

    def _load(self):
        if self._voice is None or self._loaded_name != self.voice_name:
            mod = _piper_module()
            if mod is None:
                raise RuntimeError("piper-tts is not installed")
            path = self.voice_path()
            if not path.exists():
                raise FileNotFoundError(f"Piper voice '{self.voice_name}' is not downloaded")
            self._voice = mod.PiperVoice.load(str(path))
            self._loaded_name = self.voice_name
        return self._voice

    def synth(self, text: str, path: str, rate: float = 1.0, volume: float = 1.0) -> None:
        with self._lock:
            voice = self._load()
            mod = _piper_module()
            with wave.open(path, "wb") as wav:
                if hasattr(voice, "synthesize_wav"):  # piper-tts >= 1.3
                    cfg = mod.SynthesisConfig(length_scale=1.0 / max(0.3, rate),
                                              volume=max(0.0, min(1.0, volume)))
                    voice.synthesize_wav(text, wav, syn_config=cfg)
                else:  # piper-tts 1.2
                    voice.synthesize(text, wav, length_scale=1.0 / max(0.3, rate))


class SystemTTS:
    """Operating-system voice through pyttsx3 (espeak-ng / SAPI5 / NSSpeechSynthesizer)."""

    name = "system"
    BASE_RATE = 175  # words per minute at speed 1.0

    def __init__(self, voice_id: str = ""):
        self.voice_id = voice_id
        self._engine = None
        self._lock = threading.Lock()

    @staticmethod
    def available() -> bool:
        return _has_module("pyttsx3")

    def _get_engine(self):
        if self._engine is None:
            import pyttsx3
            self._engine = pyttsx3.init()
        return self._engine

    def voices(self) -> List[Tuple[str, str]]:
        try:
            with self._lock:
                return [(v.id, v.name) for v in self._get_engine().getProperty("voices")]
        except Exception as e:
            logger.warning(f"Could not list system voices: {e}")
            return []

    def synth(self, text: str, path: str, rate: float = 1.0, volume: float = 1.0) -> None:
        with self._lock:
            eng = self._get_engine()
            eng.setProperty("rate", int(self.BASE_RATE * rate))
            eng.setProperty("volume", max(0.0, min(1.0, volume)))
            if self.voice_id:
                eng.setProperty("voice", self.voice_id)
            eng.save_to_file(text, path)
            eng.runAndWait()
        if not os.path.exists(path) or os.path.getsize(path) < 100:
            raise RuntimeError("System voice produced no audio (is espeak-ng installed?)")


# ---------------------------------------------------------------------- #
# Playback
# ---------------------------------------------------------------------- #
def detect_player() -> Optional[str]:
    if _has_module("sounddevice") and _has_module("numpy"):
        return "sounddevice"
    system = platform.system()
    if system == "Windows":
        return "winsound"
    if system == "Darwin" and shutil.which("afplay"):
        return "afplay"
    for cmd in ("pw-play", "paplay", "aplay", "ffplay"):
        if shutil.which(cmd):
            return cmd
    return None


def play_wav(path: str, player: str, should_stop: Callable[[], bool]) -> None:
    """Play a WAV file, returning early (and silencing it) as soon as should_stop() is true."""
    if player == "sounddevice":
        import numpy as np
        import sounddevice as sd
        with wave.open(path, "rb") as w:
            nframes, rate, channels = w.getnframes(), w.getframerate(), w.getnchannels()
            data = np.frombuffer(w.readframes(nframes), dtype=np.int16).reshape(-1, channels)
        sd.play(data, rate)
        end = time.monotonic() + nframes / rate
        while time.monotonic() < end + 0.1:
            if should_stop():
                sd.stop()
                return
            time.sleep(0.03)
        sd.wait()
        return
    if player == "winsound":
        import winsound
        with wave.open(path, "rb") as w:
            duration = w.getnframes() / w.getframerate()
        winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC)
        end = time.monotonic() + duration
        while time.monotonic() < end:
            if should_stop():
                winsound.PlaySound(None, winsound.SND_PURGE)
                return
            time.sleep(0.03)
        return
    cmd = {"aplay": ["aplay", "-q", path], "ffplay": ["ffplay", "-nodisp", "-autoexit",
                                                       "-loglevel", "quiet", path]}.get(player, [player, path])
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    while proc.poll() is None:
        if should_stop():
            proc.terminate()
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                proc.kill()
            return
        time.sleep(0.03)


# ---------------------------------------------------------------------- #
# Voice chat controller
# ---------------------------------------------------------------------- #
_END = object()  # end-of-utterance marker in the speech queues


class VoiceChat:
    """
    High-level voice controller used by the UIs.

    Callbacks (all optional, all called from worker threads):
        on_listening_start(), on_listening_stop(), on_level(0..1), on_transcribing(),
        on_speech_recognized(text), on_speaking_start(), on_speaking_stop(), on_error(msg)
    """

    def __init__(self, settings=None, voices_dir: Optional[Path] = None):
        self.mic_backend = detect_mic_backend()
        self.player = detect_player()
        self.microphone = "default"
        self.rate = 1.0
        self.volume = 0.9
        self.tts_preference = "auto"
        self.piper = PiperTTS(voices_dir=voices_dir)
        self.system_tts = SystemTTS()
        self.stt = SpeechToText()
        self.tts = None

        self.listening = False
        self.transcribing = False
        self.speaking = False
        self._cancel = threading.Event()
        self._finish = threading.Event()

        self._gen = 0  # bumping it invalidates everything queued or playing
        self._text_q: "queue.Queue" = queue.Queue()
        self._audio_q: "queue.Queue" = queue.Queue()
        self._stream_buffer: Optional[SentenceBuffer] = None
        self._stream_gen = -1
        self._synthesizing = False
        self._tmpdir = tempfile.mkdtemp(prefix="minillm_tts_")

        for name in ("on_speech_recognized", "on_listening_start", "on_listening_stop",
                     "on_speaking_start", "on_speaking_stop", "on_error", "on_level",
                     "on_transcribing"):
            setattr(self, name, None)

        self.configure(settings)
        threading.Thread(target=self._synth_worker, name="tts-synth", daemon=True).start()
        threading.Thread(target=self._play_worker, name="tts-play", daemon=True).start()
        logger.info(f"Voice: {self.describe()}")

    # ------------------------------------------------------------------ #
    # Configuration / status
    # ------------------------------------------------------------------ #
    def configure(self, settings=None) -> None:
        """Apply a UserSettings object (or anything with the same attributes)."""
        if settings is not None:
            self.microphone = getattr(settings, "microphone", "default") or "default"
            self.rate = float(getattr(settings, "speech_rate", 1.0))
            self.volume = float(getattr(settings, "volume", 0.9))
            self.tts_preference = getattr(settings, "tts_engine", "auto")
            self.piper.voice_name = getattr(settings, "piper_voice", self.piper.voice_name)
            self.system_tts.voice_id = getattr(settings, "system_voice", "")
            model = getattr(settings, "stt_model", "base.en")
            language = getattr(settings, "stt_language", "auto")
            if model != self.stt.model_name or language != self.stt.language:
                self.stt = SpeechToText(model=model, language=language)
        self.tts = self._pick_tts()

    def _pick_tts(self):
        pref = self.tts_preference
        piper_ok = self.piper.available() and self.piper.is_installed()
        if pref == "piper" and self.piper.available():
            return self.piper  # downloads the voice on first use if needed
        if pref == "system" and self.system_tts.available():
            return self.system_tts
        if piper_ok:
            return self.piper
        if self.system_tts.available():
            return self.system_tts
        if self.piper.available():
            return self.piper
        return None

    @property
    def can_listen(self) -> bool:
        return self.mic_backend is not None and self.stt.available

    @property
    def can_speak(self) -> bool:
        return self.tts is not None and self.player is not None

    @property
    def available(self) -> bool:
        return self.can_listen or self.can_speak

    def is_available(self) -> bool:
        return self.available

    def is_listening(self) -> bool:
        return self.listening

    def is_speaking(self) -> bool:
        return self.speaking

    def has_pending_speech(self) -> bool:
        """True while anything is being said or is still queued to be said."""
        return (self.speaking or self._synthesizing or self._stream_buffer is not None
                or not self._text_q.empty() or not self._audio_q.empty())

    def tts_description(self) -> str:
        if self.tts is self.piper:
            label = PIPER_VOICES.get(self.piper.voice_name, self.piper.voice_name)
            suffix = "" if self.piper.is_installed() else " (downloads on first use)"
            return f"Piper neural · {label}{suffix}"
        if self.tts is self.system_tts:
            return "System voice (pyttsx3)"
        return "unavailable"

    def describe(self) -> str:
        return (f"mic: {self.mic_backend or 'none'} · speech recognition: {self.stt.describe()} · "
                f"voice: {self.tts_description()} · player: {self.player or 'none'}")

    @property
    def reason_unavailable(self) -> str:
        problems = []
        if self.mic_backend is None:
            problems.append("no microphone backend (install sounddevice, or alsa-utils on Linux)")
        if not self.stt.available:
            problems.append("no offline speech recognizer (pip install faster-whisper)")
        if self.tts is None:
            problems.append("no text-to-speech engine (pip install piper-tts)")
        if self.player is None:
            problems.append("no audio player found")
        return "; ".join(problems) + (f". {INSTALL_HINT}" if problems else "")

    def set_callbacks(self, **callbacks) -> None:
        for name, cb in callbacks.items():
            setattr(self, name, cb)

    def _emit(self, name: str, *args) -> None:
        cb = getattr(self, name, None)
        if cb:
            try:
                cb(*args)
            except Exception as e:  # never let a UI callback kill a worker thread
                logger.error(f"Voice callback {name} failed: {e}")

    # ------------------------------------------------------------------ #
    # Listening
    # ------------------------------------------------------------------ #
    def start_listening(self, end_silence: float = 1.0) -> bool:
        """Record one utterance (stops automatically on a pause), then transcribe it."""
        if not self.can_listen or self.listening or self.transcribing:
            return False
        self.stop_speaking()
        self._cancel.clear()
        self._finish.clear()
        self.listening = True
        threading.Thread(target=self._listen, args=(end_silence,), name="stt-listen",
                         daemon=True).start()
        return True

    def _listen(self, end_silence: float) -> None:
        pcm = None
        self._emit("on_listening_start")
        try:
            with MicStream(self.mic_backend, self.microphone) as mic:
                pcm = record_utterance(mic.frames(), cancel=self._cancel, finish=self._finish,
                                       on_level=lambda lv: self._emit("on_level", lv),
                                       end_silence=end_silence)
        except NoSpeechError as e:
            self._emit("on_error", str(e))
        except Exception as e:
            logger.error(f"Microphone error: {e}")
            self._emit("on_error", f"Microphone error: {e}")
        finally:
            self.listening = False
            self._emit("on_level", 0.0)
            self._emit("on_listening_stop")

        if not pcm or self._cancel.is_set():
            return
        self.transcribing = True
        self._emit("on_transcribing")
        try:
            text = self.stt.transcribe_pcm(pcm).strip()
            if text:
                logger.info(f"Recognized: {text}")
                self._emit("on_speech_recognized", text)
            else:
                self._emit("on_error", "Could not understand audio")
        except Exception as e:
            logger.error(f"Speech recognition error: {e}")
            self._emit("on_error", f"Speech recognition error: {e}")
        finally:
            self.transcribing = False

    def finish_listening(self) -> None:
        """Stop recording now and transcribe what was said so far."""
        self._finish.set()

    def cancel_listening(self) -> None:
        """Stop recording and throw the audio away."""
        self._cancel.set()

    stop_listening = cancel_listening  # backwards compatible name

    # ------------------------------------------------------------------ #
    # Speaking
    # ------------------------------------------------------------------ #
    def speak(self, text: str) -> bool:
        """Speak a complete text (interrupting anything currently being said)."""
        if not self.begin_speech():
            return False
        self.feed_speech(text)
        self.end_speech()
        return True

    def begin_speech(self) -> bool:
        """Start a new spoken reply; follow with feed_speech(...) chunks and end_speech()."""
        if not self.can_speak:
            return False
        self.stop_speaking()
        self._stream_gen = self._gen
        self._stream_buffer = SentenceBuffer()
        return True

    def feed_speech(self, chunk: str) -> None:
        """Add streamed text; complete sentences start speaking right away (thread-safe)."""
        buf, gen = self._stream_buffer, self._stream_gen
        if buf is None or gen != self._gen:
            return  # speech was stopped meanwhile
        for sentence in buf.feed(chunk):
            self._text_q.put((gen, sentence))

    def end_speech(self) -> None:
        buf, gen = self._stream_buffer, self._stream_gen
        if buf is None or gen != self._gen:
            return
        for sentence in buf.flush():
            self._text_q.put((gen, sentence))
        self._stream_buffer = None
        self._text_q.put((gen, _END))

    def stop_speaking(self) -> None:
        """Silence immediately and drop everything queued."""
        self._gen += 1
        self._stream_buffer = None
        for q in (self._text_q, self._audio_q):
            try:
                while True:
                    item = q.get_nowait()
                    if q is self._audio_q and isinstance(item[1], str):
                        self._remove(item[1])
            except queue.Empty:
                pass

    def synthesize_to_file(self, text: str, path: Optional[str] = None) -> Optional[str]:
        """Render text to a WAV file (used by the web UI). Returns the path, or None."""
        if self.tts is None:
            return None
        text = clean_for_speech(text)
        if not text:
            return None
        if path is None:
            fd, path = tempfile.mkstemp(suffix=".wav", dir=self._tmpdir)
            os.close(fd)
        self._ensure_piper_voice()
        self.tts.synth(text, path, rate=self.rate, volume=self.volume)
        return path

    def _ensure_piper_voice(self) -> None:
        if self.tts is self.piper and not self.piper.is_installed():
            logger.info(f"Downloading Piper voice {self.piper.voice_name} (one time)...")
            self.piper.download()

    @staticmethod
    def _remove(path: str) -> None:
        try:
            os.unlink(path)
        except OSError:
            pass

    def _synth_worker(self) -> None:
        while True:
            gen, item = self._text_q.get()
            if gen != self._gen:
                continue
            if item is _END:
                self._audio_q.put((gen, _END))
                continue
            fd, path = tempfile.mkstemp(suffix=".wav", dir=self._tmpdir)
            os.close(fd)
            self._synthesizing = True
            try:
                self._ensure_piper_voice()
                self.tts.synth(item, path, rate=self.rate, volume=self.volume)
                self._audio_q.put((gen, path))
            except Exception as e:
                self._remove(path)
                logger.error(f"Speech synthesis error: {e}")
                if gen == self._gen:
                    self.stop_speaking()
                    self._emit("on_error", f"Speech synthesis error: {e}")
                    self._audio_q.put((self._gen, _END))
            finally:
                self._synthesizing = False

    def _play_worker(self) -> None:
        while True:
            gen, item = self._audio_q.get()
            if gen == self._gen and item is not _END:
                if not self.speaking:
                    self.speaking = True
                    self._emit("on_speaking_start")
                try:
                    play_wav(item, self.player, lambda g=gen: g != self._gen)
                except Exception as e:
                    logger.error(f"Audio playback error: {e}")
                    self._emit("on_error", f"Audio playback error: {e}")
                    self.stop_speaking()
            if isinstance(item, str):
                self._remove(item)
            finished = item is _END or gen != self._gen
            if self.speaking and finished and self._audio_q.empty():
                self.speaking = False
                self._emit("on_speaking_stop")
            elif item is _END and gen == self._gen and not self.speaking:
                self._emit("on_speaking_stop")  # nothing was spoken, still signal the end

    # ------------------------------------------------------------------ #
    # Devices / voices
    # ------------------------------------------------------------------ #
    def get_microphones(self) -> List[Tuple[str, str]]:
        return list_microphones(self.mic_backend)

    def get_voices(self) -> List[Tuple[str, str]]:
        return self.system_tts.voices() if self.system_tts.available() else []

    def set_speech_rate(self, rate: float) -> None:
        self.rate = max(0.5, min(2.0, float(rate)))

    def set_volume(self, volume: float) -> None:
        self.volume = max(0.0, min(1.0, float(volume)))
