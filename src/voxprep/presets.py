"""Input specs of AI models: how big, how long, what format.

Every preset records where its numbers come from and when they were last checked.
Numbers marked ``verified=None`` come from search snippets and must be re-checked
against the vendor page before release.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

MB = 1_000_000


@dataclass(frozen=True)
class TranscribePreset:
    """Spec for a speech-to-text or audio-understanding model."""

    name: str
    description: str
    sample_rate: int = 16000
    fmt: str = "opus"  # wav / flac / mp3 / opus
    bitrate: int | None = None  # for mp3 / opus
    max_bytes: int | None = None  # per request, already including our safety margin
    max_seconds: float | None = None  # per request
    min_billed_seconds: float | None = None  # requests shorter than this are billed as this
    notes: str = ""
    source: str = ""
    verified: str | None = None  # ISO date the numbers were checked against `source`
    kind: str = field(default="transcribe", init=False)

    def with_limits(self, **changes) -> TranscribePreset:
        return replace(self, **{k: v for k, v in changes.items() if v is not None})


@dataclass(frozen=True)
class ClonePreset:
    """Spec for the reference clip of a voice-cloning TTS model."""

    name: str
    description: str
    sample_rate: int | None = None  # None keeps the source rate
    min_seconds: float = 5.0
    max_seconds: float = 15.0
    ideal_seconds: tuple[float, float] = (6.0, 10.0)
    trailing_silence: float = 0.0  # seconds of silence to append after the clip
    wants_ref_text: bool = True
    notes: str = ""
    source: str = ""
    verified: str | None = None
    kind: str = field(default="clone", init=False)


TRANSCRIBE: dict[str, TranscribePreset] = {
    p.name: p
    for p in [
        TranscribePreset(
            name="openai",
            description="OpenAI transcription API (gpt-transcribe, whisper-1, gpt-4o-*-transcribe)",
            fmt="opus",
            bitrate=24_000,  # 16 kHz speech; ~2 h fits in 24 MB
            max_bytes=24 * MB,  # official limit 25 MB per file
            notes="No official duration cap. whisper-1 and gpt-4o-*-transcribe shut down "
            "2027-02-26; gpt-transcribe is the recommended model.",
            source="https://developers.openai.com/api/docs/guides/speech-to-text",
            verified="2026-12-04",
        ),
        TranscribePreset(
            name="groq",
            description="Groq Whisper API (free tier; dev tier allows 100 MB via URL)",
            fmt="flac",
            max_bytes=24 * MB,  # free tier 25 MB
            min_billed_seconds=10.0,
            notes="Server downsamples to 16 kHz mono. Requests under 10 s are billed as 10 s, "
            "so chunks are kept at 10 s or longer.",
            source="https://console.groq.com/docs/speech-to-text",
            verified="2026-12-04",
        ),
        TranscribePreset(
            name="gemini",
            description="Gemini audio understanding, inline request",
            fmt="opus",
            bitrate=24_000,
            max_bytes=14 * MB,  # 20 MB inline request limit, minus base64 overhead
            # the API takes 9.5 h, but timestamps drift on long requests: a 20-minute Mandarin
            # talk sent whole lost track of most sentences; 5-minute pieces stayed within 0.5 s
            max_seconds=300.0,
            notes="Billed at 32 tokens per second of audio. Split into 5-minute pieces "
            "because Gemini's timestamps drift on longer audio (the API itself takes 9.5 h).",
            source="https://ai.google.dev/gemini-api/docs/audio",
            verified="2026-12-04",
        ),
        TranscribePreset(
            name="parakeet",
            description="NVIDIA Parakeet TDT 0.6B (voxprep's built-in English model)",
            fmt="wav",
            max_seconds=20.0,
            notes="sherpa-onnx found whole-clip decoding unstable past about 69 s and "
            "recommends 15-20 s pieces split at silences.",
            source="https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8",
            verified="2026-12-05",
        ),
        TranscribePreset(
            name="sensevoice",
            description="SenseVoice / FunASR encoder called directly (no built-in VAD)",
            fmt="wav",
            max_seconds=28.0,  # the model is trained on <=30 s inputs
            notes="FunASR AutoModel with vad_model='fsmn-vad' handles long audio itself; "
            "use this preset when calling the model without it.",
            source="https://github.com/FunAudioLLM/SenseVoice",
            verified="2026-12-04",
        ),
        TranscribePreset(
            name="qwen3-asr-flash",
            description="Alibaba Qwen3-ASR-Flash (DashScope short-audio endpoint)",
            fmt="mp3",
            bitrate=48_000,
            max_bytes=int(9.5 * MB),  # 10 MB
            max_seconds=290.0,  # 5 min
            source="https://www.alibabacloud.com/help/model-studio/qwen-speech-recognition",
            verified=None,
        ),
    ]
}

CLONE: dict[str, ClonePreset] = {
    p.name: p
    for p in [
        ClonePreset(
            name="f5",
            description="F5-TTS",
            sample_rate=24000,
            min_seconds=3.0,
            max_seconds=12.0,
            ideal_seconds=(6.0, 10.0),
            trailing_silence=1.0,
            wants_ref_text=True,
            notes="Clips over ~12 s are truncated. Reference text is optional (auto-transcribed).",
            source="https://github.com/SWivid/F5-TTS/tree/main/src/f5_tts/infer",
            verified="2026-12-04",
        ),
        ClonePreset(
            name="cosyvoice",
            description="CosyVoice 2 / 3",
            sample_rate=16000,
            min_seconds=3.0,
            max_seconds=30.0,
            ideal_seconds=(5.0, 10.0),
            wants_ref_text=True,
            source="https://github.com/FunAudioLLM/CosyVoice",
            verified="2026-12-04",
        ),
        ClonePreset(
            name="qwen3-tts",
            description="Qwen3-TTS voice clone",
            sample_rate=24000,
            min_seconds=3.0,
            max_seconds=15.0,
            ideal_seconds=(5.0, 10.0),
            wants_ref_text=True,
            notes="Standard mode needs ref_text; x_vector_only_mode works without it "
            "at lower quality.",
            source="https://github.com/QwenLM/Qwen3-TTS",
            verified="2026-12-04",
        ),
        ClonePreset(
            name="generic",
            description="Any voice-cloning model",
            sample_rate=None,
            min_seconds=5.0,
            max_seconds=15.0,
            ideal_seconds=(6.0, 10.0),
        ),
    ]
}


def get(name: str) -> TranscribePreset | ClonePreset:
    if name in TRANSCRIBE:
        return TRANSCRIBE[name]
    if name in CLONE:
        return CLONE[name]
    raise KeyError(f"unknown preset {name!r}; available: {', '.join(names())}")


def names() -> list[str]:
    return [*TRANSCRIBE, *CLONE]


def custom(
    max_mb: float | None = None,
    max_seconds: float | None = None,
    sample_rate: int = 16000,
    fmt: str = "opus",
    bitrate: int | None = None,
    min_billed_seconds: float | None = None,
) -> TranscribePreset:
    """A preset for any model, built from its limits."""
    return TranscribePreset(
        name="custom",
        description="User-defined limits",
        sample_rate=sample_rate,
        fmt=fmt,
        bitrate=bitrate,
        max_bytes=int(max_mb * MB) if max_mb else None,
        max_seconds=max_seconds,
        min_billed_seconds=min_billed_seconds,
    )
