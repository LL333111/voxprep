"""voxprep: turn any audio/video into model-ready input for any AI, then stitch results back.

import voxprep as vp

vp.inspect("meeting.mp4")                           # what is it, which models take it
result = vp.prepare("meeting.mp4", target="openai")  # compress, split at pauses if needed
texts = [my_model(c.to_bytes()) for c in result.chunks]
vp.stitch(result, texts).refine().to_srt("meeting.srt")

vp.transcribe("meeting.mp4", via="groq")            # all of the above in one call
vp.extract_reference("podcast.mp4", "cosyvoice")[0].save("ref.wav")
"""

from . import presets, vad
from .chunker import Chunk, PreparedResult, prepare
from .diagnose import Report, inspect
from .io import Audio, load, probe
from .reference import Candidate, extract_reference
from .stitch import stitch, transcribe
from .transcript import Segment, Transcript

__version__ = "0.1.1"

__all__ = [
    "Audio",
    "Candidate",
    "Chunk",
    "PreparedResult",
    "Report",
    "Segment",
    "Transcript",
    "__version__",
    "extract_reference",
    "inspect",
    "load",
    "prepare",
    "presets",
    "probe",
    "stitch",
    "transcribe",
    "vad",
]
