from pathlib import Path

import av
import numpy as np
import pytest

from voxprep.io import Audio, load

DATA = Path(__file__).parent / "data"
SR = 16000


@pytest.fixture(scope="session")
def speech() -> Audio:
    """~6.7 s of English speech (Windows SAPI voice), 16 kHz mono."""
    return load(DATA / "speech_en.wav", SR)


def noise(seconds: float, level: float = 0.003, seed: int = 0) -> np.ndarray:
    return (np.random.default_rng(seed).standard_normal(int(SR * seconds)) * level).astype(
        np.float32
    )


@pytest.fixture(scope="session")
def conversation(speech) -> tuple[Audio, list[tuple[float, float]]]:
    """2 s pause, speech, 3 s pause, speech, 1 s pause. Returns audio and true speech ranges."""
    gap1, gap2, gap3 = noise(2, seed=1), noise(3, seed=2), noise(1, seed=3)
    x = np.concatenate([gap1, speech.samples, gap2, speech.samples, gap3])
    d = speech.duration
    truth = [(2.0, 2.0 + d), (5.0 + d, 5.0 + 2 * d)]
    return Audio(x, SR), truth


def write_mp4(path: Path, samples: np.ndarray, sr: int = 44100) -> Path:
    """Write a stereo AAC + tiny video mp4, like a screen recording."""
    with av.open(str(path), "w") as out:
        vs = out.add_stream("mpeg4", rate=1)
        vs.width = vs.height = 32
        vs.pix_fmt = "yuv420p"
        aus = out.add_stream("aac", rate=sr, layout="stereo")
        for t in range(int(len(samples) / sr) + 1):
            frame = av.VideoFrame.from_ndarray(np.zeros((32, 32, 3), np.uint8), format="rgb24")
            frame.pts = t
            for p in vs.encode(frame):
                out.mux(p)
        stereo = np.vstack([samples, samples]).astype(np.float32)
        res = av.AudioResampler(format=aus.codec_context.format.name, layout="stereo", rate=sr)
        for i in range(0, stereo.shape[1], 1024):
            block = np.ascontiguousarray(stereo[:, i : i + 1024].T.reshape(1, -1))
            fr = av.AudioFrame.from_ndarray(block, format="flt", layout="stereo")
            fr.sample_rate = sr
            fr.pts = i
            for r in res.resample(fr):
                for p in aus.encode(r):
                    out.mux(p)
        for p in vs.encode(None):
            out.mux(p)
        for p in aus.encode(None):
            out.mux(p)
    return path
