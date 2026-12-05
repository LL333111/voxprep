import numpy as np
import pytest

from conftest import SR, write_mp4
from voxprep import io


@pytest.mark.parametrize("fmt", ["wav", "flac", "mp3", "opus"])
def test_encode_roundtrip_keeps_duration(speech, fmt):
    data = speech.to_bytes(fmt)
    back = io.load(data, SR)
    assert abs(back.duration - speech.duration) < 0.06
    assert back.sample_rate == SR
    assert back.samples.dtype == np.float32


def test_lossless_roundtrip_is_close(speech):
    back = io.load(speech.to_bytes("flac"), SR)
    n = min(len(back.samples), len(speech.samples))
    assert np.max(np.abs(back.samples[:n] - speech.samples[:n])) < 1e-3


@pytest.mark.parametrize("fmt,bitrate", [("mp3", 32_000), ("opus", 24_000)])
def test_bitrate_controls_size(speech, fmt, bitrate):
    small = len(speech.to_bytes(fmt, bitrate))
    big = len(speech.to_bytes(fmt, bitrate * 2))
    assert small < big
    # estimate_size is used for planning and must not underestimate
    assert io.estimate_size(speech.duration, fmt, SR, bitrate) >= small


def test_save_infers_format(tmp_path, speech):
    for ext, codec in [(".wav", "pcm_s16le"), (".flac", "flac"), (".mp3", "mp3"), (".ogg", "opus")]:
        p = speech.save(tmp_path / f"a{ext}")
        assert io.probe(p).codec.startswith(codec[:3])


def test_mp4_with_video_decodes_to_mono_16k(tmp_path, speech):
    hi = speech.resample(44100).samples
    path = write_mp4(tmp_path / "rec.mp4", hi)
    info = io.probe(path)
    assert info.has_video and info.channels == 2 and info.sample_rate == 44100
    audio = io.load(path, SR)
    assert audio.sample_rate == SR
    assert audio.samples.ndim == 1
    assert abs(audio.duration - speech.duration) < 0.1


def test_slice_and_resample(speech):
    part = speech.slice(1.0, 2.5)
    assert abs(part.duration - 1.5) < 1e-3
    up = part.resample(24000)
    assert abs(up.duration - 1.5) < 0.01


def test_missing_file():
    with pytest.raises(FileNotFoundError):
        io.load("does/not/exist.wav")


def test_unknown_format(speech):
    with pytest.raises(ValueError):
        speech.to_bytes("wma")


def test_cover_art_is_not_video(tmp_path, speech):
    """An mp3 with embedded cover art has a 'video' stream flagged as an attached picture."""
    import av

    path = tmp_path / "with_cover.mp3"
    with av.open(str(path), "w") as out:
        a = out.add_stream("libmp3lame", rate=16000)
        v = out.add_stream("png", rate=1)
        v.width = v.height = 8
        v.pix_fmt = "rgb24"
        v.disposition = av.stream.Disposition.attached_pic
        frame = av.VideoFrame(8, 8, "rgb24")
        for packet in v.encode(frame):
            out.mux(packet)
        for packet in v.encode():
            out.mux(packet)
        af = av.AudioFrame.from_ndarray((speech.samples[None, :16000]), format="flt", layout="mono")
        af.sample_rate = 16000
        for packet in a.encode(af):
            out.mux(packet)
        for packet in a.encode():
            out.mux(packet)
    with av.open(str(path)) as c:
        assert any(s.type == "video" for s in c.streams)
    assert io.probe(path).has_video is False


def test_unreadable_files_say_what_is_wrong(tmp_path):
    import pytest

    from voxprep import io

    with pytest.raises(FileNotFoundError, match="no such file: .*nope.mp4"):
        io.load(tmp_path / "nope.mp4")
    fake = tmp_path / "fake.mp3"
    fake.write_text("not audio")
    with pytest.raises(ValueError, match="can't read .*fake.mp3 as audio or video"):
        io.load(fake)
