"""Tell coding agents about voxprep: install the Claude Code skill, or print a rules snippet.

``voxprep install-skill`` copies ``SKILL.md`` to ``~/.claude/skills/voxprep/`` (or a project's
``.claude/skills/``). Agents that read ``AGENTS.md`` or a rules file get :data:`SNIPPET`.
"""

from __future__ import annotations

import os
from pathlib import Path

SKILL_NAME = "voxprep"

SNIPPET = """\
## Audio and video

You can't listen to audio. For recordings, use voxprep (`pip install voxprep`):

- Transcript: `voxprep transcribe FILE -f md -o FILE.md --json`. Lines start with [HH:MM:SS].
  It uses Groq or OpenAI if their key is set, else a built-in local English model (no key);
  add `--language zh` (or yue, ja, ko) for those languages.
  Tell me any `hint` in the output. Check with me before long files.
- Subtitles: `voxprep subtitle FILE -o FILE.srt --json`
- File too big for a model:
  `voxprep prepare FILE --for openai|groq|gemini|sensevoice -o DIR --json`,
  or `--for custom --max-mb N --max-sec N`. Save each chunk's answer as DIR/chunk_000.txt etc.,
  then `voxprep stitch DIR -o out.srt --json`.
- Voice-clone reference: `voxprep ref-clip FILE --for f5|cosyvoice|qwen3-tts -o ref.wav --json`
"""


def skill_source() -> Path:
    """``SKILL.md`` shipped in the wheel, or the repository copy when running from source."""
    here = Path(__file__).resolve().parent
    for p in (here / "_skill" / "SKILL.md", here.parents[1] / "skills" / SKILL_NAME / "SKILL.md"):
        if p.is_file():
            return p
    raise FileNotFoundError("SKILL.md is missing from this voxprep install")


def claude_skills_dir(project: str | Path | None = None) -> Path:
    """Where Claude Code looks for skills: ``<project>/.claude/skills`` or the user's own."""
    if project is not None:
        return Path(project) / ".claude" / "skills"
    config = os.environ.get("CLAUDE_CONFIG_DIR")
    return (Path(config) if config else Path.home() / ".claude") / "skills"


def install_skill(skills_dir: str | Path | None = None) -> tuple[Path, str]:
    """Copy the skill into ``skills_dir`` (default: the user's Claude Code skills).

    Returns the installed file and what happened: ``installed``, ``updated`` or ``unchanged``.
    """
    text = skill_source().read_text(encoding="utf-8")
    target = Path(skills_dir or claude_skills_dir()) / SKILL_NAME / "SKILL.md"
    if target.is_file():
        if target.read_text(encoding="utf-8") == text:
            return target, "unchanged"
        status = "updated"
    else:
        status = "installed"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8", newline="\n")
    return target, status
