import json
from pathlib import Path

from voxprep import agents, cli

ROOT = Path(__file__).resolve().parents[1]


def test_install_skill_copies_skill_md(tmp_path):
    path, status = agents.install_skill(tmp_path)
    assert status == "installed" and path == tmp_path / "voxprep" / "SKILL.md"
    assert path.read_text("utf-8").startswith("---\nname: voxprep\n")
    assert agents.install_skill(tmp_path)[1] == "unchanged"
    path.write_text("old version", "utf-8")
    assert agents.install_skill(tmp_path)[1] == "updated"
    assert path.read_text("utf-8") == agents.skill_source().read_text("utf-8")


def test_install_skill_goes_to_claude_config_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "cfg"))
    assert agents.claude_skills_dir() == tmp_path / "cfg" / "skills"
    assert agents.claude_skills_dir(tmp_path) == tmp_path / ".claude" / "skills"


def test_cli_install_skill(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["install-skill", "--project", "--json"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["status"] == "installed"
    assert (tmp_path / ".claude" / "skills" / "voxprep" / "SKILL.md").is_file()
    assert cli.main(["install-skill", "--print"]) == 0
    assert capsys.readouterr().out == agents.SNIPPET


def test_docs_show_the_same_snippet():
    assert agents.SNIPPET in (ROOT / "docs" / "agents.md").read_text("utf-8")
