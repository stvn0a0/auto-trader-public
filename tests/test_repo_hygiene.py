import ast
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_no_source_or_test_file_is_git_ignored():
    """An unanchored ignore rule once hid the whole data package (src/autotrader/data/) from git,
    so a fresh clone could not run. Every source, test and script file must be committable."""
    files = [str(p.relative_to(ROOT)) for d in ("src", "tests", "scripts") for p in (ROOT / d).rglob("*")
             if p.is_file() and not any(x == "__pycache__" or x.endswith(".egg-info") for x in p.parts)]
    try:
        out = subprocess.run(["git", "check-ignore", "--no-index", *files], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    except FileNotFoundError:
        pytest.skip("git is not installed")
    if out.returncode == 128:
        pytest.skip("not a git checkout")
    assert out.stdout.strip() == "", f"git ignores these files:\n{out.stdout}"


def _text_calls_without_encoding(path: Path) -> list[str]:
    out = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not isinstance(node, ast.Call) or any(k.arg == "encoding" for k in node.keywords):
            continue
        name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
        if ast.unparse(node.func) == "os.open":  # returns a file number; it has no encoding
            continue
        mode = next((a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)
                     and set(a.value) <= set("rwabxt+")), "r")
        if name in ("read_text", "write_text") or (name == "open" and "b" not in mode):
            out.append(f"{path.relative_to(ROOT)}:{node.lineno} {name}")
    return out


def test_text_files_always_name_their_encoding():
    """Windows' default encoding can't store the minus sign on the scoreboard, and the PC runs the jobs."""
    found = [hit for d in ("src", "tests") for p in sorted((ROOT / d).rglob("*.py")) for hit in _text_calls_without_encoding(p)]
    assert found == []


def test_cli_output_survives_a_windows_log_file():
    """The PC jobs redirect output to a log, where Windows would use its own encoding."""
    env = {**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONPATH": str(ROOT / "src")}
    code = "import sys; from autotrader import cli; cli.COMMANDS[('t', 't')] = lambda a: print('\u2212 \u2713') or 0; sys.exit(cli.main(['t', 't']))"
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True)
    assert out.returncode == 0, out.stderr.decode("utf-8", "replace")
    assert out.stdout.decode("utf-8").strip() == "\u2212 \u2713"


def test_generated_packaging_files_are_not_tracked():
    """pip rewrites them on every install, which left the PC's copy looking edited."""
    out = subprocess.run(["git", "ls-files", "*.egg-info/*"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    if out.returncode:
        pytest.skip("not a git checkout")
    assert out.stdout == ""


def test_the_run_on_github_can_only_read_and_uses_the_locked_packages():
    """No secrets, no rights to write, borrowed steps only from GitHub itself, and exactly the versions we tested."""
    text = (ROOT / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")
    borrowed = re.findall(r"uses: *(.+)", text)
    assert borrowed and all(re.fullmatch(r"actions/[a-z-]+@v\d+", step) for step in borrowed)
    assert "\npermissions:\n  contents: read\n" in text and text.count("permissions:") == 1
    assert "secrets" not in text and "timeout-minutes: 15" in text
    assert re.findall(r"run: (.+)", text) == ["python -m pip install --no-deps -r requirements.lock",
                                              "python -m pip install --no-deps -e .", "python -m pytest"]


def test_asking_for_the_version_leaves_the_repository_alone(tmp_path, monkeypatch):
    """`git describe --dirty` likes to tidy up git's index on the way. Stopped halfway, it leaves a lock behind that
    blocks the next commit."""
    from autotrader.research import explog

    def git(*words):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *words], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    note = tmp_path / "note.txt"
    note.write_text("a", encoding="utf-8")
    git("add", ".")
    git("commit", "-q", "-m", "first")
    os.utime(note, (1, 1))   # the same content with another time: something to tidy up
    before = (tmp_path / ".git" / "index").read_bytes()
    monkeypatch.setattr(explog, "REPO_ROOT", tmp_path)
    version = explog.code_version()
    assert version != "uncommitted" and not version.endswith("-dirty")
    assert (tmp_path / ".git" / "index").read_bytes() == before
    note.write_text("b", encoding="utf-8")
    assert explog.code_version() == f"{version}-dirty"
