"""The scheduled job script, really run by PowerShell, with a stand-in for the program.

The Mac has no PowerShell, so there these are skipped and test_jobs.py only reads the script. GitHub runs them with
PowerShell 7, and the PC with its own Windows PowerShell before a release goes live: the last look at the script before
it works unattended."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from autotrader import cli

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "windows" / "run_job.ps1"
POWERSHELL = (shutil.which("powershell") if os.name == "nt" else None) or shutil.which("pwsh")
pytestmark = pytest.mark.skipif(POWERSHELL is None, reason="no PowerShell on this computer")

# The program is Python itself: `python live plan` runs the file "live" in the current folder, which is the release.
# That file writes down what it is asked, talks on both channels, and ends with the next exit code from answers.json.
STAND_IN = '''
import json, os, sys
from pathlib import Path

here, words = Path(__file__).parent, sys.argv
with open(here / "calls.txt", "a", encoding="utf-8") as f:
    f.write(json.dumps([words, os.environ.get("AUTOTRADER_SITE")]) + "\\n")
name = " ".join(words[:2])
print(name, "at work")
print("harmless-warning", file=sys.stderr)
calls = [json.loads(line)[0] for line in (here / "calls.txt").read_text(encoding="utf-8").splitlines()]
codes = json.loads((here / "answers.json").read_text(encoding="utf-8")).get(name, [0])
sys.exit(codes[min(sum(c[:2] == words[:2] for c in calls), len(codes)) - 1])
'''

TRY, LAST_TRY = ["data update", "live plan --will-retry"], ["data update", "live plan"]
AFTER = ["scoreboard build", "live backup"]


class Job:
    """One run of the script: its exit code, the log, and every command it gave (an alarm as 'alarm to <monitor>')."""

    def __init__(self, folder, name, answers=None, program=True, **options):
        root, self.logs, self.site = folder / "release", folder / "logs", folder / "site"
        root.mkdir()
        (root / "RELEASE.txt").write_text("v0-test\n", encoding="utf-8")
        (root / "answers.json").write_text(json.dumps(answers or {}), encoding="utf-8")
        for group in ("data", "live", "news", "scoreboard"):
            (root / group).write_text(STAND_IN, encoding="utf-8")
        options = {"Job": name, "Root": root, "LogDir": self.logs, "SiteDir": self.site, "WaitSeconds": 0, **options}
        if program:
            options["Exe"] = sys.executable
            start = ["-File", str(SCRIPT), *(str(x) for k, v in options.items() for x in (f"-{k}", v))]
        else:  # the script looks below Root, where there is no program, just after some other one ended well
            words = " ".join(f"-{k} '{v}'" for k, v in options.items())
            start = ["-Command", f"$global:LASTEXITCODE = 0; & '{SCRIPT}' {words}; exit $LASTEXITCODE"]
        # Without the module folders of the window the tests run in: those of PowerShell 7 confuse Windows PowerShell.
        clean = {k: v for k, v in os.environ.items() if k.upper() != "PSMODULEPATH"}
        out = subprocess.run([POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", *start],
                             env=clean, stdin=subprocess.DEVNULL, capture_output=True, timeout=300,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        print(out.stdout.decode("utf-8", "replace"), out.stderr.decode("utf-8", "replace"))  # seen if a test fails
        self.code = out.returncode
        (log,) = self.logs.glob(f"{name}-*.log")  # one file per run
        raw = log.read_bytes()
        self.log = raw.decode("utf-16" if raw.startswith(b"\xff\xfe") else "utf-8")  # 5.1 writes UTF-16, 7 writes UTF-8
        print(self.log)
        calls = root / "calls.txt"
        lines = calls.read_text(encoding="utf-8").splitlines() if calls.exists() else []
        self.sites = {json.loads(line)[1] for line in lines}
        self.calls = [self._in_words(json.loads(line)[0]) for line in lines]

    def _in_words(self, words):
        args = cli.build_parser().parse_args(words)
        assert (args.group, args.command) in cli.COMMANDS, f"the real program does not know {words}"
        if args.command != "alert":
            return " ".join(words)
        what, where = args.reason.split("; ")
        assert where == f"see the newest log in {self.logs}"
        return f"alarm to {args.job}: {what}"


def test_a_normal_evening(tmp_path):
    job = Job(tmp_path, "evening")
    assert job.calls == [*TRY, "news log", *AFTER] and job.code == 0


def test_the_log_holds_everything_and_the_page_stays_outside_the_release(tmp_path):
    job = Job(tmp_path, "evening")
    assert job.log.startswith("code version: v0-test")
    assert [s for s in ("data update", "live plan", "news log", *AFTER) if f"{s} at work" not in job.log] == []
    assert "harmless-warning" in job.log
    assert job.sites == {str(job.site)}


def test_a_download_that_fails_once_is_tried_again(tmp_path):
    job = Job(tmp_path, "evening", {"data update": [1, 0]})
    assert job.calls == ["data update", *TRY, "news log", *AFTER] and job.code == 0


def test_a_plan_refused_on_every_try_raises_no_second_alarm(tmp_path):
    job = Job(tmp_path, "evening", {"live plan": [3]})
    assert job.calls == [*TRY, *TRY, *LAST_TRY, "news log", *AFTER] and job.code == 3


def test_a_plan_that_crashes_on_every_try_raises_an_alarm(tmp_path):
    job = Job(tmp_path, "evening", {"live plan": [1]})
    assert job.calls == [*TRY, *TRY, *LAST_TRY, "alarm to evening: live plan failed", "news log", *AFTER]
    assert job.code == 1


def test_quiet_refusals_do_not_hide_a_failed_last_download(tmp_path):
    """The first two refusals told nobody, so somebody has to."""
    job = Job(tmp_path, "evening", {"data update": [0, 0, 1], "live plan": [3]})
    assert job.calls == [*TRY, *TRY, "data update", "alarm to evening: data update failed", "news log", *AFTER]
    assert job.code == 1


def test_a_later_step_that_fails_does_not_stop_the_next(tmp_path):
    job = Job(tmp_path, "evening", {"news log": [5], "live backup": [1]})
    assert job.calls == [*TRY, "news log", *AFTER, "alarm to evening: news log, live backup failed"] and job.code == 5
    assert "news log, live backup failed" in job.log


def test_a_normal_morning(tmp_path):
    job = Job(tmp_path, "morning")
    assert job.calls == ["live plan-ready", "live send --send", *AFTER] and job.code == 0


def test_the_morning_makes_up_for_a_missing_plan(tmp_path):
    job = Job(tmp_path, "morning", {"live plan-ready": [1]})
    assert job.calls == ["live plan-ready", *TRY, "live send --send", *AFTER] and job.code == 0


def test_a_plan_that_cannot_be_made_up_is_the_evening_monitors_business(tmp_path):
    """The send runs all the same: it refuses without a plan, and tells the morning monitor so."""
    job = Job(tmp_path, "morning", {"live plan-ready": [1], "data update": [1], "live send": [3]})
    assert job.calls == ["live plan-ready", *["data update"] * 3, "alarm to evening: data update failed",
                         "live send --send", *AFTER] and job.code == 1


def test_a_send_that_crashes_is_run_once_more(tmp_path):
    job = Job(tmp_path, "morning", {"live send": [1, 0]})
    assert job.calls == ["live plan-ready", "live send --send", "live send --send", *AFTER] and job.code == 0


def test_a_send_that_crashes_twice_raises_an_alarm(tmp_path):
    job = Job(tmp_path, "morning", {"live send": [1], "scoreboard build": [4]})
    assert job.calls == ["live plan-ready", "live send --send", "live send --send",
                         "alarm to morning: live send --send failed",
                         *AFTER, "alarm to morning: scoreboard build failed"] and job.code == 1


def test_a_refused_send_is_final(tmp_path):
    job = Job(tmp_path, "morning", {"live send": [3]})
    assert job.calls == ["live plan-ready", "live send --send", *AFTER] and job.code == 3


@pytest.mark.parametrize("name, answers, calls, code", [
    ("evening", {"live plan": [3]}, [*LAST_TRY, "news log", *AFTER], 3),
    ("morning", {"live send": [1]},
     ["live plan-ready", "live send --send", "alarm to morning: live send --send failed", *AFTER], 1),
])
def test_nothing_is_tried_again_when_the_hour_would_not_hold_it(tmp_path, name, answers, calls, code):
    """Windows ends the job at its time limit, in the middle of whatever it is doing."""
    job = Job(tmp_path, name, answers, LimitMinutes=0)
    assert job.calls == calls and job.code == code


def test_a_program_that_is_not_there_counts_as_a_failure(tmp_path):
    """It gives no exit code at all, and the one that the last program left behind must not pass for its own."""
    job = Job(tmp_path, "morning", program=False)
    assert job.calls == [] and job.code == 1
    assert "autotrader.exe" in job.log  # says what is missing
