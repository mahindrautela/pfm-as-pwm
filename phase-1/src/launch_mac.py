"""Run the resumable Phase I queue in a detached macOS session."""
import os
from pathlib import Path
import subprocess
import sys

HOME = Path(__file__).resolve().parents[1]


def main():
    if sys.platform != "darwin":
        raise SystemExit("Use python src/sweep.py on other systems")
    directory = HOME / "runs/phase1"
    directory.mkdir(parents=True, exist_ok=True)
    command = ["/usr/bin/caffeinate", "-i", sys.executable, "-u", "src/sweep.py",
               "--device", "mps", "--resume", "--offline", "--publish"]
    env = dict(os.environ, MPLCONFIGDIR=str(HOME / ".mplconfig"), MPLBACKEND="Agg")
    with (directory/"stdout.log").open("ab") as out, (directory/"stderr.log").open("ab") as err:
        proc = subprocess.Popen(command, cwd=HOME, env=env, start_new_session=True,
                                stdin=subprocess.DEVNULL, stdout=out, stderr=err)
    try:
        code = proc.wait(timeout=4)
    except subprocess.TimeoutExpired:
        print(f"Phase I process {proc.pid}. Verify startup in {directory}.")
    else:
        raise SystemExit(f"Queue exited with code {code}. Inspect {directory}/stderr.log")


if __name__ == "__main__":
    main()
