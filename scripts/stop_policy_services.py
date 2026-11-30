"""Stop only the policy viewers whose PID and command match this workspace."""
import os
from pathlib import Path
import signal
import time

root = Path(__file__).resolve().parents[1]
for name, expected in (("live", "dextoolbench/eval_interactive_isaacsim.py"), ("replay", "scripts/replay_policy.py")):
    pid_file = root / "artifacts/services" / f"{name}.pid"
    if not pid_file.exists():
        continue
    pid = int(pid_file.read_text().strip())
    proc = Path(f"/proc/{pid}")
    try:
        command = (proc / "cmdline").read_bytes().replace(b"\x00", b" ").decode()
        cwd = (proc / "cwd").resolve()
    except FileNotFoundError:
        pid_file.unlink(missing_ok=True)
        continue
    if expected not in command or not cwd.is_relative_to(root):
        raise RuntimeError(f"PID {pid} does not match this workspace's {name} viewer; leaving it alone")
    os.kill(pid, signal.SIGINT)
    for _ in range(150):
        try:
            state = (proc / "stat").read_text().split(") ", 1)[1].split()[0]
        except FileNotFoundError:
            break
        if state == "Z":
            break
        time.sleep(0.1)
    else:
        raise RuntimeError(f"{name} viewer did not exit; inspect PID {pid}")
    pid_file.unlink(missing_ok=True)
    print(f"Stopped {name} viewer (PID {pid}).")
