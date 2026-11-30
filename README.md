# Tool Dexterous Grasping Comparison

A study comparing published, off-the-shelf dexterous grasp-synthesis methods on
hand tools, evaluated in simulation on a common robot configuration: a **UR5e arm
with the right PSYONIC Ability Hand (large)**, simulated with **NVIDIA Isaac Lab,
Isaac Sim, and Newton**.

## What this project does

Each method generates a grasp for a tool in free space (no approach or pickup),
then the grasp is put through an 18-condition load test (gravity directions,
pulls, and twists) to measure stability. Grasps are also judged on whether they
are usable for the tool's actual function.

**Tools evaluated:** hammer, screwdriver, drill, clamp, tape measure.

**Methods compared:** GraspIt!, DexGraspNet, GenDexGrasp, DexFuncGrasp, and
DexGrasp-Zero (an active closed-loop wrist policy, grouped separately from the
single-shot grasp generators).

Each method is run both in its original published robot/hand configuration and,
where possible, retargeted to the shared UR5e + Ability Hand setup, so results
reflect the methods rather than differences in experimental setup.

## Repository layout

- `scripts/` — Python code: task definitions, method adapters, benchmark runners,
  evaluation, plotting, and tests.
- `configs/` — experiment protocols and dependency/requirement specifications.
- `*.sh` — launcher and runner scripts for training, evaluation, and replay.
- `*.txt` — experiment documentation and result ledgers (scope, protocols,
  per-method findings). Start with `COMPARISON_V3.txt` for the current scope.
- `*.patch` — local patches applied to third-party method repositories.

## Not included

Large third-party method repositories (`vendor/`), Python virtual environments
(`.venv-*`), and generated training artifacts, checkpoints, and videos
(`artifacts/`) are intentionally excluded. See `.gitignore`.
