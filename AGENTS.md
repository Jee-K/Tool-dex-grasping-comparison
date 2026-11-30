# CURRENT (2026-11-22): read COMPARISON_V3.txt first. Paper scope, D(R,O) dropped,
# DexFuncGrasp added, tape measure replaces scissors, validity checks before rerun.

# Active all-five work (2026-11-12)
Read GRASP_COMPARISON_V2.txt. Current live run: artifacts/grasp-comparison-v2.
Do not launch duplicate GPU suites; check status.json/processes first.
No tabletop pickup. Old completed audit and results remain immutable.

# Current scope (user clarification, 2026-11-10)
Focus on grasp synthesis, initialized retention and load robustness. Tabletop
approach/pickup is outside the current target; do not start pickup evaluations
unless requested again. Existing pickup results are historical diagnostics.
The benchmark runner now defaults to --protocols static; use a new output folder.
Prior completed summary: artifacts/grasp-focus-v1/RESULTS.txt.
The completed audit remains immutable under artifacts/experiment-audit-v1.

# Project continuity

Read `OFF_THE_SHELF_COMPARISONS.txt` before working on off-the-shelf grasp comparisons. It records the user's requested shared environment, completed DexGraspNet results, protocol distinctions, and current GenDexGrasp work. Preserve the raw baseline artifacts and update that ledger with new completed comparisons.

The robot is UR5e with the right-large PSYONIC Ability Hand. Grasp synthesis and airborne retention are distinct from actual tabletop pickup. Keep infeasible grasps and failed contact-map matches visible in evaluation denominators. The user prefers autonomous implementation and evaluation within the authorized task scope.

For the active five-method expansion, also read MULTI_METHOD_COMPARISON.txt.
It records the corrected +Y tactile-pad direction, current GraspIt generation,
D(R,O) non-tool data/training work, and native-policy transfer protocol.

For the subsequent robustness reevaluation, read ROBUSTNESS.txt. It preserves
the five-method baseline and tests72 retained grasps with18 independent loads
each. Current results/status live in artifacts/robustness-v1. Keep this distinct
from tabletop pickup, functional tool use, and native-policy testing.
