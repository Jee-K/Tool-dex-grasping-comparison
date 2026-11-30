Robustness reevaluation COMPLETE2026-11-10
No new training or grasp generation. Tested72 previously retained grasp states
with18 independent loads each (1296 trials), preserving225 baseline files.
Original fixed PD targets/preload/limits, same objects/UR5e/right-large Ability.
                      Prior holds   Down-g control   All6gravity   All18loads
DexGraspNet                 8              8              2             0
GenDexGrasp corrected      17             17              0             0
GraspIt                    47             43              1             0
All6pull survivors:GraspIt1 only. All6twist survivors:1 per above method.
No hammer or drill grasp passed all6gravity directions. Orientation-stable
survivors were DexGraspNet screwdriver/clamp and GraspIt screwdriver.
DRO had no retained grasps; native policy had no successful pickups, so neither
had eligible grasps for this follow-up (robustness unmeasured, not tested0/0).
All-selected robust qualification remains0/160 per generator; actual tabletop
pickup stays0/160 for all5 methods. Physical/map-fit distinctions unchanged.
Six tool-gravity directions, six5N pulls, six0.1Nm twists. Fresh retained end
state per condition;2s settle+1s ramp+10s peak. <=1cm/15deg relative slip,
contact>=90%, table clearance and stable final second. Robot remains still;
gravity test changes TOOL loading direction, not physical UR5e wrist rotation.
Failures latch; loads removed afterward. Failure can mean bounded slip or
rotation rather than complete release. Some fail during ramp before full load.
Controls68/72 retained;4 GraspIt grasps failed the repeat/control test. Condition
clones also report settle failures explicitly. No full-screen survivor.
Audit passed:20 method/tool cases,13 actual calibrated physics batches,
1296 trials, finite replays, actual peak commands verified for passes, removal
of loads after failure checked; all225 preserved baseline hashes unchanged.
Results: artifacts/robustness-v1/RESULTS.txt,comparison.json,comparison.csv,
comparison.png,condition-survival.png,candidate-results.json,final-verification.json.
Protocol/limits/interpretation: ROBUSTNESS.txt. Source archive is separate from
artifacts/comparison-v1. This finite screen is not proof of arbitrary force
closure/tool-use readiness, and does not establish native authors' performance.
Manual replay:
  ./view-grasp-robustness.sh --method GraspIt --object hammer --condition gravity_pz
  http://127.0.0.1:8089
No viewer or training/evaluation remains running. Temporary headless viewer
was checked and stopped; no desktop browser opened.

HISTORICAL SINGLE-ORIENTATION COMPARISON FOLLOWS:

Completed five-method comparison2026-11-08
UR5e + right-large PSYONIC; hammer,screwdriver,drill,large clamp,scissors.
32 outputs/episodes per tool; all rejections count.
                     Initialized air holds    Actual table pickups
DexGraspNet                     8/160                  0/160
GenDexGrasp corrected v2        17/160                  0/160
D(R,O) Ability small-data pilot  0/160                  0/160
GraspIt!                       47/160                  0/160
DexGrasp-Zero native transfer   separate group         0/160
Air holds start already grasped; they are not acquisitions or loaded tool use.
GraspIt held47, including36 with palm contact>=80% of hold. Contact spread is
not proof of force closure/load resistance. Table clearance remains a major
pickup bottleneck (153/160 GraspIt candidates intersect the resting table).
GenDex physical holds are distinct from requested contact-map matches: strict
feasible matched holds0/160. Historical reversed-initialization v1 is excluded.
DRO:100 encoder-pretrain +200 main epochs,19 non-tool training grasps from6
objects,28 held-out grasps from3 objects. No tool labels;0skipped updates.
Best epoch189, held-out prior distance MAE.0180869m (baseline.680347m).
Constrained reconstructed tools fail mostly penetration (135/160); retained
training data are far below published dataset scale. Do not generalize the
pilot score to full DRO capability. All5 generations used the audited best.pt.
Native policy: frozen released Ability (seen-hand) actor, all160 initialized;
UR5e/coupling/PhysX transfer with documented control/initialization differences.
A defective measured-target IK diagnostic was preserved and excluded; final
commanded-joint IK passed live actuator checks before full native evaluation.
All45 method/tool/protocol cases audited;96 old baseline file hashes unchanged.
Suite and training/evaluation processes have completed; no viewer is running.
Results: artifacts/comparison-v1/RESULTS.txt,comparison.json,comparison.csv,
comparison.png,comparison.pdf,dro-training.png,protocol-audit.json,
adaptation-audit.json,contact-patterns.json and source-archive/manifest.json.
Guide: GRASP_COMPARISON.txt. Replay (manual):
  ./view-grasp-comparison.sh --method GraspIt --object hammer
  http://127.0.0.1:8088
All five methods and rejected trials can be selected. Viewer uses recorded
physics, not animation from optimized poses. Cameras do not affect the methods.

HISTORICAL EXPERIMENT RECORDS FOLLOW (old GenDex v1 excluded from final comparison):

Completed off-the-shelf comparisons (2026-11-08)
Persistent record: OFF_THE_SHELF_COMPARISONS.txt.
Same UR5e + right-large PSYONIC and five tools. DexGraspNet retained8/160
initialized airborne grasps; GenDexGrasp retained2/160. Both had0/160 actual
table pickups. GenDex used frozen released weights plus constrained hand fitting;
no neural training. Failed map matches and motion-planning cases are reported.
  cat artifacts/gendexgrasp/benchmark-v1/RESULTS.txt
  ./view-gendexgrasp.sh
Viewer opens only when manually started: http://127.0.0.1:8087.
See GENDEXGRASP.txt for exact adaptation, budgets, constraints and limitations.

DexGraspNet tool benchmark (2026-11-08)
Completed baseline: official grasp-synthesis objective/annealing with a differentiable
PSYONIC adapter, then UR5e/PhysX validation on hammer, screwdriver, drill, clamp
and scissors. No new neural policy is trained. See DEXGRASPNET.txt.
  cat artifacts/dexgraspnet/benchmark-v1/status.json
  cat artifacts/dexgraspnet/benchmark-v1/summary.json
  cat artifacts/dexgraspnet/benchmark-v1/RESULTS.txt
  ./view-dexgraspnet.sh

Completed hammer grasp adjustment training (2026-11-07)
Previous run: pickup -> 30s free adjustment -> 10s load test -> upright.
Training continued from the completed pilot in128 parallel environments, with
1000-update chunks and evaluation gates before increasing difficulty. See
GRIP_ADJUSTMENT.txt for commands, scope and limitations.
  cat artifacts/grip-adjustment/extensive-v1/status.json
  tail -f artifacts/grip-adjustment/extensive-v1/angle-00/chunk-00/attempt-1.log

Completed grip retention curriculum (2026-11-06)
Previous run: pickup -> 10s hold -> progressively larger upright rotations.
It passed through75deg and stopped after six full-upright batches missed the gate.
Preserving pickup commands passed 35/41 holds versus 0/41 for the old handoff.
Training and evaluation use real tabletop pickups. See GRIP_RETENTION.txt.
  ./grip-training-status.sh
  tail -f artifacts/grip-curriculum-v2.log
  ./watch-grip-retention.sh

Completed long-window continuation (2026-11-05)
Fine-tuning completed from the continuous-policy checkpoint. Its limits were:
pickup45s, upright60s, swing90s, hold30s (20s loaded), overall240s. Pickup motion
still takes its original15s; additional time permits physical recovery/retries.
Contact loss receives a1s grace period. On-table releases can be recovered
without object or robot-state teleportation. Read LONG_WINDOW.txt for details.
  tail -f artifacts/continuous-long-window-v1.log
  cat artifacts/continuous-pose/long-window-v1/supervisor-status.json
The existing policy is reused; only value estimation/optimizer are restarted.
The previous12,000-update run below is complete, not still running.

Continuous hammer pose reaching (2026-11-05)
Active formulation: pickup -> upright hammer -> controlled air swing -> hold
under external load. Stable task execution is the objective; there is no finger
count reward and no wrist/grasp latch. The tabletop reset now approaches with
the palm facing down toward the tool. Existing pickup/grip checkpoints remain
preserved as frozen warm starts inside a trainable goal-conditioned residual.

The completed 128-environment run used the curriculum
2,000 updates at 30deg/10deg, 2,000 at 60deg/20deg, then 8,000 at 90deg/25deg
(reorientation/swing angles). Tabletop and held-state results are kept separate.
  tail -f artifacts/continuous-extensive-v1.log
  cat artifacts/continuous-pose/extensive-v1/supervisor-status.json
For details, limits, recovery and evaluation definitions, read CONTINUOUS_POSE.txt.

Secure grasp follow-up (2026-11-04)
The 53.32% pickup result below measures lifting, not a secure whole-hand grip.
New per-digit/proximal/palm contact sensors and push/twist benchmarks are ready.
For the overnight reactive regrasp experiment, read SECURE_GRASP.txt and run:
  ./train-secure-overnight.sh --iterations 10000
The new controller is experimental; it does not replace the selected pickup
policy until complete tabletop evaluations demonstrate an improvement.

Current experiment: UR5e + right-large PSYONIC, hammer pickup from a flat table.
The improved learned policy is artifacts/tabletop-grasp/v5-reference-prior/final.pt.
It achieved 273/512 successes (53.32%) across fresh seeds 123 and 456. The comparison
is artifacts/tabletop-grasp/improvement-report.json. Original tabletop PPO scored
0/256 even when evaluated with the same 15-second episode duration.

The new policy is a neural reference-motion prior learned from 190 successful
physical simulation demonstrations (171,000 observation/action pairs), using
8,000 imitation updates. It conditions on initial relative wrist/tool pose,
goal and episode clock. A generic rate-limited feedback IK servo tracks its
wrist commands; the six independent hand motor commands are also learned.
It does not yet learn reactive grasp recovery. Unconstrained PPO regressed;
bounded residual PPO was evaluated separately and did not replace the prior.
Evaluation executes neural actions, with no expert motion phases or tool forces.

The continuous physical table has four legs and no handle supports. Hammer XY
is sampled in X=[0.40,0.65], Y=[-0.18,0.12] metres, with full 360-degree planar yaw.
This is a reachable 25x30cm patch, not every point on the table. Goal XY varies
+/-3cm; goal height is 10-14cm above the initial hammer height. Episodes last 15s.
Success requires rise >=8cm, goal error <2.5cm, thumb and finger contacts, and
speed <0.3m/s continuously for >=1s. Gravity, tool mass, friction, hand torque
limits and table geometry were preserved. No camera input or tool attachment.
The arm target speed is now 0.8rad/s, within the physical 1rad/s joint limit.
This is one-hammer pickup, not generalist tooling or hammer striking.

Evaluate the selected checkpoint (128 environments, two episodes each):
  ./evaluate-tabletop-best.sh
Use a new output directory for each run; concurrent writers are locked out.
Override seed/output, for example:
  ./evaluate-tabletop-best.sh --seed 1234 --output artifacts/tabletop-grasp/eval-1234
Watch actual policy execution in Isaac Sim from an EC2/DCV terminal:
  DISPLAY=:1 ./evaluate-tabletop-best.sh --num-envs 1 --visualizer kit --realtime --output artifacts/tabletop-grasp/visual-best
This runs two 15-second episodes and exits; it does not start training.

A selected successful recorded episode is exported for the lightweight viewer:
  ./view-native-grasp.sh --base artifacts/tabletop-grasp
Open http://127.0.0.1:8083 and tick Play recording. This viewer replays measured
joint and hammer poses, rather than running a live policy. Inspection images:
  artifacts/tabletop-grasp/v5-success.png
  artifacts/tabletop-grasp/v5-failure.png
The failure image shows a real lift missing the goal by approximately 6cm.

Reproduce reference-policy training with a fresh output directory:
  ./train-tabletop-v4.sh --reference-policy --iterations 0 --bc-steps 8000 --demonstrations artifacts/tabletop-grasp/cartesian-demonstrations-22/demonstrations.npz artifacts/tabletop-grasp/cartesian-demonstrations-23/demonstrations.npz --output artifacts/tabletop-grasp/reference-retrained
Iterations 0 means no PPO; the 8,000 supervised updates still execute.
Training provenance, source snapshots, source hashes and agent configuration are
saved alongside each checkpoint. Residual experiment launcher:
  train-tabletop-residual.sh
Keep the selected prior; longer PPO alone was not an improvement in this audit.

Scene and randomized-action validation:
  ./train-tabletop-hammer.sh --mode validate --num-envs 16 --output artifacts/tabletop-grasp/validation
  ./train-tabletop-hammer.sh --mode check --num-envs 128 --output artifacts/tabletop-grasp/stability-check
Scene-only preview, without a policy:
  DISPLAY=:1 ./train-tabletop-hammer.sh --mode preview --num-envs 1 --visualizer kit --realtime --output artifacts/tabletop-grasp/scene-preview

Known runtime issue: some Kit launches abort during bootstrap before creating
the environment. Successful retries completed all reported evaluations. Check
the log before assuming a background process has started training. This
intermittent startup issue remains unresolved.

Simulation remains approximate; calibration, disturbances, different tools,
actuator delays and hardware deployment have not been validated. The older
supported-handle baseline scored 85.9375%, which does not apply to this task.

Previous supported-handle phase and historical instructions follow.

Current work: native UR5e + right-large PSYONIC grasp-and-lift training.
The user authorized hand/contact validation and a new single-hammer PPO baseline
on 2026-11-01. It uses Isaac Lab 3 / Isaac Sim 6.2 / PhysX and RSL-RL PPO.
The policy sees state and controls six arm joints plus six hand motors directly.
There are no virtual SHARPA joints, camera inputs or object attachments.

The first curriculum places an accessible hammer handle on two small supports.
This is not yet pickup from a flat table, generalist tooling or hardware-ready
control. Finger coupling and actuator parameters remain simulation approximations.
A commanded grasp passed retention and an open-hand negative control. Corrected
clone placement and 400 randomized steps/resets passed across 128 replicas.
A two-iteration PPO smoke test saved checkpoints and completed evaluation; it
scored 0% retained grasps, as a functional training check rather than a learned
solution. Checkpoint reload and an additional PPO iteration were also tested.
The subsequent 1,000-iteration supported-handle run achieved 85.9375% across
256 evaluation episodes. Training is gated on
validation and a random-action stability check.

Commands (close other simulations first):
  ./native-grasp.sh --mode validate --num-envs 64 --output artifacts/native-grasp/validation
  ./train-randomized-hammer.sh --mode check --output artifacts/native-grasp/randomized-check
  ./train-randomized-hammer.sh --iterations 1000 --output artifacts/native-grasp/ppo-randomized
  ./train-randomized-hammer.sh --mode evaluate --checkpoint artifacts/native-grasp/ppo-randomized/final.pt --seed 123 --output artifacts/native-grasp/eval-seed123

Recorded physics viewer: ./view-native-grasp.sh, http://127.0.0.1:8083 in DCV.
It initially shows commanded validation, explicitly labelled as not learned.
Randomized launcher: hammer XY +/-1cm; goal XY +/-1.5cm; goal height 9-12cm.
It uses one policy and 128 parallel environments on one GPU, headless by default.
Override --num-envs, --hammer-xy-range, --goal-xy-range, --goal-height-range.
Initial hammer jitter is bounded to 1cm because the support fixtures stay fixed.
Goal orientation is not randomized; this first task controls tool position.
Checkpoints and local TensorBoard events are saved inside the --output directory.
No external logging account is required.
Intermittent Kit startup crashes occurred in omni.kit.telemetry/platforminfo
before task creation. native-grasp.sh now disables the telemetry extension;
the resumed PPO/evaluation check ran with that startup option.

Resume a compatible run (adds 500 learning iterations):
  ./train-randomized-hammer.sh --iterations 500 --checkpoint artifacts/native-grasp/ppo-randomized/model_150.pt --output artifacts/native-grasp/ppo-resumed
Use the same task and randomization settings when resuming/evaluating.
The checkpoint filename is an example; choose an existing model_*.pt or final.pt.

For a run that survives SSH disconnection:
  nohup ./train-randomized-hammer.sh --iterations 1000 --output artifacts/native-grasp/ppo-randomized > artifacts/native-grasp-ppo-randomized.log 2>&1 &
  tail -f artifacts/native-grasp-ppo-randomized.log
Use a new --output directory for each fresh run. Run one training process at a time.
After evaluation, export its measured-joint replay into the browser viewer:
  vendor/IsaacLab/.venv/bin/python scripts/export_native_grasp_view.py --recording artifacts/native-grasp/eval-seed123/evaluation-replay.npz

Historical setup and released-policy experiments follow.

Dexterous tooling research workspace

Previous experiment: KUKA iiwa14 + right-large PSYONIC Ability Hand.
The original seven-joint KUKA arm is retained while only the hand is replaced.
Frozen SimToolReal inference now runs through a geometric hand adapter. Two
600-step hammer tests reached 0/37 goals and did not lift the hammer. This is
an unsuccessful transfer experiment, not a validated tool-use controller.
Run ./simtoolreal-psyonic.sh --headless --steps 600 for a bounded physics test.
Run ./view-simtoolreal-psyonic.sh and open http://127.0.0.1:8082 in EC2/DCV
to inspect recorded physics; it is not a live policy connection.
The adapter uses approximate software finger coupling and no camera input.
Details and limitations: EXISTING_POLICIES.txt, section 7.

Preserved target assembly: UR5e + right-large PSYONIC Ability Hand.
Open the native control/sensor scene with ./control-robot.sh from the DCV desktop.
It holds home until commanded; no learned policy is connected and no training
runs. See EXISTING_POLICIES.txt for the loopback API and validation commands.
An experimental DexGrasp-Zero Ability actor bridge is now available through
learned-grasp.sh. Its bounded tests have not achieved a grasp. The current DCV
scene uses the revised arm pose accepted by the user. Learned runs stop after
600 policy steps and hold their final targets; grasp success remains unvalidated.
The learned launcher now uses the checkpoint's Ability pose convention rather
than the earlier inspection orientation. Independent motor filtering, applied
target feedback, and an optional scripted lift stage are implemented. The latest
lift tests did not retain the hammer. See the 2026-11-01 continuation in
EXISTING_POLICIES.txt for commands and measured results. Camera images are not
inputs to the policy, and no policy weights were trained or changed.
UniDex is deferred at the user's request. The previously evaluated SimToolReal
checkpoint's original KUKA/SHARPA evaluations remain available as a reference.

Existing-policy evaluation is ready. Start with EXISTING_POLICIES.txt for
the live demo, saved replays, results, and PSYONIC/UR5e tool inspection scene.
This phase performed no new training or fine-tuning. TODO.txt records its scope.

Goal: tool use with PSYONIC Ability Hand, right side, mounted on UR5e.
The right-large simulation model is the provisional project default, accepted
by the user. The physical hand size still needs confirmation before hardware
calibration. Both manufacturer variants are retained.

Layout
  vendor/IsaacLab        Official v3.0.0 checkout and uv-managed .venv
  vendor/ability-hand-api  Official PSYONIC models and hardware API examples
  scripts/              Environment and hand asset verification
  lab.sh                Isaac Lab launcher; preserves the Isaac Sim extra
  python.sh             Python launcher for the same managed environment
  preview-hand.sh       Open the right-large hand in the Isaac Sim viewport

First visual check (run in a terminal inside the EC2 DCV desktop)
  cd ~/projects/dexterous-tooling
  ./preview-hand.sh

The window is driven by an Isaac Lab script using Isaac Sim/PhysX. It shows
one fixed-wrist hand slowly opening and closing. It is a scripted preview,
not a learned policy or a calibrated physical-hand controller. The basic preview
has gravity and self-collision disabled. With --tools, gravity is enabled for
tools and their contacts with the table; the robot remains gravity-compensated.
Contacts, tactile sensing, and grasping still
need validation before training. No physical hand is connected by this script.
If NVIDIA's license prompt appears, review it and answer Yes to continue.

Other preview commands (close the first window before starting another)
  ./preview-hand.sh --motion open
  ./preview-hand.sh --motion closed
  ./preview-hand.sh --size small

Viewport controls
  Orbit: Alt + left mouse drag
  Pan: middle mouse drag
  Zoom: scroll wheel
  Focus: select /World/Hand in Stage, hover over viewport, press F
  Stop: close the window or press Ctrl+C in the launching terminal

The model is converted from official PSYONIC MJCF to a local layered USD under
artifacts/usd/. Vendor models are unchanged. The wrist is anchored for this
preview. MCP/PIP target coupling follows the manufacturer's linear preview
approximation; PD gains are demonstration settings, not identified hardware values.

Run Isaac Lab
  cd ~/projects/dexterous-tooling
  ./lab.sh list_envs --show_presets
  ./lab.sh train --rl_library rsl_rl --task Isaac-Cartpole-Direct --num_envs 64 --max_iterations 10 physics=newton_mjwarp

Visualize from the EC2 desktop/DCV terminal
  ./lab.sh train --rl_library rsl_rl --task Isaac-Cartpole-Direct --num_envs 16 --max_iterations 10 --viz newton_gl physics=newton_mjwarp

Python scripts (use this environment instead of the system Python)
  cd ~/projects/dexterous-tooling
  ./python.sh scripts/check_stack.py
  ./python.sh scripts/check_hand_import.py --size large
  ./python.sh scripts/check_hand_import.py --size small

Training logs and checkpoints are under vendor/IsaacLab/logs/.
Dependency versions are pinned by uv.lock. The checkout is on project/setup,
based on the v3.0.0 release. One local override pins NumPy to 2.3.1 because
the original >=2 override selected 2.5.1, which prevents Numba from importing.
Always retain --extra isaacsim --extra video when using uv run/sync here so
uv keeps those runtimes installed. A copy of the local patch is saved in
isaaclab-local-setup.patch.
The original /opt/IsaacSim installation and ~/IsaacSim symlink are preserved;
they refer to the older 6.1 release candidate, not this managed 6.2 runtime.

Isaac Sim startup presents NVIDIA's Omniverse license terms. For unattended
runs after accepting those terms, use OMNI_KIT_ACCEPT_EULA=YES in the command
environment. Newton-only workflows do not launch Kit.

Dependency metadata notes
uv pip check reports the upstream intentional fsspec and urllib3 overrides
(documented in IsaacLab/pyproject.toml). It also reports isaacsim-robot's
onnxruntime-gpu requirement: the upstream lock uses onnxruntime instead.
The Cartpole training smoke tests do not validate the robot policy inference
extension's ONNX GPU path. That path will need separate validation if used.

Hand validation limits
The pinned Isaac Lab source contains no PSYONIC-specific robot configuration.
The official PSYONIC repository contains URDF/MJCF models for both right-hand
sizes and a UR5e reference assembly. Its Python controller approximates finger
four-bar linkage coupling. Importing the MJCF alone does not reproduce that
coupling, calibrated tactile behavior, or actuator dynamics.
The import checks only validate parsing and finite GPU forward kinematics.
There is no custom PSYONIC tool-use training task or trained hand policy yet.

Next task: validate coupling and actuator limits, then build a fixed-wrist
handle-grasp task before trigger operation and arm-driven tool motions.

Completed setup verification (2026-10-28)
  CUDA tensor operations and Warp GPU access: passed
  Newton PPO: 64 environments, 10 iterations; checkpoint files saved
  Newton PPO after NumPy pin: 64 environments, 2 iterations, passed
  Isaac Sim PhysX PPO: 16 environments, 2 iterations, passed
  Both official right-hand sizes: Newton import and GPU FK passed
  Isaac Sim checkpoint playback, JIT/ONNX export, 32-frame video: passed
  The first RTX frame required about five minutes of shader warm-up.

The playback video is at:
  vendor/IsaacLab/logs/rsl_rl/cartpole_direct/2026-10-28_08-02-24/videos/play/clip_model_1_0000.mp4
See setup-report.json for installed versions and validation details.
