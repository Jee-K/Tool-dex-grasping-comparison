UR5e + right-large PSYONIC: repaired off-the-shelf comparison

Results and actual completion:
  artifacts/experiment-audit-v1/RESULTS.txt
  artifacts/experiment-audit-v1/comparison.json
  artifacts/experiment-audit-v1/comparison.png
  artifacts/experiment-audit-v1/completion.json
The completion marker is written only after final physics, robustness, and
source/data verification finish. Summary files can exist during partial runs.

Progress:
  cat artifacts/experiment-audit-v1/followup-status.json
  cat artifacts/experiment-audit-v1/status.json
  tail -f artifacts/experiment-audit-v1/followup-supervisor.log

Primary final results use corrected collision material binding and twelve fixed
fallback IK seeds after the original three. Original synthesized poses remain
unchanged in the matched 32-start reruns. No outcome-based candidate selection.
Additional search variants have different budgets/objectives: report separately.

Paths under artifacts/experiment-audit-v1:
 material-corrected/<family>        material-only diagnostic, original3 IK starts
 final-corrected/<family>          same32 outputs + corrected material/fallback IK
 final-corrected/dexgraspnet-pad64  corrected union/contact geometry,64starts x6000
 final-corrected/graspit-auto32-mu08-60cpu
                                  native epsilon+volume quality,32starts,max6000steps OR60CPU-seconds,friction.8
 limitedrange-firm-physics         same preceding GraspIt candidates,firm gains
 fullrange-firm-physics            manufacturer range,firm gains,64starts x6000
 corrected-robustness/<variant>    independent18-load recorded trajectories
 teacher-admission.json            first guided pass:1train/0val; insufficient
 teacher-admission-direct.json     subsequent native epsilon-objective pass, if complete
 dro-training-decision.json        first guided pass skipped training
 dro-training-decision-direct.json later decision after native-objective data pass
 dro-training-v2                   trained only if >=8train AND >=2validation after all physical/pose gates; versionsv6+v7
 dro-v2-physics                    revised adaptation results if training possible

Never compare airborne initialized retention with real tabletop pickup. Never
present a fixed-wrist loading-direction screen as actual arm reorientation.
GenDex physical holds do not override failed requested contact-map matches.
DRO remains an Ability adaptation, not a released pretrained Ability model.
DexGrasp-Zero remains a frozen-policy PhysX/UR5e transfer, not native RaiSim.
The firm profile changes position gains but keeps the1Nm per-simulated-joint cap;
software PIP servo coupling and uncalibrated friction/dynamics remain limitations.
Tool COMs are at centered asset-frame origins and inertias use bounding boxes,
not original source URDF inertial properties or measured real tool mass distributions.

Manual replay; these commands start a local server, not a desktop browser:
 ./view-audited-grasp-comparison.sh --method GraspIt --object hammer --benchmark-root artifacts/experiment-audit-v1/final-corrected/graspit-auto32-mu08-60cpu
 http://127.0.0.1:8088

 ./view-audited-grasp-robustness.sh --method GraspIt --object hammer --condition gravity_pz --benchmark-root artifacts/experiment-audit-v1/corrected-robustness/final-graspit-auto32-mu08-60cpu
 http://127.0.0.1:8089

Successful independently tested control ablation (one DGN clamp grasp, firm gains):
 ./view-audited-grasp-robustness.sh --method DexGraspNet --object clamp --condition pull_py --benchmark-root artifacts/experiment-audit-v1/closure-ablation/firm

A missing robustness file means no eligible retained state or the case has not
run yet; consult benchmark success counts and completion status. It does not
mean that a loading trial was executed and failed.

Reproduction/resume (GPU suites are serialized; do not launch duplicates):
 python3 scripts/run_audit_followup.py
 python3 scripts/run_experiment_audit.py
The second supervisor waits for the first to finish; both hold independent locks.
Full provenance and raw result hashes: source-archive/manifest.json.
Original baselines remain immutable; the final verifier checks297 original files.
