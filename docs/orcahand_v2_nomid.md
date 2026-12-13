# Teleop the ORCA v2 without the middle finger (`orcahand_v2_nomid`)

Our modified ORCA v2 hand:
- middle finger removed (its motors are still installed);
- ring finger moved 12.65 mm towards the index, about half the gap the middle finger left;
- pinky rotated 35° in place about the palm normal, so it points outwards and towards the wrist, a bit like a second
  thumb.

The geometry comes from the evolve design `20261210-orca_replica-seed-d774` (campaign
`20261210-1954-orca_minus_middle_little`, concept `orca_nomid_rot35_ringin`), carried over onto the real
`orcahand_v2` URDF.

## Turn it on

Every launch file that runs the retargeter takes `hand_model`. The default is `orcahand_v2`, the normal 5-finger
hand, so nothing changes unless you pass it.

```bash
# teleop test (laptop, hand on the Mac)
ros2 launch experiments teleop_rokoko.launch.py enable_hand_controller:=false hand_model:=orcahand_v2_nomid

# record demonstrations
ros2 launch experiments record_demonstration.launch.py enable_hand_controller:=false hand_model:=orcahand_v2_nomid \
  storage_base_path:=$HOME/rwr_humble_ws/data/raw dataset_name:=<new name>

# tune the retargeter live (reloads the config files on save)
ros2 launch experiments retargeter_config_helper.launch.py hand_model:=orcahand_v2_nomid

# replay recorded glove poses in RViz, no glove and no hand needed
ros2 launch faive_test retargeting_test.launch.py hand_model:=orcahand_v2_nomid

# RViz model / joint visualization of the hand
ros2 launch hand_control orcahand_v2_controller_launch.yaml hand_model:=orcahand_v2_nomid
```

- Nothing changes for the hand itself: `tools/mac_hand.sh` and the hand controller keep the `orcahand_v2` hardware
  config.
- Policy inference (`run_policy_inference.launch.py`) does not use the retargeter and needs no flag.
- Run `tools/station.sh code` from the Mac first, so the laptop has this code.
- Use a separate `dataset_name` for data recorded with this hand. Don't mix it with 5-finger data.

## What is different from `orcahand_v2`

| File | Content |
|---|---|
| `src/viz/models/orcahand_v2_nomid/orcahand_v2_nomid.urdf.xacro` | The modified URDF. Middle links and joints removed, new `ring_abd` origin and `pinky_abd` rotation, fixed markers `middle_ref`, `ring_ref` at the original middle and ring bases. Meshes shared with `orcahand_v2`. |
| `src/viz/models/orcahand_v2_nomid/scheme_orcahand_v2_nomid.yaml` | Retargeter scheme. Adds `frozen_joints`, `finger_map`, `frame_bases` (below). |
| `experiments/cfgs/retargeter/mano_adjustment_orcahand_v2_nomid.yaml` | Same as `orcahand_v2`, plus +0.61 rad (35°) on the human pinky about the palm normal. |
| `experiments/cfgs/retargeter/retargeter_cfgs_orcahand_v2_nomid.yaml` | Same as `orcahand_v2` without the `middle_abd` regularizer. |

The scheme options (all optional; a scheme without them behaves exactly as before):
- **`frozen_joints`:** the output still has all 17 joints in the usual order, so the hand controller, the recorded
  data and the policies have the same shape as with the 5-finger hand. The middle joints are never optimized and are
  always sent at 0°.
- **`finger_map`:** which human fingers drive each robot finger. The robot ring sits about where a middle finger
  would, so it follows the mean of your middle and ring fingertips. To use only your ring finger, set
  `ring: [ring]`.
- **`frame_bases`:** the links that define the palm frame. It uses the original middle and ring base positions, so
  the frame, and with it the `all` block of the MANO adjustments, is the same as on `orcahand_v2`.

## Before the first run on the robot

- The joint limits are the unchanged hardware ROMs. The ring is now closer to the index, so check that `index_abd`
  and `ring_abd` can't collide when both spread towards each other. On the recorded test poses `ring_abd` stayed
  within −17° to +9°.
- Move small and slow first, with a second person on the e-stop.
- If a finger is off, tune with `retargeter_config_helper.launch.py hand_model:=orcahand_v2_nomid` and the per-finger
  entries of `mano_adjustment_orcahand_v2_nomid.yaml`. To fit the adjustments from data, run
  `retargeter_calibration.py --hand-name orcahand_v2_nomid` (see `src/retargeter/README.md`).

## Offline check (2026-12-13)

On the 45 glove poses in `tests/artifacts/handposes_20241127222652.json`, the mean fingertip error was 14–17 mm
(thumb 16.2, index 14.4, ring 16.8, pinky 13.9). The 5-finger hand gets 15–18 mm. Without the pinky rotation, the
pinky error was 17.6 mm and `pinky_abd` sat at its 30° limit. On the 5-finger hand, the generalized retargeter gives
the same output as before (0.0° difference).
