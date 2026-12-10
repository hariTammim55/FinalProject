"""MyHand_Reorient: thumb action range reaches the cube (per-joint scale/center)."""

import re

import pytest

pytest.importorskip("mujoco_warp")

from wuji_mjlab.tasks.reorient.config.my_hand import env_cfgs as ec


def _resolve(table: dict[str, float], name: str) -> float | None:
  import re

  for pattern, value in table.items():
    if re.fullmatch(pattern, name):
      return value
  return None


def test_thumb_targets_cover_cube_contact_pose():
  # Kinematic sweep: thumb tip on the cube needs CMC ~1.8-2.4 rad.
  name = "right_finger1_joint1"
  center = _resolve(ec.MY_HAND_ACTION_CENTER, name)
  scale = _resolve(ec.MY_HAND_ACTION_SCALE, name)
  assert center + scale >= 2.4
  assert center - scale <= ec.MY_HAND_INIT_JOINT_POS[".*_finger1_joint1"]


def test_fingers_keep_default_range():
  name = "right_finger2_joint1"
  assert _resolve(ec.MY_HAND_ACTION_CENTER, name) is None
  assert _resolve(ec.MY_HAND_ACTION_SCALE, name) == 0.5


def test_env_cfg_wires_thumb_terms():
  cfg = ec.my_hand_reorient_env_cfg(num_envs=4)
  act = cfg.actions["joint_pos"]
  assert act.action_scale is ec.MY_HAND_ACTION_SCALE
  assert act.action_center is ec.MY_HAND_ACTION_CENTER
  assert "thumb_reach" in cfg.rewards
  # hand_pose leaves out the manipulating fingers (thumb, index, ring) and
  # keeps middle and pinky near their reset pose.
  patterns = cfg.rewards["hand_pose"].params["asset_cfg"].joint_names
  assert patterns == ec.MY_HAND_HAND_POSE_JOINTS
  for finger, kept in ((1, False), (2, False), (3, True), (4, False), (5, True)):
    name = f"right_finger{finger}_joint1"
    assert any(re.fullmatch(p, name) for p in patterns) is kept, name


def test_env_cfg_wires_thumb_index_ring_terms():
  cfg = ec.my_hand_reorient_env_cfg(num_envs=4)
  for name in ("thumb", "index", "ring"):
    assert cfg.rewards[f"{name}_contact"].weight > 0
    assert cfg.rewards[f"{name}_reach"].weight > 0
  assert cfg.rewards["pinky_contact"].weight < 0
  assert "pinky_reach" not in cfg.rewards
  assert cfg.rewards["tip_contact"].params["target_tips"] == 3



def test_env_cfg_requires_centered_cube_for_success():
  cfg = ec.my_hand_reorient_env_cfg(num_envs=4)
  cmd = cfg.commands["reorient_command"]
  assert cmd.success_center_threshold == ec.MY_HAND_SUCCESS_CENTER_THRESHOLD_M
  assert cmd.success_center_normal_axis == ec.MY_HAND_PALM_NORMAL_AXIS
  play = ec.my_hand_reorient_env_cfg(play=True, num_envs=4)
  assert play.commands["reorient_command"].success_center_threshold is not None


def test_center_is_the_wrist_tag():
  cfg = ec.my_hand_reorient_env_cfg(num_envs=4)
  assert cfg.commands["reorient_command"].success_center_on_tag
  for name in ("cube_center", "cube_center_after_turn"):
    assert cfg.rewards[name].params["center_site"] == ec.MY_HAND_CUBE_CENTER_SITE


def test_center_threshold_curriculum_only_in_training():
  train = ec.my_hand_reorient_env_cfg(num_envs=4).commands["reorient_command"]
  play = ec.my_hand_reorient_env_cfg(play=True, num_envs=4).commands["reorient_command"]
  assert train.success_center_threshold_start == ec.MY_HAND_SUCCESS_CENTER_THRESHOLD_START_M
  assert train.success_center_threshold_start > train.success_center_threshold
  assert play.success_center_threshold_start is None
