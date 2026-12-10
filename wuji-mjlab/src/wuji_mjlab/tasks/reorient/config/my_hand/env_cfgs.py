"""MyHand_Reorient: in-hand cube reorientation with the custom RUKA-design hand.

The robot is assets/robots/MyHand: 15 joints, 11 servo-derived actuators
(each finger: MCP + one tendon pulling PIP and DIP together, DIP coupled to
PIP; thumb: CMC, MCP, IP). No touch sensors in the observations.

History: this replaces WujiMyHand_Reorient (15 independent joint actuators,
removed) and was registered as WujiMyHandRuka_Reorient before. Checkpoints of
the 15-actuator task (logs/*_MyHand_Reorient from 2026-11-12) do not load
here (15 vs 11 actions).
"""

import math
from collections.abc import Callable
from functools import partial

import mujoco
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from wuji_mjlab.assets.objects.merah_putih_cube.object_cfg import get_inhand_object_cfg
from wuji_mjlab.assets.robots.MyHand.my_hand_cfg import (
  get_my_hand_cfg,
)
from wuji_mjlab.tasks.reorient import mdp
from wuji_mjlab.tasks.reorient.reorient_constants import (
  REORIENT_WRIST_TAG_POS,
  REORIENT_WRIST_TAG_ROT,
)
from wuji_mjlab.tasks.reorient.reorient_env_cfg import make_reorient_env_cfg

# Cube edge length (m). The merah_putih XML is 54 mm; this overrides it, and
# the mass scales with the XML density (120 g @ 54 mm -> ~95 g @ 50 mm).
MY_HAND_CUBE_EDGE_M = 0.050
MY_HAND_ROOT_POS = (0.0, 0.0, 0.5)

# Tilt the whole hand about world Y so gravity pulls the cube toward the thumb.
# Flat (0 deg), the hand geometry makes the cube drift ~60 mm away from the
# thumb within 20 s even with no finger motion, and the fingers (no abduction)
# cannot pull it back. CPU probe with random finger motion, 20 s per trial:
#   tilt   0: 54% drop | -5: 1% drop | -8: 12% | -12: 77% | -15: 100%
MY_HAND_TILT_TOWARD_THUMB_DEG = 0.0
_tilt = math.radians(-MY_HAND_TILT_TOWARD_THUMB_DEG)
MY_HAND_ROOT_ROT = (math.cos(_tilt / 2), 0.0, math.sin(_tilt / 2), 0.0)

# Cube spawn point, given relative to the hand root before tilting, then
# rotated with the hand so it stays above the same spot on the fingers.
_CUBE_OFFSET_FROM_ROOT = (-0.0262, -0.0673, 0.0821)
MY_HAND_CUBE_INIT_POS = (
  MY_HAND_ROOT_POS[0] + math.cos(_tilt) * _CUBE_OFFSET_FROM_ROOT[0]
  + math.sin(_tilt) * _CUBE_OFFSET_FROM_ROOT[2],
  MY_HAND_ROOT_POS[1] + _CUBE_OFFSET_FROM_ROOT[1],
  MY_HAND_ROOT_POS[2] - math.sin(_tilt) * _CUBE_OFFSET_FROM_ROOT[0]
  + math.cos(_tilt) * _CUBE_OFFSET_FROM_ROOT[2],
)

# Palm-frame axis that points out of the palm surface (toward the cube).
# Wuji Hand uses palm +X (REORIENT_PALM_NORMAL_AXIS = 0), but in this MJCF the
# Palm_Link is rotated by euler(-80.7, 0, 180), so its +Y axis points up
# (world ≈ (0, -0.16, 0.99)). The cage and cube-height metric depend on this.
MY_HAND_PALM_NORMAL_AXIS = 1

# Tag-frame axes (tag = palm * REORIENT_WRIST_TAG_ROT): x ~ along the fingers
# (roll), y = palm normal (yaw), z = lateral (pitch).
MY_HAND_TAG_ROLL_AXIS = 0
MY_HAND_TAG_YAW_AXIS = 1
MY_HAND_TAG_PITCH_AXIS = 2
MY_HAND_SUCCESS_THRESHOLD = 0.4  # rad (~23 deg)

# Axis curriculum (see my_hand_reorient_env_cfg). Set INITIAL_UNLOCKED to 2
# when resuming a run that already passed the yaw stage: the curriculum state
# is not saved in checkpoints and otherwise restarts at yaw only.
# Tag axes whose +-90 deg turns are used as goals (training and play).
# Current stage: yaw, pitch and roll, both directions (roll +-90 added after
# run 2026-11-14_21-35-15 reached ~99% on all four yaw/pitch turns).
MY_HAND_GOAL_AXES = (
  MY_HAND_TAG_YAW_AXIS,
  MY_HAND_TAG_PITCH_AXIS,
  MY_HAND_TAG_ROLL_AXIS,
)
# Unlock order; axes not in MY_HAND_GOAL_AXES are skipped.
MY_HAND_AXIS_UNLOCK_ORDER = (
  MY_HAND_TAG_YAW_AXIS,
  MY_HAND_TAG_PITCH_AXIS,
  MY_HAND_TAG_ROLL_AXIS,
)
# Staged training, one manipulation at a time: yaw only, then yaw + pitch,
# then yaw + pitch + roll (earlier axes stay in training so they are not
# forgotten). 1 = start at yaw (from scratch); raise it only when resuming a
# run that already passed a stage (curriculum state is not in checkpoints).
MY_HAND_AXIS_INITIAL_UNLOCKED = 1
# The next axis unlocks once BOTH directions (+90 and -90) of every active
# axis succeed this often, with the cube back in the middle (the center
# condition must have reached MY_HAND_SUCCESS_CENTER_THRESHOLD_M first).
MY_HAND_AXIS_UNLOCK_THRESHOLD = 0.8
MY_HAND_AXIS_UNLOCK_BOTH_DIRECTIONS = True
# No give-up: no turn is dropped as "impossible"; a failing turn is sampled
# more often until it is learned. (None disables it; previously 1500 iters
# below 5% success dropped the turn to the weight floor.)
MY_HAND_AXIS_GIVE_UP_ITERS = None
MY_HAND_AXIS_GIVE_UP_RATE = 0.05
# Unreached goals are abandoned after this long (first run: envs stuck on an
# impossible pitch+90 goal spent ~800 of 1000 steps on it). A successful
# quarter-turn should take well under this.
MY_HAND_GOAL_TIMEOUT_S = 15.0
_STEPS_PER_ITER = 40  # rsl_rl num_steps_per_env

# Fingers 2..5: the tip joint (joint3) is tied 1:1 to joint2, so both start
# at the same angle and get no independent reset noise (a mismatch would be
# snapped together by the coupling at reset). Thumb unchanged.
MY_HAND_INIT_JOINT_POS = {
  ".*_finger1_joint1": 0.40,
  ".*_finger1_joint2": 0.30,
  ".*_finger1_joint3": 0.50,
  ".*_finger[2-5]_joint1": 0.60,
  ".*_finger[2-5]_joint[2-3]": 0.45,
}
MY_HAND_JOINT_RESET_RANGES = {
  ".*_joint1": (-0.3, -0.1),
  ".*_joint2": (0.0, 0.0),
  ".*_finger1_joint3": (-0.3, -0.1),
  ".*_finger[2-5]_joint3": (0.0, 0.0),
}
# Torque penalty is relative to each servo's limit (actuator forcerange).
# Random exploration (std ~1) gives sum (tau/limit)^2 ~0.5 per step, i.e.
# ~-13/s at Wuji's -24, more than all task rewards combined; -6 keeps it a
# mild "don't saturate the servos" term (monitor Episode_Reward/torque).
MY_HAND_TORQUE_WEIGHT = -6.0
# Thumb on the cube. Without it the policy (model_5998 of the first run)
# rotated the cube with the 4 strong coupled fingers + palm only: thumb in
# contact 7% of the time vs 54% for the old 15-actuator hand, thumb joints nearly
# static at their default pose (not torque-limited, 0% saturation). Only the
# thumb's distal segment counts (Thumb_IP_Link = right_finger1_link4, the
# thumb counterpart of the fingers' tip *_PIP_Link); contacts with the CMC
# and MCP links are not rewarded. model_5998 touches with it only 0.6% of the
# time (old 15-actuator hand: 9%), so raise the weight if
# Episode_Reward/thumb_contact stays near 0.
# Same scale as tip_contact (1.0 per second at full contact).
MY_HAND_THUMB_CONTACT_WEIGHT = 1.0
# Why the thumb stayed off the cube (model_6000 of run 2026-11-13_17-45-19):
# targets were default +- 0.5 rad, so the thumb could only reach CMC 0.90 /
# MCP 0.80 / IP 1.00 rad and sat at exactly those limits, while a kinematic
# sweep puts the thumb tip on the cube at CMC ~1.8-2.4, MCP 0.4-1.3,
# IP 0.2-2.1 rad (tip stayed 60-135 mm from the cube center). Re-center and
# widen the thumb's action range to cover that; the reset pose is unchanged
# and fingers 2-5 keep default +- 0.5.
MY_HAND_ACTION_SCALE = {
  ".*_finger1_joint1": 1.2,  # CMC  0.0 .. 2.4
  ".*_finger1_joint2": 0.8,  # MCP  0.0 .. 1.57 (joint limit)
  ".*_finger1_joint3": 1.0,  # IP   0.0 .. 2.0
  ".*": 0.5,
}
MY_HAND_ACTION_CENTER = {
  ".*_finger1_joint1": 1.2,
  ".*_finger1_joint2": 0.8,
  ".*_finger1_joint3": 1.0,
}
# Dense pull of the thumb tip (on Thumb_IP_Link) toward the cube surface:
# exp(-gap/2 cm), so it pays ~0.08 at 5 cm and 1.0 on the cube. Kept well below
# orientation_progress (20) so holding the cube still is not worth it.
MY_HAND_THUMB_REACH_WEIGHT = 0.5
# Index fingertip (Index_PIP_Link = right_finger2_link4) on the cube. Run
# 2026-11-24_21-08-42 (model_7400) manipulated with thumb + PINKY tips (tip
# contact: thumb 36%, pinky 30%, index 3%) while index/middle/ring only
# cradled the cube with their middle links; the deleted older model used
# thumb + index + ring. tip_contact pays for any 2 tips, so this extra term
# makes the thumb-index pinch the better-paid option. Same scale as
# thumb_contact (1.0 per second at full contact).
MY_HAND_INDEX_CONTACT_WEIGHT = 1.0
# index_contact alone did nothing: after 1000 iters (7500 -> 8500 of run
# 2026-11-25_01-53-15) index tip contact stayed at 3.7% and pinky tip contact
# rose 31% -> 52%. The index tip sat ~6.3 cm from the cube (median; within
# 1 cm only 1.8% of the time) although a kinematic sweep shows it can reach
# the cube surface, so the sparse contact term was almost never paid and gave
# no gradient. Same fix as the thumb: dense pull exp(-gap / 2 cm) of the index
# tip toward the cube (pays ~0.04 at the current 6.3 cm, 1.0 on the cube).
MY_HAND_INDEX_REACH_WEIGHT = 1.0
# Target strategy: thumb + index + RING tips manipulate (like the deleted
# older model); middle and pinky only support. The ring tip gets the same
# contact + dense reach terms as the index (model_8500: ring tip median gap
# 7.9 cm, kinematically it can reach ~1 cm into the cube face).
MY_HAND_RING_CONTACT_WEIGHT = 1.0
MY_HAND_RING_REACH_WEIGHT = 1.0
# Pinky fingertip on the cube is penalized (per second of contact), so the
# thumb-pinky pinch is no longer as good as thumb-index-ring. -0.5 did not
# change an already-trained thumb-pinky policy (run 2026-11-25_03-08-32,
# 8750 -> 9400: pinky tip contact 54% -> 58%, index 4%, ring 5%), so the
# fresh run that should form the thumb-index-ring grasp from the start uses
# a stronger -1.0.
MY_HAND_PINKY_CONTACT_WEIGHT = -1.0
# tip_contact pays up to this many fingertips on the cube (any fingers):
# 3 = thumb + index + ring.
MY_HAND_TARGET_TIPS = 3
# Fingers kept near their reset pose by hand_pose. Thumb, index and ring are
# left out: reaching the cube needs them well past the reset pose (index /
# ring ~0.8-0.9 rad MCP, ~1.2-1.3 rad PIP+DIP vs 0.60 / 0.45 at reset), which
# hand_pose would penalize.
MY_HAND_HAND_POSE_JOINTS = (".*_finger[35]_joint.*",)
# Bring the cube back to the middle of the hand (the wrist tag, see
# MY_HAND_CUBE_CENTER_SITE, in the palm plane): exp(-d / 2 cm), 1.0 at the center, ~0.37 at 2 cm, ~0.08 at 5 cm.
#  - cube_center: always on, small, so the cube does not drift to the edge
#    of the palm over several turns. Kept well below orientation_progress
#    (20) so it never pays to keep the cube still instead of turning it.
#  - cube_center_after_turn: only in the success window (goal reached, the
#    ~1 s before the next goal), i.e. "after the turn, re-center the cube".
MY_HAND_CUBE_CENTER_STD_M = 0.02
MY_HAND_CUBE_CENTER_WEIGHT = 0.5
MY_HAND_CUBE_CENTER_AFTER_TURN_WEIGHT = 5.0  # 2.0 was too weak vs orientation_progress (run 13-27-19)
# The "center" is the wrist tag (yellow square on the palm), the origin of the
# roll/yaw/pitch goal axes; only the palm-plane offset counts (the tag lies on
# the palm surface, the cube rests above it). It sits ~2.1 cm from the cube
# spawn point (palm frame x 2.6 vs 1.0 cm, z -5.6 vs -6.9 cm).
MY_HAND_CUBE_CENTER_SITE = ".*_wrist_tag"
# A turn counts as successful only when the cube is ALSO back in the middle:
# orientation within MY_HAND_SUCCESS_THRESHOLD and palm-plane distance from
# the wrist tag below this, held for success_hold_steps.
# Logged as Metrics/reorient_command/center_dist. None = orientation only.
MY_HAND_SUCCESS_CENTER_THRESHOLD_M = 0.015
# Optional loose start for training (shrinks 0.5 cm per step to the value
# above once the active turns reach a mean 50% success). None = fixed
# threshold from the first iteration.
MY_HAND_SUCCESS_CENTER_THRESHOLD_START_M = 0.05


def _add_wrist_tag(base_spec_fn: Callable[[], mujoco.MjSpec]) -> mujoco.MjSpec:
  spec = base_spec_fn()
  spec.body("right_palm_link").add_site(
    name="right_wrist_tag",
    type=mujoco.mjtGeom.mjGEOM_BOX,
    pos=REORIENT_WRIST_TAG_POS,
    quat=REORIENT_WRIST_TAG_ROT,
    size=(0.0252, 0.0252, 0.0006),
    rgba=(1.0, 0.9, 0.0, 0.5),
    group=1,
  )
  return spec


def get_my_hand_rig_cfg() -> EntityCfg:
  robot_cfg = get_my_hand_cfg()
  robot_cfg.spec_fn = partial(_add_wrist_tag, robot_cfg.spec_fn)
  return robot_cfg


def my_hand_reorient_env_cfg(
  play: bool = False, num_envs: int = 4096
) -> ManagerBasedRlEnvCfg:
  cfg = make_reorient_env_cfg(
    play=play,
    num_envs=num_envs,
    soft_pad_geoms=(),
    geom_size_dr_geoms=None,
    undesired_object_contact_bodies=(
      ".*_palm_link",
      ".*_finger[1-5]_link[2-3]",
    ),
    joint_reset_position_ranges=MY_HAND_JOINT_RESET_RANGES,
    cage_up_axis=MY_HAND_PALM_NORMAL_AXIS,
  )
  # Keep the robot-pose reset event: for a fixed-base (mocap) robot it is the
  # ONLY thing that moves each hand to its env origin. Removing it stacks every
  # hand at (0, 0, 0.5) while each cube spawns at its own env origin, so in
  # almost every env the cube is ~0.5 m away and cage_drop ends the episode
  # after ~10 steps. Wuji's pitch tilt is tuned for its own mount, so disable it.
  cfg.events["reset_robot_pose"].params["pose_range"] = {}

  # Goals are multiples of 90 deg (the 24 face-aligned cube orientations, in
  # tag frame); each new goal is a single quarter-turn from the previous one.
  # Raise goal_max_angle to 2*pi/3 or pi once single quarter-turns succeed.
  cmd = cfg.commands["reorient_command"]
  cmd.goal_mode = "cube_90"
  cmd.goal_max_angle = math.pi / 2
  # Each new goal is a +-90 deg turn about one of MY_HAND_GOAL_AXES (currently
  # yaw and pitch; any orientation, roll included, is reachable from those at
  # deploy time via cube_turn_planner.plan_cube_turns).
  cmd.goal_axes = MY_HAND_GOAL_AXES
  cmd.goal_axis_names = ("roll", "yaw", "pitch")
  # Staged curriculum inside this one task: axes unlock in
  # MY_HAND_AXIS_UNLOCK_ORDER once each active axis has a direction above
  # MY_HAND_AXIS_UNLOCK_THRESHOLD. Active turns are sampled more often the
  # more they fail, so the weaker direction (pitch+90) gets the most practice.
  # Progress: Metrics/reorient_command/curr_active_axes and curr_rate_<axis>_<sign>.
  if not play:
    cmd.axis_curriculum = True
    cmd.axis_unlock_order = tuple(
      axis for axis in MY_HAND_AXIS_UNLOCK_ORDER if axis in MY_HAND_GOAL_AXES
    )
    cmd.axis_initial_unlocked = MY_HAND_AXIS_INITIAL_UNLOCKED
    cmd.axis_unlock_threshold = MY_HAND_AXIS_UNLOCK_THRESHOLD
    cmd.axis_unlock_both_directions = MY_HAND_AXIS_UNLOCK_BOTH_DIRECTIONS
    cmd.axis_give_up_steps = (
      None
      if MY_HAND_AXIS_GIVE_UP_ITERS is None
      else MY_HAND_AXIS_GIVE_UP_ITERS * _STEPS_PER_ITER
    )
    cmd.axis_give_up_rate = MY_HAND_AXIS_GIVE_UP_RATE
    cmd.success_center_threshold_start = MY_HAND_SUCCESS_CENTER_THRESHOLD_START_M
  cmd.goal_timeout_s = MY_HAND_GOAL_TIMEOUT_S
  # Looser success window for the first successes (Wuji uses 0.2 rad).
  cmd.success_threshold = MY_HAND_SUCCESS_THRESHOLD
  # ...and the cube must be back in the middle (see MY_HAND_SUCCESS_CENTER_*).
  cmd.success_center_threshold = MY_HAND_SUCCESS_CENTER_THRESHOLD_M
  cmd.success_center_normal_axis = MY_HAND_PALM_NORMAL_AXIS
  # Start the cube face-aligned too (with ~5 deg noise), otherwise a randomly
  # dropped cube settles at an arbitrary yaw and "90 deg" goals are not 90 deg.
  cfg.events["reset_object_pose"].params["orientation_mode"] = "cube_90"
  cfg.events["reset_object_pose"].params["rot_noise"] = math.radians(5.0)

  # Reward progress toward the goal instead of mostly rewarding the absolute
  # error: with only orientation_alignment, holding the cube still 90 deg from
  # the goal already pays well, so the policy learned to never rotate it.
  # Episode sum of orientation_progress = weight * (rad of error removed).
  cfg.rewards["orientation_alignment"].weight = 5.0
  cfg.rewards["orientation_progress"] = RewardTermCfg(
    func=mdp.OrientationProgressReward,
    weight=20.0,
    params={"command_name": "reorient_command", "max_rate": 4.0},
  )
  # Exploration noise is penalized as "non-smooth" motion; Wuji's -1.0 made
  # action_rate the largest negative term for this hand and discouraged moving.
  # -0.3 = old Run 1 (reward ~1400, all six turns ~96%); Run 2 used -0.6 for
  # smoother motion. -1.0 (run 2026-11-24_13-11-08) left roll+90 at 0%.
  cfg.rewards["action_rate"].weight = -0.3
  # Without abduction the palm only supports the cube; rotating it needs
  # fingertips pushing on it. Rewards up to MY_HAND_TARGET_TIPS tips in
  # contact (not a clamp).
  cfg.rewards["tip_contact"] = RewardTermCfg(
    func=mdp.TipContactReward,
    weight=1.0,
    params={
      "robot_cfg": SceneEntityCfg("robot", site_names=(".*_finger[1-5]_tip",)),
      "sensor_cfg": SceneEntityCfg("tip_object_contact"),
      "target_tips": MY_HAND_TARGET_TIPS,
    },
  )
  # Per-fingertip cube contact (distal link on the cube) and dense reach
  # (tip site toward the cube surface) terms. finger number: 1 thumb,
  # 2 index, 4 ring, 5 pinky; reach weight None = no reach term.
  finger_terms = {
    "thumb": (1, MY_HAND_THUMB_CONTACT_WEIGHT, MY_HAND_THUMB_REACH_WEIGHT),
    "index": (2, MY_HAND_INDEX_CONTACT_WEIGHT, MY_HAND_INDEX_REACH_WEIGHT),
    "ring": (4, MY_HAND_RING_CONTACT_WEIGHT, MY_HAND_RING_REACH_WEIGHT),
    "pinky": (5, MY_HAND_PINKY_CONTACT_WEIGHT, None),
  }
  cfg.scene.sensors = tuple(cfg.scene.sensors) + tuple(
    ContactSensorCfg(
      name=f"{name}_object_contact",
      primary=ContactMatch(
        mode="body", pattern=f".*_finger{finger}_link4", entity="robot"
      ),
      secondary=ContactMatch(mode="body", pattern="cube", entity="object"),
      fields=("found",),
      reduce="netforce",
      num_slots=1,
    )
    for name, (finger, _, _) in finger_terms.items()
  )
  for name, (finger, contact_weight, reach_weight) in finger_terms.items():
    cfg.rewards[f"{name}_contact"] = RewardTermCfg(
      func=mdp.sensor_contact_found,
      weight=contact_weight,
      params={"sensor_name": f"{name}_object_contact"},
    )
    if reach_weight is not None:
      cfg.rewards[f"{name}_reach"] = RewardTermCfg(
        func=mdp.site_object_proximity,
        weight=reach_weight,
        params={
          "robot_cfg": SceneEntityCfg(
            "robot", site_names=(f".*_finger{finger}_tip",)
          ),
          "surface_offset": MY_HAND_CUBE_EDGE_M / 2,  # cube half size
          "std": 0.02,
        },
      )
  # Cube back to the middle of the hand (see MY_HAND_CUBE_CENTER_*).
  center_params = {
    "palm_body": ".*_palm_link",
    "normal_axis": MY_HAND_PALM_NORMAL_AXIS,
    "std": MY_HAND_CUBE_CENTER_STD_M,
    "command_name": "reorient_command",
    "center_site": MY_HAND_CUBE_CENTER_SITE,
  }
  cfg.rewards["cube_center"] = RewardTermCfg(
    func=mdp.ObjectCenterReward,
    weight=MY_HAND_CUBE_CENTER_WEIGHT,
    params={**center_params, "success_window_only": False},
  )
  cfg.rewards["cube_center_after_turn"] = RewardTermCfg(
    func=mdp.ObjectCenterReward,
    weight=MY_HAND_CUBE_CENTER_AFTER_TURN_WEIGHT,
    params={**center_params, "success_window_only": True},
  )
  # Wider thumb action range (see MY_HAND_ACTION_SCALE).
  cfg.actions["joint_pos"].action_scale = MY_HAND_ACTION_SCALE
  cfg.actions["joint_pos"].action_center = MY_HAND_ACTION_CENTER
  # hand_pose pulls every joint toward its reset pose; for the thumb that is
  # the open pose away from the cube (CMC 2.0 would cost ~-0.5/s), so only
  # fingers 2-5 keep it.
  # Index and ring are left out too (see MY_HAND_HAND_POSE_JOINTS).
  cfg.rewards["hand_pose"].params["asset_cfg"] = SceneEntityCfg(
    "robot", joint_names=MY_HAND_HAND_POSE_JOINTS
  )
  cfg.rewards["torque"].params["normalize_by_forcerange"] = True
  cfg.rewards["torque"].weight = MY_HAND_TORQUE_WEIGHT
  cfg.scene.entities = {
    "robot": get_my_hand_rig_cfg(),
    "object": get_inhand_object_cfg(edge_m=MY_HAND_CUBE_EDGE_M),
  }
  cfg.scene.entities["robot"].init_state = EntityCfg.InitialStateCfg(
    pos=MY_HAND_ROOT_POS,
    rot=MY_HAND_ROOT_ROT,
    joint_pos=MY_HAND_INIT_JOINT_POS,
    joint_vel={".*": 0.0},
  )
  cfg.scene.entities["object"].init_state = EntityCfg.InitialStateCfg(
    pos=MY_HAND_CUBE_INIT_POS,
    rot=(1.0, 0.0, 0.0, 0.0),
  )
  if play:
    cfg.scene.num_envs = 4
  cfg.viewer.body_name = "right_palm_link"
  return cfg