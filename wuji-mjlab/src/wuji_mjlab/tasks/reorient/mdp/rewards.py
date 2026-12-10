# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
from __future__ import annotations

import math

import torch
from mjlab.entity import Entity
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import quat_apply_inverse, quat_error_magnitude

from wuji_mjlab.tasks.reorient.mdp.runtime_state import (
  get_fingertip_contact_binding,
  get_reorient_runtime_state,
)
from wuji_mjlab.utils.reward_decorators import curriculum_scaled


def finger_self_collision_penalty(
  env,
  sensor_cfg: SceneEntityCfg = SceneEntityCfg("finger_collision"),
) -> torch.Tensor:
  sensor = env.scene[sensor_cfg.name]
  return torch.sum((sensor.data.found > 0).float(), dim=-1)


def tolerance(
  value: torch.Tensor,
  bounds: tuple[float, float],
  margin: float,
  value_at_margin: float = 0.1,
) -> torch.Tensor:
  lower, upper = bounds
  in_bounds = (value >= lower) & (value <= upper)
  if margin <= 0.0:
    return in_bounds.float()

  below = torch.clamp(lower - value, min=0.0)
  above = torch.clamp(value - upper, min=0.0)
  d = torch.maximum(below, above)

  sigma = margin / math.sqrt(-2.0 * math.log(value_at_margin))
  return torch.where(in_bounds, torch.ones_like(d), torch.exp(-0.5 * (d / sigma) ** 2))


def tolerance_linear(
  value: torch.Tensor,
  bounds: tuple[float, float],
  margin: float,
) -> torch.Tensor:
  lower, upper = bounds
  in_bounds = (value >= lower) & (value <= upper)
  if margin <= 0.0:
    return in_bounds.float()

  below = torch.clamp(lower - value, min=0.0)
  above = torch.clamp(value - upper, min=0.0)
  d = torch.maximum(below, above)

  return torch.where(
    in_bounds, torch.ones_like(d), torch.clamp(1.0 - d / margin, min=0.0)
  )


_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")
_DEFAULT_OBJECT_CFG = SceneEntityCfg("object")


@curriculum_scaled
def orientation_alignment(
  env,
  command_name: str = "reorient_command",
  object_cfg: SceneEntityCfg = _DEFAULT_OBJECT_CFG,
  margin: float = 3.14159,
  bound: float = 0.2,
  curriculum_term: str = "",
  curriculum_min: float = 0.0,
) -> torch.Tensor:
  del curriculum_term, curriculum_min
  obj: Entity = env.scene[object_cfg.name]
  goal_quat = env.command_manager.get_term(command_name).goal_quat
  ori_err = quat_error_magnitude(obj.data.root_link_quat_w, goal_quat)
  return tolerance_linear(ori_err, bounds=(0.0, bound), margin=margin)


@curriculum_scaled
def hand_pose_penalty(
  env,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
  curriculum_term: str = "",
  curriculum_min: float = 0.0,
) -> torch.Tensor:
  del curriculum_term, curriculum_min
  robot: Entity = env.scene[asset_cfg.name]
  joint_pos = robot.data.joint_pos[:, asset_cfg.joint_ids]
  default_pos = robot.data.default_joint_pos[:, asset_cfg.joint_ids]
  return torch.sum(torch.square(joint_pos - default_pos), dim=-1)


@curriculum_scaled
def action_rate_combined(
  env,
  curriculum_term: str = "",
  curriculum_min: float = 0.0,
) -> torch.Tensor:
  del curriculum_term, curriculum_min
  action = env.action_manager.action
  prev = env.action_manager.prev_action
  prev_prev = env.action_manager.prev_prev_action

  first_order = torch.sum(torch.square(action - prev), dim=-1)
  second_order = torch.sum(torch.square(action - 2.0 * prev + prev_prev), dim=-1)

  return first_order + second_order


@curriculum_scaled
def joint_vel_penalty(
  env,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
  max_velocity: float = 5.0,
  vel_tolerance: float = 1.0,
  curriculum_term: str = "",
  curriculum_min: float = 0.0,
) -> torch.Tensor:
  del curriculum_term, curriculum_min
  robot: Entity = env.scene[asset_cfg.name]
  denom = max(max_velocity - vel_tolerance, 1e-6)
  vel = robot.data.joint_vel[:, asset_cfg.joint_ids]
  return torch.sum(torch.square(vel / denom), dim=-1)


@curriculum_scaled
def energy_penalty(
  env,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
  curriculum_term: str = "",
  curriculum_min: float = 0.0,
) -> torch.Tensor:
  del curriculum_term, curriculum_min
  robot: Entity = env.scene[asset_cfg.name]
  torques = robot.data.actuator_force[:, asset_cfg.actuator_ids]
  velocities = robot.data.joint_vel[:, asset_cfg.joint_ids]
  n = min(torques.shape[1], velocities.shape[1])
  return torch.sum(torch.abs(velocities[:, :n]) * torch.abs(torques[:, :n]), dim=-1)


@curriculum_scaled
def torque_penalty(
  env,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
  curriculum_term: str = "",
  curriculum_min: float = 0.0,
  normalize_by_forcerange: bool = False,
) -> torch.Tensor:
  """Sum of squared actuator torques, relative to the effort limit if known.

  normalize_by_forcerange: divide by each actuator's MJCF forcerange upper
  bound (actuators without a positive bound are left unnormalized).
  """
  del curriculum_term, curriculum_min
  robot: Entity = env.scene[asset_cfg.name]
  torques = robot.data.actuator_force[:, asset_cfg.actuator_ids]
  torque_limits = getattr(robot.data, "actuator_effort_limit", None)
  if torque_limits is not None:
    limits = torque_limits[:, asset_cfg.actuator_ids].clamp_min(1e-3)
    normed = torques / limits
  elif normalize_by_forcerange:
    forcerange = env.sim.get_default_field("actuator_forcerange")
    upper = forcerange[robot.indexing.ctrl_ids][asset_cfg.actuator_ids, 1]
    normed = torques / torch.where(upper > 0, upper, torch.ones_like(upper))
  else:
    normed = torques
  return torch.sum(torch.square(normed), dim=-1)


@curriculum_scaled
def joint_acc_penalty(
  env,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
  denom: float = 4.0,
  curriculum_term: str = "",
  curriculum_min: float = 0.0,
) -> torch.Tensor:
  """Requires reset_joint_acc_cache to clear previous joint-velocity state on episode reset."""
  del curriculum_term, curriculum_min
  robot: Entity = env.scene[asset_cfg.name]
  vel = robot.data.joint_vel[:, asset_cfg.joint_ids]
  state = get_reorient_runtime_state(env)

  if state.prev_joint_vel is None:
    state.prev_joint_vel = vel.clone()
    return torch.zeros(env.num_envs, device=env.device)

  acc = (vel - state.prev_joint_vel) / max(denom, 1e-6)
  state.prev_joint_vel = vel.clone()
  return torch.sum(torch.square(acc), dim=-1)


def palm_detach_reward(
  env,
  sensor_cfg: SceneEntityCfg = SceneEntityCfg("palm_object_found"),
  distal_sensor_cfg: SceneEntityCfg = SceneEntityCfg("distal_finger_object_found"),
) -> torch.Tensor:
  palm_sensor: ContactSensor = env.scene[sensor_cfg.name]
  distal_sensor: ContactSensor = env.scene[distal_sensor_cfg.name]
  if palm_sensor.data.found is None or distal_sensor.data.found is None:
    return torch.zeros(env.num_envs, device=env.device)
  palm_found = (palm_sensor.data.found > 0).any(dim=-1)
  distal_found = (distal_sensor.data.found > 0).any(dim=-1)
  return (~palm_found & distal_found).float()


class OrientationProgressReward(ManagerTermBase):
  """Rate (rad/s) at which the cube's orientation error toward the goal shrinks.

  Positive when the cube rotates toward the goal, negative when it rotates
  away, zero when it is held still. Since rewards are scaled by dt, the
  episode sum equals ``weight * total error reduction``. The step a new goal
  appears (or right after reset) yields 0, so the error jump from a goal
  switch is never rewarded or punished.
  """

  def __init__(self, cfg, env):
    super().__init__(env)
    self._command_name = cfg.params.get("command_name", "reorient_command")
    self._object_cfg = cfg.params.get("object_cfg", _DEFAULT_OBJECT_CFG)
    self._max_rate = float(cfg.params.get("max_rate", 4.0))
    self._prev_err = torch.zeros(env.num_envs, device=env.device)
    self._prev_goal = torch.zeros(env.num_envs, 4, device=env.device)
    self._valid = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

  def reset(self, env_ids=None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self._valid[env_ids] = False

  def __call__(self, env, **_params) -> torch.Tensor:
    obj: Entity = env.scene[self._object_cfg.name]
    goal_quat = env.command_manager.get_term(self._command_name).goal_quat
    err = quat_error_magnitude(obj.data.root_link_quat_w, goal_quat)
    same_goal = (goal_quat - self._prev_goal).abs().amax(dim=-1) < 1e-6
    rate = (self._prev_err - err) / env.step_dt
    rate = torch.where(self._valid & same_goal, rate, torch.zeros_like(rate))
    self._prev_err = err.detach().clone()
    self._prev_goal = goal_quat.detach().clone()
    self._valid[:] = True
    return rate.clamp(-self._max_rate, self._max_rate)


class TipSlidePenalty(ManagerTermBase):
  def __init__(self, cfg, env):
    super().__init__(env)
    robot_cfg = cfg.params.get("robot_cfg", _DEFAULT_ROBOT_CFG)
    object_cfg = cfg.params.get("object_cfg", _DEFAULT_OBJECT_CFG)
    sensor_cfg = cfg.params.get("sensor_cfg", SceneEntityCfg("tip_object_contact"))
    self._robot = env.scene[robot_cfg.name]
    self._object = env.scene[object_cfg.name]
    self._sensor = env.scene[sensor_cfg.name]
    self._threshold = cfg.params.get("contact_threshold", 0.0)
    self._binding = get_fingertip_contact_binding(env, robot_cfg, sensor_cfg)

  def __call__(self, env, **_params) -> torch.Tensor:
    tip_lin_vel = self._robot.data.site_lin_vel_w[:, self._binding.site_ids, :]
    obj_lin_vel = self._object.data.root_link_lin_vel_w.unsqueeze(1)
    rel_vel = torch.norm(tip_lin_vel - obj_lin_vel, dim=-1)
    data = self._sensor.data
    if data.found is not None:
      in_contact = self._binding.contact_mask(data.found > self._threshold)
    elif data.force is not None:
      in_contact = self._binding.contact_mask(
        torch.norm(data.force, dim=-1) > self._threshold
      )
    else:
      return torch.zeros(env.num_envs, device=env.device)
    return torch.sum(rel_vel * in_contact, dim=-1)


class TipContactReward(ManagerTermBase):
  """Fraction of fingertips touching the object, saturating at ``target_tips``.

  For a hand without abduction the palm only supports the cube; rotating it
  needs fingertips actively pushing on it. Saturating at ``target_tips``
  rewards a grasp without encouraging all five tips to clamp the cube still.
  """

  def __init__(self, cfg, env):
    super().__init__(env)
    robot_cfg = cfg.params.get("robot_cfg", _DEFAULT_ROBOT_CFG)
    sensor_cfg = cfg.params.get("sensor_cfg", SceneEntityCfg("tip_object_contact"))
    self._sensor = env.scene[sensor_cfg.name]
    self._target = float(cfg.params.get("target_tips", 2))
    self._binding = get_fingertip_contact_binding(env, robot_cfg, sensor_cfg)

  def __call__(self, env, **_params) -> torch.Tensor:
    data = self._sensor.data
    if data.found is not None:
      in_contact = self._binding.contact_mask(data.found > 0)
    elif data.force is not None:
      in_contact = self._binding.contact_mask(torch.norm(data.force, dim=-1) > 0.0)
    else:
      return torch.zeros(env.num_envs, device=env.device)
    count = in_contact.float().sum(dim=-1)
    return torch.clamp(count / self._target, max=1.0)


def site_object_proximity(
  env,
  robot_cfg: SceneEntityCfg,
  object_name: str = "object",
  surface_offset: float = 0.027,
  std: float = 0.02,
) -> torch.Tensor:
  """exp(-gap / std): 1.0 at the cube surface, decaying with distance.

  ``gap`` is the distance from the (single) site in ``robot_cfg`` to the cube
  center minus ``surface_offset`` (~cube half size), clamped at 0. Dense
  shaping for a link that never touches the cube by chance, so a sparse
  contact reward alone gives no gradient.
  """
  robot: Entity = env.scene[robot_cfg.name]
  site = robot.data.site_pos_w[:, robot_cfg.site_ids].reshape(env.num_envs, -1, 3)
  cube = env.scene[object_name].data.root_link_pos_w.unsqueeze(1)
  gap = (torch.norm(site - cube, dim=-1) - surface_offset).clamp(min=0.0)
  return torch.exp(-gap / std).mean(dim=-1)


class ObjectCenterReward(ManagerTermBase):
  """exp(-d / std), d = in-palm-plane distance of the cube from its spawn point.

  The spawn point (the object's default root position) is the "center" of
  the hand. Rotating the cube makes it drift (e.g. toward the pinky), and
  after a few turns it ends up at the edge of the palm; this pulls it back.
  The distance is measured in the palm frame with the palm-normal axis left
  out, so only the sideways position counts (the cube rests lower than it
  spawns). With ``success_window_only`` the reward is paid only once the
  turn is done: while the orientation is within the success threshold (the
  cube may still be off-center, which with the command's
  success_center_threshold blocks the success) or in the success window,
  i.e. "after the turn, bring the cube back to the middle".
  """

  def __init__(self, cfg, env):
    super().__init__(env)
    robot: Entity = env.scene[cfg.params.get("robot_name", "robot")]
    palm_ids, _ = robot.find_bodies(cfg.params.get("palm_body", ".*_palm_link"))
    if len(palm_ids) != 1:
      raise ValueError(f"ObjectCenterReward: expected one palm body, got {palm_ids}")
    self._robot = robot
    self._palm_id = palm_ids[0]
    self._object: Entity = env.scene[cfg.params.get("object_name", "object")]
    self._std = float(cfg.params.get("std", 0.02))
    self._window_only = bool(cfg.params.get("success_window_only", False))
    self._command_name = cfg.params.get("command_name", "reorient_command")
    # center_site (e.g. ".*_wrist_tag"): measure from that site instead of
    # the spawn point.
    site = cfg.params.get("center_site")
    self._tag_id = None
    if site is not None:
      site_ids, _ = robot.find_sites(site)
      if len(site_ids) != 1:
        raise ValueError(f"ObjectCenterReward: expected one site, got {site_ids}")
      self._tag_id = site_ids[0]
    plane = torch.ones(3, device=env.device)
    plane[int(cfg.params.get("normal_axis", 0))] = 0.0
    self._plane = plane

  def distance(self, env) -> torch.Tensor:
    """In-plane distance (m) of the cube from the center, palm frame."""
    palm_quat = self._robot.data.body_link_pose_w[:, self._palm_id, 3:7]
    if self._tag_id is not None:
      center_w = self._robot.data.site_pos_w[:, self._tag_id]
    else:
      center_w = self._object.data.default_root_state[:, :3] + env.scene.env_origins
    offset = quat_apply_inverse(palm_quat, self._object.data.root_link_pos_w - center_w)
    return torch.norm(offset * self._plane, dim=-1)

  def __call__(self, env, **_params) -> torch.Tensor:
    reward = torch.exp(-self.distance(env) / self._std)
    if self._window_only:
      cmd = env.command_manager.get_term(self._command_name)
      reward = reward * (cmd.in_success_window | cmd.within_threshold).float()
    return reward


def sensor_contact_found(env, sensor_name: str) -> torch.Tensor:
  """1.0 while any primary of contact sensor ``sensor_name`` touches its secondary.

  E.g. a sensor between the thumb links and the cube rewards keeping the
  thumb on the cube, which a policy with strong fingers otherwise skips.
  """
  found = env.scene[sensor_name].data.found
  return (found.reshape(env.num_envs, -1) > 0).any(dim=-1).float()


def hold_escalation_value(
  in_window: torch.Tensor,
  within_threshold: torch.Tensor,
  timer: torch.Tensor,
) -> torch.Tensor:
  return (in_window & within_threshold).float() * timer.float()


def hold_escalation(
  env,
  command_name: str = "reorient_command",
) -> torch.Tensor:
  """Time-escalating dense reward during SUCCESS_WINDOW.

  Uses ``reward_hold_counter_snapshot`` (captured before the goal-switch reset)
  so the final step before goal switch is not lost.
  """
  command = env.command_manager.get_term(command_name)
  return hold_escalation_value(
    command.in_success_window,
    command.within_threshold,
    command.reward_hold_counter_snapshot,
  )


def drop_penalty_sparse(
  env,
  term_name: str = "cube_drop",
) -> torch.Tensor:
  return env.termination_manager.get_term(term_name).float()


class ActionHighFreqPenalty(ManagerTermBase):
  def __init__(self, cfg, env):
    super().__init__(env)
    self._c1: torch.Tensor | None = None
    self._c2: torch.Tensor | None = None
    self._age: torch.Tensor | None = None

  def reset(self, env_ids=None) -> None:
    if self._c1 is None:
      return
    if env_ids is None:
      self._c1.zero_()
      self._c2.zero_()
      self._age.zero_()
    else:
      self._c1[env_ids] = 0.0
      self._c2[env_ids] = 0.0
      self._age[env_ids] = 0

  def __call__(self, env) -> torch.Tensor:
    c = env.action_manager.get_term("joint_pos").processed_action
    if self._c1 is None:
      self._c1 = torch.zeros_like(c)
      self._c2 = torch.zeros_like(c)
      self._age = torch.zeros(c.shape[0], dtype=torch.long, device=c.device)
    jerk = c - 2.0 * self._c1 + self._c2
    penalty = torch.sum(torch.square(jerk), dim=-1)
    penalty = torch.where(self._age >= 2, penalty, torch.zeros_like(penalty))
    self._c2 = self._c1
    self._c1 = c.clone()
    self._age = self._age + 1
    return penalty
