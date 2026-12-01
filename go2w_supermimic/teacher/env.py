"""SuperMimic height-map teacher environments for Go2W."""
from dataclasses import dataclass
import math

import mujoco
import numpy as np
import torch
from mjlab.managers import CurriculumTermCfg, RewardTermCfg, TerminationTermCfg
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand, UniformVelocityCommandCfg
from mjlab.terrains import TerrainGeneratorCfg
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput

from go2w_supermimic.env.flat import go2w_velocity_flat_env_cfg
from go2w_supermimic.env.terrain import CourseCfg, go2w_velocity_terrain_env_cfg
from go2w_supermimic.vision.terrain import HighPlatformCfg, PLATFORM_HEIGHTS
from .platform import APPROACH, FORWARD_RANGE, MANEUVER_LIMITS, approach_command, gap_lane_cost

GAP_WIDTHS = (.10, .16, .22, .28, .34, .40)


def on_obstacle(env):
  return env.scene.terrain.terrain_types == 1


class TeacherVelocityCommand(UniformVelocityCommand):
  def _resample_command(self, env_ids):
    super()._resample_command(env_ids)
    ids = env_ids[on_obstacle(self._env)[env_ids]]
    # Include single-axis commands as well as combined motion.
    single_axis = torch.rand(len(env_ids), device=self.device) < .5
    single_ids = env_ids[single_axis]
    axes = torch.randint(3, (len(single_ids), 1), device=self.device)
    command = self.vel_command_b[single_ids]
    self.vel_command_b[single_ids] = torch.zeros_like(command).scatter_(
      1, axes, command.gather(1, axes)
    )
    self.time_left[ids] = self._env.cfg.episode_length_s + 1.
    choose = torch.rand(len(ids), device=self.device) < .8
    maneuver = ids[~choose]
    forward_only = approach_command(self.vel_command_b[maneuver])
    self.vel_command_b[maneuver[forward_only], 0] *= -1.
    ids = ids[choose]
    self.is_standing_env[ids] = False
    self.vel_command_b[ids, 0] = torch.empty(len(ids), device=self.device).uniform_(*FORWARD_RANGE)
    self.vel_command_b[ids, 1:] = 0.


@dataclass
class TeacherVelocityCommandCfg(UniformVelocityCommandCfg):
  def build(self, env):
    return TeacherVelocityCommand(self, env)


@dataclass
class GapCourseCfg(SubTerrainCfg):
  kind: str = "gap"

  def function(self, difficulty, spec, rng):
    width = GAP_WIDTHS[round(difficulty * 5)]
    length, span = self.size
    start = length / 2 + APPROACH
    end = start + width
    terrain = spec.body("terrain")
    geometry = []
    for left, right, top in ((0., start, 0.), (start, end, -.9), (end, length, 0.)):
      geom = terrain.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=((left + right) / 2, span / 2, top - .1),
        size=((right - left) / 2, span / 2, .1),
      )
      geometry.append(TerrainGeometry(geom=geom, color=(.44, .43, .37, 1.)))
    return TerrainOutput(np.array([length / 2, span / 2, 0.]), geometry)


def course_state(env):
  robot = env.scene["robot"].data
  offset = robot.root_link_pos_w - env.scene.env_origins
  return robot, offset


def traversal_envs(env):
  return on_obstacle(env) & approach_command(env.command_manager.get_command("twist"))


def crossed(env, task, fixed_level=None):
  robot, offset = course_state(env)
  terrain = env.scene.terrain
  sizes = PLATFORM_HEIGHTS if task == "platform" else GAP_WIDTHS
  size = offset.new_tensor(sizes)[terrain.terrain_levels if fixed_level is None else fixed_level]
  edge = APPROACH if task == "platform" else APPROACH + size
  landing = size if task == "platform" else 0.
  upright = robot.projected_gravity_b[:, 2] < -.9
  sensor = env.scene["wheel_ground_contact"]
  contacts = sensor.data.found.reshape(env.num_envs, -1) > 0
  names = [name.split("/")[-1] for name in sensor.primary_names]
  front = [names.index(name) for name in ("FL_wheel_link", "FR_wheel_link")]
  rear = [names.index(name) for name in ("RL_wheel_link", "RR_wheel_link")]
  supported = contacts[:, front].any(dim=1) & contacts[:, rear].any(dim=1)
  return traversal_envs(env) & (offset[:, 0] > edge + .65) & (offset[:, 1].abs() < 1.) & (
    (offset[:, 2] - landing > .20) & (offset[:, 2] - landing < .65) & upright & supported
  )


def failed(env):
  robot, offset = course_state(env)
  fallen = (offset[:, 2] < .10) | (
    robot.projected_gravity_b[:, 2] > -math.cos(math.radians(70))
  )
  off_course = (offset[:, 1].abs() > 1.5) | (offset[:, 0] < -1.)
  return fallen | (traversal_envs(env) & off_course)


def flat_exit(env):
  _, offset = course_state(env)
  return ~traversal_envs(env) & (offset[:, :2].abs().amax(dim=1) > 7.)


def platform_exit(env, fixed_level=None):
  # Record the first complete landing, then let the robot continue across the top.
  collected = getattr(env, "_platform_crossed", None)
  if collected is None:
    collected = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
    env._platform_crossed = collected
  collected &= env.episode_length_buf > 1
  collected |= crossed(env, "platform", fixed_level)
  _, offset = course_state(env)
  return traversal_envs(env) & (offset[:, 0] > 7.)


def gap_lane_deviation(env):
  robot, offset = course_state(env)
  return gap_lane_cost(offset[:, 1], robot.heading_w, traversal_envs(env))


def teacher_obstacle_progress(env):
  from go2w_supermimic.core.obstacle_rewards import obstacle_progress

  bridge = env._go2w_posture_bridge
  state = bridge.state()
  command = env.command_manager.get_command("twist")
  return obstacle_progress(state, command, bridge.field.scan(state, bridge.pose()))


def obstacle_levels(env, env_ids, task):
  terrain = env.scene.terrain
  env_ids = env_ids[traversal_envs(env)[env_ids]]
  active = env.episode_length_buf[env_ids] > 0
  if task == "platform":
    crossed_course = getattr(env, "_platform_crossed",
                             torch.zeros_like(terrain.terrain_levels, dtype=torch.bool))
  else:
    crossed_course = crossed(env, task)
  success = active & crossed_course[env_ids] & ~failed(env)[env_ids]
  # Give recently promoted environments several attempts at the new size.
  if not hasattr(env, "_teacher_failure_streak"):
    env._teacher_failure_streak = torch.zeros_like(terrain.terrain_levels)
  streak = env._teacher_failure_streak[env_ids]
  streak = torch.where(active, torch.where(success, 0, streak + 1), streak)
  demote = active & ~success & (streak >= 4)
  env._teacher_failure_streak[env_ids] = torch.where(demote, 0, streak)
  levels = (terrain.terrain_levels[env_ids] + success.long() - demote.long()).clamp(0, 5)
  terrain.terrain_levels[env_ids] = levels
  terrain.env_origins[env_ids] = terrain.terrain_origins[levels, terrain.terrain_types[env_ids]]
  return {"level": levels.float().sum() / max(len(env_ids), 1), "success": success.float().sum() / active.sum().clamp_min(1)}


def teacher_env_cfg(task, num_envs, seed, level=None, history=5):
  if task not in ("platform", "gap"):
    raise ValueError(f"Unknown Teacher task: {task}")
  cfg = go2w_velocity_terrain_env_cfg(revision=7, history=history)
  course = HighPlatformCfg(bidirectional=True) if task == "platform" else GapCourseCfg()
  course.proportion = .7
  flat = CourseCfg(kind="flat", bidirectional=True, proportion=.3)
  cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
    seed=seed, size=(16., 16.), num_rows=6, curriculum=True,
    color_scheme="none", sub_terrains={"flat": flat, task: course},
  )
  cfg.scene.terrain.max_init_terrain_level = 0
  if level is not None:
    cfg.scene.terrain.terrain_generator.num_rows = 1
    cfg.scene.terrain.terrain_generator.difficulty_range = (level / 5, level / 5)
  cfg.episode_length_s = 12.
  flat_command = go2w_velocity_flat_env_cfg().commands["twist"]
  vx, vy, yaw = MANEUVER_LIMITS
  flat_command.ranges.lin_vel_x = (-vx, vx)
  flat_command.ranges.lin_vel_y = (-vy, vy)
  flat_command.ranges.ang_vel_z = (-yaw, yaw)
  cfg.commands["twist"] = TeacherVelocityCommandCfg(**vars(flat_command))
  # Match the v7 vision policy's dense locomotion and posture rewards.
  cfg.rewards["obstacle_progress"].func = teacher_obstacle_progress
  cfg.rewards["terminated"].func = failed
  if task == "gap":
    cfg.rewards["gap_lane_deviation"] = RewardTermCfg(func=gap_lane_deviation, weight=-.5)
  cfg.terminations = {
    "time_out": cfg.terminations["time_out"],
    "flat_exit": TerminationTermCfg(func=flat_exit, time_out=True),
    "failure": TerminationTermCfg(func=failed),
  }
  if task == "platform":
    cfg.terminations["platform_exit"] = TerminationTermCfg(
      func=platform_exit, params={"fixed_level": level}, time_out=True
    )
  else:
    success_params = {"task": task, "fixed_level": level}
    cfg.terminations["success"] = TerminationTermCfg(func=crossed, params=success_params)
    cfg.rewards["course_success"] = RewardTermCfg(func=crossed, weight=100., params=success_params)
  cfg.curriculum = ({"obstacle": CurriculumTermCfg(func=obstacle_levels, params={"task": task})}
                    if level is None else {})

  # Keep the same action units for all experts so a Student can use all labels.
  cfg.actions["joint_pos"].scale = {".*_hip_joint": .25, ".*_thigh_joint": .6, ".*_calf_joint": .8}
  cfg.actions["wheel_vel"].scale = 35.
  cfg.scene.num_envs = num_envs
  cfg.seed = seed
  return cfg
