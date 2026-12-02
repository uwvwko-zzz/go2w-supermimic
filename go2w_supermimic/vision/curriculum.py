"""Vision courses: stairs and independently graded high-platform landings.

All buffers are training-only metadata, never actor observations.
"""
import torch
from .config import (
  VISION_KINDS as KINDS, VISION_LEVELS, VISION_LEVEL_COUNTS,
  VISION_PLATFORM_HEIGHTS, VISION_STEP_HEIGHTS,
)
from .rewards import straight_traversal

PLATFORM_UP = KINDS.index("platform")
PLATFORM_DOWN = KINDS.index('platform_down')
PLATFORM_LANDING_X = 2.3
MIN_ITERATIONS = (0, 3000, 8000, 15000, 22000)


def buffers(env):
  if not hasattr(env, '_stair_stats'):
    env._stair_stats = torch.zeros(len(KINDS), VISION_LEVELS, 4, device=env.device)  # trials, pass, fall, stuck
    env._stair_stall_time = torch.zeros(env.num_envs, device=env.device)
    env._stair_stuck = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  return env._stair_stats


def stair_pass(offset, gravity, level, up):
  """Require body/rear clearance of the last riser, correct landing height and stability."""
  heights = offset.new_tensor(VISION_STEP_HEIGHTS)[level.clamp_max(len(VISION_STEP_HEIGHTS) - 1)]
  expected = torch.where(up, 5 * heights, -5 * heights)
  return ((offset[:, 0].abs() > 2.8) & (offset[:, 1].abs() < 2.5)
          & (offset[:, 2] > expected + .20) & (offset[:, 2] < expected + .60)
          & (gravity[:, :2].norm(dim=-1) < .4))


def platform_descent_pass(offset, gravity, heading, height, command, axle_contact, velocity_x):
  direction = command[:, 0].sign()
  landing_height = offset[:, 2] + height
  return ((offset[:, 0] * direction > PLATFORM_LANDING_X)
          & (offset[:, 1].abs() < 2.5)
          & (landing_height > .20) & (landing_height < .60)
          & (gravity[:, 2] < -.9) & (heading.cos() > .5)
          & straight_traversal(command) & axle_contact
          & (velocity_x * direction > .1))


def platform_pass(offset, gravity, heading, height, command, contact):
  return ((offset[:, 0] * command[:, 0].sign() > 2.3) & straight_traversal(command)
          & (heading.cos() > .5) & (offset[:, 1].abs() < 2.5)
          & (offset[:, 2] > height + .20) & (offset[:, 2] < height + .60)
          & (gravity[:, :2].norm(dim=-1) < .4) & contact)


def wheel_support(env, env_ids=slice(None)):
  sensor = env.scene['wheel_ground_contact']
  found = sensor.data.found[env_ids].flatten(1).gt(0)
  names = [name.split('/')[-1] for name in sensor.primary_names]
  front = [names.index(name) for name in ('FL_wheel_link', 'FR_wheel_link')]
  rear = [names.index(name) for name in ('RL_wheel_link', 'RR_wheel_link')]
  return found.sum(-1) >= 2, found[:, front].any(-1) & found[:, rear].any(-1)


def record_platform_pass(env):
  """Observe successful landings without cutting the episode short."""
  terrain = env.scene.terrain
  robot = env.scene['robot'].data
  offset = robot.root_link_pos_w - env.scene.env_origins
  height = offset.new_tensor(VISION_PLATFORM_HEIGHTS)[terrain.terrain_levels]
  command = env.command_manager.get_command('twist')
  _, axle_contact = wheel_support(env)
  passed = platform_pass(offset, robot.projected_gravity_b, robot.heading_w,
                         height, command, axle_contact)
  if tuple(terrain.cfg.terrain_generator.sub_terrains) != ("platform",):
    passed &= terrain.terrain_types == PLATFORM_UP
  if not hasattr(env, '_platform_passed'):
    env._platform_passed = torch.zeros_like(passed)
  env._platform_passed |= passed
  return torch.zeros_like(passed)


def curriculum(env, env_ids):
  stats = buffers(env)
  terrain = env.scene.terrain
  d = env.scene['robot'].data
  offset = d.root_link_pos_w[env_ids] - env.scene.env_origins[env_ids]
  levels = terrain.terrain_levels[env_ids].clone()
  terrain_columns = terrain.terrain_types[env_ids]
  platform_only = tuple(terrain.cfg.terrain_generator.sub_terrains) == ("platform",)
  types = torch.full_like(terrain_columns, KINDS.index("platform")) if platform_only else terrain_columns
  stairs = (types == 1) | (types == 2)
  active = env.episode_length_buf[env_ids] > 0
  fallen = env.termination_manager.terminated[env_ids]
  success = (offset[:, 0].abs() > 5.4) & (offset[:, 1].abs() < 6.5)
  top = stair_pass(offset, d.projected_gravity_b[env_ids], levels, types == 1)
  # Landing contacts rule out simply jumping through the clearance test.
  contact, axle_contact = wheel_support(env, env_ids)
  height = offset.new_tensor(VISION_PLATFORM_HEIGHTS)[levels]
  command = env.command_manager.get_command('twist')[env_ids]
  traversal = straight_traversal(command)
  climbed = platform_pass(offset, d.projected_gravity_b[env_ids],
                          d.heading_w[env_ids], height, command, contact)
  success = torch.where(stairs, top & contact, success)
  success = torch.where(types == 3, climbed, success)
  descent = platform_descent_pass(offset, d.projected_gravity_b[env_ids],
                                 d.heading_w[env_ids], height, command, axle_contact,
                                 d.root_link_lin_vel_w[env_ids, 0])
  success = torch.where(types == PLATFORM_DOWN, descent, success) & active & ~fallen
  trials = (~(stairs | (types == 3) | (types == PLATFORM_DOWN)) | traversal) & active & ((env.episode_length_buf[env_ids] * env.step_dt >= 5.) | fallen)
  pinned = getattr(env, "_vision_pinned_ascent", None)
  dedicated = (types == PLATFORM_UP) if (platform_only or pinned is not None) else torch.zeros_like(active)
  trials = torch.where(dedicated, active & traversal, trials)
  if hasattr(env, '_platform_passed'):
    success = torch.where(dedicated, env._platform_passed[env_ids] & active, success)
    env._platform_passed[env_ids] = False
  values = torch.stack((trials, success & trials, fallen & trials,
                        env._stair_stuck[env_ids] & trials), -1).float()
  stats.view(-1, 4).index_add_(0, types * VISION_LEVELS + levels, values)
  caps = types.new_tensor([VISION_LEVEL_COUNTS[name] - 1 for name in KINDS])[types]
  next_levels = (levels + success.long() - (active & fallen).long()).clamp_min(0)
  next_levels = torch.where(dedicated, levels + (success & trials).long(), next_levels)
  if pinned is not None:
    next_levels = torch.where(pinned[env_ids], levels, next_levels)
  terrain.terrain_levels[env_ids] = torch.minimum(next_levels, caps)
  terrain.env_origins[env_ids] = terrain.terrain_origins[terrain.terrain_levels[env_ids], terrain_columns]
  env._stair_stall_time[env_ids] = 0
  env._stair_stuck[env_ids] = False
  return terrain.terrain_levels.float().mean()


def next_stage(stage, iteration, stats, velocity_mae):
  """Minimum age AND sufficient actual stair passes, never time alone."""
  if stage >= 4 or iteration < MIN_ITERATIONS[stage + 1]:
    return stage
  # Stage increases require success at 4, 8, 12, then 16 cm respectively.
  trials, passed = stats[1, stage + 1, :2]
  accurate = max(velocity_mae[:2]) < .18 and velocity_mae[2] < .30
  return stage + int(trials >= 64 and passed / max(trials, 1) >= .60 and accurate)


def summary(env):
  stats = buffers(env).detach().cpu().tolist()
  terrain = env.scene.terrain
  levels, types = terrain.terrain_levels, terrain.terrain_types
  if tuple(terrain.cfg.terrain_generator.sub_terrains) == ("platform",):
    types = torch.full_like(types, KINDS.index("platform"))
  result = {}
  for i, name in enumerate(KINDS):
    selected = levels[types == i]
    count = VISION_LEVEL_COUNTS[name]
    result[name] = dict(level_counts=torch.bincount(selected, minlength=count).cpu().tolist(),
                       episodes_by_level=stats[i][:count])
  return result
