"""Wheel clearance and support milestones for the visual ascent courses."""
import torch

from go2w_supermimic.core.rolling_rewards import wheel_geometry
from go2w_supermimic.core.world_model import LEG_POS
from go2w_supermimic.core.wheel_terrain_rewards import yaw_frame_points
from go2w_supermimic.robot.config import WHEEL_GEOM_NAMES
from .config import PLATFORM_EDGE, VISION_PLATFORM_HEIGHTS, VISION_STEP_HEIGHTS
from .depth import quat_matrix
from .rewards import straight_traversal

RISERS = 5
# Four wheel-lift scores, two axle-support scores and four arrival flags per riser.
CLIMB_SCORE_DIM = 6 * RISERS
CLIMB_PROGRESS_DIM = 10 * RISERS


def cylinder_half_extent(axis_component, radius, half_width):
  radial = (1. - axis_component.square()).clamp_min(1e-8).sqrt()
  return radius * radial + half_width * axis_component.abs()


class ClimbCourse:
  def __init__(self, terrain):
    generator = terrain.cfg.terrain_generator
    names = tuple(generator.sub_terrains)
    columns = [names.index(kind) for kind in ("up", "platform") if kind in names]
    self.origins = terrain.terrain_origins[:, columns].contiguous()
    self.has_stairs = "up" in names
    self.half_width = generator.size[1] / 2
    self.stair_tread = generator.sub_terrains["up"].stair_tread if self.has_stairs else .30

  def at(self, pose):
    # Fix the tile at the start of an imagined rollout.
    column = (pose[:, 1:2] - self.origins[0, :, 1]).abs().argmin(dim=1)
    row = (pose[:, :1] - self.origins[:, 0, 0]).abs().argmin(dim=1)
    origin = self.origins[row, column]
    on_tile = (pose[:, 1] - origin[:, 1]).abs() < self.half_width
    riser = torch.arange(RISERS, device=pose.device)
    step_sizes = pose.new_tensor(VISION_STEP_HEIGHTS)[row.clamp_max(len(VISION_STEP_HEIGHTS) - 1)]
    platform_height = pose.new_tensor(VISION_PLATFORM_HEIGHTS)[row]
    stairs = (column == 0) & self.has_stairs
    edge = torch.where(stairs[:, None], 1. + self.stair_tread * riser, PLATFORM_EDGE)
    top = torch.where(stairs[:, None], step_sizes[:, None] * (riser + 1),
                      platform_height[:, None])
    enabled = on_tile[:, None] & (stairs[:, None] | (riser == 0))
    return origin, edge, top, torch.where(stairs, step_sizes, platform_height), enabled


def climb_approach(course, pose, command):
  origin, _, _, _, enabled = course
  aligned = straight_traversal(command) & (pose[:, 2].cos() > .5)
  in_lane = (pose[:, 1] - origin[:, 1]).abs() < 2.5
  return enabled & (aligned & in_lane)[:, None]


def leading_edge_distance(course, wheel_centres, extent_x, command):
  origin, edge, _, _, _ = course
  direction = command[:, 0].sign()
  signed_x = (wheel_centres[:, :, 0] - origin[:, 0:1]) * direction[:, None]
  centre_distance = signed_x[:, :, None] - edge[:, None, :]
  return centre_distance, centre_distance + extent_x[:, :, None]


def climb_approach_seed(course, pose, wheel_centres, extent_x, command, best):
  """Select early, still-actionable approaches to difficult ascending edges."""
  _, edge_distance = leading_edge_distance(course, wheel_centres, extent_x, command)
  reached = best.reshape(-1, 10, RISERS)[:, 6:].bool()
  front = torch.arange(4, device=pose.device) < 2
  leading = (command[:, 0:1] > 0) == front[None, :]
  active = climb_approach(course, pose, command) & (course[3][:, None] >= .20 - 1e-6)
  approaching = (edge_distance >= -.32) & (edge_distance <= -.04) & ~reached
  return (approaching & active[:, None, :] & leading[:, :, None]).any(dim=(1, 2))


def climb_progress(course, pose, wheel_centres, extent_x, extent_z, contacts, command, previous,
                   base_z, gravity, upright_std):
  """Return best lift per wheel and support per axle for each riser."""
  origin, _, top, rise, _ = course
  forward = command[:, 0] > 0
  wheel_bottom = wheel_centres[:, :, 2] - extent_z - origin[:, 2:3]
  distance, leading_edge = leading_edge_distance(course, wheel_centres, extent_x, command)
  bottom = wheel_bottom[:, :, None]
  height = top[:, None, :]
  # Use the front of the cylinder in the direction of travel. Centre-based
  # gating would leave several centimetres of post-impact lift eligible.
  approach = ((leading_edge + .25) / .12).clamp(0., 1.)
  lift = ((bottom - height + rise[:, None, None]) / rise[:, None, None]).clamp(0., 1.)
  lift = lift * approach
  over_edge = ((distance - .025) / .08).clamp(0., 1.)
  at_surface = (1. - (bottom - height).abs() / .075).clamp(0., 1.)
  support = over_edge * at_surface * contacts[:, :, None]

  def axle_pair(values):
    front, rear = values[:, :2].amin(dim=1), values[:, 2:].amin(dim=1)
    return torch.where(forward[:, None], front, rear), torch.where(forward[:, None], rear, front)

  lead_support, trail_support = axle_pair(support)
  active = climb_approach(course, pose, command)
  progress = previous.reshape(-1, 10, RISERS)
  old_lift = progress[:, :4]
  old_lead_support, old_trail_support = progress[:, 4:6].unbind(dim=1)
  reached = progress[:, 6:].bool() | (active[:, None, :] & (leading_edge >= 0.))

  def best(old, candidate, eligible):
    return torch.maximum(old, torch.where(eligible, torch.nan_to_num(candidate), 0.))

  lead_support = best(old_lead_support, .6 * lead_support, active)
  # Keep the trailing axle gated on leading-wheel support, but lock each
  # wheel's anticipatory reward only when that wheel first reaches the face.
  trail_gate = ((lead_support / .6 - .35) / .40).clamp(0., 1.)
  front_wheels = torch.arange(4, device=pose.device) < 2
  leading_wheels = forward[:, None, None] == front_wheels[None, :, None]
  lift_weight = torch.where(leading_wheels, .20, .25 * trail_gate[:, None, :])
  reached_lead = (reached & leading_wheels).any(dim=1)
  # High platforms require the trailing wheels to push the body up as the
  # leading pair clears the face. Stair risers top out at 25 cm.
  high = ((rise - .25) / .10).clamp(0., 1.)[:, None]
  rear_floor = (1. - bottom.abs() / .07).clamp(0., 1.)
  rear_floor = rear_floor * ((-.03 - leading_edge) / .10).clamp(0., 1.) * contacts[:, :, None]
  rear_floor = torch.where(leading_wheels, 0., rear_floor).amax(dim=1)
  paired_lift, _ = axle_pair(lift)
  body_rise = (base_z - origin[:, 2] - .38).clamp_min(0.)[:, None]
  body_fraction = (body_rise / (.45 * rise[:, None])).clamp(0., 1.)
  coupled = torch.minimum(paired_lift, body_fraction) * rear_floor * ~reached_lead
  combined = .05 * lift + .15 * coupled[:, None, :]
  leader_gate = high[:, None, :] * leading_wheels
  lift = (1. - leader_gate) * (lift_weight * lift) + leader_gate * combined
  lift = best(old_lift, lift, active[:, None, :] & ~reached)

  closest_lead = torch.where(leading_wheels, leading_edge, -torch.inf).amax(dim=1)
  near = ((closest_lead + .45) / .20).clamp(0., 1.)
  near = near * ((.45 - closest_lead) / .15).clamp(0., 1.)
  phase = (high * near * rear_floor * active).amax(dim=1)
  allowance = phase * rise.new_tensor(.72)
  # Permit nose-up motion, while preserving the flat-ground pitch response,
  # roll penalty and the separate termination for falling.
  nose_up = (-gravity[:, 0]).clamp_min(0.)
  excess = (nose_up - allowance).clamp_min(0.)
  raw_error = gravity[:, :2].square().sum(dim=1)
  relaxed_error = (raw_error - nose_up.square() + excess.square()).clamp_min(0.)
  relief = torch.exp(-relaxed_error / upright_std**2) - torch.exp(-raw_error / upright_std**2)
  trail_support = best(old_trail_support, .75 * trail_support * trail_gate, active)
  return torch.cat((lift.flatten(1), lead_support, trail_support,
                    reached.to(previous.dtype).flatten(1)), dim=1), relief


def climb_increment(best, previous):
  return (best[:, :CLIMB_SCORE_DIM] - previous[:, :CLIMB_SCORE_DIM]).sum(dim=1)


def imagined_wheels(state, pose, field, default_q):
  point, extent_z = wheel_geometry(state, default_q)
  point = yaw_frame_points(state, point)
  x, y, z = point.unbind(dim=-1)
  c, s = pose[:, 2:3].cos(), pose[:, 2:3].sin()
  height = state[:, :1] + field.sample(pose[:, :2])[:, None]
  centres = torch.stack((pose[:, 0:1] + c * x - s * y,
                         pose[:, 1:2] + s * x + c * y, height + z), dim=-1)
  hip = (state[:, LEG_POS] + default_q)[:, ::3]
  axle = torch.stack((torch.zeros_like(hip), hip.cos(), hip.sin()), dim=-1)
  axle_x, axle_y, _ = yaw_frame_points(state, axle).unbind(dim=-1)
  extent_x = cylinder_half_extent(c * axle_x - s * axle_y, .086, .026)
  return centres, extent_x, extent_z


def reset_climb_progress(env, env_ids):
  if not hasattr(env, "_vision_climb_best"):
    env._vision_climb_best = torch.zeros(env.num_envs, CLIMB_PROGRESS_DIM, device=env.device)
    env._vision_climb_approach = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  env._vision_climb_best[env_ids] = 0.
  env._vision_climb_approach[env_ids] = False


def ascent_rewards(env):
  if getattr(env, "_vision_ascent_tick", -1) == env.common_step_counter:
    return env._vision_ascent_rewards
  bridge = env._go2w_posture_bridge
  if not hasattr(env, "_vision_climb_wheels"):
    ids, _ = bridge.robot.find_geoms(WHEEL_GEOM_NAMES, preserve_order=True)
    sizes = env.sim.model.geom_size
    sizes = sizes[0] if sizes.ndim == 3 else sizes
    env._vision_climb_wheels = (ids, sizes[bridge.geoms, :2])
  ids, sizes = env._vision_climb_wheels
  d = bridge.robot.data
  centres = d.geom_pos_w[:, ids]
  axle = quat_matrix(d.geom_quat_w[:, ids].reshape(-1, 4))[:, :, 2].reshape(-1, 4, 3)
  extent_x = cylinder_half_extent(axle[:, :, 0], sizes[:, 0], sizes[:, 1])
  extent_z = cylinder_half_extent(axle[:, :, 2], sizes[:, 0], sizes[:, 1])
  pose = bridge.pose()
  command = env.command_manager.get_command("twist")
  previous = env._vision_climb_best
  course = bridge.field.climb_course.at(pose)
  best, relief = climb_progress(
    course, pose, centres, extent_x, extent_z, bridge.contacts()[:, :4], command, previous,
    d.root_link_pos_w[:, 2], d.projected_gravity_b, env.cfg.rewards["upright"].params["std"]
  )
  reward = climb_increment(best, previous) / env.step_dt
  previous.copy_(best)
  env._vision_climb_approach.copy_(climb_approach_seed(course, pose, centres, extent_x, command, best))
  env._vision_ascent_rewards = (reward, relief)
  env._vision_ascent_tick = env.common_step_counter
  return env._vision_ascent_rewards


def env_climb_reward(env):
  return ascent_rewards(env)[0]


def env_ascent_pitch_relief(env):
  return ascent_rewards(env)[1]
