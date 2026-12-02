"""Reward for maintaining the commanded direction while approaching a high platform."""
import torch


def straight_traversal(command):
  return (command[:, 0].abs() > .1) & (command[:, 1:].abs().amax(dim=1) < .05)


def platform_retreat_cost(pose, velocity, command, platform_origins):
  # Platform tiles share one y coordinate. Select the nearest row by x.
  row = (pose[:, :1] - platform_origins[:, 0]).abs().argmin(dim=1)
  offset = pose[:, :2] - platform_origins[row, :2]
  near_face = ((2.35 - offset[:, 0].abs()) / .35).clamp(0., 1.)
  in_lane = (offset[:, 1].abs() < 3.) & straight_traversal(command)
  yaw = pose[:, 2]
  world_vx = yaw.cos() * velocity[:, 0] - yaw.sin() * velocity[:, 1]
  direction = command[:, 0].sign()
  heading_cost = .5 * (1. - yaw.cos())
  retreat = (-world_vx * direction).clamp(0., 1.)
  return near_face * in_lane * (heading_cost + retreat)


def platform_origins(terrain):
  names = tuple(terrain.cfg.terrain_generator.sub_terrains)
  return terrain.terrain_origins[:, names.index("platform")]


def env_platform_retreat_cost(env):
  robot = env.scene["robot"].data
  pose = torch.cat((robot.root_link_pos_w[:, :2], robot.heading_w[:, None]), dim=1)
  command = env.command_manager.get_command("twist")
  return platform_retreat_cost(
    pose, robot.root_link_lin_vel_b, command, platform_origins(env.scene.terrain)
  )
