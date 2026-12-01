"""Command and landing terms shared by Teacher simulation and imagination."""
import torch

APPROACH = 1.5
FORWARD_RANGE = (.35, 2.0)
MANEUVER_LIMITS = (2.0, 1.0, 1.0)


def approach_command(command):
  return (command[:, 0] >= FORWARD_RANGE[0]) & (command[:, 1:] == 0).all(dim=1)


def gap_lane_cost(lateral_offset, yaw, traverse):
  return (lateral_offset.clamp(-1.5, 1.5).square() + 1. - yaw.cos()) * traverse


def landing_probability(offset, edge, height, gravity_z, contact_logits):
  """Smooth approximation of the course success termination in MuJoCo."""
  x, y, z = offset.unbind(1)
  beyond_edge = torch.sigmoid((x - edge - .65) / .045)
  centered = torch.sigmoid((1. - y.abs()) / .08)
  upright = torch.sigmoid((-gravity_z - .9) / .025)
  height_ok = torch.sigmoid((z - height - .20) / .04)
  height_ok = height_ok * torch.sigmoid((height + .65 - z) / .04)
  # Contact head order is FL, FR, RL, RR. A landed robot needs both axles.
  no_contact = (-contact_logits).sigmoid()
  front = 1. - no_contact[:, :2].prod(dim=1)
  rear = 1. - no_contact[:, 2:].prod(dim=1)
  return beyond_edge * centered * upright * height_ok * front * rear
