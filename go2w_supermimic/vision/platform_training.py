"""Initial heights and held straight commands for visual platform ascent."""
import torch
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommandCfg

from .config import VISION_KINDS, VISION_PLATFORM_HEIGHTS

PLATFORM_SPEED = (.50, 1.00)
PLATFORM_HEIGHT_FRACTIONS = ((.30, .20), (.35, .40), (.40, .40))


def configure_platform_training(cfg):
  generator = cfg.scene.terrain.terrain_generator
  platform = generator.sub_terrains["platform"]
  platform.proportion = 1.
  generator.sub_terrains = {"platform": platform}
  cfg.commands["twist"] = UniformVelocityCommandCfg(
    entity_name="robot", heading_command=False,
    resampling_time_range=(cfg.episode_length_s + 1., cfg.episode_length_s + 1.),
    ranges=UniformVelocityCommandCfg.Ranges(
      lin_vel_x=PLATFORM_SPEED, lin_vel_y=(0., 0.), ang_vel_z=(0., 0.),
    ),
  )


def assign_platform_levels(env):
  terrain = env.scene.terrain
  ids = torch.randperm(env.num_envs, device=env.device)
  previous = 0
  cumulative = 0.
  for height, fraction in PLATFORM_HEIGHT_FRACTIONS:
    cumulative += fraction
    end = round(cumulative * env.num_envs)
    terrain.terrain_levels[ids[previous:end]] = VISION_PLATFORM_HEIGHTS.index(height)
    previous = end
  terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]


MIXED_TERRAIN_PROPORTIONS = {
  "flat": .20, "up": .08, "down": .04, "platform": .60,
  "slope": .02, "rubble": .02, "platform_down": .04,
}
PINNED_HEIGHTS = (.35, .40)
PINNED_FRACTION_PER_HEIGHT = .15


def configure_mixed_platform_training(cfg):
  generator = cfg.scene.terrain.terrain_generator
  for kind, fraction in MIXED_TERRAIN_PROPORTIONS.items():
    generator.sub_terrains[kind].proportion = fraction
  cfg.commands["twist"].forward_course_kind = "platform"
  cfg.commands["twist"].forward_course_speed = PLATFORM_SPEED


def reserve_mixed_platform_levels(env):
  # Stable slot indices also identify the pinned environments after resume.
  terrain = env.scene.terrain
  ids = (terrain.terrain_types == VISION_KINDS.index("platform")).nonzero().flatten()
  count = round(len(ids) * PINNED_FRACTION_PER_HEIGHT)
  env._vision_pinned_ascent = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  for index, height in enumerate(PINNED_HEIGHTS):
    selected = ids[index * count:(index + 1) * count]
    terrain.terrain_levels[selected] = VISION_PLATFORM_HEIGHTS.index(height)
    env._vision_pinned_ascent[selected] = True
  terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
  print(f"Mixed training: held {count} ascent environments each at 35 and 40 cm", flush=True)
