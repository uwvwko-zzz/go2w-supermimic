"""Initialize the revised visual terrain curriculum from a source checkpoint."""
import torch

from .config import VISION_KINDS, VISION_LEVEL_COUNTS, VISION_PLATFORM_HEIGHTS, VISION_STEP_HEIGHTS

SOURCE_CONTRACT = "vision-platform60-stairs25-descent-slope20-v4"
SAME_HEIGHT_CONTRACTS = (
  "vision-platform5cm-stairs25-climb-progress-v6",
  "vision-platform5cm-stairs25-precontact-v7",
  "vision-platform5cm-stairs25-wheel-precontact-v8",
)


def seed_terrain(env, checkpoint, current_contract, platform_focus=0.):
  contract = checkpoint.get("vision_task_contract")
  if contract not in (SOURCE_CONTRACT, current_contract, *SAME_HEIGHT_CONTRACTS):
    raise ValueError(f"Unsupported warm-start curriculum: {contract}")
  source = checkpoint["terrain_state"]
  terrain = env.scene.terrain
  types = terrain.terrain_types
  levels = terrain.terrain_levels
  source_types = source["types"].to(types.device)
  if checkpoint.get("config", {}).get("platform_only", False):
    source_types = torch.full_like(source_types, VISION_KINDS.index("platform"))
  source_levels = source["levels"].to(levels.device)
  for column, name in enumerate(VISION_KINDS):
    ids = (types == column).nonzero().flatten()
    pool = source_levels[source_types == column]
    if not len(ids) or not len(pool):
      continue
    sampled = pool if len(pool) == len(ids) else pool[torch.randint(len(pool), (len(ids),), device=levels.device)]
    if contract == SOURCE_CONTRACT:
      if name in ("up", "down"):
        index = {h: i for i, h in enumerate(VISION_STEP_HEIGHTS)}
        mapping = levels.new_tensor([index[h] for h in (.02,.04,.08,.12,.16,.25)])
        sampled = mapping[sampled]
      elif name in ("platform", "platform_down"):
        mapping = levels.new_tensor([VISION_PLATFORM_HEIGHTS.index(h) for h in (.10,.20,.30,.40,.50,.60)])
        sampled = mapping[sampled]
      # Seed newly inserted approach levels from adjacent trained levels.
      if name == "up":
        replace = (sampled == 6) & (torch.rand(len(ids), device=levels.device) < .5)
        sampled = torch.where(replace, 5, sampled)
      elif name == "platform":
        replace = (sampled == 2) & (torch.rand(len(ids), device=levels.device) < .25)
        sampled = torch.where(replace, 3, sampled)
    levels[ids] = sampled.clamp(0, VISION_LEVEL_COUNTS[name] - 1)
  if platform_focus:
    column = VISION_KINDS.index("platform")
    ids = (types == column).nonzero().flatten()
    count = min(len(ids), round(platform_focus * len(ids)))
    chosen = ids[torch.randperm(len(ids), device=levels.device)[:count]]
    focus_levels = levels.new_tensor([VISION_PLATFORM_HEIGHTS.index(h) for h in (.30, .35, .40)])
    levels[chosen] = focus_levels[torch.arange(count, device=levels.device) % len(focus_levels)]
    print(f"Warm start: seeded {count}/{len(ids)} ascent environments at 30/35/40 cm", flush=True)
  terrain.env_origins[:] = terrain.terrain_origins[levels, types]
  return int(checkpoint["curriculum_state"]["stage"])
