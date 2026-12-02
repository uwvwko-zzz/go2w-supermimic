"""Fresh task configs built on v7; never modifies an existing blind config or model asset."""
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from go2w_supermimic.env.terrain import go2w_velocity_terrain_env_cfg
from .config import DepthConfig, VISION_LEVELS, VISION_LEVEL_COUNTS, VISION_MAX_SLOPE_DEG, VISION_PLATFORM_HEIGHTS, VISION_STEP_HEIGHTS


def depth_observation(env, camera, noise=True,randomize=True):
  from .depth import DepthRenderer, quat_matrix
  if not hasattr(env,'_go2w_depth_renderer'):
    env._go2w_depth_renderer=DepthRenderer.from_env(env,camera)
  from .camera import CameraRuntime
  if not hasattr(env,'_vision_camera_runtime'):
    env._vision_camera_runtime=CameraRuntime(env,env._go2w_depth_renderer,randomize)
  return env._vision_camera_runtime.observe(noise=noise)


def reset_camera(env,env_ids):
  camera=getattr(env,'_vision_camera_runtime',None)
  if camera is not None: camera.reset(env_ids)


def go2w_vision_env_cfg(play=False,history=5,seed=0,revision=7,camera=None,randomize=True,platform_only=False,platform_mixed=False):
  if revision != 7:
    raise ValueError('Vision v1 uses the v7 task contract')
  cfg=go2w_velocity_terrain_env_cfg(play=play,history=history,seed=seed,revision=7)
  from .terrain import HighPlatformCfg, DownPlatformCfg, BASE_CONTACT_THRESHOLD
  from .curriculum import curriculum
  from mjlab.managers import CurriculumTermCfg, EventTermCfg, RewardTermCfg
  from mjlab.sensor import ContactMatch
  gen = cfg.scene.terrain.terrain_generator
  gen.sub_terrains['platform'] = HighPlatformCfg(proportion=.15, bidirectional=True)
  gen.sub_terrains['platform_down'] = DownPlatformCfg(proportion=.10, bidirectional=True)
  gen.num_rows = VISION_LEVELS
  for kind, course in gen.sub_terrains.items():
    course.active_levels = VISION_LEVEL_COUNTS[kind]
    course.difficulty_steps = VISION_LEVELS - 1
  for kind in ('platform', 'platform_down'):
    gen.sub_terrains[kind].platform_heights = VISION_PLATFORM_HEIGHTS
  gen.sub_terrains['up'].proportion = .25
  gen.sub_terrains['down'].proportion = .10
  gen.sub_terrains['slope'].proportion = .15
  gen.sub_terrains['slope'].max_slope_deg = VISION_MAX_SLOPE_DEG
  gen.sub_terrains['rubble'].proportion = .15
  for kind in ('up', 'down'):
    gen.sub_terrains[kind].step_heights = VISION_STEP_HEIGHTS
  if not play:
    from .climb import env_ascent_pitch_relief, env_climb_reward, reset_climb_progress
    from .rewards import env_platform_retreat_cost
    cfg.commands["twist"].traversal_kinds += ("platform_down",)
    cfg.curriculum['course'] = CurriculumTermCfg(func=curriculum)
    cfg.rewards['platform_retreat'] = RewardTermCfg(func=env_platform_retreat_cost, weight=-1.5)
    cfg.rewards['climb_progress'] = RewardTermCfg(func=env_climb_reward, weight=.6)
    cfg.rewards['ascent_pitch_relief'] = RewardTermCfg(func=env_ascent_pitch_relief,
                                                       weight=cfg.rewards['upright'].weight)
    cfg.events['climb_progress_reset'] = EventTermCfg(func=reset_climb_progress, mode='reset')
  # Preserve the replay label key, but redefine it consistently as BASE contact.
  # Legs may support a climb; touching a riser must not immediately end it.
  for sensor in cfg.scene.sensors:
    if sensor.name == 'nonwheel_ground_contact':
      sensor.primary = ContactMatch(mode='body', pattern='base_link', entity='robot')
  cfg.terminations['illegal_nonwheel_contact'].params['force_threshold'] = BASE_CONTACT_THRESHOLD
  from .randomization import physical_randomization,episode_randomization,push_step
  from .actions import DelayedPositionCfg,DelayedVelocityCfg
  if randomize and not play:
    cfg.events['vision_physics']=EventTermCfg(func=physical_randomization,mode='startup')
    cfg.events['vision_episode']=EventTermCfg(func=episode_randomization,mode='reset')
    cfg.events['vision_push']=EventTermCfg(func=push_step,mode='step')
    cfg.actions['joint_pos']=DelayedPositionCfg(**vars(cfg.actions['joint_pos']))
    cfg.actions['wheel_vel']=DelayedVelocityCfg(**vars(cfg.actions['wheel_vel']))
  if platform_only or platform_mixed:
    from mjlab.managers import TerminationTermCfg
    from .curriculum import record_platform_pass
    from .platform_training import configure_mixed_platform_training, configure_platform_training
    if platform_only:
      configure_platform_training(cfg)
    else:
      configure_mixed_platform_training(cfg)
    cfg.terminations["platform_pass_observer"] = TerminationTermCfg(func=record_platform_pass)
  cfg.events['vision_camera_reset']=EventTermCfg(func=reset_camera,mode='reset')
  cfg.observations['depth']=ObservationGroupCfg(
      terms={'image':ObservationTermCfg(func=depth_observation,
          params={'camera':camera or DepthConfig(),'noise':randomize and not play,'randomize':randomize and not play})},
      concatenate_terms=True,flatten_history_dim=False,enable_corruption=False)
  return cfg
