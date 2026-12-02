"""Online Go2W model-based learning: collect, fit dynamics, imagine, optimize."""

import argparse
import copy
import json
import math
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import torch

from go2w_supermimic.core.bridge import Go2WBridge, pose_delta
from go2w_supermimic.core.world_model import Go2WWorldModel
from .policy import Actor, Network, FRAME_DIM, CRITIC_DIM, POLICY_FORMAT, critic_input, checkpoint_wheel_vel, load_actor
from .replay import Replay
from .randomization import DR
from .terrain import TASK_CONTRACT
from .config import VISION_KINDS
from .imagine import frozen, rollout, make_imagined_step
from go2w_supermimic.core.recovery import recover_invalid_envs


def constants_from_bridge(bridge):
  """Fixed gains/limits of this Go2W task; no per-environment gain randomization."""
  d, dev = bridge.robot.data, bridge.env.device
  from go2w_supermimic.core.terrain_posture import env_posture_cost, LEG_SCALES
  revised = bridge.env.cfg.rewards["leg_posture"].func is env_posture_cost or "wheel_obstacle_clearance" in bridge.env.cfg.rewards
  return {
    "terrain_posture_v2": revised,
    "nonwheel_collision": "illegal_nonwheel_contact" in bridge.env.cfg.terminations,
    "wheel_local_rewards": "wheel_obstacle_clearance" in bridge.env.cfg.rewards,
    "rolling_rewards": "unnecessary_wheel_lift" in bridge.env.cfg.rewards,
    "obstacle_progress": "obstacle_progress" in bridge.env.cfg.rewards,
    "wheel_action_scale": bridge.env.cfg.actions["wheel_vel"].scale,
    "leg_action_scale": torch.tensor(LEG_SCALES if revised else (.25,) * 12, device=dev),
    "terrain_rewards": hasattr(bridge, "field"),
    "upright_std": bridge.env.cfg.rewards["upright"].params["std"],
    "default_q": d.default_joint_pos[0, bridge.legs].detach().clone(),
    "limits": d.soft_joint_pos_limits[0, bridge.legs].detach().clone(),
    "kp": torch.tensor([20., 20., 40.] * 4, device=dev),
    "kd": torch.tensor([1., 1., 2.] * 4, device=dev),
    "effort": torch.tensor([23.5, 23.5, 45.] * 4, device=dev),
  }


def actor_learning_rate(args, iteration):
  age = max(0, iteration - args.actor_schedule_start)
  progress = min(1., max(0, age - args.actor_hold_iterations) / max(1, args.lr_decay_iterations))
  decay = args.lr_final_frac + (1.-args.lr_final_frac)*.5*(1.+math.cos(math.pi*progress))
  ramp = min(1., (age+1) / max(1, args.actor_ramp_iterations))
  return args.lr * args.actor_lr_scale * decay * ramp


def update(optimizer, loss, parameters, element_clip=None):
  parameters = list(parameters)
  optimizer.zero_grad(set_to_none=True)
  if not torch.isfinite(loss):
    print("RECOVERY skipped non-finite loss; optimizer unchanged", flush=True)
    return False
  loss.backward()
  norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=False)
  if not torch.isfinite(norm):
    optimizer.zero_grad(set_to_none=True)
    print("RECOVERY skipped non-finite gradient; optimizer unchanged", flush=True)
    return False
  if element_clip is not None:
    torch.nn.utils.clip_grad_value_(parameters, element_clip)
  optimizer.step()
  return True


class Learner:
  """Pure-Torch learner; also usable in small CPU tests without mjlab."""
  def __init__(self, args, field=None):
    self.args, self.field = args, field
    self.format = POLICY_FORMAT
    self.model_class = Go2WWorldModel
    extra = 0
    if field is not None:
      from .world_model import TerrainWorldModel
      from go2w_supermimic.core.terrain import SCAN_DIM
      self.model_class, self.format, extra = TerrainWorldModel, POLICY_FORMAT, SCAN_DIM
    self.model = self.model_class(tuple(args.wm_hidden), **(
      {"contacts":args.terrain_revision >= 4, "collisions":args.terrain_revision >= 7,"context_dim":args.context_dim} if field is not None else {})).to(args.device)
    self.actor = Actor(args.history, tuple(args.actor_hidden)).to(args.device)
    if hasattr(field, "climb_course"):
      from .climb import CLIMB_PROGRESS_DIM
      extra += CLIMB_PROGRESS_DIM
    self.critic = Network(CRITIC_DIM + extra + args.context_dim - 7, 1, tuple(args.critic_hidden)).to(args.device)
    self.target = copy.deepcopy(self.critic)
    self.optimizers = [torch.optim.Adam(module.parameters(), lr=args.lr)
                       for module in (self.model, self.actor, self.critic)]
    self.curriculum_state = None
    self.policy_updates = 0
    self.skipped_updates = 0
    self.terrain_state = None
    self.env_steps = 0
    self.imagined_step = None
    self.retention_actor = None
    self.retention_metrics = {}

  def critic_input(self, state, command, context, previous, pose, climb_best=None):
    x = critic_input(state, command, context, previous)
    if self.field is not None:
      x = torch.cat((x, self.field.scan(state, pose)), -1)
    return x if climb_best is None else torch.cat((x, climb_best), -1)

  def fit(self, b):
    if self.field is not None:
      loss = self.model.terrain_loss(b, self.field)
      if not update(self.optimizers[0], loss, self.model.parameters()):
        self.skipped_updates += 1
        return None
      return loss.item()
    loss = self.model.loss(b["state"][:, 0], b["action"], b["previous"], b["context"][:, 0],
                           b["next"], b["pose"], b["valid"].squeeze(-1))
    if not update(self.optimizers[0], loss, self.model.parameters()):
      self.skipped_updates += 1
      return None
    return loss.item()

  def improve(self, seed, constants, weights, env_order, dt, train_actor=True):
    args = self.args
    if args.compile_imagination and self.imagined_step is None:
      step = make_imagined_step(self.model,self.actor,constants,weights,env_order,
                                dt=dt,field=self.field)
      self.imagined_step = torch.compile(step, dynamic=False, fullgraph=False)
    with frozen(self.model, self.target), torch.set_grad_enabled(train_actor):
      actor_loss, inputs, targets = rollout(
        self.model, self.actor, self.target, seed, constants, weights, env_order,
        horizon=args.horizon, dt=dt, gamma=args.gamma, lam=args.lam, field=self.field,
        step_fn=self.imagined_step)
      if train_actor and self.retention_actor is not None:
        # Anchor actual replay observations of the other courses. Platform
        # ascent still gets its Actor gradient solely from imagination.
        eligible = (seed["course"][:, 0] != VISION_KINDS.index("platform")) & seed["valid"][:, 0].bool()
        history = seed["history"][eligible]
        if len(history):
          camera = self.field.camera.config
          depth = seed["camera_image"][eligible].float().reshape(-1, 1, camera.height, camera.width) / 255.
          with torch.no_grad():
            target = self.retention_actor(history, depth)
          retention_loss = torch.nn.functional.mse_loss(self.actor(history, depth), target)
          actor_loss = actor_loss + args.retention_weight * retention_loss
          self.retention_metrics = {"retention_action_mse": retention_loss.detach().item(),
                                    "retention_seeds": len(history)}
      if train_actor and not update(self.optimizers[1], actor_loss, self.actor.parameters(), args.actor_grad_clip_element):
        self.skipped_updates += 1
        return None, None
    x, y = inputs.flatten(0, 1), targets.flatten()
    critic_losses = []
    for _ in range(args.critic_epochs):
      order = torch.randperm(len(x),device=x.device)
      for indices in order.tensor_split(min(args.critic_minibatches,len(x))):
        value = self.critic(x[indices]).squeeze(-1)
        critic_loss = torch.nn.functional.mse_loss(value, y[indices])
        if not update(self.optimizers[2], critic_loss, self.critic.parameters()):
          self.skipped_updates += 1
          return actor_loss.item(), None
        critic_losses.append(critic_loss.detach())
    with torch.no_grad():
      for target, source in zip(self.target.parameters(), self.critic.parameters()):
        target.lerp_(source, 0.02)
      # Running normalization is a coordinate system, not an EMA weight.
      self.target.norm.load_state_dict(self.critic.norm.state_dict())
    self.policy_updates += int(train_actor)
    return actor_loss.item() if train_actor else None, torch.stack(critic_losses).mean().item()

  def save(self, path, step, env_order, dt):
    checkpoint = {
      "training_algorithm": "go2w-vision-rendered-dr-v2",
      "vision_task_contract": TASK_CONTRACT,
      "randomization": DR.to_dict(),
      "camera": self.field.camera.config.to_dict(),
      "format": self.format, "step": step, "history": self.actor.history,
      "actor_wheel_vel": False,
      "actor_hidden": self.actor.hidden, "actor": self.actor.state_dict(),
      "world_model": self.model.checkpoint(), "critic": self.critic.state_dict(),
      "target_critic": self.target.state_dict(), "config": vars(self.args),
      "optimizers": [o.state_dict() for o in self.optimizers],
      "terrain_state": self.terrain_state,
      "curriculum_state": self.curriculum_state,
      "env_steps": self.env_steps,
      "policy_updates": self.policy_updates, "env_action_order": list(env_order), "dt": dt,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(checkpoint, tmp)
    tmp.replace(path)

  def warm_start(self, path, env_order, dt):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt.get("format") != self.format or checkpoint_wheel_vel(ckpt):
      raise ValueError("Warm start requires a compatible vision policy")
    if ckpt["history"] != self.actor.history or ckpt["camera"] != self.field.camera.config.to_dict():
      raise ValueError("Warm-start observation or camera schema differs")
    if ckpt["env_action_order"] != list(env_order) or abs(ckpt["dt"] - dt) > 1e-8:
      raise ValueError("Warm-start action order or control timestep differs")
    if ckpt["config"].get("context_dim") != self.args.context_dim:
      raise ValueError("Warm-start dynamics context differs")
    if ckpt["config"].get("terrain_revision") != self.args.terrain_revision:
      raise ValueError("Warm-start action scale differs")
    self.actor.load_state_dict(ckpt["actor"])
    self.model.load_state_dict(self.model_class.from_checkpoint(ckpt["world_model"]).state_dict())
    return {key: ckpt[key] for key in ("step", "vision_task_contract", "terrain_state", "curriculum_state", "config")}

  def load_retention_actor(self, path, env_order, dt):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt["history"] != self.actor.history or ckpt["camera"] != self.field.camera.config.to_dict():
      raise ValueError("Retention teacher observation or camera schema differs")
    if ckpt["env_action_order"] != list(env_order) or abs(ckpt["dt"] - dt) > 1e-8:
      raise ValueError("Retention teacher action order or control timestep differs")
    if ckpt["config"].get("terrain_revision") != self.args.terrain_revision:
      raise ValueError("Retention teacher action scale differs")
    self.retention_actor = load_actor(ckpt, self.args.device).requires_grad_(False)
    return {key: ckpt[key] for key in ("step", "vision_task_contract", "terrain_state", "curriculum_state", "config")}

  def load(self, path, env_order, dt):
    ckpt = torch.load(path, map_location=self.args.device, weights_only=True)
    if ckpt.get("vision_task_contract") != TASK_CONTRACT:
      raise ValueError("Vision terrain/collision contract differs; start a fresh run")
    if ckpt.get("format") != self.format:
      raise ValueError("Resume requires a Go2W policy checkpoint")
    if ckpt["config"].get("platform_only", False) != getattr(self.args, "platform_only", False):
      raise ValueError("Resume requires the same platform-only mode; use --warm-start to change it")
    if ckpt["config"].get("platform_mixed", False) != getattr(self.args, "platform_mixed", False):
      raise ValueError("Resume requires the same mixed-platform mode; use --warm-start to change it")
    if ckpt["env_action_order"] != list(env_order) or abs(ckpt["dt"] - dt) > 1e-8:
      raise ValueError("Checkpoint action order/control timestep differs from this environment")
    if ckpt["config"].get("context_dim") != self.args.context_dim:
      raise ValueError("Privileged dynamics context schema differs")
    if ckpt.get("randomization") != DR.to_dict():
      raise ValueError("Randomization contract differs; start a fresh run")
    if ckpt.get("camera") != self.field.camera.config.to_dict():
      raise ValueError("Resume camera configuration differs")
    if ckpt["history"] != self.args.history:
      raise ValueError("Checkpoint observation history differs")
    if self.field is not None and ckpt["config"]["seed"] != self.args.seed:
      raise ValueError("Terrain resume requires the same terrain seed")
    if ckpt["config"].get("terrain_revision", 1) != getattr(self.args, "terrain_revision", 1):
      raise ValueError("Terrain revision/action scale differs; start a new run for a different revision")
    if checkpoint_wheel_vel(ckpt):
      raise ValueError("Legacy actor uses measured wheel speeds; start a new run for the 245D actor")
    self.actor.load_state_dict(ckpt["actor"])
    self.model.load_state_dict(self.model_class.from_checkpoint(ckpt["world_model"]).state_dict())
    self.critic.load_state_dict(ckpt["critic"])
    self.target.load_state_dict(ckpt["target_critic"])
    for optimizer, data in zip(self.optimizers, ckpt["optimizers"]):
      optimizer.load_state_dict(data)
    self.policy_updates = ckpt["policy_updates"]
    self.terrain_state = ckpt.get("terrain_state")
    self.curriculum_state = ckpt.get("curriculum_state")
    self.env_steps = ckpt.get("env_steps", ckpt["step"] * ckpt["config"].get("num_steps_per_env", 1))
    return ckpt["step"]


def parser():
  p = argparse.ArgumentParser(description=__doc__)
  for name, default in (("num-envs", 64), ("iterations", 10000), ("buffer-len", 512),
                        ("history", 5), ("wm-window", 8), ("wm-batch", 128),
                        ("wm-updates", 2), ("imag-batch", 128), ("horizon", 16),
                        ("warmup", 300), ("critic-epochs", 5), ("save-interval", 1000),
                        ("log-interval", 50), ("seed", 0), ("num-steps-per-env", 1), ("critic-minibatches", 4),
                        ("archive-size", 100000), ("actor-ramp-iterations", 1000),
                        ("lr-decay-iterations", 30000), ("actor-hold-iterations", 0), ("actor-schedule-start", 0)):
    p.add_argument("--" + name, type=int, default=default)
  for name, default in (("lr", 2e-4), ("action-noise", 0.15), ("gamma", 0.99), ("lam", 0.95)):
    p.add_argument("--" + name, type=float, default=default)
  p.add_argument("--compile-imagination", action="store_true")
  p.add_argument("--prioritized-replay", action="store_true")
  p.add_argument("--actor-lr-scale", type=float, default=.3)
  p.add_argument("--lr-final-frac", type=float, default=.03)
  p.add_argument("--actor-grad-clip-element", type=float, default=.1)
  p.add_argument("--wm-hidden", type=int, nargs="+", default=[512, 512, 512])
  p.add_argument("--actor-hidden", type=int, nargs="+", default=[256, 128, 64])
  p.add_argument("--critic-hidden", type=int, nargs="+", default=[256, 128, 64])
  p.add_argument("--device", default="cuda:0")
  p.add_argument("--terrain", action="store_true", help="Blind static rough-terrain task")
  p.add_argument("--terrain-revision", type=int, choices=(1, 2, 3, 4, 5, 6, 7), default=1,
                 help="2: larger leg actions; 3: bidirectional commands; 4: rolling rewards and 30cm stairs; 5: performance-gated stair curriculum; 6: wheel-local clearance; 7: v5 plus non-wheel collision termination; new run required")
  p.add_argument("--command-curriculum", action="store_true", help="Progressively widen velocity ranges")
  p.add_argument("--command-curriculum-start", type=int, default=0, help="Learner iteration where the velocity schedule starts; preserve on resume")
  p.add_argument("--init-actor", default="", help="Initialize only the actor from a flat policy; dynamics/critic start fresh")
  p.add_argument("--resume", default="")
  p.add_argument("--warm-start", default="", help="Load a vision Actor and world model into a new run")
  platform_mode = p.add_mutually_exclusive_group()
  platform_mode.add_argument("--platform-only", action="store_true", help="Train platform ascent only, promoting one height on success")
  platform_mode.add_argument("--platform-mixed", action="store_true", help="Prioritize ascent while retaining other courses")
  p.add_argument("--retention-teacher", default="", help="Frozen vision checkpoint for non-ascent action targets")
  p.add_argument("--retention-weight", type=float, default=2., help="Non-ascent action imitation loss coefficient")
  p.add_argument("--warm-start-platform-focus", type=float, default=0.,
                 help="Initial fraction of ascent environments seeded at 30/35/40 cm")
  p.add_argument("--actor-freeze", type=int, default=0, help="Freeze Actor for this many initial iterations")
  p.add_argument("--output", default="")
  p.set_defaults(terrain=True, terrain_revision=7, command_curriculum=True,
                 num_envs=64, imag_batch=64, horizon=16, wm_batch=128, wm_updates=4,
                 iterations=40000, save_interval=500)
  return p


def main():
  p = parser()
  args = p.parse_args()
  if args.resume and args.warm_start:
    p.error("Choose either --resume or --warm-start")
  if not 0. <= args.warm_start_platform_focus <= 1. or (args.warm_start_platform_focus and not args.warm_start):
    p.error("--warm-start-platform-focus must be in [0, 1] and requires --warm-start")
  if (args.platform_only or args.platform_mixed) and args.warm_start_platform_focus:
    p.error("Dedicated platform modes provide their own initial height allocation")
  if args.platform_mixed != bool(args.retention_teacher):
    p.error("--platform-mixed and --retention-teacher must be used together")
  if args.platform_mixed and (not (args.warm_start or args.resume)
                              or not math.isfinite(args.retention_weight) or args.retention_weight <= 0):
    p.error("Mixed-platform training requires --warm-start or --resume and a positive retention weight")
  if args.actor_freeze < 0:
    p.error("--actor-freeze must be nonnegative")
  if not args.terrain or args.terrain_revision != 7 or args.init_actor:
    p.error("Vision v1 requires terrain revision 7 and a fresh vision policy (or vision resume)")
  positive = (args.archive_size, args.critic_minibatches, args.lr_decay_iterations, args.num_steps_per_env, args.num_envs, args.iterations, args.buffer_len, args.history, args.wm_window,
              args.wm_batch, args.wm_updates, args.imag_batch, args.horizon, args.critic_epochs,
              args.save_interval, args.log_interval, *args.wm_hidden, *args.actor_hidden,
              *args.critic_hidden)
  if min(positive) < 1 or args.warmup < 0 or args.buffer_len < args.wm_window:
    p.error("Positive sizes required; buffer-len must be >= wm-window; warmup >= 0")
  if not (0 < args.gamma <= 1 and 0 <= args.lam <= 1 and args.lr > 0 and args.action_noise >= 0):
    p.error("Invalid optimizer, noise or return parameters")
  if args.actor_lr_scale <= 0 or not 0 < args.lr_final_frac <= 1 or args.actor_ramp_iterations < 0 or args.actor_grad_clip_element <= 0:
    p.error("Invalid actor learning-rate/gradient protection")
  if args.actor_hold_iterations < 0:
    p.error("actor-hold-iterations must be nonnegative")
  if args.terrain_revision >= 5 and (not args.command_curriculum or args.archive_size < 2):
    p.error("terrain v5 requires command-curriculum and archive-size >=2")
  if args.prioritized_replay and (not args.terrain or args.terrain_revision < 4):
    p.error("prioritized-replay requires measured contacts from terrain revision >=4")
  from mjlab.envs import ManagerBasedRlEnv
  from go2w_supermimic.env.flat import go2w_velocity_flat_env_cfg

  torch.manual_seed(args.seed)
  if args.resume and args.init_actor:
    p.error("Choose resume or init-actor")
  if args.terrain_revision >= 2 and (not args.terrain or args.init_actor):
    p.error("terrain-revision >=2 requires --terrain and cannot initialize a flat actor")
  if args.terrain:
    from .env import go2w_vision_env_cfg as go2w_velocity_terrain_env_cfg
    cfg = go2w_velocity_terrain_env_cfg(history=args.history, seed=args.seed, revision=args.terrain_revision,
                                         platform_only=args.platform_only, platform_mixed=args.platform_mixed)
  else:
    cfg = go2w_velocity_flat_env_cfg(history=args.history)
  if args.command_curriculum and not args.platform_only:
    if not args.terrain or args.terrain_revision < 4:
      p.error("command-curriculum requires terrain revision >=4")
    from go2w_supermimic.core.command_curriculum import set_command_stage
    set_command_stage(cfg.commands["twist"], 0)
  cfg.seed = args.seed
  cfg.scene.num_envs = args.num_envs
  env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
  try:
    if args.platform_only:
      from .platform_training import assign_platform_levels
      assign_platform_levels(env)
    obs, _ = env.reset()
    field = None
    if args.terrain:
      from go2w_supermimic.core.terrain import TerrainField, TerrainBridge
      field = TerrainField.from_env(env)
      field.camera = env._go2w_depth_renderer
      from .rewards import platform_origins
      field.platform_origins = platform_origins(env.scene.terrain)
      from .climb import ClimbCourse
      field.climb_course = ClimbCourse(env.scene.terrain)
      from .bridge import VisionBridge
      bridge = VisionBridge(env, field)
      env._go2w_posture_bridge = bridge
      print(f"Shared terrain atlas: {field.h.numel()*4/2**20:.1f} MiB", flush=True)
    else:
      bridge = Go2WBridge(env)
    args.context_dim=bridge.context().shape[-1]
    learner = Learner(args, field)
    warm_stage = 0
    if args.platform_mixed:
      from .platform_training import reserve_mixed_platform_levels
      teacher = learner.load_retention_actor(args.retention_teacher, bridge.to_env, env.step_dt)
      print(f"Retention teacher: iteration {teacher['step']}, weight {args.retention_weight:g}, non-ascent only", flush=True)
    if args.warm_start:
      from .warm_start import seed_terrain
      source = learner.warm_start(args.warm_start, bridge.to_env, env.step_dt)
      if args.platform_only:
        warm_stage = int(source["curriculum_state"]["stage"])
      else:
        if args.platform_mixed:
          warm_stage = seed_terrain(env, teacher, TASK_CONTRACT)
          seed_terrain(env, source, TASK_CONTRACT)
          reserve_mixed_platform_levels(env)
        else:
          warm_stage = seed_terrain(env, source, TASK_CONTRACT, args.warm_start_platform_focus)
        set_command_stage(env.command_manager.get_term("twist").cfg, 0, stage=warm_stage)
      obs, _ = env.reset()
      print(f"Warm start: loaded Actor and world model from iteration {source['step']}; "
            f"fresh Critic and replay, command stage {warm_stage}", flush=True)
    if args.init_actor:
      ckpt = torch.load(args.init_actor, map_location=args.device, weights_only=True)
      if ckpt.get("format") != POLICY_FORMAT or ckpt["history"] != args.history:
        raise ValueError("init-actor requires a matching flat Go2W actor")
      if ckpt["env_action_order"] != list(bridge.to_env) or abs(ckpt["dt"]-env.step_dt)>1e-8:
        raise ValueError("Warm-start action contract differs")
      if checkpoint_wheel_vel(ckpt):
        raise ValueError("Cannot initialize a 245D actor from a legacy wheel-speed actor")
      learner.actor.load_state_dict(ckpt["actor"])
    constants = constants_from_bridge(bridge)
    from go2w_supermimic.robot.config import LEG_JOINT_NAMES,WHEEL_JOINT_NAMES
    ctrl_ids=bridge.robot.indexing.ctrl_ids.cpu().tolist()
    ctrl_names=[env.sim.mj_model.joint(int(env.sim.mj_model.actuator_trnid[i,0])).name.split('/')[-1] for i in ctrl_ids]
    constants['dr_ctrl_order']=[ctrl_names.index(n) for n in LEG_JOINT_NAMES+WHEEL_JOINT_NAMES]
    constants['dr_context_slices']=bridge.context_slices
    weights = {name: term.weight for name, term in cfg.rewards.items()}
    contact_targets = args.terrain and args.terrain_revision >= 4
    replay = Replay(args.buffer_len, args.num_envs, args.device, FRAME_DIM * args.history,
                    context_dim=args.context_dim, terrain=args.terrain, contacts=contact_targets, courses=args.terrain_revision >= 5, collisions=args.terrain_revision >= 7)
    start = learner.load(args.resume, bridge.to_env, env.step_dt) if args.resume else 0
    if args.command_curriculum and not args.platform_only:
      set_command_stage(env.command_manager.get_term("twist").cfg,
                        start - args.command_curriculum_start,
                        stage=(int(learner.curriculum_state['stage']) if learner.curriculum_state else 0)
                        if args.terrain_revision >= 5 else None)
    if args.terrain and learner.terrain_state is not None:
      terrain = env.scene.terrain
      levels = learner.terrain_state["levels"].to(args.device)
      types = learner.terrain_state["types"].to(args.device)
      if levels.shape != terrain.terrain_levels.shape:
        raise ValueError("Terrain resume requires the same num-envs")
      terrain.terrain_levels.copy_(levels)
      terrain.terrain_types.copy_(types)
      terrain.env_origins.copy_(terrain.terrain_origins[levels, types])
      if args.platform_mixed:
        reserve_mixed_platform_levels(env)
      obs, _ = env.reset()
    if args.terrain_revision >= 5:
      from go2w_supermimic.vision.curriculum import buffers, next_stage, summary
      stats = buffers(env)
      saved = learner.curriculum_state
      command_stage = int(saved['stage']) if saved else warm_stage
      velocity_ema = saved['velocity_ema'] if saved else [1., 1., 1.]
      if saved:
        stats.copy_(saved['stats'].to(env.device))
      if not args.platform_only:
        set_command_stage(env.command_manager.get_term('twist').cfg, 0, stage=command_stage)
    if start >= args.iterations:
      raise ValueError("iterations must exceed the resumed checkpoint step")
    if obs["actor"].shape[-1] != FRAME_DIM * args.history:
      raise ValueError("Go2W actor observation dimension mismatch")
    output = Path(args.output or "logs/go2w_vision/" + datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d_%H-%M-%S"))
    output.mkdir(parents=True, exist_ok=True)
    previous = torch.zeros(args.num_envs, 16, device=args.device)
    ou = torch.zeros_like(previous)
    totals = torch.zeros(6, device=args.device)
    reward_totals = torch.zeros(len(env.reward_manager.active_terms), device=args.device)
    interval_steps = 0
    nonwheel_terminations = 0
    invalid_env_resets = 0
    began = time.monotonic()
    print(f"Go2W replay storage: {sum(t.numel() * t.element_size() for t in replay.data.values()) / 2**20:.1f} MiB", flush=True)
    with (output / "metrics.jsonl").open("a") as log:
      for step in range(start, args.iterations):
        train_actor = step >= args.actor_freeze
        for group in learner.optimizers[1].param_groups:
          group["lr"] = actor_learning_rate(args, step) if train_actor else 0.
        if args.command_curriculum and args.terrain_revision < 5:
          command_stage = set_command_stage(env.command_manager.get_term("twist").cfg,
                                             step - args.command_curriculum_start)
        for _ in range(args.num_steps_per_env):
          with torch.no_grad():
            camera_data=env._vision_camera_runtime.snapshot()
            climb_best = env._vision_climb_best.clone()
            climb_approach = env._vision_climb_approach[:, None].clone()
            history = obs["actor"].clone()
            state, pose, context = bridge.state(), bridge.pose(), bridge.context()
            command = env.command_manager.get_command("twist").clone()
            bias = bridge.robot.data.encoder_bias[:, bridge.legs].clone()
            if train_actor:
              learner.actor.norm.update(history)
            learner.critic.norm.update(learner.critic_input(state, command, context, previous, pose, climb_best))
            learner.target.norm.load_state_dict(learner.critic.norm.state_dict())
            ou = 0.95 * ou + (1 - 0.95**2)**0.5 * torch.randn_like(ou)
            action = (learner.actor(history, obs["depth"]) + args.action_noise * ou).clamp(-1., 1.)
            if args.terrain_revision >= 5:
              course_types = env.scene.terrain.terrain_types.clone()
              if args.platform_only:
                course_types.fill_(3)  # Canonical ascent id for the replay archive.
              course_levels = env.scene.terrain.terrain_levels.clone()
              course_origins = env.scene.env_origins.clone()
            obs, real_reward, terminated, truncated, _ = env.step(bridge.env_action(action))
            terminated, truncated = terminated.clone(), truncated.clone()
            obs, bad = recover_invalid_envs(env, obs, real_reward)
            invalid_env_resets += int(bad.sum())
            valid = ~(terminated | truncated | bad)
            real_reward = torch.where(bad, torch.zeros_like(real_reward), real_reward)
            nxt, delta = bridge.state(), pose_delta(pose, bridge.pose())
            measured = torch.cat((nxt[:, 4:6], nxt[:, 9:10]), -1)
            reward_totals += env.reward_manager._step_reward[~bad].sum(0)
            totals[0] += real_reward.sum()
            totals[1] += terminated.sum()
            totals[2] += valid.sum()
            totals[3:] += (measured[valid] - command[valid]).abs().sum(0)
            interval_steps += 1
            course_data = {}
            if args.terrain_revision >= 7:
              label_valid = env._nonwheel_label_valid & ~bad & torch.isfinite(state).all(-1)
              course_data.update(collision=env._nonwheel_hit[:,None].float(),
                                 collision_valid=label_valid[:,None].float())
              nonwheel_terminations += int((env._nonwheel_hit & label_valid).sum())
            endpoint_contacts = bridge.contacts() if contact_targets else None
            if args.terrain_revision >= 5:
              new_pose = bridge.pose()
              ground_rise = field.sample(new_pose[:,:2]) - field.sample(pose[:,:2])
              forward_motion = (delta[:,:2] * command[:,:2]).sum(-1) > 0
              offset = bridge.robot.data.root_link_pos_w - course_origins
              from .curriculum import PLATFORM_DOWN, platform_descent_pass, stair_pass
              reached = stair_pass(offset, bridge.robot.data.projected_gravity_b, course_levels, course_types == 1)
              from .config import VISION_PLATFORM_HEIGHTS
              platform_height = offset.new_tensor(VISION_PLATFORM_HEIGHTS)[course_levels]
              from .rewards import straight_traversal
              platform_top = ((offset[:,0] * command[:,0].sign() > 2.3)
                              & straight_traversal(command) & (new_pose[:,2].cos() > .5) & (offset[:,1].abs() < 2.5)
                              & (offset[:,2] > platform_height + .20)
                              & (offset[:,2] < platform_height + .60)
                              & (bridge.robot.data.projected_gravity_b[:,:2].norm(dim=-1) < .4))
              stairs = (course_types == 1) | (course_types == 2)
              reached = torch.where(course_types == 3, platform_top, reached & stairs)
              threshold = torch.where(course_types == 3, 2.3, 2.8)
              crossing = (pose[:,0] - course_origins[:,0]).abs() <= threshold
              useful = (ground_rise > .005) & forward_motion & valid
              axle_contact = (endpoint_contacts[:, :2].bool().any(-1)
                              & endpoint_contacts[:, 2:4].bool().any(-1))
              descended = platform_descent_pass(
                offset, bridge.robot.data.projected_gravity_b, new_pose[:, 2],
                platform_height, command, axle_contact, bridge.robot.data.root_link_lin_vel_w[:, 0]
              )
              descent_tile = course_types == PLATFORM_DOWN
              drop = (ground_rise < -.005) & forward_motion & valid
              useful = torch.where(descent_tile, drop, useful)
              success = torch.where(descent_tile, descended, reached & crossing) & valid
              course_data['course'] = torch.stack((course_types.float(), course_levels.float(),
                                                   useful.float(), success.float()), -1)
            replay.add(state=state, action=action, previous=previous, context=context,
                       next=nxt, pose=delta, valid=valid[:, None], history=history,
                       command=command, bias=bias, climb_best=climb_best, climb_approach=climb_approach, **({"world_pose": pose} if args.terrain else {}),
                       **({"next_contacts":endpoint_contacts} if contact_targets else {}), **course_data, **camera_data)
            if valid.any():
              model_context = context if field is None else torch.cat((context, field.scan(state, pose)), -1)
              learner.model.update_stats(state[valid], action[valid], previous[valid], model_context[valid],
                                          nxt[valid], delta[valid])
            previous = action.clone()
            previous[~valid], ou[~valid] = 0., 0.
          learner.env_steps += 1
        wm_loss = actor_loss = critic_loss = None
        climb_seeds = 0
        if args.platform_mixed:
          learner.retention_metrics = {"retention_action_mse": None, "retention_seeds": 0}
        if replay.size >= args.wm_window:
          for _ in range(args.wm_updates):
            batch = (replay.sample_world_model(args.wm_batch, args.wm_window, capacity=args.archive_size)
                     if args.prioritized_replay else replay.sample(args.wm_batch, args.wm_window))
            wm_loss = learner.fit(batch)
          # Replay is not checkpointed; refit it during warmup after every resume.
          if step - start >= args.warmup:
            seed, climb_seeds = replay.sample_imagination(args.imag_batch)
            actor_loss, critic_loss = learner.improve(seed, constants, weights, bridge.to_env, env.step_dt, train_actor)
        if (step + 1) % args.log_interval == 0 or step + 1 == args.iterations:
          row = dict(step=step + 1, climb_imagination_seeds=climb_seeds, actor_lr=learner.optimizers[1].param_groups[0]["lr"],
                     archive_windows=0 if replay.archive is None else replay.archive.size, env_steps=learner.env_steps,
                     total_transitions=learner.env_steps * args.num_envs,
                     num_steps_per_env=args.num_steps_per_env, wm_loss=wm_loss, actor_loss=actor_loss,
                     critic_loss=critic_loss, reward=(totals[0] / (interval_steps * args.num_envs)).item(),
                     falls=int(totals[1]), interval_steps=interval_steps,
                     velocity_mae=(totals[3:] / totals[2].clamp_min(1)).tolist(),
                     policy_updates=learner.policy_updates,
                     skipped_updates=learner.skipped_updates, invalid_env_resets=invalid_env_resets,
                     elapsed_s=time.monotonic() - began)
          row.update(learner.retention_metrics)
          if args.terrain_revision >= 7:
            row['nonwheel_terminations'] = nonwheel_terminations
          if str(args.device).startswith('cuda'):
            row['cuda_peak_allocated_mib'] = torch.cuda.max_memory_allocated(args.device) / 2**20
          if args.terrain:
            row.update({k:v.item() for k,v in learner.model.last_contact_metrics.items()})
            row["terrain_level_mean"] = env.scene.terrain.terrain_levels.float().mean().item()
            row["terrain_level_max"] = env.scene.terrain.terrain_levels.max().item()
          if args.terrain_revision >= 5:
            velocity_ema = [.9*a + .1*b for a,b in zip(velocity_ema, row['velocity_mae'])]
            row['terrain_details'] = summary(env)
            row['weighted_reward_terms'] = dict(zip(env.reward_manager.active_terms,
              (reward_totals / (interval_steps * args.num_envs)).tolist()))
            row['success_archive_windows'] = 0 if replay.success_archive is None else replay.success_archive.size
            promoted = command_stage if args.platform_only else next_stage(
              command_stage, step + 1 - args.command_curriculum_start,
              env._stair_stats.cpu().numpy(), velocity_ema
            )
            row['next_command_stage'] = promoted
          if args.command_curriculum:
            ranges = env.command_manager.get_term("twist").cfg.ranges
            row.update(command_stage=command_stage, command_ranges=[ranges.lin_vel_x, ranges.lin_vel_y, ranges.ang_vel_z])
          if args.terrain_revision >= 3:
            row["command_negative_vx_fraction"] = (command[:,0] < 0).float().mean().item()
            row["command_abs_max"] = command.abs().amax(0).tolist()
          log.write(json.dumps(row) + "\n")
          log.flush()
          print(json.dumps(row), flush=True)
          if args.terrain_revision >= 5 and promoted != command_stage:
            command_stage = promoted
            env._stair_stats.zero_()  # Fresh performance window for the next stage.
            set_command_stage(env.command_manager.get_term('twist').cfg, 0, stage=command_stage)
          reward_totals.zero_()
          totals.zero_()
          interval_steps = 0
        if (step + 1) % args.save_interval == 0 or step + 1 == args.iterations:
          if args.terrain:
            learner.terrain_state = {"levels": env.scene.terrain.terrain_levels.cpu().clone(),
                                     "types": env.scene.terrain.terrain_types.cpu().clone()}
          if args.terrain_revision >= 5:
            learner.curriculum_state = dict(stage=command_stage, velocity_ema=velocity_ema,
                                             stats=env._stair_stats.detach().cpu().clone())
          learner.save(output / f"model_{step + 1}.pt", step + 1, bridge.to_env, env.step_dt)
    print(f"Go2W training complete: {output}")
  finally:
    env.close()
