"""Differentiable rewards, full-return actor objective and TD(lambda) critic targets."""

import math
from contextlib import contextmanager
import torch
from go2w_supermimic.core.world_model import GRAVITY, LIN_VEL, ANG_VEL, LEG_POS, LEG_VEL, WHEEL_VEL
from .policy import frame, push_history, critic_input


@contextmanager
def frozen(*modules):
  """Freeze weights without disabling gradients through inputs/actions."""
  parameters = [(p, p.requires_grad) for m in modules for p in m.parameters()]
  try:
    for p, _ in parameters:
      p.requires_grad_(False)
    yield
  finally:
    for p, enabled in parameters:
      p.requires_grad_(enabled)


def survival(state):
  gravity = torch.nn.functional.normalize(state[:, GRAVITY], dim=-1, eps=1e-6)
  # Smooth proxy for the environment's 70-degree fall cutoff, width ~5 deg.
  return torch.sigmoid((-gravity[:, 2] - math.cos(math.radians(70))) / 0.08)


def reward_terms(state, action, previous, command, constants, survival_prob, scan=None):
  v, w = state[:, LIN_VEL], state[:, ANG_VEL]
  q, qd, wd = state[:, LEG_POS], state[:, LEG_VEL], state[:, WHEEL_VEL]
  standing = (command.square().sum(-1) < 1e-6).float()
  # Endpoint PD torque surrogate: actual MuJoCo forces also reflect implicit
  # integration over substeps. The low-weight effort term is approximate.
  leg_torque = (constants["kp"] * (constants.get("leg_action_scale", 0.25) * action[:, :12] - q)
                - constants["kd"] * qd).clamp(-constants["effort"], constants["effort"])
  wheel_torque = (2. * ((constants.get("wheel_action_scale", 15.) * action[:, 12:]).clamp(-35., 35.) - wd)).clamp(-45., 45.)
  if 'actual_torques' in constants:
    leg_torque,wheel_torque=constants['actual_torques']
  absolute_q = q + constants["default_q"]
  limits = ((constants["limits"][..., 0] - absolute_q).clamp_min(0)
            + (absolute_q - constants["limits"][..., 1]).clamp_min(0)).sum(-1)
  posture = q.square().sum(-1)
  if constants.get("terrain_posture_v2", False) and not constants.get("wheel_local_rewards", False):
    if scan is None:
      raise ValueError("Terrain v2 posture reward requires the privileged scan")
    from go2w_supermimic.core.terrain_posture import posture_cost
    posture = posture_cost(q, scan)
  terrain = constants.get("terrain_rewards", False)
  terms = {
    "track_linear_velocity": torch.exp(-((v[:, :2] - command[:, :2]).square().sum(-1)
                                          + (0. if terrain else v[:, 2].square())) / 0.25),
    "track_angular_velocity": torch.exp(-((w[:, 2] - command[:, 2]).square()
                                           + (0. if terrain else w[:, :2].square().sum(-1))) / 0.5),
    "upright": torch.exp(-state[:, GRAVITY][:, :2].square().sum(-1) / constants.get("upright_std", 0.45)**2),
    "leg_posture": posture,
    "standstill": standing * (v.square().sum(-1) + w.square().sum(-1)
                              + 0.01 * wd.square().sum(-1)),
    "action_rate_l2": (action - previous).square().sum(-1),
    "joint_torques_l2": leg_torque.square().sum(-1) + wheel_torque.square().sum(-1),
    "dof_pos_limits": limits,
    "terminated": 1. - survival_prob,
  }

  if constants.get("rolling_rewards", False) and not constants.get("wheel_local_rewards", False):
    if scan is None:
      raise ValueError("Rolling rewards require a terrain scan")
    from go2w_supermimic.core.rolling_rewards import rolling_costs
    terms.update(rolling_costs(state, command, scan, constants["default_q"]))
  if constants.get("obstacle_progress", False):
    from go2w_supermimic.core.obstacle_rewards import obstacle_progress
    terms["obstacle_progress"] = obstacle_progress(state, command, scan)
  if constants.get("wheel_local_rewards", False):
    from go2w_supermimic.core.wheel_terrain_rewards import wheel_terms
    terms.update(wheel_terms(state, command, scan, constants["default_q"]))
  return terms


def lambda_returns(rewards, continuation, next_values, gamma=0.99, lam=0.95):
  carry = next_values[-1]
  result = []
  for t in reversed(range(len(rewards))):
    carry = rewards[t] + gamma * continuation[t] * ((1 - lam) * next_values[t] + lam * carry)
    result.append(carry)
  return torch.stack(result[::-1])


def discounted_objective(rewards, continuation, terminal_value, gamma=.99):
  alive = torch.ones_like(terminal_value)
  total = torch.zeros_like(terminal_value)
  discount = 1.
  for reward, cont in zip(rewards, continuation):
    total = total + discount * alive * reward
    alive = alive * cont
    discount *= gamma
  return total + discount * alive * terminal_value


def make_imagined_step(model, actor, constants, weights, env_action_order,
                       dt=.02, noise=True, field=None):
  """Pure single-step graph, shared by eager and compiled execution."""
  def step(state, previous, history, pose, scan, command, context, bias, camera_fifo, camera_image, camera_clock, camera_params, climb_course, climb_best):
    action = actor(history, camera_image)
    model_context = context if field is None else torch.cat((context, scan), -1)
    collision_prob = None
    contacts = None
    if constants.get('nonwheel_collision', False):
      nxt, delta, contacts, collision_logit = model.forward_all(state, action, previous, model_context)
      collision_prob = collision_logit.squeeze(-1).sigmoid()
    else:
      nxt, delta = model(state, action, previous, model_context)
    if field is not None:
      from go2w_supermimic.core.terrain import advance_pose
      pose = advance_pose(pose, delta)
    next_scan = None if field is None else field.scan(nxt, pose)
    cont = survival(nxt)
    if collision_prob is not None:
      cont = cont * (1. - collision_prob)
    reward_constants=constants
    if 'dr_context_slices' in constants:
      slices=constants['dr_context_slices']; order=constants['dr_ctrl_order']
      def parameter(name,width):
        start,end=slices[name]
        return context[:,start:end].reshape(-1,16,width)[:,order]
      biasprm=parameter('actuator_biasprm',10)
      limits=parameter('actuator_forcerange',2)
      start,end=slices['delay']
      applied=torch.where(context[:,start:end]>.5,previous,action)
      q=nxt[:,LEG_POS]; qd=nxt[:,LEG_VEL]; wd=nxt[:,WHEEL_VEL]
      kp=-biasprm[:,:12,1]; kd=-biasprm[:,:12,2]
      leg=(kp*(constants['leg_action_scale']*applied[:,:12]-q-bias)-kd*qd).clamp(limits[:,:12,0],limits[:,:12,1])
      wheel=(-biasprm[:,12:,2]*((constants['wheel_action_scale']*applied[:,12:]).clamp(-35,35)-wd)).clamp(limits[:,12:,0],limits[:,12:,1])
      reward_constants=dict(constants,actual_torques=(leg,wheel))
    terms = reward_terms(nxt, action, previous, command, reward_constants, cont,
                         scan=next_scan)
    if "platform_retreat" in weights:
      from .rewards import platform_retreat_cost
      terms["platform_retreat"] = platform_retreat_cost(
        pose, nxt[:, LIN_VEL], command, field.platform_origins
      )
    if "climb_progress" in weights:
      from .climb import climb_increment, climb_progress, imagined_wheels
      centres, extent_x, extent_z = imagined_wheels(nxt, pose, field, constants["default_q"])
      height = nxt[:, 0] + field.sample(pose[:, :2])
      best, relief = climb_progress(
        climb_course, pose, centres, extent_x, extent_z, contacts[:, :4].sigmoid(), command,
        climb_best, height, nxt[:, GRAVITY], constants["upright_std"]
      )
      if "ascent_pitch_relief" in weights:
        terms["ascent_pitch_relief"] = relief
      terms["climb_progress"] = climb_increment(best, climb_best) / dt
      climb_best = best
    reward = dt * sum(weights[name] * value for name, value in terms.items())
    latest = frame(nxt, action[:, env_action_order], command, bias, noise=noise)
    history = push_history(history, latest, actor.history)
    from .camera import transport
    from .depth import state_rotation
    from .randomization import advance_push
    z=nxt[:,0]+field.sample(pose[:,:2])
    camera_pose=torch.cat((pose[:,:2],z[:,None],state_rotation(nxt,pose).flatten(1)),-1)
    camera_fifo,camera_image,camera_clock=transport(field.camera,camera_pose,camera_fifo,camera_image,camera_clock,camera_params,noise)
    context=torch.cat((context[:,:-7],pose[:,2:3].cos(),pose[:,2:3].sin(),advance_push(context[:,-5:])), -1)
    return nxt, action, history, pose, next_scan, reward, cont, context, camera_fifo, camera_image, camera_clock, climb_best
  return step


def rollout(model, actor, target_critic, seed, constants, weights, env_action_order,
            horizon=16, dt=0.02, gamma=0.99, lam=0.95, noise=True, field=None,
            step_fn=None):
  """Actor: full discounted return + terminal value. Critic: detached TD(lambda).

  Caller freezes dynamics and target critic weights, preserving state gradients.
  Reuse one terrain scan at each state, including the rollout's initial state.
  """
  state, previous, history = seed["state"], seed["previous"], seed["history"]
  command, context, bias = seed["command"], seed["context"], seed["bias"]
  pose = seed.get("world_pose")
  camera_fifo=seed['camera_fifo'].reshape(-1,3,12)
  camera_image=seed['camera_image'].float().reshape(-1,1,field.camera.config.height,field.camera.config.width)/255.
  camera_clock=seed['camera_clock'].squeeze(-1)
  camera_params=seed['camera_params']
  climb_course = field.climb_course.at(pose) if 'climb_progress' in weights else None
  climb_best = seed.get('climb_best')
  def value_input(s, prev, scan):
    base = critic_input(s, command, context, prev)
    if field is not None:
      base = torch.cat((base, scan), -1)
    return base if climb_best is None else torch.cat((base, climb_best), -1)
  if step_fn is None:
    step_fn = make_imagined_step(model, actor, constants, weights, env_action_order,
                                 dt, noise, field)
  rewards, continuations, inputs, next_inputs = [], [], [], []
  scan = None if field is None else field.scan(state, pose)
  for _ in range(horizon):
    inputs.append(value_input(state, previous, scan).detach())
    state, previous, history, pose, scan, reward, cont, context, camera_fifo, camera_image, camera_clock, climb_best = step_fn(
      state, previous, history, pose, scan, command, context, bias, camera_fifo, camera_image, camera_clock, camera_params, climb_course, climb_best)
    rewards.append(reward)
    continuations.append(cont)
    next_inputs.append(value_input(state, previous, scan).detach())
  final_value = target_critic(value_input(state, previous, scan)).squeeze(-1)
  r, c = torch.stack(rewards), torch.stack(continuations)
  objective = discounted_objective(r, c, final_value, gamma)
  with torch.no_grad():
    next_values = target_critic(torch.stack(next_inputs)).squeeze(-1)
    targets = lambda_returns(r.detach(), c.detach(), next_values, gamma, lam)
  return -objective.mean(), torch.stack(inputs), targets
