"""Go2W browser sliders with one simulation environment and bounded JPEG storage."""
import argparse
import gc
from io import BytesIO
import os
from pathlib import Path
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from play_keyboard import DEFAULT_CHECKPOINT, keyboard_command_cfg
from go2w_supermimic.core.gui import ControlState, make_server


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", "--model", type=Path)
  parser.add_argument("--onnx", type=Path)
  parser.add_argument("--port", type=int, default=8765)
  parser.add_argument("--device", default="auto", help="Simulation device (auto uses CUDA when available)")
  parser.add_argument("--terrain-kind", choices=("flat", "up", "down", "platform", "slope", "rubble"), default="rubble")
  parser.add_argument("--terrain-level", type=int, choices=range(6), default=0)
  parser.add_argument("--fps", type=int, default=50)
  parser.add_argument("--width", type=int, default=1280)
  parser.add_argument("--height", type=int, default=960)
  parser.add_argument("--shadows", action="store_true", help="Enable costly shadows/reflections")
  parser.add_argument("--steps", type=int, default=0, help="Exit after N simulation steps; 0 means until Ctrl+C")
  args = parser.parse_args(argv)
  if args.checkpoint and args.onnx:
    parser.error("Choose either --checkpoint or --onnx")
  if args.onnx:
    args.checkpoint = args.onnx
  if args.checkpoint is None:
    args.checkpoint = DEFAULT_CHECKPOINT
  if not args.checkpoint.is_file():
    parser.error(f"Model not found: {args.checkpoint}")
  if not 1 <= args.fps <= 50 or not 1 <= args.port <= 65535 or args.steps < 0:
    parser.error("Require fps 1..50, port 1..65535 and nonnegative steps")
  if args.width < 1 or args.height < 1:
    parser.error("Render width and height must be positive")
  os.environ.setdefault("MUJOCO_GL", "egl")
  os.environ.setdefault("OMP_NUM_THREADS", "1")
  import torch
  from PIL import Image
  from mjlab.envs import ManagerBasedRlEnv
  from go2w_supermimic.core.bridge import Go2WBridge
  from go2w_supermimic.core.policy import Actor
  from go2w_supermimic.core.policy import load_actor, evaluation_env_cfg

  torch.set_num_threads(1)
  if args.device == "auto":
    args.device = "cuda:0" if torch.cuda.is_available() else "cpu"
  state = ControlState()
  server = make_server(state, args.port)
  env = None
  worker = None
  try:
    teacher = False
    if args.onnx:
      from onnx_gui_runtime import load_onnx
      checkpoint, actor = load_onnx(args.onnx, vision=False)
    else:
      checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
      teacher = checkpoint.get("format") == "go2w-supermimic-teacher-v1"
      if teacher:
        from go2w_supermimic.core.terrain import SCAN_DIM, TerrainBridge
        from go2w_supermimic.teacher.env import PLATFORM_HEIGHTS, teacher_env_cfg
        from go2w_supermimic.teacher.imagine import TeacherTerrainField

        if checkpoint["config"]["teacher_task"] != "platform":
          parser.error("Teacher GUI supports the high-platform checkpoint")
        if args.terrain_kind not in ("flat", "platform"):
          parser.error("Choose --terrain-kind platform or flat for this Teacher")
        from go2w_supermimic.teacher.platform import MANEUVER_LIMITS
        state.terrain_kinds = ("flat", "platform")
        actor = Actor(checkpoint["history"], checkpoint["actor_hidden"], scan_dim=SCAN_DIM)
        actor.load_state_dict(checkpoint["actor"])
        actor.to(args.device).eval()
      else:
        actor = load_actor(checkpoint, args.device)
    actor_wheel_vel = checkpoint.get("actor_wheel_vel", False) if args.onnx else actor.actor_wheel_vel
    # Retain only metadata required to rebuild a scene, not training tensors.
    checkpoint = {k: checkpoint[k] for k in ("format", "history", "config", "env_action_order", "dt", "step")}
    checkpoint["actor_wheel_vel"] = actor_wheel_vel
    def build_scene(kind, level):
      if teacher:
        cfg = teacher_env_cfg("platform", 1, checkpoint["config"]["seed"], level,
                              checkpoint["history"])
        generator = cfg.scene.terrain.terrain_generator
        generator.sub_terrains = {kind: generator.sub_terrains[kind]}
        for event in ("base_com", "encoder_bias", "foot_friction"):
          cfg.events.pop(event, None)
        state.speed, state.lateral_speed, state.turn_speed = MANEUVER_LIMITS
      else:
        cfg = evaluation_env_cfg(checkpoint, level, kind)
      cfg.scene.num_envs = 1
      # Interactive playback continues through falls, contacts and course exits.
      # mjlab disallows further steps after a termination with auto_reset=False.
      cfg.auto_reset = False
      cfg.terminations = {}
      # Playback only needs the actor: no training rewards, terrain reward scans,
      # critic observations or training metrics are consumed by the GUI.
      cfg.rewards = {}
      cfg.metrics = {}
      cfg.observations.pop("critic", None)
      cfg.episode_length_s = 1e9
      cfg.commands["twist"] = keyboard_command_cfg(state)
      cfg.viewer.width, cfg.viewer.height = args.width, args.height
      cfg.viewer.enable_shadows = args.shadows
      cfg.viewer.enable_reflections = args.shadows
      cfg.viewer.distance, cfg.viewer.elevation, cfg.viewer.azimuth = 2.5, -20., 140.
      new_env = ManagerBasedRlEnv(cfg=cfg, device=args.device, render_mode="rgb_array")
      bridge = (TerrainBridge(new_env, TeacherTerrainField.from_env(new_env, preserve_negative=True))
                if teacher else Go2WBridge(new_env))
      if checkpoint["env_action_order"] != bridge.to_env or abs(checkpoint["dt"] - new_env.step_dt) > 1e-8:
        new_env.close()
        raise ValueError("Checkpoint action order/control timestep mismatch")
      obs, _ = new_env.reset()
      return new_env, bridge, obs

    def scene_metadata(kind, level):
      scene = f"{kind} · 等级 {level}"
      if teacher:
        scene = f"高台 · {PLATFORM_HEIGHTS[level] * 100:.0f} cm" if kind == "platform" else "平地"
      return dict(scene=scene, terrain_kind=kind, terrain_level=level)

    kind, level = args.terrain_kind, args.terrain_level
    env, bridge, obs = build_scene(kind, level)
    metadata = dict(checkpoint=args.checkpoint.name, iteration=checkpoint["step"],
                    terrain=teacher or checkpoint["format"] == "go2w-terrain-policy-v1",
                    teacher=teacher, device=args.device,
                    render_width=args.width, render_height=args.height,
                    teacher_reward_revision=checkpoint["config"].get("platform_reward_revision", 1),
                    command_limits=[state.speed, state.lateral_speed, state.turn_speed],
                    terrain_revision=checkpoint["config"].get("terrain_revision", 1))
    metadata.update(scene_metadata(kind, level))
    state.publish([0., 0., 0.], 0, **metadata)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    print(f"Go2W GUI ready: http://127.0.0.1:{server.server_port}/", flush=True)
    print(f"One environment on {args.device}. Ctrl+C exits. Commands expire after 2 seconds without a browser heartbeat.", flush=True)
    step, next_render = 0, 0.
    stats_since = time.monotonic()
    stats_step, frames = 0, 0
    render_fps = realtime_factor = 0.
    with torch.inference_mode():
      while not args.steps or step < args.steps:
        began = time.monotonic()
        selection = state.take_scene()
        if selection is not None:
          # Release the old simulator before constructing the new one.
          state.clear()
          env.close()
          del bridge, obs
          d = None
          env = None
          gc.collect()
          if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
          kind, level = selection
          env, bridge, obs = build_scene(kind, level)
          metadata.update(scene_metadata(kind, level))
          state.finish_scene()
          stats_since = next_render = time.monotonic()
          stats_step, frames = step, 0
        if state.take_reset():
          obs, _ = env.reset()
        with state.lock:
          paused = state.paused
        if not paused:
          actor_obs = obs["actor"]
          if teacher:
            scan = bridge.field.scan(bridge.state(), bridge.pose())
            actor_obs = torch.cat((actor_obs, scan), dim=-1)
          action = actor(actor_obs)
          if not torch.isfinite(action).all():
            raise RuntimeError("Non-finite policy action")
          obs, _, terminated, truncated, _ = env.step(bridge.env_action(action))
          if not torch.isfinite(obs["actor"]).all():
            raise RuntimeError("Non-finite observation")
          step += 1
        d = bridge.robot.data
        actual = [d.root_link_lin_vel_b[0, 0].item(), d.root_link_lin_vel_b[0, 1].item(),
                  d.root_link_ang_vel_b[0, 2].item()]
        state.publish(actual, step, render_fps=render_fps, realtime_factor=realtime_factor, **metadata)
        if began >= next_render:
          # Only the simulation thread touches the native renderer camera.
          with state.lock:
            azimuth, elevation, distance = state.camera
          camera = env._offline_renderer._cam
          camera.azimuth, camera.elevation, camera.distance = azimuth, elevation, distance
          buffer = BytesIO()
          Image.fromarray(env.render()).save(buffer, format="JPEG", quality=92, subsampling=0)
          with state.lock:
            state.jpeg = buffer.getvalue()
          frames += 1
          # Schedule from frame start, not completion: rendering time is part
          # of the frame budget rather than an extra delay on every frame.
          next_render += 1 / args.fps
          if next_render < began:
            next_render = began + 1 / args.fps
        now = time.monotonic()
        if now - stats_since >= 1.:
          render_fps = frames / (now - stats_since)
          realtime_factor = (step - stats_step) * env.step_dt / (now - stats_since)
          frames, stats_step, stats_since = 0, step, now
        time.sleep(max(0., env.step_dt - (time.monotonic() - began)))
    print(f"Render: {render_fps:.1f} FPS | realtime: {realtime_factor:.2f}x", flush=True)
  except KeyboardInterrupt:
    print("Closing Go2W GUI.", flush=True)
  finally:
    state.clear()
    if worker is not None:
      server.shutdown()
      worker.join(timeout=2.)
    server.server_close()
    if env is not None:
      env.close()


if __name__ == "__main__":
  main()
