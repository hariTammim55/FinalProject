"""Headless check: how well does a MyHand_Reorient policy handle a given cube size?

Runs --num-envs envs in play mode (no domain randomization, random +-90 deg
goals, 60 s episodes) until every env has finished one episode, then prints:
  - goals per episode (mean / median)
  - drop rate: episodes that ended early because the cube left the hand
  - goals per minute while the cube was held

Compare the same checkpoint at two sizes, e.g.:
  pixi run python scripts/eval_cube_size.py --edge-mm 54 --checkpoint FinalModel/model_8950.pt
  pixi run python scripts/eval_cube_size.py --edge-mm 50 --checkpoint FinalModel/model_8950.pt
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from functools import partial
from pathlib import Path

import torch

import wuji_mjlab.tasks  # noqa: F401  (registers MyHand_Reorient)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from wuji_mjlab.assets.objects.merah_putih_cube import object_cfg as cube_cfg
from wuji_mjlab.rl.runner import WujiOnPolicyRunner
from wuji_mjlab.utils.task_cfg_utils import prepare_task_cfgs

TASK_ID = "MyHand_Reorient"


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--checkpoint", type=Path, required=True)
  p.add_argument("--edge-mm", type=float, required=True, help="cube edge length in mm")
  p.add_argument("--num-envs", type=int, default=256)
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  args = p.parse_args()

  if not args.checkpoint.exists():
    raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
  torch.manual_seed(args.seed)

  env_cfg, agent_cfg = prepare_task_cfgs(TASK_ID, [], play=True)
  env_cfg.scene.num_envs = args.num_envs
  env_cfg.seed = args.seed
  # Same entity (init pose etc.), only the cube geometry/mass changes.
  env_cfg.scene.entities["object"].spec_fn = partial(cube_cfg._get_spec, args.edge_mm / 1000.0)

  env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device)
  wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner = WujiOnPolicyRunner(wrapped, asdict(agent_cfg), device=args.device)
  runner.load(str(args.checkpoint), load_cfg={"actor": True}, strict=True, map_location=args.device)
  policy = runner.get_inference_policy(device=args.device)
  cmd = env.command_manager.get_term("reorient_command")

  n = args.num_envs
  finished = torch.zeros(n, dtype=torch.bool, device=env.device)
  goals = torch.zeros(n, device=env.device)
  dropped = torch.zeros(n, dtype=torch.bool, device=env.device)
  length_s = torch.zeros(n, device=env.device)
  max_steps = int(env.max_episode_length) + 10

  obs = wrapped.get_observations()
  with torch.inference_mode():
    for _ in range(max_steps):
      prev_count = cmd.goal_reach_count.float().clone()
      prev_len = env.episode_length_buf.float().clone()
      obs, _, dones, extras = wrapped.step(policy(obs))
      new = dones.bool() & ~finished
      if new.any():
        time_out = extras["time_outs"].bool()
        goals[new] = prev_count[new]
        dropped[new] = ~time_out[new]
        length_s[new] = (prev_len[new] + 1) * env.step_dt
        finished |= new
      if finished.all():
        break

  done = finished
  g = goals[done].cpu()
  minutes = length_s[done].sum().item() / 60.0
  print(f"\ncheckpoint : {args.checkpoint}")
  print(f"cube edge  : {args.edge_mm:.1f} mm ({int(done.sum())}/{n} episodes finished)")
  print(f"goals/ep   : mean {g.mean():.2f}  median {g.median():.0f}  min {g.min():.0f}  max {g.max():.0f}")
  print(f"drop rate  : {dropped[done].float().mean().item() * 100:.1f}%")
  print(f"goals/min  : {g.sum().item() / max(minutes, 1e-6):.2f}")
  wrapped.close()


if __name__ == "__main__":
  main()
