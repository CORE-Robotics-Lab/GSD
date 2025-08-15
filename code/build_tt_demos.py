
from vild_main import make_env
from args_parser import * 

import itertools
import gym
import torch
import h5py
import os
import numpy as np
import time
from matplotlib import pyplot as plt
np.set_printoptions(suppress=True)

args = args_parser()
env_name = args.env_name
env = make_env(args)[0]
demo_np_random = np.random.RandomState(args.seed+42)

RENDER_HUMAN = args.render
RENDER_FRAMES = False
RENDER_FRAMES = RENDER_FRAMES and not RENDER_HUMAN

assert 'TT' in env_name

from my_utils.ttsim.utils.misc import loadNetworks, add_dim_last, loadObject
from my_utils.ttsim.utils.misc import extract_traj_separate, extract_traj_merged
from my_utils.ttsim.utils.nn_numpy import forward_pass
import pybullet as p

# TT_v0.pkl, demos from lab exp
# DPATH = "logsarchive/tt/11_34_38_data.pkl"
# TT_v1.pkl, demos for lob after bounce fix in factor graph
# DPATH = "logsarchive/ttstrokes/20240514/test_lob/lob_test/17_44_21_data.pkl"
# TT_v2.pkl, demos for push after bounce fix in factor graph
# DPATH = "logsarchive/ttstrokes/20240514/test_ball_contact/test_ball_contact_reset/15_24_50_data.pkl"
# TT_v3.pkl, demos for push + lob
DPATH = [
    # "logsarchive/ttstrokes/20240514/test_lob/lob_test/17_44_21_data.pkl",
    # "logsarchive/ttstrokes/20240514/test_ball_contact/test_ball_contact_reset/15_24_50_data.pkl",
    # "logsarchive/ttstrokes/eval0527/lobzero/17_25_12_data.pkl",
    # TT_v4.pkl, demos for push + lob with cleaner data
    "logsarchive/ttstrokes/20240516/lob/lob_high_n1/21_42_11_data.pkl",
    "logsarchive/ttstrokes/20240516/push/push_high_n1/21_39_23_data.pkl",
    # TT_v5.pkl, same as v4 except with fewer demos per style
]
PPATH = "logsarchive/tt/trained_bc_delta.pkl"

class BCReplayAgent:
    def __init__(self, modelfname, demosfname, replay=False, demo_id=-1, delta_command=True):
        self.freq = 100
        self.model = loadNetworks(modelfname)[0]
        if isinstance(demosfname, str):
            self.raw_data = loadObject(demosfname)
        elif isinstance(demosfname, list):
            self.raw_data = []
            for dfn in demosfname:
                self.raw_data.extend(loadObject(dfn))

        tids = [1, 2, 3, 4, 5, 12, 13, 14, 15, 16]
        self.raw_data = [self.raw_data[tid] for tid in tids]

        self.trajs_separate = [extract_traj_separate(*x, delta_command, target_delta=1/self.freq) for x in self.raw_data]
        self.trajs_merged = [extract_traj_merged(*x, delta_command, target_delta=1/self.freq) for x in self.raw_data]
        self.replay = replay
        self.demo_id = demo_id
        self.delta_command = delta_command
        self.reset()

    def reset(self):
        if self.demo_id >= len(self.raw_data):
            print("demo_id is out of range, setting to -1")
            self.demo_id = -1
            self.demo_actions = None

        if self.demo_id != -1:
            self.demo_actions = self.trajs_separate[self.demo_id][-1].copy()
            # self.demo_actions = self.trajs_merged[self.demo_id][1].copy()

        if self.replay:
            assert self.demo_id != -1, 'Need to provide valid demo_id for replay mode!'

    def draw_action(self, state, step):
        if self.replay and self.demo_id != -1:
            if step < len(self.demo_actions):
                # action, pdone = self.demo_actions[-1].copy(), False
                action, pdone = self.demo_actions[step].copy(), False
            else:
                action, pdone = self.demo_actions[-1].copy(), True
        else:
            action, pdone = self._get_policy_action(state).copy(), False

        # if self.delta_command:
        #     # clip to within limit for actual agent
        #     action = np.clip(action, -0.04, 0.04)

        return action, pdone

    def _get_policy_action(self, state):
        a = forward_pass(self.model, add_dim_last(state), False, False)[:, 0]
        return a

agent = BCReplayAgent(PPATH, DPATH, demo_id=0, replay=True, delta_command=True)
# agent = BCReplayAgent(PPATH, DPATH, demo_id=0, replay=True, delta_command=False)

# latent_values = np.linspace(-1, 1, 5)
# latent_values = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
latent_values = range(len(agent.raw_data))
n_episodes = 1

# misc: visualize demo ball trajectories
# p.removeAllUserDebugItems(physicsClientId=env.unwrapped.pcid)
# # for did in [0]:
# for did in latent_values:
#     # _, _, bpos, _ = agent.raw_data[did]
#     # bpos = bpos[:, 1:].copy()
#     dobss, _, _ = agent.trajs_merged[agent.demo_id]
#     bpos = dobss[:, 7:].copy()
#     bpos += env.unwrapped.ballpos_offset_real2sim
#     for a, b in zip(bpos[:-1], bpos[1:]):
#         p.addUserDebugLine(a, b, [1, 1, 1], 0.1, physicsClientId=env.unwrapped.pcid)

rollouts = []
# frames = []
for latent in latent_values:

    for i in range(n_episodes):
        obs, done = env.reset(), False
        obss_list = [obs.copy()]
        acts_list = []
        rews_list = []
        info_list = []

        # xx
        polstate = None
        agent.demo_id = latent
        agent.reset()

        t = 0
        while not done:

            action, polstate = agent.draw_action(obs, t)
            # action += demo_np_random.randn(*action.shape)*0.002
            # action += demo_np_random.randn(*action.shape)*0.01

            obs, rew, done, info = env.step(action)

            dobss, _, _ = agent.trajs_merged[agent.demo_id]
            if t == dobss.shape[0]-1:
                done = True
            env.set_state_from_obs(dobss[t])
            obs = dobss[t]
            rew, info = env.get_reward_and_info(dobss[:t])

            obss_list.append(obs.copy())
            acts_list.append(action.copy())
            # rews_list.append(rew)
            rews_list.append(0 if not done else rew)
            info_list.append(info.copy())

            if RENDER_HUMAN:
                env.render()
                time.sleep(0.0001)
            # frames.append(env.render(mode='rgb_array'))
            t += 1

        r = {
            'observations': np.array(obss_list)[:-1],
            'actions': np.array(acts_list),
            'rewards': np.array(rews_list),
            'infos': info_list,
            'latent': np.array(latent).reshape(1, -1),
        }
        rollouts.append(r)

        print(t, np.around(r['latent'], 2), np.sum(r['rewards']),
              np.mean(r['observations'][:, -3:], axis=0),
              np.max(np.abs(r['actions'])), r['infos'][-1])

        # add trajectories
        bposs = np.array(obss_list)[:, -3:]
        bposs += env.unwrapped.ballpos_offset_real2sim
        for a, b in zip(bposs[:-1], bposs[1:]):
            tid = p.addUserDebugLine(a, b, [1, 0, 0], 0.1)

# rets = [np.sum(r['rewards']) for r in rollouts]
# print(f'Return Stats: mean {np.mean(rets)} std {np.std(rets)} min {np.min(rets)} max {np.max(rets)}')
# assert np.min(rets) >= 1, 'Bad demos'

# trash all old data and save the true demos
rollouts = []
for did, (obss, acts, _) in enumerate(agent.trajs_merged):
    rollouts.append({
        'observations': obss,
        'actions': acts,
        'rewards': np.zeros(obss.shape[0]),
        'infos': [],
        'latent': np.array([float(did)]).reshape(1, -1),
    })

DSTDIR = f"imitation_data/STRAT_h5"
os.makedirs(DSTDIR, exist_ok=True)

expert_states = np.concatenate([d['observations'] for d in rollouts], axis=0)
expert_actions = np.concatenate([d['actions'] for d in rollouts], axis=0)
expert_rewards = np.concatenate([d['rewards'] for d in rollouts], axis=0)
expert_masks_list = []
for d in rollouts:
    expert_masks_list.append(np.ones_like(d['observations'][:-1, 0]))
    expert_masks_list.append(np.zeros_like(d['observations'][-1:, 0]))
expert_masks = np.concatenate(expert_masks_list, axis=0)
expert_codes = np.concatenate([d['latent'] for d in rollouts], axis=0)
expert_ids = np.concatenate([np.ones_like(d['rewards'])*i for i, d in enumerate(rollouts)], axis=0)

fname = f"{env_name}_vx.h5"
fpath = os.path.join(DSTDIR, fname)
assert not os.path.exists(fpath)

hf = h5py.File(fpath, mode='w')
hf.create_dataset('expert_states', data=expert_states)
hf.create_dataset('expert_actions', data=expert_actions)
hf.create_dataset('expert_rewards', data=expert_rewards)
hf.create_dataset('expert_masks', data=expert_masks)
hf.create_dataset('expert_codes', data=expert_codes)
hf.create_dataset('expert_ids', data=expert_ids)

print(fpath, expert_actions.min(axis=0), expert_actions.max(axis=0))
