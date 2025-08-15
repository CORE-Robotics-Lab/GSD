
from vild_main import make_env
from args_parser import * 

import h5py
import os
import numpy as np
import time
import copy
np.set_printoptions(suppress=True)

from highway_env import vehicle
from highway_env import utils


args = args_parser()
env_name = args.env_name
args.norm_obs = 0
env = make_env(args)[0]

RENDER_HUMAN = args.render
RENDER_FRAMES = False
RENDER_FRAMES = RENDER_FRAMES and not RENDER_HUMAN

tiled_latents = np.tile(np.linspace(-0.8, 0.8, 5).reshape(5, 1), (1, 5))
noise_latents = np.array([np.sort(x) for x in np.random.randn(5, 5)])
latent_values = (tiled_latents + noise_latents*0.05).reshape(-1)
# latent_values = np.linspace(-0.8, 0.8, 5)
# latent_values = [-1.0, 0, 1.0]
n_episodes = 1

class AgentVehicle(vehicle.behavior.IDMVehicle):
# class AgentVehicle(vehicle.controller.ControlledVehicle):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.target_speed = 30
        self.DISTANCE_WANTED =  vehicle.kinematics.Vehicle.LENGTH
        self.TIME_WANTED = 0.0
        self.MAX_STEERING_ANGLE = 0.1
        self.KP_LATERAL = 1.0
        self.KD_LATERAL = 2.0

    def steering_control(self, target_lane_index) -> float:
        target_lane = self.road.network.get_lane(target_lane_index)
        lane_coords = target_lane.local_coordinates(self.position)
        lane_next_coords = lane_coords[0] + self.speed * self.TAU_PURSUIT
        lane_future_heading = target_lane.heading_at(lane_next_coords)
        # Lateral position control
        lateral_speed_command = self.KP_LATERAL * (0 - lane_coords[1])
        # CUSTOM: added damping term to lateral velocity
        lateral_speed_command += - self.KD_LATERAL * self.speed * np.sin(self.heading)
        # Lateral speed to heading
        heading_command = np.arcsin(np.clip(lateral_speed_command / utils.not_zero(self.speed), -1, 1))
        heading_ref = lane_future_heading + np.clip(heading_command, -np.pi/4, np.pi/4)
        # Heading control
        heading_rate_command = self.KP_HEADING * utils.wrap_to_pi(heading_ref - self.heading)
        # Heading rate to steering angle
        slip_angle = np.arcsin(np.clip(self.LENGTH / 2 / utils.not_zero(self.speed) * heading_rate_command, -1, 1))
        steering_angle = np.arctan(2 * np.tan(slip_angle))
        steering_angle = np.clip(steering_angle, -self.MAX_STEERING_ANGLE, self.MAX_STEERING_ANGLE)
        return float(steering_angle)

rollouts = []
for ilatent, latent in enumerate(latent_values):
    for i in range(n_episodes):
        obs, done = env.reset(), False
        obss_list = [obs.copy()]
        acts_list = []
        rews_list = []
        frames_list = []

        ref_vehicle = env.unwrapped.vehicle
        env_road = env.unwrapped.road
        ref_road = copy.deepcopy(env_road)
        demo_agent = AgentVehicle(
            ref_road,
            ref_vehicle.position,
            ref_vehicle.heading,
            ref_vehicle.speed,
        )
        ref_road.vehicles = [demo_agent] + env_road.vehicles[1:]
        ACC_RANGE = env.unwrapped.action_type.ACCELERATION_RANGE
        STR_RANGE = env.unwrapped.action_type.STEERING_RANGE

        # varying behavior
        # for latent in -1, 1, behavior ranges from 1 - 6
        scaler = (latent + 1)*0.5*5 + 1
        demo_agent.DISTANCE_WANTED = vehicle.kinematics.Vehicle.LENGTH*scaler
        agent_state = 0

        t = 0
        while not done:

            # update demo with reference
            demo_agent.position = ref_vehicle.position
            demo_agent.heading = ref_vehicle.heading
            demo_agent.speed = ref_vehicle.speed
            demo_agent.impact = ref_vehicle.impact
            demo_agent.crashed = ref_vehicle.crashed

            if 'Overtake'in env_name:
                # disp_current = obs[1, 1]
                disp_current = obs[11] # for flat obs
                min_headway = demo_agent.DISTANCE_WANTED*1.5
                if agent_state == 0 and 0 < disp_current and disp_current < min_headway:
                    demo_agent.target_lane_index = ("0", "1", 0)
                    agent_state = 1
                if agent_state == 1 and -disp_current > min_headway*0.1:
                    demo_agent.target_speed = 30
                    agent_state = 2
                # desired min_headway - relative_velocity * approx lane change duration
                disp_mergestart =  min_headway - (demo_agent.speed-25)*2.5
                if agent_state == 2 and 0 < -disp_current and -disp_current > disp_mergestart:
                    demo_agent.target_lane_index = ("0", "1", 1)
                    agent_state = 3
            if 'Laneshift' in env_name:
                disp_current = obs[11] # for flat obs
                min_headway = demo_agent.DISTANCE_WANTED*1.5
                if agent_state == 0 and 0 < disp_current and disp_current < min_headway:
                    demo_agent.target_lane_index = ("0", "1", 0)
                    agent_state = 1
                if agent_state == 1 and -disp_current > min_headway*0.1:
                    demo_agent.target_speed = 30
                    agent_state = 2

            demo_agent.on_state_update(); demo_agent.act()
            action_dict = demo_agent.action.copy()
            act_acc = utils.lmap(utils.constrain(action_dict['acceleration'], *ACC_RANGE), ACC_RANGE, [-1, 1])
            act_str = utils.lmap(utils.constrain(action_dict['steering'], *STR_RANGE), STR_RANGE, [-1, 1])*0.1
            # print(t, demo_agent.speed, agent_state, f"{-disp_current: 5.2f}/{min_headway: 5.2f}", env_road.vehicles[1].speed, action_dict)
            action = np.array([act_acc, act_str])

            # action += np.random.randn(*action.shape)*0.01
            action = np.clip(action, -1, 1)
            obs, rew, done, info = env.step(action)

            obss_list.append(obs.copy())
            acts_list.append(action.copy())
            # rews_list.append(rew)
            rews_list.append(0 if not done else rew)

            if RENDER_HUMAN:
                time.sleep(0.1)
            if RENDER_FRAMES:
                frames_list.append(env.unwrapped.render())

            t += 1

        r = {
            'observations': np.array(obss_list)[:-1],
            'actions': np.array(acts_list),
            'rewards': np.array(rews_list),
            'latent': np.array(latent).reshape(1, -1),
            'frames': frames_list,
        }
        rollouts.append(r)

        print(t, np.around(r['latent'], 2), np.sum(r['rewards']),
              np.max(np.abs(r['actions'])), info)

rets = [np.sum(r['rewards']) for r in rollouts]
print(f'Return Stats: mean {np.mean(rets)} std {np.std(rets)} min {np.min(rets)} max {np.max(rets)}')

obs = np.concatenate([
    r['observations'] for r in rollouts
], axis=0)
print('obs min', obs.min(axis=0))
print('obs max', obs.max(axis=0))

DSTDIR = f"imitation_data/STRAT_h5"
os.makedirs(DSTDIR, exist_ok=True)

if RENDER_FRAMES:
    import imageio
    for ir, r in enumerate(rollouts):
        vidfname = os.path.join(DSTDIR, f"{env_name}_vid_{ir}.mp4")
        af = np.array(r['frames'])
        af = af[:, :, 50:550, :]
        imageio.mimsave(vidfname, af, fps=10)
        print('Saved', vidfname)
    framefname = os.path.join(DSTDIR, f"{env_name}_frame.png")
    imageio.imsave(framefname, rollouts[0]['frames'][0])
    print('Saved', framefname)

# import imageio
# from core.agent import Agent
# agent_test = Agent(env, render=args.render, t_max=args.t_max, test_cpu=True)
# for r in rollouts:
#     r['code'] = np.array([r['latent'][0, 0], 0])
# skills_fig = agent_test.build_skills_traces_fig(rollouts, dims=[11, 12], bounds=((-20, 70), (-2, 5)))
# imageio.imwrite(os.path.join(DSTDIR, f'{env_name.lower()}.png'), skills_fig.transpose(1, 2, 0))

from matplotlib import pyplot as plt
plt.figure(figsize=(5, 3))
plt.xlim((-60, 25)); plt.ylim((-0.5, 4.5))
colors = ['red', 'yellow', 'green', 'cyan', 'blue']
names = ['First', 'Second', 'Third', 'Fourth', 'Fifth']
for ir, r in enumerate(rollouts):
    curr_label = names[ir//5] if ir % 5 == 0 else None
    # plt.plot(np.arange(vels.shape[0]), vels, color=colors[ir//5], label=curr_label)

    poss = r['observations'][:, [11, 12]]
    poss[:, 0] *= -1
    plt.plot(poss[:, 0], poss[:, 1], color=colors[ir//5], label=curr_label)

plt.title('DriveLaneshift: Ego-car trajectories (rel. to second car)', fontsize=12)
plt.ylabel('Offset (m)', fontsize=10)
plt.xlabel('Headway (m)', fontsize=10)
plt.grid()
handles, labels = plt.gca().get_legend_handles_labels()
legs = plt.legend(handles, labels, loc='lower right', ncol=1, columnspacing=1.0, handletextpad=0.4, handlelength=0.5, fancybox=True, fontsize=10, markerscale=2)
for legobj in legs.legendHandles: legobj.set_linewidth(5)
plotfname = os.path.join(DSTDIR, f"{env_name}_demos.png")
plt.tight_layout()
plt.savefig(plotfname)
print('Saved', plotfname)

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

print(fpath, expert_actions.min(axis=0), expert_actions.max(axis=0))

assert not os.path.exists(fpath), f"{fpath} exists"
hf = h5py.File(fpath, mode='w')
hf.create_dataset('expert_states', data=expert_states)
hf.create_dataset('expert_actions', data=expert_actions)
hf.create_dataset('expert_rewards', data=expert_rewards)
hf.create_dataset('expert_masks', data=expert_masks)
hf.create_dataset('expert_codes', data=expert_codes)
hf.create_dataset('expert_ids', data=expert_ids)
