
from highway_env.envs import HighwayEnv
from highway_env import utils
from highway_env.vehicle.kinematics import Vehicle
from highway_env.vehicle.behavior import IDMVehicle
from highway_env.vehicle.controller import ControlledVehicle
from highway_env.road.road import Road, RoadNetwork
import numpy as np
import copy
from gymnasium.wrappers import StepAPICompatibility


class DriveOvertake(HighwayEnv):

    def default_config(cls) -> dict:
        config = super().default_config()
        config.update({

            "observation": {
                "type": "Kinematics",
                "features": ["presence", "x", "y", "vx", "vy", "cos_h", "sin_h", "long_off", "lat_off", "ang_off"],
                # "features_range": {
                #     "presence": [0, 1],
                #     "x": [-10, 10],
                #     "y": [-10, 10],
                #     "vx": [-10, 10],
                #     "vy": [-10, 10],
                #     "cos_h": [-10, 10],
                #     "sin_h": [-10, 10],
                #     "long_off": [-10, 10],
                #     "lat_off": [-10, 10],
                #     "ang_off": [-10, 10],
                #     # "x": [-100, 100],
                #     # "y": [-100, 100],
                #     # "vx": [-20, 20],
                #     # "vy": [-20, 20]
                # },
                "absolute": False,
                "normalize": False,
                "see_behind": True,
                "vehicles_count": 2,
            },
            "action": {
                "type": "ContinuousAction"
            },
            "lanes_count": 2,
            "controlled_vehicles": 1,
            "simulation_frequency": 15,  # [Hz]
            "policy_frequency": 1,  # [Hz]
            "other_vehicles_type": "highway_env.vehicle.behavior.ControlledVehicle",
            "screen_width": 600,  # [px]
            "screen_height": 150,  # [px]
            "centering_position": [0.5, 0.5],
            "scaling": 5.5,
            "record_history": False,
            "show_trajectories": False,
            "render_agent": True,
            "offscreen_rendering": False,

            "duration": 50,  # [s]
            "offroad_terminal": False,
            "tgtspeed": 30,
            "tgtspeed_rewrange": 5,
        })
        return config

    def _create_vehicles(self) -> None:
        """Create some new random vehicles of a given type, and add them on the road."""

        self.PERCEPTION_DISTANCE = np.inf

        self.controlled_vehicles = []

        lane_0 = self.road.network.get_lane(('0', '1', 0))
        lane_1 = self.road.network.get_lane(('0', '1', 1))
        
        x0 = 0
        
        vehicle = Vehicle(
            self.road,
            speed=25.0,
            position=lane_1.position(x0, 0),
            heading=lane_1.heading_at(x0),
        )
        vehicle = self.action_type.vehicle_class(self.road, vehicle.position, vehicle.heading, vehicle.speed)
        vehicle.color = (50, 200, 0)
        self.controlled_vehicles.append(vehicle)
        self.road.vehicles.append(vehicle)

        # ov1 = IDMVehicle(
        ov1 = ControlledVehicle(
            self.road,
            speed=25.0,
            position=lane_1.position(x0 + Vehicle.LENGTH*10, 0),
            heading=lane_1.heading_at(x0 + Vehicle.LENGTH*10),
            target_speed=25.0,
            )
        self.road.vehicles.append(ov1)

        # breakpoint()

        # ov2 = IDMVehicle(
        #     self.road,
        #     speed=25.0,
        #     position=lane_0.position(x0 + Vehicle.LENGTH*16, 0),
        #     heading=lane_0.heading_at(x0 + Vehicle.LENGTH*16),
        #     target_speed=25.0,
        #     )
        # self.road.vehicles.append(ov2)

    def _create_road(self) -> None:
        self.road = Road(network=RoadNetwork.straight_road_network(self.config["lanes_count"], speed_limit=30),
                         np_random=self.np_random, record_history=self.config["record_history"])

    def _is_terminated(self):
        return False

    def _reward(self, action):
        safe_rew = 1-float(self.vehicle.crashed)
        onroad_rew = float(self.vehicle.on_road)

        neighbours = self.road.network.all_side_lanes(self.vehicle.lane_index)
        lane = self.vehicle.lane_index[2]
        rightlane_rew = lane / max(len(neighbours) - 1, 1)

        tgtspeed_rew = 1 - abs(self.vehicle.speed - self.config["tgtspeed"]) / self.config["tgtspeed_rewrange"]
        tgtspeed_rew = np.clip(tgtspeed_rew, 0, 1)

        reward = safe_rew + rightlane_rew + onroad_rew + tgtspeed_rew
        # print(safe_rew, rightlane_rew, onroad_rew, tgtspeed_rew)
        return reward

    def clean_obs_inplace(self, obs):
        obs[0, 1] = 0
        obs[0, 7] = 0
        obs[1, 7] = 0
        return obs

    def reset(self, *args, **kwargs):
        self.history = []
        obs, info = super().reset(*args, **kwargs)
        self.clean_obs_inplace(obs)

        obs_h = copy.deepcopy(obs)
        self.history.append([obs_h, None])

        return obs, info

    def step(self, action, *args, **kwargs):
        act = copy.deepcopy(action)
        self.history[-1][1] = act

        obs, rew, term, trunc, info = super().step(action, *args, **kwargs)
        self.clean_obs_inplace(obs)

        # we stop the vehicle if it goes off the road
        # but the env does not terminate
        if not self.vehicle.on_road:
            self.vehicle.crashed = True

        obs_h = copy.deepcopy(obs)
        self.history.append([obs_h, None])

        # info.update(self.calc_misc_info())
        info = self.calc_misc_info()

        return obs, rew, term, trunc, info

    def calc_misc_info(self):
        info = {}
        # calc overtake headway and mergeback headway

        egoposs = np.array([obs[0, 1:3] for obs, _ in self.history])
        otvposs = np.array([obs[1, 1:3] for obs, _ in self.history])
        egolids = np.array([self.road.network.get_closest_lane_index(pos)[2] for pos in egoposs])
        
        min_headway = None
        # check last point where headway remains greater than CAR length
        # consider all points before that, search for last lane change
        # measure headway at that point
        behind_ts = (otvposs[:, 0] > Vehicle.LENGTH).tolist()
        if True in behind_ts:
            behind_ti_last = len(behind_ts) - 1 - behind_ts[::-1].index(True)
            behind_lanechanges = [_ for _ in zip(egolids[:behind_ti_last-1], egolids[1:behind_ti_last])]
            if (1, 0) in behind_lanechanges:
                lanechange_ti_last = len(behind_lanechanges) - 1 - behind_lanechanges[::-1].index((1, 0))
                min_headway = otvposs[lanechange_ti_last][0]
                if min_headway > 0:
                    min_headway = min_headway

        headway_mergeback = None
        # check first point where -headway becomes greater than CAR length
        # consider all points after that, search for first lane change
        # measure headway at that point
        ahead_ts = (-otvposs[:, 0] > Vehicle.LENGTH).tolist()
        if True in ahead_ts:
            ahead_ti_first = ahead_ts.index(True)
            ahead_lanechanges = [_ for _ in zip(egolids[ahead_ti_first:-1], egolids[ahead_ti_first+1:])]
            if (0, 1) in ahead_lanechanges:
                lanechange_ti_first = ahead_ti_first + ahead_lanechanges.index((0, 1))
                # distance at which vehicle enters the lane is change + 1
                headway_mergeback = -otvposs[lanechange_ti_first+1][0]
                if headway_mergeback > 0:
                    headway_mergeback = headway_mergeback

        info['mean_headway'] = None
        if min_headway is not None and headway_mergeback is not None:
            info['mean_headway'] = (min_headway + headway_mergeback)/2
        else:
            info['mean_headway'] = np.abs(otvposs[0, 0])*2
        info['mean_headway'] = float(info['mean_headway'])

        return info


class DriveLaneshift(DriveOvertake):

    def _reward(self, action):
        safe_rew = 1-float(self.vehicle.crashed)
        onroad_rew = float(self.vehicle.on_road)

        neighbours = self.road.network.all_side_lanes(self.vehicle.lane_index)
        lane = self.vehicle.lane_index[2]
        leftlane_rew = 1 - lane / max(len(neighbours) - 1, 1)

        tgtspeed_rew = 1 - abs(self.vehicle.speed - self.config["tgtspeed"]) / self.config["tgtspeed_rewrange"]
        tgtspeed_rew = np.clip(tgtspeed_rew, 0, 1)

        reward = safe_rew + leftlane_rew + onroad_rew + tgtspeed_rew
        # print(safe_rew, leftlane_rew, onroad_rew, tgtspeed_rew)
        return reward

    def _task_complete(self):
        otvposs = np.array([obs[1, 1:3] for obs, _ in self.history])

        bool_safe = not self.vehicle.crashed
        bool_onroad = self.vehicle.on_road
        bool_overtake = otvposs[-1, 0] <= Vehicle.LENGTH
        bool_leftlane = self.vehicle.lane_index[2] == 0

        # print('safe', bool_safe, end=' ')
        # print('onroad', bool_onroad, end=' ')
        # print('overtake', bool_overtake, end=' ')
        # print('leftlane', bool_leftlane)

        return bool_safe and bool_onroad and bool_overtake and bool_leftlane

    def calc_misc_info(self):
        info = {}
        # calc overtake headway and mergeback headway

        egoposs = np.array([obs[0, 1:3] for obs, _ in self.history])
        otvposs = np.array([obs[1, 1:3] for obs, _ in self.history])
        egolids = np.array([self.road.network.get_closest_lane_index(pos)[2] for pos in egoposs])
        
        min_headway = None
        # check last point where headway remains greater than CAR length
        # consider all points before that, search for last lane change
        # measure headway at that point
        behind_ts = (otvposs[:, 0] > Vehicle.LENGTH).tolist()
        if True in behind_ts:
            behind_ti_last = len(behind_ts) - 1 - behind_ts[::-1].index(True)
            behind_lanechanges = [_ for _ in zip(egolids[:behind_ti_last-1], egolids[1:behind_ti_last])]
            if (1, 0) in behind_lanechanges:
                lanechange_ti_last = len(behind_lanechanges) - 1 - behind_lanechanges[::-1].index((1, 0))
                min_headway = otvposs[lanechange_ti_last][0]
                if min_headway > 0:
                    min_headway = min_headway

        # info['min_headway'] = min_headway if min_headway is not None else np.abs(otvposs[0, 0])*2

        if self._task_complete() and min_headway is not None:
            info['min_headway'] = float(min_headway)
        else:
            info['min_headway'] = 100

        return info


class LegacyWrapper(StepAPICompatibility):
    def __init__(self, env):
        super().__init__(env, output_truncation_bool=False)

    def reset(self, *args, **kwargs):
        obs, _ = super().reset(*args, **kwargs)
        return obs
    
    def seed(self, seed):
        pass

    def render(self, *args, **kwargs):
        pass
