
import gym

import gym.spaces
import pybullet as p
import pybullet_data as pd
import numpy as np
import time
import os

# debug
# from sim.arm.config import WAMConfig
# from sim.arm.joint_profile import JointProfiler

class TT(gym.Env):

    def __init__(self, render_mode):

        self.pcid = None
        self.render_mode = render_mode
        self.timestep = 1/200

        if self.render_mode == 'human':
            self.pcid = p.connect(p.GUI)
        else:
            self.pcid = p.connect(p.DIRECT)

        p.setTimeStep(self.timestep, physicsClientId=self.pcid)

        # print(pd.getDataPath())

        p.setAdditionalSearchPath(os.path.join(os.path.dirname(__file__), "ttsim"), physicsClientId=self.pcid)
        # p.setRealTimeSimulation(0, physicsClientId=self.pcid) # KM: remove this line and enable stepSimulation and sleep for real-time sim

        p.setGravity(0, 0, -9.8, physicsClientId=self.pcid)
        # table_orientation = p.getQuaternionFromEuler([0,0,np.pi/2], physicsClientId=self.pcid)
        table_orientation = p.getQuaternionFromEuler([0,0,0], physicsClientId=self.pcid)
        self.table_id = p.loadURDF("assets/sport/table_tennis/table.urdf", baseOrientation=table_orientation, useFixedBase=1, physicsClientId=self.pcid)

        self.ball_id = p.loadURDF("assets/sport/table_tennis/ball.urdf", [0, -1, 2.1], physicsClientId=self.pcid)
        self.robot_id = p.loadURDF("assets/sport/table_tennis/wam7.urdf",
                                #    [0, -1.95, 3], p.getQuaternionFromEuler([np.pi, 0, -np.pi/2], physicsClientId=self.pcid)
                                #    [1.95, 0, 3], [1, 0, 0, 0],
                                # move it back a bit to be closer to the real robot setup
                                #    [2.21, 0, 3], [1, 0, 0, 0],
                                # move it back further, and above
                                   [2.24, 0, 3.01], [1, 0, 0, 0],
                                   useFixedBase=1, physicsClientId=self.pcid)

        # ground plane, to avoid the ball from falling through
        p.loadURDF("assets/plane.urdf", [0, 0, 0], baseOrientation=p.getQuaternionFromEuler([0,0,0]), physicsClientId=self.pcid)

        # to align with the front panel of the robot
        # 1.75 + 0.23
        # 1.78 + 0.23 # move back again
        # p.loadURDF("assets/plane.urdf", 
        #             [2.01, 0, 0],
        #             baseOrientation=p.getQuaternionFromEuler([0,-np.pi/2,0]),
        #             physicsClientId=self.pcid)

        # to align with the top plane of the robot
        # p.loadURDF("assets/plane.urdf",
        #             [0, 0, 2.01],
        #             baseOrientation=p.getQuaternionFromEuler([0,0,0]),
        #             physicsClientId=self.pcid)

        # to align with the side of the table
        # p.loadURDF("assets/plane.urdf", 
        #             [0, 0.7625, 0],
        #             baseOrientation=p.getQuaternionFromEuler([-np.pi/2,0,0]),
        #             physicsClientId=self.pcid)

        # jp = JointProfiler(
        #     p, self.robot_id, WAMConfig()
        # ) # separate tracking thread

        # self.paddle_id = p.loadURDF("assets/sport/table_tennis/racket.urdf", physicsClientId=self.pcid)
        # ho = p.getQuaternionFromEuler([0, -np.pi/2, 0], physicsClientId=self.pcid) # -1.57
        # self.paddle_cid = p.createConstraint(self.paddle_id, -1, -1, -1, p.JOINT_FIXED, [0,0,0], [0,0,0.1], [0.0, 0.0, 0.0], ho, physicsClientId=self.pcid)

        # controller_state_ = None
        # # Data logging and loader
        # if LOGGING:
        #     traj_logger = TrajectoryLogger()
        # if REPLAY_DATA:
        #     traj_loader = TrajectoryLoader()      # set data_source='drake' for Drake trajectory loading
        #     test_data = traj_loader.load_data("paddle_traj_0.json")

        ### ARM config ========================================================
        self.end_effector_index = 8

        # TODO: fix from vrdemo?
        self.j_idx = []  # joint_id
        self.jn = []  # name
        self.ll = []  # lower limits (null space)
        self.ul = []  # upper limits (null space)
        self.jr = []  # joint ranges = self.ul - self.ll?
        self.rp = [0.558, -0.242, 2.451, 0.995, -3.13, -0.410, 0.00179]
        self.jd = []  # joint damping coefficients
        self.tl = []  # torque limits
        self.disp_limit = 0.1

        num_joints = p.getNumJoints(self.robot_id, physicsClientId=self.pcid)
        for joint_idx in range(num_joints):
            joint_info = p.getJointInfo(self.robot_id, joint_idx, physicsClientId=self.pcid)

            name, type, damping, lower_limit, upper_limit, max_torque = [
                joint_info[i] for i in [1, 2, 6, 8, 9, 10]
            ]
            # print(joint_idx, name, type, damping, lower_limit, upper_limit, max_torque)

            if type == p.JOINT_FIXED:
                continue

            self.j_idx.append(joint_idx)
            self.jn.append(name)
            self.ll.append(lower_limit)
            self.ul.append(upper_limit)
            self.jr.append(upper_limit - lower_limit)
            self.rp.append(0.0)
            self.jd.append(damping)
            self.tl.append(max_torque)

        self.pos_ids = [
            # p.addUserDebugParameter("pos_x", -1, 1, -0.021, physicsClientId=self.pcid),
            p.addUserDebugParameter("pos_x", -1, 3, 1.95, physicsClientId=self.pcid),
            # p.addUserDebugParameter("pos_y", -2.95, -0.95, -1.434, physicsClientId=self.pcid),
            p.addUserDebugParameter("pos_y", -2, 2, -0.2, physicsClientId=self.pcid),
            p.addUserDebugParameter("pos_z", 0.5, 1.4, 1.173, physicsClientId=self.pcid),
        ]

        self.orn_id = p.addUserDebugParameter("roll", -np.pi, np.pi, physicsClientId=self.pcid)

        self.ballpos_offset_real2sim = np.array([0.23, 0,  0.76])

        # self.ARM_IN_SWING = False
        # self.itert = 0
        # self.swing_horizon = int(0.3 * 240)  # 0.3 second (swing end)

        self.IK_TARGET = False
        # self.DELTA_COMMMAND = False
        self.DELTA_COMMMAND = True

        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(len(self.j_idx) + 3,))
        self.action_space = gym.spaces.Box(low=-1, high=1, shape=(len(self.j_idx),))
        self.seed(None)

    def _reset_robot(self):
    
        self.arm_start_pos_active = np.array([1.07324994, 0.24489184, 0.01774311, 1.33378318, 0.21701996, 0.01861214, 1.29051498])
    
        num_joints = p.getNumJoints(self.robot_id, physicsClientId=self.pcid)
        jqs = np.zeros((num_joints))
        jqs[self.j_idx] = self.arm_start_pos_active
        for joint_idx in range(num_joints):
            p.resetJointState(self.robot_id, joint_idx, jqs[joint_idx], physicsClientId=self.pcid)
            p.setJointMotorControl2(self.robot_id, joint_idx, controlMode=p.VELOCITY_CONTROL, force=0.5, physicsClientId=self.pcid)

    def _reset_ball(self):

        # for lab exp demos
        # ball_init_pos = np.array([-1.85387278, -0.09942571,  0.39])
        # ball_init_vel = np.array([ 6.3, -1.15,  1.95])
        # ball_init_vel += self.np_random.normal(size=[3])*np.array([0.1, 0.05, 0])

        # for demos from KM
        # ball_init_pos = np.array([-1.85387278, -0.09942571,  0.40])
        # ball_init_vel = np.array([ 6.0, -0.95,  1.7])
        # ball_init_vel += self.np_random.normal(size=[3])*np.array([0.1, 0.05, 0])

        # for demos from last collection
        ball_init_pos = np.array([-1.85387278, -0.09942571,  0.41])
        ball_init_vel = np.array([ 5.75*0.92, -0.8*0.92,  1.8])
        ball_init_vel += self.np_random.normal(size=[3])*np.array([0.1, 0.05, 0.05])

        self.ball_start_pos = ball_init_pos + self.ballpos_offset_real2sim
        self.ball_start_lin_vel = ball_init_vel
        self.ball_start_ang_vel = [0, 0, 0]

        p.resetBasePositionAndOrientation(self.ball_id, self.ball_start_pos, [0, 0, 0, 1], physicsClientId=self.pcid)
        p.resetBaseVelocity(self.ball_id, self.ball_start_lin_vel, self.ball_start_ang_vel, physicsClientId=self.pcid)

    def _apply_ball_forces(self):
        # coefficients obtained from: https://arxiv.org/pdf/2109.03100.pdf
        drag_coef = 0.47
        density_air = 1.29  # kg/m^3
        lift_coef = 0.4
        r1 = 0.02  # radius
        mass = 0.0027 # kg
        # g = 10 # m/s^2
        g = 0 # m/s^2 # gravity is applied by the sim
        A = np.pi * r1 * r1

        pos, _ = p.getBasePositionAndOrientation(self.ball_id, physicsClientId=self.pcid)
        v, w = p.getBaseVelocity(self.ball_id, physicsClientId=self.pcid)
        v, w = np.array(v), np.array(w)

        F_d = -0.5 * drag_coef * density_air * A * np.linalg.norm(v) * v  # drag
        F_m = 0.5 * lift_coef * density_air * A * r1 * np.cross(w, v)  # magnus force
        F_g = mass * np.array([0, 0, -g])

        p.applyExternalForce(self.ball_id, -1, F_d + F_m + F_g, pos, p.WORLD_FRAME, physicsClientId=self.pcid)

    def _enable_swing(self):
        if self.ARM_IN_SWING:
            return
        # if ball is in hitting distance swing is enabled
        ball_pos, _ = p.getBasePositionAndOrientation(self.ball_id, physicsClientId=self.pcid)
        ball_pos = np.array(ball_pos)

        centroid = np.array([0, -1.62, 1.286])
        dh_side = 0.2 * np.sqrt(3)  # \frac{\sqrt{3}}{2} a

        if (ball_pos >= (centroid - dh_side)).all() and (
            ball_pos <= (centroid + dh_side)
        ).all():
            self.ARM_IN_SWING = True
            self.itert = 0

    def _arm_controller(self, action):
        # hitting plane definition
        # pos = [p.readUserDebugParameter(id, physicsClientId=self.pcid) for id in self.pos_ids]
        # roll = p.readUserDebugParameter(self.orn_id, physicsClientId=self.pcid)
        # orn = p.getQuaternionFromEuler([roll, -np.pi, 0], physicsClientId=self.pcid)  # face downwards

        # if self.ARM_IN_SWING:  # assume hitting plane has been reached
        #     pos[1] -= 0.2 * np.sin(np.pi * (self.itert / self.swing_horizon))
        #     joint_poses = p.calculateInverseKinematics(self.robot_id, self.end_effector_index, pos,physicsClientId=self.pcid)
        #     target_vel = 2.5 * np.cos(np.pi * (self.itert / self.swing_horizon))
        #     self.itert += 1
        #     if self.itert > self.swing_horizon:
        #         self.ARM_IN_SWING = False
        # else:
        #     # target pose for reaching hitting plane
        #     joint_poses = p.calculateInverseKinematics(
        #         self.robot_id, self.end_effector_index, pos, orn, self.ll, self.ul, self.jr, self.rp, physicsClientId=self.pcid
        #     )
        #     target_vel = 0

        if self.IK_TARGET:
            raise NotImplementedError
            # target pose for reaching hitting plane
            # joint_poses = p.calculateInverseKinematics(
            #     self.robot_id, self.end_effector_index, pos, orn, self.ll, self.ul, self.jr, self.rp, physicsClientId=self.pcid
            # )
            # target_vel = 0
            # print(joint_poses)
        else:
            # target pose for reaching hitting plane
            # joint_poses = [1.446, 0.958, -0.113, -1.805, -0.125, 0.847, 0.273]

            jpos_pyb = [js[0] for js in p.getJointStates(self.robot_id, self.j_idx, physicsClientId=self.pcid)]
            curr_pos = np.array(jpos_pyb)

            action = np.array(action)
            action_cp = action.copy()
            # print(action_cp)

            if self.DELTA_COMMMAND:
                action_cp = action_cp * 1.0
                action_cp = np.clip(action_cp, -self.disp_limit, self.disp_limit)
                # if not np.all(action == action_cp):
                #     print("action clipped from", action, "to", action_cp, "!")
                tgt_pos = curr_pos + action_cp
            else:
                tgt_pos = action_cp

            tgt_pos_cp = np.clip(tgt_pos, self.ll, self.ul)
            # if not np.all(tgt_pos == tgt_pos_cp):
            #     print("tgt_pos clipped from", tgt_pos, "to", tgt_pos_cp, "!")

            # disable command if ball is not hittable, i.e., crosses x=2.2 plane
            bpos_pyb, _ = p.getBasePositionAndOrientation(self.ball_id, physicsClientId=self.pcid)
            bpos = np.array(bpos_pyb) - self.ballpos_offset_real2sim
            if bpos[0] > 2.2:
                if self.last_safe_pose is None:
                    self.last_safe_pose = curr_pos.copy()
                tgt_pos_cp = self.last_safe_pose
                # print('Command disabled')

            joint_poses = tgt_pos_cp
            target_vel = 0

        for i, j_id in enumerate(self.j_idx):
            # p.resetJointState(self.robot_id, j_id, joint_poses[i])
            p.setJointMotorControl2(
                bodyIndex=self.robot_id,
                jointIndex=j_id,
                controlMode=p.POSITION_CONTROL,
                targetPosition=joint_poses[i],
                targetVelocity=target_vel,
                force=100,
                positionGain=0.2,
                velocityGain=2*np.sqrt(0.2),
                physicsClientId=self.pcid
            )

        # from pprint import pprint
        # jinfos = [p.getJointInfo(self.robot_id, x, physicsClientId=self.pcid)[:4] for x in self.j_idx]
        # pprint(jinfos)
        # jstates = p.getJointStates(self.robot_id, self.j_idx, physicsClientId=self.pcid)
        # pprint(np.stack([np.array(jstates)[:, 0], np.array(joint_poses)], axis=1))
        # breakpoint()

    def _set_dynamics(self):
        p.changeDynamics(self.table_id, -1, restitution=0.95, physicsClientId=self.pcid)
        p.changeDynamics(self.ball_id, -1, restitution=0.95, linearDamping=0.0, physicsClientId=self.pcid)
        # p.changeDynamics(self.paddle_id, -1, lateralFriction=2000, physicsClientId=self.pcid)
        p.changeDynamics(self.robot_id, self.end_effector_index, lateralFriction=2000, physicsClientId=self.pcid)

        # ball_dynamics = p.getDynamicsInfo(self.ball_id, -1, physicsClientId=self.pcid)
        # paddle_dynamics = p.getDynamicsInfo(self.paddle_id, -1, physicsClientId=self.pcid)
        # print(ball_dynamics)
        # print(paddle_dynamics)

    def _simulate(self):
        for i in range(2):
            p.stepSimulation(physicsClientId=self.pcid)
            if self.render_mode == 'human':
                time.sleep(self.timestep)

    def _get_obs(self):

        jpos_pyb = [js[0] for js in p.getJointStates(self.robot_id, self.j_idx, physicsClientId=self.pcid)]
        jpos = np.array(jpos_pyb)

        bpos_pyb, _ = p.getBasePositionAndOrientation(self.ball_id, physicsClientId=self.pcid)
        bpos = np.array(bpos_pyb) - self.ballpos_offset_real2sim

        # observation noise for ball
        # adding extra noise around hit point to capture what the real demos look like
        # noise = 0.005 + 0.055*np.exp(-((bpos[0]-1.9)/0.3)**2)
        # set fixed low noise to allow for higher success rates, as evaluation is only in sim
        noise = 0.005
        bpos += self.np_random.normal(size=[3]) * np.array([1, 1, 1]) * noise

        return np.concatenate([
            jpos,
            bpos,
        ], axis=0)

    def seed(self, seed):
        self.np_random = np.random.RandomState(seed)

    def set_state_from_obs(self, obs):
        jpos, bpos = obs[:7], obs[7:]
    
        num_joints = p.getNumJoints(self.robot_id, physicsClientId=self.pcid)
        jqs = np.zeros((num_joints))
        jqs[self.j_idx] = jpos
        for joint_idx in range(num_joints):
            p.resetJointState(self.robot_id, joint_idx, jqs[joint_idx], physicsClientId=self.pcid)

        bpos_sim = bpos + self.ballpos_offset_real2sim
        b_lvel = np.array([0, 0, 0])
        b_avel = [0, 0, 0]
        p.resetBasePositionAndOrientation(self.ball_id, bpos_sim, [0, 0, 0, 1], physicsClientId=self.pcid)
        p.resetBaseVelocity(self.ball_id, b_lvel, b_avel, physicsClientId=self.pcid)

    def reset(self):
        # self.jp.start()
        self._set_dynamics()
        self._reset_ball()
        self._reset_robot()
        obs = self._get_obs()
        self.traj = [obs.copy()]
        self.count = 0

        # used to terminate command if ball is missed
        self.last_safe_pose = None
        self.ball_been_struck_well = False
        
        return obs

    def step(self, action):
        self.count += 1
        self._apply_ball_forces()
        self._arm_controller(action)
        self._simulate()

        obs = self._get_obs()
        self.traj.append(obs.copy())
        done = False

        rew, info = self.get_reward_and_info(self.traj)
        
        return obs, rew, done, info
    
    # private but exposed for analysing real data
    def get_reward_and_info(self, obs_traj):
        rew = 0
        info = {}
        info['max_ballheight'] = -1

        bposs = np.array(obs_traj)[:, -3:]
        starttimestep = 100
        averagingwindow = 10
        aboveplanewindow = 50

        # if ball has been struck
        if not self.ball_been_struck_well:
            # position can be calculated
            valid = bposs.shape[0] > starttimestep + max(averagingwindow, aboveplanewindow)
            if valid:
                # coordinates of ball positions for the most recent steps
                rec_pos = np.mean(bposs[-averagingwindow:], axis=0)
                rec_vel = np.mean(bposs[-averagingwindow:] - bposs[-(averagingwindow+1):-1], axis=0)
                rec_poss = bposs[-aboveplanewindow:]
            struck = False
            # additionally velocity is negative, x coordinate is before rough hitting plane
            if valid and rec_vel[0] < 0 and rec_pos[0] < 2.0:
                struck = True
            # additionally ball is above table level for third quarter of the trajectory, and within the side of the table (76.25cm) + 10cm
            if valid and struck and np.all(rec_poss[:, 2] > 0) and np.all(np.abs(rec_poss[:, 1]) < 0.7725):
                self.ball_been_struck_well = True

        rew = float(self.ball_been_struck_well)

        if self.ball_been_struck_well:
            info['max_ballheight'] = np.max(bposs[starttimestep:, 2], axis=0)

        return rew, info

    def render(self, mode):
        if self.render_mode == 'rgb_array':
            viewm = p.computeViewMatrixFromYawPitchRoll([0, 0, 0], 5.0, 50.0, -35.0, 0.0, 2, physicsClientId=self.pcid)
            return p.getCameraImage(
                640*2, 480*2, viewm, physicsClientId=self.pcid
            )[2]
        else:
            pass

    def close(self):
        p.disconnect(physicsClientId=self.pcid)
