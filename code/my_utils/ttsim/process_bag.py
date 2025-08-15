"""
create dataset from recorded bagfiles
"""
import os
from os import path as osp
# import rospy
import roslibpy as rospy
import rosbag
import matplotlib.pyplot as plt
import itertools
import numpy as np
from absl import app
import absl.flags as flags
import logging
import datetime
import pickle

def saveObject(tau, fname):
    with open(fname, 'wb') as f:
        pickle.dump(tau, f)


def loadObject(fname):
    with open(fname, 'rb') as f:
        tau = pickle.load(f)
    return tau

FLAGS = flags.FLAGS
flags.DEFINE_float("threshold", default=-2.3, help="the swing is clipped for ball_pos_x in interval threshold is crossed and returned")


moveit_joint_names = ["wam/base_yaw_joint",
                      "wam/shoulder_pitch_joint",
                      "wam/shoulder_yaw_joint",
                      "wam/elbow_pitch_joint",
                      "wam/wrist_yaw_joint",
                      "wam/wrist_pitch_joint",
                      "wam/palm_yaw_joint"]

def translate_from_joint_state_order_to_moveit_order(joint_names, joint_state):
    moveit_goal = joint_state.copy()
    for i, joint_name in enumerate(moveit_joint_names):
        moveit_goal[i] = float(joint_state[joint_names.index(joint_name)])
    return moveit_goal

class QtRecord:
    def __init__(self) -> None:
        self.t = []
        self.q = []

    def add(self, t, q):
        self.t.append(t)
        self.q.append(q)
    
    def clear(self):
        self.t = []
        self.q = []

    def asarray(self):
        return np.concatenate([
            np.array(self.t).reshape((-1, 1)), 
            np.array(self.q)
        ], axis=1)
    
    def __len__(self):
        return len(self.t)

def point_to_list(point):
    return [point.x, point.y, point.z]

def process_demo_bag_file(bag_file, outfname, figsoutdir, threshold):
    bag = rosbag.Bag(bag_file)
    trajs = []
    # select trajectories based on ball odometry x > -0.1
    start_ts = []
    end_ts = []

    curr_ts = rospy.Time(secs=0, nsecs=0)
    for topic, msg, t in bag.read_messages(['/joint_states', '/ball_estimate']):

        if topic == '/ball_estimate':
            if len(start_ts) == len(end_ts) and msg.position.position.x > threshold: # capture first time x=-2.3 crossed
                start_ts.append(t)
                curr_ts = t

        if topic == '/joint_states':
            if len(start_ts) > len(end_ts) and (t.to_sec() > (curr_ts.to_sec()+2.5)):  # hardcode trajectory to 2 seconds
                end_ts.append(t)

        # if topic == '/ball_estimate':
        #     if len(start_ts) > len(end_ts) and msg.point.x < threshold:  # capture when x=-2.3 crossed again
        #     # if len(start_ts) > len(end_ts) and msg.point.x < -1.0:  # capture when x=-1.0 crossed again
        #         end_ts.append(t)

    print(f"start_ts and end_ts: {start_ts}, {end_ts}")
    print(f"potential demos found: {len(start_ts)}")

    for eidx, (st, et) in enumerate(itertools.zip_longest(start_ts, end_ts)):
        if st is None or et is None:
            break
        jpos = QtRecord()
        jvel = QtRecord()
        bpos = QtRecord()
        bpaths = []

        for topic, msg, bagts in bag.read_messages([
            '/joint_states',
            '/ball_estimate',
            '/ball/rollout/path'
            ], start_time=st, end_time=et):

            # timestamp = msg.header.stamp.to_sec()
            timestamp = bagts.to_sec()
            
            if topic == '/joint_states':
                jpos.add(timestamp, translate_from_joint_state_order_to_moveit_order(list(msg.name), list(msg.position)))
                jvel.add(timestamp, translate_from_joint_state_order_to_moveit_order(list(msg.name), list(msg.velocity)))
            
            if topic == '/ball_estimate':
                bpos.add(timestamp, point_to_list(msg.position.position))

            if topic == '/ball/rollout/path':
                bpath = QtRecord()
                for pt in msg.poses:
                    bpath.add(pt.header.stamp.to_sec(), point_to_list(pt.pose.position))
                bpaths.append([timestamp, bpath.asarray()])

        if len(jpos.t) == 0:
            continue
        bpos_arr = bpos.asarray()
        bpaths_arr = np.array(bpaths, dtype=object)
        jpos_arr = jpos.asarray()
        jvel_arr = jvel.asarray()

        # filter out data after the ball has been returned
        # smooth the ball pos
        bxpos = bpos_arr[:, 1]
        bxpossm = np.convolve(bxpos, np.ones(10)/10, mode='valid')
        bxvelsm = bxpossm[1:] - bxpossm[:-1]

        # check if returning + post net
        breturng = bxvelsm < -0.01
        bpastnet = bxpossm[:bxvelsm.shape[0]] < -1.5
        # bpastnet = bxpossm[:bxvelsm.shape[0]] < 0

        try:
            bidx = np.logical_and(breturng, bpastnet).tolist().index(True)
            # bidx = -1
            jidx = (jpos_arr[:, 0] > bpos_arr[bidx, 0]).tolist().index(True) - 1
        except:
            print('missed', eidx)
            continue

        # plot joint angles
        _, ax2 = plt.subplots(nrows=7 + 2, figsize=(10, 10))
        ax2[0].set_title('arm joints')
        ax2[0].plot(jpos_arr[:jidx,0], jpos_arr[:jidx,1]); ax2[0].plot(jpos_arr[jidx:,0], jpos_arr[jidx:,1], c='r')
        ax2[1].plot(jpos_arr[:jidx,0], jpos_arr[:jidx,2]); ax2[1].plot(jpos_arr[jidx:,0], jpos_arr[jidx:,2], c='r')
        ax2[2].plot(jpos_arr[:jidx,0], jpos_arr[:jidx,3]); ax2[2].plot(jpos_arr[jidx:,0], jpos_arr[jidx:,3], c='r')
        ax2[3].plot(jpos_arr[:jidx,0], jpos_arr[:jidx,4]); ax2[3].plot(jpos_arr[jidx:,0], jpos_arr[jidx:,4], c='r')
        ax2[4].plot(jpos_arr[:jidx,0], jpos_arr[:jidx,5]); ax2[4].plot(jpos_arr[jidx:,0], jpos_arr[jidx:,5], c='r')
        ax2[5].plot(jpos_arr[:jidx,0], jpos_arr[:jidx,6]); ax2[5].plot(jpos_arr[jidx:,0], jpos_arr[jidx:,6], c='r')
        ax2[6].plot(jpos_arr[:jidx,0], jpos_arr[:jidx,7]); ax2[6].plot(jpos_arr[jidx:,0], jpos_arr[jidx:,7], c='r')

        ax2[7].set_title('ball pos x t, z x')
        ax2[7].plot(bpos_arr[:bidx,0], bpos_arr[:bidx,1]); ax2[7].plot(bpos_arr[bidx:,0], bpos_arr[bidx:,1], c='r')
        ax2[8].plot(bpos_arr[:bidx,1], bpos_arr[:bidx,3], c='b'); ax2[8].plot(bpos_arr[bidx:,1], bpos_arr[bidx:,3], c='r')
        ax2[8].set(aspect=0.5)

        plt.savefig(figsoutdir + f"/{len(trajs)}.png")
        plt.show(block=False)

        usercmd = input(f"store trajectory {eidx}? [y|n|q] : ")
        if usercmd == 'y':
            traj = (jpos_arr[:jidx], jvel_arr[:jidx], bpos_arr[:bidx], bpaths_arr[:bidx])
            trajs.append(traj)
            saveObject(trajs, outfname)
            print("updated", outfname)
        elif usercmd == 'n':
            print("skipped")
        else:
            quit()

        jpos.clear()
        jvel.clear()
        bpos.clear()
        plt.close()

def main(args):
    assert len(args) > 1, "required run format: $(CMD) <bag_file>"
    bagfile = args[1]
    timestampstr = datetime.datetime.now().strftime("%H_%M_%S")
    outdir = os.path.splitext(bagfile)[0]
    os.makedirs(outdir, exist_ok=True)
    figsoutdir = osp.join(outdir, f'{timestampstr}_datafigs')
    os.makedirs(figsoutdir, exist_ok=True)
    outfile = osp.join(outdir, f'{timestampstr}_data.pkl')
    logging.info(f"processing {bagfile} into {outfile}")
    process_demo_bag_file(bagfile, outfile, figsoutdir, FLAGS.threshold)

if __name__ == "__main__":
    app.run(main)
