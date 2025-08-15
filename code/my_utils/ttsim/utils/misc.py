
import numpy as np
import pickle


def saveObject(tau, fname):
    with open(fname, 'wb') as f:
        pickle.dump(tau, f)

def loadObject(fname):
    with open(fname, 'rb') as f:
        tau = pickle.load(f)
    return tau

def saveNetworks(nn, nnQ, fname):
    with open(fname, 'wb') as f:
        pickle.dump({'nn': nn, 'nnQ': nnQ}, f)

def loadNetworks(fname):
    with open(fname, 'rb') as f:
        datdict = pickle.load(f)
    return datdict['nn'], datdict['nnQ']

def add_dim_last(obs):
    return np.expand_dims(obs, 1)

def extract_traj_separate(jpos, jvel, bpos, bpaths, delta_command, target_delta):
    # get timestamps
    tstart = bpos[0, 0]
    jtss = jpos[:, 0] - tstart

    curr_delta = np.mean(jtss[1:] - jtss[:-1])
    delta_steps = np.round(target_delta / curr_delta).astype(int)
    print('Processing with steps:', delta_steps)

    if delta_command:
        actarr = jpos[delta_steps:, 1:] - jpos[:-delta_steps, 1:]
    else:
        actarr = jpos[::delta_steps, 1:]
    
    return jpos, jvel, bpos, bpaths, actarr

def extract_traj_merged(jpos, jvel, bpos, bpaths, delta_command, target_delta):
    # get timestamps
    tstart = bpos[0, 0]
    jtss = jpos[:, 0] - tstart
    btss = bpos[:, 0] - tstart

    curr_delta = np.mean(jtss[1:] - jtss[:-1])
    delta_steps = np.floor(target_delta / curr_delta).astype(int)
    print('Processing with steps:', delta_steps)

    # for each ball timestamp, get a corresponding joint timestamp
    jidxs_for_bts = []
    for bts in btss:
        try:
            jidx = (jtss > bts).tolist().index(True) - delta_steps
            assert jidx >= 0
            jidxs_for_bts.append(jidx)
        except:
            # error thrown when all are False
            print("couldn't find index for bts=", bts)
            jidxs_for_bts.append(-1)
    # main contain -1 for invalid ball poss
    jidxs_for_bts = np.array(jidxs_for_bts)

    # create master array
    jidxs_all = jidxs_for_bts.copy()
    bidxs_all = np.arange(jidxs_for_bts.shape[0])

    # filter those which are invalid
    valid_jidxs = jidxs_for_bts != -1
    jidxs = jidxs_all[valid_jidxs]
    bidxs = bidxs_all[valid_jidxs]

    assert (btss[bidxs] - jtss[jidxs] >= 0).all()

    njidxs = [x + delta_steps for x in jidxs]
    statearr = np.concatenate([
        jpos[jidxs, 1:],
        bpos[bidxs, 1:],
    ], axis=1)
    tstamparr = bpos[bidxs, 0]

    if delta_command:
        actarr = jpos[njidxs, 1:] - jpos[jidxs, 1:]
    else:
        actarr = jpos[jidxs, 1:]
    
    return statearr, actarr, tstamparr
