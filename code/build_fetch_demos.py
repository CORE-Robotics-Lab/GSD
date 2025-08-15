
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

RENDER = args.render
RENDER_FRAMES = False
assert 'Fetch' in env_name

def demo_stacking_policy(obs, state):
    if state is None:
        rnd_sgn = np.sign(np.random.uniform(-1, 1, size=(2)))
        rnd_mag = np.random.uniform(0.05, 0.15, size=(2))
        # panda with bullet
        # obj1_2dt = (rnd_mag * rnd_sgn).tolist() + [0.01]
        # fetch with mujoco
        obj1_2dt = (rnd_mag * rnd_sgn +  + np.array([1.3, 0.64])).tolist() + [0.42]
        state = {
            'obj1_2dt': obj1_2dt,
            'callstack': ['main'],
        }
    action = np.array([0.0, 0.0, 0.0, 0.0])

    if len(state['callstack']) == 0:
        return action, state

    grip_pos = obs[0:3]
    obj1_pos = obs[3:6]
    obj2_pos = obs[6:9]
    grip_vel = obs[9:12]
    grip_wdt = obs[12]
    obj1_2dt = state['obj1_2dt']
    grip_tgt = None
    grip_del = None
    grip_ref = None

    if state['callstack'][0] == 'pdb':
        import pdb; pdb.set_trace()

    elif state['callstack'][0] == 'open':
        if grip_wdt < 0.05:
            action[3] = 1.0
        else:
            state['callstack'].pop(0)

    elif state['callstack'][0] == 'close':
        if grip_wdt > 0.04:
            action[3] = -1.0
        else:
            state['callstack'].pop(0)

    elif state['callstack'][0].split('_')[0].startswith('goto'):
        keyt, gript, objt = state['callstack'][0].split('_')
        if keyt == 'goto':
            state['callstack'].pop(0)
            state['callstack'].insert(0, f'gotoz_{gript}_{objt}')
            state['callstack'].insert(0, f'gotoxy_{gript}_{objt}')
            state['callstack'].insert(0, f'gotoz_{gript}_hh')
        else:
            grip_tgt = grip_tgt if grip_tgt is not None else (obj1_pos if objt == '1c' else None)
            grip_tgt = grip_tgt if grip_tgt is not None else (obj1_2dt if objt == '1t' else None)
            grip_tgt = grip_tgt if grip_tgt is not None else (obj2_pos if objt == '2c' else None)
            # panda
            # grip_tgt = grip_tgt if grip_tgt is not None else ([0, 0, 0.2] if objt == 'hh' else None)
            # grip_tgt = grip_tgt if grip_tgt is not None else ([0, 0, 0.05] if objt == 'll' else None)
            # fetch
            grip_tgt = grip_tgt if grip_tgt is not None else ([0, 0, 0.6] if objt == 'hh' else None)
            grip_tgt = grip_tgt if grip_tgt is not None else ([0, 0, 0.5] if objt == 'll' else None)
            # print(objt, grip_tgt)
            if gript == 'hold':
                action[3] = -1.0
            if keyt.endswith('xy'):
                grip_del = grip_tgt[:2] - grip_pos[:2]
                action[:2] = 10*grip_del
            if keyt.endswith('z'):
                grip_del = grip_tgt[2] - grip_pos[2]
                action[2] = 10*grip_del
            if np.linalg.norm(grip_del) < 0.01:
                state['callstack'].pop(0)

    elif state['callstack'][0] == 'main':
        state['callstack'].pop(0)

        # stack blocks on top of each other
        state['callstack'].insert(0, 'gotoz_free_hh')
        state['callstack'].insert(0, 'open')
        state['callstack'].insert(0, 'gotoz_hold_ll')
        state['callstack'].insert(0, 'gotoxy_hold_1t')
        state['callstack'].insert(0, 'gotoz_hold_hh')
        state['callstack'].insert(0, 'close')
        state['callstack'].insert(0, 'goto_free_2c')
        state['callstack'].insert(0, 'open')
        state['callstack'].insert(0, 'goto_hold_1t')
        state['callstack'].insert(0, 'close')
        state['callstack'].insert(0, 'goto_free_1c')
        state['callstack'].insert(0, 'open')

        # push blocks to certain location
        # state['callstack'].insert(0, 'pushy_1c')

    # print(state['callstack'])
    # print(grip_wdt, grip_del)

    return action, state

def demo_doublepush_policy(obs, state, latent):
    if state is None:
        # rnd_sgn = np.sign(np.random.uniform(-1, 1, size=(1)))
        # rnd_mag = np.random.uniform(0.10, 0.20, size=(1))
        rnd_sgn = np.sign(np.array(latent >= 0, dtype=float)-0.5)
        rnd_mag = np.abs([latent]) * 0.2 + 0.1

        objs_1dt = rnd_mag * rnd_sgn
        state = {
            'objs_1dt': objs_1dt,
            'callstack': ['main'],
        }
    action = np.array([0.0, 0.0, 0.0, -1.0])

    if len(state['callstack']) == 0:
        return action, state

    grip_pos = obs[0:3]
    obj1_pos = obs[3:6]
    obj2_pos = obs[6:9]
    grip_vel = obs[9:12]
    grip_wdt = obs[12]
    objs_1dt = state['objs_1dt']
    grip_tgt = None
    grip_del = None
    grip_ref = None

    if state['callstack'][0] == 'pdb':
        import pdb; pdb.set_trace()

    elif state['callstack'][0].split('_')[0].startswith('goto'):
        keyt, objt = state['callstack'][0].split('_')
        if keyt == 'goto':
            state['callstack'].pop(0)
            state['callstack'].insert(0, f'gotoz_{objt}')
            state['callstack'].insert(0, f'gotoxy_{objt}')
            state['callstack'].insert(0, f'gotoz_hh')
        else:
            grip_tgt = grip_tgt if grip_tgt is not None else (obj1_pos if objt == '1c' else None)
            grip_tgt = grip_tgt if grip_tgt is not None else (obj2_pos if objt == '2c' else None)
            # fetch
            grip_tgt = grip_tgt if grip_tgt is not None else ([0, 0, 0.6] if objt == 'hh' else None)
            grip_tgt = grip_tgt if grip_tgt is not None else ([0, 0, 0.5] if objt == 'll' else None)
            # print(objt, grip_tgt)
            if keyt.endswith('xy'):
                off_tgt = np.array([0, 0.05]) * np.sign(objs_1dt) * -1
                grip_del = grip_tgt[:2] + off_tgt - grip_pos[:2]
                action[:2] = 10*grip_del
            if keyt.endswith('z'):
                grip_del = grip_tgt[2] - grip_pos[2]
                action[2] = 10*grip_del
            if np.linalg.norm(grip_del) < 0.01:
                state['callstack'].pop(0)

    elif state['callstack'][0].split('_')[0].startswith('push'):
        keyt, objt = state['callstack'][0].split('_')
        if keyt == 'push':
            state['callstack'].pop(0)
            state['callstack'].insert(0, f'pushy_{objt}')
            state['callstack'].insert(0, f'goto_{objt}')
        else:
            grip_ref = grip_ref if grip_ref is not None else (obj1_pos if objt == '1c' else None)
            grip_ref = grip_ref if grip_ref is not None else (obj2_pos if objt == '2c' else None)
            grip_tgt = objs_1dt + np.array([0.75])
            # print(objt, grip_tgt)
            if keyt.endswith('y'):
                grip_del = grip_tgt - grip_ref[1:2]
                action[1:2] = np.clip(10*grip_del - 20*(grip_vel)[1:2], -0.75, 0.75)
            if np.linalg.norm(grip_del) < 0.01:
                state['callstack'].pop(0)

    elif state['callstack'][0] == 'main':
        state['callstack'].pop(0)

        # push blocks to certain location
        state['callstack'].insert(0, 'gotoz_hh')
        state['callstack'].insert(0, 'push_2c')
        state['callstack'].insert(0, 'push_1c')

    # print(state['callstack'])
    # print(grip_del, objs_1dt[0], obj1_pos[1], obj2_pos[1])

    action = np.clip(action, -1, 1)
    return action, state

def demo_singlepush_policy(obs, state, latent):
    if state is None:
        obj_1dt = 0.35
        latent = -(latent - 1)/2
        # latent = (latent + 1)/2
        # print('****', latent)
        state = {
            'obj_1dt': obj_1dt,
            'latent': latent,
            'callstack': ['main'],
        }
    action = np.array([0.0, 0.0, 0.0, -1.0])

    if len(state['callstack']) == 0:
        return action, state

    grip_pos = obs[0:3]
    obj1_pos = obs[3:6]
    obj1_vel = obs[6:9]
    grip_vel = obs[9:12]
    grip_wdt = obs[12]
    obj_1dt = state['obj_1dt']
    grip_tgt = None
    grip_del = np.zeros(3)
    grip_ref = None

    if state['callstack'][0] == 'pdb':
        import pdb; pdb.set_trace()

    elif state['callstack'][0].split('_')[0].startswith('goto'):
        keyt, objt = state['callstack'][0].split('_')
        if keyt == 'goto':
            state['callstack'].pop(0)
            state['callstack'].insert(0, f'gotoz_{objt}')
            state['callstack'].insert(0, f'gotoxy_{objt}')
            state['callstack'].insert(0, f'gotoz_hh')
        else:
            grip_tgt = grip_tgt if grip_tgt is not None else (obj1_pos if objt == '1c' else None)
            # fetch
            grip_tgt = grip_tgt if grip_tgt is not None else ([0, 0, 0.6] if objt == 'hh' else None)
            grip_tgt = grip_tgt if grip_tgt is not None else ([0, 0, 0.5] if objt == 'll' else None)
            # print(objt, grip_tgt)
            if keyt.endswith('xy'):
                off_tgt = np.array([0, 0.075]) * np.sign(obj_1dt) * -1
                grip_del = grip_tgt[:2] + off_tgt - grip_pos[:2]
                action[:2] = 10*grip_del
            if keyt.endswith('z'):
                grip_del = grip_tgt[2:3] - grip_pos[2:3]
                action[2:3] = 10*grip_del
            if np.linalg.norm(grip_del) < 0.01:
                state['callstack'].pop(0)

    elif state['callstack'][0].split('_')[0].startswith('push'):
        keyt, objt = state['callstack'][0].split('_')
        if keyt == 'push':
            state['callstack'].pop(0)
            state['callstack'].insert(0, f'pushy_{objt}')
            state['callstack'].insert(0, f'goto_{objt}')
        else:
            obj_tgt = np.array([0, obj_1dt + 0.75, 0])
            if keyt.endswith('y'):
                obj_del = obj_tgt - obj1_pos
                # action[1:2] = np.clip((10*obj_del - 20*grip_vel)[1:2], -0.75, 0.75)

                rel_dst = polstate['latent']*0.2
                tgt_vel = np.clip(np.sqrt(2 * 0.1 * 20 * rel_dst), 0.2, np.inf)
                # action[1:2] = (tgt_vel) * 0.7
                action[1:2] = tgt_vel*0.4 + (tgt_vel - grip_vel[1:2]) * 0.3
                pred_dst = 10000 * np.square(obj1_vel[1]) / (2 * 0.1 * 20)
                if obj_del[1] / pred_dst < 0.70:
                    action[1] = 0.0
                # action[1] *= np.clip(obj_del[1] - pred_dst, 0, np.inf)
                # print(f'{obj_del[1]:5.3f} {pred_dst:5.3f} {obj1_vel[1]}')
                # print(f'{pred_dst:5.3f} {rel_dst:5.3f} {tgt_vel:5.3f} {action[1]:5.3f}')
            if np.linalg.norm(obj_del) < 0.01:
                state['callstack'].pop(0)

    elif state['callstack'][0] == 'main':
        state['callstack'].pop(0)

        # push blocks to certain location
        state['callstack'].insert(0, 'gotoz_hh')
        state['callstack'].insert(0, 'push_1c')

    # print(state['callstack'])

    action = np.clip(action, -1, 1)
    return action, state

def demo_pickplace_policy(obs, state, latent):
    if state is None:
        # obj1_dlt = np.array([0.25, latent*0.2])
        # changed for wide env
        obj1_dlt = np.array([0.20, latent*0.4])
        state = {
            'obj1_dlt': obj1_dlt,
            'latent': latent,
            'callstack': ['main'],
        }
    action = np.array([0.0, 0.0, 0.0, 0.0])

    if len(state['callstack']) == 0:
        return action, state

    grip_pos = obs[0:3]
    obj1_pos = obs[3:6]
    obj1_vel = obs[6:9]
    grip_vel = obs[9:12]
    grip_wdt = obs[12]
    if 'obj1_tgt' not in state:
        obj1_dlt = state['obj1_dlt']
        obj1_tgt = obj1_pos.copy()
        obj1_tgt[:2] = obj1_pos[:2] + state['obj1_dlt']
        state['obj1_tgt'] = obj1_tgt
    obj1_tgt = state['obj1_tgt']
    grip_tgt = None
    grip_del = np.zeros(3)
    grip_ref = None

    if state['callstack'][0] == 'pdb':
        import pdb; pdb.set_trace()

    elif state['callstack'][0] == 'open':
        if grip_wdt < 0.05:
            action[3] = 1.0
        else:
            state['callstack'].pop(0)

    elif state['callstack'][0] == 'close':
        if grip_wdt > 0.04:
            action[3] = -1.0
        else:
            state['callstack'].pop(0)

    elif state['callstack'][0].split('_')[0].startswith('goto'):
        gototoks = state['callstack'][0].split('_')
        if len(gototoks) == 2:
            keyt, objt = state['callstack'][0].split('_')
            grpt = 'free'
        else:
            keyt, grpt, objt = state['callstack'][0].split('_')

        grip_tgt = grip_tgt if grip_tgt is not None else (obj1_pos if objt == '1c' else None)
        grip_tgt = grip_tgt if grip_tgt is not None else (obj1_tgt if objt == '1t' else None)
        # fetch
        grip_tgt = grip_tgt if grip_tgt is not None else ([0, 0, 0.6] if objt == 'hh' else None)
        grip_tgt = grip_tgt if grip_tgt is not None else ([0, 0, 0.5] if objt == 'll' else None)
        # print(objt, grip_tgt)
        if grpt == 'hold':
            action[3] = -1.0
        if keyt.endswith('xy'):
            grip_del = grip_tgt[:2] - grip_pos[:2]
            action[:2] = 10*grip_del
        if keyt.endswith('z'):
            grip_del = grip_tgt[2:3] - grip_pos[2:3]
            action[2:3] = 10*grip_del
        if np.linalg.norm(grip_del) < 0.01:
            state['callstack'].pop(0)

    elif state['callstack'][0].split('_')[0].startswith('place'):
        _, objt = state['callstack'][0].split('_')
        state['callstack'].pop(0)
        state['callstack'].insert(0, f'gotoz_hold_{objt}')
        state['callstack'].insert(0, f'gotoxy_hold_{objt}')
        state['callstack'].insert(0, f'gotoz_hh')

    elif state['callstack'][0].split('_')[0].startswith('pick'):
        _, objt = state['callstack'][0].split('_')
        state['callstack'].pop(0)
        state['callstack'].insert(0, f'close')
        state['callstack'].insert(0, f'gotoz_{objt}')
        state['callstack'].insert(0, f'open')
        state['callstack'].insert(0, f'gotoxy_{objt}')
        state['callstack'].insert(0, f'gotoz_hh')

    elif state['callstack'][0] == 'main':
        state['callstack'].pop(0)

        # push blocks to certain location
        state['callstack'].insert(0, 'place_1t')
        state['callstack'].insert(0, 'gotoz_hold_hh')
        state['callstack'].insert(0, 'pick_1c')

    # print(state['callstack'])
    # print('obj1', obj1_pos, '->', obj1_tgt)

    action = np.clip(action, -0.5, 0.5)
    return action, state

def demo_pickplacerect_policy(obs, state, latent):
    if state is None:
        # obj1_dlt = np.array([0.25, latent*0.2])
        # changed for wide env
        # changed for rect env
        # -0.1 -> 0.2
        obj1_dlt = np.array([0.05 + latent[0]*0.15, latent[1]*0.4])
        state = {
            'obj1_dlt': obj1_dlt,
            'latent': latent,
            'callstack': ['main'],
        }
    action = np.array([0.0, 0.0, 0.0, 0.0])

    if len(state['callstack']) == 0:
        return action, state

    grip_pos = obs[0:3]
    obj1_pos = obs[3:6]
    obj1_vel = obs[6:9]
    grip_vel = obs[9:12]
    grip_wdt = obs[12]
    if 'obj1_tgt' not in state:
        obj1_dlt = state['obj1_dlt']
        obj1_tgt = obj1_pos.copy()
        obj1_tgt[:2] = obj1_pos[:2] + state['obj1_dlt']
        state['obj1_tgt'] = obj1_tgt
        print(obj1_tgt)
    obj1_tgt = state['obj1_tgt']
    grip_tgt = None
    grip_del = np.zeros(3)
    grip_ref = None

    if state['callstack'][0] == 'pdb':
        import pdb; pdb.set_trace()

    elif state['callstack'][0] == 'open':
        if grip_wdt < 0.05:
            action[3] = 1.0
        else:
            state['callstack'].pop(0)

    elif state['callstack'][0] == 'close':
        if grip_wdt > 0.04:
            action[3] = -1.0
        else:
            state['callstack'].pop(0)

    elif state['callstack'][0].split('_')[0].startswith('goto'):
        gototoks = state['callstack'][0].split('_')
        if len(gototoks) == 2:
            keyt, objt = state['callstack'][0].split('_')
            grpt = 'free'
        else:
            keyt, grpt, objt = state['callstack'][0].split('_')

        grip_tgt = grip_tgt if grip_tgt is not None else (obj1_pos if objt == '1c' else None)
        grip_tgt = grip_tgt if grip_tgt is not None else (obj1_tgt if objt == '1t' else None)
        # fetch
        grip_tgt = grip_tgt if grip_tgt is not None else ([0, 0, 0.6] if objt == 'hh' else None)
        grip_tgt = grip_tgt if grip_tgt is not None else ([0, 0, 0.5] if objt == 'll' else None)
        # print(objt, grip_tgt)
        if grpt == 'hold':
            action[3] = -1.0
        if keyt.endswith('xy'):
            grip_del = grip_tgt[:2] - grip_pos[:2]
            action[:2] = 10*grip_del
        if keyt.endswith('z'):
            grip_del = grip_tgt[2:3] - grip_pos[2:3]
            action[2:3] = 10*grip_del
        if np.linalg.norm(grip_del) < 0.01:
            state['callstack'].pop(0)

    elif state['callstack'][0].split('_')[0].startswith('place'):
        _, objt = state['callstack'][0].split('_')
        state['callstack'].pop(0)
        state['callstack'].insert(0, f'gotoz_hold_{objt}')
        state['callstack'].insert(0, f'gotoxy_hold_{objt}')
        state['callstack'].insert(0, f'gotoz_hh')

    elif state['callstack'][0].split('_')[0].startswith('pick'):
        _, objt = state['callstack'][0].split('_')
        state['callstack'].pop(0)
        state['callstack'].insert(0, f'close')
        state['callstack'].insert(0, f'gotoz_{objt}')
        state['callstack'].insert(0, f'open')
        state['callstack'].insert(0, f'gotoxy_{objt}')
        state['callstack'].insert(0, f'gotoz_hh')

    elif state['callstack'][0] == 'main':
        state['callstack'].pop(0)

        # push blocks to certain location
        state['callstack'].insert(0, 'place_1t')
        state['callstack'].insert(0, 'gotoz_hold_hh')
        state['callstack'].insert(0, 'pick_1c')

    # print(state['callstack'])
    # print('obj1', obj1_pos, '->', obj1_tgt)

    action = np.clip(action, -0.5, 0.5)
    return action, state

def demo_pickplacesquare_policy(obs, state, latent):
    if state is None:
        # obj1_dlt = np.array([0.25, latent*0.2])
        # changed for wide env
        # changed for rect env
        # -0.1 -> 0.2
        obj1_dlt = np.array([latent[0]*0.35, latent[1]*0.4])
        state = {
            'obj1_dlt': obj1_dlt,
            'latent': latent,
            'callstack': ['main'],
        }
    action = np.array([0.0, 0.0, 0.0, 0.0])

    if len(state['callstack']) == 0:
        return action, state

    grip_pos = obs[0:3]
    obj1_pos = obs[3:6]
    obj1_vel = obs[6:9]
    grip_vel = obs[9:12]
    grip_wdt = obs[12]
    if 'obj1_tgt' not in state:
        obj1_dlt = state['obj1_dlt']
        obj1_tgt = obj1_pos.copy()
        obj1_tgt[:2] = obj1_pos[:2] + state['obj1_dlt']
        state['obj1_tgt'] = obj1_tgt
        print(obj1_tgt)
    obj1_tgt = state['obj1_tgt']
    grip_tgt = None
    grip_del = np.zeros(3)
    grip_ref = None

    if state['callstack'][0] == 'pdb':
        import pdb; pdb.set_trace()

    elif state['callstack'][0] == 'open':
        if grip_wdt < 0.05:
            action[3] = 1.0
        else:
            state['callstack'].pop(0)

    elif state['callstack'][0] == 'close':
        if grip_wdt > 0.04:
            action[3] = -1.0
        else:
            state['callstack'].pop(0)

    elif state['callstack'][0].split('_')[0].startswith('goto'):
        gototoks = state['callstack'][0].split('_')
        if len(gototoks) == 2:
            keyt, objt = state['callstack'][0].split('_')
            grpt = 'free'
        else:
            keyt, grpt, objt = state['callstack'][0].split('_')

        grip_tgt = grip_tgt if grip_tgt is not None else (obj1_pos if objt == '1c' else None)
        grip_tgt = grip_tgt if grip_tgt is not None else (obj1_tgt if objt == '1t' else None)
        # fetch
        grip_tgt = grip_tgt if grip_tgt is not None else ([0, 0, 0.6] if objt == 'hh' else None)
        grip_tgt = grip_tgt if grip_tgt is not None else ([0, 0, 0.5] if objt == 'll' else None)
        # print(objt, grip_tgt)
        if grpt == 'hold':
            action[3] = -1.0
        if keyt.endswith('xy'):
            grip_del = grip_tgt[:2] - grip_pos[:2]
            action[:2] = 10*grip_del
        if keyt.endswith('z'):
            grip_del = grip_tgt[2:3] - grip_pos[2:3]
            action[2:3] = 10*grip_del
        if np.linalg.norm(grip_del) < 0.01:
            state['callstack'].pop(0)

    elif state['callstack'][0].split('_')[0].startswith('place'):
        _, objt = state['callstack'][0].split('_')
        state['callstack'].pop(0)
        state['callstack'].insert(0, f'gotoz_hold_{objt}')
        state['callstack'].insert(0, f'gotoxy_hold_{objt}')
        state['callstack'].insert(0, f'gotoz_hh')

    elif state['callstack'][0].split('_')[0].startswith('pick'):
        _, objt = state['callstack'][0].split('_')
        state['callstack'].pop(0)
        state['callstack'].insert(0, f'close')
        state['callstack'].insert(0, f'gotoz_{objt}')
        state['callstack'].insert(0, f'open')
        state['callstack'].insert(0, f'gotoxy_{objt}')
        state['callstack'].insert(0, f'gotoz_hh')

    elif state['callstack'][0] == 'main':
        state['callstack'].pop(0)

        # push blocks to certain location
        state['callstack'].insert(0, 'place_1t')
        state['callstack'].insert(0, 'gotoz_hold_hh')
        state['callstack'].insert(0, 'pick_1c')

    # print(state['callstack'])
    # print('obj1', obj1_pos, '->', obj1_tgt)

    action = np.clip(action, -0.5, 0.5)
    return action, state

# latent_values = np.linspace(-0.8, 0.8, 5)
# latent_values = np.linspace(-1, 1, 25)
# latent_values = np.linspace(-1, 1, 51)
tiled_latents = np.tile(np.linspace(-0.8, 0.8, 5).reshape(5, 1), (1, 5))
noise_latents = np.array([np.sort(x) for x in np.random.randn(5, 5)])
# latent_values = (tiled_latents + noise_latents*0.065).reshape(-1)
latent_values = (tiled_latents + noise_latents*0.05).reshape(-1)

if 'fetchrect' in args.env_name.lower():
    tiled_latents = np.array(list(itertools.product(np.linspace(-0.66, 0.66, 3), np.linspace(-0.8, 0.8, 5)))).transpose()
    latent_values = tiled_latents.reshape(2, 15, 1) + np.random.randn(2, 15, 5)*np.array([[[0.33]], [[0.2]]]) * 0.4
    # latent_values = tiled_latents.reshape(2, 15, 1) + np.random.randn(2, 15, 1)*np.array([[[0.33]], [[0.2]]]) * 0.0
    latent_values = np.clip(latent_values, -1, 1)
    latent_values = latent_values.reshape(2, -1).transpose()
    # latent_values = np.array([[-1, -1], [1, 1]])
    # latent_values = np.array([[0, 0], [0, 0.4]])

if 'fetchsquare' in args.env_name.lower():
    tiled_latents = np.array(list(itertools.product(np.linspace(-0.8, 0.8, 5), np.linspace(-0.8, 0.8, 5)))).transpose()
    latent_values = tiled_latents.reshape(2, 25, 1) + np.random.randn(2, 25, 5)*np.array([[[0.2]], [[0.2]]]) * 0.35
    # latent_values = tiled_latents.reshape(2, 25, 1) + np.random.randn(2, 25, 1)*np.array([[[0.2]], [[0.2]]]) * 0.0
    latent_values = np.clip(latent_values, -1, 1)
    latent_values = latent_values.reshape(2, -1).transpose()
    # latent_values = np.array([[-1, -1], [1, 1]])
    # latent_values = np.array([[0, 0], [0, 0.4]])

n_episodes = 1

rollouts = []
for latent in latent_values:

    for i in range(n_episodes):
        obs, done = env.reset(), False
        obss_list = [obs.copy()]
        acts_list = []
        rews_list = []
        info_list = []
        frames_list = []

        # xx
        polstate = None

        t = 0
        while not done:

            # action = np.array([0, 0, 0, 1])
            # action, polstate = demo_stacking_policy(obs, polstate)
            # action, polstate = demo_doublepush_policy(obs, polstate, latent)
            # action, polstate = demo_singlepush_policy(obs, polstate, latent)
            action, polstate = demo_pickplace_policy(obs, polstate, latent)
            # action, polstate = demo_pickplacerect_policy(obs, polstate, latent)
            # action, polstate = demo_pickplacesquare_policy(obs, polstate, latent)
            action[:3] += demo_np_random.randn(*action[:3].shape)*0.01
            # action += np.random.randn(*action.shape)*0.1
            # print(action)

            obs, rew, done, info = env.step(action)

            obss_list.append(obs.copy())
            acts_list.append(action.copy())
            # rews_list.append(rew)
            rews_list.append(0 if not done else rew)
            info_list.append(info.copy())

            if RENDER:
                env.render()
                time.sleep(0.0001)
            if RENDER_FRAMES:
                frames_list.append(env.render(mode='rgb_array'))
            t += 1

        r = {
            'observations': np.array(obss_list)[:-1],
            'actions': np.array(acts_list),
            'rewards': np.array(rews_list),
            'infos': info_list,
            'latent': np.array(latent).reshape(1, -1),
            'frames': frames_list,
        }
        rollouts.append(r)

        print(t, np.around(r['latent'], 2), np.sum(r['rewards']),
              np.mean(r['observations'][:, 0:6], axis=0),
              np.max(np.abs(r['actions'])))
            #   np.max(np.abs(r['actions'])), info['placed_pos_xy'])

rets = [np.sum(r['rewards']) for r in rollouts]
print(f'Return Stats: mean {np.mean(rets)} std {np.std(rets)} min {np.min(rets)} max {np.max(rets)}')
assert np.min(rets) > -0.02, 'Bad demos'

DSTDIR = f"imitation_data/STRAT_h5"
os.makedirs(DSTDIR, exist_ok=True)

# import imageio
# imageio.mimsave(os.path.join(DSTDIR, 'fetch_stack.gif'), frames[::4])
# imageio.mimsave(os.path.join(DSTDIR, 'fetch_double_push.gif'), frames[::4])
# imageio.mimsave(os.path.join(DSTDIR, 'fetch_single_push.gif'), frames[::4])
# imageio.mimsave(os.path.join(DSTDIR, 'fetch_pick_place.gif'), frames[::4])

# placevals = np.array([r['infos'][-1]['placed_pos_xy'] for r in rollouts])
# plt.figure()
# # plt.xlim(-1, 1); plt.ylim(-1, 1)
# plt.scatter(placevals[:, 0], placevals[:, 1])
# # plt.savefig(os.path.join(DSTDIR, 'fetch_rect.png'))
# plt.savefig(os.path.join(DSTDIR, 'fetch_square.png'))
# plt.close()

if RENDER_FRAMES:
    import imageio
    for ir, r in enumerate(rollouts):
        vidfname = os.path.join(DSTDIR, f"{env_name}_vid_{ir}.mp4")
        af = np.array(r['frames'])
        af = af[:60, 100:400, 75:375, :]
        imageio.mimsave(vidfname, af, fps=10)
        print('Saved', vidfname)
    framefname = os.path.join(DSTDIR, f"{env_name}_frame.png")
    imageio.imsave(framefname, rollouts[0]['frames'][0])
    print('Saved', framefname)

from matplotlib import pyplot as plt
plt.figure(figsize=(3, 5))
plt.xlim((1.15, 1.50)); plt.ylim((0.35, 1.15))
colors = ['red', 'yellow', 'green', 'cyan', 'blue']
names = ['First', 'Second', 'Third', 'Fourth', 'Fifth']
for ir, r in enumerate(rollouts):
    curr_label = names[ir//5] if ir % 5 == 0 else None
    # plt.plot(np.arange(vels.shape[0]), vels, color=colors[ir//5], label=curr_label)

    poss = r['observations'][:, [3, 4]]
    plt.plot(poss[:, 0], poss[:, 1], color=colors[ir//5], label=curr_label)

plt.title('FetchPickPlace: Object\nTrajectories (overhead view)', fontsize=12)
plt.ylabel('y coordinate (m)', fontsize=10)
plt.xlabel('x coordinate (m)', fontsize=10)
plt.grid()
handles, labels = plt.gca().get_legend_handles_labels()
legs = plt.legend(handles, labels, loc='lower left', ncol=1, columnspacing=1.0, handletextpad=0.4, handlelength=0.5, fancybox=True, fontsize=10, markerscale=2)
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
assert not os.path.exists(fpath)

hf = h5py.File(fpath, mode='w')
hf.create_dataset('expert_states', data=expert_states)
hf.create_dataset('expert_actions', data=expert_actions)
hf.create_dataset('expert_rewards', data=expert_rewards)
hf.create_dataset('expert_masks', data=expert_masks)
hf.create_dataset('expert_codes', data=expert_codes)
hf.create_dataset('expert_ids', data=expert_ids)

print(fpath, expert_actions.min(axis=0), expert_actions.max(axis=0))
