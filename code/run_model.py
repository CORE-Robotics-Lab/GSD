from my_utils import *
from args_parser import * 
from core.dqn import *
from core.ac import *
from core.irl import *
from core.vild import *
from vild_main import make_env
from core.agent import calc_mvn_params
from core.agent import chunks
from core.agent import kl_mvn as kl_metric
# from core.agent import logkl_mvn as kl_metric
from tqdm import tqdm
import glob
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
import multiprocessing as mp
os.environ['PYTHONWARNINGS'] = 'ignore'
np.set_printoptions(suppress=True, precision=3)

def run_rollouts(args, env, policy_updater, latent_code_onehot_test, n_test_episodes, RENDER_FRAMES=False, LOGPEREP=False, EXPLORE=False):

    ep_return_list = []
    rollout_list = []
    for i_episode in range(0, n_test_episodes):
        state = env.reset()

        if args.render and args.env_robosuite:
            env.viewer.set_camera(0)

        state_list = [state.copy()]
        action_list = []
        reward_list = []
        info_list = []
        frame_list = []
        reward_episode = 0
        for t in range(0, args.t_max):                   
            state_var = torch.FloatTensor(state)

            if latent_code_onehot_test is not None:
                state_var = torch.cat((state_var, latent_code_onehot_test), 0)  # input of the policy function. 
                
            if EXPLORE:
                action = policy_updater.sample_action(state_var.unsqueeze(0)).to(device_cpu).detach().numpy()
            else:
                action = policy_updater.greedy_action(state_var.unsqueeze(0)).to(device_cpu).detach().numpy()
            # next_state, reward, done, info = env.step(np.clip(action, a_min=a_low, a_max=a_bound) )    #same clip condition as expert trajectory
            next_state, reward, done, info = env.step(action)
            state = next_state
            reward_episode += reward
            action_list.append(action.copy())
            state_list.append(state.copy())
            reward_list.append(reward)
            info_list.append(info)
            frame_list.append(env.render('rgb_array', width=250, height=200) if RENDER_FRAMES else None)

            if args.render:
                env.render()
                time.sleep(0.0001)

            if t + 1 == args.t_max:
                done = 1
            if done : 
                break

        ep_return_list += [reward_episode]
        # ep_return_list += [reward]
        action_list = np.stack(action_list, axis=0)
        rollout_list.append({
            'observations': np.stack(state_list, axis=0),
            'actions': action_list,
            'rewards': np.array(reward_list),
            'infos': info_list,
            'frames': frame_list,
        })
        if LOGPEREP:
            print('Test epi %d: steps %d, return %.2f' % (i_episode, t, reward_episode))
            abss = np.abs(action_list)
            print('Action max: %5.3f min: %5.3f mean/std: %5.3f / %5.3f' % (np.max(abss), np.min(abss), np.mean(abss), np.std(abss)))
            # print('\t\t\t\t\t', np.around(np.mean(state_list, axis=0), 3))

    return ep_return_list, rollout_list

def get_best_al(dset, zsvs, policy_updater, norm_fn, LOGPERDEMO):
    lps_dset = []
    for did, (state, action, _) in enumerate(dset):
        state_th = torch.Tensor(norm_fn(state))
        action_th = torch.Tensor(action)
        lps = []
        for zsv in zsvs:
            with torch.no_grad():
                zv_th = torch.Tensor(np.tile(np.expand_dims(zsv['zv'], axis=0), (state.shape[0], 1)))
                statez_th = torch.cat([state_th, zv_th], axis=1)
                lp = policy_updater.policy_net.get_log_prob(statez_th, action_th)
                lp = torch.mean(lp).item()
            lps.append(lp)
        idx = np.argmax(lps)
        # idx = np.argmin(lps)
        if LOGPERDEMO: print(did, idx, zsvs[idx]['zv'], lps[idx])
        lps_dset.append((lps[idx], zsvs[idx]["return"]))
    return lps_dset

def get_best_kl(dset, zsvs, include_action=False, LOGPERDEMO=False):
    lps_dset = []
    for did, (state, action, _) in enumerate(dset):
        dsv = np.concatenate([state] + ([action] if include_action else []), axis=1)
        dsv_mean = np.mean(dsv, axis=0)
        dsv_cov = np.cov(dsv, rowvar=False) + np.eye(dsv.shape[1])*1e-8
        lps = []
        for zsv in zsvs:
            zv_mean = zsv['sav_mean'] if include_action else zsv['sv_mean']
            zv_cov = zsv['sav_cov'] if include_action else zsv['sv_cov']
            # lp = np.linalg.norm(dsv - zv_mean)
            # lp = mvn.pdf(dsv, mean=zv_mean, cov=zv_cov)
            # lp = kl_metric((zv_mean, zv_cov), (dsv_mean, dsv_cov))
            lp = kl_metric((dsv_mean, dsv_cov), (zv_mean, zv_cov))
            # lp = js_mvn((zv_mean, zv_cov), (dsv_mean, dsv_cov))
            lps.append(lp)
        # idx = np.argmax(lps)
        idx = np.argmin(lps)
        z_str = np.around(zsvs[idx]["zv"].data.numpy(), 3)
        if LOGPERDEMO: print(f'DID: {did} SAMP {idx:3d} z:{z_str} \t\t{lps[idx]}')
        lps_dset.append((lps[idx], zsvs[idx]["return"]))
    return lps_dset

def init(args):

    # set args from ckptpath string and rerun default args
    # example ckptpath
    # 0_traj_type43_N5000-INFOGSD_PPO-100-100-relu_ec0.00010_gp0.010_cr5_ds5_bcs1000_bbs10000_es=n_dlt=disc_sr1_rc1_s1
    # /05.19_04.01.38
    # /models
    # /ckpt_policy_T5000000.pt

    _pths = glob.glob(args.ckptpath, recursive=True)
    assert len(_pths) == 1
    args.ckptpath = _pths[0]
    print(args.ckptpath)
    exp_name = args.ckptpath.lower().split('/')[-4]

    idxtrajname = exp_name.lower().split('-')[0]
    train_c_data = int(idxtrajname.split('type')[-1].split('_')[0])
    print(exp_name)
    algohyps = '-'.join(exp_name.lower().split('-')[1:])
    hsizeactv = algohyps.split('_')[1].split('-')
    args.hidden_size = [int(x) for x in hsizeactv[1:3]]
    args.activation = hsizeactv[3]

    method_name_toks = exp_name.lower().split('-')[1].split('_')
    args.il_method, args.rl_method = method_name_toks[:2]
    if len(method_name_toks) == 3 and 'linear' == method_name_toks[2]:
        args.info_loss_type = 'linear'

    if "info" in args.il_method and args.encode_sampling is None:
        if "es=u" in exp_name:
            args.encode_sampling = "uniform"
        if "es=n" in exp_name:
            args.encode_sampling = "normal"
        if "es=c" in exp_name:
            args.encode_sampling = "cyclic"
        if "es=z" in exp_name:
            args.encode_sampling = "zero"
    args.norm_obs = 0
    if "no1" in exp_name:
        args.norm_obs = 1
    if "no2" in exp_name:
        args.norm_obs = 2

    if "reg10" in exp_name or "reg11" in exp_name:
        args.sn_dec = 1

    # setting correct disc fn parameters
    srstr = exp_name.split('sr')[-1].split('_')[0]
    args.sym_rew, args.shaped_reward, args.cond_rew, args.offset_reward = [int(x) for x in srstr]
    args.crew_grew = '_g1_s' in exp_name

    cdt = [tok for tok in exp_name.split('_') if tok.startswith('cr')][0]
    args.clip_discriminator = int(cdt[2:])

    # defaults
    args.nthreads = 1

    args.normalize_code = 0

    if args.encode_sampling is None:
        # args.encode_sampling = 'uniform'
        args.encode_sampling = 'normal'

    args.c_data = train_c_data

    print('v_data:', args.v_data)
    print('Inferred from ckptpath name:')
    print('il_method:', args.il_method)
    print('rl_method:', args.rl_method)
    print('activation:', args.activation)
    print('hidden_size:', args.hidden_size)
    print('norm_obs:', args.norm_obs)
    print('info_loss_type:', args.info_loss_type)
    print('encode_sampling:', args.encode_sampling)
    print('normalize_code:', args.normalize_code)
    print('tl_emb:', args.tl_emb)
    print('sym_rew:', args.sym_rew, 'shaped_reward:', args.shaped_reward, 'cond_rew:', args.cond_rew, 'offset_reward:', args.offset_reward)
    print('TRAINED C_DATA:', train_c_data)
    print('ARG C_DATA:', args.c_data)
    rl_default_parser(args)
    irl_default_parser(args)

    if args.nthreads is not None:
        torch.set_num_threads(args.nthreads)
    torch.manual_seed(args.seed)
    if use_gpu:
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        print(colored("Using CUDA.", p_color))
    np.random.seed(args.seed)
    random.seed(args.seed)
    test_cpu = True      # Set to True to avoid moving gym's state to gpu tensor every step during testing.

    env_name = args.env_name
    env, env_test, state_dim, action_dim, a_bound, is_disc_action, action_num = make_env(args)
    args.t_max = 1000

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    # infer encode_dim from ckpt
    _wts = torch.load(args.ckptpath)
    args.encode_dim = encode_dim = _wts['affine_layers.0.weight'].size(1) - state_dim
    print('args.encode_dim:', args.encode_dim)

    """define actor and critic"""
    assert not is_disc_action
    if args.rl_method == "ac":
        policy_updater = AC(state_dim=state_dim, action_dim=action_dim, args=args, a_bound=a_bound, encode_dim=encode_dim)
    if args.rl_method == "sac":
        policy_updater = SAC(state_dim=state_dim, action_dim=action_dim, args=args, a_bound=a_bound, encode_dim=encode_dim)
    if args.rl_method == "td3":
        policy_updater = TD3(state_dim=state_dim, action_dim=action_dim, args=args, a_bound=a_bound, encode_dim=encode_dim)
    if args.rl_method == "trpo":
        policy_updater = TRPO(state_dim=state_dim, action_dim=action_dim, args=args, a_bound=a_bound, encode_dim=encode_dim)
    if args.rl_method == "ppo" or args.rl_method == "ppobc":
        policy_updater = PPO(state_dim=state_dim, action_dim=action_dim, args=args, a_bound=a_bound, encode_dim=encode_dim)
    # class DemoAgent(object):
    #     def __init__(self):
    #         self.dummy = IRL(1, 1, args, initialize_net=True, load_verbose=False)
    #         self.update_type = "on_policy"
    #         self.i = -1
    #         self.did = 0
    #         self.load_model = lambda x: None
    #         self.policy_to_device = lambda x: None
    #     def greedy_action(self, *args, **kwargs):
    #         self.i += 1
    #         try:
    #             action = self.dummy.expert_actions_train[self.did][self.i]
    #         except:
    #             self.i = -1
    #             self.did += 1
    #             action = np.array([0, 0, 0, 0])
    #         return torch.FloatTensor(action)
    # policy_updater = DemoAgent()

    update_type = policy_updater.update_type  # "on_policy" or "off_policy"
    if args.max_step is None:
        if update_type == "on_policy":
            args.max_step = 5000000
            if args.psi_param_std is None: args.psi_param_std = 0 
        elif update_type == "off_policy":
            args.max_step = 1000000     
            if args.psi_param_std is None: args.psi_param_std = 1 
        if args.env_atari:
            args.max_step = args.max_step * 10 

        try:
            if args.il_method == "infogail":  
                discriminator_updater = InfoGAIL(state_dim=state_dim, action_dim=action_dim, args=args, policy_updater=policy_updater)   # AIRL version need entropy coefficent and policy   
            elif args.il_method == "infogsdr":  
                from core.gsdr import GSDR
                discriminator_updater = GSDR(state_dim=state_dim, action_dim=action_dim, args=args, policy_updater=policy_updater)
            else:
                discriminator_updater = None
        except:
            discriminator_updater = None

    # load model from checkpoint
    model_filename = args.ckptpath
    policy_updater.load_model(model_filename)
    policy_updater.policy_to_device(device_cpu) 
    print("Policy model is loaded from %s" % model_filename )

    try:
        model_filename = args.ckptpath.replace('policy', 'discr')
        model_dict = torch.load(model_filename)
        discriminator_updater.discrim_net.load_state_dict(model_dict['discrim_net'], strict=True)
        discriminator_updater.decoder.load_state_dict(model_dict['decoder'], strict=True)
        print("Discr model is loaded from %s" % model_filename )
    except Exception as e:
        print(e)

    # n_test_episodes = 5 if not args.det_env else 1
    n_test_episodes = 1

    return args, env_test, policy_updater, n_test_episodes, discriminator_updater

def init_info(args, NZ):
    print(f'***** num zs = {NZ} *****')

    info_list = [None]
    if "info" in args.il_method:
        if not args.encode_cont:
            z_list = np.arange(0, args.encode_dim)
        else:
            # hardcode here
            # args.encode_sampling = 'normal'
            # args.encode_sampling = 'uniform'
            # args.encode_sampling = 'cyclic'
            # args.encode_sampling = 'spaced'
            print(f'***** args.encode_sampling = {args.encode_sampling} *****')

            if args.encode_sampling == 'normal' or args.encode_sampling == 'archive':
                z_list = np.random.normal(0, 1, size=(NZ, args.encode_dim))
            elif args.encode_sampling == 'zero':
                z_list = np.zeros((NZ, args.encode_dim))
            elif args.encode_sampling == 'uniform':
                z_list = np.random.uniform(-1, 1, size=(NZ, args.encode_dim))
            elif args.encode_sampling == 'spaced':
                range_bound = -2.0
                num_points = 15
                # num_points = 5
                z0s = np.linspace(-range_bound, range_bound, num=num_points)
                z1s = np.linspace(-range_bound, range_bound, num=num_points)
                z_list = np.array([[z0, z1] for z0 in z0s for z1 in z1s])
                # z_list = np.array([[z0, z1] for z1 in z1s for z0 in z0s])
            else:
                raise NotImplementedError
            if args.normalize_code:
                z_list = z_list / (np.linalg.norm(z_list, axis=1, keepdims=True) + 1e-8)

        info_list = []
        for z_i in z_list:
            if not args.encode_cont:
                latent_code_test = torch.LongTensor(1, 1).fill_(z_i)
                latent_code_onehot_test = torch.FloatTensor(1, args.encode_dim)
                latent_code_onehot_test.zero_()
                latent_code_onehot_test.scatter_(1, latent_code_test, 1)
                latent_code_onehot_test = latent_code_onehot_test.squeeze()  #should have size [num_worker]
            else:
                latent_code_onehot_test = torch.FloatTensor(z_i)
            info_list.append(latent_code_onehot_test)

    return info_list

def visualize(args, test_seed=1):
    num_info = args.num_info if args.num_info is not None else 50
    args, env, policy_updater, n_test_episodes, disc_updater = init(args)
    info_list = init_info(args, num_info)

    if 'hc' in args.env_name.lower():
        MKEY = 'current_vel_mean'
        # n_test_episodes = 1
        n_test_episodes = 5
    elif 'pend' in args.env_name.lower():
        MKEY = 'ramp_pos_mean'
        n_test_episodes = 1
    elif 'fetch' in args.env_name.lower():
        MKEY = 'obj_pos_y_last'
        n_test_episodes = 1
        if 'rect' in args.env_name.lower() or 'square' in args.env_name.lower():
            MKEY = 'placed_pos_xy_last'
    elif 'driveovertake' in args.env_name.lower():
        MKEY = 'mean_headway_last'
        n_test_episodes = 1
    elif 'drivelaneshift' in args.env_name.lower():
        MKEY = 'min_headway_last'
        n_test_episodes = 1
    elif 'tt' in args.env_name.lower():
        MKEY = 'max_ballheight_last'
        n_test_episodes = 5
    else:
        raise NotImplementedError(args.env_name)

    test_list_all = []
    rollout_list_all = []

    # info_list = [
    #     # [ 0.9813208,  0.51421887],
    #     [-1.1880176, -0.5497462 ],
    # ]
    info_list = [torch.Tensor(x) for x in info_list]
    for info_i in tqdm(info_list):
        if use_gpu:
            torch.cuda.manual_seed(test_seed)
            torch.backends.cudnn.deterministic = True
        np.random.seed(test_seed)
        random.seed(test_seed)

        latent_code_onehot_test = info_i
        if 'Pend' in args.env_name:
            args.t_max = 100
        ep_return_list, rollout_list = run_rollouts(args, env, policy_updater, latent_code_onehot_test, n_test_episodes, RENDER_FRAMES=False, LOGPEREP=True, EXPLORE=args.explore)
        ep_return_list = np.asarray(ep_return_list)
        # print('Policy Action log(STD):', policy_updater.policy_net.action_log_std.data.numpy())
        print('Test model with Z: %s Average return: %.2f' % (info_i.data.numpy(), ep_return_list.mean()))

        if args.norm_obs:
            for i in range(len(rollout_list)):
                rollout_list[i]['observations'] = env.unnorm_obs(rollout_list[0]['observations'])

        for i_r in range(len(rollout_list)):
            if MKEY[-5:] == '_mean':
                rollout_list[i_r][MKEY] = np.mean([info_dict[MKEY[:-5]] for info_dict in rollout_list[i_r]['infos']])
            if MKEY[-5:] == '_last':
                rollout_list[i_r][MKEY] = rollout_list[i_r]['infos'][-1][MKEY[:-5]]

        vels_per_z = np.array([r_i[MKEY] for r_i in rollout_list])
        print(f'{MKEY}: {vels_per_z}')

        test_list_all.append(ep_return_list.mean())
        rollout_list_all.append(rollout_list)

    print(np.mean(test_list_all), np.std(test_list_all), np.min(test_list_all), np.max(test_list_all))

    codes = np.array([it.data.numpy() for it in info_list])
    rews = np.array([np.mean([np.sum(r_i['rewards']) for r_i in rlist]) for rlist in rollout_list_all])
    vels = np.array([[r_i[MKEY] for r_i in rlist] for rlist in rollout_list_all])
    print('Mean STD across z:', np.mean(np.std(vels, axis=1)))

    if 'tt' in args.env_name.lower():
        from core.agent import Agent; agent = Agent(env)
        ignore_vals, mincount = [-1], 24
        mvals = []
        for vel in vels:
            # drop atmost 2 -1s
            vel = np.delete(vel, np.where(vel == -1)[0][:2])
            mval = np.mean(vel)
            mvals.append(mval)
        mvals = np.array(mvals)
        diversity = agent.calc_vector_diversity(mvals, ignore_vals=ignore_vals, mincount=mincount)
        print(f'Diversity over {MKEY} ignoring {ignore_vals} with min {mincount} vals:', diversity)

        # import pybullet as p
        # for rls in rollout_list_all:
        #     obss_list = rls[0]['observations']
        #     # add trajectory visualization
        #     bposs = np.array(obss_list)[100:, -3:]
        #     bposs += env.unwrapped.ballpos_offset_real2sim
        #     for a, b in zip(bposs[:-1], bposs[1:]):
        #         tid = p.addUserDebugLine(a, b, [1, 0, 0], 0.1)

    if 'fetchrect' in args.env_name.lower() or 'fetchsquare' in args.env_name.lower():
        # rewards for demos
        def norm_and_get_mean_global_disc(states, actions):
            s_th = states.copy()
            a_th = actions.copy()
            if args.norm_obs > 0:
                s_th = norm_arr(s_th, env.norm_mean, env.norm_std)
            s_th = torch.Tensor(s_th)
            a_th = torch.Tensor(a_th)
            z_th = torch.zeros([s_th.shape[0], args.encode_dim]) + torch.tensor([[0.0, 0.5]])
            dinp = torch.cat([s_th, z_th, a_th], 1)
            # dout = disc_updater.discrim_net(dinp, pure_global=True)
            dout = disc_updater.discrim_net(dinp, pure_local=True)
            return dout.mean().item()

        grew_all = []
        for states, actions in zip(disc_updater.expert_states_train, disc_updater.expert_actions_train):
            lastpos = states[-1, 3:5]
            grew = norm_and_get_mean_global_disc(states, actions)
            grew_all.append([lastpos, grew])
        for states, actions in zip(disc_updater.expert_states_test, disc_updater.expert_actions_test):
            lastpos = states[-1, 3:5]
            grew = norm_and_get_mean_global_disc(states, actions)
            grew_all.append([lastpos, grew])

        placevals = vels.squeeze(1)
        successrate = np.mean(placevals[:, 0] > 0)

        # scatterplot
        xlims = [1.25 - 0.15, 1.25 + 0.15]
        xsegs = 3
        ylims = [0.75 - 0.40, 0.75 + 0.40]
        ysegs = 5
        pad = 0.05
        if 'fetchsquare' in args.env_name.lower():
            xlims = [1.20 - 0.35, 1.20 + 0.35]
            xsegs = 5

        xmap = np.linspace(*xlims, num=xsegs+1, endpoint=True)
        ymap = np.linspace(*ylims, num=ysegs+1, endpoint=True)
        plt.figure()

        plt.subplot(1, 2, 1)
        # limits, grid
        plt.xlim(xlims[0]-pad, xlims[1]+pad); plt.ylim(ylims[0]-pad, ylims[1]+pad)
        for xid in range(xsegs+1): plt.vlines(x=xmap[xid], ymin=ymap[0], ymax=ymap[ysegs], colors='black')
        for yid in range(ysegs+1): plt.hlines(y=ymap[yid], xmin=xmap[0], xmax=xmap[xsegs], colors='black')
        # place locations
        plt.scatter(placevals[:, 0], placevals[:, 1])
        # successrate text
        plt.text(xmap[0]-pad/2, ymap[0]-pad/2, f'success: {successrate:4.2f}')

        plt.subplot(1, 2, 2)
        # limits, grid
        plt.xlim(xlims[0]-pad, xlims[1]+pad); plt.ylim(ylims[0]-pad, ylims[1]+pad)
        for xid in range(xsegs+1): plt.vlines(x=xmap[xid], ymin=ymap[0], ymax=ymap[ysegs], colors='black')
        for yid in range(ysegs+1): plt.hlines(y=ymap[yid], xmin=xmap[0], xmax=xmap[xsegs], colors='black')

        dposs = np.array([x[0] for x in grew_all])
        dsize = np.array([x[1] for x in grew_all])
        psze = 10 + 100*(dsize - dsize.min())/(dsize.max() - dsize.min())
        plt.scatter(dposs[:, 0], dposs[:, 1], s=psze)
        plt.text(xmap[0]-pad/2, ymap[0]-pad/2, f'range min: {dsize.min(): 4.2f} max: {dsize.max(): 4.2f}')

        plt.tight_layout()
        plt.savefig('results_IL/demos_grew.png')
        plt.close()
    
    if 'hc' in args.env_name.lower():
        tgtvel = 3.65
        dists = np.square(vels - tgtvel)
        didxs = np.argsort(dists)[:5]
        tgtcodes = codes[didxs]
        print(tgtcodes, dists[didxs])

        print(f'Displayed: 3D plot of vels for {args.env_name}')
        fig = plt.figure()
        ax = fig.add_subplot(projection='3d')
        ax.scatter3D(codes[:, 0], codes[:, 1], np.mean(vels, axis=1))
        plt.show()

    if 'fetchpickplacewide' in args.env_name.lower():
        vels = vels[:, 0]
        scaled_vels = (vels - 0.75) / 0.4
        scaled_vels = (scaled_vels + 1) * 2.5 - 0.5
        scaled_vels = np.clip(scaled_vels, -0.49, 4.49)
        categs_vels = np.round(scaled_vels).astype(int)
        bools_codes = rews > -18
        grid_cats = count_points_in_cells(codes, categs_vels, bools_codes)

        plt.figure(figsize=(5, 5))
        plt.rc('font', size=20)
        grid_cats_colors = np.zeros(grid_cats.shape + (3,))
        grid_cats_colors[grid_cats == 0] = np.array([1, 1, 1])
        grid_cats_colors[grid_cats == 1] = np.array([1, 0, 0])
        grid_cats_colors[grid_cats == 2] = np.array([1, 1, 0])
        grid_cats_colors[grid_cats == 3] = np.array([0, 1, 0])
        grid_cats_colors[grid_cats == 4] = np.array([0, 1, 1])
        grid_cats_colors[grid_cats == 5] = np.array([0, 0, 1])
        plt.imshow(grid_cats_colors)
        ticks = np.round(np.linspace(-2, 2, 29)[1::2], 1)
        plt.xticks(ticks=np.arange(14)[::3], labels=ticks[::3])
        plt.yticks(ticks=np.arange(14)[::3], labels=ticks[::3])
        plt.tight_layout(pad=0.1)
        outname = 'results_IL/lspace.png'
        plt.savefig(outname)
        print('Saving:', outname)

    # import imageio
    # for ri, rl in enumerate(rollout_list_all[0]):
    #     # imageio.mimwrite(f'results_IL/{ri}.gif', rl['frames'], fps=200)
    #     # imageio.mimsave(f'results_IL/{ri}.gif', rl['frames'], format= 'GIF', fps=200)
    #     imageio.mimsave(f'results_IL/{ri}.gif', rl['frames'], format= 'GIF', duration=1000/200)

def count_points_in_cells(points, cats, bools, ncats=5, cell_size=0.3, range_x=(-2, 2), range_y=(-2, 2)):
    num_x_cells = int((range_x[1] - range_x[0]) / cell_size) + 1
    num_y_cells = int((range_y[1] - range_y[0]) / cell_size) + 1
    grid = np.zeros((num_x_cells, num_y_cells, ncats+1), dtype=int)
    # Populate the grid with the frequency counts
    for point, cat, bl in zip(points, cats, bools):
        p_x, p_y = point
        p_x = np.clip(p_x, range_x[0], range_x[1])
        p_y = np.clip(p_y, range_y[0], range_y[1])
        x_cell = int((p_x - range_x[0]) / cell_size)
        y_cell = int((p_y - range_y[0]) / cell_size)
        if bl:
            grid[x_cell, y_cell, cat+1] += 1
    return np.argmax(grid, axis=2)

def embed_demos(args, test_seed=1):
    args, env, policy_updater, n_test_episodes, du = init(args)
    dummy = IRL(1, 1, args, initialize_net=True, load_verbose=False)

    # dataset
    # state_tensor = torch.FloatTensor(np.concatenate(dummy.expert_states_train))
    # action_tensor = torch.FloatTensor(np.concatenate(dummy.expert_actions_train))
    # id_tensor = torch.LongTensor(np.concatenate(dummy.expert_ids_train))
    state_tensor = torch.FloatTensor(dummy.expert_states_all)
    action_tensor = torch.FloatTensor(dummy.expert_actions_all)
    id_tensor = torch.LongTensor(dummy.expert_ids_all)

    if args.norm_obs:
        mean_th = torch.FloatTensor(env.norm_mean).unsqueeze(0)
        std_th = torch.FloatTensor(env.norm_std).unsqueeze(0)
        state_tensor = torch.clip((state_tensor - mean_th) / std_th, -10, 10)
    _wid2zid = {wid: zid for zid, wid in enumerate(torch.unique(id_tensor).data.numpy())}
    _rwtf = torch.Tensor([_wid2zid[x] for x in id_tensor.data.numpy()])
    idx_tensor = torch.Tensor.long(_rwtf)
    tdmap_tensor = torch.zeros(torch.unique(idx_tensor).shape[0], idx_tensor.shape[0])
    tdmap_tensor[idx_tensor, torch.arange(idx_tensor.shape[0])] = 1
    code_tensor = du.infer_codes_for_trajectories(state_tensor, action_tensor, tdmap_tensor)
    inferred_codes = code_tensor.data.numpy()

    # train
    # if args.norm_obs:
    #     du.normalize_expert_data(env.norm_mean, env.norm_std)
    # du.reinitialize_misc()
    # inferred_codes = du.zdemos_detached.data.numpy()

    print(f'Displayed: 3D scatter plots of vels for {args.env_name}')
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    plt.figure()
    # bound=1.0; plt.xlim(-bound, bound); plt.ylim(-bound, bound)

    for i, (code, color) in enumerate(zip(inferred_codes, cm.rainbow(np.linspace(0,1,inferred_codes.shape[0])))):
        plt.scatter(code[0], code[1], s=10, color=color)
        plt.annotate(str(i), code[:2])
    plt.tight_layout()

    # plt.savefig('results_IL/embed.png')
    plt.show()

def evaluate(args, test_seed=1, robustness=True, LOGPERDEMO=True):
    # set num z to be sampled here
    num_info = args.num_info
    args, env, policy_updater, n_test_episodes, disc_updater = init(args)
    # n_test_episodes = 1
    # n_test_episodes = 5
    n_test_episodes = args.num_eps
    # NPARALLEL = 5
    NPARALLEL = 50

    # to ensure different codes are sampled
    torch.manual_seed(test_seed)
    np.random.seed(test_seed)
    random.seed(test_seed)

    print(f'***** Max Ep Steps: {args.t_max} args.seed {args.seed} test_seed {test_seed} *****')
    print(f'*** budgets = {args.bgt_info} NPARALLEL = {NPARALLEL} n_test_episodes = {n_test_episodes} ***')

    # sampled uniformly from prior
    info_list = init_info(args, num_info)
    test_seed_list = [(test_seed+idx)*54 for idx in range(len(info_list))]

    if 'hc' in args.env_name.lower():
        MKEY = 'current_vel_mean'
        # MTGTVALS = np.linspace(1, 5, 9)
        # MTGTVALS = [1.78, 3.65]
        # MTGTVALS = [0.97, 2.88, 4.87]
        # MTGTVALS = [1.5, 2.0, 2.5, 3.5, 4.0, 4.5]
        MTGTVALS = [0.97, 1.78, 2.88, 3.65, 4.87]
    elif 'pend' in args.env_name.lower():
        MKEY = 'ramp_pos_mean'
        if args.v_data <= 1:
            MTGTVALS = [-0.4, -0.2, 0.0, 0.2, 0.4]
        elif args.v_data == 2:
            MTGTVALS = [-0.721, -0.374, 0.0, 0.407, 0.741]
        if 'short' in args.env_name.lower():
            if args.v_data == 2:
                MTGTVALS = [-0.67, -0.29, -0.00, 0.32, 0.57]
    elif 'fetch' in args.env_name.lower():
        MKEY = 'obj_pos_y_last'
        MTGTVALS = np.linspace(-0.8, 0.8, 5)*0.2 + 0.75
        if 'wide' in args.env_name.lower():
            MTGTVALS = np.linspace(-0.8, 0.8, 5)*0.4 + 0.75
        if 'rect' in args.env_name.lower():
            MKEY = 'placed_pos_xy_last'
            latents = np.array(list(itertools.product(np.linspace(-0.66, 0.66, 3), np.linspace(-0.8, 0.8, 5))))
            MTGTVALS = latents*[0.15, 0.4] + [1.25, 0.75]
        if 'square' in args.env_name.lower():
            MKEY = 'placed_pos_xy_last'
            latents = np.array(list(itertools.product(np.linspace(-0.8, 0.8, 5), np.linspace(-0.8, 0.8, 5))))
            MTGTVALS = latents*[0.35, 0.4] + [1.20, 0.75]
    elif 'drive' in args.env_name.lower():
        MKEY = 'min_headway_last'
        MTGTVALS = [10.92, 18.28, 25.62, 32.91, 40.27]
    else:
        raise NotImplementedError(args.env_name)
    print(MKEY, MTGTVALS)

    info_list_chunks = chunks(info_list, NPARALLEL)
    test_seed_chunks = chunks(test_seed_list, NPARALLEL)
    env_test_chunks = [make_env(args)[1] for _ in range(NPARALLEL)]

    def sample_from_env(idx):
        zsvs_ret = []
        for test_seed_i, info_i in zip(test_seed_chunks[idx], tqdm(info_list_chunks[idx], disable=idx!=0)):
            np.random.seed(test_seed_i)
            random.seed(test_seed_i)
            env_test_chunks[idx].seed(test_seed_i)

            latent_code_onehot_test = info_i
            ep_return_list, rollout_list = run_rollouts(
                args, env_test_chunks[idx],
                policy_updater,
                latent_code_onehot_test,
                n_test_episodes)
            ep_return_list = np.asarray(ep_return_list)
            # print('Test model with Z: %s Average return: %.2f' % (info_i, ep_return_list.mean()))
            # print([np.mean([info[MKEY] for info in r['infos']]) for r in rollout_list])

            if args.norm_obs:
                for i in range(len(rollout_list)):
                    rollout_list[i]['observations'] = env.unnorm_obs(rollout_list[i]['observations'])

            sv = []
            sav = []
            for r in rollout_list:
                sv.append(r['observations'])
                sav.append(np.concatenate([
                    r['observations'][:-1],
                    r['actions'],
                ], axis=1))
                if MKEY[-5:] == '_mean':
                    r[MKEY] = np.mean([info[MKEY[:-5]] for info in r['infos']])
                elif MKEY[-5:] == '_last':
                    r[MKEY] = r['infos'][-1][MKEY[:-5]]
                else:
                    raise NotImplementedError(MKEY)

            sv = np.concatenate(sv, axis=0)
            sav = np.concatenate(sav, axis=0)

            zsvs_ret.append({
                'zv': info_i,
                'return': ep_return_list.mean(),
                'lastrew': np.mean([r['rewards'][-1] for r in rollout_list]),
                'sv_mean': np.mean(sv, axis=0),
                'sv_cov': np.cov(sv, rowvar=False) + np.eye(sv.shape[1])*1e-8,
                'sav_mean': np.mean(sav, axis=0),
                'sav_cov': np.cov(sav, rowvar=False) + np.eye(sav.shape[1])*1e-8,
                MKEY+'_mean': np.mean([r[MKEY] for r in rollout_list], axis=0),
                MKEY+'_std': np.std([r[MKEY] for r in rollout_list], axis=0),
            })
        return zsvs_ret

    # chunked + serial
    # zsvs = [sample_from_env(pidx) for pidx in range(NPARALLEL)]
    # chunked + parallel
    zsvs = Parallel(n_jobs=NPARALLEL)(delayed(sample_from_env)(pidx) for pidx in range(NPARALLEL))
    # make into single list
    zsvs = [pitem for plist in zsvs for pitem in plist]
    zvs = np.array([x.data.numpy() for x in info_list])
    print("zvs shape", zvs.shape[0])

    rets = np.array([r['return'] for r in zsvs])
    print('RT', np.mean(rets), np.std(rets), np.max(rets), np.min(rets))
    lrws = np.array([r['lastrew'] for r in zsvs])
    print('LR', np.mean(lrws), np.std(lrws), np.max(lrws), np.min(lrws))

    # test vel recovery
    vstds = np.array([r[MKEY+'_std'] for r in zsvs])
    vstd_all = np.sqrt(np.mean(np.square(vstds)))
    print(f'VL-std-all', vstd_all, 0.0)

    vels = np.array([r[MKEY+'_mean'] for r in zsvs])
    codes = zvs.copy()

    budget_s = args.bgt_info
    followuprolls = 0

    for budget in budget_s:
        print(f'*** budget = {budget}')
        codes_chunks = chunks(codes, args.num_info // budget)
        vels_chunks = chunks(vels, args.num_info // budget)
        rets_chunks = chunks(rets, args.num_info // budget)

        errors_all = []
        rets_all = []
        for it, tgtvel in enumerate(tqdm(MTGTVALS, disable=True)):
            errors_split = []
            rets_split = []
            for code_chunk, vel_chunk, ret_chunk in zip(codes_chunks, vels_chunks, rets_chunks):
                dist_chunk = np.linalg.norm(vel_chunk - tgtvel, axis=1) if len(vel_chunk.shape) == 2 else np.abs(vel_chunk - tgtvel)
                # dist_chunk = np.abs(vel_chunk - tgtvel)
                didxs_chunk = np.argsort(dist_chunk)
                tgtcodes = code_chunk[didxs_chunk[:1]]
                # tgtcodes = [[-1.1880176, -0.5497462 ]]

                # use same traj
                testvel_chunk = vel_chunk[didxs_chunk[:1]]
                testret_chunk = ret_chunk[didxs_chunk[:1]]
                # sample 5 traj with latent
                # _, veltestrolls = run_rollouts(args, env, policy_updater, torch.FloatTensor(tgtcodes[0]), followuprolls)
                # testvels = np.array([np.mean([ifdict['current_vel'] for ifdict in ri['infos']]) for ri in veltestrolls])

                # print(tgtvel, tgtcodes[0], testvels[0], testrets[0])
                tgtvelerrors = np.linalg.norm(testvel_chunk - tgtvel, axis=1) if len(vel_chunk.shape) == 2 else np.abs(testvel_chunk - tgtvel)
                # tgtvelerrors = np.abs(testvels - tgtvel)
                errors_split.append(tgtvelerrors)
                rets_split.append(testret_chunk)
            errors_split = np.concatenate(errors_split, axis=0)
            rets_split = np.concatenate(rets_split, axis=0)

            print(f'VL{budget}-{it+1}', np.mean(errors_split), np.std(errors_split))
            print(f'RT-VL{budget}-{it+1}', np.mean(rets_split), np.std(rets_split), np.max(rets_split), np.min(rets_split))
            errors_all.append(np.mean(errors_split))
            rets_all.append(np.mean(rets_split))

        print(f'VL{budget}-all', np.mean(errors_all), np.std(errors_all))
        print(f'RT-VL{budget}-all', np.mean(rets_all), np.std(rets_all), np.max(rets_all), np.min(rets_all))

    raise NotImplementedError('KL Evaluation')
    # estimate kl metrics here
    try:
        dummy = IRL(1, 1, args, initialize_net=True, load_verbose=False)
    except Exception as e:
        print(e)
        exit()
    dset_train = list(zip(dummy.expert_states_train, dummy.expert_actions_train, range(len(dummy.expert_states_train))))
    dset_val = list(zip(dummy.expert_states_val, dummy.expert_actions_val, range(len(dummy.expert_states_val))))
    dset_test = list(zip(dummy.expert_states_test, dummy.expert_actions_test, range(len(dummy.expert_states_train))))

    # action likelihood, may be misleading as the numbers for BC will be high
    norm_fn = env.observation if args.norm_obs else lambda x: x
    lps_dset_train = get_best_al(dset_train, zsvs, policy_updater, norm_fn, LOGPERDEMO)
    lps_dset_train, lps_dset_train_rews = zip(*lps_dset_train)
    print(f'AL-train', np.mean(lps_dset_train), np.std(lps_dset_train))
    print(f'RT-AL-train', np.mean(lps_dset_train_rews), np.std(lps_dset_train_rews), np.max(lps_dset_train_rews), np.min(lps_dset_train_rews))
    lps_dset_test = get_best_al(dset_test, zsvs, policy_updater, norm_fn, LOGPERDEMO)
    lps_dset_test, lps_dset_test_rews = zip(*lps_dset_test)
    print(f'AL-test', np.mean(lps_dset_test), np.std(lps_dset_test))
    print(f'RT-AL-test', np.mean(lps_dset_test_rews), np.std(lps_dset_test_rews), np.max(lps_dset_test_rews), np.min(lps_dset_test_rews))

    # measure kl div b/w state feature means
    lps_dset_train = get_best_kl(dset_train, zsvs, LOGPERDEMO)
    lps_dset_train, lps_dset_train_rews = zip(*lps_dset_train)
    print(f'KL-train', np.mean(lps_dset_train), np.std(lps_dset_train))
    print(f'RT-KL-train', np.mean(lps_dset_train_rews), np.std(lps_dset_train_rews), np.max(lps_dset_train_rews), np.min(lps_dset_train_rews))
    lps_dset_test = get_best_kl(dset_test, zsvs, LOGPERDEMO)
    lps_dset_test, lps_dset_test_rews = zip(*lps_dset_test)
    print(f'KL-test', np.mean(lps_dset_test), np.std(lps_dset_test))
    print(f'RT-KL-test', np.mean(lps_dset_test_rews), np.std(lps_dset_test_rews), np.max(lps_dset_test_rews), np.min(lps_dset_test_rews))

    lps_dset_train = get_best_kl(dset_train, zsvs, include_action=True, LOGPERDEMO=LOGPERDEMO)
    lps_dset_train, lps_dset_train_rews = zip(*lps_dset_train)
    print(f'KLSA-train', np.mean(lps_dset_train), np.std(lps_dset_train))
    print(f'RT-KLSA-train', np.mean(lps_dset_train_rews), np.std(lps_dset_train_rews), np.max(lps_dset_train_rews), np.min(lps_dset_train_rews))
    lps_dset_test = get_best_kl(dset_test, zsvs, include_action=True, LOGPERDEMO=LOGPERDEMO)
    lps_dset_test, lps_dset_test_rews = zip(*lps_dset_test)
    print(f'KLSA-test', np.mean(lps_dset_test), np.std(lps_dset_test))
    print(f'RT-KLSA-test', np.mean(lps_dset_test_rews), np.std(lps_dset_test_rews), np.max(lps_dset_test_rews), np.min(lps_dset_test_rews))

    svms = [r['sv_mean'] for r in zsvs]
    svms0 = np.expand_dims(svms, axis=0)
    svms1 = np.expand_dims(svms, axis=1)
    dists = np.sum(np.square(svms0 - svms1), axis=2)

    # estimate diversity
    # from LTD3 paper
    # mulp = -1 / (2 * LENS**2)
    # mat = np.exp(mulp * dists)
    # div = np.linalg.det(mat)

    # mean log distance with kth nearest neighbour
    # for k in np.arange(1, zvs.shape[0], 10):
    # for k in np.arange(1, zvs.shape[0]+1, zvs.shape[0]//5):
    for k in [zvs.shape[0]//2]:
        dists_k = np.partition(dists, k, axis=1)
        dists_k = dists_k[:, k]
        div = np.sum(np.log(dists_k))
        print(f'DV{k}', div)

    # Testing robustness here
    print(f'***** Max Ep Steps: {args.t_max} *****')
    if args.env_id == -9 and robustness:
        # all
        # test_envnames = ['WalkerCustom', 'WalkerCustomShortOne', 'WalkerCustomShortTwo', 'WalkerCustomShortLow', 'WalkerCustomShortHigh']
        # test_envnames = [f'WalkerCustomForce-{i}' for i in range(1, 20)]
        # test_envnames = [f'WalkerCustomMotor-{i}' for i in range(10, 110, 10)]

        # reported
        test_envnames = ['WalkerCustom']
        test_envnames += [f'WalkerCustomForce-{i}' for i in range(5, 21, 5)]
        test_envnames += [f'WalkerCustomMotor-{i}' for i in range(25, 125, 25)]
        test_envnames += ['WalkerCustomShortOne', 'WalkerCustomShortTwo', 'WalkerCustomShortLow', 'WalkerCustomShortHigh']
    else:
        raise NotImplementedError

    for ei, test_envname in enumerate(test_envnames):
        args.env_name = test_envname
        env = make_env(args)[0]

        rets = []

        for info_i in tqdm(info_list, disable=False):
            if use_gpu:
                torch.cuda.manual_seed(test_seed)
                torch.backends.cudnn.deterministic = True
            np.random.seed(test_seed)
            random.seed(test_seed)

            latent_code_onehot_test = info_i
            ep_return_list, rollout_list = run_rollouts(args, env, policy_updater, latent_code_onehot_test, n_test_episodes)
            ep_return_list = np.asarray(ep_return_list)
            # print('Test model with Z: %s Average return: %.2f' % (info_i, ep_return_list.mean()))

            rets.append(ep_return_list.mean())

        print(f'RTB-{test_envname}', np.mean(rets), np.std(rets), np.max(rets), np.min(rets))
        env.reset(); env.close()

def sample_from_env(params, serial=False):
    idx, test_seed_chunks, info_list_chunks, env_test_chunks, policy_updater, n_test_episodes, MKEY = params
    zsvs_ret = []
    for test_seed_i, info_i in zip(test_seed_chunks[idx], tqdm(info_list_chunks[idx], disable=idx!=0 and not serial)):
        np.random.seed(test_seed_i)
        random.seed(test_seed_i)
        env_test_chunks[idx].seed(test_seed_i)

        latent_code_onehot_test = info_i
        ep_return_list, rollout_list = run_rollouts(
            args, env_test_chunks[idx],
            policy_updater,
            latent_code_onehot_test,
            n_test_episodes)
        ep_return_list = np.asarray(ep_return_list)
        # print('Test model with Z: %s Average return: %.2f' % (info_i, ep_return_list.mean()))
        # print([np.mean([info[MKEY] for info in r['infos']]) for r in rollout_list])

        if args.norm_obs:
            for i in range(len(rollout_list)):
                rollout_list[i]['observations'] = env.unnorm_obs(rollout_list[i]['observations'])

        sv = []
        sav = []
        for r in rollout_list:
            sv.append(r['observations'])
            sav.append(np.concatenate([
                r['observations'][:-1],
                r['actions'],
            ], axis=1))
            if MKEY[-5:] == '_mean':
                r[MKEY] = np.mean([info[MKEY[:-5]] for info in r['infos']])
            elif MKEY[-5:] == '_last':
                r[MKEY] = r['infos'][-1][MKEY[:-5]]
            else:
                raise NotImplementedError(MKEY)

        sv = np.concatenate(sv, axis=0)
        sav = np.concatenate(sav, axis=0)

        # for a latent vector, remove atmost two -1s. Set the value to -1 if there is still a -1 left in the list
        filt_vel = np.array([r[MKEY] for r in rollout_list])
        filt_vel = np.delete(filt_vel, np.where(filt_vel == -1)[0][:2])

        if -1 in filt_vel.tolist():
            filtmean_vel = -1
            filtstd_vel = 0
        else:
            filtmean_vel = np.mean(filt_vel)
            filtstd_vel = np.std(filt_vel)

        zsvs_ret.append({
            'zv': info_i,
            'return': ep_return_list.mean(),
            'lastrew': np.mean([r['rewards'][-1] for r in rollout_list]),
            'sv_mean': np.mean(sv, axis=0),
            'sv_cov': np.cov(sv, rowvar=False) + np.eye(sv.shape[1])*1e-8,
            'sav_mean': np.mean(sav, axis=0),
            'sav_cov': np.cov(sav, rowvar=False) + np.eye(sav.shape[1])*1e-8,
            MKEY+'_mean': np.mean([r[MKEY] for r in rollout_list], axis=0),
            MKEY+'_std': np.std([r[MKEY] for r in rollout_list], axis=0),
            MKEY+'_filtmean': filtmean_vel,
            MKEY+'_filtstd': filtstd_vel,
        })
    return zsvs_ret

def vstats(args, test_seed=1, robustness=True, LOGPERDEMO=True):
    # set num z to be sampled here
    num_info = args.num_info
    args, env, policy_updater, n_test_episodes, disc_updater = init(args)
    # n_test_episodes = 1
    # n_test_episodes = 5
    n_test_episodes = args.num_eps
    # NPARALLEL = 5
    NPARALLEL = 20

    # to ensure different codes are sampled
    torch.manual_seed(test_seed)
    np.random.seed(test_seed)
    random.seed(test_seed)

    print(f'***** Max Ep Steps: {args.t_max} args.seed {args.seed} test_seed {test_seed} *****')
    print(f'*** NPARALLEL = {NPARALLEL} n_test_episodes = {n_test_episodes} ***')

    # sampled uniformly from prior
    info_list = init_info(args, num_info)
    test_seed_list = [(test_seed+idx)*54 for idx in range(len(info_list))]

    if 'tt' in args.env_name.lower():
        MKEY = 'max_ballheight_last'
        n_test_episodes = 5
    else:
        raise NotImplementedError(args.env_name)
    print(MKEY)

    info_list_chunks = chunks(info_list, NPARALLEL)
    test_seed_chunks = chunks(test_seed_list, NPARALLEL)
    env_test_chunks = [make_env(args)[1] for _ in range(NPARALLEL)]
    pparams = [(pidx, test_seed_chunks, info_list_chunks, env_test_chunks, policy_updater, n_test_episodes, MKEY) for pidx in range(NPARALLEL)]

    # chunked + serial
    # zsvs = [sample_from_env(pparam, serial=True) for pparam in pparams]
    # chunked + parallel, not working for TT
    # zsvs = Parallel(n_jobs=NPARALLEL)(delayed(sample_from_env)(pparam) for pparam in pparams)
    # chunked + parallel with multiprocessing, value will change from serial but will be seeded
    from signal import signal, SIGINT
    def initializer(): signal(SIGINT, lambda: None)
    with mp.Pool(NPARALLEL, initializer) as pool: zsvs = pool.map(sample_from_env, pparams)
    # make into single list
    zsvs = [pitem for plist in zsvs for pitem in plist]
    zvs = np.array([x.data.numpy() for x in info_list])
    print("zvs shape", zvs.shape[0])

    rets = np.array([r['return'] for r in zsvs])
    print('RT', np.mean(rets), np.std(rets), np.max(rets), np.min(rets))
    lrws = np.array([r['lastrew'] for r in zsvs])
    print('LR', np.mean(lrws), np.std(lrws), np.max(lrws), np.min(lrws))

    # vels = np.array([r[MKEY+'_mean'] for r in zsvs])
    fvels = np.array([r[MKEY+'_filtmean'] for r in zsvs])
    print('SR', np.mean(fvels != -1))

    valid_fvels = fvels[fvels != -1]
    if valid_fvels.shape[0] < args.num_info//2:
        print(f'WARN!! Successful samples less than {args.num_info//2}. Subsampling')
        remsamples = args.num_info//2 - valid_fvels.shape[0]
        extra_fvels = np.random.choice(valid_fvels, remsamples)
        valid_fvels = np.concatenate([valid_fvels, extra_fvels])
    chosen_fvels = np.random.choice(valid_fvels, args.num_info//2)

    mus = np.array(chosen_fvels).reshape(-1, 1)
    mus0 = np.expand_dims(mus, axis=0)
    mus1 = np.expand_dims(mus, axis=1)
    dists = np.sum(np.square(mus0 - mus1), axis=2) + 1e-8

    K = mus.shape[0]//2
    dists_k = np.partition(dists, K, axis=1)
    dists_k = dists_k[:, K]
    div = np.mean(np.log(dists_k))

    print('DV50', div)

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF
from warnings import simplefilter
from sklearn.exceptions import ConvergenceWarning
simplefilter("ignore", category=ConvergenceWarning)

def get_best_gp(budget, prior_sampler_fn=None, metric_fn=None, metric_tf_fn=lambda x: x, eps=0.1, return_values=False):
    kernel = 1 * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2))
    gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=2, random_state=42, normalize_y=True)

    def gp_sampler_fn():
        cands_info = prior_sampler_fn(num=budget*10)
        cands_val = gp.predict(cands_info)
        # print(np.abs(cands_info).max(axis=0), cands_val.min(), cands_val.max())
        return cands_info[np.argmax(cands_val)]

    infos = []
    vals = []
    for i in tqdm(range(budget), leave=False):
        bgp = False
        if np.random.uniform() > eps and len(infos) >= 2:
            info_i = gp_sampler_fn()
            bgp = True
        else:
            info_i = prior_sampler_fn()[0]
        val_i = metric_fn(info_i)
        # print(i, bgp, info_i, val_i)

        infos.append(info_i)
        vals.append(val_i)
        if len(infos) >= 2 and eps < 1.0:
            gp.fit(infos, metric_tf_fn(vals))
            # if len(infos) >= 2: print(gp.kernel_)
            # arrv = np.concatenate([infos, np.reshape(metric_tf_fn(vals), (-1, 1))], axis=1)
            # np.set_printoptions(suppress=True); print(arrv)
            # print(gp.X_train_.shape)

    if return_values:
        return vals
    else:
        return vals[np.argmax(metric_tf_fn(vals))]

def get_best_gp_list(budget, rolloutdata, metric_fn=None, metric_tf_fn=lambda x: x, eps=0.1, return_values=False, return_all=False, np_seed=None):
    np_random = np.random.RandomState(np_seed)
    kernel = 1 * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2))
    gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=2, random_state=42, normalize_y=True)

    cands_global = list(rolloutdata.keys())
    # print(len(cands_global))

    def prior_sampler_fn():
        cidx = np_random.randint(0, len(cands_global))
        return cands_global.pop(cidx)

    def gp_sampler_fn():
        cands_info = np.array([rolloutdata[ridx]['code'] for ridx in cands_global])
        cands_val = gp.predict(cands_info)
        return cands_global.pop(np.argmax(cands_val))

    infos = []
    vals = []
    # for i in tqdm(range(budget), leave=False):
    for i in range(budget):
        # info_i = prior_sampler_fn()
        bgp = False
        if np_random.uniform() > eps and len(infos) >= 2:
            info_i = gp_sampler_fn()
            bgp = True
        else:
            info_i = prior_sampler_fn()
        val_i = metric_fn(info_i)
        # print(i, bgp, info_i, val_i)

        infos.append(info_i)
        vals.append(val_i)
        if len(infos) >= 2 and eps < 1.0:
            codes = np.array([rolloutdata[ridx]['code'] for ridx in infos])
            gp.fit(codes, metric_tf_fn(vals))
            # if len(codes) >= 2: print(gp.kernel_)
            # arrv = np.concatenate([codes, np.reshape(metric_tf_fn(vals), (-1, 1))], axis=1)
            # np.set_printoptions(suppress=True); print(arrv)
            # print(gp.X_train_.shape)

    if return_all:
        return infos, vals
    elif return_values:
        return vals
    else:
        return vals[np.argmax(metric_tf_fn(vals))]

def evaluate_gp_list(args, test_seed=1, robustness=True, LOGPERDEMO=True):

    args, env, policy_updater, n_test_episodes, disc_updater = init(args)
    n_test_episodes = 1

    torch.manual_seed(test_seed)
    if use_gpu:
        torch.cuda.manual_seed(test_seed)
        torch.backends.cudnn.deterministic = True
    np.random.seed(test_seed)
    random.seed(test_seed)

    assert args.encode_cont
    assert "info" in args.il_method
    print(f'***** args.encode_sampling = {args.encode_sampling} with GP! *****')

    # set buffer for GP
    # bufsize_info = 100
    bufsize_info = args.num_info
    info_list = init_info(args, bufsize_info)
    test_seed_list = [(test_seed+idx)*54 for idx in range(len(info_list))]

    NPARALLEL = 8
    info_list_chunks = chunks(info_list, NPARALLEL)
    test_seed_chunks = chunks(test_seed_list, NPARALLEL)
    env_test_chunks = [make_env(args)[1] for _ in range(NPARALLEL)]

    def sample_from_env(idx):
        rdata_ret = []
        for test_seed_i, info_i in zip(test_seed_chunks[idx], tqdm(info_list_chunks[idx], disable=True)):
            np.random.seed(test_seed_i)
            random.seed(test_seed_i)
            env_test_chunks[idx].seed(test_seed_i)

            rets, rlist = run_rollouts(
                args, env_test_chunks[idx], policy_updater,
                info_i,
                n_test_episodes,
                LOGPERDEMO)
            if args.norm_obs:
                for ir in range(len(rlist)):
                    rlist[ir]['observations'] = env.unnorm_obs(rlist[ir]['observations'])
            rdata_ret.append({
                'code': info_i.data.numpy(),
                'rets': rets,
                'rlist': rlist,
            })
        return rdata_ret

    # chunked + serial
    # rolloutdata = [sample_from_env(pidx) for pidx in range(NPARALLEL)]
    # chunked + parallel
    rolloutdata = Parallel(n_jobs=NPARALLEL)(delayed(sample_from_env)(pidx) for pidx in range(NPARALLEL))
    # make into single list + dict
    rolloutdata = [pitem for plist in rolloutdata for pitem in plist]
    rolloutdata = {i: pitem for i, pitem in enumerate(rolloutdata)}

    # set budget for GP
    budget = 10
    followuprolls = 3
    gp_eps = 0.25
    # gp_eps = 1.0

    print('RT', np.mean([0]), np.std([0]), np.max([0]), np.min([0]))
    print('LR', np.mean([0]), np.std([0]), np.max([0]), np.min([0]))
    print('DV0', 0.0)

    def _mae_info_list(info_idx, tgtvel_i):
        rlist = rolloutdata[info_idx]['rlist']
        cvel = np.mean([np.mean([info['current_vel'] for info in r['infos']]) for r in rlist])
        velerror = np.abs(cvel - tgtvel_i)
        return velerror, np.mean(rolloutdata[info_idx]['rets'])

    def per_tgtvel_fn(tgtvel_i, idx):
        metric_fn = lambda x: _mae_info_list(x, tgtvel_i)
        # only looks at vel mae
        # metric_tf_fn = lambda x: -np.log(np.array([xi for xi, xj in x]))
        metric_tf_fn = lambda x: -np.array([xi for xi, xj in x])
        gp_maes = []
        uf_maes = []
        for eval_i in range(args.num_info // budget):
            b_gp_l = get_best_gp_list(
                budget, rolloutdata,
                metric_fn, metric_tf_fn,
                eps=gp_eps, np_seed=1234+idx+256*eval_i,
                return_all=True)
            gp_mae = [metric_fn(x)[0] for x in b_gp_l[0]]
            
            gp_mae_min_idx = np.argmin(gp_mae)

            # use stored value
            # gp_mae_min = gp_mae[gp_mae_min_idx]
            # rollout again
            gp_mae_min_code = rolloutdata[b_gp_l[0][gp_mae_min_idx]]['code']
            env_test_seed_i = 3456+idx+1234*eval_i

            np.random.seed(env_test_seed_i)
            random.seed(env_test_seed_i)
            env_test_chunks[idx].seed(env_test_seed_i)

            _, veltestrolls = run_rollouts(
                args, env_test_chunks[idx],
                policy_updater,
                torch.FloatTensor(gp_mae_min_code),
                followuprolls)
            testvels = np.array([np.mean([ifdict['current_vel'] for ifdict in ri['infos']]) for ri in veltestrolls])
            # print(gp_mae_min_code, tgtvel_i, testvels)
            gp_mae_min = np.mean(np.abs(testvels - tgtvel_i))
            # import pdb; pdb.set_trace()

            gp_maes.append(gp_mae_min)
        # print(tgtvel_i, np.mean(gp_maes), np.mean(uf_maes))
        return np.mean(gp_maes), 1000

    MTGTVALS = [0.97, 1.78, 2.88, 3.65, 4.87]
    # velerrors = [per_tgtvel_fn(tgtvel_i, idx) for idx, tgtvel_i in enumerate(tqdm(MTGTVALS))]
    velerrors = Parallel(n_jobs=5)(delayed(per_tgtvel_fn)(tgtvel_i, idx) for idx, tgtvel_i in enumerate(MTGTVALS))
    velerrors, velerrors_rews = zip(*velerrors)
    for tvi in range(len(MTGTVALS)):
        print(f'VL-{tvi+1}', velerrors[tvi], 0.0)
    print(f'VL-all', np.mean(velerrors), np.std(velerrors))

    raise NotADirectoryError('KL Metrics')
    try:
        dummy = IRL(1, 1, args, initialize_net=True, load_verbose=False)
    except Exception as e:
        print(e)
        exit()
    dset_train = list(zip(dummy.expert_states_train, dummy.expert_actions_train, range(len(dummy.expert_states_train))))
    dset_val = list(zip(dummy.expert_states_val, dummy.expert_actions_val, range(len(dummy.expert_states_val))))
    dset_test = list(zip(dummy.expert_states_test, dummy.expert_actions_test, range(len(dummy.expert_states_train))))

    def _klsa_info_list(info_idx, traj_i, ignore_action=False):
        rlist = rolloutdata[info_idx]['rlist']
        if ignore_action:
            polvec = np.concatenate([r['observations'] for r in rlist])
        else:
            polvec = np.concatenate([np.concatenate([r['observations'][:-1], r['actions']], axis=1) for r in rlist])
        if ignore_action:
            expvec = traj_i[0]
        else:
            expvec = np.concatenate([traj_i[0], traj_i[1]], axis=1)
        val = kl_metric(calc_mvn_params(expvec), calc_mvn_params(polvec))
        return val, np.mean(rolloutdata[info_idx]['rets'])

    def per_traj_fn(traj_i, idx):
        metric_fn = lambda x: _klsa_info_list(x, traj_i, ignore_action=False)
        # only looks at KL
        metric_tf_fn = lambda x: -np.log(np.array([xi for xi, xj in x]))
        # looks at KL + reward?
        # metric_tf_fn = lambda x: np.array([
        #     -np.log(kl)/np.log(10) + rw/2600
        #     # -kl/200 + rw/2600
        #     for kl, rw in x])
        return get_best_gp_list(num_info, rolloutdata, metric_fn, metric_tf_fn, eps=gp_eps, np_seed=1234+idx)

    print('AL-train', np.mean([0]), np.std([0]))
    print('RT-AL-train', np.mean([0]), np.std([0]), np.max([0]), np.min([0]))
    print('AL-test', np.mean([0]), np.std([0]))
    print('RT-AL-test', np.mean([0]), np.std([0]), np.max([0]), np.min([0]))

    print('KL-train', np.mean([0]), np.std([0]))
    print('RT-KL-train', np.mean([0]), np.std([0]), np.max([0]), np.min([0]))
    print('KL-test', np.mean([0]), np.std([0]))
    print('RT-KL-test', np.mean([0]), np.std([0]), np.max([0]), np.min([0]))

    # lps_dset_train = [per_traj_fn(traj_i, idx) for idx, traj_i in enumerate(tqdm(dset_train))]
    lps_dset_train = Parallel(n_jobs=NPARALLEL)(delayed(per_traj_fn)(traj_i, idx) for idx, traj_i in enumerate(dset_train))
    lps_dset_train, lps_dset_train_rews = zip(*lps_dset_train)
    print(f'KLSA-train', np.mean(lps_dset_train), np.std(lps_dset_train))
    print(f'RT-KLSA-train', np.mean(lps_dset_train_rews), np.std(lps_dset_train_rews), np.max(lps_dset_train_rews), np.min(lps_dset_train_rews))

    # lps_dset_test = [per_traj_fn(traj_i, idx) for idx, traj_i in enumerate(tqdm(dset_test))]
    lps_dset_test = Parallel(n_jobs=NPARALLEL)(delayed(per_traj_fn)(traj_i, idx) for idx, traj_i in enumerate(dset_test))
    lps_dset_test, lps_dset_test_rews = zip(*lps_dset_test)
    print(f'KLSA-test', np.mean(lps_dset_test), np.std(lps_dset_test))
    print(f'RT-KLSA-test', np.mean(lps_dset_test_rews), np.std(lps_dset_test_rews), np.max(lps_dset_train_rews), np.min(lps_dset_train_rews))

    # Testing robustness here
    raise NotImplementedError('Robustness')
    if args.env_id != -9 or not robustness:
        raise NotImplementedError('Robustness')
    test_envnames = ['WalkerCustom']
    test_envnames += [f'WalkerCustomForce-{i}' for i in range(5, 21, 5)]
    test_envnames += [f'WalkerCustomMotor-{i}' for i in range(25, 125, 25)]
    test_envnames += ['WalkerCustomShortOne', 'WalkerCustomShortTwo', 'WalkerCustomShortLow', 'WalkerCustomShortHigh']

    def prior_sampler_fn(num=1):
        if args.encode_sampling == 'normal':
            z_list = np.random.normal(0, 1, size=(num, args.encode_dim))
        elif args.encode_sampling == 'uniform':
            z_list = np.random.uniform(-1, 1, size=(num, args.encode_dim))
        else:
            raise NotImplementedError
        if args.normalize_code:
            z_list = z_list / (np.linalg.norm(z_list, axis=1, keepdims=True) + 1e-8)
        return z_list

    def _reward_info(info_i, env_i, last_reward=False):
        info_i = torch.FloatTensor(info_i)
        ep_return_list, rollout_list = run_rollouts(args, env_i, policy_updater, info_i, n_test_episodes)
        if last_reward:
            ep_return_list = [r['rewards'][-1] for r in rollout_list]
        return np.mean(ep_return_list)

    for ei, test_envname in enumerate(tqdm(test_envnames)):
        args.env_name = test_envname
        env_test = make_env(args)[0]
        ereward_info = lambda x: _reward_info(x, env_i=env_test, last_reward=False)
        rets = get_best_gp(num_info, prior_sampler_fn, ereward_info, eps=gp_eps, return_values=True)
        print(f'RTB-{test_envname}', np.mean(rets), np.std(rets), np.max(rets), np.min(rets))
        env_test.reset(); env_test.close()

if __name__ == "__main__":
    args = args_parser(set_defaults=False)
    # plot_demos(args)
    if args.mode == 'viz':
        visualize(args, test_seed=args.test_seed)
    elif args.mode == 'embed':
        embed_demos(args, test_seed=args.test_seed)
    elif args.mode == 'prior':
        evaluate(args, robustness=False, test_seed=args.test_seed, LOGPERDEMO=False)
    elif args.mode == 'gp':
        evaluate_gp_list(args, robustness=False, test_seed=args.test_seed, LOGPERDEMO=False)
    elif args.mode == 'vstats':
        vstats(args, robustness=False, test_seed=args.test_seed, LOGPERDEMO=False)
    else:
        raise NotImplementedError
