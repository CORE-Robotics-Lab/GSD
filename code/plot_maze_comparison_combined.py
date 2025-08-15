
from run_model import run_rollouts, init_info, args_parser
from run_model import init as vild_init
from core.agent import get_code_colors, trans_arr2grid, get_obs_from_xy

from my_utils import *
from tqdm import tqdm
from matplotlib import pyplot as plt
import h5py
import matplotlib.gridspec as gridspec

def get_codes_trajs_gtspace(mdlpath):
    args = args_parser(set_defaults=False, args_list=['--env_id', '-5'])
    assert 'maze' in args.env_name.lower()
    num_info = args.num_info if args.num_info is not None else 10
    args.ac_dec = 0
    test_seed = 1
    args.encode_sampling = 'spaced'
    args.ckptpath = mdlpath
    if 'reg10' in args.ckptpath:
        args.sn_dec = 1
    args, env, policy_updater, n_test_episodes, du = vild_init(args)
    info_list = init_info(args, num_info)

    test_list_all = []
    rollout_list_all = []
    info_list = [torch.Tensor(x) for x in info_list]
    for info_i in tqdm(info_list):
        if use_gpu:
            torch.cuda.manual_seed(test_seed)
            torch.backends.cudnn.deterministic = True
        np.random.seed(test_seed)
        random.seed(test_seed)

        latent_code_onehot_test = info_i
        ep_return_list, rollout_list = run_rollouts(args, env, policy_updater, latent_code_onehot_test, n_test_episodes, RENDER_FRAMES=False, LOGPEREP=False)
        ep_return_list = np.asarray(ep_return_list)
        # print('Test model with Z: %s Average return: %.2f' % (info_i, ep_return_list.mean()))

        test_list_all.append(ep_return_list.mean())
        rollout_list_all.append(rollout_list)

    print(np.mean(test_list_all), np.std(test_list_all), np.min(test_list_all), np.max(test_list_all))
    codes = np.array([it.data.numpy() for it in info_list])
    colors = get_code_colors(codes)

    def code_fn(s_np, blowup=False, return_prob=False):
        with torch.no_grad():
            assert s_np.ndim == 2
            if blowup: s_np = get_obs_from_xy(s_np)
            s_th = torch.Tensor(s_np)
            r_th, p_th = du.infer_code(s_th, torch.zeros_like(s_th[:, :2]), return_prob=return_prob)
        return r_th.data.numpy(), p_th.data.numpy()

    gtspace = itertools.product(*[
        np.linspace(-mazehalfwidth, mazehalfwidth, 100).tolist(),
        np.linspace(-mazehalfheight, mazehalfheight, 100).tolist(),
    ])
    gtspace = np.array([list(pt) for pt in gtspace])
    code_gtspace, _ = code_fn(gtspace, blowup=True, return_prob=True)

    trajlist = []
    for code, rollout_list in zip(codes, rollout_list_all):
        rlt = rollout_list[0]
        xs = rlt['observations'][:, 0]
        ys = rlt['observations'][:, 1]
        trajlist.append((xs, ys))
    return codes, trajlist, code_gtspace

mazehalfwidth = 3.0
mazehalfheight = 2.0
plt.rc('font', size=28)
plt.rcParams['font.weight'] = 'normal'
plt.rcParams['text.usetex'] = True
plt.rcParams['axes.labelpad'] = -2
plt.rcParams['axes.labelsize'] = 24
plt.rcParams['xtick.labelsize'] = 24
plt.rcParams['ytick.labelsize'] = 24

plottitle_bboxparams = {
    'facecolor': 'white',
    'edgecolor': 'black',
    'linewidth': 2,
    'pad': 10,
}
plottitle_position = 0.85
plottitle_fontsize = 28

coltitle_offset = 0.13
coltitle_multiplier = 0.25
coltitle_texts = [
    r'\textbf{a) Z, Demos}',
    r'\textbf{b) No regularization}',
    r'\textbf{c) Lipschitz constraints}',
    r'\textbf{d) GSD (Ours)}',
]
coltitle_bboxparams = None
coltitle_position = 0.03
coltitle_fontsize = 32
coltitle_fontweight='normal' # doesn't work

hf = h5py.File('imitation_data/STRAT_h5/LongMazeCustom_v1.h5', 'r')
expert_states_all = hf.get('expert_states')[:]
expert_ids_all = hf.get('expert_ids')[:]
trajs = []
for tid in np.unique(expert_ids_all):
    trajs.append(expert_states_all[expert_ids_all == tid, :2])

# fig, axes = plt.subplots(2, 4, figsize=(5*4, 5*2))

fig = plt.figure(figsize=(5*4, 5*1.4))
nrows, ncols = 2, 4
gs = gridspec.GridSpec(nrows, ncols, width_ratios=[1, 1, 1, 1], height_ratios=[1, 1])
axes = [[0 for i in range(ncols)] for j in range(nrows)]
for i in range(nrows):
    for j in range(ncols):
        axes[i][j] = fig.add_subplot(gs[i, j])

gtspace = itertools.product(*[
    np.linspace(-mazehalfwidth, mazehalfwidth, 100),
    np.linspace(-mazehalfheight, mazehalfheight, 100),
])
gtspace = np.array([list(pt) for pt in gtspace])
colors_gtspace = get_code_colors(gtspace)

axes[0][0].imshow(trans_arr2grid(colors_gtspace), aspect='auto')
axes[0][0].set_xticks(np.linspace(0, 100, 7), np.linspace(-mazehalfwidth, mazehalfwidth, 7).astype(int))
axes[0][0].set_yticks(np.linspace(0, 100, 7), np.linspace(mazehalfwidth, -mazehalfwidth, 7).astype(int))
axes[0][0].set_xlabel('Z dim 0')
axes[0][0].set_ylabel('Z dim 1')
axes[0][0].set_title('Indicative Colors', fontsize=plottitle_fontsize, bbox=plottitle_bboxparams, y=plottitle_position)

axes[1][0].grid()
axes[1][0].set_xlim(-mazehalfwidth, mazehalfwidth)
axes[1][0].set_ylim(-mazehalfheight, mazehalfheight)
axes[1][0].set_xticks(np.linspace(-mazehalfwidth, mazehalfwidth, 7).astype(int), np.linspace(-mazehalfwidth, mazehalfwidth, 7).astype(int))
axes[1][0].set_yticks(np.linspace(-mazehalfheight, mazehalfheight, 5).astype(int), np.linspace(-mazehalfheight, mazehalfheight, 5).astype(int))
axes[1][0].set_title('Demonstrations', fontsize=plottitle_fontsize, bbox=plottitle_bboxparams, y=plottitle_position)
axes[1][0].set_xlabel('State dim 0')
axes[1][0].set_ylabel('State dim 1')
for traj in trajs:
    axes[1][0].plot(traj[:, 0], traj[:, 1], 'o-', color='k', markersize=3)

fig.text(
    coltitle_offset + coltitle_multiplier*0, coltitle_position,
    coltitle_texts[0],
    va="center", ha="center",
    bbox=coltitle_bboxparams,
    fontsize=coltitle_fontsize,
    fontweight=coltitle_fontweight,
)

mazemodelspaths = [
    ['nr',
    'results_IL_spocks/LongMazeCustom/INFOGSDR_PPO/8_LongMazeCustom_v1_type1-INFOGSDR_PPO-100-100-relu_cr5_no0_es=n_sr0001_rc0.90_reg00_ds0.000_s1/09.28_22.05.13/models/ckpt_policy_T2500000.pt',
    'results_IL_spocks/LongMazeCustom/INFOGSDR_PPO/11_LongMazeCustom_v1_type1-INFOGSDR_PPO-100-100-relu_cr5_no0_es=n_sr0001_rc0.60_reg00_ds0.000_s1/09.28_22.37.48/models/ckpt_policy_T2500000.pt',
    ],
    ['sn',
    'results_IL_spocks/LongMazeCustom/INFOGSDR_PPO/9_LongMazeCustom_v1_type1-INFOGSDR_PPO-100-100-relu_cr5_no0_es=n_sr0001_rc0.90_reg10_ds2.000_s1/09.28_22.05.16/models/ckpt_policy_T2500000.pt',
    'results_IL_spocks/LongMazeCustom/INFOGSDR_PPO/12_LongMazeCustom_v1_type1-INFOGSDR_PPO-100-100-relu_cr5_no0_es=n_sr0001_rc0.60_reg10_ds2.000_s1/09.28_22.37.57/models/ckpt_policy_T2500000.pt',
    ],
    # ['gsd',
    # 'results_IL_spocks/LongMazeCustom/INFOGSDR_PPO/15_LongMazeCustom_v1_type1-INFOGSDR_PPO-100-100-relu_cr5_no0_es=n_sr0001_rc0.90_reg01_ds2.000_s1/09.28_23.17.01/models/ckpt_policy_T2500000.pt',
    # 'results_IL_spocks/LongMazeCustom/INFOGSDR_PPO/17_LongMazeCustom_v1_type1-INFOGSDR_PPO-100-100-relu_cr5_no0_es=n_sr0001_rc0.60_reg01_ds2.000_s1/09.29_00.32.41/models/ckpt_policy_T2500000.pt',
    # ],
    ['gsdv2',
    'results_IL_spocks/run_30631_00022_22_crew_regcf=0.1000,dl_scale=0.5000,dr_cc=0.9000,seed=2_2024-08-10_18-09-18/results_IL/LongMazeCustom/INFOGSDR_PPO/0_LongMazeCustom_v1_type1-INFOGSDR_PPO-100-100-relu_cr5_no0_es=n_sr0011_rc0.90_reg01_ds0.500_zt=n_g1_s2/08.10_18.09.26/models/ckpt_policy_T2500000.pt',
    'results_IL_spocks/run_30631_00030_30_crew_regcf=0.1000,dl_scale=0.5000,dr_cc=0.6000,seed=2_2024-08-10_18-09-18/results_IL/LongMazeCustom/INFOGSDR_PPO/0_LongMazeCustom_v1_type1-INFOGSDR_PPO-100-100-relu_cr5_no0_es=n_sr0011_rc0.60_reg01_ds0.500_zt=n_g1_s2/08.10_18.09.26/models/ckpt_policy_T2500000.pt',
    ],
]

for mi, (mkey, _, mdl2) in enumerate(mazemodelspaths):
    mi += 1

    fig.text(
        coltitle_offset + coltitle_multiplier*mi, coltitle_position,
        coltitle_texts[mi],
        va="center", ha="center",
        bbox=coltitle_bboxparams,
        fontsize=coltitle_fontsize,
        fontweight=coltitle_fontweight,
    )

    codes, trajs, gtspace = get_codes_trajs_gtspace(mdl2)
    if mi == 1:
        axes[0][mi].set_ylabel('State dim 1')
        axes[1][mi].set_ylabel('State dim 1')
    
    axes[1][mi].set_xlabel('State dim 0')
    
    axes[0][mi].set_title('Assigned z', fontsize=plottitle_fontsize, bbox=plottitle_bboxparams, y=plottitle_position)
    axes[1][mi].set_title('Behaviors', fontsize=plottitle_fontsize, bbox=plottitle_bboxparams, y=plottitle_position)

    axes[0][mi].grid()
    axes[0][mi].imshow(trans_arr2grid(get_code_colors(gtspace)), aspect='auto')
    axes[0][mi].set_xticks(np.linspace(0, 100, 7), np.linspace(-mazehalfwidth, mazehalfwidth, 7).astype(int))
    axes[0][mi].set_yticks(np.linspace(0, 100, 5), np.linspace(mazehalfheight, -mazehalfheight, 5).astype(int))

    # axes[0][mi].scatter(codes[:, 0], codes[:, 1], c=colors)

    axes[1][mi].grid()
    axes[1][mi].set_xlim(-mazehalfwidth, mazehalfwidth)
    axes[1][mi].set_ylim(-mazehalfheight, mazehalfheight)
    axes[1][mi].set_xticks(np.linspace(-mazehalfwidth, mazehalfwidth, 7).astype(int), np.linspace(-mazehalfwidth, mazehalfwidth, 7).astype(int))
    axes[1][mi].set_yticks(np.linspace(-mazehalfheight, mazehalfheight, 5).astype(int), np.linspace(-mazehalfheight, mazehalfheight, 5).astype(int))
    for code, traj in zip(codes, trajs):
        tcolor = get_code_colors([code])[0]
        axes[1][mi].plot(traj[0], traj[1], 'o-', color=tcolor, markersize=2, alpha=0.4)

    # l, b, w, h = axes[0][mi].get_position(True).bounds
    # axes[0][mi].set_position([l, b, w+0.1, h], which='original')
    # l, b, w, h = axes[1][mi].get_position(True).bounds
    # axes[1][mi].set_position([l, b, w+0.1, h], which='original')

plt.tight_layout(h_pad=0.0, w_pad=0.0, rect=(-0.02,0.01,1.02,1.055))

fname = 'results_IL/z_maze_combined.pdf'
# fname = 'results_IL/z_maze_combined.png'
fig.savefig(fname)
print('Saved', fname)
