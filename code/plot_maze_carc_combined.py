
from run_model import run_rollouts, init_info, args_parser
from run_model import init as vild_init
from core.agent import get_code_colors, trans_arr2grid, get_obs_from_xy

from my_utils import *
from tqdm import tqdm
from matplotlib import pyplot as plt
import h5py
import matplotlib.gridspec as gridspec
from my_utils import maze_utils

def get_codes_trajs_gtspace(mdlpath):
    args = args_parser(set_defaults=False, args_list=['--env_id', '-6'])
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
        ep_return_list, rollout_list = run_rollouts(args, env, policy_updater, latent_code_onehot_test, n_test_episodes, RENDER_FRAMES=False, LOGPEREP=False, EXPLORE=False)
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

    gtspace = itertools.product(*[np.linspace(llimit, rlimit, 100).tolist() for _ in range(2)])
    gtspace = np.array([list(pt) for pt in gtspace])
    code_gtspace, _ = code_fn(gtspace, blowup=True, return_prob=True)

    trajlist = []
    for code, rollout_list in zip(codes, rollout_list_all):
        rlt = rollout_list[0]
        xs = rlt['observations'][:, 0] + np.random.randn()*0.03
        ys = rlt['observations'][:, 1] + np.random.randn()*0.03
        trajlist.append((xs, ys))
    return codes, trajlist, code_gtspace

llimit = -1.0
rlimit = 2.0
plt.rc('font', size=32)
plt.rcParams['text.usetex'] = True

# coltitle_offsetx = 0.29
# coltitle_mulpx = 0.49
# coltitle_offsety = 0.03
# coltitle_mulpy = 0.48
coltitle_offsetx = 0.10
coltitle_mulpx = 0.26
coltitle_offsety = 0.1
coltitle_mulpy = 0.0
coltitle_texts = [
    r'\textbf{a) Example $f$ fn.}',
    r'\textbf{b) No\\ regularization}',
    r'\textbf{c) Lipschitz\\ constraints}',
    r'\textbf{d) $f$-relevant\\ diversity (Ours)}',
]
coltitle_bboxparams = None
coltitle_fontsize = 36
coltitle_fontweight='normal' # doesn't work

# IDXS = [[0, 0], [0, 1], [1, 0], [1, 1]]
IDXS = [[0, 0], [0, 1], [0, 2], [0, 3]]

# fig, axes = plt.subplots(2, 4, figsize=(5*4, 5*2))

# fig = plt.figure(figsize=(5*2, 5*2))
# nrows, ncols = 2, 2
fig = plt.figure(figsize=(5*3.75, 5*1))
nrows, ncols = 1, 4
gs = gridspec.GridSpec(nrows, ncols)
axes = [[0 for i in range(ncols)] for j in range(nrows)]
for i in range(nrows):
    for j in range(ncols):
        axes[i][j] = fig.add_subplot(gs[i, j])

# axes[0][0].set_ylabel('State dim 1')
# axes[1][0].set_ylabel('State dim 1')
# axes[1][0].set_xlabel('State dim 2')
# axes[1][1].set_xlabel('State dim 2')

x = np.linspace(llimit, rlimit, 100)
y = np.linspace(llimit, rlimit, 100)
X, Y = np.meshgrid(x, y)
cartesian_product = np.array([X.ravel(), Y.ravel()]).T
Z = maze_utils.heat_fn_arc(torch.Tensor(cartesian_product)).cpu().data.numpy()
Z = Z.reshape((100, 100))
# whites = [0, 16, 33, 50, 66, 83, 99]
# Z[whites, :] = 1

hax = axes[IDXS[0][0]][IDXS[0][1]]
im = hax.imshow(Z, cmap='plasma', origin='lower', extent=(x.min(), x.max(), y.min(), y.max()))
hax.set_xticks(np.linspace(rlimit, llimit, 4).astype(int), np.linspace(rlimit, llimit, 4).astype(int))
hax.set_yticks(np.linspace(rlimit, llimit, 4).astype(int), np.linspace(rlimit, llimit, 4).astype(int))
cbar = plt.colorbar(im, ax=hax, orientation='horizontal', location='top', fraction=0.04)
cbar.set_ticks([0, 0.5, 1.0])

fig.text(
    coltitle_offsetx, coltitle_offsety + coltitle_mulpy,
    coltitle_texts[0],
    va="center", ha="center",
    bbox=coltitle_bboxparams,
    fontsize=coltitle_fontsize,
    fontweight=coltitle_fontweight,
)

mazemodelspaths = [
    ['nr',
    'results_IL_spocks/run_f153b_00006_6_dr_cc=-0.2000,seed=2_2024-09-24_17-14-10/results_IL/MazeCustom/INFOGSDR_PPO/0_MazeCustom_v0_type1-INFOGSDR_PPO-100-100-relu_cr0_no0_es=n_sr0001_rc-0.20_reg00_ds0.500_s2/09.24_17.14.15/models/ckpt_policy_T2500000.pt',
    ],
    ['sn',
    'results_IL_spocks/run_627c6_00025_25_dl_scale=2.0000,dr_cc=-0.2000,seed=2_2024-09-24_18-50-28/results_IL/MazeCustom/INFOGSDR_PPO/0_MazeCustom_v0_type1-INFOGSDR_PPO-100-100-relu_cr0_no0_es=n_sr0001_rc-0.20_reg10_ds2.000_s2/09.24_19.25.38/models/ckpt_policy_T2500000.pt',
    ],
    ['gsdv2',
    'results_IL_spocks/run_29736_00005_5_dl_scale=2.0000,dr_cc=-0.2000,seed=2_2024-09-25_11-02-20/results_IL/MazeCustom/INFOGSDR_PPO/0_MazeCustom_v0_type1-INFOGSDR_PPO-100-100-relu_cr0_no0_es=n_sr0001_rc-0.20_reg01_ds2.000_s2/09.25_11.02.25/models/ckpt_policy_T2500000.pt',
    ],
]

for mi, (mkey, mdl2) in enumerate(mazemodelspaths):
    mi += 1
    ir, ic = IDXS[mi]

    fig.text(
        coltitle_offsetx + coltitle_mulpx*ic, coltitle_offsety + coltitle_mulpy*(1-ir),
        coltitle_texts[mi],
        va="center", ha="center",
        bbox=coltitle_bboxparams,
        fontsize=coltitle_fontsize,
        fontweight=coltitle_fontweight,
    )

    codes, trajs, gtspace = get_codes_trajs_gtspace(mdl2)

    axes[ir][ic].grid()
    axes[ir][ic].set_xlim(llimit, rlimit)
    axes[ir][ic].set_ylim(llimit, rlimit)
    axes[ir][ic].set_xticks(np.linspace(llimit, rlimit, 4).astype(int), np.linspace(llimit, rlimit, 4).astype(int))
    axes[ir][ic].set_yticks(np.linspace(llimit, rlimit, 4).astype(int), np.linspace(llimit, rlimit, 4).astype(int))
    for code, traj in zip(codes, trajs):
        # tcolor = get_code_colors([code])[0]
        tcolor = 'black'
        axes[ir][ic].plot(traj[0], traj[1], 'o-', color=tcolor, markersize=2, alpha=0.2)

# plt.tight_layout(h_pad=1.2, w_pad=0.2, rect=(-0.05, 0.01,1.05,1.05))
# plt.tight_layout(h_pad=1.2, w_pad=0.2, rect=(-0.05, 0.01,1.02,1.09))
plt.tight_layout(h_pad=1.2, w_pad=0.2, rect=(-0.05, 0.1,1.02,1.09))

fname = 'results_IL/z_mazecarc_combined.pdf'
# fname = 'results_IL/z_mazecarc_combined.png'
fig.savefig(fname)
print('Saved', fname)
