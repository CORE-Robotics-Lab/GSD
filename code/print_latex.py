
from matplotlib import pyplot as plt
from matplotlib.scale import FuncScale
import numpy as np
import os
import sys
from collections import OrderedDict
from pprint import pprint
import argparse
from os import path as osp
np.set_printoptions(precision=3, suppress=True)

parser = argparse.ArgumentParser()
# parser.add_argument('evaltype', type=str, help='type of aggregate over factor values', choices=['average', 'worst'])
parser.add_argument('c_data', type=int, help='split of factor values')
parser.add_argument('fnames', type=str, help='list of log files', nargs='+')


def data_mean(arr):
    arr = np.array(arr)
    sidxs = np.argsort(arr)
    # sidxs = sidxs[1:-1]
    return np.mean(arr[sidxs])

def data_std(arr):
    arr = np.array(arr)
    sidxs = np.argsort(arr)
    # sidxs = sidxs[1:-1]
    return np.std(arr[sidxs])

# MASTER_COLORS = ['royalblue', 'darkblue', 'magenta', 'red', 'black', 'gold', 'darkorange', 'purple', 'green', 'brown']
# MASTER_COLORS = ['royalblue', 'purple', 'red', 'magenta', 'green', 'purple', 'black']
MASTER_COLORS = ['black', 'purple', 'royalblue', 'green', 'red']
MASTER_COLORS = ['magenta', 'darkblue', 'magenta', 'black', 'green', 'yellow', 'red']
MASTER_COLORS = ['dodgerblue', 'magenta', 'darkblue', 'magenta', 'black', 'green', 'yellow', 'red']
def get_master_key(fname, methodkey):
    mks = ['IGC', 'IGCM', 'IGCM+SN', 'IGCM+L2', 'GSD (Ours)']
    mks = ['IG', 'IG+SN', 'IG+C', 'IG+CD', 'IG+CD+SN', 'IG+CD+LW', 'GSD (Ours)']
    mks = ['IG+CO', 'IG', 'IG+SN', 'IG+C', 'IG+CD', 'IG+CD+SN', 'IG+CD+LW', 'GSD (Ours)']
    mks = ['IG+Con', 'IG', 'IG+Lipz', 'IG+C', 'IG+ConDist', 'IG+ConDist+Lipz', 'IG+CD+LW', 'GSD (Ours)']

    ss = ''
    for mi, mk in enumerate(mks):
        if f'PPO-{mi}' in methodkey or f'PPOBC-{mi}' in methodkey or f'TRPO-{mi}' in methodkey:
            ss += mk

    if fname is not None:
        fs = fname.split('/')[-1].split('.')[0]
        ss = fs[:4] + fs[-2:] + " " + ss

    return ss

def process(arguments):
    args = parser.parse_args(arguments)
    C_DATA = args.c_data
    FNAMES = args.fnames
    EVALKEY = 'test'
    # evaltype = args.evaltype

    ALL_GT_VALS = [1, 2, 3, 4, 5]
    if C_DATA == 0:
        TRAIN_GT_VALS, TEST_GT_VALS = ALL_GT_VALS, ALL_GT_VALS
    elif C_DATA == 1:
        TRAIN_GT_VALS, TEST_GT_VALS = [1, 3, 5], [2, 4]
    elif C_DATA == 2:
        TRAIN_GT_VALS, TEST_GT_VALS = [2, 4], [1, 3, 5]
    elif C_DATA == 3:
        TRAIN_GT_VALS, TEST_GT_VALS = [2, 3, 4], [1, 5]
    elif C_DATA in [4, 5]:
        outer = np.array([0, 1, 2, 3, 4, 5, 9, 10, 11, 12, 13, 14]) + 1
        inner = np.array([6, 7, 8]) + 1
        if C_DATA == 4:
            TRAIN_GT_VALS, TEST_GT_VALS = outer, inner
        if C_DATA == 5:
            TRAIN_GT_VALS, TEST_GT_VALS = inner, outer
    elif C_DATA in [6, 7, 8, 9]:
        outer = np.array([0, 1, 2, 3, 4, 5, 9, 10, 14, 15, 19, 20, 21, 22, 23, 24]) + 1
        inner = np.array([6, 7, 8, 11, 12, 13, 16, 17, 18]) + 1
        plusouter = np.array([0, 1, 3, 4, 5, 6, 8, 9, 15, 16, 18, 19, 20, 21, 23, 24]) + 1
        plusinner = np.array([2, 7, 10, 11, 12, 13, 14, 17, 22]) + 1
        if C_DATA == 6:
            TRAIN_GT_VALS, TEST_GT_VALS = outer, inner
        if C_DATA == 7:
            TRAIN_GT_VALS, TEST_GT_VALS = inner, outer
        if C_DATA == 8:
            TRAIN_GT_VALS, TEST_GT_VALS = plusouter, plusinner
        if C_DATA == 9:
            TRAIN_GT_VALS, TEST_GT_VALS = plusinner, plusouter
    else:
        raise NotImplementedError

    NTRAINSEEDS = 5
    # temporary
    if 'crunc/cgrunc5' in FNAMES[0]:
        NTRAINSEEDS = 3
    modeltables = OrderedDict()
    for fname in FNAMES:
        IMODEL = 0
        modeldata = OrderedDict()
        modeltables[fname] = modeldata

        key = None
        result = None

        with open(fname, 'r') as f:
            for line in f:
                if 'Policy model' in line:
                    if key is not None:
                        modeldata[key].append(result)
                        if len(modeldata[key]) >= NTRAINSEEDS:
                            IMODEL += 1
                    ckptstr = line.split(' ')[-1]
                    algo = ckptstr.split('/')[-5]
                    ckptstr = ckptstr.split('/')[-4]
                    dsettokidx = [i for i, x in enumerate(ckptstr.split('_')) if x.startswith('type')][0]
                    dsettok = ckptstr.split('_')[dsettokidx]
                    dsettok = dsettok.split('-')[0]
                    traindset = int(dsettok[4:])
                    ckptseed = int(ckptstr.split('_')[-1][1:])

                    key = f'{algo}-{IMODEL} & {str(traindset)}'
                    if key not in modeldata:
                        modeldata[key] = []

                    result = OrderedDict()
                    result['seed'] = int(ckptseed)

                if line.startswith('RT'):
                    tok, r_mean, r_std, r_max, r_min = line.split(' ')[:5]
                    result[f'{tok}_mean'] = float(r_mean)
                    result[f'{tok}_max'] = float(r_max)
                if line.startswith('LR'):
                    tok, r_mean, r_std, r_max, r_min = line.split(' ')[:5]
                    result[f'{tok}_mean'] = float(r_mean)
                    result[f'{tok}_max'] = float(r_max)
                if line.startswith('VL'):
                    tok, val = line.split(' ')[:2]
                    result[tok] = float(val)
                if line.startswith('SR'):
                    tok, val = line.split(' ')[:2]
                    result[tok] = float(val)
                if line.startswith('DV'):
                    tok, val = line.split(' ')[:2]
                    result[tok] = float(val)
                # if line.startswith('AL'):
                #     tok, val = line.split(' ')[:2]
                #     result[tok] = float(val)
                # if line.startswith('KL'):
                #     tok, val = line.split(' ')[:2]
                #     result[tok] = float(val)

            modeldata[key].append(result)

    BUDGETS = []
    if args.c_data != 0:
        # BUDGETS = [10, 40]
        BUDGETS = range(10, 51, 10)
        for fname, modeltable in modeltables.items():
            # print recovery modeltable
            for methodkey, results in modeltable.items():
                for ires in range(len(results)):
                    for budget in BUDGETS:
                        tempvals = [modeltables[fname][methodkey][ires][f'VL{budget}-{vid}'] for vid in TRAIN_GT_VALS]
                        modeltables[fname][methodkey][ires][f'VL{budget}-train'] = np.mean(tempvals)
                        modeltables[fname][methodkey][ires][f'VL{budget}-train_worst'] = np.max(tempvals)
                        tempvals = [modeltables[fname][methodkey][ires][f'VL{budget}-{vid}'] for vid in TEST_GT_VALS]
                        modeltables[fname][methodkey][ires][f'VL{budget}-test'] = np.mean(tempvals)
                        modeltables[fname][methodkey][ires][f'VL{budget}-test_worst'] = np.max(tempvals)

                        tempvals = [modeltables[fname][methodkey][ires][f'RT-VL{budget}-{vid}_mean'] for vid in TRAIN_GT_VALS]
                        modeltables[fname][methodkey][ires][f'RT-VL{budget}-train_mean'] = np.mean(tempvals)
                        modeltables[fname][methodkey][ires][f'RT-VL{budget}-train_mean_worst'] = np.min(tempvals)
                        tempvals = [modeltables[fname][methodkey][ires][f'RT-VL{budget}-{vid}_mean'] for vid in TEST_GT_VALS]
                        modeltables[fname][methodkey][ires][f'RT-VL{budget}-test_mean'] = np.mean(tempvals)
                        modeltables[fname][methodkey][ires][f'RT-VL{budget}-test_mean_worst'] = np.min(tempvals)
                        tempvals = [modeltables[fname][methodkey][ires][f'RT-VL{budget}-{vid}_mean'] for vid in ALL_GT_VALS]
                        modeltables[fname][methodkey][ires][f'RT-VL{budget}-all_mean'] = np.mean(tempvals)
                        modeltables[fname][methodkey][ires][f'RT-VL{budget}-all_mean_worst'] = np.min(tempvals)

    # assert that all models are covered by master key
    for fname, modeltable in modeltables.items():
        masterkeys = []
        for methodkey in modeltable.keys():
            newmasterkey = get_master_key(fname, methodkey)
            assert newmasterkey not in masterkeys, f"{newmasterkey}, {masterkeys}"
            masterkeys.append(newmasterkey)

    # BASELINES_LIST = ['IG+CO', 'IG', 'IG+SN', 'IG+CD', 'IG+CD+SN', 'GSD (Ours)']
    BASELINES_LIST = ['IG+Con', 'IG', 'IG+Lipz', 'IG+ConDist', 'IG+ConDist+Lipz', 'GSD (Ours)']

    plottable = OrderedDict()
    measurekeys = []
    measurekeys.append('RT_mean')
    measurekeys.append('LR_mean')
    if 'runt' in FNAMES[0]:
        measurekeys.append('DV50')
        measurekeys.append('SR')
    # measurekeys.append('VL-std-all')
    for budget in BUDGETS:
        measurekeys.append(f'VL{budget}-all')
        measurekeys.append(f'RT-VL{budget}-all_mean')
        measurekeys.append(f'RT-VL{budget}-all_mean_worst')
        for ivel in [1, 2, 3, 4, 5]:
            measurekeys.append(f'VL{budget}-{ivel}')
            measurekeys.append(f'RT-VL{budget}-{ivel}_mean')
        measurekeys.append(f'VL{budget}-train')
        measurekeys.append(f'VL{budget}-train_worst')
        measurekeys.append(f'RT-VL{budget}-train_mean')
        measurekeys.append(f'RT-VL{budget}-train_mean_worst')
        measurekeys.append(f'VL{budget}-test')
        measurekeys.append(f'VL{budget}-test_worst')
        measurekeys.append(f'RT-VL{budget}-test_mean')
        measurekeys.append(f'RT-VL{budget}-test_mean_worst')
    for mk in measurekeys:
        assert mk not in plottable
        plottable[mk] = OrderedDict()

    for fname, modeltable in modeltables.items():
        # print recovery modeltable
        for methodkey, results in modeltable.items():
            masterkey = get_master_key(fname, methodkey)
            for mk in measurekeys:
                plottable[mk][masterkey] = [dt[mk] for dt in results]

    if 'runt' in FNAMES[0]:
        print('Curves plotting diversity vs success rate for table tennis')
        # gridsize=(1, 2)
        gridsize=(1, 1)
        plt.rc('font', size=15)
        fig, axes = plt.subplots(*gridsize, figsize=(5*gridsize[1], 4.5*gridsize[0]))
        for ifile, fname in enumerate(FNAMES):
            # for ikey, evaltype in enumerate(['average', 'worst']):
            for ikey, evaltype in enumerate(['average']):
                # pltax = axes[ifile][ikey]
                # pltax = axes[ikey]
                pltax = axes
                # pltax.set_yscale('log', subs=None)
                # pltax.grid()
                # pltax.yaxis.set_minor_locator(plt.NullLocator())

                # only display for first
                # if ifile == 0:
                # if ifile == len(FNAMES)-1:
                #     pltax.set_xlabel("Episode Returns")

                if 'runt' in fname:
                    # if ikey == 0: pltax.set_ylabel(r"$\bf{" + "FetchPickPlace" + "}$" + "\nMAE in Obj Y-coor (m)")
                    pltax.set_xlabel("Entropy in Max. Ball Heights\n(Particle estimate, log scale)", labelpad=0)
                    pltax.set_ylabel("Success Rate\nBall Strikes")
                    pltax.set_ylim(0, 1.02)

                    oscaler = 3
                    offset = -7
                    basefor = lambda x: -np.exp(-x/oscaler)
                    baseinv = lambda x: -np.log(-x)*oscaler
                    forward = lambda x: offset*(basefor(x)-basefor(0))/(basefor(offset)-basefor(0))
                    inverse = lambda x: baseinv(x*(basefor(offset)-basefor(0))/offset+basefor(0))
                    pltax.set_xscale(FuncScale(1, [forward, inverse]))

                    pltax.set_xlim(-7, 0)
                    # xticklocs = np.linspace(-7, 0, 8, endpoint=True)
                    xticklocs = inverse(np.linspace(-7, 0, 8, endpoint=True))
                    xtickstrs = [f'{x:4.1f}' for x in xticklocs]
                    pltax.set_xticks(xticklocs, xtickstrs)

                interestedkeys = []
                interestedkeys.append('DV50')
                interestedkeys.append('SR')

                print(plottable[interestedkeys[0]].keys())
                for midx, mdlk in enumerate(plottable[interestedkeys[0]].keys()):
                    methodfname, methodlabel = mdlk.split(' ')[0], ' '.join(mdlk.split(' ')[1:])
                    if methodfname[:-2] not in fname:
                        continue
                    if methodlabel not in BASELINES_LIST:
                        continue
                    # average across all GT factors
                    means = np.array([np.mean(plottable[mk][mdlk]) for mk in interestedkeys])
                    stds = np.array([np.std(plottable[mk][mdlk]) for mk in interestedkeys])*1
                    serr = stds/np.sqrt(5)

                    pltax.errorbar(means[0], means[1], xerr=serr[0], yerr=serr[1], fmt='o', color=MASTER_COLORS[midx], capsize=5, label=methodlabel)
                    pltax.axhline(y=means[1], color=MASTER_COLORS[midx], linestyle='--', linewidth=1, alpha=0.4)
                    pltax.axvline(x=means[0], color=MASTER_COLORS[midx], linestyle='--', linewidth=1, alpha=0.4)

        handles, labels = pltax.get_legend_handles_labels()
        handles, labels = handles[1:3] + [handles[0]] + handles[3:], labels[1:3] + [labels[0]] + labels[3:]
        # legs = fig.legend(handles, labels, loc=(0.21, 0.0), ncol=3, fancybox=True, fontsize=10, markerscale=2)
        # legs = fig.legend(handles, labels, loc=(0.21, -0.01), ncol=5, fancybox=True, fontsize=10, markerscale=2)
        # legs = fig.legend(handles, labels, loc=(0.0, 0.0), ncol=6, fancybox=True, fontsize=10, markerscale=2, columnspacing=0.2, handletextpad=0.0)
        legs = fig.legend(handles, labels, loc=(0.0, -0.0), ncol=3, fancybox=True, fontsize=10, markerscale=2, columnspacing=5, handletextpad=0.0)
        legs.get_frame().set_linewidth(0.0)
        for legobj in legs.legendHandles: legobj.set_linewidth(5)
        # fig.tight_layout(pad=0.3)
        fig.tight_layout(rect=[-0.04, 0.05, 1.04, 1.04])
        if len(FNAMES) == 1:
            odirname = osp.dirname(FNAMES[0])
            prefix = osp.basename(FNAMES[0])
            prefix = prefix[prefix.index('run'):prefix.index('run')+len('run')+2] + '_'
        else:
            odirname = '.'
            prefix = ''
        # epname = osp.join(odirname, f'{prefix}errorvsreward_both_{EVALKEY}_d{C_DATA}.png')
        epname = osp.join(odirname, f'{prefix}errorvsreward_both_{EVALKEY}_d{C_DATA}.pdf')
        print('Saving', epname)
        fig.savefig(epname)

        sys.exit()

    # latex tables
    from tabulate import tabulate, SEPARATING_LINE
    # interestedkeys = ['RT_mean', 'RT-VL10-all_mean', 'RT-VL40-all_mean']
    # interestedkeys = ['VL10-all', 'VL10-train', 'VL10-test', 'VL40-all', 'VL40-train', 'VL40-test']
    # interestedkeys = ['VL10-all', 'VL10-test', 'VL10-test_worst', 'VL50-all', 'VL50-test', 'VL50-test', 'VL50-test_worst']
    # interestedkeys = ['RT_mean', 'VL10-test', 'VL20-test', 'VL30-test', 'VL40-test', 'VL50-test', 'VL10-test_worst', 'VL20-test_worst', 'VL30-test_worst', 'VL40-test_worst', 'VL50-test_worst']
    # interestedkeys = ['VL10-test', 'VL20-test', 'VL30-test', 'VL40-test', 'VL50-test']
    interestedkeys = ['VL10-test_worst', 'VL20-test_worst', 'VL30-test_worst', 'VL40-test_worst', 'VL50-test_worst']
    # interestedkeys = ['RT-VL10-all', 'RT-VL10-train', 'RT-VL10-test', 'RT-VL40-all', 'RT-VL40-train', 'RT-VL40-test']
    # interestedkeys = ['VL10-all', 'RT-VL10-all_mean', 'VL40-all', 'RT-VL40-all_mean']
    # interestedkeys = ['RT_mean', 'VL-std-all']
    # interestedkeys = ['VL10-all', 'VL10-train', 'VL10-test', 'VL40-all', 'VL40-train', 'VL40-test']
    # interestedkeys = ['VL-std-all', 'VL10-test', 'VL40-test']
    printabledata = []
    catkey = None
    for mdlk in plottable[interestedkeys[0]].keys():
        newcatkey = mdlk.split(' ')[0]
        if catkey is not None and catkey != newcatkey:
            printabledata.append(SEPARATING_LINE)
        catkey = newcatkey

        if mdlk[7:] not in BASELINES_LIST: continue

        if 'runc' in fname:
            RLOWER, RUPPER = 750, 1050
        if 'runf' in fname:
            RLOWER, RUPPER = 0, 15
        if 'rund' in fname:
            RLOWER, RUPPER = 100, 175

        printabledatalist = []
        printabledatalist.append(mdlk)
        for mk in interestedkeys:
            vals = np.array(plottable[mk][mdlk])
            if 'runf' in fname and 'RT' in mk:
                vals = 20 + vals
            if 'RT' in mk:
                vals = vals / RUPPER
            # vstr = f'{np.mean(vals):3.4f} $\pm$ {np.std(vals)/5:3.4f}'
            vstr = f'{np.mean(vals):2.3f} $\pm$ {np.std(vals)/5:2.3f}'
            # vstr = f'{np.mean(vals):3.4f}'
            printabledatalist.append(vstr)
        printabledata.append(printabledatalist)
    # print(tabulate(printabledata, ['Model'] + interestedkeys, tablefmt="github"))
    print(tabulate(printabledata, ['Model'] + interestedkeys, tablefmt="latex_raw"))

    # significance analysis
    from scipy import stats
    # import pingouin
    # interestedkeys = ['VL10-train', 'VL50-train']
    # interestedkeys = ['VL10-test', 'VL50-test']
    interestedkeys = ['VL50-test']
    # modelfilterkeys = ['cgrunc', 'cgrunf', 'cgrund']
    modelfilterkeys = ['']
    for ik in interestedkeys:
        print('---')
        imprs = []
        for modelfilterkey in modelfilterkeys:
            mkeys = [kk for kk in plottable[ik].keys() if kk.startswith(modelfilterkey)]
            mlists = np.array([plottable[ik][mk] for mk in mkeys])
            means = np.mean(mlists, axis=1)

            # all idxs
            midxs = np.arange(len(mkeys))
            # remove the last reference one
            midxs = midxs[:-1]
            # keep only those in baseline keys list
            mlbls = [' '.join(mk.split(' ')[1:]) for mk in mkeys]
            midxs = [x for x in midxs if mlbls[x] in BASELINES_LIST]

            refkeyidx = -1

            # for othkeyidx in range(len(mkeys)):
            #     # _, pval = stats.ttest_ind(mlists[refkeyidx], mlists[othkeyidx], equal_var=False)
            #     # print(ik, mkeys[othkeyidx], pval)
            #     df = pingouin.tost(mlists[refkeyidx], mlists[othkeyidx], paired=False, correction=True)
            #     print(ik, mkeys[othkeyidx], df['pval']['TOST'])

            bor = np.min(means[midxs])
            impr = 1-(means[-1]/bor)
            imprs.append(impr)
            print(ik, modelfilterkey, means[-1], bor, impr)
        print(ik, imprs, np.mean(imprs))
    print('---')

    def remap(arr):
        # return np.log(np.clip(arr, 1e-8, np.inf))
        return arr

    print('Curves plotting errors across budgets')
    gridsize=(1, 2)
    plt.rc('font', size=20)
    fig, axes = plt.subplots(*gridsize, figsize=(5*gridsize[1], 5*gridsize[0]*0.7))
    for ifile, fname in enumerate(FNAMES):
        # for ikey, EVALKEY in enumerate(['train', 'test']):
        for ikey, evaltype in enumerate(['average', 'worst']):
            # pltax = axes[ifile][ikey]
            pltax = axes[ikey]
            pltax.grid()
            pltax.yaxis.set_minor_locator(plt.NullLocator())

            # # only display for first two
            # if ifile == 0:
            #     pltax.set_title(evaltype.capitalize())
            # # only display for last two
            # if ifile == len(FNAMES)-1:
            #     pltax.set_xlabel("K")

            if 'runp' in fname:
                if ikey == 0: pltax.set_ylabel(r"$\bf{" + "Inverted Pendulum" + "}$" + "\nMAE in Slider Pos (m)")
                yticklocs = np.exp(np.linspace(np.log(0.02), np.log(0.3), 6))
                ytickstrs = np.round(yticklocs, decimals=2)
                pltax.set_yticks(yticklocs, ytickstrs if evaltype=='average' else ['' for x in ytickstrs], minor=False)
                pltax.set_ylim(0.01, 0.32) # pend
            if 'runc' in fname:
                if ikey == 0: pltax.set_ylabel(r"$\bf{" + "HalfCheetah" + "}$" + "\nMAE in Velocity\n(m/s)")
                # pltax.set_yscale('log', subs=None); pltax.minorticks_off()
                pltax.set_ylim(0.04, 1.0) # hc
                # yticklocs = np.exp(np.linspace(np.log(0.04), np.log(1.0), 5))
                yticklocs = np.linspace(0.04, 1.0, 5)
                ytickstrs = np.round(yticklocs, decimals=1)
                pltax.set_yticks(yticklocs, ytickstrs if evaltype=='average' else ['' for x in ytickstrs], minor=False)
            if 'rund' in fname:
                if ikey == 0: pltax.set_ylabel(r"$\bf{" + "DriveLaneShift" + "}$" + "\nMAE in Min Headway\n(m)")
                # pltax.set_yscale('log', subs=None); pltax.minorticks_off()
                pltax.set_ylim(0.0, 9) # drive
                # yticklocs = np.exp(np.linspace(np.log(0.0), np.log(9), 5))
                yticklocs = np.linspace(0.0, 9, 5)
                ytickstrs = np.round(yticklocs, decimals=1)
                pltax.set_yticks(yticklocs, ytickstrs if evaltype=='average' else ['' for x in ytickstrs], minor=False)
            if 'runf' in fname:
                if ikey == 0:
                    _yl = pltax.set_ylabel(r"$\bf{" + "FetchPickPlace" + "}$" + "\nMAE in Obj-Y\n(cm, log scale)")
                    _yl.set_position((0.0, 0.48))
                pltax.set_yscale('log', subs=None); pltax.minorticks_off()
                pltax.set_ylim(0.008, 0.3) # fetch
                yticklocs = np.exp(np.linspace(np.log(0.008), np.log(0.3), 5))
                # yticklocs = np.linspace(0.008, 0.3, 5)
                ytickstrs = np.round(yticklocs*100, decimals=0).astype(int)
                # ytickstrs = [str(np.round(x, decimals=1)) if x > 0.01 else 0.0 for x in yticklocs]
                pltax.set_yticks(yticklocs, ytickstrs if evaltype=='average' else ['' for x in ytickstrs], minor=False)
            if 'runr' in fname:
                if ikey == 0: pltax.set_ylabel(r"$\bf{" + "FetchRect" + "}$" + "\nMSE in Place Location (m)")
                yticklocs = np.exp(np.linspace(np.log(0.02), np.log(2.5), 10))
                ytickstrs = np.round(yticklocs, decimals=2)
                pltax.set_yticks(yticklocs, ytickstrs if evaltype=='average' else ['' for x in ytickstrs], minor=False)
                pltax.set_ylim(0.02, 2.5) # pend
            if 'runq' in fname:
                if ikey == 0: pltax.set_ylabel(r"$\bf{" + "FetchSquare" + "}$" + "\nMSE in Place Location (m)")
                yticklocs = np.exp(np.linspace(np.log(0.04), np.log(0.4), 10))
                ytickstrs = np.round(yticklocs, decimals=2)
                pltax.set_yticks(yticklocs, ytickstrs if evaltype=='average' else ['' for x in ytickstrs], minor=False)
                pltax.set_ylim(0.04, 0.4) # pend

            if evaltype == 'average':
                interestedkeys = [f'VL{bgt}-{EVALKEY}' for bgt in range(10, 51, 10)]
            elif evaltype == 'worst':
                interestedkeys = [f'VL{bgt}-{EVALKEY}_worst' for bgt in range(10, 51, 10)]
            
            if 'runf' in FNAMES[0] and True:
                plotticks = [f'{bgt}' for bgt in range(10, 51, 10)]
            else:
                plotticks = ['' for bgt in range(10, 51, 10)]

            # print(plottable[interestedkeys[0]].keys())
            for midx, mdlk in enumerate(plottable[interestedkeys[0]].keys()):
                methodfname, methodlabel = mdlk.split(' ')[0], ' '.join(mdlk.split(' ')[1:])
                if methodfname[:-2] not in fname:
                    continue
                if methodlabel not in BASELINES_LIST:
                    continue

                means = np.array([np.mean(plottable[mk][mdlk]) for mk in interestedkeys])
                stds = np.array([np.std(plottable[mk][mdlk]) for mk in interestedkeys])*1
                serr = stds/np.sqrt(5)

                pltax.plot(np.arange(means.shape[0]), remap(means), 'x-', label=methodlabel, markersize=10, markeredgewidth=3, linewidth=3, color=MASTER_COLORS[midx])
                pltax.fill_between(np.arange(means.shape[0]), remap(means-serr), remap(means+serr), alpha=0.2, color=MASTER_COLORS[midx], edgecolor='none')

            pltax.set_xticks(np.arange(means.shape[0]), plotticks)

    if 'runf' in FNAMES[0] and False:
        handles, labels = pltax.get_legend_handles_labels()
        handles, labels = handles[1:3] + [handles[0]] + handles[3:], labels[1:3] + [labels[0]] + labels[3:]
        # pltax.legend(bbox_to_anchor=(0.0, 1.05), ncol=4, fancybox=True)
        # legs = fig.legend(handles, labels, loc=(0.00, 0.0), ncol=4, fancybox=True, fontsize=22, markerscale=2)
        legs = fig.legend(handles, labels, loc=(0.15, 0.01), ncol=7, fancybox=True, fontsize=10, markerscale=2)
        legs.get_frame().set_linewidth(0.0)
        # legs = fig.legend(handles, labels, loc=(0.0, 0.0), fontsize=22, markerscale=2)
        # legs = fig.legend(handles, labels, fontsize=22, markerscale=2)
        for legobj in legs.legendHandles: legobj.set_linewidth(5)
    fig.tight_layout(pad=0.1)
    if len(FNAMES) == 1:
        odirname = osp.dirname(FNAMES[0])
        prefix = osp.basename(FNAMES[0])
        prefix = prefix[prefix.index('run'):prefix.index('run')+len('run')+2] + '_'
    else:
        odirname = '.'
        prefix = ''
    epname = osp.join(odirname, f'{prefix}error_both_{EVALKEY}_d{C_DATA}.pdf')
    fig.savefig(epname)
    print('Saved', epname)

    # print('Curves plotting rewards across budgets')
    # gridsize=(1, 2)
    gridsize=(1, 1)
    plt.rc('font', size=20)
    fig, axes = plt.subplots(*gridsize, figsize=(5*gridsize[1], 5*gridsize[0]*0.7))
    for ifile, fname in enumerate(FNAMES):
        # for ikey, EVALKEY in enumerate(['all']):
        # for ikey, evaltype in enumerate(['average', 'worst']):
        for ikey, evaltype in enumerate(['none']):
            # pltax = axes[ifile][ikey]
            # pltax = axes[ikey]
            pltax = axes
            pltax.grid()
            # pltax.yaxis.set_minor_locator(plt.NullLocator())
            pltax.locator_params(axis='y', nbins=8)

            # only display for first
            # if ifile == 0:
            # if ifile == len(FNAMES)-1:
            #     pltax.set_xlabel("K")

            if 'runp' in fname:
                if ikey == 0: pltax.set_title(r"$\bf{" + "Inverted Pendulum" + "}$" + "\nEpisode Returns")
            if 'runc' in fname:
                if ikey == 0: pltax.set_title(r"$\bf{" + "HalfCheetah" + "}$" + "\nEpisode Returns")
            if 'runf' in fname:
                if ikey == 0: pltax.set_title(r"$\bf{" + "FetchPickPlace" + "}$" + "\nEpisode Returns")
            if 'rund' in fname:
                if ikey == 0: pltax.set_title(r"$\bf{" + "DriveLaneshift" + "}$" + "\nEpisode Returns")

            # if evaltype == 'average':
            #     interestedkeys = [f'RT-VL{bgt}-{EVALKEY}_mean' for bgt in range(10, 51, 10)]
            # elif evaltype == 'worst':
            #     interestedkeys = [f'RT-VL{bgt}-{EVALKEY}_mean_worst' for bgt in range(10, 51, 10)]

            # plotticks = [f'{bgt}' for bgt in range(10, 51, 10)]

            # # print(plottable[interestedkeys[0]].keys())
            # for midx, mdlk in enumerate(plottable[interestedkeys[0]].keys()):
            #     methodfname, methodlabel = mdlk.split(' ')[0], ' '.join(mdlk.split(' ')[1:])
            #     if methodfname[:-2] not in fname:
            #         continue
            #     # average across all GT factors
            #     means = np.array([np.mean(plottable[mk][mdlk]) for mk in interestedkeys])
            #     stds = np.array([np.std(plottable[mk][mdlk]) for mk in interestedkeys])*1
            #     serr = stds/np.sqrt(5)

            #     pltax.plot(np.arange(means.shape[0]), means, 'x-', label=methodlabel, markersize=10, color=MASTER_COLORS[midx])
            #     pltax.fill_between(np.arange(means.shape[0]), means-serr, means+serr, alpha=0.2, color=MASTER_COLORS[midx])

            # pltax.set_xticks(np.arange(means.shape[0]), plotticks)

            plotticks = [f'{bgt}' for bgt in range(10, 51, 10)]
            interestedkeys = ['RT_mean']
            # print(plottable[interestedkeys[0]].keys())
            for midx, mdlk in enumerate(plottable[interestedkeys[0]].keys()):
                methodfname, methodlabel = mdlk.split(' ')[0], ' '.join(mdlk.split(' ')[1:])
                if methodfname[:-2] not in fname:
                    continue
                # average across all GT factors
                means = np.array([np.mean(plottable[mk][mdlk]) for mk in interestedkeys])
                if 'runf' in fname:
                    means = 20 + means
                stds = np.array([np.std(plottable[mk][mdlk]) for mk in interestedkeys])*1
                serr = stds/np.sqrt(5)

                pltax.bar(midx, means[0], yerr=serr[0], color=MASTER_COLORS[midx],
                    error_kw={'ecolor': 'black', 'linewidth': 5, 'capsize': 7, 'capthick': 5})
                pltax.bar(midx, means[0], yerr=serr[0], color=MASTER_COLORS[midx],
                    error_kw={'ecolor': 'white', 'linewidth': 2, 'capsize': 5, 'capthick': 2})
            pltax.set_xticks([], "")

    print('Curves plotting rewards vs errors for fixed budget')
    BUDGET = 50
    # gridsize=(1, 2)
    gridsize=(1, 1)
    plt.rc('font', size=20)
    fig, axes = plt.subplots(*gridsize, figsize=(5*gridsize[1], 5*gridsize[0]*0.7))
    for ifile, fname in enumerate(FNAMES):
        # for ikey, evaltype in enumerate(['average', 'worst']):
        for ikey, evaltype in enumerate(['average']):
            # pltax = axes[ifile][ikey]
            # pltax = axes[ikey]
            pltax = axes
            # pltax.grid()
            pltax.yaxis.set_minor_locator(plt.NullLocator())

            # only display for first
            # if ifile == 0:
            # if ifile == len(FNAMES)-1:
            #     pltax.set_xlabel("Episode Returns")

            if 'runc' in fname:
                if ikey == 0: pltax.set_ylabel(r"$\bf{" + "HalfCheetah" + "}$" + "\nMAE in Velocity\n(m/s)")
                # pltax.set_yscale('log', subs=None); pltax.minorticks_off()
                pltax.set_ylim(0.04, 1.0) # hc
                # yticklocs = np.exp(np.linspace(np.log(0.04), np.log(1.0), 5))
                yticklocs = np.linspace(0.04, 1.0, 5)
                ytickstrs = np.round(yticklocs, decimals=1)
                pltax.set_yticks(yticklocs, ytickstrs, minor=False)
                RLOWER, RUPPER = 750, 1050
            if 'rund' in fname:
                if ikey == 0: pltax.set_ylabel(r"$\bf{" + "DriveLaneShift" + "}$" + "\nMAE in Min Headway\n(m)")
                # pltax.set_yscale('log', subs=None); pltax.minorticks_off()
                pltax.set_ylim(0.0, 9) # drive
                # yticklocs = np.exp(np.linspace(np.log(0.0), np.log(9), 5))
                yticklocs = np.linspace(0.0, 9, 5)
                ytickstrs = np.round(yticklocs, decimals=1)
                pltax.set_yticks(yticklocs, ytickstrs if evaltype=='average' else ['' for x in ytickstrs], minor=False)
                RLOWER, RUPPER = 100, 175
            if 'runf' in fname:
                if ikey == 0:
                    _yl = pltax.set_ylabel(r"$\bf{" + "FetchPickPlace" + "}$" + "\nMAE in Obj-Y\n(cm, log scale)")
                    _yl.set_position((0.0, 0.48))
                pltax.set_yscale('log', subs=None); pltax.minorticks_off()
                pltax.set_ylim(0.008, 0.3) # fetch
                yticklocs = np.exp(np.linspace(np.log(0.008), np.log(0.3), 5))
                # yticklocs = np.linspace(0.008, 0.3, 5)
                ytickstrs = np.round(yticklocs*100, decimals=0).astype(int)
                # ytickstrs = [str(np.round(x, decimals=1)) if x > 0.01 else 0.0 for x in yticklocs]
                pltax.set_yticks(yticklocs, ytickstrs if evaltype=='average' else ['' for x in ytickstrs], minor=False)
                RLOWER, RUPPER = 0, 15

            sscaler = 2
            forward = lambda x: (np.exp(sscaler*x)-1)/(np.exp(sscaler)-1)
            inverse = lambda x: np.log(x*(np.exp(sscaler)-1) + 1)/sscaler
            pltax.set_xscale(FuncScale(1, [forward, inverse]))
            pltax.set_xlim(-0.1, 1.01)
            xticklocs = inverse(np.linspace(0, 1, 6, endpoint=True))
            # if 'runf' in FNAMES[0] and False:
            if 'runf' in FNAMES[0]:
                xtickstrs = [f'{x:3.1f}' for x in xticklocs]
            else:
                xtickstrs = ['' for x in xticklocs]
            pltax.set_xticks(xticklocs, xtickstrs)

            interestedkeys = []
            interestedkeys.append('RT_mean')
            if evaltype == 'average':
                interestedkeys.append(f'VL{BUDGET}-{EVALKEY}')
            elif evaltype == 'worst':
                interestedkeys.append(f'VL{BUDGET}-{EVALKEY}_worst')

            # print(plottable[interestedkeys[0]].keys())
            for midx, mdlk in enumerate(plottable[interestedkeys[0]].keys()):
                methodfname, methodlabel = mdlk.split(' ')[0], ' '.join(mdlk.split(' ')[1:])
                if methodfname[:-2] not in fname:
                    continue
                if methodlabel not in BASELINES_LIST:
                    continue

                # average across all GT factors
                means = np.array([np.mean(plottable[mk][mdlk]) for mk in interestedkeys])
                stds = np.array([np.std(plottable[mk][mdlk]) for mk in interestedkeys])*1
                serr = stds/np.sqrt(5)
                # shift rewards by 20 just for fetch
                if 'runf' in fname:
                    means[0] = 20 + means[0]

                means[0] = means[0] / RUPPER
                serr[0] = serr[0] / RUPPER

                pltax.errorbar(means[0], means[1], xerr=serr[0], yerr=serr[1], fmt='o', color=MASTER_COLORS[midx], capsize=5)
                pltax.axhline(y=means[1], color=MASTER_COLORS[midx], linestyle='--', linewidth=1, alpha=0.4)
                pltax.axvline(x=means[0], color=MASTER_COLORS[midx], linestyle='--', linewidth=1, alpha=0.4)

                # if 'GSD' in methodlabel:
                #     circle = plt.Circle((means[0], means[1]), 0.05, color=MASTER_COLORS[midx], fill=False)
                #     pltax.add_artist(circle)

                # pltax.plot(np.arange(means.shape[0]), means, 'x-', label=methodlabel, markersize=10, color=MASTER_COLORS[midx])
                # pltax.fill_between(np.arange(means.shape[0]), means-serr, means+serr, alpha=0.2, color=MASTER_COLORS[midx])

    # handles, labels = pltax.get_legend_handles_labels()
    # legs = fig.legend(handles, labels, loc=(0.21, 0.0), ncol=4, fancybox=True, fontsize=10, markerscale=2)
    # for legobj in legs.legendHandles: legobj.set_linewidth(5)
    # fig.tight_layout(rect=(0,0.04,1,1))
    fig.tight_layout(pad=0.1)
    if len(FNAMES) == 1:
        odirname = osp.dirname(FNAMES[0])
        prefix = osp.basename(FNAMES[0])
        prefix = prefix[prefix.index('run'):prefix.index('run')+len('run')+2] + '_'
    else:
        odirname = '.'
        prefix = ''
    epname = osp.join(odirname, f'{prefix}errorvsreward_both_{EVALKEY}_d{C_DATA}.pdf')
    print('Saving', epname)
    fig.savefig(epname)

if __name__ == "__main__":
    import sys
    process(sys.argv[1:])
