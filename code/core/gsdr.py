
from my_utils import *
from my_utils import maze_utils

from core.irl import IRL
from core_nn.nn_gsdr import SNDecoder
from core_nn.nn_gsdr import PairDiscriminator


class GSDR(IRL):
    def __init__(self, state_dim, action_dim, args, policy_updater=None):
        super().__init__(state_dim, action_dim, args, initialize_net=False)
        self.encode_dim = args.encode_dim
        self.encode_cont = args.encode_cont
        self.encode_sampling = args.encode_sampling
        self.policy_updater = policy_updater

        self.info_loss_type = args.info_loss_type
        self.bce_negative = args.bce_negative
        if self.bce_negative:
            self.label_real = 0
            self.label_fake = 1   # with BCEloss: E_{pi}[log D] + E_{ex}[log(1-D)] with D = sigmoid
        else:
            self.label_real = 1
            self.label_fake = 0   # with BCEloss: E_{ex}[log D] + E_{pi}[log(1-D)] with D = sigmoid

        assert self.encode_cont

        self.initilize_posterior_nets(args)

    def initilize_posterior_nets(self, args):
        self.regularize_decoder = args.reg_dec
        self.specnorm_decoder = args.sn_dec

        self.orthoinit_p = args.orthoinit_p

        self.ac_dec = args.ac_dec
        self.sym_rew = args.sym_rew

        self.cond_rew = args.cond_rew
        self.crew_expxm = args.crew_expxm

        self.crew_grew = args.crew_grew
        self.crew_regcf = args.crew_regcf

        self.encode_ezsample = args.encode_ezsample
        self.dec_ezsample = args.dec_ezsample
        
        self.dl_type = args.dl_type
        self.dl_ztype = args.dl_ztype
        self.dl_scale = args.dl_scale
        self.dl_l2m = args.dl_l2m
        self.dl_indist = args.dl_indist
        self.dl_llogloss = args.dl_llogloss

        self.cns_cf = args.cns_cf
        self.rep_cf = args.rep_cf
        self.loc_cf = args.loc_cf
        self.anchor_cf = args.anchor_cf

        self.dec_gclip = args.dec_gclip
        self.post_rclip = args.post_rclip

        self.lr_dk = args.lr_dk
        self.dr_cc = args.dr_cc

        # discriminator
        self.discrim_net = PairDiscriminator(
            self.state_dim + (self.encode_dim if self.cond_rew else 0),
            self.action_dim,
            encode_dim=self.encode_dim,
            use_action_not_next_state=args.ac_rew,
            hidden_size=args.hidden_size,
            activation=args.activation,
            clip=args.clip_discriminator,
            shaped_reward=args.shaped_reward,
            offset_reward=args.offset_reward,
            symmetric=args.sym_rew,
            crew_grew=args.crew_grew,
            gamma=args.gamma,
            ).to(device)
        self.optimizer_discrim = torch.optim.Adam(self.discrim_net.parameters(), lr=args.learning_rate_d)
        self.lri_d = args.learning_rate_d

        # posterior
        self.decoder = SNDecoder(
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            encode_dim=self.encode_dim,
            use_action=self.ac_dec,
            hidden_size=args.hs_emb,
            activation=args.actv_emb,
            specnorm=self.specnorm_decoder,
            specnorm_k=self.dl_scale,
            squash='uniform' in args.encode_sampling,
            xavier=False,
            ortho=self.orthoinit_p,
        ).to(device)
        opt_params = [
            {'params': self.decoder.parameters(), 'lr': args.lr_p, 'weight_decay': args.wd_p},
        ]
        # optimizer
        self.optimizer_posterior = torch.optim.Adam(opt_params)
        self.p_step = args.p_step
        self.lri_p = args.lr_p
        self.wd_p = args.wd_p

        # constraints
        self.loglambda_dual = nn.Parameter(torch.ones(())*np.log(args.dl_linit))
        self.slack_dual = torch.ones(())*args.dl_slack
        self.optimizer_dual = torch.optim.Adam([self.loglambda_dual], lr=args.dl_llr)
        self.lri_dll = args.dl_llr

        self.disc_reward_frac = 0
        self.post_reward_frac = 1
        self.progress = 0.0
        self.sampled_archive_id = -1

        self.reinit_prev = -1
        self.finish_update()
        self.zdemos_anchors = torch.zeros_like(self.zdemos_detached)

    def get_archive_numpy(self):
        return self.zdemos_detached.data.numpy()

    def infer_codes_for_trajectories(self, state_tensor, action_tensor, td_map):
        ### weighted mean with std
        zreal_mean, zreal_logstd = self.decoder._get_gaussian_params(state_tensor, action_tensor)
        zreal_invar = torch.exp(zreal_logstd) ** -2
        zreal_dvar = torch.mm(td_map, zreal_invar) ** -1
        zreal_dmean = torch.mm(td_map, zreal_mean * zreal_invar) * zreal_dvar

        # use mean as code
        zreal_dcode = zreal_dmean

        if self.decoder.squash:
            zreal_dcode = torch.tanh(zreal_dcode)
        return zreal_dcode

    def infer_codes_for_demos(self, sample_w_reparam=False, return_var=False):
        ### simple mean across tuples
        # zreal_each = self.infer_code(self.real_state_tensor)
        # zreal_dcode = torch.mm(self.ntdmap, zreal_each)

        ### weighted mean with std
        zreal_mean, zreal_logstd = self.decoder._get_gaussian_params(self.real_state_tensor, self.real_action_tensor)
        zreal_invar = torch.exp(zreal_logstd) ** -2
        zreal_dvar = torch.mm(self.tdmap, zreal_invar) ** -1
        zreal_dmean = torch.mm(self.tdmap, zreal_mean * zreal_invar) * zreal_dvar
        if sample_w_reparam:
            # use sample as code
            epsilon = torch.FloatTensor(zreal_dmean.size()).data.normal_(0, 1).to(device)
            zreal_dcode = zreal_dmean + zreal_dvar.pow(0.5)*epsilon
        else:
            # use mean as code
            zreal_dcode = zreal_dmean

        if self.decoder.squash:
            zreal_dcode = torch.tanh(zreal_dcode)
        if return_var:
            return zreal_dcode, zreal_dvar
        return zreal_dcode

    def save_model(self, path):
        torch.save({
            'discrim_net': self.discrim_net.state_dict(),
            'decoder': self.decoder.state_dict(),
            'loglambda_dual': self.loglambda_dual,
            'zdemos': getattr(self, 'zdemos_detached', None),
        }, path)

    def load_model(self, path):
        # self.policy_net.load_state_dict(torch.load(path, map_location=lambda storage, loc: storage))
        pass

    def normalize_expert_data(self, mean, std):
        mean_th = torch.FloatTensor(mean).unsqueeze(0)
        std_th = torch.FloatTensor(std).unsqueeze(0)
        self.real_state_tensor = torch.clip((self.real_state_tensor - mean_th) / std_th, -10, 10)
        self.real_nstate_tensor = torch.clip((self.real_nstate_tensor - mean_th) / std_th, -10, 10)

    def update_curriculum(self, progress):
        self.progress = np.clip(progress, 0, 1)

        if self.lr_dk == 1:
            # schedule for all lrs
            update_linear_schedule(self.optimizer_discrim, self.progress, self.lri_d)
            update_linear_schedule(self.optimizer_posterior, self.progress, self.lri_p)
            update_linear_schedule(self.optimizer_dual, self.progress, self.lri_dll)

        # rewards from discriminator
        self.disc_reward_frac_actual = 1

        # schedule for rewards from posterior
        if self.dr_cc == 0:
            self.disc_reward_frac = 0
        elif self.dr_cc == 1:
            self.disc_reward_frac = 1
        elif self.dr_cc < 0:
            # OLD: -dr_cc treated as half life for disc reward
            # self.disc_reward_frac = 0.5 ** (self.progress/-self.dr_cc)
            # post_reward_frac ends up increasing beyond 1.0
            self.disc_reward_frac = self.dr_cc
        elif 0 < self.dr_cc and self.dr_cc < 1:
            # OLD: disc reward decreases and post reward increases
            # self.disc_reward_frac = (1 - self.progress)**self.dr_cc
            # disc reward is set to constant
            self.disc_reward_frac = self.dr_cc
        elif 1 < self.dr_cc and self.dr_cc < 2:
            act_dr_cc = self.dr_cc - 1
            # dr_cc linearly increases from act_dr_cc to 1
            self.disc_reward_frac = act_dr_cc * (1-self.progress) + self.progress
        elif 2 < self.dr_cc and self.dr_cc < 3:
            act_dr_cc = self.dr_cc - 2
            # dr_cc exponentially increases from act_dr_cc to 1 (90% of the way to 1 at prog=0.5)
            self.disc_reward_frac = (1-act_dr_cc) * (1-2**(-self.progress/0.15)) + act_dr_cc
        self.post_reward_frac = 1 - self.disc_reward_frac

    def compute_reward(self, states, actions, next_states=None, masks=None, codes=None):
        if 'customarc' in self.dl_type:
            rwd = maze_utils.heat_fn_arc(states)
            return rwd.reshape(-1, 1) * 5 * self.disc_reward_frac_actual

        if self.cond_rew:
            # disc_inp = torch.cat([states, codes, actions, next_states, codes], 1)
            disc_inp = torch.cat([states, codes, actions], 1)
        else:
            # disc_inp = torch.cat([states, actions, next_states], 1)
            disc_inp = torch.cat([states, actions], 1)
        # here r might be clamped by tanh so use full reward not pure reward
        disclogit = self.discrim_net(disc_inp)

        if self.info_loss_type == 'ace':
            # logit in AIRL = r - ent logpi
            ent_coef = self.policy_updater.entropy_coef.detach()
            log_probs = self.policy_updater.policy_net.get_log_prob(torch.cat([states, codes], 1), actions).detach()
            disclogit = disclogit - ent_coef*log_probs

        # scaling to match InfoGAIL
        rwd =  -F.logsigmoid(-disclogit)
        return rwd * self.disc_reward_frac_actual

    def compute_posterior_reward(self, states, actions, latent_codes, next_states=None, masks=None):
        post_ll = self.decoder.get_logprob(states, actions, latent_codes)
        if self.post_rclip:
            post_ll = torch.clamp(post_ll, -20, 5)
        return post_ll * self.post_reward_frac

    def infer_code(self, states, actions, return_prob=False):
        code = self.decoder.get_code(states, actions)
        if return_prob:
            prob = torch.exp(self.decoder.get_logprob(states, actions, code))
            return code, prob
        return code

    def sample_code(self, train=False):
        if self.encode_sampling == 'uniform':
            sampled_code = torch.rand(size=(1, self.encode_dim))*2 - 1
        elif self.encode_sampling == 'zero':
            sampled_code = torch.zeros(size=(1, self.encode_dim))
        elif self.encode_sampling == 'normal':
            sampled_code = torch.randn(size=(1, self.encode_dim))
        elif self.encode_sampling == 'cyclic':
            if not hasattr(self, 'anchors'):
                assert self.encode_dim == 2
                self.anchors_len = 25
                self.anchors = torch.FloatTensor(np.linspace(0, 2*np.pi, self.anchors_len, endpoint=False))
                self.anchor_id = 0
            noise_code_angle = (torch.rand(size=(1,))*2-1)*((2*np.pi)/(self.anchors_len*2))
            sampled_code_angle = self.anchors[self.anchor_id].view(1) + noise_code_angle
            self.anchor_id = (self.anchor_id + 1) % self.anchors_len
            sampled_code = torch.stack([torch.cos(sampled_code_angle), torch.sin(sampled_code_angle)], dim=1)
        else:
            raise NotImplementedError
        if self.encode_ezsample:
            if train:
                if self.sampled_archive_id == -1:
                    zidxs = torch.randint(0, self.worker_num, size=(1,))
                    sampled_code = self.zdemos_detached[zidxs]
                    self.sampled_archive_id = zidxs[0].item()
                else:
                    self.sampled_archive_id = -1
        return sampled_code

    def get_bc_data(self, index):
        s_expert = self.real_state_tensor[index, :].to(device)
        a_expert = self.real_action_tensor[index, :].to(device)
        z_expert_dmean = self.infer_codes_for_demos().detach()
        z_expert = torch.mm(self.tdmap.T[index, :], z_expert_dmean)
        sz_expert = torch.cat([s_expert, z_expert], 1)
        return sz_expert, a_expert

    def update_discriminator(self, batch, index, total_step=0):
        # Here, mask is if the episode terminated in that step indicating that
        # the next state is actually an init state. This is for the stored demos.
        # Also, we calculate the next state by accessing index + 1. Other than overflow,
        # at index == self.data_size-1, then there is no next state.
        # To account for this we set/assert the mask value to zero to ignore it in the computation.
        # This is done in class init function.
        # m_real = self.real_mask_tensor[index].to(device)
        # s_real = self.real_state_tensor[index, :].to(device)
        # a_real = self.real_action_tensor[index, :].to(device)
        # New: Alternatively, one can remove all the tuples where nstate is invalid
        # This is worth doing as the next state must always be inferred for code in AIRL-like reward

        s_demo = self.real_state_tensor[index, :].to(device)
        a_demo = self.real_action_tensor[index, :].to(device)
        ns_demo = self.real_nstate_tensor[index, :].to(device)
        if not self.encode_ezsample:
            # freshly infer zdemos using current posterior
            z_demo_whole_ = self.infer_codes_for_demos().detach()
            z_demo = torch.mm(self.tdmap.T[index, :], z_demo_whole_)
        else:
            # use those sampled at the end of training the discr + posterior
            z_demo = self.zdemos_detached[self.real_worker_tensor[index], :].to(device)

        s_sample = torch.FloatTensor(np.stack(batch.state)).to(device)
        a_sample = torch.FloatTensor(np.stack(batch.action)).to(device)
        ns_sample = torch.FloatTensor(np.stack(batch.next_state)).to(device)
        z_sample = torch.FloatTensor(np.stack(batch.latent_code)).view(-1, self.encode_dim).to(device)
        zid_sample = torch.FloatTensor(np.stack(batch.latent_archive_id))

        if not self.cond_rew:
            s_real = s_demo
            a_real = a_demo
            ns_real = ns_demo
            z_real = z_demo

            s_fake = s_sample
            a_fake = a_sample
            ns_fake = ns_sample
            z_fake = z_sample

            disc_inp_real = torch.cat([s_real, a_real], 1)
            disc_inp_fake = torch.cat([s_fake, a_fake], 1)
        else:
            s_real = s_demo
            a_real = a_demo
            ns_real = ns_demo
            z_real = z_demo

            if not self.encode_ezsample:
                s_fake = s_sample
                a_fake = a_sample
                ns_fake = ns_sample
                z_fake = z_sample

                if self.crew_expxm != 0:
                    # demos but with incorrect demo zs
                    # potential problem here because dataset sizes are different?
                    # upsample demos to the size of the dataset if crew_expxm == 2
                    if self.crew_expxm == 1:
                        upsample_idxs = torch.arange(0, s_demo.shape[0])
                    elif self.crew_expxm == 2:
                        upsample_idxs = torch.randint(s_demo.shape[0], size=(s_fake.shape[0],))
                    s_fake = torch.cat([s_fake, s_demo[upsample_idxs]])
                    a_fake = torch.cat([a_fake, a_demo[upsample_idxs]])
                    ns_fake = torch.cat([ns_fake, ns_demo[upsample_idxs]])
                    shuf_z_idxs = torch.randperm(z_demo.shape[0])
                    z_fake = torch.cat([z_fake, z_demo[shuf_z_idxs][upsample_idxs]])
            else:
                # behaviors sampled for demo zs
                w_zid_idxs = zid_sample != -1
                s_fake = s_sample[w_zid_idxs]
                a_fake = a_sample[w_zid_idxs]
                ns_fake = ns_sample[w_zid_idxs]
                z_fake = z_sample[w_zid_idxs]

                if self.encode_ezsample == 2:
                    # behaviors sampled for non demo zs
                    wo_zid_idxs = zid_sample == -1
                    s_fake = torch.cat([s_fake, s_sample[wo_zid_idxs]])
                    a_fake = torch.cat([a_fake, a_sample[wo_zid_idxs]])
                    ns_fake = torch.cat([ns_fake, ns_sample[wo_zid_idxs]])
                    z_fake = torch.cat([z_fake, z_sample[wo_zid_idxs]])

                if self.crew_expxm != 0:
                    # demos but with incorrect demo zs
                    # potential problem here because dataset sizes are different?
                    # upsample demos to the size of the dataset if crew_expxm == 2
                    if self.crew_expxm == 1:
                        upsample_idxs = torch.arange(0, s_demo.shape[0])
                    elif self.crew_expxm == 2:
                        upsample_idxs = torch.randint(s_demo.shape[0], size=(s_fake.shape[0],))
                    s_fake = torch.cat([s_fake, s_demo[upsample_idxs]])
                    a_fake = torch.cat([a_fake, a_demo[upsample_idxs]])
                    ns_fake = torch.cat([ns_fake, ns_demo[upsample_idxs]])
                    shuf_z_idxs = torch.randperm(z_demo.shape[0])
                    z_fake = torch.cat([z_fake, z_demo[shuf_z_idxs][upsample_idxs]])

            disc_inp_real = torch.cat([s_real, z_real, a_real], 1)
            disc_inp_fake = torch.cat([s_fake, z_fake, a_fake], 1)

        # reward is shaped
        x_real = self.discrim_net(disc_inp_real)
        x_fake = self.discrim_net(disc_inp_fake)

        log_probs_real = self.policy_updater.policy_net.get_log_prob(torch.cat([s_real, z_real], 1), a_real).detach()
        log_probs_fake = self.policy_updater.policy_net.get_log_prob(torch.cat([s_fake, z_fake], 1), a_fake).detach()
        label_real = Variable(LongTensor(x_real.size(0)).fill_(self.label_real), requires_grad=False).to(device)
        label_fake = Variable(LongTensor(x_fake.size(0)).fill_(self.label_fake), requires_grad=False).to(device)
        ent_coef = self.policy_updater.entropy_coef.detach()

        if self.info_loss_type == "bce":
            adversarial_loss = torch.nn.BCEWithLogitsLoss()
            loss_real = adversarial_loss(x_real[:, 0], label_real.float())
            loss_fake = adversarial_loss(x_fake[:, 0], label_fake.float())
            logits_real = x_real.detach()
            logits_fake = x_fake.detach()
        elif self.info_loss_type == "ace":
            adversarial_loss = torch.nn.CrossEntropyLoss() 
            loss_real = adversarial_loss(torch.cat((ent_coef * log_probs_real, x_real), 1), label_real)
            loss_fake = adversarial_loss(torch.cat((ent_coef * log_probs_fake, x_fake), 1), label_fake)
            logits_real = (x_real - ent_coef*log_probs_real).detach()
            logits_fake = (x_fake - ent_coef*log_probs_fake).detach()
        else:
            raise NotImplementedError

        loss = loss_real + loss_fake

        # discriminator loss output used for gp is shaped
        gp_loss = self.gp_regularizer(disc_inp_real, disc_inp_fake)
        loss += gp_loss

        # local reward per strategy is to be regularized
        if self.cond_rew and self.crew_grew:
            crew_reg_loss = torch.square(self.discrim_net(disc_inp_real, pure_local=True)).mean() \
                    + torch.square(self.discrim_net(disc_inp_fake, pure_local=True)).mean()
            loss += self.crew_regcf * crew_reg_loss

        self.optimizer_discrim.zero_grad()
        loss.backward()
        self.optimizer_discrim.step()

        disc_gradnorm = sum([p.grad.norm().item()**2 for p in self.discrim_net.parameters()])
        disc_weightnorm = torch.norm(torch.nn.utils.parameters_to_vector(self.discrim_net.parameters())).item()**2

        disc_stats = {
            'disc/loss': loss.item(),
            'disc/disc_gradnorm': disc_gradnorm,
            'disc/disc_weightnorm': disc_weightnorm,
            'disc/gp_loss': gp_loss.item(),
            'disc/out/all/min': x_fake.min().item(),
            'disc/out/all/max': x_fake.max().item(),
            'disc/pol_lnpi/min': (ent_coef*log_probs_fake).min().item(),
            'disc/pol_lnpi/max': (ent_coef*log_probs_fake).max().item(),
            'disc/logits/min': logits_fake.min().item(),
            'disc/logits/max': logits_fake.max().item(),
            'disc/real_logits/max': logits_real.max().item(),
            'disc/real_logits/min': logits_real.min().item(),
        }

        # constituents of disc_out
        disc_stats['disc/out/offset'] = self.discrim_net.reward_offset.item()
        x_fake_fl = self.discrim_net(disc_inp_fake, pure_local=True).detach()
        disc_stats['disc/out/fl/min'] = x_fake_fl.min().item()
        disc_stats['disc/out/fl/max'] = x_fake_fl.max().item()

        if self.cond_rew:
            # if for different z, and same (s, a) from demo set, if disc outs are different
            # then disc has captured modality specific densities
            zx_demo = z_demo[torch.randperm(z_demo.shape[0])]
            di_crr = torch.cat([s_demo, z_demo, a_demo], 1)
            di_zmm = torch.cat([s_demo, zx_demo, a_demo], 1)
            x_crr = self.discrim_net(di_crr, pure_reward=True).detach()
            x_zmm = self.discrim_net(di_zmm, pure_reward=True).detach()
            delf_zmm = torch.abs(x_crr - x_zmm)
            disc_stats['disc/delf_zmm/mean'] = delf_zmm.mean().item()
            disc_stats['disc/delf_zmm/min'] = delf_zmm.min().item()
            disc_stats['disc/delf_zmm/max'] = delf_zmm.max().item()

            if self.crew_grew:
                disc_stats['disc/creg_loss'] = crew_reg_loss.item()

                x_fake_fg = self.discrim_net(disc_inp_fake, pure_global=True).detach()
                # constituents of disc_out
                disc_stats['disc/out/fg/min'] = x_fake_fg.min().item()
                disc_stats['disc/out/fg/max'] = x_fake_fg.max().item()

        post_stats = {}
        for _ in range(self.p_step):
            post_stats = self.update_posterior(batch, total_step=total_step)

        return {**disc_stats, **post_stats}
    
    def update_posterior(self, batch, total_step):

        s_sample = torch.FloatTensor(np.stack(batch.state)).to(device)
        a_sample = torch.FloatTensor(np.stack(batch.action)).to(device)
        ns_sample = torch.FloatTensor(np.stack(batch.next_state)).to(device)
        z_sample = torch.FloatTensor(np.stack(batch.latent_code)).view(-1, self.encode_dim).to(device)

        # should samples for training the decoder only have those that are from prior or from zis?
        if self.encode_ezsample and self.dec_ezsample == 0:
            wo_zid_idxs = torch.FloatTensor(np.stack(batch.latent_archive_id)) == -1
            s_sample = s_sample[wo_zid_idxs]
            a_sample = a_sample[wo_zid_idxs]
            ns_sample = ns_sample[wo_zid_idxs]
            z_sample = z_sample[wo_zid_idxs]

        # infer na_sample - used for decoder input for l2scaler for regularization
        with torch.no_grad():
            na_sample = self.policy_updater.policy_net.greedy_action(torch.cat([ns_sample, z_sample], 1)).reshape(-1, self.action_dim)

        # embedder constraint distance computation
        if self.dl_type == 'l2':
            if not self.ac_dec:
                tp_sample = s_sample
                ntp_sample = ns_sample
            else:
                tp_sample = torch.cat([s_sample, a_sample], 1)
                ntp_sample = torch.cat([ns_sample, na_sample], 1)
            limit_dist_ = torch.linalg.norm(ntp_sample - tp_sample, dim=1, keepdim=True)
        elif 'l2asymdist' in self.dl_type:
            if 'posx' in self.dl_type:
                crit_s = torch.greater(s_sample[:, 0], 0)
                crit_ns = torch.greater(ns_sample[:, 0], 0)
            elif 'negx' in self.dl_type:
                crit_s = torch.less(s_sample[:, 0], 0)
                crit_ns = torch.less(ns_sample[:, 0], 0)
            else:
                raise NotImplementedError
            if 'incr' in self.dl_type:
                crit_disp = torch.greater(ns_sample[:, 0], s_sample[:, 0])
            elif 'decr' in self.dl_type:
                crit_disp = torch.less(ns_sample[:, 0], s_sample[:, 0])
            else:
                raise NotImplementedError
            crit_bool = crit_s * crit_ns * crit_disp

            limit_dist_l2 = torch.sum(torch.square(ns_sample - s_sample), dim=1, keepdim=True)
            # expand, otherwise torch.where will broadcast wrong
            crit_bool = torch.unsqueeze(crit_bool, 1)
            limit_dist_ = torch.where(crit_bool, limit_dist_l2*0.0, limit_dist_l2)
        elif 'customarc' in self.dl_type:
            energy = maze_utils.heat_fn_arc(ns_sample)

            # scale limit by l2_dist
            if self.dl_l2m == 0:
                # no scaling
                l2_dist = 1
            else:
                # calculate l2_dist
                if not self.ac_dec:
                    tp_sample = s_sample
                    ntp_sample = ns_sample
                else:
                    tp_sample = torch.cat([s_sample, a_sample], 1)
                    ntp_sample = torch.cat([ns_sample, na_sample], 1)
                l2_dist = torch.linalg.norm(ntp_sample - tp_sample, dim=1, keepdim=True)
            # calc limit_dist
            limit_dist_ = energy * l2_dist

        elif self.dl_type == 'disc':
            # this should be positive, use clip_discriminator arg
            # reward is not shaped
            if not self.cond_rew:
                disc_inp_sample = torch.cat([s_sample, a_sample], 1)
                disc_dist_ = self.discrim_net(disc_inp_sample, pure_reward=True).detach()
            else:
                if self.dl_ztype in ['prior', 'infr']:
                    z_sample_d = z_sample
                    if self.dl_ztype == 'infr':
                        z_sample_d = self.infer_code(s_sample).detach()
                    disc_inp_sample = torch.cat([s_sample, z_sample_d, a_sample], dim=1)
                    disc_dist_ = self.discrim_net(disc_inp_sample, pure_reward=True).detach()
                elif self.dl_ztype == 'global':
                    disc_inp_sample = torch.cat([s_sample, z_sample, a_sample], 1)
                    disc_dist_ = self.discrim_net(disc_inp_sample, pure_global=True).detach()
                elif self.dl_ztype == 'nglobal':
                    disc_inp_sample = torch.cat([ns_sample, z_sample, na_sample], 1)
                    disc_dist_ = self.discrim_net(disc_inp_sample, pure_global=True).detach()
                else:
                    raise NotImplementedError
            disc_dist = disc_dist_/max(self.discrim_net.clip, 1e-3)

            # scale limit by l2_dist
            if self.dl_l2m == 0:
                # no scaling
                l2_dist = 1
            else:
                # calculate l2_dist
                if not self.ac_dec:
                    tp_sample = s_sample
                    ntp_sample = ns_sample
                else:
                    tp_sample = torch.cat([s_sample, a_sample], 1)
                    ntp_sample = torch.cat([ns_sample, na_sample], 1)
                l2_dist = torch.linalg.norm(ntp_sample - tp_sample, dim=1, keepdim=True)
            # calc limit_dist
            limit_dist_ = disc_dist * l2_dist
        else:
            raise NotImplementedError

        # scale limit dist
        limit_dist = limit_dist_ * self.dl_scale

        # code pred loss
        code_loss = -torch.mean(self.decoder.get_logprob(s_sample, a_sample, z_sample))
        # dist limit loss
        embed_disp = self.decoder.get_code(ns_sample, na_sample) - self.decoder.get_code(s_sample, a_sample)
        embed_dist = torch.sum(torch.square(embed_disp), dim=1, keepdim=True)
        delta_dist = torch.square(limit_dist) - embed_dist

        violations = torch.minimum(delta_dist, self.slack_dual)
        if self.dl_indist:
            if 'customarc' in self.dl_type:
                dsa = maze_utils.heat_fn_arc(s_sample)
                dnsna = maze_utils.heat_fn_arc(ns_sample)
            else:
                if not self.crew_grew:
                    dsa = self.discrim_net(torch.cat([s_sample, z_sample, a_sample], dim=1), pure_reward=True).detach()
                    dnsna = self.discrim_net(torch.cat([ns_sample, z_sample, na_sample], dim=1), pure_reward=True).detach()
                else:
                    dsa = self.discrim_net(torch.cat([s_sample, z_sample, a_sample], dim=1), pure_global=True).detach()
                    dnsna = self.discrim_net(torch.cat([ns_sample, z_sample, na_sample], dim=1), pure_global=True).detach()
                dsa = dsa/max(self.discrim_net.clip, 1e-3)
                dnsna = dnsna/max(self.discrim_net.clip, 1e-3)
            # weighing distribution
            if self.dl_indist == 1:
                indist = dsa * dnsna
            elif self.dl_indist == 2:
                indist = dsa
            else:
                raise NotImplementedError
            violations = violations * indist
        violations_mean = torch.mean(violations)
        limit_loss = -torch.exp(self.loglambda_dual).detach() * violations_mean
        if self.dl_llogloss:
            lambda_loss = self.loglambda_dual * violations_mean.detach()
        else:
            lambda_loss = torch.exp(self.loglambda_dual) * violations_mean.detach()

        z_real_dmean = self.infer_codes_for_demos()
        z_real_each = self.infer_code(self.real_state_tensor, self.real_action_tensor)

        # to keep the code for all tuples in a demo the same
        # z_real_dmean_ = torch.mm(self.tdmap.T, z_real_dmean)
        # cns_loss_ = torch.mean(torch.square(z_real_dmean_ - z_real_each), dim=1)
        # cns_loss = torch.mean(torch.matmul(self.ntdmap, cns_loss_))
        # alterate contrastive form
        td_lgts = -torch.sum(torch.square(torch.unsqueeze(z_real_each, 1) - torch.unsqueeze(z_real_dmean, 0)), 2)
        cns_loss = torch.nn.CrossEntropyLoss()(td_lgts, self.tdmap.T)

        # to prevent collapse of codes for demos
        zdemos0 = torch.unsqueeze(z_real_dmean, 0); zdemos1 = torch.unsqueeze(z_real_dmean, 1)
        zddists = torch.sum(torch.square(zdemos0 - zdemos1), dim=2)
        # scaler = 0.0001 # static kernel
        # scaler = torch.median(zddists.reshape(-1)) / np.log(float(self.worker_num)) # adaptive kernel
        # zdkernel = torch.exp(-1*zddists/(scaler + 1e-8))
        # zdkernel = -torch.log((zddists+1)/(scaler + 1e-8))
        zdkernel = -torch.log(zddists+1e-8)
        rep_loss = torch.mean(zdkernel)

        # to ensure points stay within prior
        loc_loss = torch.mean(torch.sum(torch.square(z_real_dmean), 1))

        # stay close to anchors
        anchor_loss = torch.mean(torch.sum(torch.square(z_real_dmean - self.zdemos_anchors), 1))

        loss = code_loss
        if self.regularize_decoder:
            loss += limit_loss
        loss += cns_loss*self.cns_cf
        loss += rep_loss*self.rep_cf
        loss += loc_loss*self.loc_cf
        loss += anchor_loss*self.anchor_cf

        self.optimizer_posterior.zero_grad()
        loss.backward()
        if self.dec_gclip > 0:
            nn.utils.clip_grad_norm_(self.decoder.parameters(), self.dec_gclip)
        embed_gradnorm = sum([p.grad.norm().item()**2 for p in self.decoder.parameters()])
        self.optimizer_posterior.step()
        embed_weightnorm = torch.norm(torch.nn.utils.parameters_to_vector(self.decoder.parameters())).item()**2

        self.optimizer_dual.zero_grad()
        lambda_loss.backward()
        self.optimizer_dual.step()

        # reinitialize zdemos
        # comment out as archive needs to be updated only after disc and post are updated
        # self.finish_update()

        return {
            'post/loss': loss.item(),
            'post/code_loss': code_loss.item(),
            'post/cns_loss': cns_loss.item(),
            'post/rep_loss': rep_loss.item(),
            'post/loc_loss': loc_loss.item(),
            'post/lambda_loss': lambda_loss.item(),
            'post/limit_loss': lambda_loss.item(),
            'post/violations/mean': violations_mean.item(),
            'post/lambda': torch.exp(self.loglambda_dual).item(),
            'post/embed_gradnorm': embed_gradnorm,
            'post/embed_weightnorm': embed_weightnorm,
            'post/limit_dist/min': torch.square(limit_dist).min().item(),
            'post/limit_dist/max': torch.square(limit_dist).max().item(),
            'post/embed_dist/min': embed_dist.min().item(),
            'post/embed_dist/max': embed_dist.max().item(),
            'post/delta_dist/min': delta_dist.min().item(),
            'post/delta_dist/mean': delta_dist.mean().item(),
            'post/delta_dist/max': delta_dist.max().item(),
            'post/disc_reward_frac': self.disc_reward_frac,
            'post/post_reward_frac': self.post_reward_frac,
        }

    def finish_update(self):
        # reinitialize zdemos_detached
        self.zdemos_detached = self.infer_codes_for_demos().detach()

    ## copied as is from InfoGAIL after cont dim adjustment
    def behavior_cloning(self, policy_net=None, learning_rate=3e-4, weight_decay=0, bc_step=0):
        if bc_step <= 0 or policy_net is None :
            return

        bc_step_per_epoch = self.data_size / self.mini_batch_size
        bc_epochs = math.ceil(bc_step/bc_step_per_epoch)

        train = data_utils.TensorDataset(
            self.real_state_tensor.to(device),
            self.real_action_tensor.to(device),
        )

        train_loader = data_utils.DataLoader(train, batch_size=self.mini_batch_size)
        optimizer_pi_bc = torch.optim.Adam(policy_net.parameters(), lr=learning_rate, weight_decay=weight_decay)

        count = 0
        print("Behavior cloning: %d epochs... " % bc_epochs)
        t0 = time.time()
        for epoch in range(0, bc_epochs):
            for batch_idx, (s_batch, a_batch) in enumerate(train_loader):
                count = count + 1

                w_batch = torch.cat([self.sample_code() for _ in range(s_batch.size(0))], 0)
                if not self.encode_cont:
                    # We use sampled context as context variable here.
                    latent_codes_onehot = torch.FloatTensor(s_batch.size(0), self.encode_dim).to(device)
                    latent_codes_onehot.zero_()
                    latent_codes_onehot.scatter_(1, w_batch, 1)  #should have size [batch_size, num_worker]
                else:
                    latent_codes_onehot = w_batch
                s_batch = torch.cat((s_batch, latent_codes_onehot), 1)  # input of the policy function.

                # action_mean, _, _ = policy_net( s_batch )
                # loss = 0.5 * ((action_mean - a_batch) ** 2 ).mean()    ##
                log_probs = policy_net.get_log_prob(s_batch, a_batch)
                loss = -log_probs.mean()

                optimizer_pi_bc.zero_grad()
                loss.backward()
                optimizer_pi_bc.step()

        t1 = time.time()
        print("Pi BC %s steps (%2.2fs). Final MSE loss %2.5f" % (colored(count, p_color), t1-t0, loss.item()))

    ## offline pretraining for policy and decoder in the style of conditional VIB
    def behavior_cloning_w_decoder_update(self, policy_net=None, learning_rate=3e-4, weight_decay=0, bc_step=0):
        assert self.encode_cont
        assert self.encode_sampling == 'normal'

        if bc_step <= 0:
            return

        bc_step_per_epoch = self.data_size / self.mini_batch_size
        bc_epochs = math.ceil(bc_step/bc_step_per_epoch)

        if policy_net is not None:
            optimizer_pi_bc = torch.optim.Adam(policy_net.parameters(), lr=learning_rate, weight_decay=weight_decay)
        optimizer_posterior_bc = torch.optim.Adam([{'params': self.decoder.parameters(), 'lr': self.lri_p, 'weight_decay': self.wd_p},])

        count = 0
        print("BC with Posterior Update for all train demos: %d epochs... " % bc_epochs)
        for epoch in range(0, bc_step):
            t0 = time.time()

            if policy_net is not None:
                # consider all training demos
                s_batch = self.real_state_tensor
                a_batch = self.real_action_tensor
                # infer and sample code on a demo level
                wdemo_sampled = self.infer_codes_for_demos(sample_w_reparam=True)
                w_batch = torch.mm(self.tdmap.T, wdemo_sampled)
                sw_batch = torch.cat((s_batch, w_batch), 1)  # input of the policy function.
                # # calc prob for each action and compute loss
                # log_probs = policy_net.get_log_prob(sw_batch, a_batch)
                # policy_loss = -log_probs.mean()
                # calc mse loss for action
                apred_batch, _, _ = policy_net.forward(sw_batch)
                action_mse = torch.square(apred_batch - a_batch).sum(1)
                policy_loss = action_mse.mean()
            else:
                policy_loss = torch.zeros(())

            # calc posterior distribution on a demo level
            wdemo_mean, wdemo_var = self.infer_codes_for_demos(sample_w_reparam=False, return_var=True)
            mvn_post = torch.distributions.LowRankMultivariateNormal(wdemo_mean, torch.zeros(wdemo_mean.shape + (1,)), wdemo_var)
            # prior for normal distribution
            mvn_prior = torch.distributions.MultivariateNormal(torch.zeros(self.encode_dim), torch.eye(self.encode_dim))
            # compute decoder loss to be KL divergence
            decoder_loss = torch.distributions.kl_divergence(mvn_prior, mvn_post).mean()

            # add the two losses
            # loss = policy_loss + 0.000001 * decoder_loss
            loss = policy_loss + 0.000002 * decoder_loss

            if policy_net is not None:
                optimizer_pi_bc.zero_grad()
            optimizer_posterior_bc.zero_grad()
            loss.backward()
            if policy_net is not None:
                optimizer_pi_bc.step()
            optimizer_posterior_bc.step()

            t1 = time.time()

            if (epoch+1) % 1000 == 0 or epoch == 0:
                print(f"cVIB {epoch} steps: Policy Loss: {policy_loss.item(): .8f} Dec Loss: {decoder_loss.item(): .8f}")
                # np.set_printoptions(suppress=True)
                # print(wdemo_mean.data.numpy())
                # print(policy_net.action_log_std.data.numpy())

        self.zdemos_anchors = wdemo_mean.detach()
