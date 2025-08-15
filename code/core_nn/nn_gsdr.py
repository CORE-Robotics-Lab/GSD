
from my_utils import *
from core_nn.nn_irl import Discriminator


class SNDecoder(nn.Module):
    def __init__(self, state_dim, action_dim, encode_dim,
                 hidden_size=(256, 256), activation='relu',
                 use_action=False,
                 specnorm=False, specnorm_k=1.0, squash=False,
                 xavier=False, ortho=False):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.encode_dim = encode_dim
        self.use_action = use_action
        self.squash = squash
        self.specnorm = specnorm
        self.specnorm_k = specnorm_k

        if self.specnorm:
            self.activation = F.relu
        else:
            if activation == 'tanh':
                self.activation = torch.tanh
            elif activation == 'relu':
                self.activation = F.relu
            elif activation == 'sigmoid':
                self.activation = F.sigmoid
            elif activation == "leakyrelu":
                self.activation = F.leaky_relu

        self.affine_layers = nn.ModuleList()
        last_dim = self.state_dim + (self.action_dim if self.use_action else 0)

        snn_rpm = nn.utils.parametrizations.spectral_norm if self.specnorm else lambda x: x
        for nh in hidden_size:
            self.affine_layers.append(snn_rpm(nn_init(nn.Linear(last_dim, nh), xavier=xavier, ortho=ortho)))
            last_dim = nh
        self.mean_head = snn_rpm(nn_init(nn.Linear(last_dim, encode_dim), xavier=xavier, ortho=ortho))
        # self.logstd_head = lambda x: torch.zeros((x.size(0), encode_dim))
        # self.logstd_param = nn.Parameter(torch.zeros((encode_dim)))
        # self.logstd_head = lambda x: torch.zeros((x.size(0), 1)) + self.logstd_param.reshape((1, -1))
        # self.logstd_head = nn_init(nn.Linear(last_dim, encode_dim), xavier=xavier, ortho=ortho)
        self.logstd_head = snn_rpm(nn_init(nn.Linear(last_dim, encode_dim), xavier=xavier, ortho=ortho))

    def _get_gaussian_params(self, states, actions):
        # optionally add action to input
        if self.use_action:
            x = torch.cat([states, actions], 1)
        else:
            x = states
        # apply SN magnitude
        if self.specnorm:
            x = x * self.specnorm_k
        for affine in self.affine_layers:
            x = self.activation(affine(x))
        return self.mean_head(x), self.logstd_head(x)

    def get_code(self, states, actions):
        code = self._get_gaussian_params(states, actions)[0]
        if self.squash:
            code = torch.tanh(code)
        return code

    def get_logprob(self, states, actions, query):
        code_mu, code_logstd_ = self._get_gaussian_params(states, actions)
        code_logstd = torch.clamp(code_logstd_, -20, 2)
        # code_logstd = torch.clamp(code_logstd_, -1, 2)
        # code_logstd = torch.clamp(code_logstd_, 0, 2)

        if self.squash:
            # clip to avoid NaN
            eps = torch.finfo(query.dtype).eps
            gaussian_query = torch.atanh(query.clamp(min=-1.0 + eps, max=1.0 - eps))
        else:
            gaussian_query = query

        code_var = torch.exp(code_logstd) ** 2
        code_lprob = -((gaussian_query - code_mu) ** 2) / (2 * code_var) - code_logstd - math.log(math.sqrt(2 * math.pi))
        # dimensions of latent space are deemed independent
        code_lprob = torch.sum(code_lprob, dim=1, keepdim=True)

        if self.squash:
            # input is query, not inverse of tanh
            code_lprob -= torch.sum(torch.log(1 - query**2 + 1e-8), dim=1, keepdim=True)
        return code_lprob

class PairDiscriminator(Discriminator):
    def __init__(self, input_dim, action_dim, encode_dim=0, use_action_not_next_state=False,
                 shaped_reward=False, offset_reward=False, symmetric=False,
                 crew_grew=False,
                 gamma=1.0,
                 *args, **kwargs):
        self.input_dim = input_dim
        self.action_dim = action_dim
        self.encode_dim = encode_dim
        self.symmetric = symmetric
        self.crew_grew = crew_grew
        self.gamma = gamma
        self.use_action_not_next_state = use_action_not_next_state
        self.shaped_reward = shaped_reward
        self.offset_reward = offset_reward

        # check input is state, next state instead of next action
        if self.symmetric and self.use_action_not_next_state: assert False, 'Invalid with symmetric=True'
        # check encode_dim != 0
        if self.crew_grew: assert self.encode_dim != 0

        if self.symmetric:
            # function only takes in state dim
            nn_input_dim = input_dim
        else:
            # function takes in state, next state dim
            nn_input_dim = input_dim*2
            if self.use_action_not_next_state:
                nn_input_dim = input_dim+action_dim
        super().__init__(nn_input_dim, 0, *args, **kwargs)

        if self.shaped_reward:
            self.potential_layers = nn.ModuleList()
            last_dim = input_dim
            for nh in [100, 100, 1]:
                self.potential_layers.append(nn.Linear(last_dim, nh))
                last_dim = nh

        _ro_init = -self.clip/2 if self.clip > 0 else 0
        if self.offset_reward:
            self.reward_offset = nn.Parameter(torch.ones(())*_ro_init)
        else:
            self.reward_offset = torch.ones(())*_ro_init

        if self.crew_grew:
            if self.symmetric: raise NotImplementedError
            # input_dim is sz and nn_input_dim is sz + a
            input_dim_global = nn_input_dim - self.encode_dim
            self.global_affine_layers = nn.ModuleList()
            last_dim = input_dim_global
            for nh in [100, 100]:
                self.global_affine_layers.append(nn.Linear(last_dim, nh))
                last_dim = nh
            self.global_score_out = nn.Linear(last_dim, 1)
            self.global_score_out.weight.data.mul_(0.1)
            self.global_score_out.bias.data.mul_(0.0)

    # copied from irl.py
    def _forward_reward(self, x):
        for affine in self.affine_layers:
            x = self.activation(affine(x))
        x = self.score_out(x) 
        if self.clip > 0:   # if clip, we use sigmoid to bound in (0, clip) (positive)
            x = torch.sigmoid(x) * self.clip 
        if self.clip < 0:   # tanh to bound in (clip, -clip)
            x = torch.tanh(x) * -self.clip 
        return x

    def _forward_global(self, x):
        for global_affine in self.global_affine_layers:
            x = self.activation(global_affine(x))
        x = self.global_score_out(x) 
        if self.clip > 0:   # if clip, we use sigmoid to bound in (0, clip) (positive)
            x = torch.sigmoid(x) * self.clip 
        if self.clip < 0:   # tanh to bound in (clip, -clip)
            x = torch.tanh(x) * -self.clip 
        return x

    def _forward_potential(self, x):
        for potential_layer in self.potential_layers:
            x = self.activation(potential_layer(x))
        return x

    # used by gp regularizer and everything else
    # to avoid modifying forward in gp regularizer
    # we split and handle concated here
    def forward(self, x, pure_reward=False, pure_global=False, pure_local=False):
        assert x.shape[1] == self.input_dim + self.action_dim, 's, a, ns form not implemented'
        s = x[:, :self.input_dim]
        ac = x[:, self.input_dim:self.input_dim + self.action_dim]
        # ns = x[:, self.input_dim + self.action_dim:]

        r_ret_global = 0
        if self.crew_grew:
            s_only = x[:, :self.input_dim-self.encode_dim]
            if self.use_action_not_next_state and not self.symmetric:
                input_vec = torch.cat([s_only, ac], 1)
            else:
                raise NotImplementedError
            r_ret_global = self._forward_global(input_vec)
            if pure_global:
                return r_ret_global

        r_ret_local = 0
        if self.symmetric:
            raise NotImplementedError
            # r_s = self._forward_reward(s)
            # r_ns = self._forward_reward(ns)
            # r_ret_local = (r_s + r_ns)/2
        else:
            if self.use_action_not_next_state:
                input_vec = torch.cat([s, ac], 1)
            else:
                raise NotImplementedError
                # input_vec = torch.cat([s, ns], 1)
            r_ret_local = self._forward_reward(input_vec)
            if pure_local:
                return r_ret_local

        r_ret = r_ret_global + r_ret_local

        # reward shaping is disabled for limit and disc reward calculation
        if not pure_reward:
            if self.shaped_reward:
                raise NotImplementedError
                # v_s = self._forward_potential(s)
                # v_ns = self._forward_potential(ns)
                # r_ret += self.gamma * v_ns - v_s
            if self.offset_reward:
                r_ret += self.reward_offset
        return r_ret

    # only a convenient interface to avoid breaking agents that produce heatmaps
    def get_reward(self, *args, **kwargs):
        inp = torch.cat(args, 1)
        return self.forward(inp, **kwargs)

# adapted from https://github.com/AntixK/PyTorch-VAE/blob/master/models/vq_vae.py
# no straight through gradients as encoder outs are not used downstream
# normalizes vectors before distance computations == cosine distances
class VectorQuantizer(nn.Module):
    def __init__(self, num_embeds, dim_embeds, normalize=True):
        super(VectorQuantizer, self).__init__()
        self.num_embeds = num_embeds
        self.dim_embeds = dim_embeds
        self.normalize = normalize

        self.embedding = nn.Embedding(self.num_embeds, self.dim_embeds)
        self.embedding.weight.data.normal_(0, 1)

    def forward(self, inputs):
        embeds = self.embedding.weight
        if self.normalize:
            embeds = normalize_tens(embeds)
            inputs = normalize_tens(inputs)

        # Compute L2 distance between inputs and embedding weights
        dist = torch.sum(inputs ** 2, dim=1, keepdim=True) + \
               torch.sum(embeds ** 2, dim=1) - \
               2 * torch.matmul(inputs, embeds.t())

        # Get the encoding that has the min distance, convert to one-hot encodings
        encoding_inds = torch.argmin(dist, dim=1).unsqueeze(1)
        encoding_one_hot = torch.zeros(encoding_inds.size(0), self.num_embeds)
        encoding_one_hot.scatter_(1, encoding_inds, 1)
        quantized_inputs = torch.matmul(encoding_one_hot, embeds)

        return quantized_inputs
