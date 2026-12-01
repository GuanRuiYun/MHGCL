# -*- coding: utf-8 -*-
# @Time     : 2024/3/14 下午4:41
# @Author   : joker
# @Email    : gryshr@163.com
# @File     : layers.py
# @Project  : Molecular_HyperGraph
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
from torch_geometric.nn import MessagePassing
from dhg.nn import UniGATConv

act_class_mapping = {"silu": nn.SiLU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid, "relu": nn.ReLU, "gelu": nn.GELU, "ssp":'', "swish": ''}


class MLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_size=(1024, 512), activation='relu', discrim=False, dropout=-1):
        super(MLP, self).__init__()
        dims = [input_dim]
        dims.extend(hidden_size)
        dims.append(output_dim)     # [input_dim, hidden_size_0, hidden_size_1, output_dim]
        self.dim = dims
        self.layers = nn.ModuleList()
        for i in range(len(dims)-1):
            self.layers.append(nn.Linear(dims[i], dims[i+1]))

        self.activation = act_class_mapping[activation.lower()]()
        self.sigmoid = nn.Sigmoid() if discrim else None
        self.dropout = dropout
        # init param
        self.reset_parameters()

    def reset_parameters(self):
        for i in range(len(self.dim) - 1):
            nn.init.xavier_uniform_(self.layers[i].weight)
            self.layers[i].bias.data.fill_(0.0)

    def forward(self, x):
        for i in range(len(self.layers)):
            x = self.layers[i](x)
            if i != len(self.layers)-1:
                x = self.activation(x)
                if self.dropout != -1:
                    x = nn.Dropout(min(0.1, self.dropout/3) if i == 1 else self.dropout)(x)
            elif self.sigmoid:
                x = self.sigmoid(x)
        return x


class MLP_dict_softmax(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_size=(512, 512), activation='relu',
                 discrim=False, dropout=-1, edge_types=6):
        super(MLP_dict_softmax, self).__init__()
        self.bottleneck_dim = edge_types
        self.init_MLP = MLP(input_dim=input_dim, output_dim=output_dim, hidden_size=hidden_size, activation=activation)
        self.MLP_distribution = MLP(input_dim=output_dim, output_dim=self.bottleneck_dim, hidden_size=hidden_size, activation=activation)
        self.MLP_factor = MLP(input_dim=output_dim, output_dim=1, hidden_size=hidden_size, activation=activation)

    def forward(self, x):
        x = self.init_MLP(x)
        distribution = gumbel_softmax(self.MLP_distribution(x), tau=1/2, hard=False)
        factor = torch.sigmoid(self.MLP_factor(x))
        out = factor * distribution
        return out, distribution


class FFN(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, activity='gelu', drop=0.3):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_class_mapping[activity.lower()]()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)
        self.LayerNorm1 = nn.LayerNorm(out_features, eps=1e-6)
        self.LayerNorm2 = ContraNorm(out_features, scale=0.0, dual_norm=False, pre_norm=False, temp=1.0, learnable=False,
                                    positive=False, identity=False)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.fc1.weight)
        self.fc1.bias.data.fill_(0.0)

        nn.init.xavier_uniform_(self.fc2.weight)
        self.fc2.bias.data.fill_(0.0)

    def forward(self, input):
        x = self.drop(input)
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        # x = self.drop(x)
        # add norm
        x = self.LayerNorm1(x + input)
        x = self.LayerNorm2(x + input)
        return x


class ContraNorm(nn.Module):
    '''
    @article{guo2023contranorm,
      title={ContraNorm: A Contrastive Learning Perspective on Oversmoothing and Beyond},
      author={Guo, Xiaojun and Wang, Yifei and Du, Tianqi and Wang, Yisen},
      journal={arXiv preprint arXiv:2303.06562},
      year={2023}
    }
    '''
    def __init__(self, dim, scale=0.0, dual_norm=False, pre_norm=False, temp=1.0, learnable=False, positive=False, identity=False):
        super().__init__()
        if learnable and scale > 0:
            import math
            if positive:
                scale_init = math.log(scale)
            else:
                scale_init = scale
            self.scale_param = nn.Parameter(torch.empty(dim).fill_(scale_init))
        self.dual_norm = dual_norm
        self.scale = scale
        self.pre_norm = pre_norm
        self.temp = temp
        self.learnable = learnable
        self.positive = positive
        self.identity = identity

        self.layernorm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, x):
        if self.scale > 0.0:
            xn = nn.functional.normalize(x, dim=2)
            if self.pre_norm:
                x = xn
            sim = torch.bmm(xn, xn.transpose(1,2)) / self.temp
            if self.dual_norm:
                sim = nn.functional.softmax(sim, dim=2) + nn.functional.softmax(sim, dim=1)
            else:
                sim = nn.functional.softmax(sim, dim=2)
            x_neg = torch.bmm(sim, x)
            if not self.learnable:
                if self.identity:
                    x = (1+self.scale) * x - self.scale * x_neg
                else:
                    x = x - self.scale * x_neg
            else:
                scale = torch.exp(self.scale_param) if self.positive else self.scale_param
                scale = scale.view(1, 1, -1)
                if self.identity:
                    x = scale * x - scale * x_neg
                else:
                    x = x - scale * x_neg
        x = self.layernorm(x)
        return x


def my_softmax(input, axis=1):
    trans_input = input.transpose(axis, 0).contiguous()
    soft_max_1d = F.softmax(trans_input)
    return soft_max_1d.transpose(axis, 0)


def sample_gumbel(shape, eps=1e-10):
    """
    NOTE: Stolen from https://github.com/pytorch/pytorch/pull/3341/commits/327fcfed4c44c62b208f750058d14d4dc1b9a9d3
    Sample from Gumbel(0, 1)
    based on
    https://github.com/ericjang/gumbel-softmax/blob/3c8584924603869e90ca74ac20a6a03d99a91ef9/Categorical%20VAE.ipynb ,
    (MIT license)
    """
    U = torch.rand(shape).float()
    return - torch.log(eps - torch.log(U + eps))


def gumbel_softmax_sample(logits, tau=1, eps=1e-10):
    """
    NOTE: Stolen from https://github.com/pytorch/pytorch/pull/3341/commits/327fcfed4c44c62b208f750058d14d4dc1b9a9d3
    Draw a sample from the Gumbel-Softmax distribution
    based on
    https://github.com/ericjang/gumbel-softmax/blob/3c8584924603869e90ca74ac20a6a03d99a91ef9/Categorical%20VAE.ipynb
    (MIT license)
    """
    gumbel_noise = sample_gumbel(logits.size(), eps=eps)
    if logits.is_cuda:
        gumbel_noise = gumbel_noise.cuda()
    y = logits + Variable(gumbel_noise)
    return my_softmax(y / tau, axis=-1)


def gumbel_softmax(logits, tau=1, hard=False, eps=1e-10):
    """
    NOTE: Stolen from https://github.com/pytorch/pytorch/pull/3341/commits/327fcfed4c44c62b208f750058d14d4dc1b9a9d3
    Sample from the Gumbel-Softmax distribution and optionally discretize.
    Args:
      logits: [batch_size, n_class] unnormalized log-probs
      tau: non-negative scalar temperature
      hard: if True, take argmax, but differentiate w.r.t. soft sample y
    Returns:
      [batch_size, n_class] sample from the Gumbel-Softmax distribution.
      If hard=True, then the returned sample will be one-hot, otherwise it will
      be a probability distribution that sums to 1 across classes
    Constraints:
    - this implementation only works on batch_size x num_features tensor for now
    based on
    https://github.com/ericjang/gumbel-softmax/blob/3c8584924603869e90ca74ac20a6a03d99a91ef9/Categorical%20VAE.ipynb ,
    (MIT license)
    """
    y_soft = gumbel_softmax_sample(logits, tau=tau, eps=eps)
    if hard:
        shape = logits.size()
        _, k = y_soft.data.max(-1)
        # this bit is based on
        # https://discuss.pytorch.org/t/stop-gradients-for-st-gumbel-softmax/530/5
        y_hard = torch.zeros(*shape)
        if y_soft.is_cuda:
            y_hard = y_hard.cuda()
        y_hard = y_hard.zero_().scatter_(-1, k.view(shape[:-1] + (1,)), 1.0)
        # this cool bit of code achieves two things:
        # - makes the output value exactly one-hot (since we add then
        #   subtract y_soft value)
        # - makes the gradient equal to y_soft gradient (since we strip
        #   all other gradients)
        y = Variable(y_hard - y_soft.data) + y_soft
    else:
        y = y_soft
    return y


class LearnableCoefficient(nn.Module):
    def __init__(self):
        super(LearnableCoefficient, self).__init__()
        self.bias = nn.Parameter(torch.FloatTensor([1.0]), requires_grad=True)

    def forward(self, x):
        out = x * self.bias
        return out


class LearnableWeights(nn.Module):
    def __init__(self):
        super(LearnableWeights, self).__init__()
        self.w1 = nn.Parameter(torch.tensor([0.5]), requires_grad=True)
        self.w2 = nn.Parameter(torch.tensor([0.5]), requires_grad=True)

    def forward(self, x1, x2):
        out = x1 * self.w1 + x2 * self.w2
        return out


class CosineCutoff(nn.Module):

    def __init__(self, cutoff_lower=0.0, cutoff_upper=5.0):
        super(CosineCutoff, self).__init__()
        self.cutoff_lower = cutoff_lower
        self.cutoff_upper = cutoff_upper

    def forward(self, distances):
        if self.cutoff_lower > 0:
            cutoffs = 0.5 * (
                    torch.cos(
                        math.pi
                        * (
                                2
                                * (distances - self.cutoff_lower)
                                / (self.cutoff_upper - self.cutoff_lower)
                                + 1.0
                        )
                    )
                    + 1.0
            )
            # remove contributions below the cutoff radius
            cutoffs = cutoffs * (distances < self.cutoff_upper).float()
            cutoffs = cutoffs * (distances > self.cutoff_lower).float()
            return cutoffs
        else:
            cutoffs = 0.5 * (torch.cos(distances * math.pi / self.cutoff_upper) + 1.0)
            # remove contributions beyond the cutoff radius
            cutoffs = cutoffs * (distances < self.cutoff_upper).float()
            return cutoffs


class Distance(nn.Module):
    def __init__(self, cutoff, max_num_neighbors=32, loop=True):
        super(Distance, self).__init__()
        # self.cutoff = cutoff
        self.max_num_neighbors = max_num_neighbors
        self.loop = loop

    def forward(self, pos, batch, edge_indices):
        # edge_index = radius_graph(pos, r=self.cutoff, batch=batch, loop=self.loop, max_num_neighbors=self.max_num_neighbors)
        # edge_vec = pos[edge_index[0]] - pos[edge_index[1]]
        hedge_vec = pos[edge_indices[0]] - pos[edge_indices[1]]
        if self.loop:
            # mask = edge_index[0] != edge_index[1]
            # edge_weight = torch.zeros(edge_vec.size(0), device=edge_vec.device)
            # edge_weight[mask] = torch.norm(edge_vec[mask], dim=-1)

            h_mask = edge_indices[0] != edge_indices[1]
            h_edge_weight = torch.zeros(hedge_vec.size(0), device=hedge_vec.device)
            h_edge_weight[h_mask] = torch.norm(hedge_vec[h_mask], dim=-1)

        else:
            # edge_weight = torch.norm(edge_vec, dim=-1)
            h_edge_weight = torch.norm(hedge_vec, dim=-1)
        # return edge_index, edge_weight, edge_vec, h_edge_weight, hedge_vec
        return h_edge_weight, hedge_vec


class ExpNormalSmearing(nn.Module):
    def __init__(self, cutoff_min=0, cutoff_max=5.0, num_rbf=50, trainable=True):
        super(ExpNormalSmearing, self).__init__()
        self.cutoff = cutoff_max
        self.num_rbf = num_rbf
        self.trainable = trainable

        self.cutoff_fn = CosineCutoff(cutoff_lower=cutoff_min, cutoff_upper=cutoff_max)
        self.alpha = 5.0 / cutoff_max

        means, betas = self._initial_params()
        if trainable:
            self.register_parameter("means", nn.Parameter(means))
            self.register_parameter("betas", nn.Parameter(betas))
        else:
            self.register_buffer("means", means)
            self.register_buffer("betas", betas)

    def _initial_params(self):
        start_value = torch.exp(torch.scalar_tensor(-self.cutoff))
        means = torch.linspace(start_value, 1, self.num_rbf)
        betas = torch.tensor([(2 / self.num_rbf * (1 - start_value)) ** -2] * self.num_rbf)
        return means, betas

    def reset_parameters(self):
        means, betas = self._initial_params()
        self.means.data.copy_(means)
        self.betas.data.copy_(betas)

    def forward(self, dist):
        dist = dist.unsqueeze(-1)
        return self.cutoff_fn(dist) * torch.exp(-self.betas * (torch.exp(self.alpha * (-dist)) - self.means) ** 2)


class NeighborEmbedding(MessagePassing):
    def __init__(self, hidden_channels, num_rbf, cutoff_max=5, cutoff_min=0, max_z=100):
        super(NeighborEmbedding, self).__init__(aggr="add")
        self.embedding = nn.Embedding(max_z, hidden_channels)
        self.distance_proj = nn.Linear(num_rbf, hidden_channels)
        self.combine = nn.Linear(hidden_channels * 2, hidden_channels)
        self.cutoff = CosineCutoff(cutoff_lower=cutoff_min, cutoff_upper=cutoff_max)

        self.reset_parameters()

    def reset_parameters(self):
        self.embedding.reset_parameters()
        nn.init.xavier_uniform_(self.distance_proj.weight)
        nn.init.xavier_uniform_(self.combine.weight)
        self.distance_proj.bias.data.fill_(0)
        self.combine.bias.data.fill_(0)

    def forward(self, z, x, edge_index, edge_weight, edge_attr):
        # remove self loops
        mask = edge_index[0] != edge_index[1]
        if not mask.all():
            edge_index = edge_index[:, mask]
            edge_weight = edge_weight[mask]
            edge_attr = edge_attr[mask]

        C = self.cutoff(edge_weight)
        W = self.distance_proj(edge_attr) * C.view(-1, 1)
        # Graph Convolution network
        x_neighbors = self.embedding(z)
        # propagate_type: (x: Tensor, W: Tensor)
        x_neighbors = self.propagate(edge_index, x=x_neighbors, W=W, size=None)
        # Combine
        x_neighbors = self.combine(torch.cat([x, x_neighbors], dim=1))
        return x_neighbors

    def message(self, x_j, W):
        return x_j * W


class EdgeEmbedding(MessagePassing):

    def __init__(self, num_rbf, hidden_channels):
        super(EdgeEmbedding, self).__init__(aggr=None)
        self.edge_proj = nn.Linear(num_rbf, hidden_channels)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.edge_proj.weight)
        self.edge_proj.bias.data.fill_(0)

    def forward(self, edge_index, edge_attr, x):
        # propagate_type: (x: Tensor, edge_attr: Tensor)
        out = self.propagate(edge_index, x=x, edge_attr=edge_attr)
        return out

    def message(self, x_i, x_j, edge_attr):
        return (x_i + x_j) * self.edge_proj(edge_attr)

    def aggregate(self, features, index):
        # no aggregate
        return features


class Sphere(nn.Module):

    def __init__(self, l=2):
        super(Sphere, self).__init__()
        self.l = l

    def forward(self, edge_vec):
        edge_sh = self._spherical_harmonics(self.l, edge_vec[..., 0], edge_vec[..., 1], edge_vec[..., 2])
        return edge_sh

    @staticmethod
    def _spherical_harmonics(lmax: int, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:

        sh_1_0, sh_1_1, sh_1_2 = x, y, z

        if lmax == 1:
            return torch.stack([sh_1_0, sh_1_1, sh_1_2], dim=-1)

        sh_2_0 = math.sqrt(3.0) * x * z
        sh_2_1 = math.sqrt(3.0) * x * y
        y2 = y.pow(2)
        x2z2 = x.pow(2) + z.pow(2)
        sh_2_2 = y2 - 0.5 * x2z2
        sh_2_3 = math.sqrt(3.0) * y * z
        sh_2_4 = math.sqrt(3.0) / 2.0 * (z.pow(2) - x.pow(2))

        if lmax == 2:
            return torch.stack([sh_1_0, sh_1_1, sh_1_2, sh_2_0, sh_2_1, sh_2_2, sh_2_3, sh_2_4], dim=-1)


class VecLayerNorm(nn.Module):
    def __init__(self, hidden_channels, trainable, norm_type="max_min"):
        super(VecLayerNorm, self).__init__()

        self.hidden_channels = hidden_channels
        self.eps = 1e-12

        weight = torch.ones(self.hidden_channels)
        if trainable:
            self.register_parameter("weight", nn.Parameter(weight))
        else:
            self.register_buffer("weight", weight)

        if norm_type == "rms":
            self.norm = self.rms_norm
        elif norm_type == "max_min":
            self.norm = self.max_min_norm
        else:
            self.norm = self.none_norm

        self.reset_parameters()

    def reset_parameters(self):
        weight = torch.ones(self.hidden_channels)
        self.weight.data.copy_(weight)

    def none_norm(self, vec):
        return vec

    def rms_norm(self, vec):
        # vec: (num_atoms, 3 or 5, hidden_channels)
        dist = torch.norm(vec, dim=1)

        if (dist == 0).all():
            return torch.zeros_like(vec)

        dist = dist.clamp(min=self.eps)
        dist = torch.sqrt(torch.mean(dist ** 2, dim=-1))
        return vec / F.relu(dist).unsqueeze(-1).unsqueeze(-1)

    def max_min_norm(self, vec):
        # vec: (num_atoms, 3 or 5, hidden_channels)
        dist = torch.norm(vec, dim=1, keepdim=True)

        if (dist == 0).all():
            return torch.zeros_like(vec)

        dist = dist.clamp(min=self.eps)
        direct = vec / dist

        max_val, _ = torch.max(dist, dim=-1)
        min_val, _ = torch.min(dist, dim=-1)
        delta = (max_val - min_val).view(-1)
        delta = torch.where(delta == 0, torch.ones_like(delta), delta)
        dist = (dist - min_val.view(-1, 1, 1)) / delta.view(-1, 1, 1)

        return F.relu(dist) * direct

    def forward(self, vec):
        # vec: (num_atoms, 3 or 8, hidden_channels)
        if vec.shape[1] == 3:
            vec = self.norm(vec)
            return vec * self.weight.unsqueeze(0).unsqueeze(0)
        elif vec.shape[1] == 8:
            vec1, vec2 = torch.split(vec, [3, 5], dim=1)
            vec1 = self.norm(vec1)
            vec2 = self.norm(vec2)
            vec = torch.cat([vec1, vec2], dim=1)
            return vec * self.weight.unsqueeze(0).unsqueeze(0)
        else:
            raise ValueError("VecLayerNorm only support 3 or 8 channels")


class HEdgeAggregation(nn.Module):
    """
    The hyperedge embedding inspiration from the 'Reconstructing Groups of People with Hypergraph Relational Reasoning'
    Huang B, Ju J, Li Z, et al. Reconstructing Groups of People with Hypergraph Relational Reasoning[C]//
    Proceedings of the IEEE/CVF International Conference on Computer Vision. 2023: 14873-14883.
    """

    def __init__(self, input_dim, output_dim, hidden_size=(512, 512), activation='relu', edge_types=6):
        super(HEdgeAggregation, self).__init__()
        self.edge_types = edge_types
        self.dict_dim = output_dim

        self.agg_mlp = []
        for i in range(edge_types):
            self.agg_mlp.append(
                MLP(input_dim=input_dim, output_dim=output_dim, hidden_size=hidden_size, activation=activation))
        self.agg_mlp = nn.ModuleList(self.agg_mlp)
        # self.mlp = MLP(input_dim=output_dim, output_dim=input_dim, hidden_size=hidden_size, activation=activation)
        self.emb = nn.Linear(output_dim, input_dim)

        self.dict_mlp = MLP_dict_softmax(input_dim=input_dim, output_dim=output_dim, hidden_size=hidden_size,
                                         activation=activation, edge_types=edge_types)
        self.HGCN_weight = UniGATConv(output_dim, input_dim)
        # self.HGCN_weight = UniSAGEConv(output_dim, input_dim)

    def forward(self, e_atoms, e_bonds, HG, f_atoms):
        """Forward
        :return:
        """
        # Generate random edge weights for the first stage
        v2e_weight = torch.rand(len(HG.v2e_weight)).cuda()

        hedge_features = self.node2edge(e_atoms, e_bonds, HG, v2e_weight, 0)

        node_features = self.edge2node(e_atoms, e_bonds, HG)

        # node_feature = self.mlp(node_features)
        node_feature = self.emb(node_features)
        # node_feature = self.emb(torch.cat((node_feature, f_atoms), dim=-1))
        node_feature = node_feature + f_atoms

        return node_feature, hedge_features

    def node2edge(self, edge_atoms, edge_bonds, HG, v2e_weight, idx=0):
        # \lambda_j in Equ.3
        edge_atoms_init = torch.matmul(HG.H, edge_atoms)  # [num_node, hidden_dim]
        edge_bonds_init = torch.matmul(HG.H, edge_bonds)  # [num_node, hidden_dim]

        edge_atoms_agg = self.agg_mlp[idx](edge_atoms_init)
        edge_bonds_agg = self.agg_mlp[idx](edge_bonds_init)

        H_atoms_weight = self.HGCN_weight(edge_atoms_agg, HG)
        H_bonds_weight = self.HGCN_weight(edge_bonds_agg, HG)

        # \Sum \lambda_j v_j
        # atoms_edges = torch.matmul(H_atoms_weight.to_dense(), edge_atoms)
        # bonds_edges = torch.matmul(H_bonds_weight.to_dense(), edge_bonds)

        atoms_edge = HG.v2e(H_atoms_weight, v2e_weight=v2e_weight, aggr="mean")  # [num_edges, hidden_dim]
        bonds_edge = HG.v2e(H_bonds_weight, v2e_weight=v2e_weight, aggr="mean")  # [num_edges, hidden_dim]

        edge = torch.cat((atoms_edge, bonds_edge), dim=1)
        edge = self.emb(edge)
        return edge

    def edge2node(self, edge_atoms, edge_bonds, HG):
        # NOTE: we have the same graph across all samples.

        num_edge = edge_atoms.shape[0]
        edge_feature = torch.zeros(num_edge, self.dict_dim).cuda()
        e_atoms, _ = self.dict_mlp(edge_atoms)
        e_bonds, _ = self.dict_mlp(edge_bonds)
        for i in range(self.edge_types):
            edge_feature += e_atoms[:, i:i + 1] * self.agg_mlp[i](edge_atoms)
            edge_feature += e_bonds[:, i:i + 1] * self.agg_mlp[i](edge_bonds)

        incoming = torch.matmul(HG.H, edge_feature)

        # incoming = self.edge_aggregation_list[idx](edge_atoms, edge_bonds, HG, ori)
        return incoming / incoming.size(1)