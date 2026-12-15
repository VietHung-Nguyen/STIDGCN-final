import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class GLU(nn.Module):
    def __init__(self, features, dropout=0.1):
        super().__init__()
        self.conv1 = nn.Conv2d(features, features, (1, 1))
        self.conv2 = nn.Conv2d(features, features, (1, 1))
        self.conv3 = nn.Conv2d(features, features, (1, 1))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = self.conv1(x) * torch.sigmoid(self.conv2(x))
        out = self.dropout(out)
        return self.conv3(out)


class TemporalEmbedding(nn.Module):
    def __init__(self, time, features):
        super().__init__()
        self.time = time
        self.time_day = nn.Parameter(torch.empty(time, features))
        nn.init.xavier_uniform_(self.time_day)
        self.time_week = nn.Parameter(torch.empty(7, features))
        nn.init.xavier_uniform_(self.time_week)

    def forward(self, x):
        # x: (B, T, N, D) với D[1] = time-of-day trong [0, 1), D[2] = day-of-week {0..6}
        tod_idx = torch.round(x[..., 1] * self.time).long().clamp_(0, self.time - 1)
        dow_idx = torch.round(x[..., 2]).long().clamp_(0, 6)
        emb = self.time_day[tod_idx] + self.time_week[dow_idx]  # (B, T, N, F)
        return emb.permute(0, 3, 2, 1).contiguous()  # (B, F, N, T)


class Diffusion_GCN(nn.Module):
    def __init__(self, channels=128, diffusion_step=1, dropout=0.1):
        super().__init__()
        self.diffusion_step = diffusion_step
        self.conv = nn.Conv2d(diffusion_step * channels, channels, (1, 1))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, adj):
        out = []
        for _ in range(self.diffusion_step):
            if adj.dim() == 3:
                x = torch.einsum("bcnt,bnm->bcmt", x, adj).contiguous()
            else:
                x = torch.einsum("bcnt,nm->bcmt", x, adj).contiguous()
            out.append(x)
        x = torch.cat(out, dim=1)
        return self.dropout(self.conv(x))


class Graph_Generator(nn.Module):
    def __init__(self, channels=128, num_nodes=170, diffusion_step=1, dropout=0.1):
        super().__init__()
        self.memory = nn.Parameter(torch.randn(channels, num_nodes))
        nn.init.xavier_uniform_(self.memory)
        self.fc = nn.Linear(2, 1)

    def forward(self, x):
        scale = math.sqrt(x.shape[1])
        adj_dyn_1 = torch.softmax(
            F.relu(torch.einsum("bcnt, cm->bnm", x, self.memory).contiguous() / scale), -1
        )
        xs = x.sum(-1)
        adj_dyn_2 = torch.softmax(
            F.relu(torch.einsum("bcn, bcm->bnm", xs, xs).contiguous() / scale), -1
        )
        adj_f = torch.stack([adj_dyn_1, adj_dyn_2], dim=-1)
        adj_f = torch.softmax(self.fc(adj_f).squeeze(-1), -1)

        k = int(adj_f.shape[1] * 0.8)
        _, topk_indices = torch.topk(adj_f, k=k, dim=-1)
        mask = torch.zeros_like(adj_f)
        mask.scatter_(-1, topk_indices, 1)
        return adj_f * mask


class DGCN(nn.Module):
    def __init__(self, channels=128, num_nodes=170, diffusion_step=1, dropout=0.1, emb=None):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, (1, 1))
        self.generator = Graph_Generator(channels, num_nodes, diffusion_step, dropout)
        self.gcn = Diffusion_GCN(channels, diffusion_step, dropout)
        self.emb = emb

    def forward(self, x):
        skip = x
        x = self.conv(x)
        adj_dyn = self.generator(x)
        x = self.gcn(x, adj_dyn)
        return x * self.emb + skip


class Splitting(nn.Module):
    def forward(self, x):
        return x[:, :, :, ::2], x[:, :, :, 1::2]


def _temporal_conv_block(channels, dropout):
    pad_l, pad_r, k1, k2 = 3, 3, 5, 3
    return nn.Sequential(
        nn.ReplicationPad2d((pad_l, pad_r, 0, 0)),
        nn.Conv2d(channels, channels, kernel_size=(1, k1)),
        nn.LeakyReLU(negative_slope=0.01, inplace=True),
        nn.Dropout(dropout),
        nn.Conv2d(channels, channels, kernel_size=(1, k2)),
        nn.Tanh(),
    )


class IDGCN(nn.Module):
    def __init__(self, device=None, channels=64, diffusion_step=1, splitting=True,
                 num_nodes=170, dropout=0.2, emb=None):
        super().__init__()
        self.dropout = dropout
        self.num_nodes = num_nodes
        self.splitting = splitting
        self.split = Splitting()
        self.conv1 = _temporal_conv_block(channels, dropout)
        self.conv2 = _temporal_conv_block(channels, dropout)
        self.conv3 = _temporal_conv_block(channels, dropout)
        self.conv4 = _temporal_conv_block(channels, dropout)
        self.dgcn = DGCN(channels, num_nodes, diffusion_step, dropout, emb)

    def forward(self, x):
        x_even, x_odd = self.split(x) if self.splitting else x

        d = x_odd.mul(torch.tanh(self.dgcn(self.conv1(x_even))))
        c = x_even.mul(torch.tanh(self.dgcn(self.conv2(x_odd))))
        x_odd_update = d + self.dgcn(self.conv3(c))
        x_even_update = c + self.dgcn(self.conv4(d))
        return x_even_update, x_odd_update


class IDGCN_Tree(nn.Module):
    def __init__(self, device=None, channels=64, diffusion_step=1, num_nodes=170,
                 dropout=0.1, fix_memory3=True):
        super().__init__()
        self.memory1 = nn.Parameter(torch.randn(channels, num_nodes, 6))
        self.memory2 = nn.Parameter(torch.randn(channels, num_nodes, 3))
        self.memory3 = nn.Parameter(torch.randn(channels, num_nodes, 3))

        common = dict(device=device, splitting=True, channels=channels,
                      diffusion_step=diffusion_step, num_nodes=num_nodes, dropout=dropout)
        self.IDGCN1 = IDGCN(emb=self.memory1, **common)
        self.IDGCN2 = IDGCN(emb=self.memory2, **common)
        # Bản gốc: emb=self.memory2 (memory3 không bao giờ được dùng)
        self.IDGCN3 = IDGCN(emb=self.memory3 if fix_memory3 else self.memory2, **common)

    @staticmethod
    def concat(even, odd):
        # Ghép xen kẽ theo trục thời gian: [e0, o0, e1, o1, ...]
        b, c, n, t = even.shape
        return torch.stack([even, odd], dim=-1).reshape(b, c, n, 2 * t)

    def forward(self, x):
        x_even_update1, x_odd_update1 = self.IDGCN1(x)
        x_even_update2, x_odd_update2 = self.IDGCN2(x_even_update1)
        x_even_update3, x_odd_update3 = self.IDGCN3(x_odd_update1)
        concat1 = self.concat(x_even_update2, x_odd_update2)
        concat2 = self.concat(x_even_update3, x_odd_update3)
        concat0 = self.concat(concat1, concat2)
        return concat0 + x


class STIDGCN(nn.Module):
    def __init__(self, device, input_dim, num_nodes, channels, granularity, dropout=0.1,
                 use_node_emb=False, fix_memory3=True):
        super().__init__()
        self.device = device
        self.num_nodes = num_nodes
        self.output_len = 12
        self.use_node_emb = use_node_emb
        diffusion_step = 1

        self.Temb = TemporalEmbedding(granularity, channels)
        self.start_conv = nn.Conv2d(input_dim, channels, kernel_size=(1, 1))

        if use_node_emb:
            # Mỗi nút có một vector riêng (2*channels chiều), cộng vào biểu diễn đầu vào.
            self.node_emb = nn.Parameter(torch.empty(num_nodes, channels * 2))
            nn.init.xavier_uniform_(self.node_emb)

        self.tree = IDGCN_Tree(device=device, channels=channels * 2,
                               diffusion_step=diffusion_step, num_nodes=num_nodes,
                               dropout=dropout, fix_memory3=fix_memory3)
        self.glu = GLU(channels * 2, dropout)
        self.regression_layer = nn.Conv2d(channels * 2, self.output_len,
                                          kernel_size=(1, self.output_len))

    def param_num(self):
        return sum(p.nelement() for p in self.parameters())

    def forward(self, input):
        # input: (B, input_dim, N, T)
        time_emb = self.Temb(input.permute(0, 3, 2, 1))
        x = torch.cat([self.start_conv(input), time_emb], dim=1)  # (B, 2C, N, T)
        if self.use_node_emb:
            x = x + self.node_emb.t().unsqueeze(0).unsqueeze(-1)
        x = self.tree(x)
        gcn = self.glu(x) + x
        return self.regression_layer(F.relu(gcn))  # (B, 12, N, 1)
