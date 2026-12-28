# -*- coding: utf-8 -*-
"""Multi-task adaptation of TimeMixer with cross-task coupling, scale attention and optional FITS postprocessing."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.Autoformer_EncDec import series_decomp
from layers.Embed import DataEmbedding_wo_pos
from layers.StandardNorm import Normalize
from test_model.FITS_copy import FITS


# ============================================================
# TimeMixer 原组件（原样保留）
# ============================================================
class DFT_series_decomp(nn.Module):
    """
    Series decomposition block (DFT 分解)
    """

    def __init__(self, top_k=5):
        super(DFT_series_decomp, self).__init__()
        self.top_k = top_k

    def forward(self, x):
        xf = torch.fft.rfft(x)
        freq = abs(xf)
        freq[0] = 0
        top_k_freq, top_list = torch.topk(freq, 5)
        xf[freq <= top_k_freq.min()] = 0
        x_season = torch.fft.irfft(xf)
        x_trend = x - x_season
        return x_season, x_trend


class MultiScaleSeasonMixing(nn.Module):
    """
    Bottom-up mixing season pattern
    """

    def __init__(self, configs):
        super(MultiScaleSeasonMixing, self).__init__()

        self.down_sampling_layers = torch.nn.ModuleList(
            [
                nn.Sequential(
                    torch.nn.Linear(
                        configs.seq_len // (configs.down_sampling_window ** i),
                        configs.seq_len // (configs.down_sampling_window ** (i + 1)),
                    ),
                    nn.GELU(),
                    torch.nn.Linear(
                        configs.seq_len // (configs.down_sampling_window ** (i + 1)),
                        configs.seq_len // (configs.down_sampling_window ** (i + 1)),
                    ),

                )
                for i in range(configs.down_sampling_layers)
            ]
        )

    def forward(self, season_list):

        # mixing high->low
        out_high = season_list[0]
        out_low = season_list[1]
        out_season_list = [out_high.permute(0, 2, 1)]

        for i in range(len(season_list) - 1):
            out_low_res = self.down_sampling_layers[i](out_high)
            out_low = out_low + out_low_res
            out_high = out_low
            if i + 2 <= len(season_list) - 1:
                out_low = season_list[i + 2]
            out_season_list.append(out_high.permute(0, 2, 1))

        return out_season_list


class MultiScaleTrendMixing(nn.Module):
    """
    Top-down mixing trend pattern
    """

    def __init__(self, configs):
        super(MultiScaleTrendMixing, self).__init__()

        self.up_sampling_layers = torch.nn.ModuleList(
            [
                nn.Sequential(
                    torch.nn.Linear(
                        configs.seq_len // (configs.down_sampling_window ** (i + 1)),
                        configs.seq_len // (configs.down_sampling_window ** i),
                    ),
                    nn.GELU(),
                    torch.nn.Linear(
                        configs.seq_len // (configs.down_sampling_window ** i),
                        configs.seq_len // (configs.down_sampling_window ** i),
                    ),
                )
                for i in reversed(range(configs.down_sampling_layers))
            ])

    def forward(self, trend_list):

        # mixing low->high
        trend_list_reverse = trend_list.copy()
        trend_list_reverse.reverse()
        out_low = trend_list_reverse[0]
        out_high = trend_list_reverse[1]
        out_trend_list = [out_low.permute(0, 2, 1)]

        for i in range(len(trend_list_reverse) - 1):
            out_high_res = self.up_sampling_layers[i](out_low)
            out_high = out_high + out_high_res
            out_low = out_high
            if i + 2 <= len(trend_list_reverse) - 1:
                out_high = trend_list_reverse[i + 2]
            out_trend_list.append(out_low.permute(0, 2, 1))

        out_trend_list.reverse()
        return out_trend_list


class PastDecomposableMixing(nn.Module):
    def __init__(self, configs):
        super(PastDecomposableMixing, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_in_len
        self.down_sampling_window = configs.down_sampling_window

        self.layer_norm = nn.LayerNorm(configs.d_model)
        self.dropout = nn.Dropout(configs.dropout)
        self.channel_independence = configs.channel_independence

        if configs.decomp_method == 'moving_avg':
            self.decompsition = series_decomp(configs.moving_avg)
        elif configs.decomp_method == "dft_decomp":
            self.decompsition = DFT_series_decomp(configs.top_k)
        else:
            raise ValueError('decompsition is error')

        if not configs.channel_independence:
            self.cross_layer = nn.Sequential(
                nn.Linear(in_features=configs.d_model, out_features=configs.d_ff),
                nn.ReLU(),
                nn.Linear(in_features=configs.d_ff, out_features=configs.d_model),
            )

        # Mixing season
        self.mixing_multi_scale_season = MultiScaleSeasonMixing(configs)

        # Mxing trend
        self.mixing_multi_scale_trend = MultiScaleTrendMixing(configs)

        self.out_cross_layer = nn.Sequential(
            nn.Linear(in_features=configs.d_model, out_features=configs.d_ff),
            nn.GELU(),
            nn.Linear(in_features=configs.d_ff, out_features=configs.d_model),
        )

    def forward(self, x_list):
        length_list = []
        for x in x_list:
            _, T, _ = x.size()
            length_list.append(T)

        # Decompose to obtain the season and trend
        season_list = []
        trend_list = []
        for x in x_list:
            season, trend = self.decompsition(x)
            if not self.channel_independence:
                season = self.cross_layer(season)
                trend = self.cross_layer(trend)
            season_list.append(season.permute(0, 2, 1))
            trend_list.append(trend.permute(0, 2, 1))

        # bottom-up season mixing
        out_season_list = self.mixing_multi_scale_season(season_list)
        # top-down trend mixing
        out_trend_list = self.mixing_multi_scale_trend(trend_list)

        out_list = []
        for ori, out_season, out_trend, length in zip(x_list, out_season_list, out_trend_list,
                                                      length_list):
            out = out_season + out_trend
            if self.channel_independence:
                out = ori + self.out_cross_layer(out)
            out_list.append(out[:, :length, :])
        return out_list


# ============================================================
# 创新点① 多尺度跨任务耦合层（门控版）
# ============================================================
class MultiScaleCrossTaskCoupling(nn.Module):
    """在每个时间尺度上执行电/冷/热三任务的「私有投影 + 融合 + 残差」信息交换。

    升级：加入任务级门控（创新点③）——
        out_k = hs_k + gate_k ⊙ shared
        gate_k 由「任务自身信息 + 三任务融合信息」共同决定（sigmoid，逐维度），
        任务可以自行控制从其他任务吸收多少信息，防止负迁移（如热负荷与电冷相关性弱时可学到低门控）。

    输入: enc_out_list 各尺度特征 [B, T_i, d_model]（PDM 块输出；GRU 分支为 [B, d_model]）
    返回: n_scale × n_task × [B, hidden]
    """

    def __init__(self, d_model, hidden, n_task=3, n_scale=4):
        super().__init__()
        self.n_task = n_task
        self.n_scale = n_scale
        self.proj = nn.ModuleList()
        self.fuse = nn.ModuleList()
        self.gate = nn.ModuleList()
        for _ in range(n_scale):
            self.proj.append(nn.ModuleList(
                [nn.Linear(d_model, hidden) for _ in range(n_task)]))
            self.fuse.append(nn.Linear(hidden * n_task, hidden))
            # 门控：输入 = 任务自身表示 与 融合共享表示 拼接
            self.gate.append(nn.ModuleList(
                [nn.Linear(hidden * 2, hidden) for _ in range(n_task)]))

    def forward(self, enc_out_list):
        outs = []
        for s in range(self.n_scale):
            h = enc_out_list[s]
            if h.dim() == 3:                      # TimeMixer 尺度: (B, T_s, d_model) -> 时间池化
                h = F.adaptive_avg_pool1d(h.permute(0, 2, 1), 1).squeeze(-1)  # [B, d_model]
            # GRU 分支已是 (B, d_model)，直接进入耦合
            hs = [self.proj[s][k](h) for k in range(self.n_task)]
            shared = self.fuse[s](torch.cat(hs, dim=-1))          # 三任务融合共享信息
            src = []
            for k in range(self.n_task):
                gate_k = torch.sigmoid(self.gate[s][k](torch.cat([hs[k], shared], dim=-1)))
                src.append(hs[k] + gate_k * shared)               # 门控残差耦合
            outs.append(src)
        return outs


# ============================================================
# 创新点② 任务-尺度自适应注意力
# ============================================================
class TaskScaleAttention(nn.Module):
    """每个任务学习对 n_scale 个尺度的注意力权重（FMM 直接求和 → 任务专属加权混合）"""

    def __init__(self, hidden, n_scale, n_task=3):
        super().__init__()
        self.hidden = hidden
        self.n_scale = n_scale
        self.n_task = n_task
        self.attn = nn.ModuleList([nn.Linear(hidden, n_scale) for _ in range(n_task)])

    def forward(self, coupled):
        """coupled: n_scale × n_task × [B, hidden] -> n_task × [B, hidden]"""
        B = coupled[0][0].shape[0]
        outs = []
        for k in range(self.n_task):
            reps = [coupled[s][k] for s in range(self.n_scale)]
            logits = torch.stack([self.attn[k](r) for r in reps], dim=0).mean(dim=0)  # [B, n_scale]
            w = torch.softmax(logits, dim=-1)
            rep = torch.zeros(B, self.hidden)
            for s in range(self.n_scale):
                rep = rep + w[:, s:s + 1] * reps[s]
            outs.append(rep)
        return outs


# ============================================================
# 主模型（TimeMixer  Model 类 + 多任务改造）
# ============================================================
class Model(nn.Module):

    def __init__(self, configs):
        super(Model, self).__init__()
        self.configs = configs
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_in_len
        self.down_sampling_window = configs.down_sampling_window
        self.channel_independence = configs.channel_independence
        self.pdm_blocks = nn.ModuleList([PastDecomposableMixing(configs)
                                         for _ in range(configs.e_layers)])

        self.preprocess = series_decomp(configs.moving_avg)
        self.enc_in = configs.enc_in

        # FITS 后处理（TimeMixer 组件；短预测长度下其频域上采样维度不匹配，默认关闭，需要时开启）
        self.use_fits = getattr(configs, 'use_fits', False)
        if self.use_fits:
            self.FITS = FITS(configs)

        if self.channel_independence:
            self.enc_embedding = DataEmbedding_wo_pos(1, configs.d_model, configs.embed, configs.freq,
                                                      configs.dropout)
        else:
            self.enc_embedding = DataEmbedding_wo_pos(configs.enc_in, configs.d_model, configs.embed, configs.freq,
                                                      configs.dropout)

        self.layer = configs.e_layers

        self.normalize_layers = torch.nn.ModuleList(
            [
                Normalize(self.configs.c_out, affine=False, non_norm=True if configs.use_norm == 0 else False)
                for i in range(configs.down_sampling_layers + 1)
            ]
        )

        # ---- 本工作新增：创新点①② + GRU分支 + 3 任务预测头 ----
        # 创新点①的耦合源 = 4 个 TimeMixer 尺度 + 1 个 GRU 分支（GRU 补短序列局部动态）
        self.n_scale = configs.down_sampling_layers + 2
        self.gru = nn.GRU(input_size=configs.d_model, hidden_size=configs.d_model,
                          num_layers=1, batch_first=True)
        self.coupling = MultiScaleCrossTaskCoupling(configs.d_model, configs.d_model, 3, self.n_scale)
        self.scale_attn = TaskScaleAttention(configs.d_model, self.n_scale, 3)
        self.gru_head = nn.Linear(configs.d_model, configs.d_model)   # GRU 直连残差（保底局部动态）
        self.heads = nn.ModuleList(
            [nn.Linear(configs.d_model, configs.pred_in_len) for _ in range(3)])

    def __multi_scale_process_inputs(self, x_enc):
        """多尺度下采样（时间维平均池化）：
           输入 (B, T, N) -> list: n_scale × (B, T_i, N)，T_i = 24,12,6,3
        """
        x_list = [x_enc]
        cur = x_enc
        for _ in range(self.configs.down_sampling_layers):
            cur = cur.permute(0, 2, 1)                    # (B, N, T)
            cur = F.avg_pool1d(cur, kernel_size=self.configs.down_sampling_window,
                               stride=self.configs.down_sampling_window)   # (B, N, T/2)
            cur = cur.permute(0, 2, 1)                    # (B, T/2, N)
            x_list.append(cur)
        return x_list

    def forecast(self, x_enc, x_mark_enc):
        if x_enc.dim() == 4:                              # (B,1,T,N) -> (B,T,N)
            x_enc = x_enc.squeeze(1)
        x_list = self.__multi_scale_process_inputs(x_enc) # n_scale × (B, T_i, N)

        # 各尺度：RevIN 归一化（use_norm=0 时 non_norm 直通）-> 直接嵌入（保留趋势信息）
        # 【修复说明】TimeMixer 原模型用 preprocess 预分解后只编码 season、靠 FMM 的 trend 残差补趋势；
        #            多任务改造后无 trend 残差路径，若仍只编码 season 会丢失趋势导致 MAPE 爆炸。
        #            故改为直接嵌入原始输入，趋势信息由 PDM 块内部的分解-混合机制学习。
        enc_out_list = []
        for i, x in zip(range(len(x_list)), x_list):
            B, T_i, N = x.size()
            x = self.normalize_layers[i](x, 'norm')
            enc_out = self.enc_embedding(x, None)       # [B, T_i, d_model]
            enc_out_list.append(enc_out)

        # Past Decomposable Mixing 作为编码器（TimeMixer 原样）
        for i in range(self.layer):
            enc_out_list = self.pdm_blocks[i](enc_out_list)

        # ================= 创新点①② + GRU 分支 =================
        # GRU 分支：在尺度0（24步）嵌入上捕获局部动态（补电/热等波动负荷短板）
        _, hn = self.gru(enc_out_list[0])                 # hn: (1, B, d_model)
        gru_rep = hn[-1]                                  # (B, d_model)
        # 创新点① 多尺度跨任务耦合：4个TimeMixer尺度 + GRU分支 共5个源上做任务信息交换
        coupled = self.coupling(enc_out_list + [gru_rep])  # n_scale × 3 × [B, d_model]
        # 创新点② 任务-尺度自适应注意力：每个任务学习各源权重
        fused = self.scale_attn(coupled)                  # 3 × [B, d_model]
        # GRU 直连残差：保证局部动态能力下限
        gru_proj = self.gru_head(gru_rep)
        fused = [fused[k] + gru_proj for k in range(3)]
        # 3 个任务预测头
        preds = [self.heads[k](fused[k]) for k in range(3)]   # 3 × [B, pred_len]
        dec_out = torch.stack(preds, dim=-1)                  # [B, pred_len, 3]

        # RevIN 反归一化（use_norm=0 时 non_norm 直通，输出保持全局归一化域）
        dec_out = self.normalize_layers[0](dec_out, 'denorm')

        # FITS 后处理（默认关闭）
        if self.use_fits:
            dec_out = self.FITS(dec_out.permute(0, 2, 1))
        return dec_out

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        return self.forecast(x_enc, x_mark_enc=None)
