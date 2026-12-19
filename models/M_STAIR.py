import torch
import random
import torch.nn as nn
import torch.nn.functional as F
from copy import deepcopy
from layers.Transformer_EncDec_MultiHead import (
    Encoder,
    EncoderLayer,
    NUM_AUXILIARY_GROUPS,
    TDBRAIN_EEG_CHANNEL_COUNT,
    TDBRAIN_CHANNELS_33,
    TDBRAIN_AUXILIARY_INDICES,
    build_fixed_mask,
    validate_m_stair,
)
from layers.Augmentation import get_augmentation
import math

class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        validate_m_stair(configs)
        self.channel_temporal_fusion_lambda = float(
            getattr(configs, "channel_temporal_fusion_lambda", 0.5)
        )
        if not 0.0 <= self.channel_temporal_fusion_lambda <= 1.0:
            raise ValueError(
                "channel_temporal_fusion_lambda must be between 0.0 and 1.0."
            )
        self.use_tdbrain_auxiliary = configs.enc_in == len(TDBRAIN_CHANNELS_33)
        self.channel_input_count = (
            TDBRAIN_EEG_CHANNEL_COUNT
            if self.use_tdbrain_auxiliary
            else configs.enc_in
        )

        # Only the spatial encoder separates EEG and auxiliary signals.
        channel_configs = deepcopy(configs)
        channel_configs.enc_in = self.channel_input_count
        self.channel_encoder = nn.Sequential(
            Aug_Channel_Embedding(channel_configs),
            Encoder([
                EncoderLayer(channel_configs, branch="channel")
                for _ in range(configs.v_layer)
            ]),
        )

        self.temporal_encoder = nn.Sequential(
            Aug_Temporal_Embedding(configs),
            Encoder([
                EncoderLayer(configs, branch="temporal")
                for _ in range(configs.t_layer)
            ]),
        )

        # The seven non-EEG TDBrain signals are treated as an independent
        # auxiliary group. They are not assigned to anatomical/functional brain
        # regions; instead, an auxiliary branch models dependencies among the
        # auxiliary tokens before direct residual fusion.
        if self.use_tdbrain_auxiliary:
            self.auxiliary_encoder = AuxiliarySTAIREncoder(
                configs=configs,
                num_aux_channels=len(TDBRAIN_AUXILIARY_INDICES),
                num_layers=configs.v_layer,
            )
        else:
            self.auxiliary_encoder = None

        if self.use_tdbrain_auxiliary:
            self.auxiliary_broadcast_gate_logit = nn.Parameter(torch.tensor(-2.0))
        else:
            self.register_parameter("auxiliary_broadcast_gate_logit", None)

        # Lightweight spatial graph propagation over EEG channel tokens. The
        # graph is built from the channel-region assignment:
        # A [C, R] -> G = A A^T [C, C].
        self.assignment_graph_residual = AssignmentGraphResidual(
            d_model=configs.d_model,
            dropout=configs.dropout,
            gate_init_logit=getattr(configs, "assignment_graph_gate_init", -2.0),
        )
        self.register_buffer("functional_region_mask", build_fixed_mask(self.channel_input_count))
        self._last_functional_module_loss = None

        self.projector = nn.Linear(configs.d_model,configs.num_class)
        self._last_channel_temporal_fusion_weights = None

    def forward(self, x_enc):
        if self.use_tdbrain_auxiliary and x_enc.size(-1) != len(TDBRAIN_CHANNELS_33):
            raise ValueError("TDBRAIN requires 26 EEG and 7 auxiliary signals.")
        eeg = x_enc[:, :, :self.channel_input_count] if self.use_tdbrain_auxiliary else x_enc
        tokens = self._apply_assignment_graph_residual(self.channel_encoder(eeg))
        self._last_functional_module_loss = self._functional_module_loss(tokens)
        if self.use_tdbrain_auxiliary:
            auxiliary = self.auxiliary_encoder(x_enc[:, :, self.channel_input_count:])
            tokens = tokens + self.get_auxiliary_gate() * auxiliary.unsqueeze(1)
        temporal = self.temporal_encoder(x_enc).mean(1)
        return self.projector(self._fuse_channel_temporal(tokens.mean(1), temporal))

    def _fuse_channel_temporal(self, channel, temporal):
        weight = self.channel_temporal_fusion_lambda
        weights = channel.new_tensor((weight, 1.0 - weight))
        self._last_channel_temporal_fusion_weights = weights.expand(channel.size(0), -1)
        return weight * channel + (1.0 - weight) * temporal

    def get_channel_temporal_fusion_weights(self):
        """Return detached [batch, 2] weights from the latest weighted fusion."""
        return self._last_channel_temporal_fusion_weights

    def get_auxiliary_gate(self):
        """Return the current scalar contribution of the auxiliary branch."""
        if self.auxiliary_broadcast_gate_logit is not None:
            return torch.sigmoid(self.auxiliary_broadcast_gate_logit)
        return None

    def _get_last_channel_assignment(self, channel_tokens):
        """Return the final [channels, regions] assignment from last layer."""
        encoder = self.channel_encoder[1]
        if not encoder.encoder_layers:
            raise RuntimeError("Channel-region attention requires at least one channel layer.")
        prior_attn = encoder.encoder_layers[-1].prior_attn
        if prior_attn is None or not hasattr(prior_attn, "get_assignment"):
            raise RuntimeError(
                "Channel-region attention requires a matrix-guided spatial module "
                "with get_assignment()."
            )
        assignment = prior_attn.get_assignment(channel_tokens)
        return assignment.to(device=channel_tokens.device, dtype=channel_tokens.dtype)

    def get_assignment_graph_residual_gate(self):
        """Return the assignment-derived channel graph residual gate."""
        if self.assignment_graph_residual is None:
            return None
        return self.assignment_graph_residual.get_gate()

    def get_functional_module_loss(self):
        """Return latest EEG functional-module compactness/separation loss."""
        if self._last_functional_module_loss is None:
            return None
        return self._last_functional_module_loss

    def _apply_assignment_graph_residual(self, channel_tokens):
        assignment = self._get_last_channel_assignment(channel_tokens)
        return self.assignment_graph_residual(channel_tokens, assignment)

    def _functional_module_loss(self, channel_tokens):
        if channel_tokens is None:
            return None
        if channel_tokens.size(1) != self.functional_region_mask.size(1):
            raise ValueError(
                "Functional-module constraint expected "
                f"{self.functional_region_mask.size(1)} EEG channel tokens, "
                f"but received {channel_tokens.size(1)}."
            )

        region_mask = self.functional_region_mask.to(
            device=channel_tokens.device,
            dtype=channel_tokens.dtype,
        )
        token_norm = F.normalize(channel_tokens, dim=-1)
        region_mass = region_mask.sum(dim=-1).clamp_min(1.0)
        region_centers = torch.einsum(
            "rc,bcd->brd", region_mask, token_norm
        ) / region_mass.view(1, -1, 1)
        region_centers = F.normalize(region_centers, dim=-1)

        token_to_center = torch.einsum("bcd,brd->bcr", token_norm, region_centers)
        intra_distance = 1.0 - token_to_center
        intra_loss = (
            intra_distance * region_mask.t().unsqueeze(0)
        ).sum() / region_mask.sum().clamp_min(1.0) / channel_tokens.size(0)

        center_similarity = torch.matmul(
            region_centers, region_centers.transpose(1, 2)
        )
        eye = torch.eye(
            center_similarity.size(-1),
            device=center_similarity.device,
            dtype=torch.bool,
        ).unsqueeze(0)
        inter_similarity = center_similarity.masked_fill(eye, 0.0)
        inter_loss = inter_similarity.pow(2).sum() / (
            channel_tokens.size(0)
            * center_similarity.size(1)
            * (center_similarity.size(1) - 1)
        )

        return intra_loss + inter_loss


class AssignmentGraphResidual(nn.Module):
    """Residual channel graph propagation from learned spatial assignments."""

    def __init__(self, d_model, dropout, gate_init_logit=-2.0):
        super().__init__()
        self.channel_norm = nn.LayerNorm(d_model)
        self.graph_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.output_dropout = nn.Dropout(dropout)
        self.gate_logit = nn.Parameter(torch.tensor(float(gate_init_logit)))

    def get_gate(self):
        return torch.sigmoid(self.gate_logit)

    def forward(self, channel_tokens, assignment):
        if assignment.dim() != 2:
            raise ValueError(
                f"assignment must have shape [channels, regions], got {assignment.shape}."
            )
        if assignment.size(0) != channel_tokens.size(1):
            raise ValueError(
                f"assignment has {assignment.size(0)} channels but channel tokens "
                f"have length {channel_tokens.size(1)}."
            )

        assignment = assignment / assignment.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        graph = torch.matmul(assignment, assignment.transpose(0, 1))
        graph = graph / graph.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        graph_context = torch.einsum(
            "ij,bjd->bid", graph, self.channel_norm(channel_tokens)
        )
        graph_context = self.output_dropout(self.graph_proj(graph_context))
        return channel_tokens + self.get_gate() * graph_context


class AuxiliarySTAIREncoder(nn.Module):
    """STAIR branch for non-brain auxiliary signal tokens."""

    def __init__(self, configs, num_aux_channels, num_layers):
        super().__init__()
        self.num_aux_channels = num_aux_channels
        self.value_projection = nn.Linear(configs.seq_len, configs.d_model)
        self.signal_embedding = nn.Parameter(
            torch.empty(1, num_aux_channels, configs.d_model)
        )
        nn.init.normal_(self.signal_embedding, mean=0.0, std=0.02)
        self.input_norm = nn.LayerNorm(configs.d_model)
        self.input_dropout = nn.Dropout(configs.dropout)

        aux_configs = deepcopy(configs)
        aux_configs.enc_in = num_aux_channels
        aux_configs.num_auxiliary_groups = NUM_AUXILIARY_GROUPS
        self.encoder = Encoder([
            EncoderLayer(aux_configs, branch="auxiliary")
            for _ in range(num_layers)
        ])

    def forward(self, x, return_tokens=False):
        # x: [batch, time, A] -> A auxiliary tokens modelled by auxiliary STAIR.
        if x.size(-1) != self.num_aux_channels:
            raise ValueError(
                f"AuxiliarySTAIREncoder expected {self.num_aux_channels} "
                f"signals, but received {x.size(-1)}."
            )
        tokens = x.transpose(1, 2)
        tokens = self.value_projection(tokens) + self.signal_embedding
        tokens = self.input_dropout(self.input_norm(tokens))
        tokens = self.encoder(tokens)
        if return_tokens:
            return tokens
        return tokens.mean(dim=1)


class Aug_Channel_Embedding(nn.Module):
    def __init__(self,configs):
        super().__init__()
        aug_idxs = configs.augmentations.split(",")
        self.augmentation = nn.ModuleList(
            [get_augmentation(aug) for aug in aug_idxs]
        )
        self.Channel_Embedding =nn.Linear(configs.seq_len, configs.d_model)
        self.pos_emb = PositionalEmbedding(d_model=configs.seq_len)

    def forward(self, x):  # (batch_size, seq_len, enc_in)
        x = x.transpose(1,2)  # (batch_size, enc_in, seq_len)
        aug_idx = random.randint(0, len(self.augmentation) - 1)
        x_aug = self.augmentation[aug_idx](x)
        x_aug=x_aug+self.pos_emb(x_aug)
        return self.Channel_Embedding(x_aug)
    
class Aug_Temporal_Embedding(nn.Module):
    def __init__(self,configs):
        super().__init__()
        self.patch_len = configs.patch_len
        aug_idxs = configs.augmentations.split(",")
        self.augmentation = nn.ModuleList(
            [get_augmentation(aug) for aug in aug_idxs]
        )
        self.Temporal_Embedding =CrossChannelPatching(configs) if self.patch_len >1 else nn.Linear(configs.enc_in, configs.d_model)
        self.pos_emb = PositionalEmbedding(d_model=configs.seq_len)

    def forward(self, x):  # (batch_size, seq_len, enc_in)
        x = x.transpose(1,2)  # (batch_size, enc_in, seq_len)
        aug_idx = random.randint(0, len(self.augmentation) - 1)
        x_aug = self.augmentation[aug_idx](x)
        x_aug=x_aug+self.pos_emb(x_aug)
        if self.patch_len ==1: x_aug=x_aug.transpose(1,2)
        return self.Temporal_Embedding(x_aug)

class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEmbedding, self).__init__()
        # Compute the positional encodings once in log space.
        pe = torch.zeros(max_len, d_model).float()
        pe.require_grad = True

        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (
            torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)
        ).exp()

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return self.pe[:, : x.size(1)]
    
class CrossChannelPatching(nn.Module):
    def __init__(self, configs):
        super().__init__()
        patch_len=configs.patch_len
        stride = configs.patch_len
        self.tokenConv = nn.Conv2d(
            in_channels=1,
            out_channels=configs.d_model,
            kernel_size=(configs.enc_in, patch_len),
            stride=(1, stride),
            padding=0,
            padding_mode="circular",
            bias=False,
        )
        self.padding = nn.ReplicationPad1d((0, stride))
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_in", nonlinearity="leaky_relu"
                )

    def forward(self, x):
        x=self.padding(x).unsqueeze(1)
        x = self.tokenConv(x).squeeze(2).transpose(1, 2)
        return x
