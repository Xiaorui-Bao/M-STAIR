import torch
import torch.nn as nn
import torch.nn.functional as F



NUM_AUXILIARY_GROUPS = 5

# TDBrain keeps all 33 input signals. We describe them as five functional EEG
# brain regions plus one non-brain auxiliary group. Matrix-guided aggregation uses only
# the five EEG groups; the auxiliary group is handled by an independent
# auxiliary STAIR branch in models/M_STAIR.py.
TDBRAIN_CHANNELS_33 = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8",
    "FC3", "FCz", "FC4", "T7", "C3", "Cz", "C4", "T8",
    "CP3", "CPz", "CP4", "P7", "P3", "Pz", "P4", "P8",
    "O1", "Oz", "O2", "VPVA", "VNVB", "HPHL", "HNHR",
    "Erbs", "OrbOcc", "Mass",
]
TDBRAIN_EEG_CHANNEL_COUNT = 26

TDBRAIN_GROUP_NAMES_6 = {
    0: "Prefrontal_Executive",
    1: "FrontoCentral_Motor",
    2: "Temporal_Cognitive",
    3: "Parietal_Attention_Sensorimotor",
    4: "Occipital_Visual",
    5: "Auxiliary_NonBrain",
}

TDBRAIN_FUNCTIONAL_5_PD = {
    0: [0, 1, 3, 4, 5],                   # Prefrontal_Executive
    1: [7, 8, 9, 11, 12, 13],             # FrontoCentral_Motor
    2: [2, 6, 10, 14],                    # Temporal_Cognitive
    3: [15, 16, 17, 18, 19, 20, 21, 22], # Parietal_Attention_Sensorimotor
    4: [23, 24, 25],                      # Occipital_Visual
}

TDBRAIN_AUXILIARY_INDICES = [26, 27, 28, 29, 30, 31, 32]

TDBRAIN_GROUP_INDICES_6 = {
    **TDBRAIN_FUNCTIONAL_5_PD,
    5: TDBRAIN_AUXILIARY_INDICES,
}

# Canonical 63-channel montage used by ds004584 and ds004574 after
# preprocessing. The majority montage substitutes Iz/I1/I2 for FT9/PO3/PO4.
EEG_CHANNELS_63 = [
    "Fp1", "Fz", "F3", "F7", "Iz", "FC5", "FC1", "C3", "T7", "TP9",
    "CP5", "CP1", "P3", "P7", "O1", "Oz", "O2", "P4", "P8", "TP10",
    "CP6", "CP2", "Cz", "C4", "T8", "FT10", "FC6", "FC2", "F4", "F8",
    "Fp2", "AF7", "AF3", "AFz", "F1", "F5", "FT7", "FC3", "C1", "C5",
    "TP7", "CP3", "P1", "P5", "PO7", "I1", "POz", "I2", "PO8", "P6",
    "P2", "CPz", "CP4", "TP8", "C6", "C2", "FC4", "FT8", "F6", "AF8",
    "AF4", "F2", "FCz",
]

FUNCTIONAL_REGIONS_63_NAMES = {
    0: ["Fp1", "Fp2", "AF7", "AF3", "AFz", "AF4", "AF8"],
    1: [
        "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8",
        "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6",
        "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    ],
    2: ["Iz", "FT7", "T7", "TP9", "TP7", "TP8", "TP10", "T8", "FT8", "FT10"],
    3: [
        "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6",
        "P7", "P5", "P3", "P1", "P2", "P4", "P6", "P8",
    ],
    4: ["PO7", "I1", "POz", "I2", "PO8", "O1", "Oz", "O2"],
}

FUNCTIONAL_REGION_INDICES_63 = {
    region_id: [EEG_CHANNELS_63.index(channel) for channel in channels]
    for region_id, channels in FUNCTIONAL_REGIONS_63_NAMES.items()
}

# ds007526: 60 scalp electrodes from the EGI recording after excluding
# EOG1--EOG4 and VREF. This order exactly matches preprocess_ds007526.py.
DS007526_CHANNELS_60 = [
    "F10", "AF4", "F2", "FCz", "Fp2", "Fz", "FC1", "AFz", "F1", "Fp1",
    "AF3", "F3", "F5", "FC5", "FC3", "C1", "F9", "F7", "FT7", "C3",
    "CP1", "C5", "T9", "T7", "TP7", "CP5", "P5", "P3", "TP9", "P7",
    "P1", "P9", "PO3", "Pz", "O1", "POz", "Oz", "PO4", "O2", "P2",
    "CP2", "P4", "P10", "P8", "P6", "CP6", "TP10", "TP8", "C6", "C4",
    "C2", "T8", "FC4", "FC2", "T10", "FT8", "FC6", "F8", "F6", "F4",
]

DS007526_FUNCTIONAL_REGIONS_5_NAMES = {
    0: ["Fp1", "Fp2", "AF3", "AF4", "AFz"],
    1: [
        "F9", "F10", "F7", "F8", "F5", "F6", "F3", "F4", "F1", "F2", "Fz",
        "FC5", "FC6", "FC3", "FC4", "FC1", "FC2", "FCz",
    ],
    2: ["FT7", "FT8", "T9", "T10", "T7", "T8", "C5", "C6", "C3", "C4", "C1", "C2"],
    3: [
        "TP9", "TP10", "TP7", "TP8", "CP5", "CP6", "CP1", "CP2",
        "P9", "P10", "P7", "P8", "P5", "P6", "P3", "P4", "P1", "P2", "Pz",
    ],
    4: ["PO3", "PO4", "POz", "O1", "O2", "Oz"],
}

DS007526_FUNCTIONAL_REGION_INDICES_5 = {
    region_id: [DS007526_CHANNELS_60.index(channel) for channel in channels]
    for region_id, channels in DS007526_FUNCTIONAL_REGIONS_5_NAMES.items()
}

# Temperature for the learnable channel-to-region assignment softmax.
# Lower values make assignments sharper; higher values make them smoother.
LEARNABLE_ASSIGNMENT_TEMPERATURE = 0.3


def validate_m_stair(config):
    if min(config.t_layer, config.v_layer) <= 0:
        raise ValueError("Both encoder depths must be positive.")
    if getattr(config, "temporal_conv_kernel_size", 3) not in (3, 5, 7):
        raise ValueError("Temporal kernel size must be 3, 5 or 7.")
    if getattr(config, "channel_temporal_fusion_mode", "weighted") != "weighted":
        raise ValueError("M-STAIR uses weighted fusion.")


def get_temporal_token_count(configs):
    """Return the token length produced by Aug_Temporal_Embedding."""
    seq_len = int(configs.seq_len)
    patch_len = int(configs.patch_len)
    if seq_len <= 0 or patch_len <= 0:
        raise ValueError("seq_len and patch_len must both be positive.")
    if patch_len == 1:
        return seq_len
    # CrossChannelPatching right-pads by one stride before applying a
    # kernel/stride equal to patch_len.
    return seq_len // patch_len + 1


class Encoder(nn.Module):
    def __init__(self, encoder_layers):
        super(Encoder, self).__init__()
        self.encoder_layers = nn.ModuleList(encoder_layers)

    def forward(self, x):
        for encoder_layer in self.encoder_layers:
            x = encoder_layer(x)
        return x


class EncoderLayer(nn.Module):
    def __init__(self, configs, branch):
        super().__init__()
        self.norm1 = nn.LayerNorm(configs.d_model)

        self.enc_in = getattr(configs, "enc_in", None)
        self.branch = branch
        self.prior_attn = None
        if branch == "temporal":
            self.attn = TemporalSTAIRBlock(
                d_model=configs.d_model,
                d_core=configs.d_model // 4,
                token_count=get_temporal_token_count(configs),
                kernel_size=getattr(configs, "temporal_conv_kernel_size", 3),
            )
        elif branch in ("channel", "auxiliary"):
            # Preserve checkpoint keys and the original initialization order.
            self.attn = GlobalCoTAR(configs.d_model, configs.d_model // 4)
        else:
            raise ValueError(f"Unknown encoder branch: {branch}")

        if branch == "auxiliary":
            self.prior_attn = AuxiliarySpatialSTAIR(
                d_model=configs.d_model,
                d_core=configs.d_model // 4,
                num_channels=self.enc_in,
                num_regions=getattr(configs, "num_auxiliary_groups", NUM_AUXILIARY_GROUPS),
            )
        elif branch == "channel":
            self.prior_attn = LearnableSpatialSTAIR(
                d_model=configs.d_model,
                d_core=configs.d_model // 4,
                num_channels=self.enc_in,
                num_regions=get_num_brain_regions(self.enc_in),
                temperature=getattr(configs, "learnable_prior_temperature", LEARNABLE_ASSIGNMENT_TEMPERATURE),
                init_std=getattr(configs, "assignment_init_std", 0.01),
            )
        self.norm2 = nn.LayerNorm(configs.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(configs.d_model, int(2 * configs.d_model)),
            nn.GELU(),
            nn.Dropout(configs.dropout),
            nn.Linear(int(2 * configs.d_model), configs.d_model),
            nn.Dropout(configs.dropout),
        )

    def forward(self, x):
        if self.branch == "temporal":
            x_att = self.attn(x)
        else:
            if x.size(1) != self.enc_in:
                raise ValueError(f"{self.branch} expected {self.enc_in} tokens.")
            x_att = self.prior_attn(x)

        x = self.norm1(x + x_att)
        x_ln = self.mlp(x)
        x = self.norm2(x + x_ln)
        return x


class GlobalCoTAR(nn.Module):
    """Centralized token aggregation primitive.

    This is the unchanged operation introduced as CoTAR in the TeCh baseline;
    the explicit attribution distinguishes inherited math from M-STAIR modules.
    """

    def __init__(self, d_model, d_core=64):
        super(GlobalCoTAR, self).__init__()
        self.lin1 = nn.Linear(d_model, d_model)
        self.lin2 = nn.Linear(d_model, d_core)
        self.lin3 = nn.Linear(d_model + d_core, d_model)
        self.lin4 = nn.Linear(d_model, d_model)

    def forward(self, x):
        B, N, D = x.shape

        core = F.gelu(self.lin1(x))
        core = self.lin2(core)

        weight = F.softmax(core, dim=1)
        core = torch.sum(core * weight, dim=1, keepdim=True).repeat(1, N, 1)

        core_cat = torch.cat([x, core], -1)
        core_cat = F.gelu(self.lin3(core_cat))
        core_cat = self.lin4(core_cat)
        out = core_cat

        return out


def build_temporal_window_relation(token_count, kernel_size):
    temporal_basis = torch.eye(token_count).unsqueeze(1)
    fixed_kernel = torch.ones(1, 1, kernel_size)
    relation = F.conv1d(temporal_basis, fixed_kernel, stride=1, padding=0).squeeze(1)
    member_pairs = relation.transpose(0, 1).nonzero(as_tuple=False)
    return relation, member_pairs[:, 1].view(token_count - kernel_size + 1, kernel_size)


class TemporalSTAIRBlock(nn.Module):
    """Fixed temporal grouping with learnable convolutional aggregation."""

    SUPPORTED_KERNEL_SIZES = (3, 5, 7)

    def __init__(self, d_model, d_core, token_count, kernel_size=3):
        super().__init__()
        if kernel_size not in self.SUPPORTED_KERNEL_SIZES:
            raise ValueError(
                "temporal_conv_kernel_size must be one of "
                f"{self.SUPPORTED_KERNEL_SIZES}, got {kernel_size}."
            )
        self.d_model = int(d_model)
        self.d_core = int(d_core)
        self.token_count = int(token_count)
        self.kernel_size = int(kernel_size)
        if self.token_count < self.kernel_size:
            raise ValueError(
                f"Temporal token count {self.token_count} is smaller than "
                f"temporal_conv_kernel_size={self.kernel_size}."
            )
        self.group_count = self.token_count - self.kernel_size + 1

        # Relation construction and feature aggregation are intentionally
        # separated. A fixed all-one convolution over the temporal identity
        # basis defines binary window membership M_tmp [P, G]. No learnable
        # parameter participates in this relation construction.
        relation, window_token_indices = build_temporal_window_relation(
            self.token_count, self.kernel_size
        )
        self.register_buffer(
            "temporal_relation_matrix", relation, persistent=False
        )

        # Derive each local group's K member indices directly from M_tmp.
        self.register_buffer(
            "window_token_indices", window_token_indices, persistent=False
        )

        # This learnable convolution now performs feature aggregation only.
        # It is applied independently to every matrix-defined K-token group.
        self.group_up = nn.Conv1d(
            in_channels=self.d_model,
            out_channels=self.d_model,
            kernel_size=self.kernel_size,
            stride=1,
            padding=0,
        )
        self.global_cotar = GlobalCoTAR(self.d_model, self.d_core)
        self.group_down = nn.ConvTranspose1d(
            in_channels=self.d_model,
            out_channels=self.d_model,
            kernel_size=self.kernel_size,
            stride=1,
            padding=0,
        )
        self.out_proj = nn.Linear(self.d_model, self.d_model)

    def num_groups(self, token_count):
        if token_count < self.kernel_size:
            raise ValueError(
                f"Temporal token count {token_count} is smaller than "
                f"temporal_conv_kernel_size={self.kernel_size}."
            )
        return token_count - self.kernel_size + 1

    def get_relation_matrix(self, x=None):
        relation = self.temporal_relation_matrix
        if x is not None:
            relation = relation.to(device=x.device, dtype=x.dtype)
        return relation

    def group_up_forward(self, x):
        if x.dim() != 3:
            raise ValueError(
                f"Temporal tokens must have shape [B,P,D], got {tuple(x.shape)}."
            )
        if x.size(-1) != self.d_model:
            raise ValueError(
                f"Temporal feature size {x.size(-1)} does not match "
                f"d_model={self.d_model}."
            )
        if x.size(1) != self.token_count:
            raise ValueError(
                f"TemporalSTAIRBlock expected {self.token_count} tokens, "
                f"but received {x.size(1)}."
            )
        expected_groups = self.num_groups(x.size(1))

        # M_tmp determines membership; the learned convolution aggregates the
        # selected K-token feature window into one group representation.
        windows = x[:, self.window_token_indices, :]  # [B, G, K, D]
        flat_windows = windows.reshape(
            x.size(0) * expected_groups,
            self.kernel_size,
            self.d_model,
        ).transpose(1, 2)
        groups = self.group_up(flat_windows).squeeze(-1)
        groups = groups.view(x.size(0), expected_groups, self.d_model)
        if groups.size(1) != expected_groups:
            raise RuntimeError(
                "Conv1d Group-Up produced an unexpected temporal length: "
                f"expected {expected_groups}, got {groups.size(1)}."
            )
        return groups

    def global_forward(self, groups):
        return self.global_cotar(groups)

    def group_down_forward(self, updated_groups, token_count):
        expected_groups = self.num_groups(token_count)
        if updated_groups.dim() != 3 or updated_groups.shape[1:] != (
            expected_groups,
            self.d_model,
        ):
            raise ValueError(
                "updated_groups must have shape [B,P-K+1,D] matching the "
                "configured convolutional hierarchy."
            )
        output = self.group_down(
            updated_groups.transpose(1, 2)
        ).transpose(1, 2)
        if output.size(1) != token_count:
            raise RuntimeError(
                "ConvTranspose1d Group-Down failed to restore the input token "
                f"length: expected {token_count}, got {output.size(1)}."
            )
        return output

    def forward(self, x):
        groups = self.group_up_forward(x)
        updated_groups = self.global_forward(groups)
        output = self.group_down_forward(updated_groups, token_count=x.size(1))
        return self.out_proj(output)


class AWCoTAR(nn.Module):
    """
    Centralized aggregation with matrix-derived token weights.

    The aggregation core computes a shared token over all
    tokens. Here, token_weights tells the aggregation which tokens belong more
    strongly to the current region.

    Args:
        x:             [B, N, D]
        token_weights: [N] or [B, N], values in [0, 1]

    Returns:
        out:           [B, N, D]
    """

    def __init__(self, d_model, d_core=64):
        super(AWCoTAR, self).__init__()
        self.lin1 = nn.Linear(d_model, d_model)
        self.lin2 = nn.Linear(d_model, d_core)
        self.lin3 = nn.Linear(d_model + d_core, d_model)
        self.lin4 = nn.Linear(d_model, d_model)

    def forward(self, x, token_weights):
        B, N, D = x.shape

        if token_weights.dim() == 1:
            token_weights = token_weights.view(1, N, 1).to(device=x.device, dtype=x.dtype)
        elif token_weights.dim() == 2:
            token_weights = token_weights.view(B, N, 1).to(device=x.device, dtype=x.dtype)
        else:
            raise ValueError("token_weights must have shape [N] or [B, N].")

        core = F.gelu(self.lin1(x))
        core = self.lin2(core)

        # Add log-prior to the aggregation logits. For hard masks, zero-weight
        # tokens are effectively removed from the softmax.
        log_w = torch.log(token_weights.clamp_min(1e-8))
        weight = F.softmax(core + log_w, dim=1)

        core = torch.sum(core * weight, dim=1, keepdim=True).repeat(1, N, 1)

        out = torch.cat([x, core], dim=-1)
        out = F.gelu(self.lin3(out))
        out = self.lin4(out)
        return out




def build_fixed_mask(num_channels):
    """
    Build the dataset-specific fixed prior.

    Expected channel order:
        Fp1, Fp2, F7, F3, Fz, F4, F8,
        T3/T7, C3, Cz, C4, T4/T8,
        T5/P7, P3, Pz, P4, T6/P8, O1, O2

    EEG-only TDBrain uses TDBRAIN_FUNCTIONAL_5_PD.

    Returns:
        mask: [num_regions, num_channels]
    """
    if num_channels in (TDBRAIN_EEG_CHANNEL_COUNT, len(TDBRAIN_CHANNELS_33)):
        region_indices = TDBRAIN_FUNCTIONAL_5_PD
    elif num_channels == len(EEG_CHANNELS_63):
        region_indices = FUNCTIONAL_REGION_INDICES_63
    elif num_channels == len(DS007526_CHANNELS_60):
        region_indices = DS007526_FUNCTIONAL_REGION_INDICES_5
    else:
        raise ValueError(
            "Hard priors support the 26-channel regional / "
            "33-channel input TDBrain layouts and the "
            "60-channel ds007526 and 63-channel resting EEG layouts. "
            f"Got num_channels={num_channels}."
        )

    masks = []
    covered_channels = []
    for region_id in range(len(region_indices)):
        idx = region_indices[region_id]
        m = torch.zeros(num_channels, dtype=torch.float32)
        m[idx] = 1.0
        masks.append(m)
        covered_channels.extend(idx)

    expected_channels = (
        list(range(TDBRAIN_EEG_CHANNEL_COUNT))
        if num_channels == len(TDBRAIN_CHANNELS_33)
        else list(range(num_channels))
    )
    if sorted(covered_channels) != expected_channels:
        raise ValueError(
            "The selected region definition must cover every regional EEG "
            "channel exactly once."
        )
    return torch.stack(masks, dim=0)  # [R, C]


def get_num_brain_regions(num_channels):
    """Return the dataset-specific number of region groups."""
    if num_channels in (TDBRAIN_EEG_CHANNEL_COUNT, len(TDBRAIN_CHANNELS_33)):
        return len(TDBRAIN_FUNCTIONAL_5_PD)
    if num_channels == len(EEG_CHANNELS_63):
        return len(FUNCTIONAL_REGION_INDICES_63)
    if num_channels == len(DS007526_CHANNELS_60):
        return len(DS007526_FUNCTIONAL_REGION_INDICES_5)
    raise ValueError(
        "Learnable prior supports the 26/33-channel TDBrain layouts, "
        "the 60-channel ds007526 layout, "
        "and the 63-channel resting EEG "
        f"layout, got num_channels={num_channels}."
    )


class MatrixGuidedSpatialAggregation(nn.Module):
    """
    Matrix-guided spatial aggregation and intermediate redistribution.

    Flow:
        channel tokens x [B, C, D]
          -> region-wise weighted aggregation
          -> region summaries [B, R, D]
          -> global aggregation across regions
          -> redistribute region context back to channels
    """

    def __init__(self, d_model, d_core, num_channels, num_regions):
        super().__init__()
        if num_channels is None:
            raise ValueError("num_channels/configs.enc_in is required for matrix-guided aggregation.")

        self.d_model = d_model
        self.d_core = d_core
        self.num_channels = num_channels
        self.num_regions = num_regions

        self.group_up = nn.ModuleList([
            AWCoTAR(d_model, d_core) for _ in range(num_regions)
        ])
        self.global_cotar = GlobalCoTAR(d_model, d_core)
        self.group_down = nn.ModuleList([
            AWCoTAR(d_model, d_core) for _ in range(num_regions)
        ])
        self.out_proj = nn.Linear(d_model, d_model)

    def get_assignment(self, x):
        """Return channel-to-region assignment A with shape [C, R]."""
        raise NotImplementedError

    @staticmethod
    def _row_normalize(A, eps=1e-6):
        return A / (A.sum(dim=-1, keepdim=True) + eps)

    def forward(self, x):
        B, C, D = x.shape
        if C != self.num_channels:
            raise ValueError(
                f"Input token number C={C} does not match num_channels={self.num_channels}."
            )

        A = self.get_assignment(x).to(device=x.device, dtype=x.dtype)  # [C, R]
        A = self._row_normalize(A)

        xs_up = []
        region_summaries = []

        for r in range(self.num_regions):
            w = A[:, r]  # [C]
            x_r = self.group_up[r](x, w)

            # Keep only the current region contribution before summarization.
            x_r = x_r * w.view(1, C, 1)
            xs_up.append(x_r)

            denom = w.sum().clamp_min(1e-6)
            region_summaries.append(x_r.sum(dim=1, keepdim=True) / denom)

        G = torch.cat(region_summaries, dim=1)  # [B, R, D]
        G = self.global_cotar(G)                # [B, R, D]

        xs_down = []
        for r in range(self.num_regions):
            w = A[:, r]
            g_r = G[:, r:r + 1, :].expand(-1, C, -1)
            x_r = self.group_down[r](xs_up[r] + g_r, w)
            x_r = x_r * w.view(1, C, 1)
            xs_down.append(x_r)

        out = torch.stack(xs_down, dim=0).sum(dim=0)  # [B, C, D]
        out = self.out_proj(out)
        return out


class LearnableChannelAssignment:
    """Share assignment initialization and computation across channel aggregators."""

    def _init_assignment(self, num_channels, num_regions, temperature, init_std):
        if temperature <= 0:
            raise ValueError(f"temperature must be positive, got {temperature}.")
        if init_std < 0:
            raise ValueError(f"init_std must be non-negative, got {init_std}.")

        self.temperature = temperature
        self.init_std = init_std
        self.assignment_logits = nn.Parameter(torch.zeros(num_channels, num_regions))
        # A very small perturbation breaks the exactly-uniform stationary point
        # without imposing the strong random partition produced by std=0.1.
        if init_std > 0:
            nn.init.normal_(self.assignment_logits, mean=0.0, std=init_std)

        active_mask = torch.ones(num_channels, 1, dtype=torch.float32)
        if num_channels == len(TDBRAIN_CHANNELS_33):
            active_mask[TDBRAIN_EEG_CHANNEL_COUNT:] = 0.0
        self.register_buffer("active_channel_mask", active_mask)

    def get_assignment(self, x):
        assignment = F.softmax(self.assignment_logits / self.temperature, dim=-1)
        return assignment * self.active_channel_mask


class LearnableSpatialSTAIR(LearnableChannelAssignment, MatrixGuidedSpatialAggregation):
    """Spatial STAIR with fully learnable channel-to-region assignment."""

    def __init__(
        self, d_model, d_core, num_channels, num_regions=5,
        temperature=0.2, init_std=0.01,
    ):
        super().__init__(
            d_model=d_model, d_core=d_core, num_channels=num_channels, num_regions=num_regions,
        )
        self._init_assignment(num_channels, num_regions, temperature, init_std)


class AuxiliarySpatialSTAIR(MatrixGuidedSpatialAggregation):
    """Prior-free fixed all-to-all auxiliary grouping.

    Every auxiliary signal contributes equally to every latent auxiliary group.
    The shared MatrixGuidedSpatialAggregation then performs:
        group_up -> latent group summary -> global aggregation -> group_down.
    """

    def __init__(self, d_model, d_core, num_channels, num_regions):
        super().__init__(
            d_model=d_model,
            d_core=d_core,
            num_channels=num_channels,
            num_regions=num_regions,
        )
        assignment = torch.ones(num_channels, num_regions, dtype=torch.float32)
        self.register_buffer("assignment", assignment)

    def get_assignment(self, x):
        return self.assignment
