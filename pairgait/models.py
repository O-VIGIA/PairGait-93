"""Independent gait matchers for the PairGait-93 signal replacement study.

The spatial encoder and part heads adapt the OpenGait / EventGait design
(https://github.com/ShiqiYu/OpenGait, https://github.com/QUEAHREN/EventGait).
This implementation specializes the spatial network to two residual blocks,
keeps internal gaps, and supports matched temporal filters. It requires no
external training framework or pretrained weights.

Input layout is [batch, time, 3, 64, 64]. Standardize valid pixels with
training statistics before calling these functions. Use losses() for fitting
and encode() for retrieval. In particular, R has a frame-specific readout.
"""

import math
from collections import OrderedDict

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.resnet import BasicBlock


CHANNELS = 128
PARTS = 16
MAX_LAG = 31


class SpatialEncoder(nn.Module):
    """A 64 x 64 crop becomes 128 channels on a 16 x 16 grid."""

    def __init__(self):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(64)
        # Keep the conv1.conv key used by the training checkpoints.
        self.conv1 = nn.Sequential(OrderedDict(
            conv=nn.Conv2d(3, 64, 3, padding=1, bias=False)
        ))
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.layer1 = nn.Sequential(BasicBlock(64, 64))
        shortcut = nn.Sequential(nn.Conv2d(64, 128, 1, stride=2, bias=False),
                                 nn.BatchNorm2d(128))
        self.layer2 = nn.Sequential(BasicBlock(64, 128, stride=2, downsample=shortcut))

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        return self.layer2(self.layer1(x))


class StripeProjection(nn.Module):
    """One trainable projection per horizontal stripe."""

    def __init__(self):
        super().__init__()
        self.fc_bin = nn.Parameter(torch.empty(PARTS, CHANNELS, CHANNELS))
        nn.init.xavier_uniform_(self.fc_bin)

    def forward(self, parts):
        projected = parts.permute(2, 0, 1).contiguous().matmul(self.fc_bin)
        return projected.permute(1, 2, 0).contiguous()


class CosineClassifier(nn.Module):
    """Return the normalized neck features and class cosines for each stripe."""

    def __init__(self, classes):
        super().__init__()
        self.fc_bin = nn.Parameter(torch.empty(PARTS, CHANNELS, classes))
        nn.init.xavier_uniform_(self.fc_bin)
        self.bn1d = nn.BatchNorm1d(CHANNELS * PARTS)

    def forward(self, parts):
        neck = self.bn1d(parts.flatten(1)).view_as(parts)
        unit = F.normalize(neck.permute(2, 0, 1).contiguous(), dim=-1)
        logits = unit.matmul(F.normalize(self.fc_bin, dim=1))
        return unit.permute(1, 2, 0).contiguous(), logits.permute(1, 2, 0).contiguous()


class PartTemporal(nn.Module):
    """Three-tap depthwise convolution, shared across stripes."""

    def __init__(self):
        super().__init__()
        self.dw = nn.Conv1d(CHANNELS, CHANNELS, 3, padding=1, groups=CHANNELS, bias=False)
        self.pw = nn.Conv1d(CHANNELS, CHANNELS, 1, bias=False)
        self.norm = nn.LayerNorm(CHANNELS)

    def forward(self, x, mask):
        b, t, p, c = x.shape
        h = x.permute(0, 2, 3, 1).reshape(b * p, c, t)
        h = self.pw(F.gelu(self.dw(h))).reshape(b, p, c, t).permute(0, 3, 1, 2)
        return F.gelu(x + self.norm(h)) * mask[:, :, None, None]


class PartSet(nn.Module):
    """Position-independent control with a 65-dimensional hidden layer."""

    def __init__(self):
        super().__init__()
        self.down = nn.Linear(CHANNELS, 65, bias=False)
        self.up = nn.Linear(65, CHANNELS, bias=False)
        self.norm = nn.LayerNorm(CHANNELS)

    def forward(self, x, mask):
        h = self.up(F.gelu(self.down(x)))
        return F.gelu(x + self.norm(h)) * mask[:, :, None, None]


def linear_depthwise(x, mask, kernel):
    """Zero-extended cross-correlation. Columns index offsets -31, ..., +31."""
    b, t, p, c = x.shape
    safe = x.masked_fill(~mask[:, :, None, None], 0)
    flat = safe.permute(0, 2, 3, 1).reshape(b * p, c, t)
    filtered = F.conv1d(flat, kernel[:, None], padding=MAX_LAG, groups=c)
    return filtered.reshape(b, p, c, t).permute(0, 3, 1, 2)


class PartOscillatorySSM(nn.Module):
    """A truncated diagonal state space convolution with eight modes per channel.

    Both directions use the same decay rates and frequencies. Complex readout
    coefficients are direction-specific. The kernel is independent of the input.
    """

    def __init__(self, states=8):
        super().__init__()
        self.states = states
        decay = torch.logspace(math.log10(.02), math.log10(.30), states)
        omega_fraction = torch.linspace(.025, .95, states)
        self.raw_decay = nn.Parameter(torch.log(torch.expm1(decay - .001)).repeat(CHANNELS, 1))
        self.raw_frequency = nn.Parameter(torch.logit(omega_fraction).repeat(CHANNELS, 1))
        self.coefficients = nn.Parameter(torch.empty(2, CHANNELS, states, 2))
        nn.init.normal_(self.coefficients, std=.1)
        self.pw = nn.Linear(CHANNELS, CHANNELS, bias=False)
        self.norm = nn.LayerNorm(CHANNELS)

    def kernel(self):
        decay = F.softplus(self.raw_decay) + .001
        omega = math.pi * torch.sigmoid(self.raw_frequency)
        lag = torch.arange(MAX_LAG + 1, device=decay.device, dtype=decay.dtype)
        envelope = torch.exp(-decay[:, :, None] * lag)
        phase = omega[:, :, None] * lag
        cosine, sine = envelope * torch.cos(phase), envelope * torch.sin(phase)
        directional = (self.coefficients[:, :, :, 0, None] * cosine[None]
                       - self.coefficients[:, :, :, 1, None] * sine[None]).sum(2)
        past, future = directional / math.sqrt(self.states)
        zero = .5 * (past[:, :1] + future[:, :1])
        return torch.cat((past[:, 1:].flip(1), zero, future[:, 1:]), dim=1)

    def forward(self, x, mask):
        h = self.pw(F.gelu(linear_depthwise(x, mask, self.kernel())))
        return F.gelu(x + self.norm(h)).masked_fill(~mask[:, :, None, None], 0)


class PartFIR(nn.Module):
    """Free 63-tap control initialized from an SSM with the same seed."""

    def __init__(self, source):
        super().__init__()
        self.kernel = nn.Parameter(source.kernel().detach().clone())
        self.pw = source.pw
        self.norm = source.norm

    def forward(self, x, mask):
        h = self.pw(F.gelu(linear_depthwise(x, mask, self.kernel)))
        return F.gelu(x + self.norm(h)).masked_fill(~mask[:, :, None, None], 0)


def _check_window(frames, mask):
    if frames.ndim != 5 or tuple(frames.shape[2:]) != (3, 64, 64):
        raise ValueError("Expected [batch, time, 3, 64, 64] frames")
    if mask.dtype != torch.bool or mask.shape != frames.shape[:2]:
        raise ValueError("Expected a Boolean [batch, time] validity mask")
    if len(mask) == 0 or not mask.any(1).all():
        raise ValueError("Each sequence must contain a valid observation")


class GaitMatcher(nn.Module):
    """Independent part-based matcher. Construct via build_model for seeded runs."""

    def __init__(self, family, classes):
        super().__init__()
        self.family = family
        self.cnn = SpatialEncoder()
        # The experiment initializes the common backbone and heads first.
        # Preserve the original draw order even when replacing temporal blocks.
        self.temporal = nn.ModuleList([PartTemporal(), PartTemporal()])
        self.fc = StripeProjection()
        self.neck = CosineClassifier(classes)
        if family == "set":
            self.temporal = nn.ModuleList([PartSet(), PartSet()])
        elif family in ("ssm", "fir"):
            blocks = [PartOscillatorySSM(), PartOscillatorySSM()]
            if family == "fir":
                blocks = [PartFIR(block) for block in blocks]
            self.temporal = nn.ModuleList(blocks)
        elif family not in ("frame", "tcn"):
            raise ValueError("Unknown temporal family")

    def sequence(self, frames, mask):
        _check_window(frames, mask)
        # Invalid crops never reach the spatial batch normalization layers.
        features = self.cnn(frames[mask].contiguous())
        stripes = (features.mean(-1) + features.max(-1)[0]).permute(0, 2, 1)
        x = stripes.new_zeros(*mask.shape, PARTS, CHANNELS)
        x[mask] = stripes
        return x

    def forward(self, frames, mask):
        """Return class cosines [B, classes, 16] and unit descriptors [B, 2048]."""
        x = self.sequence(frames, mask)
        for block in self.temporal:
            x = block(x, mask)
        mean = x.sum(1) / mask.sum(1)[:, None, None]
        maximum = x.masked_fill(~mask[:, :, None, None], -float("inf")).max(1)[0]
        parts = self.fc((mean + maximum).permute(0, 2, 1).contiguous())
        neck, logits = self.neck(parts)
        embedding = neck if self.family == "frame" else parts
        return logits, F.normalize(F.normalize(embedding, dim=1).flatten(1), dim=1)


def build_model(arm, seed=20261020, classes=23):
    """Build a CPU model with the paper's initialization.

    R is the single-frame video matcher. B, D, E and V select the SSM for
    RGB sequences, signed differences, measured and simulated events.
    Explicit names such as fir_E, tcn_D and set_R support temporal controls.
    The caller supplies the corresponding signal and controls device placement.
    """
    if arm == "R":
        arm = "frame_R"
    elif arm in ("B", "D", "E", "V"):
        arm = "ssm_" + arm
    family, _, signal = arm.partition("_")
    if (arm not in ("frame_R", "set_R") and
            (family not in ("ssm", "fir", "tcn") or signal not in ("B", "D", "E", "V"))):
        raise ValueError("Expected R, B, D, E, V or a supported family_signal pair")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed + (10000 if family == "set" else 0))
        return GaitMatcher(family, classes)


def losses(model, frames, mask, labels):
    """Partwise cross entropy and batch-hard triplet terms, summed by the caller."""
    if model.family == "frame":
        _check_window(frames, mask)
        first = mask.long().argmax(1)
        frames = frames[torch.arange(len(mask), device=mask.device), first][:, None]
        mask = torch.ones_like(mask[:, :1])
    logits, embedding = model(frames, mask)
    ce = F.cross_entropy(logits * 16, labels[:, None].expand(-1, PARTS))
    distances = torch.cdist(embedding.float(), embedding.float(), p=2)
    equal = labels[:, None] == labels[None, :]
    positive = equal & ~torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    negative = ~equal
    if not (positive.any(dim=1) & negative.any(dim=1)).all():
        raise ValueError("Sample at least two identities with at least two views each")
    hardest_positive = distances.masked_fill(~positive, -float("inf")).max(1).values
    hardest_negative = distances.masked_fill(~negative, float("inf")).min(1).values
    return ce, F.relu(hardest_positive - hardest_negative + .2).mean()


@torch.no_grad()
def encode(model, frames, mask):
    """Return a unit descriptor per clip. Use model.eval() before calling."""
    if model.training:
        raise ValueError("Call model.eval() before retrieval")
    if model.family != "frame":
        return model(frames, mask)[1]
    _check_window(frames, mask)
    # The RGB anchor aggregates unit frame descriptors, without temporal mixing.
    vectors = []
    for chunk in frames[mask][:, None].split(64):
        valid = torch.ones(chunk.shape[:2], dtype=torch.bool, device=chunk.device)
        vectors.append(model(chunk, valid)[1])
    clips = torch.cat(vectors).split(mask.sum(1).tolist())
    return torch.stack([F.normalize(v.mean(0), dim=0) for v in clips])
