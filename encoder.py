import torch
from torch import nn


def mlp(in_features, out_features, width=256, hidden_layers=3):
    layers = []
    size = in_features
    for _ in range(hidden_layers):
        layers.extend((nn.Linear(size, width), nn.SiLU()))
        size = width
    layers.append(nn.Linear(size, out_features))
    return nn.Sequential(*layers)


def features(blh, t2m, d2m, ssrd, wind, lsm):
    return torch.stack((blh, t2m, d2m, ssrd, wind, lsm), dim=-1)


def register_feature_norm(module):
    """Identity normalization until training stats are copied in."""
    module.register_buffer("feature_mean", torch.zeros(6))
    module.register_buffer("feature_std", torch.ones(6))


def apply_norm(module, x):
    return (x - module.feature_mean) / module.feature_std.clamp_min(1e-6)


def training_feature_stats(net):
    """Mean and standard deviation of the six network inputs on net's series."""
    means, stds = [], []
    for name in ("blh", "t2m", "d2m", "ssrd", "wind"):
        field = getattr(net, name).detach().float()
        means.append(field.mean())
        stds.append(field.std(unbiased=False))
    lsm = net.lsm.detach().float()
    means.append(lsm.mean())
    stds.append(lsm.std(unbiased=False))
    return torch.stack(means), torch.stack(stds)


def set_feature_stats(net, mean, std):
    """Store one training-period normalization on both encoders."""
    mean = mean.detach().to(dtype=torch.float32).reshape(6)
    std = std.detach().to(dtype=torch.float32).reshape(6).clamp_min(1e-6)
    for module in (net.source, net.diffusivity):
        module.feature_mean.copy_(mean.to(module.feature_mean.device))
        module.feature_std.copy_(std.to(module.feature_std.device))


class SourceSink(nn.Module):
    def __init__(self, source_scale=None, lambda_scale=None):
        super().__init__()
        if source_scale is None:
            source_scale = torch.zeros(241, 480)
        if not isinstance(source_scale, nn.Parameter):
            source_scale = nn.Parameter(torch.as_tensor(source_scale, dtype=torch.float32).detach().clone())
        self.source_scale = source_scale
        if lambda_scale is None:
            lambda_scale = torch.zeros(241, 480)
        if not isinstance(lambda_scale, nn.Parameter):
            lambda_scale = nn.Parameter(torch.as_tensor(lambda_scale, dtype=torch.float32).detach().clone())
        self.lambda_scale = lambda_scale
        self.step = 10800.0
        self.raw_bias = 4.0
        self.max_removal = 0.5
        self.encoder = mlp(6, 2)
        register_feature_norm(self)

    def forward(self, pm2p5, blh, t2m, d2m, ssrd, wind, lsm):
        x = features(blh, t2m, d2m, ssrd, wind, lsm)
        x = apply_norm(self, x.to(self.encoder[0].weight))
        y_L, y_lam = self.encoder(x).unbind(-1)
        # L is μg/m³/s. The shift keeps a fresh run near zero. λ stays
        # below half a step, so explicit removal cannot cross zero by itself.
        raw_L = self.source_scale * y_L - self.raw_bias
        raw_lam = self.lambda_scale * y_lam - self.raw_bias
        L = torch.nn.functional.softplus(raw_L) / self.step
        lam = torch.sigmoid(raw_lam) * (self.max_removal / self.step)
        return L - lam * pm2p5


class Diffusivity(nn.Module):
    def __init__(self, k_scale=None):
        super().__init__()
        if k_scale is None:
            k_scale = torch.zeros(241, 480)
        if not isinstance(k_scale, nn.Parameter):
            k_scale = nn.Parameter(torch.as_tensor(k_scale, dtype=torch.float32).detach().clone())
        self.k_scale = k_scale
        self.encoder = mlp(6, 1)
        register_feature_norm(self)

    def forward(self, blh, t2m, d2m, ssrd, wind, lsm):
        x = features(blh, t2m, d2m, ssrd, wind, lsm)
        x = apply_norm(self, x.to(self.encoder[0].weight))
        return torch.nn.functional.softplus(self.k_scale * self.encoder(x).squeeze(-1))
