import torch
import torch.nn.functional as F
from pathlib import Path

from encoder import features
from evaluation import H1Seminorm, L2Norm, ml_errors
from model import Model, d_t
from utilize import test_datasets, train_datasets


# One 3-hour frame per step. Change these to match the NetCDF files in datasets/.
TRAIN = (2022, 1, 2025, 12)
# Held-out month for evaluate(). None scores the end of the training series instead.
EVAL = None
EVAL_STEPS = 40


def rms(value):
    return value.detach().float().pow(2).mean().sqrt().clamp_min(1e-3)


def read_data(start_year, start_month, end_year, end_month, split="train"):
    """Load ERA5 wind and meteorology with EAC4 PM2.5, already in model units.

    PM2.5 is μg/m³, ssrd is W/m², and each frame is one 3-hour step.
    A sample is frame t; the target is frame t+1, so len(data) is n_frames - 1.
    """
    loader = train_datasets if split == "train" else test_datasets
    data = loader(start_year, start_month, end_year, end_month)
    conc = data.pm2p5
    print(
        f"{split} {start_year}-{start_month:02d} .. {end_year}-{end_month:02d}  "
        f"frames {conc.shape[0]}  steps {len(data)}  grid {tuple(conc.shape[1:])}  "
        f"pm2.5 [{float(conc.min()):.2f}, {float(conc.max()):.2f}] ug/m3",
        flush=True,
    )
    return data


def build_model(data, device):
    """Put the network on device and leave the time series in system RAM.

    One 3-hour frame is copied onto the network device inside Model._frame.
    The 2022–2025 series is about 10 GB, which does not fit in an 8 GB GPU.
    """
    return Model(*data(), SUPG=True).to(device)


def mass_weights(net):
    """Cell area divided by the surface area of the Earth. Sums to 1."""
    return net.mass / net.mass.sum()


def prediction_loss(pred, target, weight, net):
    """Area-weighted Smooth L1, plus a penalty that keeps the three scales >= 0.

    Smooth L1 is quadratic for errors under 1 μg/m³ and linear past that, so a
    smoke plume does not dominate the step. The area weight stops polar cells,
    which are small, from counting the same as equatorial cells.

    source_scale, lambda_scale, and k_scale multiply the encoder outputs.
    A negative scale flips the sign of that field, so the penalty is the mean
    square of the negative part. It is zero as long as every scale stays >= 0.
    """
    error = F.smooth_l1_loss(pred, target, reduction="none", beta=1.0)
    data_loss = (error * weight).sum()
    scales = torch.cat((
        net.source.source_scale.reshape(-1),
        net.source.lambda_scale.reshape(-1),
        net.diffusivity.k_scale.reshape(-1),
    ))
    penalty = scales.clamp(max=0).square().mean()
    return data_loss + penalty, penalty


SCORE_KEYS = ("l2", "h1", "rmse", "nmb", "r2")


def step_scores(pred, target, l2_metric, h1_metric):
    """L2, H1 seminorm, RMSE, NMB, and R² for one forecast frame."""
    pred = pred.detach()
    target = target.detach().to(dtype=pred.dtype, device=pred.device)
    return {
        "l2": l2_metric.l2_error(pred, target),
        "h1": h1_metric.h1_error(pred, target),
        "rmse": ml_errors.rmse(pred, target),
        "nmb": ml_errors.nmb(pred, target),
        "r2": ml_errors.r2(pred, target),
    }


def _zero_scores(device):
    return {key: torch.zeros((), device=device, dtype=torch.float64) for key in SCORE_KEYS}


def _add_scores(total, scores):
    for key in SCORE_KEYS:
        total[key] = total[key] + scores[key]


def _mean_scores(total, steps):
    return {key: total[key] / steps for key in SCORE_KEYS}


def _format_scores(metrics):
    return (
        f"l2 {float(metrics['l2']):.6e}  "
        f"h1 {float(metrics['h1']):.6e}  "
        f"rmse {float(metrics['rmse']):.4f}  "
        f"nmb {float(metrics['nmb']):.2f}%  "
        f"r2 {float(metrics['r2']):.4f}"
    )


@torch.no_grad()
def evaluate(net, steps=EVAL_STEPS, start=0):
    """Mean one-step scores on the fields stored in net.

    Each step advances the observed concentration by 3 hours and compares
    it with the next frame. L2 and the H1 seminorm are field norms. RMSE,
    NMB, and R² are the pointwise scores from ml_errors.
    """
    nstep = net.pm2p5.shape[0] - 1
    if start < 0 or start >= nstep:
        raise IndexError(start)
    steps = min(int(steps), nstep - start)
    was_training = net.training
    net.eval()
    l2_metric = L2Norm(net)
    h1_metric = H1Seminorm(net)
    total = _zero_scores(net.pm2p5.device)
    for t in range(start, start + steps):
        pred = net.C_predict(d_t, t)
        target = net.pm2p5[t + 1].to(device=pred.device, dtype=pred.dtype, non_blocking=True)
        _add_scores(total, step_scores(pred, target, l2_metric, h1_metric))
    if was_training:
        net.train()
    metrics = _mean_scores(total, steps)
    metrics["start"] = start
    metrics["steps"] = steps
    return metrics


def evaluate_months(state, months, device, steps=EVAL_STEPS):
    """Score a saved model on a month range that is not the training series."""
    data = read_data(*months, split="eval")
    net = build_model(data, device)
    net.load_state_dict(state)
    metrics = evaluate(net, steps=steps, start=0)
    del data, net
    return metrics


def learning_rates(net):
    """Pick scale step sizes from the first frame.

    Adam's first update is about one learning rate. These caps keep a single
    step from moving concentration or K by more than a few percent.
    """
    with torch.no_grad():
        src = net.source
        y = src.encoder(features(
            net.blh[0], net.t2m[0], net.d2m[0], net.ssrd[0], net.wind[0], net.lsm
        ).to(src.encoder[0].weight))
        y_L, y_lam = y.unbind(-1)
        opened = torch.sigmoid(y_L.new_tensor(-src.raw_bias))
        source_lr = min(0.05 / float(rms(opened * y_L)), 1e-2)
        lam_sens = net.pm2p5[0].to(y_lam) * src.max_removal * opened * (1.0 - opened) * y_lam
        lambda_lr = min(0.05 / float(rms(lam_sens)), 1e-2)
        diff_y = net.diffusivity.encoder(features(
            net.blh[0], net.t2m[0], net.d2m[0], net.ssrd[0], net.wind[0], net.lsm
        ).to(net.diffusivity.encoder[0].weight)).squeeze(-1)
        k_lr = min(0.01 / float(rms(diff_y)), 1e-3)
    return source_lr, lambda_lr, k_lr


def train(net, opt):
    weight = mass_weights(net)
    nstep = net.pm2p5.shape[0] - 1
    encoder_params = list(net.source.encoder.parameters()) + list(net.diffusivity.encoder.parameters())
    l2_metric = L2Norm(net)
    h1_metric = H1Seminorm(net)
    net.train()
    total = _zero_scores(net.pm2p5.device)
    total_loss = 0.0
    total_penalty = 0.0
    for t in range(nstep):
        pred = net.C_predict(d_t, t)
        target = net.pm2p5[t + 1].to(device=pred.device, dtype=pred.dtype, non_blocking=True)
        loss, penalty = prediction_loss(pred, target, weight, net)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite loss at step {t}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [net.source.source_scale, net.source.lambda_scale, net.diffusivity.k_scale, *encoder_params],
            1.0,
        )
        opt.step()

        _add_scores(total, step_scores(pred, target, l2_metric, h1_metric))
        total_loss += float(loss.detach())
        total_penalty += float(penalty.detach())
        if t % 50 == 0 or t + 1 == nstep:
            print(
                f"step {t:4d}  loss {total_loss / (t + 1):.4f}  "
                f"neg {total_penalty / (t + 1):.4f}  "
                f"{_format_scores(_mean_scores(total, t + 1))}",
                flush=True,
            )
    return nstep


def report_scales(net):
    ncell = net.source.source_scale.numel()
    source_changed = int((net.source.source_scale.detach() != 0).sum())
    lambda_changed = int((net.source.lambda_scale.detach() != 0).sum())
    k_changed = int((net.diffusivity.k_scale.detach() != 0).sum())
    print(
        f"updated source {source_changed}/{ncell}  "
        f"lambda {lambda_changed}/{ncell}  "
        f"K {k_changed}/{ncell}",
        flush=True,
    )


def report_eval(metrics, label):
    print(
        f"{label}  steps {metrics['start']}..{metrics['start'] + metrics['steps'] - 1}  "
        f"{_format_scores(metrics)}",
        flush=True,
    )


def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = read_data(*TRAIN, split="train")
    net = build_model(data, device)
    del data

    source_lr, lambda_lr, k_lr = learning_rates(net)
    encoder_params = list(net.source.encoder.parameters()) + list(net.diffusivity.encoder.parameters())
    opt = torch.optim.Adam([
        {"params": [net.source.source_scale], "lr": source_lr},
        {"params": [net.source.lambda_scale], "lr": lambda_lr},
        {"params": [net.diffusivity.k_scale], "lr": k_lr},
        {"params": encoder_params, "lr": 1e-5},
    ])
    nstep = net.pm2p5.shape[0] - 1
    print(
        f"device {device}  steps {nstep}  "
        f"source_lr {source_lr:.3e}  lambda_lr {lambda_lr:.3e}  k_lr {k_lr:.3e}",
        flush=True,
    )

    train(net, opt)
    report_scales(net)

    if EVAL is None:
        start = max(nstep - EVAL_STEPS, 0)
        report_eval(evaluate(net, steps=EVAL_STEPS, start=start), "eval train-tail")
    else:
        report_eval(evaluate_months(net.state_dict(), EVAL, device), "eval held-out")

    ckpt = Path(__file__).with_name("checkpoint.pt")
    torch.save({"model": net.state_dict(), "months": TRAIN}, ckpt)
    print(f"saved {ckpt}", flush=True)
    return net


if __name__ == "__main__":
    main()
