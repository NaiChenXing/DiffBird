"""Image classifier training: ResNet backbones, long-tail losses, GroupDRO."""
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------
# models
# --------------------------------------------------------------------------

def build_model(arch="resnet18", num_classes=10, image_size=64, pretrained=False):
    import torchvision.models as tvm

    if pretrained:
        # build the backbone with its native 1000-class head, then swap the head
        m = tvm.resnet18(weights="IMAGENET1K_V1") if arch == "resnet18" \
            else tvm.resnet50(weights="IMAGENET1K_V1")
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif arch == "resnet18":
        m = tvm.resnet18(weights=None, num_classes=num_classes)
    elif arch == "resnet50":
        m = tvm.resnet50(weights=None, num_classes=num_classes)
    else:
        raise ValueError(arch)
    if image_size <= 64:
        # CIFAR-style stem: 3x3 stride-1 conv, no maxpool
        m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        m.maxpool = nn.Identity()
    return m


def make_transforms(image_size, train=True):
    from torchvision import transforms as T

    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    if train:
        return T.Compose([T.RandomCrop(image_size, padding=4),
                          T.RandomHorizontalFlip(),
                          T.ToTensor(),
                          T.Normalize(mean, std)])
    return T.Compose([T.Resize(image_size), T.CenterCrop(image_size), T.ToTensor(),
                      T.Normalize(mean, std)])


# --------------------------------------------------------------------------
# losses
# --------------------------------------------------------------------------

class GroupDROLoss(nn.Module):
    """Group DRO over a fixed set of groups (Sagawa et al., 2020)."""

    def __init__(self, num_groups, eta=0.01, device="cpu", num_real=None):
        super().__init__()
        self.num_real = int(num_real or num_groups)
        self.q = torch.ones(self.num_real, device=device) / self.num_real
        self.eta = eta
        self.device = device

    def forward(self, loss_per_sample, group):
        g = torch.as_tensor(group, device=self.device)
        nr = self.num_real
        losses = torch.zeros(nr, device=self.device)
        real_losses = torch.zeros(nr, device=self.device)
        for k in range(nr):
            m = (g % nr) == k
            if m.any():
                losses[k] = loss_per_sample[m].mean()
            mr = g == k
            real_losses[k] = (loss_per_sample[mr].mean() if mr.any() else losses[k])
        # the group weights are updated from REAL samples only; synthetic
        # samples still receive gradient but cannot dilute group statistics
        with torch.no_grad():
            self.q = self.q * torch.exp(self.eta * real_losses.detach())
            self.q = self.q / self.q.sum()
        return (self.q.detach() * losses).sum()


# --------------------------------------------------------------------------
# training loop
# --------------------------------------------------------------------------

def cosine_lr(step, total, base_lr, warmup=0.05):
    w = int(total * warmup)
    if step < w:
        return base_lr * (step + 1) / max(w, 1)
    p = (step - w) / max(total - w, 1)
    return base_lr * 0.5 * (1 + math.cos(math.pi * p))


def fit(model, train_loader, val_loader, cfg, device, num_groups=None):
    epochs = cfg.get("epochs", 60)
    lr = cfg.get("lr", 0.1)
    wd = cfg.get("wd", 5e-4)
    label_smooth = cfg.get("label_smoothing", 0.1)
    use_groupdro = cfg.get("groupdro", False)

    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9,
                          weight_decay=wd, nesterov=True)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    dro = (GroupDROLoss(num_groups, device=device,
                        num_real=cfg.get("num_real_groups")) if use_groupdro else None)
    total_steps = epochs * len(train_loader)
    step = 0
    history = []
    select_by = cfg.get("select_by", "acc")
    best = {"score": -1.0}

    for ep in range(epochs):
        model.train()
        t0 = time.time()
        tot, correct, loss_sum = 0, 0, 0.0
        for batch in train_loader:
            if len(batch) == 3:
                x, y, g = batch
                g = g.to(device, non_blocking=True)
            else:
                (x, y), g = batch, None
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            cur_lr = cosine_lr(step, total_steps, lr)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(x)
                ce = F.cross_entropy(logits, y, label_smoothing=label_smooth,
                                     reduction="none")
                if dro is not None and g is not None:
                    loss = dro(ce, g)
                else:
                    loss = ce.mean()

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            step += 1

            with torch.no_grad():
                pred = logits.argmax(1)
                correct += (pred == y).sum().item()
                tot += y.numel()
                loss_sum += loss.item() * y.numel()

        val = evaluate(model, val_loader, device, num_groups=num_groups)
        rec = {"epoch": ep + 1, "train_acc": correct / max(tot, 1),
               "train_loss": loss_sum / max(tot, 1), "val_acc": val["acc"],
               "sec": round(time.time() - t0, 1)}
        if num_groups:
            rec["val_worst_group"] = val["worst_group"]
        history.append(rec)
        score = (val["worst_group"]
                 if (select_by == "worst_group" and num_groups) else val["acc"])
        if (score, val["acc"]) > (best["score"], best.get("acc", -1.0)):
            best = {"score": score, "acc": val["acc"], "epoch": ep + 1,
                    "state": {k: v.detach().cpu() for k, v in model.state_dict().items()}}
        print(f"[train] ep {ep + 1}/{epochs} loss {rec['train_loss']:.3f} "
              f"train {rec['train_acc']:.3f} val {rec['val_acc']:.3f}", flush=True)

    if best.get("state") is not None:
        model.load_state_dict(best["state"])
    out = evaluate(model, val_loader, device, num_groups=num_groups)
    out["history"] = history
    out["best_epoch"] = best.get("epoch")
    if dro is not None:
        out["dro_q"] = dro.q.detach().cpu().tolist()
    return out


@torch.no_grad()
def evaluate(model, loader, device, num_groups=None, return_logits=False):
    model.eval()
    ys, ps, gs, confs = [], [], [], []
    for batch in loader:
        if len(batch) == 3:
            x, y, g = batch
            gs.append(g.numpy())
        else:
            x, y = batch
            g = None
        x = x.to(device)
        logits = model(x)
        prob = torch.softmax(logits.float(), dim=1)
        ps.append(logits.argmax(1).cpu().numpy())
        ys.append(y.numpy())
        confs.append(prob.max(1).values.cpu().numpy())
    y = np.concatenate(ys)
    p = np.concatenate(ps)
    res = {"acc": float((y == p).mean()),
           "per_class": per_class_acc(y, p),
           "n": int(len(y))}
    if gs:
        g = np.concatenate(gs)
        res.update(group_acc(y, p, g))
    if return_logits:
        res["y"], res["pred"], res["conf"] = y, p, np.concatenate(confs)
        if gs:
            res["group"] = np.concatenate(gs)
    return res


def per_class_acc(y, p):
    out = {}
    for c in np.unique(y):
        m = y == c
        out[int(c)] = float((p[m] == y[m]).mean())
    return out


def group_acc(y, p, g):
    groups = {}
    for k in np.unique(g):
        m = g == k
        groups[int(k)] = float((p[m] == y[m]).mean())
    accs = np.array(list(groups.values()))
    return {"groups": groups, "worst_group": float(accs.min()),
            "avg_group": float(accs.mean())}
