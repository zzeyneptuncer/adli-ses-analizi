"""Hafta 4-7: Hibrit çok görevli modelin eğitimi (Mixup + Tehdit Kaybı + TTA) ve değerlendirilmesi.

Kullanım:
    python -m src.train --epochs 35
    python -m src.train --eval-only
"""
from __future__ import annotations

import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, ConfusionMatrixDisplay
from torch import nn
from torch.utils.data import DataLoader

from . import config as C
from .dataset import SpectrogramDataset, compute_aux_stats, compute_norm_stats, load_split
from .model import ForensicAudioNet, StressSpecialistNet, calibrate_intensity_probs, threat_probs


@torch.no_grad()
def predict(model, loader, device, tta: bool = False, stress_bundle: dict | None = None):
    model.eval()
    s_net = None
    if stress_bundle is not None:
        s_net = stress_bundle["net"].eval()
        orig_m = torch.from_numpy(stress_bundle["orig_mean"]).to(device)
        orig_s = torch.from_numpy(stress_bundle["orig_std"]).to(device)
        sp_m = torch.from_numpy(stress_bundle["sp_mean"]).to(device)
        sp_s = torch.from_numpy(stress_bundle["sp_std"]).to(device)
        blend = float(stress_bundle["blend"])
    E, I, P_e, P_i = [], [], [], []
    shifts = (0, -8, 8) if tta else (0,)
    for x, aux, e, i in loader:
        x, aux = x.to(device), aux.to(device)
        aux_sp = ((aux * orig_s + orig_m) - sp_m) / sp_s if s_net is not None else None
        pe_sum, pi_sum, pi_sp_sum = 0.0, 0.0, 0.0
        for sh in shifts:
            xs = torch.roll(x, sh, dims=-1) if sh else x
            le, li = model(xs, aux)
            pe_sum = pe_sum + torch.softmax(le, 1)
            pi_sum = pi_sum + torch.softmax(li, 1)
            if s_net is not None:
                pi_sp_sum = pi_sp_sum + torch.softmax(s_net(xs, aux_sp), 1)
        pe = (pe_sum / len(shifts)).cpu()
        pi_raw = (pi_sum / len(shifts)).cpu()
        if s_net is not None:
            pi_raw = (1.0 - blend) * pi_raw + blend * (pi_sp_sum / len(shifts)).cpu()
        pi = calibrate_intensity_probs(pe, pi_raw)
        P_e.append(pe)
        P_i.append(pi)
        E.append(e); I.append(i)
    return torch.cat(E).numpy(), torch.cat(I).numpy(), torch.cat(P_e), torch.cat(P_i)


def metrics(e_true, i_true, p_e, p_i) -> dict:
    from .config import EMOTION_TO_THREAT, EMOTION_NAMES
    e_pred = p_e.argmax(1).numpy()
    i_pred = p_i.argmax(1).numpy()
    t_true = np.array([EMOTION_TO_THREAT[EMOTION_NAMES[k]] for k in e_true])
    t_pred = threat_probs(p_e).argmax(1).numpy()
    return {
        "emotion_acc": accuracy_score(e_true, e_pred),
        "emotion_f1": f1_score(e_true, e_pred, average="macro"),
        "threat_acc": accuracy_score(t_true, t_pred),
        "threat_f1": f1_score(t_true, t_pred, average="macro"),
        "intensity_acc": accuracy_score(i_true, i_pred),
        "intensity_f1": f1_score(i_true, i_pred, average="macro"),
        "_pred": (e_pred, i_pred, t_true, t_pred),
    }


def describe_split(train_actors, test_actors, n_test: int) -> dict:
    """Bölmenin konuşmacıdan bağımsız olup olmadığını etiketten değil, verinin kendisinden belirler."""
    tr, te = {int(a) for a in train_actors}, {int(a) for a in test_actors}
    return {"speaker_independent": tr.isdisjoint(te), "n_test": int(n_test), "test_actors": sorted(te),
            "shared_actors": sorted(tr & te)}


def save_confusions(e_true, i_true, m, out_dir):
    e_pred, i_pred, t_true, t_pred = m["_pred"]
    specs = [
        ("emotion", e_true, e_pred, [C.EMOTION_TR[e] for e in C.EMOTION_NAMES]),
        ("threat", t_true, t_pred, C.THREAT_LEVELS),
        ("intensity", i_true, i_pred, ["Normal", "Güçlü"]),
    ]
    for name, yt, yp, labels in specs:
        cm = confusion_matrix(yt, yp, labels=list(range(len(labels))), normalize="true")
        fig, ax = plt.subplots(figsize=(6 if len(labels) > 3 else 4, 5 if len(labels) > 3 else 3.5))
        ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, cmap="Blues", values_format=".2f",
                                                               colorbar=False)
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        ax.set_title(f"Karmaşıklık Matrisi – {name}")
        fig.tight_layout(); fig.savefig(out_dir / f"cm_{name}.png", dpi=150); plt.close(fig)


def save_condition_chart(results: dict, epoch: int, out_dir) -> None:
    cond_keys = ["test_clean", "test_noisy", "test_phone", "test_overall"]
    cond_labels = ["Temiz\n(clean)", "Gürültülü\n(noisy)", "Telefon Hattı\n(phone)", "Genel\n(overall)"]
    metric_specs = [
        ("emotion_acc", "Duygu Doğruluğu (8 Sınıf)"),
        ("threat_acc", "Tehdit Doğruluğu (3 Sınıf)"),
        ("intensity_f1", "Stres Yoğunluğu F1"),
    ]
    x_pos = np.arange(len(cond_keys))
    width = 0.25
    fig, ax = plt.subplots(figsize=(8.8, 4.3))
    for idx_m, (m_key, m_label) in enumerate(metric_specs):
        vals = [results[ck][m_key] * 100 for ck in cond_keys]
        bars = ax.bar(x_pos + (idx_m - 1) * width, vals, width, label=m_label)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.1f}%",
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x_pos); ax.set_xticklabels(cond_labels)
    ax.set_ylim(0, 108); ax.set_ylabel("Başarım (%)")
    ax.set_title(f"Adli Koşullara Göre Test Başarımı (En İyi Epoch: {epoch})")
    ax.legend(loc="lower right"); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "forensic_conditions.png", dpi=150)
    plt.close(fig)


def fit_audio(train_d: dict, val_d: dict, stats: tuple, *, seed: int = C.SEED, epochs: int = 35, batch_size: int = 128,
              lr: float = 2e-3, threat_weight: float = 0.7, intensity_weight: float = 1.0, mixup_alpha: float = 0.25,
              patience: int = 10, workers: int = 0, device: str = "cpu", resume: dict | None = None,
              verbose: bool = True) -> tuple[dict, list[dict]]:
    """Ses modelini eğitir, doğrulama skoru en iyi olan kayıt sözlüğünü ve epoch geçmişini döndürür.

    `stats` = (mel ortalama, mel std, prosodik ortalama, prosodik std); yalnızca eğitim verisinden hesaplanmalıdır.
    """
    torch.manual_seed(seed); np.random.seed(seed)
    mean, std, aux_mean, aux_std = stats
    aux_dim = int(aux_mean.shape[0])

    def dl(d, train):
        return DataLoader(SpectrogramDataset(d, mean, std, aux_mean, aux_std, train=train, seed=seed),
                          batch_size=batch_size, shuffle=train, num_workers=workers,
                          drop_last=train and len(d["X"]) > batch_size)

    train_loader, val_loader = dl(train_d, True), dl(val_d, False)
    counts_e = np.bincount(train_d["emotion"], minlength=len(C.EMOTION_NAMES)).astype(np.float32)
    w_e = torch.tensor(counts_e.sum() / (len(counts_e) * np.maximum(counts_e, 1)), device=device)
    counts_t = np.bincount(train_d["threat"], minlength=len(C.THREAT_LEVELS)).astype(np.float32)
    w_t = torch.tensor(counts_t.sum() / (len(counts_t) * np.maximum(counts_t, 1)), device=device)
    e_to_t = torch.tensor([C.EMOTION_TO_THREAT[n] for n in C.EMOTION_NAMES], device=device)
    ce_e = nn.CrossEntropyLoss(weight=w_e, label_smoothing=0.05)
    ce_i = nn.CrossEntropyLoss(label_smoothing=0.04)
    nll_t = nn.NLLLoss(weight=w_t)

    def task_loss(le, li, ey, iy):
        pt = threat_probs(torch.softmax(le, dim=1)).clamp_min(1e-6)
        return ce_e(le, ey) + threat_weight * nll_t(torch.log(pt), e_to_t[ey]) + intensity_weight * ce_i(li, iy)

    def score_of(m):
        return (m["emotion_f1"] + m["threat_acc"] + m["intensity_f1"]) / 3.0

    model = ForensicAudioNet(aux_dim=aux_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1.5e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=len(train_loader), pct_start=0.2)
    rng = np.random.default_rng(seed)
    history, best, best_ckpt, bad, offset = [], -1.0, resume, 0, 0
    if resume is not None:
        model.load_state_dict(resume["state_dict"])
        offset = int(resume.get("epoch", 0))
        best = score_of(metrics(*predict(model, val_loader, device, tta=False)))
        print(f"Devam edilen model (epoch {offset}): val skor={best:.4f}", flush=True)

    for epoch in range(1, epochs + 1):
        model.train(); t0 = time.time(); total = 0.0; n_seen = 0
        for x, aux, e, i in train_loader:
            x, aux, e, i = x.to(device), aux.to(device), e.to(device), i.to(device)
            if mixup_alpha > 0 and rng.random() < 0.5:
                lam = float(rng.beta(mixup_alpha, mixup_alpha))
                perm = torch.randperm(len(x), device=device)
                le, li = model(lam * x + (1.0 - lam) * x[perm], lam * aux + (1.0 - lam) * aux[perm])
                loss = lam * task_loss(le, li, e, i) + (1.0 - lam) * task_loss(le, li, e[perm], i[perm])
            else:
                le, li = model(x, aux)
                loss = task_loss(le, li, e, i)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step(); sched.step()
            total += loss.item() * len(x); n_seen += len(x)

        vm = metrics(*predict(model, val_loader, device, tta=False))
        cur_ep = offset + epoch
        history.append({"epoch": cur_ep, "train_loss": total / max(n_seen, 1),
                        **{k: v for k, v in vm.items() if not k.startswith("_")}})
        if verbose:
            print(f"[{cur_ep:02d}] kayıp={history[-1]['train_loss']:.3f} | "
                  f"val duygu acc={vm['emotion_acc']:.3f} (F1={vm['emotion_f1']:.3f}) | "
                  f"tehdit acc={vm['threat_acc']:.3f} | stres F1={vm['intensity_f1']:.3f} | "
                  f"{time.time()-t0:.1f}s", flush=True)
        if score_of(vm) > best:
            best, bad = score_of(vm), 0
            best_ckpt = {
                "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "mean": mean, "std": std, "aux_mean": aux_mean, "aux_std": aux_std, "aux_dim": aux_dim,
                "epoch": cur_ep, "seed": seed,
                "config": {"sample_rate": C.SAMPLE_RATE, "window_sec": C.WINDOW_SEC, "n_mels": C.N_MELS,
                           "prosodic_dim": aux_dim, "emotions": C.EMOTION_NAMES},
            }
        else:
            bad += 1
            if bad >= patience:
                if verbose:
                    print("Erken durdurma.", flush=True)
                break
    return best_ckpt, history


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--threat-weight", type=float, default=0.7)
    ap.add_argument("--intensity-weight", type=float, default=1.0)
    ap.add_argument("--mixup-alpha", type=float, default=0.25)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="Mevcut best_model.pt üzerinden ince ayar (fine-tune) yap")
    ap.add_argument("--speech-only-train", action="store_true", help="Eğitimde yalnızca konuşma (03-01-*) örneklerini kullan")
    ap.add_argument("--train-stress-specialist", action="store_true", help="Saf konuşma üzerinde enerji-duyarlı Senaryo B stres uzman ağını eğit")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(C.SEED); np.random.seed(C.SEED)
    if not torch.cuda.is_available():
        n_cpu = os.cpu_count() or 4
        torch.set_num_threads(min(6, max(1, n_cpu // 2 if n_cpu >= 8 else n_cpu)))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Cihaz: {device} (threads={torch.get_num_threads()})", flush=True)

    train_d = load_split(C.DATA_PROCESSED / "train.npz")
    val_d = load_split(C.DATA_PROCESSED / "val.npz")
    test_d = load_split(C.DATA_PROCESSED / "test.npz")
    mean, std = compute_norm_stats(train_d["X"])
    aux_mean, aux_std = (
        compute_aux_stats(train_d["aux"]) if "aux" in train_d
        else (np.zeros(C.PROSODIC_DIM, np.float32), np.ones(C.PROSODIC_DIM, np.float32))
    )
    if args.speech_only_train and "filename" in train_d:
        sp_mask = np.char.startswith(train_d["filename"].astype(str), "03-01-")
        train_d = {k: v[sp_mask] for k, v in train_d.items()}
        print(f"Konuşma odaklı ince ayar: {len(train_d['X'])} eğitim örneği seçildi.", flush=True)
    if args.resume and (C.MODELS_DIR / "best_model.pt").exists():
        _prev_stats = torch.load(C.MODELS_DIR / "best_model.pt", map_location="cpu", weights_only=False)
        mean, std = _prev_stats["mean"], _prev_stats["std"]
        aux_mean = _prev_stats.get("aux_mean", aux_mean)
        aux_std = _prev_stats.get("aux_std", aux_std)
    aux_dim = int(aux_mean.shape[0])

    def dl(d, train, variants=None):
        return DataLoader(
            SpectrogramDataset(d, mean, std, aux_mean, aux_std, train=train, variants=variants, seed=C.SEED),
            batch_size=args.batch_size, shuffle=train, num_workers=args.workers,
            drop_last=train and len(d["X"]) > args.batch_size,
        )


    C.MODELS_DIR.mkdir(parents=True, exist_ok=True); C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = C.MODELS_DIR / "best_model.pt"

    history = []

    if args.train_stress_specialist and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        mean_mt, std_mt = ckpt["mean"], ckpt["std"]
        sp_mask = np.char.startswith(train_d["filename"].astype(str), "03-01-")
        sp_train = {k: v[sp_mask] for k, v in train_d.items()}
        sp_aux_mean, sp_aux_std = compute_aux_stats(sp_train["aux"])
        print(f"Senaryo B Stres Uzmanı eğitiliyor ({len(sp_train['X'])} saf konuşma örneği)...", flush=True)

        sp_train_loader = DataLoader(
            SpectrogramDataset(sp_train, mean_mt, std_mt, sp_aux_mean, sp_aux_std, train=True, seed=C.SEED),
            batch_size=args.batch_size, shuffle=True, drop_last=True,
        )
        sp_val_loader = DataLoader(
            SpectrogramDataset(val_d, mean_mt, std_mt, sp_aux_mean, sp_aux_std, train=False, seed=C.SEED),
            batch_size=args.batch_size, shuffle=False,
        )
        s_net = StressSpecialistNet(aux_dim=aux_dim).to(device)
        s_opt = torch.optim.AdamW(s_net.parameters(), lr=args.lr, weight_decay=3e-3)
        s_sched = torch.optim.lr_scheduler.OneCycleLR(
            s_opt, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=len(sp_train_loader), pct_start=0.2
        )
        s_loss_fn = nn.CrossEntropyLoss(label_smoothing=0.04)
        best_s_f1, best_s_state = -1.0, None
        for ep in range(1, args.epochs + 1):
            s_net.train(); t0 = time.time(); tot = 0.0; n_s = 0
            for x, aux_s, _e, iy in sp_train_loader:
                x, aux_s, iy = x.to(device), aux_s.to(device), iy.to(device)
                logits = s_net(x, aux_s)
                loss = s_loss_fn(logits, iy)
                s_opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(s_net.parameters(), 2.0)
                s_opt.step(); s_sched.step()
                tot += loss.item() * len(x); n_s += len(x)
            s_net.eval()
            P_va, I_va = [], []
            with torch.no_grad():
                for x, aux_s, _e, iy in sp_val_loader:
                    P_va.append(torch.softmax(s_net(x.to(device), aux_s.to(device)), 1).cpu())
                    I_va.append(iy)
            p_va = torch.cat(P_va).numpy().argmax(1)
            i_va = torch.cat(I_va).numpy()
            vf1 = f1_score(i_va, p_va, average="macro")
            print(f"[StresUzmanı {ep:02d}/{args.epochs}] kayıp={tot/max(n_s,1):.3f} | val stres F1={vf1:.3f} | {time.time()-t0:.1f}s",
                  flush=True)
            if vf1 > best_s_f1:
                best_s_f1 = vf1
                best_s_state = {k: v.detach().cpu().clone() for k, v in s_net.state_dict().items()}

        s_net.load_state_dict(best_s_state)
        # Doğrulama (val) kümesi üzerinde en iyi topluluk ağırlığını (blend) seç
        mt_model = ForensicAudioNet(aux_dim=int(ckpt.get("aux_dim", aux_dim))).to(device)
        mt_model.load_state_dict(ckpt["state_dict"])
        val_mt_loader = DataLoader(
            SpectrogramDataset(val_d, mean_mt, std_mt, ckpt["aux_mean"], ckpt["aux_std"], train=False),
            batch_size=args.batch_size, shuffle=False,
        )
        best_blend, best_blend_f1 = 0.0, -1.0
        for cand_b in (0.0, 0.25, 0.40, 0.55, 0.70, 0.85, 1.0):
            sb = {"net": s_net, "orig_mean": ckpt["aux_mean"], "orig_std": ckpt["aux_std"],
                  "sp_mean": sp_aux_mean, "sp_std": sp_aux_std, "blend": cand_b}
            vm_b = metrics(*predict(mt_model, val_mt_loader, device, tta=True, stress_bundle=sb))
            if vm_b["intensity_f1"] > best_blend_f1:
                best_blend_f1 = vm_b["intensity_f1"]
                best_blend = cand_b
        print(f"En iyi doğrulama (val) stres birleşimi: blend={best_blend:.2f} -> val stres F1={best_blend_f1:.3f}", flush=True)
        if best_blend > 0.0:
            ckpt["stress_state_dict"] = best_s_state
            ckpt["stress_aux_mean"] = sp_aux_mean
            ckpt["stress_aux_std"] = sp_aux_std
            ckpt["stress_blend"] = best_blend
            torch.save(ckpt, ckpt_path)
        args.eval_only = True
    if not args.eval_only:
        prev = torch.load(ckpt_path, map_location=device, weights_only=False) if args.resume and ckpt_path.exists() else None
        best_ckpt, history = fit_audio(
            train_d, val_d, (mean, std, aux_mean, aux_std), epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
            threat_weight=args.threat_weight, intensity_weight=args.intensity_weight, mixup_alpha=args.mixup_alpha,
            patience=args.patience, workers=args.workers, device=device, resume=prev)
        torch.save(best_ckpt, ckpt_path)

    # --- Test: genel + adli koşul bazında (TTA aktif) ---------------------
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mean, std = ckpt["mean"], ckpt["std"]
    aux_mean = ckpt.get("aux_mean", aux_mean)
    aux_std = ckpt.get("aux_std", aux_std)
    model = ForensicAudioNet(aux_dim=int(ckpt.get("aux_dim", aux_dim))).to(device)
    model.load_state_dict(ckpt["state_dict"])
    stress_bundle = None
    if "stress_state_dict" in ckpt:
        s_net = StressSpecialistNet(aux_dim=int(ckpt.get("aux_dim", aux_dim))).to(device)
        s_net.load_state_dict(ckpt["stress_state_dict"])
        stress_bundle = {
            "net": s_net, "orig_mean": aux_mean, "orig_std": aux_std,
            "sp_mean": ckpt["stress_aux_mean"], "sp_std": ckpt["stress_aux_std"],
            "blend": float(ckpt.get("stress_blend", 0.65)),
        }

    test_loader = dl(test_d, False)
    e_t, i_t, p_e, p_i = predict(model, test_loader, device, tta=True, stress_bundle=stress_bundle)
    tm = metrics(e_t, i_t, p_e, p_i)
    save_confusions(e_t, i_t, tm, C.REPORTS_DIR)
    results = {"best_epoch": ckpt["epoch"],
               "split": describe_split(train_d["actor"], test_d["actor"], len(test_d["X"])), "test_overall": {k: v for k, v in tm.items() if not k.startswith("_")}}
    for v_i, v in enumerate(C.VARIANTS):
        loader = dl(test_d, False, [v_i])
        vm = metrics(*predict(model, loader, device, tta=True, stress_bundle=stress_bundle))
        results[f"test_{v}"] = {k: v2 for k, v2 in vm.items() if not k.startswith("_")}
    if history:
        results["history"] = history
    (C.REPORTS_DIR / "metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    save_condition_chart(results, ckpt["epoch"], C.REPORTS_DIR)
    if history:
        fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
        ax[0].plot([r["epoch"] for r in history], [r["train_loss"] for r in history], color="#1f4e79")
        ax[0].set_title("Eğitim Kaybı"); ax[0].set_xlabel("Epoch"); ax[0].grid(alpha=0.3)
        for k, lbl in [("emotion_acc", "Duygu Acc"), ("threat_acc", "Tehdit Acc"), ("intensity_f1", "Stres F1")]:
            ax[1].plot([r["epoch"] for r in history], [r[k] for r in history], label=lbl)
        ax[1].legend(); ax[1].set_title("Doğrulama Metrikleri"); ax[1].set_xlabel("Epoch"); ax[1].grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(C.REPORTS_DIR / "training_curves.png", dpi=150); plt.close(fig)

    print("\n=== TEST SONUÇLARI (TTA Aktif) ===", flush=True)
    for key in ["test_overall"] + [f"test_{v}" for v in C.VARIANTS]:
        r = results[key]
        print(f"{key:14s} duygu acc={r['emotion_acc']:.3f} (F1={r['emotion_f1']:.3f}) | "
              f"tehdit acc={r['threat_acc']:.3f} (F1={r['threat_f1']:.3f}) | "
              f"stres acc={r['intensity_acc']:.3f} (F1={r['intensity_f1']:.3f})", flush=True)
    print(f"Model: {ckpt_path}\nRaporlar: {C.REPORTS_DIR}", flush=True)
    from .calibrate_alarm import calibrate
    calibrate(ckpt_path)


if __name__ == "__main__":
    main()
