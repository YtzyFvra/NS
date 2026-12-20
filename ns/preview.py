"""Preview window for NS training: reference | network | residual, plus a Setting panel.

Stdlib only (tkinter). Training runs in a background thread on the CPU; the
window reads snapshots and redraws the three panes.
"""

from __future__ import annotations

import math
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk

from ns.preview_image import DEFAULT_DISPLAY, DISPLAY_MODES, GAP, SpherePreview, ppm_bytes
from ns.train import (
    DEFAULT_BATCH,
    MAX_BATCH,
    BatchError,
    ProxyTrainer,
    build_test_vectors,
    validate_batch,
    write_trained_package,
)

WINDOW_TITLE = "NS Trainer - pipeline_proxy_cheap_v1 on a shaded sphere: reference | network | residual"

BG = "#1e1e1e"
PANEL = "#252526"
FG = "#d4d4d4"
MUTED = "#9a9a9a"
ACCENT = "#4fc1ff"
WARN = "#f48771"
OK = "#89d185"


class _Shared:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.paused = False
        self.stop = False
        self.pending_batch: int | None = None
        self.pending_lr: float | None = None
        self.restart = False
        self.message = ""


def run_preview(
    batch: int = DEFAULT_BATCH,
    lr: float = 0.05,
    seed: int = 0,
    max_steps: int | None = None,
    size: int = 96,
    refresh_every: int = 25,
    residual_scale: float = 10.0,
    exit_after: float | None = None,
    save_path: Path | None = None,
    out_dir: Path | None = None,
) -> int:
    batch = validate_batch(batch)
    sphere = SpherePreview(size)
    shared = _Shared()

    state = {
        "trainer": ProxyTrainer(batch=batch, lr=lr, seed=seed),
        "losses": [],  # (step, loss)
        "min_loss": None,
        "min_step": 0,
        "snapshot": None,  # (model, step)
        "snapshot_version": 0,
        "finished": False,
    }

    def worker() -> None:
        last_snap = -1
        while True:
            with shared.lock:
                if shared.stop:
                    break
                tr: ProxyTrainer = state["trainer"]
                if shared.restart:
                    shared.restart = False
                    tr = ProxyTrainer(batch=tr.batch, lr=tr.lr, seed=seed)
                    state["trainer"] = tr
                    state["losses"] = []
                    state["min_loss"] = None
                    state["min_step"] = 0
                    last_snap = -1
                if shared.pending_batch is not None:
                    tr.set_batch(shared.pending_batch)
                    shared.pending_batch = None
                if shared.pending_lr is not None:
                    tr.lr = shared.pending_lr
                    shared.pending_lr = None
                paused = shared.paused
                done = max_steps is not None and tr.step >= max_steps
            if paused or done:
                if done and last_snap != tr.step:
                    _snapshot(state, tr, refresh_every, force=True)
                    last_snap = tr.step
                    with shared.lock:
                        state["finished"] = True
                time.sleep(0.03)
                continue
            loss = tr.train_step()
            with shared.lock:
                state["losses"].append((tr.step, loss))
                if len(state["losses"]) > 20000:
                    del state["losses"][: len(state["losses"]) - 20000]
                if state["min_loss"] is None or loss < state["min_loss"]:
                    state["min_loss"] = loss
                    state["min_step"] = tr.step
            if tr.step - last_snap >= refresh_every or last_snap < 0:
                _snapshot(state, tr, refresh_every)
                last_snap = tr.step
        # final snapshot on stop
        with shared.lock:
            tr = state["trainer"]
        _snapshot(state, tr, refresh_every, force=True)

    def _snapshot(state, tr, every, force=False) -> None:
        model = tr.model()
        with shared.lock:
            state["snapshot"] = (model, tr.step)
            state["snapshot_version"] += 1

    thread = threading.Thread(target=worker, name="ns-train", daemon=True)
    thread.start()

    root = tk.Tk()
    root.title(WINDOW_TITLE)
    root.configure(bg=BG)

    zoom = 3 if size <= 112 else 2
    pane_px = size * zoom

    body = tk.Frame(root, bg=BG)
    body.pack(fill="both", expand=True)

    left = tk.Frame(body, bg=BG)
    left.pack(side="left", fill="both", expand=True, padx=8, pady=8)

    header = tk.Frame(left, bg=BG)
    header.pack(fill="x")
    titles = [
        "Reference (ground truth)",
        "Network (current)",
        "Residual |network - reference|",
    ]
    title_labels = []
    for i, t in enumerate(titles):
        lab = tk.Label(header, text=t, bg=BG, fg=FG, font=("Segoe UI", 10, "bold"))
        lab.grid(row=0, column=i, sticky="w", padx=(0 if i == 0 else int(GAP * zoom) + 2, 0))
        title_labels.append(lab)

    image_label = tk.Label(left, bg=BG, bd=0)
    image_label.pack(anchor="nw", pady=(4, 4))
    caption = tk.Label(
        left,
        text=(
            f"Shaded sphere, fixed light and view, roughness {sphere.roughness:.2f}. "
            "Inputs per pixel: N.L, N.V, N.H, L.H, roughness."
        ),
        bg=BG, fg=MUTED, font=("Segoe UI", 9), anchor="w", justify="left",
    )
    caption.pack(fill="x")
    pane_info = tk.Label(left, text="", bg=BG, fg=MUTED, font=("Consolas", 9), anchor="w")
    pane_info.pack(fill="x")

    panel = tk.Frame(body, bg=PANEL, width=340)
    panel.pack(side="right", fill="y")

    tk.Label(panel, text="Setting", bg=PANEL, fg=ACCENT, font=("Segoe UI", 13, "bold"),
             anchor="w", width=34).pack(fill="x", padx=12, pady=(10, 2))
    tk.Label(panel, text="NS training dashboard", bg=PANEL, fg=MUTED, font=("Segoe UI", 9),
             anchor="w").pack(fill="x", padx=12)

    stats = tk.Frame(panel, bg=PANEL)
    stats.pack(fill="x", padx=12, pady=(8, 4))
    stat_vars: dict[str, tk.StringVar] = {}
    rows = [
        ("status", "Training"),
        ("loss", "Current loss"),
        ("min", "Min loss"),
        ("delta", "Current - min"),
        ("step", "Step"),
        ("lr", "Learning rate"),
        ("batch", "Batch (samples/step)"),
        ("amp", "Residual amplification"),
        ("pane", "Pane MSE (sphere)"),
    ]
    for r, (key, name) in enumerate(rows):
        tk.Label(stats, text=name, bg=PANEL, fg=MUTED, font=("Segoe UI", 9), anchor="w").grid(
            row=r, column=0, sticky="w", pady=1)
        var = tk.StringVar(value="--")
        stat_vars[key] = var
        tk.Label(stats, textvariable=var, bg=PANEL, fg=FG, font=("Consolas", 9), anchor="e").grid(
            row=r, column=1, sticky="e", padx=(12, 0), pady=1)
    stats.columnconfigure(1, weight=1)

    curve = tk.Canvas(panel, width=310, height=130, bg="#181818", highlightthickness=1,
                      highlightbackground="#3c3c3c")
    curve.pack(padx=12, pady=(4, 6))

    controls = tk.Frame(panel, bg=PANEL)
    controls.pack(fill="x", padx=12)

    def add_entry(row: int, label: str, value: str) -> tk.Entry:
        tk.Label(controls, text=label, bg=PANEL, fg=FG, font=("Segoe UI", 9), anchor="w").grid(
            row=row, column=0, sticky="w", pady=2)
        e = tk.Entry(controls, width=12, bg="#2d2d30", fg=FG, insertbackground=FG,
                     relief="flat", highlightthickness=1, highlightbackground="#3c3c3c")
        e.insert(0, value)
        e.grid(row=row, column=1, sticky="w", padx=(8, 0), pady=2)
        return e

    batch_entry = add_entry(0, "Batch (samples per step)", str(batch))
    lr_entry = add_entry(1, "Learning rate", f"{lr:g}")
    amp_entry = add_entry(2, "Residual amplification", f"{residual_scale:g}")

    tk.Label(controls, text="Display", bg=PANEL, fg=FG, font=("Segoe UI", 9), anchor="w").grid(
        row=3, column=0, sticky="w", pady=2)
    mode_var = tk.StringVar(value=DEFAULT_DISPLAY)
    mode_box = ttk.Combobox(controls, textvariable=mode_var, values=DISPLAY_MODES, state="readonly",
                            width=18)
    mode_box.grid(row=3, column=1, sticky="w", padx=(8, 0), pady=2)

    msg_var = tk.StringVar(value="")
    msg = tk.Label(panel, textvariable=msg_var, bg=PANEL, fg=WARN, font=("Segoe UI", 9),
                   wraplength=310, justify="left", anchor="w")

    ui = {"amp": float(residual_scale), "mode": DEFAULT_DISPLAY, "shown_version": -1, "shown_amp": None,
          "shown_mode": None, "photo": None, "last_rgb": None, "last_dims": None,
          "closing": False}

    def set_msg(text: str, ok: bool = False) -> None:
        msg_var.set(text)
        msg.configure(fg=OK if ok else WARN)

    def apply_settings() -> None:
        raw_batch = batch_entry.get().strip()
        try:
            new_batch = int(raw_batch)
        except ValueError:
            set_msg(f"Batch must be an integer number of samples per step, got {raw_batch!r}.")
            return
        try:
            validate_batch(new_batch)
        except BatchError as exc:
            set_msg(f"Batch: {exc}.")
            return
        try:
            new_lr = float(lr_entry.get().strip())
        except ValueError:
            set_msg(f"Learning rate must be a number, got {lr_entry.get().strip()!r}.")
            return
        if not math.isfinite(new_lr) or new_lr <= 0.0:
            set_msg(f"Learning rate must be a positive finite number, got {new_lr}.")
            return
        try:
            new_amp = float(amp_entry.get().strip())
        except ValueError:
            set_msg(f"Residual amplification must be a number, got {amp_entry.get().strip()!r}.")
            return
        if not math.isfinite(new_amp) or new_amp <= 0.0:
            set_msg(f"Residual amplification must be a positive finite number, got {new_amp}.")
            return
        with shared.lock:
            shared.pending_batch = new_batch
            shared.pending_lr = new_lr
        ui["amp"] = new_amp
        ui["mode"] = mode_var.get()
        set_msg(f"Applied: batch {new_batch} samples/step, lr {new_lr:g}, residual x{new_amp:g}.",
                ok=True)

    def toggle_pause() -> None:
        with shared.lock:
            shared.paused = not shared.paused
            paused = shared.paused
        pause_btn.configure(text="Resume" if paused else "Pause")

    def restart() -> None:
        with shared.lock:
            shared.restart = True
            state["finished"] = False

    btns = tk.Frame(panel, bg=PANEL)
    tk.Button(btns, text="Apply", command=apply_settings, bg="#0e639c", fg="white",
              relief="flat", padx=10).pack(side="left")
    pause_btn = tk.Button(btns, text="Pause", command=toggle_pause, bg="#3c3c3c", fg=FG,
                          relief="flat", padx=10)
    pause_btn.pack(side="left", padx=(6, 0))
    tk.Button(btns, text="Restart", command=restart, bg="#3c3c3c", fg=FG, relief="flat",
              padx=10).pack(side="left", padx=(6, 0))
    btns.pack(fill="x", padx=12, pady=(8, 4))
    msg.pack(fill="x", padx=12)

    tk.Label(
        panel,
        text=(
            "Batch is the number of training samples per step "
            f"(1..{MAX_BATCH}). Training runs in pure Python on the CPU and "
            "does not use video memory, so batch does not limit GPU memory. "
            "A new batch applies from the next step."
        ),
        bg=PANEL, fg=MUTED, font=("Segoe UI", 8), wraplength=310, justify="left", anchor="w",
    ).pack(fill="x", padx=12, pady=(6, 4))
    tk.Label(
        panel,
        text=(
            "Display defaults to the diffuse output as grey. 'rgb' maps outputs "
            "0, 1, 2 to R, G, B. Reference and network share one scale."
        ),
        bg=PANEL, fg=MUTED, font=("Segoe UI", 8), wraplength=310, justify="left", anchor="w",
    ).pack(fill="x", padx=12, pady=(0, 8))

    cache: dict = {"version": -1, "network": None, "model": None, "step": 0, "pane_mse": None}

    def draw_curve(losses: list) -> None:
        curve.delete("all")
        w = int(curve["width"])
        h = int(curve["height"])
        curve.create_text(6, 6, text="Loss (log)", fill=MUTED, anchor="nw", font=("Segoe UI", 8))
        pts = losses[-2000:]
        if len(pts) < 2:
            return
        xs = [p[0] for p in pts]
        ys = [max(p[1], 1e-9) for p in pts]
        lo = math.log10(min(ys))
        hi = math.log10(max(ys))
        if hi - lo < 1e-6:
            hi = lo + 1.0
        x0, x1 = xs[0], xs[-1]
        span = max(1, x1 - x0)
        coords = []
        stride = max(1, len(pts) // 300)
        for i in range(0, len(pts), stride):
            cx = 6 + (w - 12) * (xs[i] - x0) / span
            cy = h - 6 - (h - 24) * (math.log10(ys[i]) - lo) / (hi - lo)
            coords.extend((cx, cy))
        if len(coords) >= 4:
            curve.create_line(*coords, fill=ACCENT, width=1)
        curve.create_text(w - 6, h - 4, text=f"step {x1}", fill=MUTED, anchor="se",
                          font=("Segoe UI", 8))

    def refresh() -> None:
        if ui["closing"]:
            return
        with shared.lock:
            tr: ProxyTrainer = state["trainer"]
            losses = list(state["losses"])
            min_loss = state["min_loss"]
            min_step = state["min_step"]
            snap = state["snapshot"]
            version = state["snapshot_version"]
            paused = shared.paused
            finished = state["finished"]
            cur_batch = tr.batch
            cur_lr = tr.lr
            cur_step = tr.step
        current = losses[-1][1] if losses else None
        if finished:
            status = "finished"
        elif paused:
            status = "paused"
        else:
            status = "running"
        stat_vars["status"].set(status)
        stat_vars["loss"].set("--" if current is None else f"{current:.6g}")
        stat_vars["min"].set("--" if min_loss is None else f"{min_loss:.6g}  @ step {min_step}")
        stat_vars["delta"].set(
            "--" if (current is None or min_loss is None) else f"{current - min_loss:.6g}")
        stat_vars["step"].set(str(cur_step) + ("" if max_steps is None else f" / {max_steps}"))
        stat_vars["lr"].set(f"{cur_lr:g}")
        stat_vars["batch"].set(str(cur_batch))
        stat_vars["amp"].set(f"x{ui['amp']:g}")

        if snap is not None and version != cache["version"]:
            model, snap_step = snap
            network = sphere.evaluate(model)
            cache.update(version=version, network=network, model=model, step=snap_step,
                         pane_mse=sphere.pane_mse(network))
        if cache["pane_mse"] is not None:
            stat_vars["pane"].set(f"{cache['pane_mse']:.6g}")

        if cache["network"] is not None and (
            cache["version"] != ui["shown_version"]
            or ui["amp"] != ui["shown_amp"]
            or ui["mode"] != ui["shown_mode"]
        ):
            width, height, rgb = sphere.render(cache["network"], ui["amp"], ui["mode"])
            photo = tk.PhotoImage(data=ppm_bytes(width, height, rgb), format="PPM")
            if zoom != 1:
                photo = photo.zoom(zoom, zoom)
            image_label.configure(image=photo)
            ui["photo"] = photo
            ui["last_rgb"] = (width, height, rgb)
            ui["shown_version"] = cache["version"]
            ui["shown_amp"] = ui["amp"]
            ui["shown_mode"] = ui["mode"]
            title_labels[2].configure(text=f"Residual |network - reference| x{ui['amp']:g}")
            pane_info.configure(
                text=f"panes from step {cache['step']}   display: {ui['mode']}   image {size}x{size}")
        draw_curve(losses)
        root.after(200, refresh)

    def close() -> None:
        if ui["closing"]:
            return
        ui["closing"] = True
        with shared.lock:
            shared.stop = True
        thread.join(timeout=30)
        if save_path is not None and ui["last_rgb"] is not None:
            width, height, rgb = ui["last_rgb"]
            target = Path(save_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(ppm_bytes(width, height, rgb))
            print(f"saved preview panes: {target}")
        if out_dir is not None:
            with shared.lock:
                tr: ProxyTrainer = state["trainer"]
            model = tr.model()
            write_trained_package(Path(out_dir), model, build_test_vectors(model))
            print(f"wrote NS package: {out_dir}")
        with shared.lock:
            tr = state["trainer"]
        print(f"preview closed at step {tr.step}")
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", close)
    if exit_after is not None and exit_after > 0:
        root.after(int(exit_after * 1000), close)
    root.after(100, refresh)
    root.mainloop()
    return 0
