"""
app.py — VAD v3 | Windows 11 Fluent Design
- Left nav panel with full text labels
- Segoe UI Variable font
- Windows 11 blue accent (#0067C0)
- Proper light/dark mode matching Windows 11 system colours
- Status bar at bottom
- No top tabs
"""

import os
import time
import threading
import numpy as np
import joblib
import customtkinter as ctk
from tkinter import filedialog, messagebox, scrolledtext
from datetime import datetime

from features import extract_features, augment_audio, FEATURE_COUNT
from cache import cache_stats, clear_cache

def create_icon():
    """Create a simple VAD icon programmatically if PIL is available."""
    try:
        from PIL import Image, ImageDraw, ImageFont
        import tempfile
        size = 64
        img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        # Dark background circle
        d.ellipse([2, 2, size-2, size-2], fill=(3, 11, 5, 255), outline=(0, 255, 65, 255), width=2)
        # Green waveform bars
        bars = [8, 14, 20, 26, 32, 38, 44, 50, 56]
        heights = [8, 16, 24, 32, 40, 32, 24, 16, 8]
        cx = size // 2
        for i, (x, h) in enumerate(zip(bars, heights)):
            y0 = cx - h // 2
            y1 = cx + h // 2
            d.rectangle([x-1, y0, x+1, y1], fill=(0, 255, 65, 255))
        ico_path = os.path.join(tempfile.gettempdir(), "vad_icon.ico")
        img.save(ico_path, format="ICO", sizes=[(64, 64), (32, 32), (16, 16)])
        return ico_path
    except Exception:
        return None

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


# ═══════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════

def ts():
    return datetime.now().strftime("[%H:%M:%S]")

def fmt_eta(s):
    if s < 60: return f"{int(s)}s"
    return f"{int(s//60)}m {int(s%60)}s"


# ═══════════════════════════════════════════
# TRAINING
# ═══════════════════════════════════════════

def load_dataset_with_progress(noise_path, human_path, use_aug, log_cb, progress_cb):
    from features import load_dataset_parallel
    import multiprocessing
    n = max(2, multiprocessing.cpu_count() - 1)
    log_cb(f"{ts()} ⚡ {n} parallel workers\n")
    return load_dataset_parallel(
        noise_path, human_path, use_aug,
        lambda msg: log_cb(f"{ts()} {msg}"),
        progress_cb, n_workers=n)


def train_model(noise_path, human_path, use_aug, log_cb, progress_cb,
                done_cb, dashboard_cb, stats_cb):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import (classification_report, confusion_matrix,
                                  precision_recall_fscore_support, accuracy_score)
    from sklearn.preprocessing import StandardScaler

    log_cb(f"{ts()} Starting training (aug={'ON' if use_aug else 'OFF'})...\n")
    progress_cb(0.02)

    noise_count = len([f for f in os.listdir(noise_path)
                       if f.lower().endswith('.wav')]) if os.path.exists(noise_path) else 0
    human_count = len([f for f in os.listdir(human_path)
                       if f.lower().endswith('.wav')]) if os.path.exists(human_path) else 0

    try:
        cs = cache_stats(noise_path, human_path)
        if cs["cached"] > 0:
            log_cb(f"{ts()} Cache: {cs['cached']} ready, {cs['new']} new\n")
            # Warn if cached feature size may differ from current model
            import glob
            sample = glob.glob("vad_cache/*.npy")
            sample = [s for s in sample if "_aug" not in s]
            if sample:
                test = np.load(sample[0])
                if test.shape[0] != FEATURE_COUNT:
                    log_cb(f"{ts()} ⚠  Cache mismatch: cached={test.shape[0]} features, "
                           f"current={FEATURE_COUNT}. Run Clear Cache before training!\n")
        else:
            log_cb(f"{ts()} No cache — processing all {cs['total']} files\n")
    except Exception:
        pass

    stats_cb(noise_count, human_count, "training")
    X, y = load_dataset_with_progress(noise_path, human_path, use_aug, log_cb, progress_cb)

    if len(X) == 0:
        log_cb(f"{ts()} No training data found.\n")
        stats_cb(noise_count, human_count, "failed"); done_cb(); return
    if len(np.unique(y)) < 2:
        log_cb(f"{ts()} Need both noise and human samples.\n")
        stats_cb(noise_count, human_count, "failed"); done_cb(); return

    log_cb(f"{ts()} {len(X)} samples — {X.shape[1]} features\n")
    progress_cb(0.58)

    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X_sc, y, test_size=0.2, random_state=42, stratify=y)

    log_cb(f"{ts()} Training Random Forest (300 trees)...\n")
    t0 = time.time()
    model = RandomForestClassifier(
        n_estimators=300, class_weight='balanced',
        max_features='sqrt', min_samples_leaf=2,
        random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    log_cb(f"{ts()} Done in {fmt_eta(time.time()-t0)}\n")
    progress_cb(0.88)

    preds = model.predict(X_test)
    report = classification_report(y_test, preds, target_names=["noise","human"])
    cm = confusion_matrix(y_test, preds)
    log_cb(f"\nClassification Report:\n{report}\n")

    accuracy = accuracy_score(y_test, preds)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_test, preds, average=None, labels=[0, 1])

    joblib.dump({"model": model, "scaler": scaler}, "vad_model.pkl")
    log_cb(f"{ts()} Model saved — Accuracy: {accuracy*100:.1f}%\n")
    progress_cb(1.0)
    stats_cb(noise_count, human_count, "ready")

    if HAS_MPL:
        dashboard_cb({
            "cm": cm, "accuracy": accuracy,
            "noise_precision": prec[0], "noise_recall": rec[0], "noise_f1": f1[0],
            "human_precision": prec[1], "human_recall": rec[1], "human_f1": f1[1],
            "total_samples": len(X),
            "noise_samples": int(np.sum(np.array(y)==0)),
            "human_samples": int(np.sum(np.array(y)==1)),
            "noise_files": noise_count, "human_files": human_count,
        })
    done_cb()


# ═══════════════════════════════════════════
# CLASSIFICATION
# ═══════════════════════════════════════════

def _classify_single(fp):
    """Worker for parallel feature extraction — top-level for multiprocessing."""
    try:
        feats = extract_features(file_path=fp)
        return fp, feats, None
    except Exception as e:
        return fp, None, str(e)


def classify_sounds(model_path, input_dir, output_dir, log_cb, progress_cb, done_cb, cls_done_cb=None, threshold=0.85):
    import shutil
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor, as_completed
    ct = threshold

    if not os.path.exists(model_path):
        log_cb(f"{ts()} Model not found: {model_path}\n"); done_cb(); return
    if not os.path.exists(input_dir):
        log_cb(f"{ts()} Folder not found: {input_dir}\n"); done_cb(); return

    bundle = joblib.load(model_path)
    model  = bundle["model"] if isinstance(bundle, dict) else bundle
    scaler = bundle.get("scaler", None) if isinstance(bundle, dict) else None

    # ── Feature size check — catch mismatch BEFORE processing any files ──
    if scaler is not None:
        expected = scaler.n_features_in_
        # Quick test on a dummy to get current feature size
        try:
            test_file = next(
                os.path.join(input_dir, f)
                for f in os.listdir(input_dir)
                if f.lower().endswith(".wav"))
            test_feats = extract_features(file_path=test_file)
            actual = test_feats.shape[0]
            if actual != expected:
                log_cb(
                    f"{ts()} ❌ Feature mismatch: model expects {expected} features "
                    f"but current features.py produces {actual}.\n"
                    f"{ts()} ➜  You need to RETRAIN the model with the new features.py "
                    f"before classifying.\n"
                    f"{ts()} ➜  Delete vad_cache\\ folder then click Start Training.\n"
                )
                done_cb(); return
        except StopIteration:
            pass
        except Exception:
            pass

    for folder in ["human", "uncertain"]:
        os.makedirs(os.path.join(output_dir, folder), exist_ok=True)

    files = [f for f in os.listdir(input_dir) if f.lower().endswith(".wav")]
    total = len(files)
    if total == 0:
        log_cb(f"{ts()} No .wav files found.\n"); done_cb(); return

    n_workers = max(2, multiprocessing.cpu_count() - 1)
    log_cb(f"{ts()} Classifying {total} files using {n_workers} workers...\n")

    counts = {"human": 0, "uncertain": 0, "noise_discarded": 0, "error": 0}
    results_map = {}
    completed = 0
    t0 = time.time()

    # ── Parallel feature extraction ──
    tasks = [os.path.join(input_dir, f) for f in files]

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = {executor.submit(_classify_single, task): task for task in tasks}
        for future in as_completed(futures):
            completed += 1
            fp, feats, err = future.result()
            fname = os.path.basename(fp)
            if err or feats is None:
                counts["error"] += 1
                log_cb(f"{ts()} ✗ Error on {fname}: {err}\n")
            else:
                results_map[fp] = feats
            progress_cb(completed / total * 0.6)

            if completed % 25 == 0:
                elapsed = time.time() - t0
                eta = (elapsed / completed) * (total - completed)
                log_cb(f"{ts()} Extracting [{completed}/{total}]  ETA: {fmt_eta(eta)}\n")

    # ── Batch predict all at once (very fast) ──
    log_cb(f"{ts()} Running model predictions...\n")
    fps_ordered  = [os.path.join(input_dir, f) for f in files
                    if os.path.join(input_dir, f) in results_map]
    fnames_ordered = [f for f in files
                      if os.path.join(input_dir, f) in results_map]

    if fps_ordered:
        X_all = np.array([results_map[fp] for fp in fps_ordered])
        if scaler:
            X_all = scaler.transform(X_all)
        probas = model.predict_proba(X_all)

        for i, (f, proba) in enumerate(zip(fnames_ordered, probas), 1):
            fp = os.path.join(input_dir, f)
            pred_idx   = np.argmax(proba)
            confidence = proba[pred_idx]
            label      = "human" if pred_idx == 1 else "noise"

            if confidence < ct:    dest = "uncertain"
            elif label == "human": dest = "human"
            else:                  dest = "noise_discarded"

            if dest in ("human", "uncertain"):
                shutil.copy(fp, os.path.join(output_dir, dest, f))
                counts[dest] += 1
            else:
                counts["noise_discarded"] += 1

            progress_cb(0.6 + i / len(fnames_ordered) * 0.4)
            log_cb(f"{ts()} [{i}/{len(fnames_ordered)}] {f[:30]:<30} "
                   f"→ {dest.upper():<12} ({confidence*100:.1f}%)\n")

    progress_cb(1.0)
    log_cb(f"\n{'─'*50}\n{ts()} Done!\n")
    log_cb(f"   Human     : {counts['human']}\n")
    log_cb(f"   Uncertain : {counts['uncertain']}\n")
    log_cb(f"   Discarded : {counts['noise_discarded']}\n")
    log_cb(f"   Errors    : {counts['error']}\n")
    # Build per-file results for dashboard
    cls_results = []
    if fps_ordered:
        for fname, proba in zip(fnames_ordered, probas):
            pred_idx   = int(np.argmax(proba))
            confidence = float(proba[pred_idx])
            label      = "human" if pred_idx == 1 else "noise"
            if confidence < ct:    dest = "uncertain"
            elif label == "human": dest = "human"
            else:                  dest = "noise_discarded"
            cls_results.append({
                "file": fname,
                "dest": dest,
                "confidence": round(confidence * 100, 1),
                "human_prob": round(float(proba[1]) * 100, 1),
                "noise_prob": round(float(proba[0]) * 100, 1),
            })
    cls_summary = {
        "results": cls_results,
        "counts": counts,
        "total": total,
        "threshold": ct,
    }
    # Save batch history
    try:
        import json
        from datetime import datetime as _dt
        history_file = "vad_history.json"
        try:
            with open(history_file, "r") as hf:
                history = json.load(hf)
        except Exception:
            history = []
        history.append({
            "date": _dt.now().strftime("%Y-%m-%d %H:%M:%S"),
            "input_dir": input_dir,
            "output_dir": output_dir,
            "total": total,
            "human": counts["human"],
            "uncertain": counts["uncertain"],
            "discarded": counts["noise_discarded"],
            "errors": counts["error"],
        })
        with open(history_file, "w") as hf:
            json.dump(history, hf, indent=2)
    except Exception:
        pass
    if cls_done_cb: cls_done_cb(cls_summary)
    done_cb()


# ═══════════════════════════════════════════
# GUI — Windows 11 Fluent Design
# ═══════════════════════════════════════════

def main():
    # Windows 11 starts in light mode by default
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")

    root = ctk.CTk()
    root.title("Voice Activity Detector")
    root.geometry("1020x700")
    root.resizable(True, True)
    root.minsize(820, 600)

    # ── Hacker Green Terminal Theme ──
    # Format: (light_fallback, dark)  — app always starts dark
    W_BG      = ("#f5f5f5", "#030b05")   # light: clean white-grey / dark: deep black-green
    W_SURFACE = ("#ffffff", "#050f07")   # light: pure white / dark: card surface
    W_LAYER   = ("#f0f0f0", "#071209")   # light: off-white / dark: card inner
    W_INPUT   = ("#ffffff", "#000000")   # light: white / dark: black
    W_NAV     = ("#ebebeb", "#020c04")   # light: light grey / dark: nav panel
    W_TITLE   = ("#e0e0e0", "#020804")   # light: grey titlebar / dark: black
    W_BD      = ("#d8d8d8", "#0d2010")   # light: grey border / dark: green border
    W_BD2     = ("#c0c0c0", "#143018")   # light: stronger grey / dark: stronger green
    W_TX1     = ("#1a1a1a", "#e8fff0")   # light: dark text / dark: bright green-white
    W_TX2     = ("#444444", "#a8ddb5")   # light: grey / dark: visible green
    W_TX3     = ("#888888", "#5a9e6a")   # light: muted / dark: readable green
    W_TX4     = ("#bbbbbb", "#2d5c3a")   # light: very muted / dark: dim green
    W_AC      = ("#1a7a3a", "#00ff41")   # light: dark green / dark: matrix green
    W_AC2     = ("#155e2e", "#00cc33")   # light: darker green / dark: hover
    W_AC3     = ("#e8f5ee", "#001508")   # light: pale green bg / dark: dim bg
    W_AC4     = ("#b0d8bc", "#003d12")   # light: green border / dark: green border
    W_AC_TX   = ("#ffffff", "#000000")   # light: white on btn / dark: black on btn
    W_GREEN   = ("#1a7a3a", "#00ff41")   # light: dark green / dark: matrix green
    W_GREEN_B = ("#e8f5ee", "#001a08")   # light: pale green / dark: dark bg
    W_GREEN_D = ("#b0d8bc", "#003d12")   # borders
    W_AMBER   = ("#b35900", "#ffa500")   # light: dark amber / dark: bright amber
    W_RED     = ("#cc0000", "#ff3333")   # light: dark red / dark: bright red
    W_RED_B   = ("#fde8e8", "#1a0000")   # red bg
    W_STATUS  = ("#1a1a1a", "#000000")   # status bar

    is_dark = [True]
    status_var = ctk.StringVar(value="Ready")

    # Fonts — Segoe UI Variable is the Windows 11 font
    # Fall back to Segoe UI if not available
    try:
        FT  = ctk.CTkFont("Segoe UI Variable Display", 20, "bold")
        FL  = ctk.CTkFont("Segoe UI Variable Text", 13)
        FS  = ctk.CTkFont("Segoe UI Variable Text", 11)
        FB  = ctk.CTkFont("Segoe UI Variable Text", 13, "bold")
        FN  = ctk.CTkFont("Segoe UI Variable Text", 13)
        FC  = ctk.CTkFont("Segoe UI Variable Display", 22, "bold")
        FSC = ctk.CTkFont("Segoe UI Variable Text", 12)
        FM  = ctk.CTkFont("Consolas", 11)
    except Exception:
        FT  = ctk.CTkFont("Segoe UI", 20, "bold")
        FL  = ctk.CTkFont("Segoe UI", 13)
        FS  = ctk.CTkFont("Segoe UI", 11)
        FB  = ctk.CTkFont("Segoe UI", 13, "bold")
        FN  = ctk.CTkFont("Segoe UI", 13)
        FC  = ctk.CTkFont("Segoe UI", 22, "bold")
        FSC = ctk.CTkFont("Segoe UI", 12)
        FM  = ctk.CTkFont("Consolas", 11)

    root.configure(fg_color=W_BG)
    # Set app icon — tries multiple approaches
    def _set_icon():
        import sys
        # 1. Look for VAD.ico next to app.py
        for base in [
            os.path.dirname(os.path.abspath(__file__)),
            os.path.dirname(os.path.abspath(sys.argv[0])),
            os.getcwd(),
        ]:
            ico = os.path.join(base, "VAD.ico")
            if os.path.exists(ico):
                try:
                    root.iconbitmap(default=ico)
                    return
                except Exception:
                    pass
        # 2. Generate from PIL and use wm_iconphoto as fallback
        try:
            from PIL import Image, ImageTk, ImageDraw
            size = 64
            img = Image.new("RGBA", (size, size), (0,0,0,0))
            d = ImageDraw.Draw(img)
            d.rounded_rectangle([2,2,62,62], radius=10,
                fill=(3,18,8,255), outline=(0,230,60,255), width=2)
            for i, (x, h) in enumerate(zip(
                [10,18,26,34,42,50,58],
                [12,22,34,44,34,22,12])):
                d.rectangle([x-2, 32-h//2, x+2, 32+h//2],
                            fill=(0,255,65,255))
            photo = ImageTk.PhotoImage(img)
            root.wm_iconphoto(True, photo)
            root._icon_ref = photo  # prevent garbage collection
        except Exception:
            pass
    _set_icon()

    # ── Titlebar ──
    titlebar = ctk.CTkFrame(root, fg_color=W_TITLE, corner_radius=0, height=36)
    titlebar.pack(fill="x")
    titlebar.pack_propagate(False)

    ctk.CTkLabel(titlebar, text="🎙", font=ctk.CTkFont("Segoe UI", 14),
                  width=30).pack(side="left", padx=(12, 4), pady=8)
    ctk.CTkLabel(titlebar, text="VAD_SYSTEM",
                  font=ctk.CTkFont("Consolas", 11, "bold"),
                  text_color=W_TX2).pack(side="left")
    ctk.CTkLabel(titlebar,
                  text="  F5 train   F6 classify   F1 dashboard   ESC clear",
                  font=ctk.CTkFont("Consolas", 10),
                  text_color=("gray55", "#3a7a4a")).pack(side="left")

    # log_box_ref holds the log widget once created — safe forward reference
    log_box_ref = [None]

    def toggle_theme():
        if is_dark[0]:
            ctk.set_appearance_mode("light")
            is_dark[0] = False
            theme_btn.configure(text="◑  DARK_MODE")
            if log_box_ref[0]:
                log_box_ref[0].configure(bg="#ffffff", fg="#1a1a1a",
                                          insertbackground="black")
        else:
            ctk.set_appearance_mode("dark")
            is_dark[0] = True
            theme_btn.configure(text="☀  LIGHT_MODE")
            if log_box_ref[0]:
                log_box_ref[0].configure(bg="#000000", fg="#00ff41",
                                          insertbackground="#00ff41")

    theme_btn = ctk.CTkButton(
        titlebar, text="🌙  Dark mode",
        width=120, height=26, font=FS,
        fg_color=W_SURFACE, hover_color=W_LAYER,
        border_width=1, border_color=W_BD2,
        text_color=W_TX2, command=toggle_theme)
    theme_btn.pack(side="right", padx=12, pady=5)

    # No fake window buttons — Windows 11 provides real ones

    # ── Body ──
    body = ctk.CTkFrame(root, fg_color=W_BG, corner_radius=0)
    body.pack(fill="both", expand=True)

    # ── Navigation panel (left, full text) ──
    nav = ctk.CTkFrame(body, fg_color=W_NAV, corner_radius=0,
                        width=64, border_width=0)
    nav.pack(side="left", fill="y")
    nav.pack_propagate(False)


    nav_buttons = {}
    current_panel = [None]

    # Nav icon colors per state (active/inactive) — no boxes
    NAV_EMOJI = {
        "train":     "🧠",
        "classify":  "📂",
        "dashboard": "📊",
        "about":     "ℹ️",
    }
    # Active color per button (dark mode / light mode)
    NAV_ACTIVE = {
        "train":     ("#00ff41", "#0a7a30"),
        "classify":  ("#29b6f6", "#0077aa"),
        "dashboard": ("#ffa726", "#b35900"),
        "about":     ("#ce93d8", "#7b2fa8"),
    }

    current_panel_name = ["train"]

    def make_nav_btn(panel_name):
        emoji = NAV_EMOJI[panel_name]
        btn = ctk.CTkButton(
            nav,
            text=emoji,
            width=46, height=46,
            font=ctk.CTkFont("Segoe UI Emoji", 22),
            fg_color=("gray95", "#020c04"),
            hover_color=("gray85", "#0d1a0f"),
            text_color=("gray60", "#2a5a38"),
            corner_radius=8,
            border_width=0,
            command=lambda pn=panel_name: switch_panel(pn))
        btn.pack(padx=7, pady=3)
        nav_buttons[panel_name] = btn
        return btn

    ctk.CTkFrame(nav, height=10, fg_color=W_NAV).pack()
    make_nav_btn("train")
    make_nav_btn("classify")
    make_nav_btn("dashboard")

    nav_spacer = ctk.CTkFrame(nav, fg_color=W_NAV)
    nav_spacer.pack(fill="y", expand=True)
    make_nav_btn("about")
    ctk.CTkFrame(nav, height=10, fg_color=W_NAV).pack()

    # ── Workspace ──
    workspace = ctk.CTkFrame(body, fg_color=W_BG, corner_radius=0)
    workspace.pack(side="left", fill="both", expand=True)

    # Page header
    page_hdr = ctk.CTkFrame(workspace, fg_color=W_BG, height=60)
    page_hdr.pack(fill="x", padx=24, pady=(16, 0))
    page_hdr.pack_propagate(False)
    page_title_lbl = ctk.CTkLabel(page_hdr, text="// train_model",
                                   font=ctk.CTkFont("Consolas", 16, "bold"), text_color=W_AC, anchor="w")
    page_title_lbl.pack(anchor="w")
    page_sub_lbl = ctk.CTkLabel(page_hdr,
                                 text="configure dataset → start training pipeline",
                                 font=ctk.CTkFont("Consolas", 10), text_color=W_TX3, anchor="w")
    page_sub_lbl.pack(anchor="w", pady=(2, 0))

    page_meta = {
        "train":    ("// train_model", "configure dataset → start training pipeline"),
        "classify": ("// run_classifier", "select input → execute classification pipeline"),
        "dashboard":("// last_run_results", "classification output · confidence · per-file breakdown"),
        "about":    ("// system_info", "version · capabilities · legal"),
    }

    # Scrollable content
    content = ctk.CTkScrollableFrame(
        workspace, fg_color=W_BG,
        scrollbar_button_color=("#d0d0d0","#505050"),
        scrollbar_button_hover_color=("#a0a0a0","#707070"))
    content.pack(fill="both", expand=True, padx=24, pady=10)

    panels = {}
    for name in ["train","classify","dashboard","about"]:
        panels[name] = ctk.CTkFrame(content, fg_color=W_BG)

    def switch_panel(name):
        if current_panel[0]:
            current_panel[0].pack_forget()
        panels[name].pack(fill="both", expand=True)
        current_panel[0] = panels[name]
        current_panel_name[0] = name
        t, s = page_meta[name]
        page_title_lbl.configure(text=t)
        page_sub_lbl.configure(text=s)
        dark = is_dark[0]
        for k, btn in nav_buttons.items():
            if k == name:
                ac = NAV_ACTIVE[k][1 if not dark else 0]
                btn.configure(
                    text_color=ac,
                    fg_color=("gray90", "#0d1a0f"))
            else:
                btn.configure(
                    text_color=("gray60", "#2a5a38"),
                    fg_color="transparent")

    # ── GUI helpers ──
    def sec_label(parent, text):
        ctk.CTkLabel(parent, text=text, font=ctk.CTkFont("Consolas", 10, "bold"),
                      text_color=("#006622", "#5a9e6a"), anchor="w").pack(anchor="w", pady=(12, 5))

    def win_card(parent):
        return ctk.CTkFrame(parent, fg_color=W_SURFACE,
                             corner_radius=8, border_width=1, border_color=W_BD)

    def frow(parent, icon, label, default="", is_file=False):
        row = ctk.CTkFrame(parent, fg_color=W_SURFACE)
        row.pack(fill="x", padx=14, pady=6)
        ctk.CTkLabel(row, text=icon, font=ctk.CTkFont("Segoe UI", 14),
                      text_color=W_AC, width=22).pack(side="left", padx=(0, 10))
        ctk.CTkLabel(row, text=label, font=FL, text_color=W_TX2,
                      width=170, anchor="w").pack(side="left")
        e = ctk.CTkEntry(row, font=FM, height=30,
                          fg_color=W_INPUT, border_color=W_BD,
                          border_width=1, text_color=W_TX1, corner_radius=5)
        e.pack(side="left", fill="x", expand=True, padx=(0, 8))
        if default: e.insert(0, default)

        def browse():
            p = (filedialog.askopenfilename(
                     filetypes=[("Pickle","*.pkl"),("All","*.*")])
                 if is_file else filedialog.askdirectory())
            if p:
                e.delete(0, "end"); e.insert(0, p)

        ctk.CTkButton(row, text="Browse", width=80, height=30,
                       font=FS, fg_color=W_SURFACE, hover_color=W_LAYER,
                       border_width=1, border_color=W_BD2,
                       text_color=W_TX1, corner_radius=5,
                       command=browse).pack(side="left")
        return e

    def divider(parent):
        ctk.CTkFrame(parent, height=1, fg_color=W_BD).pack(fill="x", padx=14)

    # ══════════════════════════════
    # TRAIN PANEL
    # ══════════════════════════════
    P = panels["train"]

    sec_label(P, "// dataset_paths")
    tc = win_card(P)
    tc.pack(fill="x", pady=(0, 4))
    noise_e = frow(tc, "📢", "Noise samples folder:")
    divider(tc)
    human_e = frow(tc, "🗣", "Human voice folder:")
    divider(tc)
    aug_row = ctk.CTkFrame(tc, fg_color=W_SURFACE)
    aug_row.pack(fill="x", padx=14, pady=8)
    ctk.CTkLabel(aug_row, text="🔀", font=ctk.CTkFont("Segoe UI", 14),
                  text_color=W_AC, width=22).pack(side="left", padx=(0, 10))
    ctk.CTkLabel(aug_row, text="Data augmentation:", font=FL,
                  text_color=W_TX2, width=170, anchor="w").pack(side="left")
    aug_var = ctk.BooleanVar(value=True)
    ctk.CTkSwitch(aug_row, text="noise  ·  time stretch  ·  amplitude fading",
                   variable=aug_var, font=FS,
                   progress_color=W_AC,
                   button_color=("#ffffff", "#ffffff"),
                   button_hover_color=("#f0f0f0", "#e0e0e0")).pack(side="left", padx=8)

    sec_label(P, "// system_status")
    sr = ctk.CTkFrame(P, fg_color=W_BG)
    sr.pack(fill="x", pady=(0, 4))

    def make_stat(parent, label, init, col=None):
        col = col or W_AC
        c = ctk.CTkFrame(parent, fg_color=W_SURFACE, corner_radius=8,
                          border_width=1, border_color=W_BD)
        c.pack(side="left", expand=True, fill="x", padx=(0, 8))
        n = ctk.CTkLabel(c, text=init, font=FC, text_color=col)
        n.pack(pady=(12, 2))
        ctk.CTkLabel(c, text=label, font=FSC, text_color=W_TX3).pack(pady=(0, 12))
        return n

    noise_lbl = make_stat(sr, "Noise files",  "—")
    human_lbl = make_stat(sr, "Human files",  "—")
    model_lbl = make_stat(sr, "Model status", "Not trained", W_AMBER)

    def update_stats(nc, hc, ms):
        noise_lbl.configure(text=str(nc) if nc else "—")
        human_lbl.configure(text=str(hc) if hc else "—")
        mp = {
            "not trained": ("Not trained", W_AMBER),
            "training":    ("Training…",   ("#0067c0","#60cdff")),
            "ready":       ("Ready ✓",     W_GREEN),
            "failed":      ("Failed",      W_RED),
        }
        txt, col = mp.get(ms, ("—", W_TX4))
        model_lbl.configure(text=txt, text_color=col)
        root.update_idletasks()

    if os.path.exists("vad_model.pkl"):
        update_stats(0, 0, "ready")

    # ── Model info card ──
    sec_label(P, "// model_info")
    model_info_card = ctk.CTkFrame(P, fg_color=W_SURFACE, corner_radius=6,
                                    border_width=1, border_color=W_BD)
    model_info_card.pack(fill="x", pady=(0, 4))

    info_rows = {}
    for k, init in [
        ("algorithm",  "RandomForest · 300 trees"),
        ("features",   "69 · optimised"),
        ("trained_on", "—"),
        ("accuracy",   "—"),
        ("model_file", "vad_model.pkl"),
    ]:
        r = ctk.CTkFrame(model_info_card, fg_color=W_SURFACE)
        r.pack(fill="x", padx=12, pady=3)
        ctk.CTkLabel(r, text=k, font=FM, text_color=W_TX3,
                      width=120, anchor="w").pack(side="left")
        lbl = ctk.CTkLabel(r, text=init, font=FM, text_color=W_AC, anchor="w")
        lbl.pack(side="left")
        info_rows[k] = lbl
        ctk.CTkFrame(model_info_card, height=1, fg_color=W_BD).pack(fill="x", padx=12)

    def refresh_model_info():
        try:
            if os.path.exists("vad_model.pkl"):
                import joblib as jl
                b = jl.load("vad_model.pkl")
                m = b["model"] if isinstance(b, dict) else b
                info_rows["trained_on"].configure(text=f"{m.n_estimators} trees · {m.n_features_in_} features")
                info_rows["features"].configure(text=str(m.n_features_in_))
                info_rows["accuracy"].configure(text="see dashboard after classify")
        except Exception:
            pass

    refresh_model_info()

    train_btns = []

    def start_train():
        n, h = noise_e.get().strip(), human_e.get().strip()
        if not n or not h:
            messagebox.showwarning("Missing input",
                "Please select both noise and human folders."); return
        for b in train_btns: b.configure(state="disabled")
        set_prog(0); status_var.set("Training…")

        def done():
            for b in train_btns: b.configure(state="normal")
            status_var.set("Training complete")
            root.after(0, refresh_model_info)

        def dashboard_cb(d):
            root.after(100, lambda: show_dashboard(d))

        def stats_cb(nc, hc, ms):
            root.after(0, lambda: update_stats(nc, hc, ms))

        threading.Thread(
            target=train_model,
            args=(n, h, aug_var.get(), log, set_prog, done, dashboard_cb, stats_cb),
            daemon=True).start()

    br = ctk.CTkFrame(P, fg_color=W_BG)
    br.pack(fill="x", pady=6)

    tb = ctk.CTkButton(br, text="  ▶  TRAIN_MODEL",
                        width=180, height=36, font=FB,
                        fg_color=W_AC, hover_color=W_AC2,
                        text_color=W_AC_TX, corner_radius=5,
                        command=start_train)
    tb.pack(side="left", padx=(0, 8))
    train_btns.append(tb)

    def do_clear_cache():
        if messagebox.askyesno("Clear cache",
            "Delete all cached features?\n\n"
            "The next training will re-process all files from scratch."):
            clear_cache()
            log(f"{ts()} Cache cleared\n")

    ctk.CTkButton(br, text="  ⌫  CLEAR_CACHE",
                   width=140, height=36, font=FS,
                   fg_color=W_SURFACE, hover_color=W_LAYER,
                   border_width=1, border_color=W_BD2,
                   text_color=W_TX1, corner_radius=5,
                   command=do_clear_cache).pack(side="left")

    # ══════════════════════════════
    # CLASSIFY PANEL
    # ══════════════════════════════
    P = panels["classify"]

    sec_label(P, "// target_config")
    cc = win_card(P)
    cc.pack(fill="x", pady=(0, 4))
    model_e  = frow(cc, "🤖", "Model file (.pkl):",   "vad_model.pkl", True)
    divider(cc)
    input_e  = frow(cc, "📁", "Audio input folder:")
    divider(cc)
    output_e = frow(cc, "💾", "Output folder:",        "sorted_output")
    divider(cc)

    cr = ctk.CTkFrame(cc, fg_color=W_SURFACE)
    cr.pack(fill="x", padx=14, pady=8)
    ctk.CTkLabel(cr, text="🎯", font=ctk.CTkFont("Segoe UI", 14),
                  text_color=W_AC, width=22).pack(side="left", padx=(0, 10))
    ctk.CTkLabel(cr, text="Confidence threshold:", font=FL,
                  text_color=W_TX2, width=170, anchor="w").pack(side="left")
    conf_threshold_var = ctk.DoubleVar(value=0.85)
    conf_pct_lbl = ctk.CTkLabel(cr, text="85%",
                  font=ctk.CTkFont("Consolas", 13, "bold"),
                  text_color=W_AC, width=44)
    conf_pct_lbl.pack(side="left", padx=(0, 8))
    def on_threshold_change(v):
        conf_pct_lbl.configure(text=f"{int(float(v)*100)}%")
    ctk.CTkSlider(cr, variable=conf_threshold_var, from_=0.50, to=0.99,
                  width=160, height=16,
                  progress_color=W_AC, button_color=W_AC, button_hover_color=W_AC2,
                  command=on_threshold_change).pack(side="left", padx=(0, 8))
    ctk.CTkLabel(cr, text="50–99%", font=FS, text_color=W_TX3).pack(side="left")

    sec_label(P, "// output_routing")
    oc = win_card(P)
    oc.pack(fill="x", pady=(0, 4))

    for ic, nm, ds, col in [
        ("✅", "human\\",     f"Confirmed voice files — confidence ≥ threshold", W_GREEN),
        ("⚠️",  "uncertain\\", "Below threshold — review manually",               W_AMBER),
        ("🚫", "noise",      "Silently discarded, not copied anywhere",           W_TX3),
    ]:
        r = ctk.CTkFrame(oc, fg_color=W_SURFACE)
        r.pack(fill="x", padx=14, pady=7)
        ctk.CTkLabel(r, text=ic, font=ctk.CTkFont("Segoe UI", 13), width=22
                      ).pack(side="left", padx=(0, 10))
        ctk.CTkLabel(r, text=nm, font=ctk.CTkFont("Consolas", 12, "bold"),
                      text_color=col, width=96, anchor="w").pack(side="left")
        ctk.CTkLabel(r, text=ds, font=FS, text_color=W_TX2).pack(side="left")
        divider(oc)

    cls_btns = []

    def start_cls():
        m = model_e.get().strip()
        i = input_e.get().strip()
        o = output_e.get().strip()
        threshold = round(conf_threshold_var.get(), 2)
        if not i:
            messagebox.showwarning("Missing input", "Please select an audio input folder.")
            return
        if not o:
            messagebox.showwarning("Missing output", "Please select an output folder.")
            return
        for b in cls_btns: b.configure(state="disabled")
        set_prog(0); status_var.set("Classifying…")

        def done():
            for b in cls_btns: b.configure(state="normal")
            status_var.set("Classification complete")

        def cls_done_cb(summary):
            root.after(100, lambda: show_cls_dashboard(summary))

        threading.Thread(
            target=classify_sounds,
            args=(m, i, o, log, set_prog, done, cls_done_cb, threshold),
            daemon=True).start()

    cls_btn_row = ctk.CTkFrame(P, fg_color=W_BG)
    cls_btn_row.pack(anchor="w", pady=8)

    cb = ctk.CTkButton(cls_btn_row, text="  ▶  RUN_CLASSIFIER",
                        width=200, height=36, font=FB,
                        fg_color=W_AC, hover_color=W_AC2,
                        text_color=W_AC_TX, corner_radius=5,
                        command=start_cls)
    cb.pack(side="left", padx=(0, 8))
    cls_btns.append(cb)

    def export_log():
        import tkinter.filedialog as fd
        from datetime import datetime as dt
        fname = fd.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Text files","*.txt"),("All","*.*")],
            initialfile=f"vad_log_{dt.now().strftime('%Y%m%d_%H%M%S')}.txt")
        if fname:
            try:
                with open(fname, "w", encoding="utf-8") as f:
                    f.write(log_box.get("1.0", "end"))
                log(f"{ts()} Log exported to {fname}\n")
            except Exception as e:
                log(f"{ts()} Export failed: {e}\n")

    ctk.CTkButton(cls_btn_row, text="  💾  EXPORT_LOG",
                   width=150, height=36, font=FS,
                   fg_color=W_SURFACE, hover_color=W_LAYER,
                   border_width=1, border_color=W_BD2,
                   text_color=W_TX2, corner_radius=5,
                   command=export_log).pack(side="left", padx=(0, 8))

    def open_output_folder():
        import subprocess
        o = output_e.get().strip()
        if o and os.path.exists(o):
            subprocess.Popen(["explorer", os.path.realpath(o)])
        else:
            log(f"{ts()} Output folder not found: {o}\n")

    ctk.CTkButton(cls_btn_row, text="  📁  OPEN_FOLDER",
                   width=150, height=36, font=FS,
                   fg_color=W_SURFACE, hover_color=W_LAYER,
                   border_width=1, border_color=W_BD2,
                   text_color=W_TX2, corner_radius=5,
                   command=open_output_folder).pack(side="left")

    # ══════════════════════════════
    # DASHBOARD PANEL
    # ══════════════════════════════
    P = panels["dashboard"]

    dash_placeholder = ctk.CTkLabel(
        P, text="// run classifier first — results will appear here",
        font=ctk.CTkFont("Consolas", 12), text_color=W_TX4)
    dash_placeholder.pack(expand=True, pady=40)

    # Batch history button always visible
    def show_history():
        import json
        try:
            with open("vad_history.json") as f:
                history = json.load(f)
        except Exception:
            log(f"{ts()} No history found yet.\n"); return
        hist_win = ctk.CTkToplevel(root)
        hist_win.title("// batch_history")
        hist_win.geometry("700x400")
        hist_win.configure(fg_color=W_BG)
        ctk.CTkLabel(hist_win, text="// batch_history",
                      font=ctk.CTkFont("Consolas", 14, "bold"),
                      text_color=W_AC).pack(anchor="w", padx=16, pady=12)
        tbl = ctk.CTkScrollableFrame(hist_win, fg_color=W_SURFACE,
                                      scrollbar_button_color=W_BD2)
        tbl.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        hdr = ctk.CTkFrame(tbl, fg_color=W_SURFACE)
        hdr.pack(fill="x")
        for h, w in [("date", 160),("human", 60),("uncertain", 80),
                     ("discarded", 80),("total", 60),("input_dir", 220)]:
            ctk.CTkLabel(hdr, text=h.upper(), font=ctk.CTkFont("Consolas", 9, "bold"),
                          text_color=W_TX4, width=w, anchor="w").pack(side="left", padx=2)
        for entry in reversed(history):
            r = ctk.CTkFrame(tbl, fg_color=W_LAYER)
            r.pack(fill="x", pady=1)
            for val, w, col in [
                (entry.get("date","—"),         160, W_TX2),
                (str(entry.get("human",0)),      60,  W_AC),
                (str(entry.get("uncertain",0)),  80,  W_AMBER),
                (str(entry.get("discarded",0)),  80,  W_TX4),
                (str(entry.get("total",0)),      60,  W_TX2),
                (entry.get("input_dir","—")[-28:],220,W_TX3),
            ]:
                ctk.CTkLabel(r, text=val, font=FM, text_color=col,
                              width=w, anchor="w").pack(side="left", padx=2, pady=3)

    ctk.CTkButton(P, text="  📋  VIEW_BATCH_HISTORY",
                   width=210, height=30, font=FS,
                   fg_color=W_SURFACE, hover_color=W_LAYER,
                   border_width=1, border_color=W_BD2,
                   text_color=W_TX3, corner_radius=5,
                   command=show_history).pack(anchor="w", pady=(0, 8))
    dash_widgets = []

    def show_dashboard(d):
        try:
            _render_train_dashboard(d)
            switch_panel("dashboard")
        except Exception as e:
            log(f"{ts()} Train dashboard error: {e}\n")

    def _render_train_dashboard(d):
        dash_placeholder.pack_forget()
        for w in dash_widgets:
            try: w.destroy()
            except: pass
        dash_widgets.clear()

        P2 = panels["dashboard"]

        # ── Row 1: summary cards ──
        r1 = ctk.CTkFrame(P2, fg_color=W_BG)
        r1.pack(fill="x", pady=(0, 8))
        dash_widgets.append(r1)

        def _tc(parent, val, lbl, sub, col):
            c = ctk.CTkFrame(parent, fg_color=W_SURFACE,
                             corner_radius=8, border_width=1, border_color=W_BD)
            c.pack(side="left", expand=True, fill="x", padx=(0, 8))
            ctk.CTkLabel(c, text=str(val),
                          font=ctk.CTkFont("Segoe UI", 26, "bold"),
                          text_color=col).pack(pady=(14, 2))
            ctk.CTkLabel(c, text=lbl,
                          font=ctk.CTkFont("Segoe UI", 11, "bold"),
                          text_color=W_TX1).pack()
            ctk.CTkLabel(c, text=sub, font=FS, text_color=W_TX3).pack(pady=(2, 14))

        _tc(r1, f"{d['accuracy']*100:.1f}%", "Accuracy",     "test set",        W_AC)
        _tc(r1, d["total_samples"],           "Total Samples","incl. augmented", W_TX2)
        _tc(r1, d["noise_files"],             "Noise Files",  "training data",   W_TX3)
        _tc(r1, d["human_files"],             "Human Files",  "training data",   W_GREEN)

        # ── Row 2: metrics table + confusion matrix ──
        r2 = ctk.CTkFrame(P2, fg_color=W_BG)
        r2.pack(fill="x", pady=(0, 8))
        dash_widgets.append(r2)

        # Per-class metrics table
        mc = ctk.CTkFrame(r2, fg_color=W_SURFACE, corner_radius=8,
                           border_width=1, border_color=W_BD)
        mc.pack(side="left", fill="both", expand=True, padx=(0, 8))
        ctk.CTkLabel(mc, text="Per-Class Metrics",
                      font=ctk.CTkFont("Segoe UI", 12, "bold"),
                      text_color=W_TX2).pack(anchor="w", padx=14, pady=(12, 4))
        hdr = ctk.CTkFrame(mc, fg_color=W_BG)
        hdr.pack(fill="x", padx=14)
        for h, w in [("Class", 80), ("Precision", 90), ("Recall", 80), ("F1", 80)]:
            ctk.CTkLabel(hdr, text=h, font=ctk.CTkFont("Consolas", 9, "bold"),
                          text_color=W_TX3, width=w, anchor="w").pack(side="left", padx=2)
        ctk.CTkFrame(mc, height=1, fg_color=W_BD).pack(fill="x", padx=14, pady=2)
        for cls_name, prec, rec, f1, col in [
            ("noise", d["noise_precision"], d["noise_recall"], d["noise_f1"], W_TX3),
            ("human", d["human_precision"], d["human_recall"], d["human_f1"], W_GREEN),
        ]:
            row = ctk.CTkFrame(mc, fg_color=W_SURFACE)
            row.pack(fill="x", padx=14, pady=4)
            for val, w, c in [
                (cls_name,          80, col),
                (f"{prec*100:.1f}%", 90, W_TX2),
                (f"{rec*100:.1f}%",  80, W_TX2),
                (f"{f1*100:.1f}%",   80, W_TX2),
            ]:
                ctk.CTkLabel(row, text=val, font=FM, text_color=c,
                              width=w, anchor="w").pack(side="left", padx=2)
            ctk.CTkFrame(mc, height=1, fg_color=W_BD).pack(fill="x", padx=14)

        # Confusion matrix — custom tkinter widget, always crisp
        cm_card = ctk.CTkFrame(r2, fg_color=W_SURFACE, corner_radius=8,
                               border_width=1, border_color=W_BD)
        cm_card.pack(side="left", fill="both", expand=True)
        ctk.CTkLabel(cm_card, text="Confusion Matrix",
                      font=ctk.CTkFont("Segoe UI", 12, "bold"),
                      text_color=W_TX2).pack(anchor="w", padx=14, pady=(12, 6))
        dash_widgets.append(cm_card)

        raw_cm = d["cm"]
        tn = int(raw_cm[0, 0]); fp = int(raw_cm[0, 1])
        fn = int(raw_cm[1, 0]); tp = int(raw_cm[1, 1])

        # Light/dark color pairs for cells
        C_OK_BG  = ("#e6f5ec", "#001a08")
        C_OK_BD  = ("#8ecfa0", "#006622")
        C_OK_NUM = ("#1a7a3a", "#00ff41")
        C_ER_BG  = ("#fff3e0", "#1a0800")
        C_ER_BD  = ("#e0a060", "#cc4400")
        C_ER_NUM = ("#b35900", "#ff8800")

        g = ctk.CTkFrame(cm_card, fg_color=W_SURFACE)
        g.pack(expand=True, padx=16, pady=(0, 16))

        # "PREDICTED" span header
        ctk.CTkLabel(g, text="PREDICTED",
                      font=ctk.CTkFont("Consolas", 9, "bold"),
                      text_color=W_TX3).grid(row=0, column=2, columnspan=2, pady=(0, 2))

        # Column labels
        for c, lbl in enumerate(["NOISE", "HUMAN"], 2):
            ctk.CTkLabel(g, text=lbl, font=ctk.CTkFont("Consolas", 10, "bold"),
                          text_color=W_TX2, width=110, anchor="center"
                          ).grid(row=1, column=c, padx=4, pady=(0, 4))

        # "TRUE" vertical label + row labels
        ctk.CTkLabel(g, text="T\nR\nU\nE",
                      font=ctk.CTkFont("Consolas", 9, "bold"),
                      text_color=W_TX3).grid(row=2, column=0, rowspan=2, padx=(0, 2))
        for r, lbl in enumerate(["NOISE", "HUMAN"], 2):
            ctk.CTkLabel(g, text=lbl, font=ctk.CTkFont("Consolas", 10, "bold"),
                          text_color=W_TX2, width=52, anchor="e"
                          ).grid(row=r, column=1, padx=(0, 6), pady=4)

        # 2×2 cells: (grid_row, grid_col, value, tag, is_correct)
        for gr, gc, val, tag, ok in [
            (2, 2, tn, "TRUE NEG",  True),
            (2, 3, fp, "FALSE POS", False),
            (3, 2, fn, "FALSE NEG", False),
            (3, 3, tp, "TRUE POS",  True),
        ]:
            bg  = C_OK_BG  if ok else C_ER_BG
            bd  = C_OK_BD  if ok else C_ER_BD
            num = C_OK_NUM if ok else C_ER_NUM
            cell = ctk.CTkFrame(g, fg_color=bg, corner_radius=8,
                                 border_width=2, border_color=bd,
                                 width=110, height=76)
            cell.grid(row=gr, column=gc, padx=4, pady=4)
            cell.pack_propagate(False)
            ctk.CTkLabel(cell, text=str(val),
                          font=ctk.CTkFont("Segoe UI", 32, "bold"),
                          text_color=num).pack(pady=(8, 0))
            ctk.CTkLabel(cell, text=tag,
                          font=ctk.CTkFont("Consolas", 8),
                          text_color=W_TX3).pack()

    def show_cls_dashboard(summary):
        try:
            _render_cls_dashboard(summary)
            switch_panel("dashboard")
        except Exception as e:
            log(f"{ts()} Dashboard error: {e}\n")

    def _render_cls_dashboard(summary):
        dash_placeholder.pack_forget()
        for w in dash_widgets:
            try: w.destroy()
            except: pass
        dash_widgets.clear()

        results       = summary["results"]
        counts        = summary["counts"]
        total         = summary["total"]
        threshold_pct = int(summary.get("threshold", 0.85) * 100)

        human_n     = counts["human"]
        uncertain_n = counts["uncertain"]
        discard_n   = counts["noise_discarded"]
        error_n     = counts["error"]

        def dc(parent):
            return ctk.CTkFrame(parent, fg_color=W_SURFACE,
                                 corner_radius=8, border_width=1, border_color=W_BD)

        P2 = panels["dashboard"]

        # ── Row 1: 4 summary cards ──
        r1 = ctk.CTkFrame(P2, fg_color=W_BG)
        r1.pack(fill="x", pady=(0, 8))
        dash_widgets.append(r1)

        def scard(parent, val, lbl, sub, col):
            c = dc(parent)
            c.pack(side="left", expand=True, fill="x", padx=(0, 8))
            ctk.CTkLabel(c, text=str(val),
                          font=ctk.CTkFont("Segoe UI", 26, "bold"),
                          text_color=col).pack(pady=(14, 2))
            ctk.CTkLabel(c, text=lbl,
                          font=ctk.CTkFont("Segoe UI", 11, "bold"),
                          text_color=W_TX1).pack()
            ctk.CTkLabel(c, text=sub, font=FS,
                          text_color=W_TX3).pack(pady=(2, 14))

        scard(r1, total,       "Total Files",  "processed",                          W_AC)
        scard(r1, human_n,     "Human",        f"confirmed voice ≥ {threshold_pct}%", W_GREEN)
        scard(r1, uncertain_n, "Uncertain",    "needs review",                        W_AMBER)
        scard(r1, discard_n,   "Discarded",    "classified as noise",                 W_TX3)

        # ── Row 2: Confidence chart + per-file table ──
        r2 = ctk.CTkFrame(P2, fg_color=W_BG)
        r2.pack(fill="both", expand=True)
        dash_widgets.append(r2)

        # Confidence distribution chart
        if HAS_MPL and results:
            chart_card = dc(r2)
            chart_card.pack(side="left", fill="both", expand=True, padx=(0, 8))

            dark  = is_dark[0]
            bg    = "#202020" if dark else "#f9f9f9"
            panel = "#2c2c2c" if dark else "#ffffff"
            txt   = "#ffffff" if dark else "#1a1a1a"
            muted = "#888888" if dark else "#909090"
            grn   = "#6ccb5f" if dark else "#107c10"
            amb   = "#fca000" if dark else "#ca5010"
            gry   = "#555555" if dark else "#c0c0c0"

            human_confs     = [r["confidence"] for r in results if r["dest"] == "human"]
            uncertain_confs = [r["confidence"] for r in results if r["dest"] == "uncertain"]
            discard_confs   = [r["confidence"] for r in results if r["dest"] == "noise_discarded"]

            fig, ax = plt.subplots(figsize=(4.5, 3.0), facecolor=bg)
            ax.set_facecolor(panel)

            bins = list(range(50, 105, 5))
            if human_confs:
                ax.hist(human_confs,     bins=bins, color=grn, alpha=0.85,
                        label=f"Human ({len(human_confs)})",     edgecolor="none")
            if uncertain_confs:
                ax.hist(uncertain_confs, bins=bins, color=amb, alpha=0.75,
                        label=f"Uncertain ({len(uncertain_confs)})", edgecolor="none")
            if discard_confs:
                ax.hist(discard_confs,   bins=bins, color=gry, alpha=0.65,
                        label=f"Discarded ({len(discard_confs)})",   edgecolor="none")

            ax.axvline(x=threshold_pct, color=("#60cdff" if dark else "#0067c0"),
                       linestyle="--", linewidth=1.2, label=f"{threshold_pct}% threshold")
            ax.set_title("Confidence Distribution", color=txt, fontsize=10, pad=8)
            ax.set_xlabel("Confidence %", color=muted, fontsize=8)
            ax.set_ylabel("File count",   color=muted, fontsize=8)
            ax.tick_params(colors=muted, labelsize=8)
            ax.legend(fontsize=7, facecolor=panel, edgecolor=muted,
                      labelcolor=txt, framealpha=0.8)
            for sp in ax.spines.values():
                sp.set_edgecolor("#3d3d3d" if dark else "#e5e5e5")
            fig.tight_layout(pad=1.5)

            canvas = FigureCanvasTkAgg(fig, master=chart_card)
            canvas.draw()
            canvas.get_tk_widget().pack(fill="both", expand=True, padx=6, pady=6)
            dash_widgets.append(canvas.get_tk_widget())
            plt.close(fig)

        # Per-file scrollable table
        table_card = dc(r2)
        table_card.pack(side="left", fill="both", expand=True)

        ctk.CTkLabel(table_card, text="Per-file Results",
                      font=ctk.CTkFont("Segoe UI", 12, "bold"),
                      text_color=W_TX2).pack(anchor="w", padx=14, pady=(12, 4))

        # Table header
        hdr = ctk.CTkFrame(table_card, fg_color=W_BG)
        hdr.pack(fill="x", padx=14)
        for col_txt, col_w in [("File", 180), ("Result", 80), ("Confidence", 80)]:
            ctk.CTkLabel(hdr, text=col_txt,
                          font=ctk.CTkFont("Segoe UI", 10, "bold"),
                          text_color=W_TX3, width=col_w, anchor="w"
                          ).pack(side="left", padx=(0, 4))

        ctk.CTkFrame(table_card, height=1, fg_color=W_BD).pack(fill="x", padx=14, pady=2)

        # Scrollable rows
        tbl_scroll = ctk.CTkScrollableFrame(
            table_card, fg_color=W_SURFACE,
            scrollbar_button_color=("#d0d0d0","#505050"),
            scrollbar_button_hover_color=("#a0a0a0","#707070"))
        tbl_scroll.pack(fill="both", expand=True, padx=6, pady=(0, 6))
        dash_widgets.append(tbl_scroll)

        # Export buttons row
        exp_row = ctk.CTkFrame(P2, fg_color=W_BG)
        exp_row.pack(fill="x", pady=(6, 0))
        dash_widgets.append(exp_row)

        def export_uncertain():
            import tkinter.filedialog as fd
            uncertain_files = [r["file"] for r in results if r["dest"] == "uncertain"]
            if not uncertain_files:
                log(f"{ts()} No uncertain files to export.\n"); return
            fname = fd.asksaveasfilename(
                defaultextension=".txt",
                filetypes=[("Text files","*.txt")],
                initialfile="uncertain_files.txt")
            if fname:
                with open(fname, "w") as f:
                    f.write("\n".join(uncertain_files))
                log(f"{ts()} Exported {len(uncertain_files)} uncertain filenames\n")

        def copy_uncertain():
            uncertain_files = [r["file"] for r in results if r["dest"] == "uncertain"]
            root.clipboard_clear()
            root.clipboard_append("\n".join(uncertain_files))
            log(f"{ts()} {len(uncertain_files)} uncertain filenames copied to clipboard\n")

        ctk.CTkButton(exp_row, text="  📋  COPY_UNCERTAIN_LIST",
                       width=210, height=32, font=FS,
                       fg_color=W_SURFACE, hover_color=W_LAYER,
                       border_width=1, border_color=W_BD2,
                       text_color=W_TX2, corner_radius=5,
                       command=copy_uncertain).pack(side="left", padx=(0, 8))

        ctk.CTkButton(exp_row, text="  💾  SAVE_UNCERTAIN_LIST",
                       width=210, height=32, font=FS,
                       fg_color=W_SURFACE, hover_color=W_LAYER,
                       border_width=1, border_color=W_BD2,
                       text_color=W_TX2, corner_radius=5,
                       command=export_uncertain).pack(side="left", padx=(0, 8))

        def export_csv():
            import csv
            import tkinter.filedialog as fd
            from datetime import datetime as dt
            fname = fd.asksaveasfilename(
                defaultextension=".csv",
                filetypes=[("CSV files", "*.csv"), ("All", "*.*")],
                initialfile=f"vad_results_{dt.now().strftime('%Y%m%d_%H%M%S')}.csv")
            if fname:
                try:
                    with open(fname, "w", newline="", encoding="utf-8") as f:
                        writer = csv.DictWriter(
                            f, fieldnames=["file", "dest", "confidence", "human_prob", "noise_prob"])
                        writer.writeheader()
                        writer.writerows(results)
                    log(f"{ts()} Results exported to {fname}\n")
                except Exception as e:
                    log(f"{ts()} CSV export failed: {e}\n")

        ctk.CTkButton(exp_row, text="  📊  EXPORT_CSV",
                       width=160, height=32, font=FS,
                       fg_color=W_SURFACE, hover_color=W_LAYER,
                       border_width=1, border_color=W_BD2,
                       text_color=W_TX2, corner_radius=5,
                       command=export_csv).pack(side="left")

        dest_colors = {
            "human":           W_GREEN,
            "uncertain":       W_AMBER,
            "noise_discarded": W_TX4,
        }
        dest_labels = {
            "human":           "HUMAN",
            "uncertain":       "UNCERTAIN",
            "noise_discarded": "DISCARDED",
        }

        for r in results:
            row = ctk.CTkFrame(tbl_scroll, fg_color=W_SURFACE)
            row.pack(fill="x", pady=1)
            col = dest_colors.get(r["dest"], W_TX3)

            # Filename (truncated)
            fname = r["file"][:28] + "…" if len(r["file"]) > 28 else r["file"]
            ctk.CTkLabel(row, text=fname, font=FM,
                          text_color=W_TX2, width=180, anchor="w"
                          ).pack(side="left", padx=(4, 4))

            # Result badge
            ctk.CTkLabel(row, text=dest_labels.get(r["dest"], r["dest"]),
                          font=ctk.CTkFont("Segoe UI", 10, "bold"),
                          text_color=col, width=80, anchor="w"
                          ).pack(side="left", padx=(0, 4))

            # Confidence
            ctk.CTkLabel(row, text=f"{r['confidence']}%",
                          font=ctk.CTkFont("Consolas", 10),
                          text_color=col, width=60, anchor="e"
                          ).pack(side="left")

            ctk.CTkFrame(tbl_scroll, height=1, fg_color=W_BD).pack(fill="x")

    # ══════════════════════════════
    # ABOUT PANEL — CMD style terminal guide
    # ══════════════════════════════
    P = panels["about"]

    ABOUT_TEXT = """
VAD_SYSTEM v3.0 — Voice Activity Detector
© 2026 Sxxiif · All Rights Reserved
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

DESCRIPTION
  A machine learning system for detecting human voice activity
  in audio recordings across various environments.
  Uses a Random Forest classifier with 69 acoustic features
  optimised for voice detection in noisy signal environments.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
HOW TO USE — FIRST TIME
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  STEP 1 → PREPARE DATASET
    Create two folders on your machine:
      dataset/noise/    <- .wav files with background noise / empty carrier
      dataset/human/    <- .wav files with human voice recordings

    For best results, include diverse noise types:
      noise/   -> background noise, static, signal interference,
                  empty carriers, tones with no speech
      human/   -> clean voice, voice with background noise,
                  voice in various recording conditions

    Minimum recommended: 100+ files per class
    More data = better accuracy

  STEP 2 → TRAIN THE MODEL  [F5]
    Go to: 🧠 Train Model
    → Select your noise folder
    → Select your human voice folder
    → Toggle augmentation ON (recommended)
    → Click TRAIN_MODEL or press F5

    Training generates: vad_model.pkl
    The cache (vad_cache/) speeds up future retraining.
    Only new files are reprocessed — existing ones load instantly.

  STEP 3 → CLASSIFY AUDIO  [F6]
    Go to: 📂 Run Classifier
    → Select the model file (vad_model.pkl)
    → Select the folder of unlabeled .wav files
    → Select where to save output
    → Click RUN_CLASSIFIER or press F6

  STEP 4 → REVIEW RESULTS  [F1]
    Go to: 📊 Dashboard (auto-opens after classification)
    → Confidence distribution chart shows model certainty
    → Per-file table shows each result
    → Export uncertain list for manual review

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
OUTPUT FOLDERS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  sorted_output/human/      <- confidence >= threshold  confirmed voice
  sorted_output/uncertain/  <- confidence < threshold  — review manually
  noise                      <- silently discarded, not copied

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
KEYBOARD SHORTCUTS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  F5        →  Start Training
  F6        →  Run Classifier
  F1        →  Open Dashboard
  ESC       →  Clear Log

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TIPS FOR BETTER ACCURACY
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  → Add more voice samples if many files land in uncertain/
    The model needs more variety to improve confidence

  → If most files are uncertain, your model needs more
    training data — add 50-100 more examples per class

  → Delete vad_cache/ and retrain if you update features.py

  → Augmentation ON is recommended — it makes the model
    robust to noisy recordings automatically

  → Adjust the confidence threshold slider (default 85%) in
    Run Classifier — lower it to catch more uncertain files

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TECHNICAL SPECIFICATIONS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  Algorithm     Random Forest · 300 trees · balanced weights
  Features      69 optimised acoustic features
  Processing    Parallel · uses all available CPU cores
  Cache         Two-level (original + augmented)
  Threshold     50–99% adjustable (default 85%)
  Audio types   clean voice, noisy recordings, mixed audio
  Audio format  .wav files (any sample rate, mono)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
DEPENDENCIES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  pip install librosa scikit-learn joblib
              customtkinter numpy matplotlib
              Pillow  (for app icon)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

    about_term = scrolledtext.ScrolledText(
        P, font=("Consolas", 10),
        bg="#000000", fg="#00ff41",
        insertbackground="#00ff41",
        selectbackground="#003d12",
        borderwidth=1, relief="solid",
        wrap="word", height=30)
    about_term.pack(fill="both", expand=True)
    about_term.insert("end", ABOUT_TEXT.strip())
    about_term.configure(state="disabled")

    # ══════════════════════════════
    # SHARED BOTTOM
    # ══════════════════════════════
    ctk.CTkFrame(root, height=1, fg_color=W_BD).pack(fill="x")

    prog_var = ctk.DoubleVar(value=0.0)
    prog_pct_var = ctk.StringVar(value="")

    prog_row = ctk.CTkFrame(root, fg_color=W_BG, corner_radius=0)
    prog_row.pack(fill="x")

    ctk.CTkProgressBar(prog_row, variable=prog_var, height=4,
                        corner_radius=0,
                        fg_color=("#d8d8d8","#0a0f0a"),
                        progress_color=("#1a7a3a","#00ff41")).pack(side="left", fill="x", expand=True)

    ctk.CTkLabel(prog_row, textvariable=prog_pct_var,
                  font=ctk.CTkFont("Consolas", 10),
                  text_color=W_AC, width=40, anchor="e").pack(side="left", padx=(4,8))

    log_frame = ctk.CTkFrame(root, fg_color=W_BG, corner_radius=0)
    log_frame.pack(fill="x", padx=20, pady=(6, 4))

    log_box = scrolledtext.ScrolledText(
        log_frame, height=9,
        bg="#000000", fg="#00ff41",
        insertbackground="#00ff41",
        font=("Consolas", 10),
        borderwidth=1, relief="solid",
        selectbackground="#003d12")
    log_box.pack(fill="x")
    log_box_ref[0] = log_box  # register for theme toggle

    ctrl = ctk.CTkFrame(log_frame, fg_color=W_BG)
    ctrl.pack(fill="x", pady=(4, 0))
    ctk.CTkLabel(ctrl, textvariable=status_var,
                  font=FS, text_color=W_TX3).pack(side="left")
    ctk.CTkButton(ctrl, text="Clear Log", width=80, height=24,
                   font=FS, fg_color=W_SURFACE, hover_color=W_LAYER,
                   border_width=1, border_color=W_BD2,
                   text_color=W_TX1, corner_radius=5,
                   command=lambda: log_box.delete("1.0","end")).pack(side="right")

    def log(msg):
        def _do():
            log_box.insert("end", msg)
            log_box.see("end")
        root.after(0, _do)

    def set_prog(v):
        def _do():
            prog_var.set(v)
            if v <= 0:
                prog_pct_var.set("")
            elif v >= 1.0:
                prog_pct_var.set("100%")
            else:
                prog_pct_var.set(f"{int(v*100)}%")
        root.after(0, _do)

    # ── Status bar (Windows style, blue) ──
    sbar = ctk.CTkFrame(root, fg_color=W_STATUS, corner_radius=0, height=24)
    sbar.pack(fill="x", side="bottom")
    sbar.pack_propagate(False)
    ctk.CTkLabel(sbar, text=f"VAD_SYSTEM v3.0  ·  © 2026 SXXIIF  ·  ML-POWERED  ·  {FEATURE_COUNT} FEATURES",
                  font=FS, text_color=("#ffffff","#003366")).pack(side="left", padx=14)

    switch_panel("train")

    # Keyboard shortcuts
    def kb_train(e):
        if str(train_btns[0].cget("state")) == "normal": start_train()
    def kb_classify(e):
        if str(cls_btns[0].cget("state")) == "normal": start_cls()
    root.bind("<F5>", kb_train)
    root.bind("<F6>", kb_classify)
    root.bind("<F1>", lambda e: switch_panel("dashboard"))
    root.bind("<Escape>", lambda e: log_box.delete("1.0","end"))

    # Drag & Drop — disabled (tkinterdnd2 incompatible with customtkinter on Python 3.14)
    # To enable: use Python 3.11 + pip install tkinterdnd2
    pass

    root.mainloop()


if __name__ == "__main__":
    main()
