#!/usr/bin/env python3
"""
即時中文語音 → 中英雙語字幕
Pipeline：麥克風 → Whisper large-v3-turbo（中文辨識）→ Qwen2.5-14B 4-bit（翻譯）→ 浮動視窗
關閉程式時自動將逐字稿儲存至桌面
"""

import tkinter as tk
from tkinter import ttk
import threading
import queue
import datetime
import os
import numpy as np
import sounddevice as sd
import mlx_whisper
from mlx_lm import load, generate
from mlx_qwen3_asr import Session as Qwen3Session

# ── 設定 ──────────────────────────────────────────────────
SAMPLE_RATE    = 16000
CHUNK_SEC      = 4
SILENCE_THRESH = 0.005
MAX_PAIRS      = 3
MAX_NEW_TOKENS = 120
DESKTOP        = os.path.expanduser("~/Desktop")

# 執行期由選單決定
STT_MODEL      = "mlx-community/whisper-large-v3-mlx"
STT_BACKEND    = "whisper"   # "whisper" | "qwen3asr"
QWEN_MODEL     = "mlx-community/Qwen2.5-14B-Instruct-4bit"

# ── 可用模型清單 ───────────────────────────────────────────
STT_MODELS: dict[str, dict] = {
    # ── Whisper 系列 ──────────────────────────────────────
    "Whisper Tiny  (快速，準確度低，~0.1GB)":
        {"repo": "mlx-community/whisper-tiny-mlx",
         "mem": "~0.1GB", "backend": "whisper"},
    "Whisper Base  (均衡，~0.3GB)":
        {"repo": "mlx-community/whisper-base-mlx",
         "mem": "~0.3GB", "backend": "whisper"},
    "Whisper Small (~0.6GB)":
        {"repo": "mlx-community/whisper-small-mlx",
         "mem": "~0.6GB", "backend": "whisper"},
    "Whisper Medium (~1.5GB)":
        {"repo": "mlx-community/whisper-medium-mlx",
         "mem": "~1.5GB", "backend": "whisper"},
    "Whisper Large-v3 Turbo (快速高品質，~2GB)":
        {"repo": "mlx-community/whisper-large-v3-turbo",
         "mem": "~2GB",  "backend": "whisper"},
    "Whisper Large-v3 ★ 最高品質，~3GB)":
        {"repo": "mlx-community/whisper-large-v3-mlx",
         "mem": "~3GB",  "backend": "whisper"},
    # ── Qwen3-ASR 系列（中文優化，原生 MLX）────────────────
    "Qwen3-ASR 0.6B  (中文優化，超越 Whisper，~1GB)":
        {"repo": "mlx-community/Qwen3-ASR-0.6B-8bit",
         "mem": "~1GB",  "backend": "qwen3asr"},
    "Qwen3-ASR 1.7B ★ 中文最佳，~3GB)":
        {"repo": "mlx-community/Qwen3-ASR-1.7B-8bit",
         "mem": "~3GB",  "backend": "qwen3asr"},
}

TRANSLATE_MODELS: dict[str, dict] = {
    "Qwen2.5-7B  (快速，~4GB)":
        {"repo": "mlx-community/Qwen2.5-7B-Instruct-4bit",  "mem": "~4GB"},
    "Qwen2.5-14B ★ 高品質，~8GB)":
        {"repo": "mlx-community/Qwen2.5-14B-Instruct-4bit", "mem": "~8GB"},
    "Qwen2.5-32B (極高品質，~18GB)":
        {"repo": "mlx-community/Qwen2.5-32B-Instruct-4bit", "mem": "~18GB"},
}
# ─────────────────────────────────────────────────────────

audio_q  : queue.Queue = queue.Queue()
chinese_q: queue.Queue = queue.Queue()  # (zh_text,) 等待翻譯
display_q: queue.Queue = queue.Queue()  # (zh_text, en_text) 等待顯示

running = True
muted   = False
qwen_model      = None
qwen_tokenizer  = None
qwen3_session: Qwen3Session | None = None   # Qwen3-ASR Session

# 完整逐字稿紀錄 [(timestamp, zh, en), ...]
transcript: list[tuple[str, str, str]] = []


# ── 音訊擷取 ─────────────────────────────────────────────

def audio_callback(indata, frames, time_info, status):
    if not muted:
        audio_q.put(indata.copy())


# ── STT 辨識執行緒 ────────────────────────────────────────

def transcribe_worker():
    buffer = np.empty((0,), dtype=np.float32)
    chunk_samples = SAMPLE_RATE * CHUNK_SEC

    while running:
        try:
            chunk = audio_q.get(timeout=0.5)
            buffer = np.concatenate([buffer, chunk.flatten()])
        except queue.Empty:
            pass

        if len(buffer) < chunk_samples:
            continue

        segment, buffer = buffer[:chunk_samples], buffer[chunk_samples:]

        if np.abs(segment).mean() < SILENCE_THRESH:
            continue

        try:
            if STT_BACKEND == "qwen3asr":
                result = qwen3_session.transcribe(segment, language="Chinese")
                zh = result.text.strip()
            else:
                result = mlx_whisper.transcribe(
                    segment,
                    path_or_hf_repo=STT_MODEL,
                    language="zh",
                    task="transcribe",
                    fp16=False,
                )
                zh = result.get("text", "").strip()

            if zh:
                chinese_q.put(zh)
        except Exception as e:
            display_q.put(("", f"[STT error] {e}"))


# ── Qwen 翻譯執行緒 ──────────────────────────────────────

def translate_worker():
    while running:
        try:
            zh = chinese_q.get(timeout=0.5)
        except queue.Empty:
            continue

        try:
            messages = [
                {
                    "role": "system",
                    "content": (
                        "You are a professional simultaneous interpreter. "
                        "Translate the following Chinese speech into natural, fluent English. "
                        "Output ONLY the English translation, nothing else."
                    ),
                },
                {"role": "user", "content": zh},
            ]
            prompt = qwen_tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
            en = generate(
                qwen_model, qwen_tokenizer,
                prompt=prompt, max_tokens=MAX_NEW_TOKENS, verbose=False,
            ).strip()

            if en:
                ts = datetime.datetime.now().strftime("%H:%M:%S")
                transcript.append((ts, zh, en))
                display_q.put((zh, en))
        except Exception as e:
            display_q.put(("", f"[Translation error] {e}"))


# ── 儲存逐字稿 ───────────────────────────────────────────

def save_transcript():
    if not transcript:
        print("無逐字稿內容，略過儲存。")
        return

    now = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    path = os.path.join(DESKTOP, f"逐字稿_{now}.txt")

    with open(path, "w", encoding="utf-8") as f:
        f.write(f"即時中英逐字稿\n")
        f.write(f"錄製時間：{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 60 + "\n\n")
        for ts, zh, en in transcript:
            f.write(f"[{ts}]\n")
            f.write(f"中文：{zh}\n")
            f.write(f"英文：{en}\n\n")

    print(f"\n逐字稿已儲存至：{path}")


# ── 浮動字幕視窗 ─────────────────────────────────────────

FONT_EN_DEFAULT = 24
FONT_ZH_RATIO   = 0.6   # 中文字體 = 英文字體 × 此比例
FONT_MIN        = 10
FONT_MAX        = 60
FONT_STEP       = 2

class SubtitleWindow:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.pairs: list[tuple[str, str]] = []
        self._en_size = FONT_EN_DEFAULT

        root.title("即時字幕")
        root.configure(bg="#111111")
        root.attributes("-topmost", True)
        root.attributes("-alpha", 0.90)
        root.overrideredirect(True)
        root.geometry("980x270+60+800")

        # 鍵盤快速鍵
        root.bind("<Command-equal>", lambda e: self._resize(+FONT_STEP))
        root.bind("<Command-plus>",  lambda e: self._resize(+FONT_STEP))
        root.bind("<Command-minus>", lambda e: self._resize(-FONT_STEP))

        # ── 字幕區（可拖移）────────────────────────────────
        subtitle_area = tk.Frame(root, bg="#111111")
        subtitle_area.pack(fill="both", expand=True)
        subtitle_area.bind("<ButtonPress-1>", self._drag_start)
        subtitle_area.bind("<B1-Motion>",     self._drag_motion)

        # 關閉按鈕
        close_btn = tk.Button(
            subtitle_area, text="✕", command=self._quit,
            font=("Helvetica Neue", 13), fg="#555", bg="#111111",
            relief="flat", cursor="hand2", activeforeground="white",
            activebackground="#111111",
        )
        close_btn.place(relx=1.0, rely=0.0, anchor="ne")

        # 中文標籤
        self.zh_label = tk.Label(
            subtitle_area, text="",
            font=self._zh_font(), fg="#AAAAAA", bg="#111111",
            wraplength=950, justify="left", padx=14, pady=2, anchor="w",
        )
        self.zh_label.pack(fill="x")
        self.zh_label.bind("<ButtonPress-1>", self._drag_start)
        self.zh_label.bind("<B1-Motion>",     self._drag_motion)

        tk.Frame(subtitle_area, bg="#2a2a2a", height=1).pack(fill="x", padx=14)

        # 英文標籤
        self.en_label = tk.Label(
            subtitle_area, text="Loading models...",
            font=self._en_font(), fg="white", bg="#111111",
            wraplength=950, justify="left", padx=14, pady=8, anchor="w",
        )
        self.en_label.pack(fill="both", expand=True)
        self.en_label.bind("<ButtonPress-1>", self._drag_start)
        self.en_label.bind("<B1-Motion>",     self._drag_motion)

        # ── 控制列 ─────────────────────────────────────────
        ctrl = tk.Frame(root, bg="#1c1c1c", height=36)
        ctrl.pack(fill="x", side="bottom")
        ctrl.pack_propagate(False)

        # Mute 按鈕
        self._mute_btn = tk.Button(
            ctrl, text="🎙  LIVE", width=9,
            font=("Helvetica Neue", 12, "bold"),
            fg="#2ecc71", bg="#1c1c1c", relief="flat",
            cursor="hand2", activebackground="#1c1c1c",
            command=self._toggle_mute,
        )
        self._mute_btn.pack(side="left", padx=(12, 4), pady=4)

        # 分隔
        tk.Frame(ctrl, bg="#333333", width=1).pack(side="left", fill="y", pady=6)

        # 字體縮小按鈕
        tk.Button(
            ctrl, text="A−", width=3,
            font=("Helvetica Neue", 13), fg="#aaaaaa", bg="#1c1c1c",
            relief="flat", cursor="hand2", activeforeground="white",
            activebackground="#1c1c1c",
            command=lambda: self._resize(-FONT_STEP),
        ).pack(side="left", padx=(8, 2), pady=4)

        # 字體放大按鈕
        tk.Button(
            ctrl, text="A+", width=3,
            font=("Helvetica Neue", 13, "bold"), fg="#aaaaaa", bg="#1c1c1c",
            relief="flat", cursor="hand2", activeforeground="white",
            activebackground="#1c1c1c",
            command=lambda: self._resize(+FONT_STEP),
        ).pack(side="left", padx=(2, 8), pady=4)

        self._poll()

    # ── 字型 ───────────────────────────────────────────────

    def _en_font(self):
        return ("Helvetica Neue", self._en_size, "bold")

    def _zh_font(self):
        return ("Helvetica Neue", max(FONT_MIN, int(self._en_size * FONT_ZH_RATIO)))

    def _resize(self, delta: int):
        self._en_size = max(FONT_MIN, min(FONT_MAX, self._en_size + delta))
        self.en_label.config(font=self._en_font())
        self.zh_label.config(font=self._zh_font())
        # 讓 tkinter 重新計算所需高度，再同步視窗大小
        self.root.update_idletasks()
        w = self.root.winfo_width()
        h = self.root.winfo_reqheight()
        x = self.root.winfo_x()
        y = self.root.winfo_y()
        self.root.geometry(f"{w}x{h}+{x}+{y}")

    # ── Mute ───────────────────────────────────────────────

    def _toggle_mute(self):
        global muted
        muted = not muted
        if muted:
            self._mute_btn.config(text="🔇  MUTED", fg="#e74c3c")
            self.root.attributes("-alpha", 0.55)
        else:
            self._mute_btn.config(text="🎙  LIVE",  fg="#2ecc71")
            self.root.attributes("-alpha", 0.90)

    # ── 拖移 ───────────────────────────────────────────────

    def _drag_start(self, event):
        self._x, self._y = event.x, event.y

    def _drag_motion(self, event):
        x = self.root.winfo_x() + (event.x - self._x)
        y = self.root.winfo_y() + (event.y - self._y)
        self.root.geometry(f"+{x}+{y}")

    # ── 輪詢新字幕 ─────────────────────────────────────────

    def _poll(self):
        updated = False
        try:
            while True:
                zh, en = display_q.get_nowait()
                self.pairs.append((zh, en))
                if len(self.pairs) > MAX_PAIRS:
                    self.pairs = self.pairs[-MAX_PAIRS:]
                updated = True
        except queue.Empty:
            pass

        if updated:
            self.zh_label.config(text="\n".join(p[0] for p in self.pairs if p[0]))
            self.en_label.config(text="\n".join(p[1] for p in self.pairs if p[1]))

        self.root.after(150, self._poll)

    def _quit(self):
        global running
        running = False
        self.root.destroy()


# ── 模型選擇視窗 ──────────────────────────────────────────

class SetupWindow:
    """啟動時的模型選擇 + 載入進度視窗"""

    BG = "#1a1a1a"
    BG2 = "#242424"
    FG = "#ffffff"
    FG2 = "#888888"
    ACCENT = "#3b82f6"

    def __init__(self, root: tk.Tk):
        self.root = root
        self._phase = "select"   # "select" | "loading"

        root.title("MLX 字幕")
        root.configure(bg=self.BG)
        root.attributes("-topmost", True)
        root.resizable(False, False)
        root.geometry("500x320+660+380")

        self._build_select()

    # ── 選擇畫面 ───────────────────────────────────────────

    def _build_select(self):
        PX = 28  # 水平 padding

        # 標題
        tk.Label(self.root, text="MLX 即時字幕",
                 font=("Helvetica Neue", 20, "bold"),
                 fg=self.FG, bg=self.BG).pack(pady=(22, 4))
        tk.Label(self.root, text="選擇語音辨識與翻譯模型後開始",
                 font=("Helvetica Neue", 12), fg=self.FG2, bg=self.BG).pack(pady=(0, 18))

        # ttk 樣式
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Dark.TCombobox",
                        fieldbackground=self.BG2, background=self.BG2,
                        foreground=self.FG, selectbackground=self.BG2,
                        selectforeground=self.FG, bordercolor="#444",
                        arrowcolor=self.FG2, padding=6)

        # STT 選單
        tk.Label(self.root, text="語音辨識模型（STT）",
                 font=("Helvetica Neue", 12), fg=self.FG2, bg=self.BG,
                 anchor="w").pack(fill="x", padx=PX)
        self._stt_var = tk.StringVar()
        stt_keys = list(STT_MODELS.keys())
        default_stt = next(k for k in stt_keys if "Large-v3 ★" in k)
        self._stt_var.set(default_stt)
        stt_cb = ttk.Combobox(self.root, textvariable=self._stt_var,
                              values=stt_keys, state="readonly",
                              style="Dark.TCombobox", width=52)
        stt_cb.pack(fill="x", padx=PX, pady=(2, 12))
        self._stt_var.trace_add("write", self._update_mem)

        # 翻譯選單
        tk.Label(self.root, text="翻譯模型",
                 font=("Helvetica Neue", 12), fg=self.FG2, bg=self.BG,
                 anchor="w").pack(fill="x", padx=PX)
        self._qwen_var = tk.StringVar()
        qwen_keys = list(TRANSLATE_MODELS.keys())
        default_qwen = next(k for k in qwen_keys if "14B ★" in k)
        self._qwen_var.set(default_qwen)
        qwen_cb = ttk.Combobox(self.root, textvariable=self._qwen_var,
                               values=qwen_keys, state="readonly",
                               style="Dark.TCombobox", width=52)
        qwen_cb.pack(fill="x", padx=PX, pady=(2, 14))
        self._qwen_var.trace_add("write", self._update_mem)

        # 記憶體估計
        self._mem_label = tk.Label(self.root, text="",
                                   font=("Helvetica Neue", 11), fg="#60a5fa",
                                   bg=self.BG)
        self._mem_label.pack()
        self._update_mem()

        # 開始按鈕
        tk.Button(self.root, text="開始",
                  font=("Helvetica Neue", 14, "bold"),
                  fg="white", bg=self.ACCENT, relief="flat",
                  padx=32, pady=8, cursor="hand2",
                  activebackground="#2563eb", activeforeground="white",
                  command=self._on_start).pack(pady=(10, 0))

    def _update_mem(self, *_):
        stt_mem  = STT_MODELS[self._stt_var.get()]["mem"]
        qwen_mem = TRANSLATE_MODELS[self._qwen_var.get()]["mem"]
        self._mem_label.config(text=f"預估記憶體：STT {stt_mem}  ＋  翻譯 {qwen_mem}")

    def _on_start(self):
        global STT_MODEL, STT_BACKEND, QWEN_MODEL
        stt_info      = STT_MODELS[self._stt_var.get()]
        STT_MODEL     = stt_info["repo"]
        STT_BACKEND   = stt_info["backend"]
        QWEN_MODEL    = TRANSLATE_MODELS[self._qwen_var.get()]["repo"]
        for w in self.root.winfo_children():
            w.destroy()
        self.root.geometry("460x120+680+420")
        self._build_loading()
        threading.Thread(target=self._load_models, daemon=True).start()

    # ── 載入畫面 ───────────────────────────────────────────

    def _build_loading(self):
        self.status = tk.Label(self.root, text="",
                               font=("Helvetica Neue", 16),
                               fg=self.FG, bg=self.BG, padx=20, pady=20)
        self.status.pack()
        self.sub = tk.Label(self.root, text="",
                            font=("Helvetica Neue", 11),
                            fg=self.FG2, bg=self.BG, padx=20)
        self.sub.pack()
        self._set_status("⏳  正在載入語音辨識模型…", STT_MODEL.split("/")[-1])

    def _set_status(self, msg: str, sub: str = ""):
        self.status.config(text=msg)
        self.sub.config(text=sub)
        self.root.update()

    def _load_models(self):
        global qwen_model, qwen_tokenizer, qwen3_session
        # 載入 STT 模型
        if STT_BACKEND == "qwen3asr":
            qwen3_session = Qwen3Session(model=STT_MODEL)
        else:
            dummy = np.zeros(SAMPLE_RATE, dtype=np.float32)
            mlx_whisper.transcribe(dummy, path_or_hf_repo=STT_MODEL,
                                   language="zh", task="transcribe", fp16=False)
        self.root.after(0, lambda: self._set_status(
            "⏳  正在載入翻譯模型…", QWEN_MODEL.split("/")[-1]))

        qwen_model, qwen_tokenizer = load(QWEN_MODEL)

        self.root.after(0, lambda: self._set_status("✅  準備就緒！", ""))
        self.root.after(800, lambda: _start_subtitle(self.root))


# ── 主程式 ───────────────────────────────────────────────

def main():
    root = tk.Tk()
    SetupWindow(root)
    root.mainloop()
    save_transcript()


def _start_subtitle(root: tk.Tk):
    """銷毀載入視窗內容，原地換成字幕視窗"""
    global running

    for w in root.winfo_children():
        w.destroy()

    root.overrideredirect(True)
    root.geometry("980x240+60+820")
    root.attributes("-alpha", 0.90)

    display_q.put(("", "🎙 Ready — speak in Chinese!"))

    threading.Thread(target=transcribe_worker, daemon=True).start()
    threading.Thread(target=translate_worker, daemon=True).start()

    stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=int(SAMPLE_RATE * 0.1),
        callback=audio_callback,
    )
    stream.start()

    app = SubtitleWindow(root)

    def on_close():
        global running
        running = False
        stream.stop()
        root.destroy()

    app._quit = on_close


if __name__ == "__main__":
    main()
