# MLX 即時字幕 (mlx-subtitle)

麥克風 → Whisper MLX 辨識中文 → Qwen 翻譯英文 → 浮動字幕視窗

全程在 Apple Silicon Mac 本機執行，不需要網路也不需要 API 金鑰。

![screenshot](https://github.com/user-attachments/assets/placeholder)

## 功能

- **即時語音辨識**：支援 Whisper Tiny → Large-v3 全系列，以及 Qwen3-ASR（中文優化）
- **即時翻譯**：Qwen2.5 7B / 14B / 32B（4-bit 量化）
- **浮動字幕視窗**：Always-on-top、可拖移、透明度 90%
- **Mute 切換**：🎙 LIVE / 🔇 MUTED 一鍵靜音
- **字體縮放**：`⌘+` / `⌘-` 或控制列按鈕
- **自動存稿**：關閉時自動將逐字稿（中英對照）儲存至桌面

## 系統需求

| 項目 | 需求 |
|------|------|
| 作業系統 | macOS 13 Ventura 以上 |
| 晶片 | Apple Silicon（M1 / M2 / M3 / M4）|
| Python | 3.10+ |
| 記憶體 | 建議 16GB（依模型選擇而異）|

## 安裝

```bash
git clone https://github.com/AndyJuang/mlx-subtitle.git
cd mlx-subtitle
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## 執行

```bash
# 方法一：直接執行
source venv/bin/activate
python3 subtitle.py

# 方法二：使用啟動腳本
bash run.sh
```

啟動後會出現模型選擇視窗，挑選 STT 與翻譯模型後按「開始」，模型下載（首次）並載入完成後字幕視窗自動出現。

## 模型選擇建議

| 場景 | STT 推薦 | 翻譯推薦 | 記憶體需求 |
|------|---------|---------|-----------|
| 快速測試 | Whisper Tiny | Qwen2.5-7B | ~4GB |
| 日常使用 | Whisper Large-v3 Turbo | Qwen2.5-14B | ~10GB |
| 中文演講 | Qwen3-ASR 1.7B ★ | Qwen2.5-14B | ~11GB |
| 最高品質 | Whisper Large-v3 | Qwen2.5-32B | ~21GB |

## 快速鍵

| 按鍵 | 功能 |
|------|------|
| `⌘=` / `⌘+` | 放大字體 |
| `⌘-` | 縮小字體 |

## Pipeline 架構

```
麥克風 (sounddevice)
    ↓  16kHz float32，4 秒 chunk
STT 辨識（mlx_whisper 或 Qwen3-ASR）
    ↓  中文文字
Qwen 翻譯（mlx_lm）
    ↓  英文文字
浮動字幕視窗（tkinter）
    ↓  關閉時
逐字稿儲存（桌面 .txt）
```

## License

MIT
