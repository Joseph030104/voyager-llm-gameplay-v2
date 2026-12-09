# Windows 11 + WSL2 + RTX 50-series setup

在 Windows 11 上用 RTX 5070 跑這個專案的步驟。整套環境都在 Docker 裡，Windows 上只需要裝驅動和 Docker Desktop。

## 1. NVIDIA 驅動（只裝在 Windows 上）

- RTX 50 系列（Blackwell，sm_120）需要支援 **CUDA 12.8 以上**的驅動。2026 年的 Game Ready 或 Studio 驅動都可以。
- **不要**在 WSL 裡安裝 Linux 版 NVIDIA 驅動。WSL2 會直接使用 Windows 的驅動。

## 2. WSL2 + Docker Desktop

```powershell
wsl --install -d Ubuntu-24.04     # 已安裝就略過
wsl --update
```

安裝 Docker Desktop，然後到 Settings → General 勾選 **Use the WSL 2 based engine**，再到 Resources → WSL integration 打開 Ubuntu。

確認 Docker 抓得到 GPU（在 Ubuntu 終端機執行）：

```bash
docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu24.04 nvidia-smi
```

畫面上應該要看到 `NVIDIA GeForce RTX 5070`。

## 3. 取得程式碼並啟動

請把 repo clone 到 **WSL 的檔案系統**（例如 `~/`），不要放在 `/mnt/c/...`。放在 Windows 磁碟上，I/O 會慢很多。

```bash
cd ~ && git clone https://github.com/Joseph030104/voyager-llm-gameplay-v2 && cd voyager-llm-gameplay-v2
cp .env.example .env
docker compose up -d minecraft ollama
docker compose logs -f minecraft     # 等到出現 "Done (...)! For help, type "help""，再按 Ctrl+C
docker compose --profile tools run --rm pull
docker compose --profile tools run --rm voyager
```

## 4. 確認是否正常

| 檢查項目 | 指令 | 正常結果 |
|---|---|---|
| 模型在 GPU 上 | `docker compose exec ollama ollama ps` | `PROCESSOR` 欄顯示 `100% GPU` |
| Carpet 有載入 | `docker compose exec minecraft rcon-cli tick freeze status` | 回傳目前是否凍結 |
| bot 已連線 | `docker compose logs minecraft \| grep bot` | 出現 `bot joined the game` |
| 想親眼看 | Minecraft Java **1.19** 用戶端連 `localhost:25565` | 能看到 bot 在動 |

## 12 GB VRAM 的模型大小參考

| 級距 | 例子 | 約略 VRAM |
|---|---|---|
| 8B Q8_0 | `llama3.1:8b-instruct-q8_0` | 約 9–10 GB（16k context） |
| 8B Q4_K_M | `llama3.1:8b` | 約 6–7 GB |
| 14B Q4_K_M | 14B 級模型 | 約 10–11 GB（context 可能要降到 8k） |

如果 `ollama ps` 顯示有一部分跑在 CPU，可以先把 `.env` 的 `OLLAMA_CONTEXT_LENGTH` 降到 `8192`，或改用更小的量化版本。

## 常見問題

- **`could not select device driver "nvidia"`**：Docker Desktop 沒有開啟 WSL2 engine，或 Windows 驅動太舊。
- **bot 連不上**：Minecraft 第一次啟動要下載伺服器和 mod，大約需要 1–2 分鐘。`voyager` 服務會等 healthcheck 通過才啟動。如果還是失敗，請檢查 `docker compose logs minecraft`。
- **中斷後想接著跑**：用同一個 `RUN_NAME` 再執行一次 `docker compose --profile tools run --rm voyager`，會自動從 checkpoint 續跑。
- **想從頭開新的一輪**：換一個新的 `RUN_NAME` 和 `MC_LEVEL`（新的世界名稱）。
