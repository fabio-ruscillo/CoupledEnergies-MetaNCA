# Vast.ai RTX 5090 Training Runbook

Step-by-step operational guide distilled from verified runs of **CE-MetaNCA (`v7`)** on a `1x RTX 5090` (`32 GB` VRAM, CUDA 13.0) from macOS.

---

## 0. Before Clicking `Rent` (Free, on Mac)

1. **Commit & push** the latest repository changes from VS Code to GitHub (`fabio-ruscillo/CoupledEnergies-MetaNCA`).
2. Have your **GitHub Personal Access Token (PAT)** ready.
3. Verify your Vast.ai account has enough credit (~`\$5–6` for a 600-epoch `v7` run at ~`\$0.47/hr`).
4. *(One-time setup, already done)* Your macOS public SSH key (`~/.ssh/id_ed25519.pub`) is saved in **Vast.ai → Keys → Add SSH Key**.

---

## 1. Template & Instance Selection on `cloud.vast.ai`

### Template (left sidebar → Template → Edit ✏️)
- **Base Template:** `PyTorch (Vast)`
- **Image Path/Tag:** `vastai/pytorch:@vastai-automatic-tag` *(automatically selects `cuda-13.0.3-auto` on RTX 5090)*
- **Launch Mode:** `Run interactive shell server, SSH` *(faster and more reliable than Jupyter Direct HTTPS certificates)*
- **Visibility:** `Private`
- **Disk Space to Allocate:** `30 GB`

### Search Filters & Offer Choice
- **GPU:** `1x RTX 5090`
- **Status:** `Verified`
- **Reliability:** `> 98%` (prefer `> 99%`)
- **Max CUDA:** `>= 12.8`
- **Price:** target `<= \$0.50/hr` (check **Price Breakdown** to confirm no mandatory minimum rental hours)
- **Known bad host to skip:** `host:557452` (refused both direct and proxy SSH/Jupyter ports). If any new host refuses SSH after 60–90s in `Running` state, click **Destroy (🗑️)** immediately (~3–4 cents) and rent another host.

Click **Rent**, go to **Instances**, wait ~1 minute until the status turns green (**Running**), then click **`>_`** (Connect) and note the **Proxy SSH Connect** port and host:
- `<PROXY_PORT>` (e.g. `33508`)
- `<PROXY_HOST>` (e.g. `ssh8.vast.ai`)

---

## 2. Connect via SSH (From macOS Terminal)

Always use **Proxy SSH + keepalive** so idle connections do not drop:

```bash
ssh -o ServerAliveInterval=30 -p <PROXY_PORT> root@<PROXY_HOST>
```

> **Note:** Vast.ai opens a `tmux` session automatically upon SSH login. Do **not** run `tmux new` inside it (`sessions should be nested with care`). Everything you run in this shell already survives closing the Terminal or putting the Mac to sleep.

---

## 3. Clone Repo & Download Dataset (Inside the RTX 5090 Shell)

### 3a. Verify GPU + CUDA
```bash
cd /workspace
python -c "import torch; x=torch.randn(4,4,device='cuda'); print('OK:', torch.cuda.get_device_name(0), torch.__version__, 'CUDA', torch.version.cuda, float(x.sum()))"
```

### 3b. Clone Private Repository (Interactive Prompt Avoids URL/Newline Errors)
```bash
git clone https://github.com/fabio-ruscillo/CoupledEnergies-MetaNCA.git /workspace/CoupledEnergies-MetaNCA
pip install -q -e /workspace/CoupledEnergies-MetaNCA
```
- **Username:** `fabio-ruscillo`
- **Password:** paste your GitHub PAT + Enter.

### 3c. Download Dataset ZIP (Fastest: ~3 Seconds via Google Drive)
Temporarily set `dataset_8470x200_families.zip` on Google Drive to *Anyone with the link*, copy its `<DRIVE_FILE_ID>`, and run on the 5090:

```bash
pip install -q gdown
gdown <DRIVE_FILE_ID> -O /workspace/dataset_8470x200_families.zip
```
*(Revert the Google Drive sharing link back to private right after download finishes.)*

> **Fallback (upload from Mac if Drive is unavailable):** run from a local macOS Terminal using a pure SSH pipe (avoid default macOS SFTP `scp`, which containers often close; use `-O` if using `scp`):
> ```bash
> cat "/Users/fabioruscillo/Desktop/SOFTWARE AND COMPUTING FOR APPLIED PHYSICS/data/dataset_8470x200_families.zip" | ssh -p <PROXY_PORT> root@<PROXY_HOST> "cat > /workspace/dataset_8470x200_families.zip && ls -lh /workspace/dataset_8470x200_families.zip"
> ```

---

## 4. Save & Launch the Training + Eval Script

### Verified RTX 5090 (`31.36 GiB`) Memory Limit for `v7`
- `batch_size = 64` (FP32) hits `31.30 / 31.36 GiB` (OOM by 88 MiB).
- **`batch_size = 48`** (FP32) runs stably at **`~27 GiB` VRAM** and **`~51s/epoch`** (~8.5 hours for 600 epochs).

### 4a. Save `/workspace/run_training.sh`
*(Adjust `CONFIG_NAME`, `RUN_NAME`, or `batch_size` inside this block for future versions.)*

```bash
cat <<'SCRIPT' > /workspace/run_training.sh
#!/usr/bin/env bash
set -e
set -o pipefail
cd /workspace

CONFIG_NAME="reference_8470x200_families_v7.json"
RUN_NAME="run_v7_seed1"
OUT_DIR="/workspace/${RUN_NAME}"
LOG_FILE="/workspace/train_${RUN_NAME}.log"

# 1. Extract dataset if not already extracted
if [ ! -d /workspace/data_unzipped ]; then
  python - <<'EOF'
import time, zipfile
t0 = time.perf_counter()
with zipfile.ZipFile("/workspace/dataset_8470x200_families.zip") as zf:
    zf.extractall("/workspace/data_unzipped")
print(f"Dataset extracted in {time.perf_counter() - t0:.1f}s")
EOF
fi
DATA_DIR=$(dirname "$(find /workspace/data_unzipped -name splits.json | head -n 1)")
echo "Dataset ready at: $DATA_DIR"

# 2. Tune batch_size & LR schedule for RTX 5090 32GB (batch_size=48 -> ~27 GiB)
python - <<EOF
import json
from pathlib import Path
src = Path("/workspace/CoupledEnergies-MetaNCA/configs/${CONFIG_NAME}")
cfg = json.loads(src.read_text())
cfg["train"]["batch_size"] = 48
cfg["train"]["lr"] = 0.0014
cfg["train"]["warmup_steps"] = 220
cfg["train"]["lr_decay_steps"] = 10000
Path("/workspace/runtime_5090.json").write_text(json.dumps(cfg, indent=2) + "\n")
EOF

# 3. Train (auto-resumes if last.pt already exists in OUT_DIR)
RESUME_ARGS=()
if [ -f "$OUT_DIR/last.pt" ]; then
  echo "Resuming from $OUT_DIR/last.pt"
  RESUME_ARGS=(--resume "$OUT_DIR/last.pt")
fi

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ce-metanca train \
  --dataset "$DATA_DIR" \
  --config /workspace/runtime_5090.json \
  --output "$OUT_DIR" \
  --device cuda \
  "${RESUME_ARGS[@]}" 2>&1 | tee -a "$LOG_FILE"

# 4. Final full validation & test evaluation on best.pt and best_loss.pt
for CKPT in best.pt best_loss.pt; do
  if [ -f "$OUT_DIR/$CKPT" ]; then
    for SPLIT in validation test; do
      echo "=== Eval $SPLIT on $CKPT ==="
      ce-metanca eval \
        --dataset "$DATA_DIR" \
        --checkpoint "$OUT_DIR/$CKPT" \
        --split "$SPLIT" \
        --device cuda \
        --save-json "$OUT_DIR/final_${SPLIT}_${CKPT%.pt}.json"
    done
  fi
done

# 5. Bundle all outputs into a single ZIP for one-command download
cp "$LOG_FILE" "$OUT_DIR/"
python -c "import shutil; shutil.make_archive('/workspace/${RUN_NAME}', 'zip', '/workspace', '${RUN_NAME}')"
echo "ALL DONE! Download /workspace/${RUN_NAME}.zip and Destroy the instance."
SCRIPT
```

### 4b. Run the Script
```bash
bash /workspace/run_training.sh
```

Once epoch 1 starts printing, you can safely detach (`Ctrl+B` then `D`) or simply close the Terminal / MacBook lid (**never** press `Ctrl+C` if you want training to keep running).

---

## 5. Monitoring Progress (From Mac or Phone)

- **Last 20 lines of live log (read-only, zero risk of stopping training):**
  ```bash
  ssh -p <PROXY_PORT> root@<PROXY_HOST> "tail -n 20 /workspace/train_run_v7_seed1.log"
  ```
- **All validation checkpoints so far:**
  ```bash
  ssh -p <PROXY_PORT> root@<PROXY_HOST> "grep 'eval:' /workspace/train_run_v7_seed1.log"
  ```
- **Quick check from phone/browser (`cloud.vast.ai → Instances`):**
  - Running: VRAM `~27 / 31.8 GB`, GPU active.
  - Finished: VRAM drops to `~0.5 GB`, GPU `0%`.

---

## 6. Download Results & Destroy Instance (From macOS Terminal)

1. **Download the final ZIP via pure SSH pipe:**
   ```bash
   ssh -p <PROXY_PORT> root@<PROXY_HOST> "cat /workspace/run_v7_seed1.zip" > ~/Downloads/run_v7_seed1.zip
   ```
2. **Extract on Mac:**
   ```bash
   unzip ~/Downloads/run_v7_seed1.zip -d ~/Downloads/
   ```
   Confirm `~/Downloads/run_v7_seed1/` contains `best.pt`, `best_loss.pt`, `last.pt`, `history.jsonl`, `train_*.log`, `final_validation_*.json`, and `final_test_*.json`.
3. **Immediately click Destroy (🗑️)** on `cloud.vast.ai → Instances` to stop billing completely.
