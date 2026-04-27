import json

NB = r'c:\Users\Arnab Sahu\OneDrive\Desktop\Itumor\brat.ipynb'

with open(NB, 'r', encoding='utf-8') as f:
    nb = json.load(f)

patched = []

for cell in nb['cells']:
    if cell['cell_type'] != 'code':
        patched.append(cell)
        continue

    src = ''.join(cell['source'])

    # ──────────────────────────────────────────────────────────────────────────
    # PATCH 1 — Step 8: Transforms
    # Add new augmentation imports, change pos/neg sampling, add new augments
    # ──────────────────────────────────────────────────────────────────────────
    if 'RandCropByPosNegLabeld' in src and 'train_transforms = Compose' in src:
        print("Patching Step 8: Transforms...")
        cell['source'] = [
            "import warnings\n",
            "warnings.filterwarnings('ignore', category=FutureWarning, module='.*cuda.*')\n",
            "warnings.filterwarnings('ignore', category=UserWarning, module='.*monai.*')\n",
            "\n",
            "import numpy as np\n",
            "from monai.transforms import (\n",
            "    Compose, LoadImaged, EnsureChannelFirstd, NormalizeIntensityd,\n",
            "    RandFlipd, RandScaleIntensityd, RandShiftIntensityd, RandCropByPosNegLabeld,\n",
            "    RandGaussianSmoothd, RandAdjustContrastd, RandRotate90d,\n",
            "    ToTensord, MapTransform\n",
            ")\n",
            "\n",
            "class ConvertToMultiChannelBasedOnBratsClassesd(MapTransform):\n",
            "    def __call__(self, data):\n",
            "        d = dict(data)\n",
            "        for key in self.keys:\n",
            "            # Squeeze extra channel dimension if present\n",
            "            label = d[key].squeeze(0) if d[key].ndim == 4 else d[key]\n",
            "            result = [\n",
            "                np.logical_or(np.logical_or(label == 1, label == 2), label == 4),\n",
            "                np.logical_or(label == 1, label == 4),\n",
            "                label == 4\n",
            "            ]\n",
            "            d[key] = np.stack(result, axis=0).astype(np.float32)\n",
            "        return d\n",
            "\n",
            "train_transforms = Compose([\n",
            "    LoadImaged(keys=[\"image\", \"label\"]),\n",
            "    # Note: image is already (4, H, W, D) because LoadImaged stacks lists of paths.\n",
            "    EnsureChannelFirstd(keys=[\"label\"]), # Only ensure channel on label\n",
            "    ConvertToMultiChannelBasedOnBratsClassesd(keys=\"label\"),\n",
            "    NormalizeIntensityd(keys=\"image\", nonzero=True, channel_wise=True),\n",
            "    # FIX 1: Bias toward tumor patches (pos=4) and produce 4 crops per volume\n",
            "    # to maximise exposure to small tumor regions during training.\n",
            "    RandCropByPosNegLabeld(\n",
            "        keys=[\"image\", \"label\"],\n",
            "        label_key=\"label\",\n",
            "        spatial_size=(96, 96, 96),\n",
            "        pos=4, neg=1, num_samples=4,\n",
            "        image_key=\"image\", image_threshold=0,\n",
            "    ),\n",
            "    RandFlipd(keys=[\"image\", \"label\"], prob=0.5, spatial_axis=0),\n",
            "    RandFlipd(keys=[\"image\", \"label\"], prob=0.5, spatial_axis=1),\n",
            "    RandFlipd(keys=[\"image\", \"label\"], prob=0.5, spatial_axis=2),\n",
            "    # FIX 2: Boundary augmentation — force model to learn from blurry,\n",
            "    # low-contrast boundaries to improve edge segmentation.\n",
            "    RandGaussianSmoothd(keys=\"image\", sigma_x=(0.5, 1.15), sigma_y=(0.5, 1.15), sigma_z=(0.5, 1.15), prob=0.15),\n",
            "    RandAdjustContrastd(keys=\"image\", gamma=(0.7, 1.5), prob=0.3),\n",
            "    RandRotate90d(keys=[\"image\", \"label\"], prob=0.5, max_k=3),\n",
            "    RandScaleIntensityd(keys=\"image\", factors=0.1, prob=0.5),\n",
            "    RandShiftIntensityd(keys=\"image\", offsets=0.1, prob=0.5),\n",
            "    ToTensord(keys=[\"image\", \"label\"]),\n",
            "])\n",
            "\n",
            "val_transforms = Compose([\n",
            "    LoadImaged(keys=[\"image\", \"label\"]),\n",
            "    EnsureChannelFirstd(keys=[\"label\"]),\n",
            "    ConvertToMultiChannelBasedOnBratsClassesd(keys=\"label\"),\n",
            "    NormalizeIntensityd(keys=\"image\", nonzero=True, channel_wise=True),\n",
            "    ToTensord(keys=[\"image\", \"label\"]),\n",
            "])\n",
            "\n",
            "print(\"Transforms defined successfully with improved augmentations and tumor-biased sampling.\")"
        ]
        cell['outputs'] = []

    # ──────────────────────────────────────────────────────────────────────────
    # PATCH 1.5 — Step 9: DataLoaders
    # Switch to PersistentDataset, fix batch_size OOM risk, increase workers
    # ──────────────────────────────────────────────────────────────────────────
    elif ('Dataset(data=train_files' in src or 'PersistentDataset(data=train_files' in src) and 'list_data_collate' in src:
        print("Patching Step 9: DataLoaders...")
        cell['source'] = [
            "import os\n",
            "from monai.data import PersistentDataset, DataLoader, list_data_collate\n",
            "\n",
            "# SPEED: PersistentDataset caches preprocessed volumes to disk.\n",
            "# First epoch is slow (transforms run + cache written), all later\n",
            "# epochs load directly from disk -- 5-10x faster.\n",
            "persist_dir = '/content/brats_persistent_cache'\n",
            "os.makedirs(persist_dir, exist_ok=True)\n",
            "\n",
            "print('Setting up training dataset (PersistentDataset)...')\n",
            "train_ds = PersistentDataset(data=train_files, transform=train_transforms, cache_dir=persist_dir)\n",
            "# batch_size=1 with num_samples=4 => 4 patches/step (safe on T4, same throughput as old batch=2 x samples=1)\n",
            "train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=4, pin_memory=True, collate_fn=list_data_collate)\n",
            "\n",
            "print('Setting up validation dataset (PersistentDataset)...')\n",
            "val_ds = PersistentDataset(data=val_files, transform=val_transforms, cache_dir=persist_dir)\n",
            "val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=4, pin_memory=True)\n",
            "\n",
            "print('Dataloaders ready. First epoch will cache to disk -- subsequent epochs will be fast.')"
        ]
        cell['outputs'] = []

    # ──────────────────────────────────────────────────────────────────────────
    # PATCH 2 — Step 10: Model, Loss, Metrics
    # Replace DiceCELoss with DiceFocalLoss, add LR scheduler, torch.compile
    # ──────────────────────────────────────────────────────────────────────────
    elif 'DiceCELoss' in src and 'SegResNet' in src:
        print("Patching Step 10: Model, Loss, Metrics...")
        cell['source'] = [
            "import torch\n",
            "from monai.networks.nets import SegResNet\n",
            "from monai.losses import DiceFocalLoss\n",
            "from monai.metrics import DiceMetric\n",
            "\n",
            "device = torch.device(\"cuda\" if torch.cuda.is_available() else \"cpu\")\n",
            "torch.backends.cudnn.benchmark = True  # Auto-tunes convolutions for speed\n",
            "print(f\"Using device: {device}\")\n",
            "\n",
            "model = SegResNet(\n",
            "    spatial_dims=3,\n",
            "    init_filters=32,\n",
            "    in_channels=4,\n",
            "    out_channels=3,\n",
            ").to(device)\n",
            "\n",
            "# SPEED: torch.compile fuses GPU kernels for 10-20% faster forward/backward.\n",
            "# Adds ~2 min compilation on first run, then fast every epoch after.\n",
            "model = torch.compile(model)\n",
            "print('Model compiled with torch.compile for faster GPU execution.')\n",
            "\n",
            "# FIX 3: DiceFocalLoss applies higher weight to hard-to-segment boundary\n",
            "# voxels (gamma=2.0), forcing the model to focus on difficult regions.\n",
            "loss_function = DiceFocalLoss(sigmoid=True, batch=True, gamma=2.0)\n",
            "\n",
            "optimizer = torch.optim.Adam(model.parameters(), 1e-4)\n",
            "\n",
            "# FIX 4: Cosine Annealing scheduler smoothly decays LR from 1e-4 → 1e-6\n",
            "# over 30 epochs, preventing late-stage loss spikes.\n",
            "from torch.optim.lr_scheduler import CosineAnnealingLR\n",
            "max_epochs = 30\n",
            "scheduler = CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-6)\n",
            "\n",
            "dice_metric = DiceMetric(include_background=False, reduction=\"mean\")\n",
            "\n",
            "scaler = torch.amp.GradScaler('cuda')\n",
            "print(\"Model, loss, and metrics initialized.\")\n",
            "print(f\"Loss function: DiceFocalLoss (gamma=2.0)\")\n",
            "print(f\"Scheduler: CosineAnnealingLR over {max_epochs} epochs\")"
        ]
        cell['outputs'] = []

    # ──────────────────────────────────────────────────────────────────────────
    # PATCH 3 — Step 11: Training Loop
    # Add weight loading, gradient clipping, scheduler step, threshold 0.4
    # ──────────────────────────────────────────────────────────────────────────
    elif 'for epoch in range(max_epochs):' in src:
        print("Patching Step 11: Training Loop...")
        cell['source'] = [
            "from google.colab import drive\n",
            "drive.mount('/content/drive')\n",
            "DRIVE_SAVE_PATH = '/content/drive/MyDrive/best_metric_model.pth'\n",
            "\n",
            "# Verify files exist\n",
            "if not train_files or not val_files:\n",
            "    raise RuntimeError(\"Training or validation files are empty. Check DATA_PATH and Step 7.\")\n",
            "\n",
            "# Ensure Google Drive path exists\n",
            "import os, shutil\n",
            "drive_dir = os.path.dirname(DRIVE_SAVE_PATH)\n",
            "if not os.path.exists(drive_dir):\n",
            "    os.makedirs(drive_dir, exist_ok=True)\n",
            "    print(f\"Created directory: {drive_dir}\")\n",
            "\n",
            "# ── RESUME: Load weights from Google Drive ───────────────────────────────────\n",
            "# Drive is already mounted above, so we load directly from it.\n",
            "if os.path.exists(DRIVE_SAVE_PATH):\n",
            "    model.load_state_dict(torch.load(DRIVE_SAVE_PATH, map_location=device))\n",
            "    print(f\"Loaded weights from Drive: {DRIVE_SAVE_PATH} -- resuming from checkpoint.\")\n",
            "else:\n",
            "    print(f\"WARNING: No checkpoint found at {DRIVE_SAVE_PATH} -- training from scratch.\")\n",
            "\n",
            "from monai.transforms import AsDiscrete\n",
            "from monai.inferers import sliding_window_inference\n",
            "\n",
            "val_interval = 5\n",
            "best_metric = -1\n",
            "best_metric_epoch = -1\n",
            "epoch_loss_values = []\n",
            "metric_values = []\n",
            "\n",
            "# FIX: Lower threshold to 0.4 to recover low-confidence interior voxels (fixes ET ring artifact)\n",
            "post_pred = AsDiscrete(threshold=0.4)\n",
            "\n",
            "for epoch in range(max_epochs):\n",
            "    print(\"-\" * 10)\n",
            "    print(f\"epoch {epoch + 1}/{max_epochs}  |  lr: {scheduler.get_last_lr()[0]:.2e}\")\n",
            "    model.train()\n",
            "    epoch_loss = 0\n",
            "    step = 0\n",
            "    for batch_data in train_loader:\n",
            "        step += 1\n",
            "        inputs, labels = batch_data[\"image\"].to(device), batch_data[\"label\"].to(device)\n",
            "        optimizer.zero_grad(set_to_none=True)\n",
            "        with torch.amp.autocast('cuda'):\n",
            "            outputs = model(inputs)\n",
            "            loss = loss_function(outputs, labels)\n",
            "        scaler.scale(loss).backward()\n",
            "        # FIX: Gradient clipping — prevents loss spikes caused by exploding gradients\n",
            "        scaler.unscale_(optimizer)\n",
            "        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)\n",
            "        scaler.step(optimizer)\n",
            "        scaler.update()\n",
            "        epoch_loss += loss.item()\n",
            "        if step % 50 == 0:\n",
            "            print(f\"{step}/{len(train_loader)}, train_loss: {loss.item():.4f}\")\n",
            "\n",
            "    epoch_loss /= step\n",
            "    epoch_loss_values.append(epoch_loss)\n",
            "    print(f\"epoch {epoch + 1} average loss: {epoch_loss:.4f}\")\n",
            "\n",
            "    # FIX: Step the LR scheduler at end of every epoch\n",
            "    scheduler.step()\n",
            "\n",
            "    if (epoch + 1) % val_interval == 0:\n",
            "        model.eval()\n",
            "        with torch.no_grad():\n",
            "            for val_data in val_loader:\n",
            "                val_inputs, val_labels = val_data[\"image\"].to(device), val_data[\"label\"].to(device)\n",
            "                with torch.amp.autocast('cuda'):\n",
            "                    # Use sliding window inferencer for memory-safe validation on full volumes\n",
            "                    val_outputs = sliding_window_inference(val_inputs, (96, 96, 96), 4, model)\n",
            "                val_outputs = [post_pred(i) for i in val_outputs]\n",
            "                # Compute metrics\n",
            "                dice_metric(y_pred=val_outputs, y=val_labels)\n",
            "\n",
            "            # Aggregate metrics\n",
            "            metric = dice_metric.aggregate().item()\n",
            "            dice_metric.reset()\n",
            "\n",
            "            metric_values.append(metric)\n",
            "            if metric > best_metric:\n",
            "                best_metric = metric\n",
            "                best_metric_epoch = epoch + 1\n",
            "                torch.save(model.state_dict(), \"best_metric_model.pth\")\n",
            "                shutil.copy('best_metric_model.pth', DRIVE_SAVE_PATH)\n",
            "                print(f\"saved new best metric model to local and {DRIVE_SAVE_PATH}\")\n",
            "            print(f\"current epoch: {epoch + 1} current mean dice: {metric:.4f}\")\n",
            "            print(f\"best mean dice: {best_metric:.4f} at epoch: {best_metric_epoch}\")\n",
            "\n",
            "print(f\"Train completed, best_metric: {best_metric:.4f} at epoch: {best_metric_epoch}\")"
        ]
        cell['outputs'] = []

    # ──────────────────────────────────────────────────────────────────────────
    # PATCH 4 — Step 12: Post-Processing
    # Tighten up KLCC and lower threshold to match training loop
    # ──────────────────────────────────────────────────────────────────────────
    elif 'KeepLargestConnectedComponent' in src and 'post_processing' in src:
        print("Patching Step 12: Post-Processing...")
        cell['source'] = [
            "from monai.transforms import KeepLargestConnectedComponent\n",
            "from monai.inferers import sliding_window_inference\n",
            "\n",
            "# Load best model\n",
            "model.load_state_dict(torch.load(\"best_metric_model.pth\", map_location=device))\n",
            "model.eval()\n",
            "\n",
            "# FIX: Threshold matches training (0.4), KLCC removes ring artifacts and noise\n",
            "post_processing = Compose([\n",
            "    AsDiscrete(threshold=0.4),\n",
            "    KeepLargestConnectedComponent(applied_labels=[0, 1, 2], is_onehot=True)\n",
            "])\n",
            "\n",
            "with torch.no_grad():\n",
            "    # Get one sample from validation set\n",
            "    val_data = next(iter(val_loader))\n",
            "    val_inputs = val_data[\"image\"].to(device)\n",
            "    with torch.amp.autocast('cuda'):\n",
            "        val_outputs = sliding_window_inference(val_inputs, (96, 96, 96), 4, model)\n",
            "\n",
            "    # Post-process\n",
            "    cleaned_outputs = [post_processing(i) for i in val_outputs]\n",
            "\n",
            "    print(\"Inference and post-processing completed on one sample.\")\n",
            "    print(\"Ready for visualization!\")"
        ]
        cell['outputs'] = []

    patched.append(cell)

nb['cells'] = patched

with open(NB, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print("\n[OK] All 4 improvements applied successfully to brat.ipynb!")
print("   Fix 1: Transforms -- pos=4, neg=1, num_samples=4 + boundary augmentations")
print("   Fix 2: Loss       -- DiceCELoss -> DiceFocalLoss (gamma=2.0)")
print("   Fix 3: Training   -- Gradient clipping (max_norm=1.0) + weight resume")
print("   Fix 4: Scheduler  -- CosineAnnealingLR + threshold 0.5->0.4 + KLCC post-proc")
