import os
import time
import json
import torch
import pandas as pd
from monai.config import print_config
from monai.data import DataLoader, decollate_batch, CacheDataset
from monai.losses import DiceFocalLoss
from monai.metrics import DiceMetric, HausdorffDistanceMetric, SurfaceDistanceMetric
from monai.networks.nets import UNet
from monai.inferers import sliding_window_inference
from monai.transforms import (
    Activations, AsDiscrete, Compose, EnsureChannelFirstd, LoadImaged,
    Orientationd, RandCropByPosNegLabeld, RandFlipd, RandRotate90d,
    ScaleIntensityRanged, Spacingd, MapLabelValued, CropForegroundd, SpatialPadd,
    KeepLargestConnectedComponent
)
from monai.utils import set_determinism
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR

# ==========================================
# 1. Ayarlar ve Veri Yükleme
# ==========================================
print_config()
set_determinism(seed=42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
target_labels = [0, 1, 2]
out_channels = 3
model_name = "UNet"

root_dir = "./vessel_data"
os.makedirs(root_dir, exist_ok=True)
best_model_path = os.path.join(root_dir, f"best_model_{model_name.lower()}.pth")
log_csv_path = os.path.join(root_dir, f"training_log_{model_name.lower()}.csv")

data_dir = "C:/Users/Habib/Desktop/3b segmantasyon/veri_merkezi/Task08_HepaticVessel"
json_path = os.path.join(data_dir, "dataset.json")

with open(json_path, "r", encoding="utf-8") as f:
    decathlon_data = json.load(f)

all_train_files = decathlon_data["training"]
for item in all_train_files:
    item["image"] = os.path.join(data_dir, item["image"].replace("./", ""))
    item["label"] = os.path.join(data_dir, item["label"].replace("./", ""))

train_files = all_train_files[:-50]
val_files = all_train_files[-50:]

# 6GB VRAM güvencesi için num_samples=1 yapılmıştır
train_transforms = Compose([
    LoadImaged(keys=["image", "label"]),
    EnsureChannelFirstd(keys=["image", "label"]),
    MapLabelValued(keys=["label"], orig_labels=[0, 1, 2], target_labels=target_labels),
    Orientationd(keys=["image", "label"], axcodes="RAS"),
    Spacingd(keys=["image", "label"], pixdim=(1.5, 1.5, 2.0), mode=("bilinear", "nearest")),
    ScaleIntensityRanged(keys=["image"], a_min=-100, a_max=400, b_min=0.0, b_max=1.0, clip=True),
    CropForegroundd(keys=["image", "label"], source_key="label", margin=10),
    SpatialPadd(keys=["image", "label"], spatial_size=(96, 96, 64), mode="constant"),
    RandCropByPosNegLabeld(keys=["image", "label"], label_key="label", spatial_size=(96, 96, 64), pos=2, neg=1,
                           num_samples=1),
    RandFlipd(keys=["image", "label"], spatial_axis=[0, 1, 2], prob=0.5),
    RandRotate90d(keys=["image", "label"], prob=0.5, max_k=3),
])

val_transforms = Compose([
    LoadImaged(keys=["image", "label"]),
    EnsureChannelFirstd(keys=["image", "label"]),
    MapLabelValued(keys=["label"], orig_labels=[0, 1, 2], target_labels=target_labels),
    Orientationd(keys=["image", "label"], axcodes="RAS"),
    Spacingd(keys=["image", "label"], pixdim=(1.5, 1.5, 2.0), mode=("bilinear", "nearest")),
    ScaleIntensityRanged(keys=["image"], a_min=-100, a_max=400, b_min=0.0, b_max=1.0, clip=True),
    CropForegroundd(keys=["image", "label"], source_key="label", margin=10),
])

# Main bloğu olmadığı için num_workers=0 yapıldı, böylece kilitlenme yaşanmaz.
print("Veriler önbelleğe alınıyor (CacheDataset)...")
train_ds = CacheDataset(data=train_files, transform=train_transforms, cache_num=10, num_workers=0)
train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=0)

val_ds = CacheDataset(data=val_files, transform=val_transforms, cache_num=5, num_workers=0)
val_loader = DataLoader(val_ds, batch_size=1, num_workers=0)

# ==========================================
# 2. Model ve Gelişmiş Metrikler
# ==========================================
model = UNet(spatial_dims=3, in_channels=1, out_channels=out_channels, channels=(32, 64, 128, 256, 512),
             strides=(2, 2, 2, 2), num_res_units=2, norm="batch").to(device)

loss_function = DiceFocalLoss(to_onehot_y=True, softmax=True, squared_pred=True, gamma=2.0)
optimizer = torch.optim.Adam(model.parameters(), 1e-4)

max_epochs = 100
val_interval = 2
scheduler = CosineAnnealingLR(optimizer, T_max=max_epochs)
scaler = GradScaler()

dice_metric = DiceMetric(include_background=False, reduction="mean_batch")
hd95_metric = HausdorffDistanceMetric(include_background=False, percentile=95, reduction="mean_batch")
asd_metric = SurfaceDistanceMetric(include_background=False, reduction="mean_batch")

post_pred = Compose([
    Activations(softmax=True),
    AsDiscrete(argmax=True, to_onehot=out_channels),
    KeepLargestConnectedComponent(applied_labels=[2], is_onehot=True)
])
post_label = Compose([AsDiscrete(to_onehot=out_channels)])

# ==========================================
# 3. Eğitim Döngüsü
# ==========================================
best_metric = -1
training_logs = []

print(f"\n{model_name} Modeli Eğitimi Başlıyor...")

for epoch in range(max_epochs):
    print("-" * 40)
    print(f"Epoch {epoch + 1}/{max_epochs} | Mevcut Öğrenme Oranı: {scheduler.get_last_lr()[0]:.6f}")
    epoch_start_time = time.time()
    model.train()
    epoch_loss = 0
    step = 0

    for batch_data in train_loader:
        step += 1
        inputs, labels = batch_data["image"].to(device), batch_data["label"].to(device)
        optimizer.zero_grad()

        with autocast():
            outputs = model(inputs)
            loss = loss_function(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        epoch_loss += loss.item()

        if step % 10 == 0:
            print(f"Adım: {step}/{len(train_loader)} | Anlık Kayıp (Loss): {loss.item():.4f}")

    epoch_loss /= step
    print(f">>> Epoch {epoch + 1} Ortalama Eğitim Kaybı: {epoch_loss:.4f}")
    scheduler.step()

    if (epoch + 1) % val_interval == 0:
        print("--> Validasyon adımı çalıştırılıyor...")
        model.eval()
        with torch.no_grad():
            for val_data in val_loader:
                val_inputs, val_labels = val_data["image"].to(device), val_data["label"].to(device)
                with autocast():
                    val_outputs = sliding_window_inference(val_inputs, (96, 96, 64), 4, model)

                val_outputs = [post_pred(i) for i in decollate_batch(val_outputs)]
                val_labels = [post_label(i) for i in decollate_batch(val_labels)]

                dice_metric(y_pred=val_outputs, y=val_labels)
                hd95_metric(y_pred=val_outputs, y=val_labels)
                asd_metric(y_pred=val_outputs, y=val_labels)

            dice_res = dice_metric.aggregate()
            hd95_res = hd95_metric.aggregate()
            asd_res = asd_metric.aggregate()

            vessel_dice, tumor_dice = dice_res[0].item(), dice_res[1].item()
            vessel_hd95, tumor_hd95 = hd95_res[0].item(), hd95_res[1].item()
            vessel_asd, tumor_asd = asd_res[0].item(), asd_res[1].item()
            mean_dice = (vessel_dice + tumor_dice) / 2.0

            dice_metric.reset()
            hd95_metric.reset()
            asd_metric.reset()

            if mean_dice > best_metric:
                best_metric = mean_dice
                torch.save(model.state_dict(), best_model_path)
                print(f"*** [BAŞARI] Yeni en iyi model kaydedildi! Ort. Dice: {best_metric:.4f} ***")

            epoch_time = time.time() - epoch_start_time

            training_logs.append({
                "Epoch": epoch + 1, "Model": model_name, "Loss": epoch_loss,
                "Vessel_Dice": vessel_dice, "Tumor_Dice": tumor_dice,
                "Vessel_HD95": vessel_hd95, "Tumor_HD95": tumor_hd95,
                "Vessel_ASD": vessel_asd, "Tumor_ASD": tumor_asd, "Epoch_Time_sec": epoch_time
            })
            pd.DataFrame(training_logs).to_csv(log_csv_path, index=False)

            print(f"\n[VALIDASYON SONUÇLARI - EPOCH {epoch + 1}]")
            print(f"Genel Ort. Dice: {mean_dice:.4f} | Süre: {epoch_time:.1f} saniye")
            print(f"  DAMAR Sınıfı -> Dice: {vessel_dice:.4f} | HD95: {vessel_hd95:.2f} | ASD: {vessel_asd:.2f}")
            print(f"  TÜMÖR Sınıfı -> Dice: {tumor_dice:.4f} | HD95: {tumor_hd95:.2f} | ASD: {tumor_asd:.2f}")

    torch.cuda.empty_cache()

print(f"\nEğitim tamamlandı! Loglar '{log_csv_path}' dosyasına kaydedildi.")