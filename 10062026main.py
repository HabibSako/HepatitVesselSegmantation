import os
import json
import torch
from tqdm import tqdm
from monai.config import print_config
from monai.data import DataLoader, decollate_batch, Dataset, CacheDataset
from monai.losses import DiceFocalLoss
from monai.metrics import DiceMetric
from monai.networks.nets import UNet
from monai.inferers import sliding_window_inference
from monai.transforms import (
    Activations,
    AsDiscrete,
    Compose,
    EnsureChannelFirstd,
    LoadImaged,
    Orientationd,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandRotate90d,
    ScaleIntensityRanged,
    Spacingd,
    MapLabelValued,
    CropForegroundd,
    SpatialPadd,
)
from monai.utils import set_determinism
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR

# ==========================================
# 1. Ayarlar ve Veri Yükleme
# ==========================================
print_config()
set_determinism(seed=42)
device_type = "cuda" if torch.cuda.is_available() else "cpu"
device = torch.device(device_type)

print("Hedef: DAMAR VE TÜMÖR (Arkaplan: 0, Damar: 1, Tümör: 2)")
target_labels = [0, 1, 2]
out_channels = 3
model_filename = "best_metric_model_both_unet10102026.pth"

root_dir = "./vessel_data"
os.makedirs(root_dir, exist_ok=True)
best_model_path = os.path.join(root_dir, model_filename)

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

print(f"Eğitim Verisi: {len(train_files)}, Validasyon Verisi: {len(val_files)}")

# ==========================================
# 2. Veri Dönüşümleri (Transforms)
# ==========================================
train_transforms = Compose([
    LoadImaged(keys=["image", "label"]),
    EnsureChannelFirstd(keys=["image", "label"]),
    MapLabelValued(keys=["label"], orig_labels=[0, 1, 2], target_labels=target_labels),
    Orientationd(keys=["image", "label"], axcodes="RAS"),
    Spacingd(keys=["image", "label"], pixdim=(1.5, 1.5, 2.0), mode=("bilinear", "nearest")),
    ScaleIntensityRanged(keys=["image"], a_min=-100, a_max=400, b_min=0.0, b_max=1.0, clip=True),
    CropForegroundd(keys=["image", "label"], source_key="label", margin=10),
    SpatialPadd(keys=["image", "label"], spatial_size=(96, 96, 64), mode="constant"),
    RandCropByPosNegLabeld(
        keys=["image", "label"], label_key="label", spatial_size=(96, 96, 64),
        pos=2, neg=1, num_samples=4, image_key="image", image_threshold=0,
    ),
    RandFlipd(keys=["image", "label"], spatial_axis=[0], prob=0.5),
    RandFlipd(keys=["image", "label"], spatial_axis=[1], prob=0.5),
    RandFlipd(keys=["image", "label"], spatial_axis=[2], prob=0.5),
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

train_ds = CacheDataset(data=train_files, transform=train_transforms, cache_num=10, num_workers=2)
train_loader = DataLoader(train_ds, batch_size=2, shuffle=True, num_workers=0)

val_ds = Dataset(data=val_files, transform=val_transforms)
val_loader = DataLoader(val_ds, batch_size=1, num_workers=0)

# ==========================================
# 3. Model, Optimizasyon ve Eğitim Araçları
# ==========================================
model = UNet(
    spatial_dims=3,
    in_channels=1,
    out_channels=out_channels,
    channels=(32, 64, 128, 256, 512),
    strides=(2, 2, 2, 2),
    num_res_units=2,
    norm="batch"
).to(device)

loss_function = DiceFocalLoss(to_onehot_y=True, softmax=True, squared_pred=True, gamma=2.0)
optimizer = torch.optim.Adam(model.parameters(), 1e-4)

# Öğrenme oranı zamanlayıcısı (150 epoch boyunca dalgalı/azalan öğrenme oranı)
max_epochs = 150
scheduler = CosineAnnealingLR(optimizer, T_max=max_epochs)

# Eğitimi hızlandırmak ve OOM engellemek için Scaler
scaler = GradScaler()

dice_metric = DiceMetric(include_background=False, reduction="mean")
post_pred = Compose([Activations(softmax=True), AsDiscrete(argmax=True, to_onehot=out_channels)])
post_label = Compose([AsDiscrete(to_onehot=out_channels)])

# ==========================================
# 4. Eğitim Döngüsü
# ==========================================
val_interval = 2
best_metric = -1
best_metric_epoch = -1

for epoch in range(max_epochs):
    print("-" * 10)
    print(f"Epoch {epoch + 1}/{max_epochs} | Mevcut LR: {scheduler.get_last_lr()[0]:.6f}")
    model.train()
    epoch_loss = 0
    step = 0

    for batch_data in train_loader:
        step += 1
        inputs, labels = batch_data["image"].to(device), batch_data["label"].to(device)
        optimizer.zero_grad()

        # AMP ile ileri besleme
        with autocast():
            outputs = model(inputs)
            loss = loss_function(outputs, labels)

        # AMP ile geri besleme
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        epoch_loss += loss.item()

        if step % 10 == 0:
            print(f"{step}/{(len(train_ds) // train_loader.batch_size)}, train_loss: {loss.item():.4f}")

    epoch_loss /= step
    print(f"Epoch {epoch + 1} average loss: {epoch_loss:.4f}")

    # Her epoch sonunda öğrenme oranını güncelle
    scheduler.step()

    if (epoch + 1) % val_interval == 0:
        model.eval()
        with torch.no_grad():
            for val_data in val_loader:
                val_inputs, val_labels = val_data["image"].to(device), val_data["label"].to(device)
                roi_size = (96, 96, 64)
                sw_batch_size = 4

                with autocast():
                    val_outputs = sliding_window_inference(val_inputs, roi_size, sw_batch_size, model)

                val_outputs = [post_pred(i) for i in decollate_batch(val_outputs)]
                val_labels = [post_label(i) for i in decollate_batch(val_labels)]
                dice_metric(y_pred=val_outputs, y=val_labels)

            metric = dice_metric.aggregate().item()
            dice_metric.reset()

            if metric > best_metric:
                best_metric = metric
                best_metric_epoch = epoch + 1
                torch.save(model.state_dict(), best_model_path)
                print("Yeni en iyi model kaydedildi!")

            print(
                f"Current epoch: {epoch + 1} current mean dice: {metric:.4f} (best: {best_metric:.4f} at epoch {best_metric_epoch})")

print(f"Eğitim tamamlandı! En iyi dice skoru: {best_metric:.4f} (Epoch: {best_metric_epoch})")