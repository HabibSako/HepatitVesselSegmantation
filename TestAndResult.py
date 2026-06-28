import os
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from monai.data import DataLoader, Dataset, decollate_batch
from monai.networks.nets import UNet, AttentionUnet  # Kullandığınızı import edin
from monai.inferers import sliding_window_inference
from monai.metrics import DiceMetric, HausdorffDistanceMetric, SurfaceDistanceMetric
from monai.metrics import ConfusionMatrixMetric
from monai.transforms import (
    Compose, EnsureChannelFirstd, LoadImaged, Orientationd,
    ScaleIntensityRanged, Spacingd, MapLabelValued, AsDiscrete,
    Activations, KeepLargestConnectedComponent
)

# GPU Optimizasyonu
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 1. AYARLAR VE VERİ YÜKLEME
# ==========================================
target_labels = [0, 1, 2]  # 0: BG, 1: Vessel, 2: Tumor
out_channels = 3
MODEL_CHOICE = "unet"  # Eğittiğiniz modele göre değiştirin
best_model_path = f"./vessel_data/best_metric_model_both_unet10102026.pth"  # İstediğiniz fold'un modelini seçin

data_dir = "C:/Users/Habib/Desktop/3b segmantasyon/veri_merkezi/Task08_HepaticVessel"
json_path = os.path.join(data_dir, "dataset.json")

with open(json_path, "r", encoding="utf-8") as f:
    decathlon_data = json.load(f)

# Tüm veriyi test için değerlendirebilir veya K-Fold'dan ayırdığınız Validation setini verebilirsiniz.
test_files = decathlon_data["training"][-20:]  # Son 20 hastayı test olarak simüle edelim
for item in test_files:
    item["image"] = os.path.join(data_dir, item["image"].replace("./", ""))
    item["label"] = os.path.join(data_dir, item["label"].replace("./", ""))

val_transforms = Compose([
    LoadImaged(keys=["image", "label"]),
    EnsureChannelFirstd(keys=["image", "label"]),
    MapLabelValued(keys=["label"], orig_labels=[0, 1, 2], target_labels=target_labels),
    Orientationd(keys=["image", "label"], axcodes="RAS"),
    Spacingd(keys=["image", "label"], pixdim=(1.5, 1.5, 2.0), mode=("bilinear", "nearest")),
    ScaleIntensityRanged(keys=["image"], a_min=-100, a_max=400, b_min=0.0, b_max=1.0, clip=True),
])

test_ds = Dataset(data=test_files, transform=val_transforms)
test_loader = DataLoader(test_ds, batch_size=1, num_workers=0)

# ==========================================
# 2. MODEL YÜKLEME & METRİK TANIMLARI
# ==========================================
if MODEL_CHOICE == "unet":
    model = UNet(spatial_dims=3, in_channels=1, out_channels=out_channels, channels=(32, 64, 128, 256, 512),
                 strides=(2, 2, 2, 2), num_res_units=2, norm="batch").to(device)
elif MODEL_CHOICE == "attention_unet":
    model = AttentionUnet(spatial_dims=3, in_channels=1, out_channels=out_channels, channels=(32, 64, 128, 256, 512),
                          strides=(2, 2, 2, 2)).to(device)

model.load_state_dict(torch.load(best_model_path, map_location=device))
model.eval()

# Jürinin İstediği 3 Ana Metrik (Sınıf bazlı hesaplama)
dice_metric = DiceMetric(include_background=False, reduction="mean_batch")
hd95_metric = HausdorffDistanceMetric(include_background=False, percentile=95, reduction="mean_batch")
asd_metric = SurfaceDistanceMetric(include_background=False, reduction="mean_batch")
conf_matrix_metric = ConfusionMatrixMetric(
    include_background=False,
    metric_name=["sensitivity", "precision"],
    reduction="mean_batch"
)

# POST-PROCESSING: Gürültüleri temizle, en büyük bağlantılı bileşeni tut (Özellikle Tümör için çok faydalıdır)
post_pred = Compose([
    Activations(softmax=True),
    AsDiscrete(argmax=True, to_onehot=out_channels),
    KeepLargestConnectedComponent(applied_labels=[2], is_onehot=True)
    # Sadece tümör(2) için havada asılı gürültüleri siler
])
post_label = Compose([AsDiscrete(to_onehot=out_channels)])

# ==========================================
# 3. 3D METRİK HESAPLAMA DÖNGÜSÜ
# ==========================================
with torch.no_grad():
    for batch_data in tqdm(test_loader, desc="Tez İçin Metrikler Hesaplanıyor"):
        inputs, labels = batch_data["image"].to(device), batch_data["label"].to(device)

        with torch.cuda.amp.autocast():
            outputs = sliding_window_inference(inputs, (96, 96, 64), 2, model)

        outputs = [post_pred(i) for i in decollate_batch(outputs)]
        labels = [post_label(i) for i in decollate_batch(labels)]

        dice_metric(y_pred=outputs, y=labels)
        hd95_metric(y_pred=outputs, y=labels)
        asd_metric(y_pred=outputs, y=labels)
        conf_matrix_metric(y_pred=outputs, y=labels)

# Metrikleri Sınıf Sınıf Ayırma (0: Vessel, 1: Tumor -> background exclude edildiği için)
# Metrikleri birleştirme
dice_res = dice_metric.aggregate()
hd95_res = hd95_metric.aggregate()
asd_res = asd_metric.aggregate()
conf_res = conf_matrix_metric.aggregate() # [0] sensitivity, [1] precision

# Sens ve Prec değerlerini ayıklama (0: Vessel, 1: Tumor)
sens_res = conf_res[0]
prec_res = conf_res[1]

print("\n" + "=" * 60)
print(f" TEZ RAPORU: KAPSAMLI MODEL PERFORMANS TABLOSU ({MODEL_CHOICE})")
print("=" * 60)
print(f"METRİK\t\t\tDAMAR (Vessel)\t\tTÜMÖR (Tumor)")
print("-" * 60)
print(f"Dice Skoru\t\t{dice_res[0].item():.4f}\t\t\t{dice_res[1].item():.4f}")
print(f"Sensitivity (Recall)\t{sens_res[0].item():.4f}\t\t\t{sens_res[1].item():.4f}")
print(f"Precision (Kesinlik)\t{prec_res[0].item():.4f}\t\t\t{prec_res[1].item():.4f}")
print(f"HD95 (mm)\t\t{hd95_res[0].item():.4f}\t\t\t{hd95_res[1].item():.4f}")
print(f"ASD (mm)\t\t{asd_res[0].item():.4f}\t\t\t{asd_res[1].item():.4f}")
print("=" * 60)
# ==========================================
# 4. TEZ KALİTESİNDE GÖRSELLEŞTİRME (OVERLAY)
# ==========================================
print("\n--> Akademik Görseller Hazırlanıyor...")

# Önceki işlemlerden kalan GPU belleğini (VRAM) temizleyelim
torch.cuda.empty_cache()

# Tez için 3 örnek hasta seçelim
visualize_indices = [0, 5, 10]
fig, axes = plt.subplots(len(visualize_indices), 3, figsize=(15, 5 * len(visualize_indices)))
plt.suptitle("Tez Görseli: BT Kesiti Üzerinde Uzman ve Model Karşılaştırması", fontsize=16, weight='bold')

# BÜYÜK DEĞİŞİKLİK BURADA: Bellek taşmasını önlemek için no_grad() ekledik
with torch.no_grad():
    for row_idx, data_idx in enumerate(visualize_indices):
        batch_data = test_ds[data_idx]
        inputs = batch_data["image"].unsqueeze(0).to(device)
        labels = batch_data["label"][0].numpy()  # Orijinal etiket (0,1,2)

        with torch.cuda.amp.autocast():
            outputs = sliding_window_inference(inputs, (96, 96, 64), 2, model)

        # Argmax alıp (0,1,2) formatına çeviriyoruz görselleştirme için
        outputs = torch.softmax(outputs, dim=1)
        preds = torch.argmax(outputs, dim=1).cpu().numpy()[0]
        img_np = batch_data["image"][0].numpy()

        # En iyi kesiti bulma (Tümörün veya damarın en yoğun olduğu yer)
        best_slice = np.argmax(np.sum(labels, axis=(0, 1)))

        # 1. Sütun: Sadece BT Orijinal
        axes[row_idx, 0].imshow(img_np[:, :, best_slice], cmap="gray")
        axes[row_idx, 0].set_title("Orijinal BT Kesiti")
        axes[row_idx, 0].axis("off")

        # 2. Sütun: Gerçek Uzman Etiketi (Overlay)
        axes[row_idx, 1].imshow(img_np[:, :, best_slice], cmap="gray")
        # Arka planı (0) şeffaf yapmak için masked array kullanıyoruz
        masked_label = np.ma.masked_where(labels[:, :, best_slice] == 0, labels[:, :, best_slice])
        axes[row_idx, 1].imshow(masked_label, cmap="autumn", alpha=0.6)  # Kırmızı/Sarı tonlar
        axes[row_idx, 1].set_title("Gerçek Uzman Etiketi (Ground Truth)")
        axes[row_idx, 1].axis("off")

        # 3. Sütun: Model Tahmini (Overlay)
        axes[row_idx, 2].imshow(img_np[:, :, best_slice], cmap="gray")
        masked_pred = np.ma.masked_where(preds[:, :, best_slice] == 0, preds[:, :, best_slice])
        axes[row_idx, 2].imshow(masked_pred, cmap="autumn", alpha=0.6)
        axes[row_idx, 2].set_title(f"Model Tahmini ({MODEL_CHOICE})")
        axes[row_idx, 2].axis("off")

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()