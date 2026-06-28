import os
import json
import torch
import numpy as np
import random
import matplotlib.pyplot as plt
from tqdm import tqdm

from monai.data import DataLoader, Dataset, decollate_batch
from monai.networks.nets import UNet, AttentionUnet, SwinUNETR  # SwinUNETR eklendi
from monai.inferers import sliding_window_inference
from monai.metrics import DiceMetric, HausdorffDistanceMetric, SurfaceDistanceMetric, ConfusionMatrixMetric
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

# Model klasörünüzün yolu (Görseldeki `.pth` dosyalarının bulunduğu dizin)
MODEL_DIR = "./vessel_data"

# Değerlendirilecek modellerin konfigürasyonları
models_config = {
    "UNet": {
        "filename": "best_model_unet.pth",
        "model": UNet(spatial_dims=3, in_channels=1, out_channels=out_channels,
                      channels=(32, 64, 128, 256, 512), strides=(2, 2, 2, 2), num_res_units=2, norm="batch")
    },
    "Attention_UNet": {
        "filename": "best_model_Attention_UNet.pth",
        "model": AttentionUnet(spatial_dims=3, in_channels=1, out_channels=out_channels,
                               channels=(32, 64, 128, 256, 512), strides=(2, 2, 2, 2))
    },
    "Swin_UNETR": {
        "filename": "best_model_Swin_UNETR.pth",
        # Not: Kendi eğittiğiniz img_size ve feature_size değerlerine göre güncelleyebilirsiniz.
        "model": SwinUNETR(in_channels=1, out_channels=out_channels, feature_size=24)
    }
}

data_dir = "C:/Users/Habib/Desktop/3b segmantasyon/veri_merkezi/Task08_HepaticVessel"
json_path = os.path.join(data_dir, "dataset.json")

with open(json_path, "r", encoding="utf-8") as f:
    decathlon_data = json.load(f)

# Son 20 hastayı test seti olarak ayıralım
test_files = decathlon_data["training"][-20:]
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

# Görselleştirme için rastgele 4 farklı hasta indeksi seçelim
random.seed(42)  # Tekrarlanabilirlik için (İsterseniz kaldırabilirsiniz)
visualize_indices = random.sample(range(len(test_files)), 4)

# Görselleştirme verilerini biriktireceğimiz sözlük
saved_visualizations = {idx: {"preds": {}} for idx in visualize_indices}

# ==========================================
# 2. METRİK TANIMLARI & POST-PROCESSING
# ==========================================
dice_metric = DiceMetric(include_background=False, reduction="mean_batch")
hd95_metric = HausdorffDistanceMetric(include_background=False, percentile=95, reduction="mean_batch")
asd_metric = SurfaceDistanceMetric(include_background=False, reduction="mean_batch")
conf_matrix_metric = ConfusionMatrixMetric(
    include_background=False, metric_name=["sensitivity", "precision"], reduction="mean_batch"
)

post_pred = Compose([
    Activations(softmax=True),
    AsDiscrete(argmax=True, to_onehot=out_channels),
    KeepLargestConnectedComponent(applied_labels=[2], is_onehot=True)
])
post_label = Compose([AsDiscrete(to_onehot=out_channels)])

# Tüm model sonuçlarını saklamak için sözlük
all_model_results = {}

# ==========================================
# 3. SIRALI MODEL DEĞERLENDİRME DÖNGÜSÜ
# ==========================================
for model_name, cfg in models_config.items():
    model_path = os.path.join(MODEL_DIR, cfg["filename"])
    print(f"\n" + "=" * 50)
    print(f" AKTİF MODEL DEĞERLENDİRİLİYOR: {model_name}")
    print(f" Model Dosyası: {model_path}")
    print("=" * 50)

    if not os.path.exists(model_path):
        print(f"❌ HATA: {model_path} dosyası bulunamadı! Bu model atlanıyor.")
        continue

    # Modeli yükle ve sarmala
    model = cfg["model"].to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # ÖNEMLİ: Yeni model için metrik havuzlarını temizle
    dice_metric.reset()
    hd95_metric.reset()
    asd_metric.reset()
    conf_matrix_metric.reset()

    with torch.no_grad():
        for batch_idx, batch_data in enumerate(tqdm(test_loader, desc=f"{model_name} için inferans yapılıyor")):
            inputs, labels = batch_data["image"].to(device), batch_data["label"].to(device)

            with torch.cuda.amp.autocast():
                outputs = sliding_window_inference(inputs, (96, 96, 64), 2, model)

            # Metrik hesaplama adımları
            outputs_post = [post_pred(i) for i in decollate_batch(outputs)]
            labels_post = [post_label(i) for i in decollate_batch(labels)]

            dice_metric(y_pred=outputs_post, y=labels_post)
            hd95_metric(y_pred=outputs_post, y=labels_post)
            asd_metric(y_pred=outputs_post, y=labels_post)
            conf_matrix_metric(y_pred=outputs_post, y=labels_post)

            # Rastgele seçilen 4 hastadan biriyse görseli ve tahmini RAM'e kaydet
            if batch_idx in visualize_indices:
                # Orijinal resim ve maskeyi sadece ilk modelde bir kez kaydetmemiz yeterli
                if "image" not in saved_visualizations[batch_idx]:
                    saved_visualizations[batch_idx]["image"] = batch_data["image"][0, 0].cpu().numpy()
                    saved_visualizations[batch_idx]["label"] = batch_data["label"][0, 0].cpu().numpy()

                # Modelin argmax tahminini kaydet (Görselleştirme için)
                preds_argmax = torch.argmax(torch.softmax(outputs, dim=1), dim=1).cpu().numpy()[0]
                saved_visualizations[batch_idx]["preds"][model_name] = preds_argmax

    # Metrikleri topla ve sözlüğe kaydet
    dice_res = dice_metric.aggregate()
    hd95_res = hd95_metric.aggregate()
    asd_res = asd_metric.aggregate()
    conf_res = conf_matrix_metric.aggregate()

    all_model_results[model_name] = {
        "dice": dice_res,
        "sens": conf_res[0],
        "prec": conf_res[1],
        "hd95": hd95_res,
        "asd": asd_res
    }

    # Bellek optimizasyonu
    del model
    torch.cuda.empty_cache()

# ==========================================
# 4. TEZ RAPORU: TOPLU PERFORMANS ÇIKTISI
# ==========================================
print("\n" + "=" * 80)
print(" TEZ RAPORU: TÜM MODELLERİN KARŞILAŞTIRMALI PERFORMANS TABLOSU")
print("=" * 80)

for model_name, res in all_model_results.items():
    print(f"\n>> MODEL: {model_name}")
    print("-" * 60)
    print(f"METRİK\t\t\tDAMAR (Vessel)\t\tTÜMÖR (Tumor)")
    print("-" * 60)
    print(f"Dice Skoru\t\t{res['dice'][0].item():.4f}\t\t\t{res['dice'][1].item():.4f}")
    print(f"Sensitivity (Recall)\t{res['sens'][0].item():.4f}\t\t\t{res['sens'][1].item():.4f}")
    print(f"Precision (Kesinlik)\t{res['prec'][0].item():.4f}\t\t\t{res['prec'][1].item():.4f}")
    print(f"HD95 (mm)\t\t{res['hd95'][0].item():.4f}\t\t\t{res['hd95'][1].item():.4f}")
    print(f"ASD (mm)\t\t{res['asd'][0].item():.4f}\t\t\t{res['asd'][1].item():.4f}")
    print("-" * 60)

# ==========================================
# 5. TEZ KALİTESİNDE MATRİS GÖRSELLEŞTİRME (4 HASTA x 5 SÜTUN)
# ==========================================
print("\n--> Akademik Karşılaştırma Grafikleri Hazırlanıyor (4 Rastgele Hasta)...")

# 4 Satır (Hastalar) ve 5 Sütun (Orijinal, GT, UNet, AttUNet, SwinUNETR)
fig, axes = plt.subplots(4, 5, figsize=(22, 18))
plt.suptitle("Tez Görseli: Farklı Derin Öğrenme Mimarilerinin Segmentasyon Karşılaştırması", fontsize=18, weight='bold')

for row_idx, batch_idx in enumerate(visualize_indices):
    patient_data = saved_visualizations[batch_idx]
    img_np = patient_data["image"]
    labels_np = patient_data["label"]

    # En iyi kesiti bulma (Etiketlerin en yoğun olduğu kesit)
    best_slice = np.argmax(np.sum(labels_np > 0, axis=(0, 1)))

    # --- 1. Sütun: Orijinal BT ---
    axes[row_idx, 0].imshow(img_np[:, :, best_slice], cmap="gray")
    if row_idx == 0: axes[row_idx, 0].set_title("Orijinal BT Kesiti", fontsize=13, weight='bold')
    axes[row_idx, 0].set_ylabel(f"Rastgele Hasta {row_idx + 1}", fontsize=12, weight='bold')
    axes[row_idx, 0].set_xticks([]);
    axes[row_idx, 0].set_yticks([])

    # --- 2. Sütun: Ground Truth ---
    axes[row_idx, 1].imshow(img_np[:, :, best_slice], cmap="gray")
    masked_label = np.ma.masked_where(labels_np[:, :, best_slice] == 0, labels_np[:, :, best_slice])
    axes[row_idx, 1].imshow(masked_label, cmap="autumn", alpha=0.5)
    if row_idx == 0: axes[row_idx, 1].set_title("Gerçek Uzman Etiketi (GT)", fontsize=13, weight='bold')
    axes[row_idx, 1].axis("off")

    # --- 3, 4 ve 5. Sütunlar: Modeller (UNet, Attention_UNet, Swin_UNETR) ---
    for col_idx, model_name in enumerate(["UNet", "Attention_UNet", "Swin_UNETR"]):
        ax = axes[row_idx, 2 + col_idx]
        ax.imshow(img_np[:, :, best_slice], cmap="gray")

        if model_name in patient_data["preds"]:
            pred_np = patient_data["preds"][model_name]
            masked_pred = np.ma.masked_where(pred_np[:, :, best_slice] == 0, pred_np[:, :, best_slice])
            ax.imshow(masked_pred, cmap="autumn", alpha=0.5)
        else:
            ax.text(0.5, 0.5, "Model Yok", ha='center', va='center', color='red')

        if row_idx == 0:
            ax.set_title(f"{model_name} Tahmini", fontsize=13, weight='bold')
        ax.axis("off")

plt.tight_layout(rect=[0, 0.03, 1, 0.96])
plt.show()

#sadece damar tahmini
import os
import json
import torch
import numpy as np
import random
import matplotlib.pyplot as plt
from tqdm import tqdm

from monai.data import DataLoader, Dataset, decollate_batch
from monai.networks.nets import UNet, AttentionUnet, SwinUNETR
from monai.inferers import sliding_window_inference
from monai.metrics import DiceMetric, HausdorffDistanceMetric, SurfaceDistanceMetric, ConfusionMatrixMetric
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
target_labels = [0, 1, 2]  # Modelin orijinal yapısı bozulmaması için 3 sınıf kalmalı
out_channels = 3
MODEL_DIR = "./vessel_data"

models_config = {
    "UNet": {
        "filename": "best_model_unet.pth",
        "model": UNet(spatial_dims=3, in_channels=1, out_channels=out_channels,
                      channels=(32, 64, 128, 256, 512), strides=(2, 2, 2, 2), num_res_units=2, norm="batch")
    },
    "Attention_UNet": {
        "filename": "best_model_Attention_UNet.pth",
        "model": AttentionUnet(spatial_dims=3, in_channels=1, out_channels=out_channels,
                               channels=(32, 64, 128, 256, 512), strides=(2, 2, 2, 2))
    },
    "Swin_UNETR": {
        "filename": "best_model_Swin_UNETR.pth",
        "model": SwinUNETR(in_channels=1, out_channels=out_channels, feature_size=24)
    }
}

data_dir = "C:/Users/Habib/Desktop/3b segmantasyon/veri_merkezi/Task08_HepaticVessel"
json_path = os.path.join(data_dir, "dataset.json")

with open(json_path, "r", encoding="utf-8") as f:
    decathlon_data = json.load(f)

test_files = decathlon_data["training"][-20:]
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

# Rastgele 4 hasta seçimi
random.seed(42)
visualize_indices = random.sample(range(len(test_files)), 4)
saved_visualizations = {idx: {"preds": {}} for idx in visualize_indices}

# ==========================================
# 2. METRİK TANIMLARI & POST-PROCESSING
# ==========================================
dice_metric = DiceMetric(include_background=False, reduction="mean_batch")
hd95_metric = HausdorffDistanceMetric(include_background=False, percentile=95, reduction="mean_batch")
asd_metric = SurfaceDistanceMetric(include_background=False, reduction="mean_batch")
conf_matrix_metric = ConfusionMatrixMetric(
    include_background=False, metric_name=["sensitivity", "precision"], reduction="mean_batch"
)

post_pred = Compose([
    Activations(softmax=True),
    AsDiscrete(argmax=True, to_onehot=out_channels),
    KeepLargestConnectedComponent(applied_labels=[1], is_onehot=True)  # ARTIK DAMAR (1) İÇİN GÜRÜLTÜ SİLİNECEK
])
post_label = Compose([AsDiscrete(to_onehot=out_channels)])

all_model_results = {}

# ==========================================
# 3. SIRALI MODEL DEĞERLENDİRME DÖNGÜSÜ
# ==========================================
for model_name, cfg in models_config.items():
    model_path = os.path.join(MODEL_DIR, cfg["filename"])
    print(f"\n" + "=" * 50)
    print(f" AKTİF MODEL DEĞERLENDİRİLİYOR: {model_name}")
    print("=" * 50)

    if not os.path.exists(model_path):
        print(f"❌ HATA: {model_path} bulunamadı! Atlanıyor.")
        continue

    model = cfg["model"].to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    dice_metric.reset()
    hd95_metric.reset()
    asd_metric.reset()
    conf_matrix_metric.reset()

    with torch.no_grad():
        for batch_idx, batch_data in enumerate(tqdm(test_loader, desc=f"{model_name} inferansı")):
            inputs, labels = batch_data["image"].to(device), batch_data["label"].to(device)

            with torch.cuda.amp.autocast():
                outputs = sliding_window_inference(inputs, (96, 96, 64), 2, model)

            outputs_post = [post_pred(i) for i in decollate_batch(outputs)]
            labels_post = [post_label(i) for i in decollate_batch(labels)]

            dice_metric(y_pred=outputs_post, y=labels_post)
            hd95_metric(y_pred=outputs_post, y=labels_post)
            asd_metric(y_pred=outputs_post, y=labels_post)
            conf_matrix_metric(y_pred=outputs_post, y=labels_post)

            if batch_idx in visualize_indices:
                if "image" not in saved_visualizations[batch_idx]:
                    saved_visualizations[batch_idx]["image"] = batch_data["image"][0, 0].cpu().numpy()
                    saved_visualizations[batch_idx]["label"] = batch_data["label"][0, 0].cpu().numpy()

                preds_argmax = torch.argmax(torch.softmax(outputs, dim=1), dim=1).cpu().numpy()[0]
                saved_visualizations[batch_idx]["preds"][model_name] = preds_argmax

    all_model_results[model_name] = {
        "dice": dice_metric.aggregate(),
        "sens": conf_matrix_metric.aggregate()[0],
        "prec": conf_matrix_metric.aggregate()[1],
        "hd95": hd95_metric.aggregate(),
        "asd": asd_metric.aggregate()
    }

    del model
    torch.cuda.empty_cache()

# ==========================================
# 4. TEZ RAPORU ÇIKTISI (Sadece Damar Değerleri Çekiliyor)
# ==========================================
print("\n" + "=" * 80)
print(" TEZ RAPORU: SADECE DAMAR (VESSEL) PERFORMANS TABLOSU")
print("=" * 80)
print(f"MODEL\t\tDice\t\tSens.\t\tPrec.\t\tHD95(mm)\tASD(mm)")
print("-" * 80)
for model_name, res in all_model_results.items():
    # İndeks [0] her zaman arka plan dışındaki İLK sınıfı yani DAMAR'ı temsil eder.
    print(f"{model_name:<15}"
          f"{res['dice'][0].item():.4f}\t\t"
          f"{res['sens'][0].item():.4f}\t\t"
          f"{res['prec'][0].item():.4f}\t\t"
          f"{res['hd95'][0].item():.4f}\t\t"
          f"{res['asd'][0].item():.4f}")
print("-" * 80)

# ==========================================
# 5. TEZ KALİTESİNDE MATRİS GÖRSELLEŞTİRME (4 HASTA - SADECE DAMAR)
# ==========================================
print("\n--> Akademik Karşılaştırma Grafikleri Hazırlanıyor (Sadece Damarlar)...")

fig, axes = plt.subplots(4, 5, figsize=(22, 18))
plt.suptitle("Tez Görseli: Karaciğer Damar (Vessel) Segmentasyon Tahminleri Karşılaştırması", fontsize=18,
             weight='bold')

for row_idx, batch_idx in enumerate(visualize_indices):
    patient_data = saved_visualizations[batch_idx]
    img_np = patient_data["image"]
    labels_np = patient_data["label"]

    # KRİTİK DEĞİŞİKLİK: Sadece Damarların (1) en yoğun olduğu kesiti bulur
    best_slice = np.argmax(np.sum(labels_np == 1, axis=(0, 1)))

    # --- 1. Sütun: Orijinal BT ---
    axes[row_idx, 0].imshow(img_np[:, :, best_slice], cmap="gray")
    if row_idx == 0: axes[row_idx, 0].set_title("Orijinal BT Kesiti", fontsize=13, weight='bold')
    axes[row_idx, 0].set_ylabel(f"Rastgele Hasta {row_idx + 1}", fontsize=12, weight='bold')
    axes[row_idx, 0].set_xticks([]);
    axes[row_idx, 0].set_yticks([])

    # --- 2. Sütun: Ground Truth (Sadece Damar) ---
    axes[row_idx, 1].imshow(img_np[:, :, best_slice], cmap="gray")
    # KRİTİK DEĞİŞİKLİK: Sadece 1 (Damar) olmayan her şeyi maskele/gizle
    masked_label = np.ma.masked_where(labels_np[:, :, best_slice] != 1, labels_np[:, :, best_slice])
    axes[row_idx, 1].imshow(masked_label, cmap="winter", alpha=0.6)  # Belirgin bir yeşil/mavi tonu
    if row_idx == 0: axes[row_idx, 1].set_title("Gerçek Damar Etiketi (GT)", fontsize=13, weight='bold')
    axes[row_idx, 1].axis("off")

    # --- 3, 4 ve 5. Sütunlar: Modeller (Sadece Damar Tahminleri) ---
    for col_idx, model_name in enumerate(["UNet", "Attention_UNet", "Swin_UNETR"]):
        ax = axes[row_idx, 2 + col_idx]
        ax.imshow(img_np[:, :, best_slice], cmap="gray")

        if model_name in patient_data["preds"]:
            pred_np = patient_data["preds"][model_name]
            # KRİTİK DEĞİŞİKLİK: Model tahmininde de sadece 1 (Damar) dışındakileri gizle
            masked_pred = np.ma.masked_where(pred_np[:, :, best_slice] != 1, pred_np[:, :, best_slice])
            ax.imshow(masked_pred, cmap="winter", alpha=0.6)
        else:
            ax.text(0.5, 0.5, "Model Yok", ha='center', va='center', color='red')

        if row_idx == 0:
            ax.set_title(f"{model_name} Damar Tahmini", fontsize=13, weight='bold')
        ax.axis("off")

plt.tight_layout(rect=[0, 0.03, 1, 0.96])
plt.show()