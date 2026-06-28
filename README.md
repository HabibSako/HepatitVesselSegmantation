# 3B Karaciğer Damar Sisteminin ve Tümöral Yapıların Derin Öğrenme Modelleri ile Segmentasyonu

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![MONAI](https://img.shields.io/badge/MONAI-1.2%2B-green.svg)](https://monai.io/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Bu proje, **Medical Segmentation Decathlon (MSD) - Task08_HepaticVessel** veri setini kullanarak, 3 boyutlu (3B) Kontrastlı Bilgisayarlı Tomografi (BT) görüntülerinden karaciğer vasküler ağını (damarlarını) ve tümör odaklarını otomatik, eş zamanlı ve piksel (voksel) düzeyinde ayrıştıran uçtan uca bir tıbbi yapay zekâ boru hattıdır.

---

## 📌 Proje Özeti & Klinik Önemi

Karaciğer kanserleri ve metastatik lezyonların cerrahi rezeksiyon (hepatektomi) ve lokal ablasyon planlamalarında, karaciğer içindeki karmaşık ve kişiye özgü vasküler yapıların milimetrik hassasiyetle haritalandırılması hayati önem taşır. Operasyon sırasında gözden kaçabilecek en ufak bir damar varyasyonu ölümcül kanamalara yol açabilir. 

Yüzlerce kesitten oluşan 3B BT hacimlerinin radyologlar tarafından manuel olarak segmente edilmesi muazzam bir zaman maliyeti doğurur ve gözlemciler arası öznel farklara (varyasyona) açıktır. Bu proje; saf evrişimli, dikkat mekanizmalı ve Transformer tabanlı en güncel 3B derin öğrenme mimarilerini (**3B Residual U-Net**, **3B Attention U-Net**, **3B Swin UNETR**) karşılaştırmalı olarak uygulayarak klinik iş yükünü hafifletmeyi ve cerrahi operasyon güvenliğini artırmayı hedeflemektedir.

---

## 📊 Veri Seti ve Sınıf Dengesizliği (Class Imbalance) Zorluğu

Projede, **Memorial Sloan Kettering Cancer Center (ABD)** tarafından sağlanan ve referans maskeleri kayıpsız `.nii.gz` (NIfTI) formatında saklanan veri havuzu kullanılmıştır:
- **Toplam Havuz:** 443 Hasta
- **Eğitim Seti:** 203 Hacim
- **Doğrulama (Validation) Seti:** 50 Hacim
- **Test Seti:** 140 Hacim (Merkezi Sunucu Değerlendirmesi)

### 🚨 Kritik Zorluk: Şiddetli Sınıf Asimetrisi
3B BT hacimlerindeki voksellerin dağılımı uç düzeyde dengesizdir:
- **Sınıf 0 - Arka Plan (Background):** ~%98.5
- **Sınıf 1 - Karaciğer Damarları (Hepatic Vessels):** ~%1.0 - %1.2
- **Sınıf 2 - Karaciğer Tümörleri (Tumors):** ~%0.3 - %0.5

Standart kayıp fonksiyonları (Cross-Entropy gibi) kullanıldığında model kolay sınıfa (arka plana) yönelerek ince damar uçlarını tamamen göz ardı etmektedir. Bu durum projede uygulanan özel veri/kayıp stratejileriyle aşılmıştır.

---

## ⚙️ Veri Ön İşleme & Artırım Boru Hattı (MONAI)

Medikal görüntüleme operasyonlarını standartlaştırmak için **MONAI (Medical Open Network for AI)** framework'ü kullanılarak şu dönüşümler senkronize biçimde uygulanmıştır:

1. **`EnsureChannelFirstd`:** PyTorch evrişim filtreleri uyumluluğu için kanal boyutunu (C=1) otomatik olarak en başa taşır.
2. **`Orientationd(axcodes="RAS")`:** Farklı protokollerdeki tüm taramaları ortak anatomik koordinat sistemine (Right-Anterior-Superior) sabitleyerek modelin yönelim karmaşasını önler.
3. **Mekansal Yeniden Örnekleme (Resampling):** Fiziksel voksel mesafeleri anizotropik uzaydan izotropik uzaya homojen olarak **1.5mm x 1.5mm x 2.0mm** boyutuna getirilmiştir (Görüntü için `Bilinear`, etiket bütünlüğü için `Nearest` interpole modu).
4. **Yoğunluk Ölçeklendirme (HU Pencereleme):** Kemik ve hava gibi gürültüleri temizlemek amacıyla yumuşak doku spektrumu **[-100, 400] Hounsfield Unit (HU)** aralığına kırpılmış ve `Min-Max Normalizasyonu` ile [0, 1] arasına ölçeklenmiştir.
5. **`CropForegroundd` & `SpatialPadd`:** Boş arka plan alanları kırpılarak hesaplama maliyeti düşürülmüş ve tüm girdiler esnetilip büzülmeden standart hedef boyuta tamamlanmıştır.
6. **Yama Tabanlı Örnekleme (Patch-Based Sampling):** 512x512x200 boyutundaki devasa matrislerin VRAM taşmasına (OOM) yol açmaması için hacimlerden **(96, 96, 64)** boyutunda küçük alt küpler kesilmiştir. Pozitif/Negatif oranı (`pos=2, neg=1`) ayarlanarak yamaların %66.6'sının merkezinde en az bir damar veya tümör vokseli bulunması garanti edilmiştir.
7. **Veri Artırımı (Data Augmentation):** Geometrik varyasyonlara bağışıklık kazandırmak adına 3 eksenli rastgele aynalama (`RandFlipd`) ve sıfır kalite kaybıyla piksellerin yerini değiştiren 90 ve katları dik döndürme (`RandRotate90d`, `max_k=3`) uygulanmıştır.

---

## 🏗️ Karşılaştırılan Derin Öğrenme Mimarileri

Proje kapsamında 3 farklı kategorideki öncü medikal segmentasyon mimarisi eğitilmiş ve test edilmiştir:

### 1. 3B Rezidüel U-Net (Baseline)
- **Altyapı:** Saf CNN (Evrişimli Sinir Ağı) tabanlı simetrik "U" yapısı.
- **Özellik:** Encoder katmanındaki derin öznitelikler ile Decoder katmanındaki uzamsal konum bilgilerini `Skip Connection` yapılarıyla birleştirir. Küçük veri setlerinde hızlı yakınsar ancak uzun, ince kılcal damarların sürekliliğini kaçırabilir.

### 2. 3B Attention U-Net
- **Altyapı:** CNN + Dikkat Kapıları (Attention Gates).
- **Özellik:** Skip Connection hatları üzerinde yer alan `Attention Gate` modülleri sayesinde derin katmanlardan gelen küresel anlam bilgisiyle yerel bilgiyi kesiştirir. Alakasız sağlıklı doku gürültülerini baskılayarak, amorf ve lokalize tümör yapılarına odaklanmada yüksek kararlılık sunar.

### 3. 3B Swin UNETR (Vision Transformer)
- **Altyapı:** Vision Transformer (ViT) Encoder + CNN Decoder.
- **Özellik:** Görüntüyü 3B küçük yamalara bölüp (`Patch Partition`) kaydırılmış pencereli öz-dikkat (`W-MSA` / `SW-MSA`) mekanizmalarından geçirir. CNN'lerin lokal bakış açısı kısıtını aşarak tüm hacmi küresel (global) düzeyde ilişkilendirir. Uzun ve ince damar yataklarının geometrik bütünlüğünü kusursuz korur.

---

## 📈 Matematiksel ve Donanım Tabanlı Optimizasyonlar

- **Çok Sınıflı Karma Kayıp Fonksiyonu (`DiceFocalLoss`):** Bölge odaklı zar gradyan cezasını dikleştiren `squared_pred=True` parametreli Dice kaybı ile kolay arka plan voksellerini baskılayıp zor kılcal sınırlara odaklanan `gamma=2.0` katsayılı Focal kaybı birleştirilmiştir.
- **Optimizasyon Protokolü:** Dinamik ve uyarlanabilir `Adam Optimizer` (başlangıç LR: `1e-4`) kullanılmış ve öğrenme oranı eğitim boyunca kosinüs eğrisini takip ederek sıfıra düşüren `CosineAnnealingLR` ile programlanmıştır.
- **Otomatik Karışık Hassasiyet (AMP):** Bellek optimizasyonu için `with autocast():` bloğu ile FP16 ve FP32 hassasiyet karması kullanılmıştır. Küçük gradyanların yok olmasını (underflow) engellemek için `GradScaler` entegre edilmiştir. Eğitim süresi ve VRAM tüketimi yarı yarıya azaltılmıştır.
- **Çıkarım Stratejisi (Sliding Window Inference):** Test aşamasında devasa hacimler (96, 96, 64) pencereleriyle adım adım taranmış, pencerelerin birleşim yerlerindeki yapay dikiş izlerini yok etmek için üst üste bindirmeli `Gaussian Yumuşatma` filtresi koşturulmuştur.

---

## 🏆 Deneysel Bulgular ve Performans Sonuçları

Modellerin başarısı **Hacimsel Örtüşme (Dice Skoru)**, sınır çeper hatasını ölçen **95% Hausdorff Distance (HD95)** ve ortalama yüzey uyumunu ölçen **Average Surface Distance (ASD)** metrikleriyle değerlendirilmiştir.

### 📊 Karşılaştırmalı Sonuç Tablosu

| Model Mimarisi | Hedef Sınıf | En Yüksek Dice ↑ | En Düşük HD95 (mm) ↓ | İlgili Epoch | En Düşük Genel Loss | Ortalama Süre / Epoch |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **3B Rezidüel U-Net** | Damar (Vessel)<br>Tümör (Tumor) | 0.4874<br>0.4608 | 12.6595<br>42.0387 | Ep 96<br>Ep 86 | 0.2471 (Ep 92) | ~556.2 sn |
| **3B Attention U-Net** | Damar (Vessel)<br>**Tümör (Tumor)** | 0.5944<br>**0.5344** | 10.3829<br>40.9006 | Ep 62<br>Ep 56 | **0.2088 (Ep 98)** | ~684.5 sn |
| **3B Swin UNETR** | **Damar (Vessel)**<br>Tümör (Tumor) | **0.6131**<br>0.4945 | **9.3168**<br>40.8041 | Ep 72<br>Ep 72 | 0.2388 (Ep 90) | **~552.8 sn** |

### 🔍 Klinik ve Teknik Çıkarımlar
- **Damar Segmentasyon Lideri (3B Swin UNETR):** Küresel dikkat mekanizması sayesinde uzun, ince ve dallanan vasküler yatakların geometrik bütünlüğünü en iyi koruyan mimari olmuştur. Damar sınıfında **0.6131 Dice** skoruna ve **9.3168 mm** ile en düşük sınır hatasına ulaşmıştır. Ayrıca epoch başına **~552.8 saniyelik** işlem süresiyle üç mimari arasındaki en hızlı eğitim performansını sunmuştur.
- **Tümör Segmentasyon Lideri (3B Attention U-Net):** Belirli bir şekli olmayan amorf ve lokalize tümör yapıların tümör sınırlarında, bünyesindeki dikkat kapıları sayesinde en yüksek başarıyı (**0.5344 Dice**) yakalamış ve en düşük genel loss değerine (**0.2088**) ulaşmıştır.
- **Ortak Zorluk:** Tüm modellerde tümör sınır hatasının (HD95) 40 mm'nin üzerinde seyretmesi, tümörlerin çevre dokularla olan düşük kontrast geçişlerinden ve yapısal heterojenliğinden kaynaklanmaktadır.

---

## 🚀 Kurulum & Çalıştırma

### 1. Gereksinimlerin Yüklenmesi
Sanal bir ortam (virtual environment) oluşturduktan sonra gerekli kütüphaneleri yükleyin:
```bash
pip install torch torchvision --index-url [https://download.pytorch.org/whl/cu118](https://download.pytorch.org/whl/cu118)
pip install monai[all] nibabel matplotlib tensorboard workspace-client
