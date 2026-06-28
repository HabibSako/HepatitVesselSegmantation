import io
import matplotlib.pyplot as plt
import pandas as pd

# 1. Ham Log Verilerinin Tanımlanması
attention_unet_log = """Epoch,Loss,Vessel_Dice,Tumor_Dice,Vessel_HD95,Tumor_HD95,Vessel_ASD,Tumor_ASD,Time_sec
2,0.6539,0.3107,0.1044,39.9290,59.8263,12.3330,35.4988,682.48
4,0.4956,0.4514,0.1765,32.4666,59.7292,8.8103,34.3610,675.81
6,0.4328,0.4992,0.2051,22.9585,55.7498,5.4461,31.2702,669.62
8,0.3926,0.4709,0.2500,29.5645,51.5043,9.5633,25.4101,674.13
10,0.3724,0.5311,0.2300,16.2323,52.5548,3.6295,27.6372,676.45
20,0.3188,0.5223,0.2969,18.4657,53.0287,4.4734,20.7442,626.89
30,0.2964,0.5752,0.3767,12.2186,52.1962,2.4875,24.1089,695.42
40,0.2586,0.5786,0.4269,12.1002,48.4552,2.5253,17.7217,982.84
50,0.2467,0.5617,0.4294,14.0733,45.3045,3.2084,16.4387,607.00
60,0.2406,0.5546,0.5148,13.0536,41.6623,2.8927,14.0000,1194.66
62,0.2290,0.5943,0.5052,10.3829,46.4084,2.0306,14.0926,542.13
70,0.2374,0.5741,0.5221,12.1826,43.7558,2.6835,14.0000,504.81
80,0.2194,0.5694,0.5069,12.0921,40.9005,2.5886,14.0000,503.08
90,0.2191,0.5703,0.5223,12.1275,41.0408,2.6440,14.0000,496.98
100,0.2122,0.5516,0.4726,12.6420,46.0272,2.7906,14.0000,502.64"""

swinunetr_log = """Epoch,Loss,Vessel_Dice,Tumor_Dice,Vessel_HD95,Tumor_HD95,Vessel_ASD,Tumor_ASD,Time_sec
2,0.4830,0.5156,0.1654,20.3265,56.4172,5.1526,32.8324,892.89
4,0.4380,0.5494,0.1729,17.0269,55.6884,3.9157,32.7188,787.81
6,0.4208,0.5695,0.1874,13.6672,58.9263,2.9148,34.3521,717.33
8,0.4053,0.5732,0.1960,11.9018,53.7385,2.6192,29.4762,599.25
10,0.3975,0.5569,0.2173,15.6265,55.4060,3.7653,33.4302,773.67
20,0.3556,0.5813,0.2724,12.3901,50.3401,2.8294,27.7562,543.13
30,0.3181,0.5977,0.3736,9.8174,48.8037,2.0767,14.0000,548.13
40,0.3004,0.5909,0.3313,10.5684,48.5014,2.2424,23.1463,547.28
50,0.2783,0.5815,0.4459,11.2596,42.5458,2.4176,10.3803,562.73
60,0.2675,0.6026,0.4869,9.8771,48.1735,2.1177,14.0000,548.78
72,0.2506,0.6130,0.4944,9.4341,41.8273,1.8452,14.0000,526.84
80,0.2509,0.5952,0.4922,9.7700,42.3342,2.1450,14.0000,545.55
90,0.2387,0.6092,0.4893,9.4889,42.6219,1.9603,14.0000,539.34
100,0.2441,0.6074,0.4785,9.5145,42.8453,1.9797,14.0000,536.85"""

unet_log = """Epoch,Loss,Vessel_Dice,Tumor_Dice,Vessel_HD95,Tumor_HD95,Vessel_ASD,Tumor_ASD,Time_sec
2,0.6187,0.2050,0.1089,27.2145,62.0152,10.5325,14.0000,562.16
4,0.4770,0.3919,0.1241,22.2814,62.3347,6.3598,14.0000,554.80
6,0.4445,0.2919,0.1901,21.0700,54.1050,6.7842,14.0000,554.01
8,0.4296,0.4093,0.1939,17.3214,56.8234,3.3528,14.0000,548.20
10,0.4030,0.3751,0.1740,22.7080,58.9981,7.1334,14.0000,557.43
20,0.3439,0.4066,0.2743,18.7993,50.7427,14.0000,14.0000,552.91
30,0.3254,0.3671,0.3224,20.1718,47.6318,14.0000,14.0000,552.13
40,0.3104,0.4495,0.3159,17.0036,48.3654,14.0000,20.6341,553.70
50,0.2887,0.4557,0.3695,13.9583,46.1293,14.0000,14.0000,516.18
60,0.2726,0.4429,0.3753,16.1085,44.2688,3.3084,14.0000,525.17
64,0.2705,0.4828,0.4033,12.6595,44.9613,14.0000,14.0000,523.50
70,0.2587,0.4465,0.3781,14.2422,44.5166,14.0000,14.0000,522.54
80,0.2556,0.4765,0.4348,14.5812,43.8266,2.3123,14.0000,591.45
90,0.2609,0.4508,0.4054,16.1710,45.4237,2.7739,14.0000,566.98
96,0.2472,0.4874,0.4357,13.5408,42.1058,2.0959,14.0000,776.21
100,0.2494,0.4678,0.4356,13.8645,42.9349,14.0000,14.0000,585.18"""

# 2. Dataframe Dönüşümleri
df_att = pd.read_csv(io.StringIO(attention_unet_log))
df_swin = pd.read_csv(io.StringIO(swinunetr_log))
df_unet = pd.read_csv(io.StringIO(unet_log))

# 3. Grafik Çizim Aşaması (1 Satır, 3 Sütun Akademik Düzen)
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 6))

# Renk ve Çizgi Teması
styles = {
    'unet': {'color': '#E63946', 'marker': 'o', 'label': '3D Rezidüel U-Net'},
    'att': {'color': '#FF9F1C', 'marker': 's', 'label': '3D Attention U-Net'},
    'swin': {'color': '#1D3557', 'marker': '^', 'label': '3B Swin UNETR'}
}

# Grafik 1: Eğitim Kaybı (Loss)
ax1.plot(df_unet["Epoch"], df_unet["Loss"], **styles['unet'], linewidth=2)
ax1.plot(df_att["Epoch"], df_att["Loss"], **styles['att'], linewidth=2)
ax1.plot(df_swin["Epoch"], df_swin["Loss"], **styles['swin'], linewidth=2)
ax1.set_title("Eğitim Kayıp Grafiği\n(Dice Focal Loss)", fontsize=12, fontweight='bold')
ax1.set_xlabel("Epoch", fontsize=10)
ax1.set_ylabel("Loss Değeri", fontsize=10)
ax1.grid(True, linestyle='--', alpha=0.5)
ax1.legend()

# Grafik 2: Damar Segmentasyonu Başarı Eğrisi (Vessel Dice)
ax2.plot(df_unet["Epoch"], df_unet["Vessel_Dice"], **styles['unet'], linewidth=2)
ax2.plot(df_att["Epoch"], df_att["Vessel_Dice"], **styles['att'], linewidth=2)
ax2.plot(df_swin["Epoch"], df_swin["Vessel_Dice"], **styles['swin'], linewidth=2)
ax2.set_title("Hepatik Damar Başarım Eğrisi\n(Vessel Dice Score)", fontsize=12, fontweight='bold')
ax2.set_xlabel("Epoch", fontsize=10)
ax2.set_ylabel("Dice Skoru (0-1)", fontsize=10)
ax2.grid(True, linestyle='--', alpha=0.5)
ax2.legend()

# Grafik 3: Damar Sınır Hatası Eğrisi (Vessel HD95)
ax3.plot(df_unet["Epoch"], df_unet["Vessel_HD95"], **styles['unet'], linewidth=2)
ax3.plot(df_att["Epoch"], df_att["Vessel_HD95"], **styles['att'], linewidth=2)
ax3.plot(df_swin["Epoch"], df_swin["Vessel_HD95"], **styles['swin'], linewidth=2)
ax3.set_title("Hepatik Damar Sınır Hatası\n(Vessel HD95 - mm)", fontsize=12, fontweight='bold')
ax3.set_xlabel("Epoch", fontsize=10)
ax3.set_ylabel("Mesafe Hatası (mm)", fontsize=10)
ax3.grid(True, linestyle='--', alpha=0.5)
ax3.legend()

plt.tight_layout()

# Görseli yüksek kalitede kaydeder
output_path = "./rapor_damar_analiz_grafikleri.png"
plt.savefig(output_path, dpi=300)
plt.show()

print(f"Akademik grafik başarıyla üretildi ve '{output_path}' olarak kaydedildi!")