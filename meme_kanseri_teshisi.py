"""Makine Öğrenmesi ile Meme Kanseri Teşhisi — Selim YAĞLIOĞLU"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# grafikler buraya kaydolacak
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid", font="DejaVu Sans")
plt.rcParams["figure.dpi"] = 130
RENK = {"İyi huylu": "#5B8C5A", "Kötü huylu": "#C44B4B"}

# veriyi yüklüyorum
# sklearn'de 0 kötü huylu, 1 iyi huylu geliyor, ben tersine çeviriyorum
# böylece recall kanserli vakayı yakalama oranını göstersin
raw = load_breast_cancer(as_frame=True)
X, y = raw.data, pd.Series(1 - raw.target, name="hedef")
ad = {0: "İyi huylu", 1: "Kötü huylu"}

# kaç örnek var, eksik değer var mı, sınıflar dengeli mi diye bakıyorum
print(f"Örnek: {len(X)} | Değişken: {X.shape[1]} | Eksik değer: {int(X.isna().sum().sum())}")
print("Sınıf dağılımı:\n", y.map(ad).value_counts().to_string())

# önce sınıf sayılarına bakayım
fig, ax = plt.subplots(figsize=(5.4, 3.5))
sayim = y.map(ad).value_counts().reindex(["İyi huylu", "Kötü huylu"])
bars = ax.bar(sayim.index, sayim.values, color=[RENK[k] for k in sayim.index], width=0.55)
for b, v in zip(bars, sayim.values):
    ax.text(b.get_x() + b.get_width() / 2, v + 6, str(v), ha="center")
ax.set_ylabel("Örnek sayısı"); ax.set_title("Sınıf dağılımı"); ax.set_ylim(0, sayim.max() * 1.18)
fig.tight_layout(); fig.savefig(FIG / "01_sinif_dagilimi.png"); plt.close()

# kötü huylularda bu değerler daha yüksek mi diye bakıyorum
secilen = ["mean radius", "mean area", "mean concave points", "worst concave points"]
etiket = {"mean radius": "Ortalama yarıçap", "mean area": "Ortalama alan",
          "mean concave points": "Ortalama içbükey nokta",
          "worst concave points": "En yüksek içbükey nokta"}
tmp = X[secilen].copy(); tmp["Sınıf"] = y.map(ad)
fig, axes = plt.subplots(2, 2, figsize=(8, 6.2))
for ax, col in zip(axes.ravel(), secilen):
    sns.boxplot(data=tmp, x="Sınıf", y=col, hue="Sınıf", palette=RENK,
                order=["İyi huylu", "Kötü huylu"], ax=ax, legend=False)
    ax.set_title(etiket[col]); ax.set_xlabel(""); ax.set_ylabel("")
fig.suptitle("Seçilen özelliklerin sınıfa göre dağılımı")
fig.tight_layout(); fig.savefig(FIG / "02_ozellik_dagilimi.png"); plt.close()

# birbirine çok benzeyen özellik var mı diye bakıyorum
# sadece ortalama olanlara bakıyorum, yoksa tablo çok kalabalık oluyor
ortalama = [c for c in X.columns if c.startswith("mean ")]
corr = X[ortalama].corr()
corr.index = corr.columns = [c.replace("mean ", "") for c in ortalama]
fig, ax = plt.subplots(figsize=(7.2, 5.8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax,
            annot_kws={"size": 7}, square=True)
ax.set_title("Ortalama özellikler arasındaki korelasyon")
fig.tight_layout(); fig.savefig(FIG / "03_korelasyon.png"); plt.close()

# veriyi %80 eğitim, %20 test diye ayırıyorum, oranlar bozulmasın diye stratify kullandım
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# iki modeli deneyeceğim, ilki basit olan
modeller = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
}
sonuclar, tahminler = [], {}
for isim, model in modeller.items():
    # ölçekleme ve modeli birlikte tutuyorum, test bilgisi karışmasın
    boru = Pipeline([("olcek", StandardScaler()), ("model", model)])
    # 5 kez bölüp deniyorum, ezberlemesin diye
    cv_f1 = cross_val_score(boru, X_tr, y_tr, cv=cv, scoring="f1")
    boru.fit(X_tr, y_tr)
    y_hat = boru.predict(X_te)
    cm = confusion_matrix(y_te, y_hat, labels=[0, 1])
    # test setindeki skorları hesaplıyorum
    satir = {"Model": isim, "CV F1": float(cv_f1.mean()),
             "Accuracy": float(accuracy_score(y_te, y_hat)),
             "Precision": float(precision_score(y_te, y_hat)),
             "Recall": float(recall_score(y_te, y_hat)),
             "F1": float(f1_score(y_te, y_hat)),
             "TN": int(cm[0, 0]), "FP": int(cm[0, 1]),
             "FN": int(cm[1, 0]), "TP": int(cm[1, 1])}
    sonuclar.append(satir); tahminler[isim] = (y_hat, boru)
    print(f"\n{isim} | CV F1={cv_f1.mean():.3f} (±{cv_f1.std():.3f}) | "
          f"Acc={satir['Accuracy']:.3f} Prec={satir['Precision']:.3f} "
          f"Rec={satir['Recall']:.3f} F1={satir['F1']:.3f} | CM={cm.tolist()}")

# hangisi daha iyi ona f1'e bakarak karar veriyorum
en_iyi = max(sonuclar, key=lambda r: (r["F1"], r["Recall"]))["Model"]
print("\nSeçilen model:", en_iyi)
y_hat, boru = tahminler[en_iyi]

# iki modeli yan yana karşılaştırmak için
fig, ax = plt.subplots(figsize=(7, 3.8))
metrikler = ["Accuracy", "Precision", "Recall", "F1"]
xx, w = np.arange(len(metrikler)), 0.35
for i, r in enumerate(sonuclar):
    ax.bar(xx + (i - 0.5) * w, [r[m] for m in metrikler], width=w, label=r["Model"])
ax.set_xticks(xx); ax.set_xticklabels(metrikler)
ax.set_ylim(0.85, 1.02); ax.set_ylabel("Skor"); ax.set_title("Test seti metrik karşılaştırması")
ax.legend(); fig.tight_layout(); fig.savefig(FIG / "04_metrik_karsilastirma.png"); plt.close()

# nerede yanıldığını görmek için karmaşıklık matrisi
cm = confusion_matrix(y_te, y_hat, labels=[0, 1])
fig, ax = plt.subplots(figsize=(4.6, 3.8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
            xticklabels=["İyi huylu", "Kötü huylu"], yticklabels=["İyi huylu", "Kötü huylu"])
ax.set_xlabel("Tahmin"); ax.set_ylabel("Gerçek"); ax.set_title(f"Karmaşıklık matrisi — {en_iyi}")
fig.tight_layout(); fig.savefig(FIG / "05_confusion_matrix.png"); plt.close()

# yanlış tahmin ettiği kayıtlara bakıyorum
kolonlar = ["mean radius", "mean texture", "mean area", "mean concave points",
            "worst radius", "worst concave points"]
mask = y_te.values != y_hat
hata = X_te.loc[mask, kolonlar].copy()
hata["gercek"] = y_te.loc[mask].map(ad).values
hata["tahmin"] = pd.Series(y_hat, index=X_te.index).loc[mask].map(ad).values
hata["olasilik"] = boru.predict_proba(X_te)[:, 1][mask]
print(f"\nYanlış tahmin: {len(hata)}\n", hata[["gercek", "tahmin", "olasilik"] + kolonlar].to_string())

# random forest hangi özelliklere daha çok bakmış
onem = pd.Series(tahminler["Random Forest"][1].named_steps["model"].feature_importances_,
                 index=X.columns).sort_values(ascending=False).head(8)
print("\nRF önem sırası:\n", onem.round(3).to_string())

# sonuçları dosyaya yazıyorum, raporda kullanacağım
cikti = {
    "n_samples": int(len(X)), "n_features": int(X.shape[1]),
    "n_benign": int((y == 0).sum()), "n_malignant": int((y == 1).sum()),
    "n_missing": 0, "train_size": int(len(X_tr)), "test_size": int(len(X_te)),
    "test_benign": int((y_te == 0).sum()), "test_malignant": int((y_te == 1).sum()),
    "best_model": en_iyi, "results": sonuclar,
    "errors": [{"index": int(i), "gercek": r["gercek"], "tahmin": r["tahmin"],
                "olasilik_kotu_huylu": float(r["olasilik"]),
                **{c: float(r[c]) for c in kolonlar}} for i, r in hata.iterrows()],
    "rf_importance": {k: float(v) for k, v in onem.items()},
}
Path("sonuclar.json").write_text(json.dumps(cikti, indent=2, ensure_ascii=False), encoding="utf-8")
print("\nsonuclar.json ve figures/ kaydedildi.")
