# Makine Öğrenmesi ile Meme Kanseri Teşhisi

Selim YAĞLIOĞLU – TNC Group Mesleki Gelişim Programı projesi.

İnce iğne aspirasyonu (İİA) ile ölçülen hücre çekirdeği özelliklerini kullanarak
meme kitlesini **iyi huylu** veya **kötü huylu** olarak sınıflandıran bir çalışmadır.
Logistic Regression temel model, Random Forest ise seçilen modeldir.

## Sonuçlar (test seti, 114 örnek)

| Model | CV F1 | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Logistic Regression | 0,964 | 0,965 | 0,975 | 0,929 | 0,951 |
| **Random Forest (seçilen)** | **0,952** | **0,974** | **1,000** | **0,929** | **0,963** |

Random Forest, 42 kötü huylu test kaydının 39’unu doğru bulmuş, 72 iyi huylu kaydın
hiçbirini yanlış alarm olarak işaretlememiştir. Kaçırılan 3 vaka, tipik kötü huylu
kitlelerden daha küçük duran sınır örnekleridir; ayrıntılar rapordadır.

## Veri seti

Wisconsin Diagnostic Breast Cancer (WDBC) — Wolberg, Street ve Mangasarian, 1995.
UCI Machine Learning Repository, CC BY 4.0:
https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic

Veri, `sklearn.datasets.load_breast_cancer` ile yüklenir. 569 örnek, 30 sayısal özellik;
357 iyi huylu, 212 kötü huylu. Eksik değer yoktur. Etiketler, recall’un kanserli vakayı
yakalama oranını göstermesi için 1 = kötü huylu olacak biçimde çevrilmiştir.

## Dosyalar

- `meme_kanseri_teshisi.ipynb` – çıktılarıyla birlikte çalıştırılmış notebook
- `meme_kanseri_teshisi.py` – aynı kodun betik hâli
- `figures/` – üretilen grafikler
- `sonuclar.json` – metrikler ve hata analizi kayıtları

## Çalıştırma

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python meme_kanseri_teshisi.py          # veya: jupyter notebook meme_kanseri_teshisi.ipynb
```

Tüm adımlarda sabit seed (42) kullanılmıştır; çalışma süresi birkaç saniyedir.
