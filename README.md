# SQL Injection Tespit Sistemi (Proje 8)

Makine öğrenmesi (TF-IDF + Linear SVM) ve kural kontrolü ile SQL Injection tespiti.
Arka uç FastAPI, arayüz HTML/CSS/JavaScript, geçmiş SQLite.

## Kurulum
1. `pip install -r requirements.txt`
2. Kaggle'dan veri setini indirin: https://www.kaggle.com/datasets/syedsaqlainhussain/sql-injection-dataset
3. `sqli.csv`, `sqliv2.csv`, `SQLiV3.csv` dosyalarını bu klasöre koyun.
4. `python veri_analizi.py` (temiz_veri.csv üretir)
5. `python model_egitimi.py` (model.joblib ve metrikler.json üretir)
6. `python -m uvicorn app:app`
7. Tarayıcıda http://127.0.0.1:8000 adresini açın.

Grafik pencereleri açıldıkça kapatarak devam edin.

## Uç noktalar
- POST /api/analiz, POST /api/hizli
- GET /api/gecmis, DELETE /api/gecmis
- GET /api/metrikler
