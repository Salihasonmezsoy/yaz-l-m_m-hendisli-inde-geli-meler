# Proje 8 - 2. Bölüm: Model Geliştirme
# Önce veri_analizi.ipynb çalıştırılmalı (temiz_veri.csv üretir).
# 
# Metin, karakter 1-3 gram TF-IDF ile sayıya çevrilir: SQLi'de tırnak, yorum ve eşittir gibi işaretler önemli olduğu için kelime yerine karakter kullanıldı.

import json, time
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, ConfusionMatrixDisplay

df = pd.read_csv("temiz_veri.csv", keep_default_na=False)
X, y = df["Sentence"].astype(str), df["Label"]
X_tr, X_gecici, y_tr, y_gecici = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
X_val, X_te, y_val, y_te = train_test_split(X_gecici, y_gecici, test_size=0.5, stratify=y_gecici, random_state=42)
print(len(X_tr), len(X_val), len(X_te))

def boru(model):
    return Pipeline([("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(1, 3), max_features=20000)),
                     ("model", model)])

def olc(m, X, y):
    p = m.predict(X)
    return {"accuracy": accuracy_score(y, p), "precision": precision_score(y, p),
            "recall": recall_score(y, p), "f1": f1_score(y, p)}

# Dört algoritmanın karşılaştırılması (doğrulama kümesi)

adaylar = {
    "Logistic Regression": LogisticRegression(max_iter=2000, C=10),
    "Naive Bayes": MultinomialNB(),
    "Linear SVM": CalibratedClassifierCV(LinearSVC()),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
}
modeller, sonuc = {}, {}
for ad, model in adaylar.items():
    t = time.time()
    modeller[ad] = boru(model).fit(X_tr, y_tr)
    sonuc[ad] = olc(modeller[ad], X_val, y_val)
    sonuc[ad]["egitim_sn"] = time.time() - t
tablo = pd.DataFrame(sonuc).T.sort_values("f1", ascending=False)
print(tablo.round(4))

tablo[["precision", "recall", "f1"]].plot.bar(rot=15, ylim=(0.8, 1.0), title="Model karşılaştırması")
plt.legend(loc="lower right"); plt.tight_layout(); plt.show()

# En iyi model ve test sonucu
# Seçim ölçütü F1: hem kaçan saldırıyı (recall) hem yanlış alarmı (precision) dengeler. Test kümesi seçimde kullanılmadı.

en_iyi = tablo.index[0]
test = olc(modeller[en_iyi], X_te, y_te)
print(en_iyi, {k: round(v, 4) for k, v in test.items()})
ConfusionMatrixDisplay.from_estimator(modeller[en_iyi], X_te, y_te, display_labels=["Normal", "SQLi"]); plt.show()
joblib.dump(modeller[en_iyi], "model.joblib", compress=3)
json.dump({"en_iyi": en_iyi, "dogrulama": sonuc, "test": test}, open("metrikler.json", "w"), indent=2)

# Zor test: görülmemiş kaynak
# Model iki dosyayla eğitilip üçüncüsünde denenir. Skorun ne kadar iyimser olduğunu gösterir.

from sklearn.base import clone
for k in df["kaynak"].unique():
    e, t = df[df.kaynak != k], df[df.kaynak == k]
    m = clone(modeller[en_iyi]).fit(e.Sentence.astype(str), e.Label)
    print(k, {a: round(v, 3) for a, v in olc(m, t.Sentence.astype(str), t.Label).items()})

for s in ["ahmet", "O'Brien", "select a product from the list", "' or 1=1 --", "1 UNION SELECT username, password FROM users"]:
    print(f"{s!r}: SQLi olasılığı {modeller[en_iyi].predict_proba([s])[0, 1]:.2f}")
