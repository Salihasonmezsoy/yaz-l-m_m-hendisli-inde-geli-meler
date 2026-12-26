# Proje 8 - 1. Bölüm: Veri Analizi
# Üç açık veri dosyası incelenir, temizlenir ve birleştirilir.

import re
import pandas as pd
import matplotlib.pyplot as plt

def oku(ad):
    for enc in ("utf-8-sig", "utf-16"):
        try:
            df = pd.read_csv(ad, encoding=enc, low_memory=False)
            df["kaynak"] = ad
            return df
        except UnicodeError:
            pass

ham = pd.concat([oku(f) for f in ["sqli.csv", "sqliv2.csv", "SQLiV3.csv"]], ignore_index=True)
print(ham.groupby("kaynak").size())

# Temizlik
# Etiketi 0/1 olmayan (sütunları kaymış) satırlar, çelişkili ve tekrar eden sorgular çıkarılır.

etiket = ham["Label"].astype(str).str.strip()
gecerli = etiket.isin(["0", "1", "0.0", "1.0"]) & ham["Sentence"].notna()
print("Bozuk satır:", (~gecerli).sum())
print(ham[~gecerli].groupby("kaynak").size())

df = ham.loc[gecerli, ["Sentence", "Label", "kaynak"]].copy()
df["Label"] = df["Label"].astype(float).astype(int)

celiski = df.groupby("Sentence")["Label"].transform("nunique") > 1
print("Çelişkili etiketli satır:", celiski.sum())
df = df[~celiski]

print("Tekrar eden satır:", df.duplicated("Sentence").sum())
df = df.drop_duplicates("Sentence").reset_index(drop=True)
print("Temiz veri:", len(df))
df.to_csv("temiz_veri.csv", index=False, encoding="utf-8")

# Sınıf dağılımı

sayi = df["Label"].value_counts().sort_index()
sayi.index = ["Normal", "SQLi"]
sayi.plot.bar(rot=0, color=["seagreen", "indianred"], title="Sınıf dağılımı")
plt.show()
print(sayi, (sayi / sayi.sum() * 100).round(1))

# Sorgu uzunlukları

df["uzunluk"] = df["Sentence"].str.len()
print(df.groupby("Label")["uzunluk"].describe().round(1))
for l, ad in [(0, "Normal"), (1, "SQLi")]:
    plt.hist(df[df.Label == l]["uzunluk"].clip(upper=400), bins=50, alpha=0.6, label=ad)
plt.legend(); plt.title("Uzunluk dağılımı (400 üstü kırpıldı)"); plt.show()

# Sık tekrarlayan kalıplar

kalip = {
    "tek tırnak": r"'", "yorum (-- # /*)": r"--|#|/\*", "union": r"\bunion\b",
    "select": r"\bselect\b", "or / and": r"\b(or|and)\b", "sleep/waitfor": r"sleep|waitfor|benchmark",
    "eşittir": r"=", "noktalı virgül": r";", "parantez": r"\(",
}
oran = pd.DataFrame({k: df["Sentence"].str.contains(v, flags=re.I, regex=True).groupby(df["Label"]).mean() * 100
                     for k, v in kalip.items()}).T
oran.columns = ["Normal %", "SQLi %"]
oran.plot.barh(color=["seagreen", "indianred"], title="Kalıbı içeren sorguların oranı")
plt.tight_layout(); plt.show()
print(oran.round(1))

# Şüpheli noktalar
# Kaynaklar arasında fark ve etiketi düşündüren örnekler.

print(df.groupby(["kaynak", "Label"])["uzunluk"].agg(["count", "median"]))
print("\nÇok kısa SQLi etiketli:", df[(df.Label == 1) & (df.uzunluk <= 3)]["Sentence"].head(10).tolist())
print("Normal ama select içeren:", df[(df.Label == 0) & df.Sentence.str.contains(r"\bselect\b", case=False)]["Sentence"].head(3).tolist())
