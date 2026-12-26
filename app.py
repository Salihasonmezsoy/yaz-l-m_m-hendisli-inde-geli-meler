import json
import re
import sqlite3
from datetime import datetime
from pathlib import Path

import joblib
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

KLASOR = Path(__file__).parent
DB = KLASOR / "gecmis.db"
model = joblib.load(KLASOR / "model.joblib")
app = FastAPI(title="SQL Injection Tespit Servisi")

# (ad, düzenli ifade, ağırlık): 3 = güçlü, 2 = orta, 1 = zayıf ipucu
KURALLAR = [
    ("UNION SELECT", r"\bunion\b(\s+all)?\s+select\b", 3),
    ("Her zaman doğru koşul (or 1=1)", r"\b(or|and)\b\s*\(?\s*(['\"]?)(\w+)\2\s*=\s*(['\"]?)\3\b", 3),
    ("Zaman tabanlı saldırı", r"\b(sleep|benchmark|pg_sleep)\s*\(|\bwaitfor\s+delay\b", 3),
    ("Art arda ikinci komut", r";\s*(drop|delete|insert|update|alter|create|exec)\b", 3),
    ("Sistem tablosu erişimi", r"information_schema|sysobjects|\bxp_\w+", 3),
    ("Yorum işareti", r"--|/\*|#\s*$", 2),
    ("Tırnaktan sonra mantıksal işlem", r"['\"]\s*\)?\s*\b(or|and)\b", 2),
    ("Tek tırnak", r"'", 1),
    ("SQL anahtar kelimesi", r"\b(select|insert|update|delete|drop)\b", 1),
]
SEVIYE = {0: "Yok", 1: "Düşük", 2: "Orta", 3: "Yüksek"}


class Sorgu(BaseModel):
    sorgu: str = Field(min_length=1, max_length=5000)


def veritabani():
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    con.execute("""CREATE TABLE IF NOT EXISTS gecmis(id INTEGER PRIMARY KEY, zaman TEXT,
                   sorgu TEXT, sqli INTEGER, guven REAL, seviye TEXT)""")
    return con


def kurallari_tara(metin):
    bulunan = []
    for ad, desen, agirlik in KURALLAR:
        eslesme = re.search(desen, metin, re.IGNORECASE)
        if eslesme:
            bulunan.append({"ad": ad, "parca": eslesme.group(0), "agirlik": agirlik})
    return bulunan


@app.post("/api/hizli")
def hizli(s: Sorgu):
    """Yazarken çağrılır: yalnızca kurallar, model çalışmaz, kayıt tutulmaz."""
    bulunan = kurallari_tara(s.sorgu)
    en_yuksek = max((b["agirlik"] for b in bulunan), default=0)
    return {"tehlikeli": en_yuksek >= 2, "seviye": SEVIYE[en_yuksek], "unsurlar": bulunan}


@app.post("/api/analiz")
def analiz(s: Sorgu):
    olasilik = float(model.predict_proba([s.sorgu])[0, 1])
    bulunan = kurallari_tara(s.sorgu)
    guclu_kural = any(b["agirlik"] == 3 for b in bulunan)
    sqli = olasilik >= 0.5 or guclu_kural

    if not sqli:
        guven, seviye = 1 - olasilik, "Yok"
    else:
        guven = max(olasilik, 0.90) if guclu_kural else olasilik
        seviye = "Yüksek" if guclu_kural or olasilik >= 0.9 else "Orta" if olasilik >= 0.7 else "Düşük"

    with veritabani() as con:
        con.execute("INSERT INTO gecmis(zaman, sorgu, sqli, guven, seviye) VALUES (?,?,?,?,?)",
                    (datetime.now().isoformat(timespec="seconds"), s.sorgu, int(sqli), guven, seviye))

    return {"sqli": sqli, "guven": round(guven, 4), "seviye": seviye,
            "model_olasiligi": round(olasilik, 4),
            "karar_kaynagi": "kural" if guclu_kural and olasilik < 0.5 else "model",
            "unsurlar": bulunan}


@app.get("/api/gecmis")
def gecmis(ara: str = "", tur: str = "hepsi"):
    sql, degerler = "SELECT * FROM gecmis WHERE instr(lower(sorgu), lower(?)) > 0", [ara]
    if not ara:
        sql, degerler = "SELECT * FROM gecmis WHERE 1=1", []
    if tur in ("sqli", "normal"):
        sql += " AND sqli = ?"
        degerler.append(int(tur == "sqli"))
    with veritabani() as con:
        return [dict(r) for r in con.execute(sql + " ORDER BY id DESC", degerler)]


@app.delete("/api/gecmis")
def temizle():
    with veritabani() as con:
        silinen = con.execute("DELETE FROM gecmis").rowcount
    return {"silinen": silinen}


@app.get("/api/metrikler")
def metrikler():
    return json.loads((KLASOR / "metrikler.json").read_text())


if (KLASOR / "web").is_dir():
    app.mount("/", StaticFiles(directory=KLASOR / "web", html=True), name="web")
