"""
Spam Tespit Uygulamasi – Gelişmiş Sürüm
========================================
• Mevcut .pkl modelini yükler VEYA CSV'den sıfırdan eğitir (GUI içinden)
• Tahmin, LIME açıklaması ve SHAP açıklaması desteklenir
• Eğitim sırasında canlı log çıktısı gösterilir

Gereksinimler:
    pip install pandas scikit-learn xgboost lightgbm lime shap matplotlib
"""

from pathlib import Path
import pickle
import re
import string
import warnings
import threading
import tkinter as tk
from tkinter import messagebox, scrolledtext, ttk, filedialog
import sys
import os

# Suppress scikit-learn version warnings globally
try:
    from sklearn.exceptions import InconsistentVersionWarning
    warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
except Exception:
    pass

APP_TITLE = "Spam Tespit Uygulamasi"
PKL_ADI   = "spam_model_paketi.pkl"

# ─── Global model state ───────────────────────────────────────────────────────
model = None
tfidf = None
aciklama_canvas_widget = None


# ─── Text cleaning (same as spam_detector.py) ────────────────────────────────
def temizle(metin: str) -> str:
    if not isinstance(metin, str):
        return ""
    metin = metin.replace("I", "ı").replace("İ", "i").lower()
    metin = re.sub(r"http\S+|www\S+", "", metin)
    metin = re.sub(r"\d+", "", metin)
    metin = metin.translate(str.maketrans("", "", string.punctuation))
    metin = re.sub(r"\s+", " ", metin).strip()
    return metin


# ─── Load existing model ─────────────────────────────────────────────────────
def modeli_yukle(pkl_yolu: Path = None):
    if pkl_yolu is None:
        pkl_yolu = Path(__file__).with_name(PKL_ADI)
    if not pkl_yolu.exists():
        raise FileNotFoundError(f"Model dosyasi bulunamadi: {pkl_yolu}")

    devnull = open(os.devnull, "w")
    old_stderr = sys.stderr
    try:
        sys.stderr = devnull
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=Warning)
            with pkl_yolu.open("rb") as dosya:
                paket = pickle.load(dosya)
    finally:
        sys.stderr = old_stderr
        devnull.close()

    return paket["model"], paket["tfidf"]


# ─── Training pipeline (mirrors spam_detector.py) ────────────────────────────
def modeli_egit(csv_yolu: str, log_fn, bitti_fn):
    """Run full training pipeline in a background thread.

    log_fn(str)  – called to append a line to the GUI log widget
    bitti_fn(ok, model, tfidf, metrics_df) – called when done
    """
    try:
        import pandas as pd
        from sklearn.model_selection import train_test_split
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.naive_bayes import MultinomialNB
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        from xgboost import XGBClassifier
        from lightgbm import LGBMClassifier

        log_fn("Veri seti yükleniyor...")
        df = pd.read_csv(csv_yolu, sep=";")
        df = df.rename(columns={"Message": "Mesaj", "GroupText": "Etiket"})
        df = df[["Mesaj", "Etiket"]]
        log_fn(f"-> {df.shape[0]} mesaj yüklendi.")
        log_fn(str(df["Etiket"].value_counts().to_string()))

        log_fn("\nMetinler temizleniyor...")
        df["Temiz_Mesaj"] = df["Mesaj"].apply(temizle)
        df["Hedef"] = df["Etiket"].map({"Spam": 1, "Normal": 0})
        df = df.dropna(subset=["Hedef"])

        log_fn("Veri bölünüyor (%80 eğitim / %20 test)...")
        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            df["Temiz_Mesaj"], df["Hedef"].astype(int),
            test_size=0.20, random_state=42, stratify=df["Hedef"]
        )

        log_fn("TF-IDF vektörizasyonu yapılıyor...")
        tfidf_yeni = TfidfVectorizer(max_features=3000)
        X_train_tfidf = tfidf_yeni.fit_transform(X_train_raw)
        X_test_tfidf  = tfidf_yeni.transform(X_test_raw)
        log_fn(f"Eğitim: {X_train_tfidf.shape} | Test: {X_test_tfidf.shape}")

        modeller = {
            "Naive Bayes":         MultinomialNB(),
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
            "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
            "XGBoost":             XGBClassifier(random_state=42, eval_metric="logloss"),
            "LightGBM":            LGBMClassifier(random_state=42, verbose=-1),
        }

        sonuclar = []
        secilen_model = None
        secilen_tfidf = tfidf_yeni

        log_fn("\nModeller eğitiliyor...")
        for adi, m in modeller.items():
            m.fit(X_train_tfidf, y_train)
            tahminler = m.predict(X_test_tfidf)
            acc  = round(accuracy_score(y_test, tahminler),  4)
            prec = round(precision_score(y_test, tahminler), 4)
            rec  = round(recall_score(y_test, tahminler),    4)
            f1   = round(f1_score(y_test, tahminler),        4)
            sonuclar.append({"Model": adi, "Accuracy": acc, "Precision": prec,
                             "Recall": rec, "F1-Score": f1})
            log_fn(f"  {adi:<22} Acc={acc}  F1={f1}")
            if adi == "Logistic Regression":
                secilen_model = m   # saved as default (best balance of speed/accuracy)

        # Save .pkl next to this script
        pkl_yolu = Path(__file__).with_name(PKL_ADI)
        proje_paketi = {"model": secilen_model, "tfidf": tfidf_yeni}
        with pkl_yolu.open("wb") as f:
            pickle.dump(proje_paketi, f)
        log_fn(f"\nModel kaydedildi: {pkl_yolu}")

        metrics_df = pd.DataFrame(sonuclar)
        bitti_fn(True, secilen_model, tfidf_yeni, metrics_df)

    except Exception as e:
        log_fn(f"\nHATA: {e}")
        bitti_fn(False, None, None, None)


# ─────────────────────────────────────────────────────────────────────────────
#  GUI
# ─────────────────────────────────────────────────────────────────────────────
root = tk.Tk()
root.title(APP_TITLE)
root.geometry("820x720")
root.minsize(720, 620)
root.configure(bg="#f5f1e8")

# ── Notebook tabs ─────────────────────────────────────────────────────────────
nb = ttk.Notebook(root)
nb.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

tab_tahmin   = tk.Frame(nb, bg="#f5f1e8")
tab_egitim   = tk.Frame(nb, bg="#f5f1e8")
tab_metrikler = tk.Frame(nb, bg="#f5f1e8")

nb.add(tab_tahmin,    text="  Tahmin  ")
nb.add(tab_egitim,    text="  Modeli Eğit  ")
nb.add(tab_metrikler, text="  Metrikler  ")


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 1 – TAHMİN
# ══════════════════════════════════════════════════════════════════════════════
tk.Label(tab_tahmin, text=APP_TITLE, font=("Arial", 18, "bold"),
         bg="#f5f1e8", fg="#1f1f1f").pack(pady=(14, 4))

tk.Label(tab_tahmin,
         text="Mesajınızı yazın ve modelin spam olup olmadığını görün.",
         font=("Arial", 11), bg="#f5f1e8", fg="#444444").pack(pady=(0, 8))

metin_alani = scrolledtext.ScrolledText(tab_tahmin, wrap=tk.WORD,
                                         height=8, font=("Arial", 12))
metin_alani.pack(fill=tk.BOTH, expand=False, padx=20, pady=6)

# Prediction buttons
buton_cerceve = tk.Frame(tab_tahmin, bg="#f5f1e8")
buton_cerceve.pack(pady=6)


def tahmin_et():
    global model, tfidf
    if model is None or tfidf is None:
        messagebox.showwarning("Model yok",
            "Önce bir model yükleyin veya 'Modeli Eğit' sekmesinden eğitin.")
        return
    girilen_metin = metin_alani.get("1.0", tk.END).strip()
    if not girilen_metin:
        messagebox.showwarning("Uyarı", "Lütfen bir mesaj girin.")
        return

    temiz_metin = temizle(girilen_metin)
    vektor  = tfidf.transform([temiz_metin])
    tahmin  = model.predict(vektor)[0]

    spam_yuzde = None
    if hasattr(model, "predict_proba"):
        spam_yuzde = model.predict_proba(vektor)[0][1] * 100

    if tahmin == 1:
        sonuc, renk = "Sonuç: SPAM 🚨", "#b00020"
    else:
        sonuc, renk = "Sonuç: NORMAL ✅", "#1b5e20"

    if spam_yuzde is not None:
        sonuc += f"  |  Spam olasılığı: %{spam_yuzde:.2f}"

    sonuc_etiketi.config(text=sonuc, fg=renk)


def temizle_alani():
    metin_alani.delete("1.0", tk.END)
    sonuc_etiketi.config(text="", fg="#222222")
    temizle_aciklama()


tk.Button(buton_cerceve, text="Tahmin Et", command=tahmin_et,
          font=("Arial", 11, "bold"), bg="#1f6feb", fg="white",
          activebackground="#1558b0", activeforeground="white",
          padx=18, pady=8).pack(side=tk.LEFT, padx=8)

tk.Button(buton_cerceve, text="Temizle", command=temizle_alani,
          font=("Arial", 11), bg="#e5e7eb", fg="#111111",
          padx=18, pady=8).pack(side=tk.LEFT, padx=8)

sonuc_etiketi = tk.Label(tab_tahmin, text="", font=("Arial", 13, "bold"),
                          bg="#f5f1e8", fg="#222222")
sonuc_etiketi.pack(pady=(6, 4))

# Explanation buttons
aciklama_cerceve = tk.Frame(tab_tahmin, bg="#f5f1e8")
aciklama_cerceve.pack(fill=tk.X, padx=12, pady=(0, 6))

tk.Button(aciklama_cerceve, text="LIME Açıklaması", font=("Arial", 10, "bold"),
          bg="#10b981", fg="white", padx=12, pady=6,
          command=lambda: aciklama_goster("lime")).pack(side=tk.LEFT, padx=(0, 6))

tk.Button(aciklama_cerceve, text="SHAP Açıklaması", font=("Arial", 10, "bold"),
          bg="#7c3aed", fg="white", padx=12, pady=6,
          command=lambda: aciklama_goster("shap")).pack(side=tk.LEFT, padx=(0, 6))

tk.Button(aciklama_cerceve, text="Açıklamayı Temizle", font=("Arial", 10),
          bg="#e5e7eb", fg="#111111", padx=12, pady=6,
          command=lambda: temizle_aciklama()).pack(side=tk.LEFT)

aciklama_text = scrolledtext.ScrolledText(tab_tahmin, wrap=tk.WORD,
                                           height=5, font=("Arial", 10))
aciklama_text.pack(fill=tk.BOTH, expand=False, padx=20, pady=(4, 6))


def temizle_aciklama():
    global aciklama_canvas_widget
    aciklama_text.delete("1.0", tk.END)
    if aciklama_canvas_widget is not None:
        try:
            aciklama_canvas_widget.get_tk_widget().destroy()
        except Exception:
            pass
        aciklama_canvas_widget = None


def aciklama_goster(yontem: str = "lime"):
    global aciklama_canvas_widget, model, tfidf
    if model is None or tfidf is None:
        messagebox.showwarning("Model yok",
            "Önce bir model yükleyin veya eğitin.")
        return

    metin = metin_alani.get("1.0", tk.END).strip()
    if not metin:
        messagebox.showwarning("Uyarı", "Lütfen bir mesaj girin.")
        return

    try:
        import matplotlib
        matplotlib.use("TkAgg")
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    except Exception as e:
        messagebox.showerror("Eksik paket", f"matplotlib yüklü değil.\npip install matplotlib\n\n{e}")
        return

    temizle_aciklama()
    temiz_metin = temizle(metin)

    if yontem == "lime":
        try:
            from lime import lime_text
        except Exception as e:
            messagebox.showerror("Eksik paket", f"LIME yüklü değil.\npip install lime\n\n{e}")
            return

        def predict_proba_texts(texts):
            X = tfidf.transform([temizle(t) for t in texts])
            return model.predict_proba(X)

        explainer = lime_text.LimeTextExplainer(class_names=["Normal", "Spam"])
        try:
            ac = explainer.explain_instance(temiz_metin, predict_proba_texts, num_features=6)
        except Exception as e:
            messagebox.showerror("LIME hatası", str(e))
            return

        probs = predict_proba_texts([metin])[0]
        aciklama_text.insert(tk.END,
            f"[LIME]  Normal: {probs[0]:.4f}  |  Spam: {probs[1]:.4f}\n\n")
        aciklama_text.insert(tk.END, "Kelime etkileri (+ → spam lehine):\n")
        for kelime, agirlik in ac.as_list():
            aciklama_text.insert(tk.END, f"  {kelime}: {agirlik:+.4f}\n")

        fig = ac.as_pyplot_figure()
        plt.title("LIME – Kelime Önem Dereceleri", fontsize=13)
        plt.tight_layout()

    elif yontem == "shap":
        try:
            import shap
            import numpy as np
        except Exception as e:
            messagebox.showerror("Eksik paket", f"SHAP yüklü değil.\npip install shap\n\n{e}")
            return

        vektor = tfidf.transform([temiz_metin]).toarray()
        kelimeler = tfidf.get_feature_names_out()

        # ── Guard: if every TF-IDF feature is 0, none of the message words
        #    exist in the vocabulary — SHAP will produce all-zero values.
        if vektor.sum() == 0:
            aciklama_text.insert(tk.END,
                "[SHAP]  ⚠️  Mesajdaki hiçbir kelime TF-IDF sözlüğünde bulunamadı.\n\n"
                "Olası nedenler:\n"
                "  • Mesaj çok kısa veya yalnızca sayı/noktalama içeriyor\n"
                "  • Kelimeler modelin eğitildiği veri setinde hiç geçmiyor\n\n"
                "Farklı, daha uzun bir Türkçe mesaj deneyin.")
            return

        try:
            if hasattr(model, "coef_"):
                # Logistic Regression: exact contribution per word =
                # tfidf_weight * model_coefficient  (no explainer needed)
                import numpy as np
                coef = model.coef_[0]       # shape: (n_features,)
                vals = vektor[0] * coef     # element-wise word contribution
            else:
                # Tree model (RF, XGBoost, LightGBM)
                import numpy as np
                ex = shap.TreeExplainer(model)
                shap_vals = ex.shap_values(vektor, check_additivity=False)
                if isinstance(shap_vals, list):
                    vals = shap_vals[1][0]
                elif len(np.array(shap_vals).shape) == 3:
                    vals = np.array(shap_vals)[0, :, 1]
                else:
                    vals = np.array(shap_vals)[0]
        except Exception as e:
            messagebox.showerror("SHAP hatası", str(e))
            return

        vals = np.array(vals, dtype=float)

        # Only keep features that actually appeared in this message
        nonzero_mask = vektor[0] > 0
        masked_vals  = vals * nonzero_mask   # zero out words not in message

        # Top 10 by absolute SHAP value among words present in the message
        nonzero_indices = np.where(nonzero_mask)[0]
        if len(nonzero_indices) == 0:
            aciklama_text.insert(tk.END, "[SHAP]  Mesajda tanınan kelime bulunamadı.")
            return

        top_n = min(10, len(nonzero_indices))
        sorted_idx = nonzero_indices[np.argsort(np.abs(masked_vals[nonzero_indices]))[::-1]][:top_n]

        aciklama_text.insert(tk.END, "[SHAP]  Bu mesaj için en etkili kelimeler:\n\n")
        for i in sorted_idx:
            aciklama_text.insert(
                tk.END, f"  {kelimeler[i]:<20} SHAP={vals[i]:+.4f}\n")

        fig, ax = plt.subplots(figsize=(8, 4))
        top_words = [kelimeler[i] for i in sorted_idx]
        top_vals  = [vals[i] for i in sorted_idx]
        colors = ["#b00020" if v > 0 else "#1f6feb" for v in top_vals]
        ax.barh(top_words[::-1], top_vals[::-1], color=colors[::-1])
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title("SHAP – Bu Mesaj İçin Kelime Katkıları", fontsize=13)
        ax.set_xlabel("SHAP Değeri")
        plt.tight_layout()
    else:
        return

    aciklama_canvas_widget = FigureCanvasTkAgg(fig, master=tab_tahmin)
    aciklama_canvas_widget.draw()
    aciklama_canvas_widget.get_tk_widget().pack(
        fill=tk.BOTH, expand=False, padx=20, pady=(0, 10))
    plt.close(fig)


# ── Model status bar ──────────────────────────────────────────────────────────
model_durum_etiketi = tk.Label(tab_tahmin, text="Model: yüklenmedi",
                                font=("Arial", 9, "italic"),
                                bg="#f5f1e8", fg="#888888")
model_durum_etiketi.pack(side=tk.BOTTOM, pady=(0, 6))

def model_durum_guncelle(metin: str):
    model_durum_etiketi.config(text=f"Model: {metin}")


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 2 – MODELİ EĞİT
# ══════════════════════════════════════════════════════════════════════════════
tk.Label(tab_egitim, text="Modeli Yeniden Eğit",
         font=("Arial", 16, "bold"), bg="#f5f1e8").pack(pady=(14, 4))

tk.Label(tab_egitim,
         text="CSV dosyasını seçin (noktalı virgül ayraçlı, sütunlar: Message / GroupText)",
         font=("Arial", 10), bg="#f5f1e8", fg="#555555").pack(pady=(0, 8))

csv_yolu_var = tk.StringVar()
csv_cerceve = tk.Frame(tab_egitim, bg="#f5f1e8")
csv_cerceve.pack(fill=tk.X, padx=20, pady=4)

csv_entry = tk.Entry(csv_cerceve, textvariable=csv_yolu_var,
                     font=("Arial", 11), width=55)
csv_entry.pack(side=tk.LEFT, expand=True, fill=tk.X)

def csv_sec():
    yol = filedialog.askopenfilename(
        title="CSV dosyasını seçin",
        filetypes=[("CSV dosyaları", "*.csv"), ("Tüm dosyalar", "*.*")]
    )
    if yol:
        csv_yolu_var.set(yol)

tk.Button(csv_cerceve, text="Gözat…", command=csv_sec,
          font=("Arial", 10), bg="#e5e7eb", padx=8).pack(side=tk.LEFT, padx=(6, 0))

egitim_log = scrolledtext.ScrolledText(tab_egitim, wrap=tk.WORD,
                                        height=18, font=("Courier", 10),
                                        state=tk.DISABLED, bg="#1e1e1e", fg="#d4d4d4")
egitim_log.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)

egitim_buton = tk.Button(tab_egitim, text="▶  Eğitimi Başlat",
                          font=("Arial", 11, "bold"),
                          bg="#1f6feb", fg="white", padx=20, pady=8)
egitim_buton.pack(pady=(0, 12))

def log_yaz(metin: str):
    """Append a line to the training log (thread-safe via after)."""
    def _append():
        egitim_log.config(state=tk.NORMAL)
        egitim_log.insert(tk.END, metin + "\n")
        egitim_log.see(tk.END)
        egitim_log.config(state=tk.DISABLED)
    root.after(0, _append)

def egitim_bitti(ok, yeni_model, yeni_tfidf, metrics_df):
    global model, tfidf
    egitim_buton.config(state=tk.NORMAL, text="▶  Eğitimi Başlat")
    if ok:
        model = yeni_model
        tfidf = yeni_tfidf
        model_durum_guncelle("Logistic Regression (yeni eğitildi)")
        log_yaz("\n✓ Eğitim tamamlandı. Model tahmin sekmesine yüklendi.")
        # Populate metrics tab
        _metrik_goster(metrics_df)
        nb.select(tab_metrikler)
    else:
        log_yaz("✗ Eğitim başarısız.")

def egitimi_baslat():
    csv = csv_yolu_var.get().strip()
    if not csv or not Path(csv).exists():
        messagebox.showwarning("CSV eksik", "Lütfen geçerli bir CSV dosyası seçin.")
        return
    egitim_buton.config(state=tk.DISABLED, text="Eğitiliyor…")
    egitim_log.config(state=tk.NORMAL)
    egitim_log.delete("1.0", tk.END)
    egitim_log.config(state=tk.DISABLED)
    threading.Thread(
        target=modeli_egit,
        args=(csv, log_yaz, egitim_bitti),
        daemon=True
    ).start()

egitim_buton.config(command=egitimi_baslat)

# Also show a "load existing .pkl" button
def pkl_yukle():
    yol = filedialog.askopenfilename(
        title="pkl dosyasını seçin",
        filetypes=[("Pickle dosyaları", "*.pkl"), ("Tüm dosyalar", "*.*")]
    )
    if not yol:
        return
    try:
        global model, tfidf
        model, tfidf = modeli_yukle(Path(yol))
        model_durum_guncelle(f"Yüklendi: {Path(yol).name}")
        messagebox.showinfo("Başarılı", f"Model yüklendi:\n{yol}")
    except Exception as e:
        messagebox.showerror("Hata", str(e))

tk.Button(tab_egitim, text="📂  Mevcut .pkl Yükle", command=pkl_yukle,
          font=("Arial", 10), bg="#e5e7eb", fg="#111111",
          padx=14, pady=6).pack(pady=(0, 14))


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 3 – METRİKLER
# ══════════════════════════════════════════════════════════════════════════════
tk.Label(tab_metrikler, text="Model Performans Karşılaştırması",
         font=("Arial", 16, "bold"), bg="#f5f1e8").pack(pady=(14, 8))

metrik_frame = tk.Frame(tab_metrikler, bg="#f5f1e8")
metrik_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=6)

metrik_tree = ttk.Treeview(metrik_frame,
                            columns=("Model","Accuracy","Precision","Recall","F1"),
                            show="headings", height=8)
for col, w in [("Model",200),("Accuracy",100),("Precision",100),
               ("Recall",100),("F1",100)]:
    metrik_tree.heading(col, text=col)
    metrik_tree.column(col, width=w, anchor=tk.CENTER)

scrollbar = ttk.Scrollbar(metrik_frame, orient=tk.VERTICAL,
                           command=metrik_tree.yview)
metrik_tree.configure(yscroll=scrollbar.set)
metrik_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

metrik_aciklama = tk.Label(tab_metrikler,
    text="Metrikler burada görünecek (eğitim tamamlandıktan sonra).",
    font=("Arial", 10, "italic"), bg="#f5f1e8", fg="#888888")
metrik_aciklama.pack(pady=8)


def _metrik_goster(df):
    for row in metrik_tree.get_children():
        metrik_tree.delete(row)
    for _, r in df.iterrows():
        metrik_tree.insert("", tk.END, values=(
            r["Model"], r["Accuracy"], r["Precision"], r["Recall"], r["F1-Score"]
        ))
    metrik_aciklama.config(
        text="✓ Eğitim sonuçları gösteriliyor. Varsayılan model: Logistic Regression",
        fg="#1b5e20")


# ─────────────────────────────────────────────────────────────────────────────
#  Startup: try to auto-load existing pkl
# ─────────────────────────────────────────────────────────────────────────────
try:
    model, tfidf = modeli_yukle()
    model_durum_guncelle(f"Yüklendi: {PKL_ADI}")
except FileNotFoundError:
    model_durum_guncelle("Bulunamadı – lütfen eğitin veya yükleyin")
except Exception as e:
    model_durum_guncelle(f"Yüklenemedi: {e}")

root.mainloop()