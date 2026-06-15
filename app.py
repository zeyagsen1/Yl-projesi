from pathlib import Path
import pickle
import re
import string
import warnings
import tkinter as tk
from tkinter import messagebox, scrolledtext
import sys
import os

# Suppress scikit-learn InconsistentVersionWarning globally to avoid noisy console warnings
try:
    from sklearn.exceptions import InconsistentVersionWarning
    warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
except Exception:
    pass


APP_TITLE = "Spam Tespit Uygulamasi"


def temizle(metin: str) -> str:
    if not isinstance(metin, str):
        return ""

    metin = metin.replace("I", "ı").replace("İ", "i").lower()
    metin = re.sub(r"http\S+|www\S+", "", metin)
    metin = re.sub(r"\d+", "", metin)
    metin = metin.translate(str.maketrans("", "", string.punctuation))
    metin = re.sub(r"\s+", " ", metin).strip()
    return metin


def modeli_yukle():
    pkl_dosyasi = Path(__file__).with_name("spam_model_paketi.pkl")
    if not pkl_dosyasi.exists():
        raise FileNotFoundError(f"Model dosyasi bulunamadi: {pkl_dosyasi}")

    # Bazı durumlarda model pickle'ı farklı sklearn sürümüyle oluşturulmuş olabilir.
    # Bu durumda InconsistentVersionWarning verilir; burada yüklemeyi engellememesi
    # için uyarıyı yakalayıp yok sayıyoruz. En doğru çözüm modeli bulunduğunuz
    # ortamda yeniden eğitmek/tkaydetmektir.
    # Additionally wrap the pickle load to be safe
    try:
        # Redirect stderr temporarily to suppress unpickle warnings that print
        devnull = open(os.devnull, 'w')
        old_stderr = sys.stderr
        try:
            sys.stderr = devnull
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=Warning)
                with pkl_dosyasi.open("rb") as dosya:
                    paket = pickle.load(dosya)
        finally:
            sys.stderr = old_stderr
            devnull.close()
    except Exception as e:
        # re-raise with clearer message
        raise RuntimeError(f"Model yüklenirken hata oluştu: {e}") from e

    model = paket["model"]
    tfidf = paket["tfidf"]
    return model, tfidf


def tahmin_et():
    girilen_metin = metin_alani.get("1.0", tk.END).strip()
    if not girilen_metin:
        messagebox.showwarning("Uyari", "Lutfen bir mesaj girin.")
        return

    temiz_metin = temizle(girilen_metin)
    vektor = tfidf.transform([temiz_metin])
    tahmin = model.predict(vektor)[0]

    if hasattr(model, "predict_proba"):
        olasilik = model.predict_proba(vektor)[0][1]
        spam_yuzde = olasilik * 100
    else:
        spam_yuzde = None

    if tahmin == 1:
        sonuc = "Sonuc: SPAM"
        renk = "#b00020"
    else:
        sonuc = "Sonuc: NORMAL"
        renk = "#1b5e20"

    if spam_yuzde is not None:
        sonuc += f" | Spam olasiligi: %{spam_yuzde:.2f}"

    sonuc_etiketi.config(text=sonuc, fg=renk)


def temizle_alani():
    metin_alani.delete("1.0", tk.END)
    sonuc_etiketi.config(text="", fg="#222222")


try:
    model, tfidf = modeli_yukle()
except Exception as hata:
    error_root = tk.Tk()
    error_root.withdraw()
    messagebox.showerror("Model yuklenemedi", str(hata))
    error_root.destroy()
    raise SystemExit(1)


root = tk.Tk()
root.title(APP_TITLE)
root.geometry("760x520")
root.minsize(680, 460)
root.configure(bg="#f5f1e8")

baslik = tk.Label(
    root,
    text=APP_TITLE,
    font=("Arial", 20, "bold"),
    bg="#f5f1e8",
    fg="#1f1f1f",
)
baslik.pack(pady=(18, 6))

aciklama = tk.Label(
    root,
    text="Mesajinizi yazin ve modelin spam olup olmadigini gorun.",
    font=("Arial", 11),
    bg="#f5f1e8",
    fg="#444444",
)
aciklama.pack(pady=(0, 12))

metin_alani = scrolledtext.ScrolledText(root, wrap=tk.WORD, height=12, font=("Arial", 12))
metin_alani.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)

buton_cerceve = tk.Frame(root, bg="#f5f1e8")
buton_cerceve.pack(pady=10)

tahmin_butonu = tk.Button(
    buton_cerceve,
    text="Tahmin Et",
    command=tahmin_et,
    font=("Arial", 11, "bold"),
    bg="#1f6feb",
    fg="white",
    activebackground="#1558b0",
    activeforeground="white",
    padx=18,
    pady=8,
)
tahmin_butonu.pack(side=tk.LEFT, padx=8)

temizle_butonu = tk.Button(
    buton_cerceve,
    text="Temizle",
    command=temizle_alani,
    font=("Arial", 11),
    bg="#e5e7eb",
    fg="#111111",
    padx=18,
    pady=8,
)
temizle_butonu.pack(side=tk.LEFT, padx=8)

sonuc_etiketi = tk.Label(
    root,
    text="",
    font=("Arial", 13, "bold"),
    bg="#f5f1e8",
    fg="#222222",
)
sonuc_etiketi.pack(pady=(8, 20))

# --- Açıklama (LIME) bölümü: metin bazlı lokal açıklama ve grafik gömme ---
aciklama_cerceve = tk.Frame(root, bg="#f5f1e8")
aciklama_cerceve.pack(fill=tk.BOTH, expand=False, padx=12, pady=(0,12))

aciklama_buton = tk.Button(
    aciklama_cerceve,
    text="Açıklama Göster",
    font=("Arial", 10, "bold"),
    bg="#10b981",
    fg="white",
    command=lambda: aciklama_goster(),
    padx=12,
    pady=6,
)
aciklama_buton.pack(side=tk.LEFT, padx=(0,8))

aciklama_temiz_buton = tk.Button(
    aciklama_cerceve,
    text="Açıklamayı Temizle",
    font=("Arial", 10),
    bg="#e5e7eb",
    fg="#111111",
    command=lambda: temizle_aciklama(),
    padx=12,
    pady=6,
)
aciklama_temiz_buton.pack(side=tk.LEFT)

# Alan: açıklama metin çıktısı
aciklama_text = scrolledtext.ScrolledText(root, wrap=tk.WORD, height=6, font=("Arial", 10))
aciklama_text.pack(fill=tk.BOTH, expand=False, padx=20, pady=(6,8))

# Place holder for matplotlib canvas (will be created dynamically)
aciklama_canvas_widget = None


def temizle_aciklama():
    global aciklama_canvas_widget
    aciklama_text.delete("1.0", tk.END)
    if aciklama_canvas_widget is not None:
        try:
            aciklama_canvas_widget.get_tk_widget().destroy()
        except Exception:
            pass
        aciklama_canvas_widget = None


def aciklama_goster():
    """LIME kullanarak girilen metin için lokal açıklama üretir ve grafiği gösterir.

    Bu fonksiyon eksik kütüphaneler varsa kullanıcıya yükleme talimatı verir.
    """
    global aciklama_canvas_widget
    metin = metin_alani.get("1.0", tk.END).strip()
    if not metin:
        messagebox.showwarning("Uyari", "Lutfen bir mesaj girin (açıklama için).")
        return

    try:
        from lime import lime_text
        # Ensure matplotlib uses the TkAgg backend so figures embed in Tkinter
        import matplotlib
        matplotlib.use('TkAgg')
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    except Exception as e:
        messagebox.showerror(
            "Eksik paket",
            "LIME veya matplotlib yüklü değil. Lütfen terminalde\n\npip install lime matplotlib\n\nkomutunu çalıştırın ve uygulamayı yeniden başlatın.\n\nHata: %s" % e,
        )
        return

    try:
        # LIME expects a function that accepts list-of-strings and returns probability arrays
        def predict_proba_texts(texts):
            temizlenen = [temizle(t) for t in texts]
            X = tfidf.transform(temizlenen)
            return model.predict_proba(X)

        explainer = lime_text.LimeTextExplainer(class_names=["Normal", "Spam"])
        temiz_metin = temizle(metin)
        aciklama = explainer.explain_instance(temiz_metin, predict_proba_texts, num_features=6)

        # Yazılı açıklamayı göster
        aciklama_text.delete("1.0", tk.END)
        probs = predict_proba_texts([metin])[0]
        aciklama_text.insert(tk.END, f"Model tahmini - Normal: {probs[0]:.4f}, Spam: {probs[1]:.4f}\n\n")
        aciklama_text.insert(tk.END, "Kelime etkileri (pozitif -> spam lehine):\n")
        for kelime, agirlik in aciklama.as_list():
            aciklama_text.insert(tk.END, f"{kelime}: {agirlik:.4f}\n")

        # Grafiği oluştur ve Tk içine göm
        fig = aciklama.as_pyplot_figure()
        plt.tight_layout()

        # Temizle önceki canvas
        if aciklama_canvas_widget is not None:
            try:
                aciklama_canvas_widget.get_tk_widget().destroy()
            except Exception:
                pass

        aciklama_canvas_widget = FigureCanvasTkAgg(fig, master=root)
        aciklama_canvas_widget.draw()
        aciklama_canvas_widget.get_tk_widget().pack(fill=tk.BOTH, expand=False, padx=20, pady=(0,12))
        plt.close(fig)

    except Exception as e:
        messagebox.showerror("Açıklama hatası", f"Açıklama üretilemedi: {e}")


root.mainloop()