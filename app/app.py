"""Film Yorumu Duygu Analizi: BERT modelleri karşılaştırma arayüzü.

Çalıştırma (proje kök klasöründe):
    streamlit run app/app.py
"""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config  # noqa: E402
from src.predict import available_models, predict_proba  # noqa: E402

st.set_page_config(page_title="Film Yorumu Duygu Analizi", page_icon="🎬", layout="wide")


# ---------------------------------------------------------------- yardımcılar
def read_json(path):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def fig(name, caption=None):
    p = config.FIG_DIR / name
    if p.exists():
        st.image(str(p), caption=caption, width="stretch")
    else:
        st.info(f"Bu grafik henüz üretilmedi ({name}). README'deki adımları izleyin.")


def safe_csv(path):
    """Dosya yoksa ya da boşsa None döndürür (arayüz çökmesin diye)."""
    try:
        df = pd.read_csv(path)
        return df if len(df) else None
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return None


def label_text(prob):
    return "Olumlu 😊" if prob >= 0.5 else "Olumsuz 😞"


models = available_models()
comparison = config.RESULTS_DIR / "karsilastirma.csv"

# ---------------------------------------------------------------- kenar çubuğu
with st.sidebar:
    st.title("🎬 Film Yorumu Duygu Analizi")
    st.markdown(
        "Bu uygulama bir film yorumunun **olumlu mu olumsuz mu** olduğunu tahmin eder "
        "ve üç güncel BERT modelini klasik yöntemlerle karşılaştırır.")
    st.markdown("**Nasıl kullanılır?**\n"
                "1. *Tek yorum* sekmesine bir yorum yazın.\n"
                "2. Çok sayıda yorum için *Toplu analiz* sekmesine dosya yükleyin.\n"
                "3. Hangi modelin daha iyi olduğunu *Model karşılaştırması* sekmesinde görün.\n"
                "4. Önerileri *Karar önerileri* sekmesinde okuyun.")
    st.divider()
    if models:
        st.success(f"{len(models)} model kullanıma hazır.")
    else:
        st.error("Henüz eğitilmiş model yok. README'deki 'Kurulum ve çalıştırma' adımlarını izleyin.")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📝 Tek yorum", "📂 Toplu analiz", "📊 Model karşılaştırması", "🔍 Veri ve hata analizi",
     "💡 Karar önerileri"])

# ---------------------------------------------------------------- 1. tek yorum
with tab1:
    st.header("Bir yorumun duygusunu öğrenin")
    text = st.text_area("Film yorumunu buraya yazın ya da yapıştırın:", height=160,
                        placeholder="Örnek: The acting was brilliant but the plot dragged on forever...")
    chosen = st.multiselect("Hangi modeller kullanılsın?", list(models), default=list(models),
                            format_func=lambda k: models[k])
    if st.button("Analiz et", type="primary"):
        if not models:
            st.error("Kullanılabilir model yok. Önce modelleri eğitin.")
        elif not text.strip():
            st.warning("Lütfen bir yorum yazın.")
        elif len(text.split()) < 3:
            st.warning("Yorum çok kısa. Güvenilir sonuç için en az birkaç kelimelik bir cümle yazın.")
        elif not chosen:
            st.warning("En az bir model seçin.")
        else:
            rows = []
            with st.spinner("Modeller yorumu okuyor..."):
                for k in chosen:
                    try:
                        p = float(predict_proba(k, [text])[0])
                        rows.append({"Model": models[k], "Tahmin": label_text(p),
                                     "Olumlu olasılığı": p})
                    except Exception as e:  # noqa: BLE001
                        st.error(f"{models[k]} çalıştırılamadı: {e}")
            if rows:
                res = pd.DataFrame(rows)
                votes = (res["Olumlu olasılığı"] >= 0.5).sum()
                final = "Olumlu" if votes > len(res) / 2 else "Olumsuz"
                agree = votes in (0, len(res))
                st.subheader(f"Sonuç: **{final}**")
                if agree:
                    st.success("Bütün modeller aynı fikirde, sonuç güvenilir.")
                else:
                    st.warning(f"Modeller ayrıştı ({votes}/{len(res)} olumlu dedi). "
                               "Yorum karışık duygu ya da ironi içeriyor olabilir; bir insanın "
                               "okuması önerilir.")
                import altair as alt
                chart = alt.Chart(res).mark_bar().encode(
                    x=alt.X("Olumlu olasılığı:Q", scale=alt.Scale(domain=[0, 1]),
                            axis=alt.Axis(format="%", title="Olumlu olasılığı")),
                    y=alt.Y("Model:N", sort=None, title=None),
                    color=alt.condition(alt.datum["Olumlu olasılığı"] >= 0.5,
                                        alt.value("#2e7d32"), alt.value("#c62828")))
                rule = alt.Chart(pd.DataFrame({"x": [0.5]})).mark_rule(strokeDash=[4, 4]).encode(x="x:Q")
                st.altair_chart(chart + rule, width="stretch")
                st.dataframe(res.style.format({"Olumlu olasılığı": "{:.1%}"}), hide_index=True)
                st.caption("Olumlu olasılığı %50'nin üzerindeyse yorum olumlu sayılır. "
                           "%50'ye yakın değerler modelin kararsız olduğunu gösterir.")

# ---------------------------------------------------------------- 2. toplu analiz
with tab2:
    st.header("Dosyadaki bütün yorumları analiz edin")
    st.markdown("CSV ya da Excel dosyası yükleyin. Dosyada yorumların bulunduğu bir sütun olmalı. "
                "Gerçek etiketler (olumlu/olumsuz) de varsa modelin doğruluğu ayrıca hesaplanır.")
    up = st.file_uploader("Dosya seçin", type=["csv", "xlsx", "tsv"])
    if up is not None:
        try:
            if up.name.endswith(".xlsx"):
                df = pd.read_excel(up)
            else:
                df = pd.read_csv(up, sep="\t" if up.name.endswith(".tsv") else ",")
        except Exception as e:  # noqa: BLE001
            st.error(f"Dosya okunamadı. CSV ya da Excel olduğundan emin olun. Ayrıntı: {e}")
            df = None
        if df is not None and df.empty:
            st.error("Dosya boş görünüyor.")
        elif df is not None:
            st.write(f"{len(df):,} satır bulundu. İlk satırlar:")
            st.dataframe(df.head(), hide_index=True)
            text_cols = [c for c in df.columns if df[c].dtype == object]
            if not text_cols:
                st.error("Dosyada metin içeren bir sütun bulunamadı.")
            else:
                col = st.selectbox("Yorumlar hangi sütunda?", text_cols)
                label_col = st.selectbox("Gerçek etiket sütunu (varsa):", ["(yok)"] + list(df.columns))
                key = st.selectbox("Model", list(models), format_func=lambda k: models[k]) if models else None
                limit = st.number_input("En fazla kaç satır analiz edilsin?", 1, len(df), min(len(df), 2000))
                if st.button("Toplu analizi başlat", type="primary"):
                    if key is None:
                        st.error("Kullanılabilir model yok.")
                    else:
                        part = df.head(int(limit)).copy()
                        part[col] = part[col].fillna("").astype(str)
                        with st.spinner(f"{len(part):,} yorum analiz ediliyor..."):
                            probs = predict_proba(key, part[col].tolist())
                        part["olumlu_olasiligi"] = probs.round(4)
                        part["tahmin"] = ["Olumlu" if p >= 0.5 else "Olumsuz" for p in probs]
                        c1, c2, c3 = st.columns(3)
                        c1.metric("Olumlu yorum", f"{(probs >= 0.5).mean():.1%}")
                        c2.metric("Olumsuz yorum", f"{(probs < 0.5).mean():.1%}")
                        c3.metric("Kararsız (%40-60 arası)", f"{((probs > .4) & (probs < .6)).mean():.1%}")
                        st.bar_chart(part["tahmin"].value_counts())
                        if label_col != "(yok)":
                            from src.data import normalize_label
                            try:
                                y = part[label_col].map(normalize_label)
                                acc = ((probs >= 0.5).astype(int) == y).mean()
                                st.info(f"Gerçek etiketlere göre doğruluk: **{acc:.2%}**")
                            except ValueError as e:
                                st.warning(f"Etiket sütunu okunamadı: {e}")
                        st.dataframe(part[[col, "tahmin", "olumlu_olasiligi"]], hide_index=True)
                        st.download_button("Sonuçları indir (CSV)", part.to_csv(index=False).encode("utf-8"),
                                           "duygu_tahminleri.csv", "text/csv")

# ---------------------------------------------------------------- 3. karşılaştırma
with tab3:
    st.header("Hangi model daha başarılı?")
    if not comparison.exists():
        st.info("Karşılaştırma henüz yapılmadı. Modelleri eğittikten sonra `python -m src.compare` çalıştırın.")
    else:
        t = pd.read_csv(comparison)
        best = t.iloc[0]
        klasik = t[t["Aile"] == "Klasik"]
        st.success(f"En iyi model **{best['Model']}**: test kümesindeki yorumların "
                   f"**%{100 * best['Accuracy']:.1f}**'ini doğru sınıflandırdı (macro F1 = {best['Macro F1']:.4f}).")
        if len(klasik) and best["Aile"] != "Klasik":
            kb = klasik.iloc[0]
            st.markdown(f"En iyi klasik yöntem **{kb['Model']}** ile karşılaştırıldığında hata oranı "
                        f"%{100 * (1 - kb['Accuracy']):.1f}'den %{100 * (1 - best['Accuracy']):.1f}'e düştü; "
                        f"yani her 1000 yorumda yaklaşık **{1000 * (best['Accuracy'] - kb['Accuracy']):.0f}** "
                        f"yorum daha doğru sınıflandırıldı.")
        st.dataframe(t, hide_index=True)
        st.caption("Macro F1: iki sınıftaki başarının ortalaması. %95 GA: bootstrap güven aralığı; "
                   "iki modelin aralıkları çakışıyorsa farkları rastlantı olabilir.")
        c1, c2 = st.columns(2)
        with c1:
            fig("k_1_basarim.png")
            fig("k_3_roc.png")
        with c2:
            fig("k_2_karisiklik.png")
            fig("k_4_hiz_basarim.png")
        mc = safe_csv(config.RESULTS_DIR / "mcnemar.csv")
        if mc is not None:
            st.subheader("Farklar istatistiksel olarak anlamlı mı? (McNemar testi)")
            st.dataframe(mc, hide_index=True)
            st.caption("p değeri 0,05'ten küçükse iki modelin başarı farkı rastlantıyla açıklanamaz.")
        st.caption("Not: DeBERTa-v3 yarım duyarlıkta sayısal taşma yaptığı için tam duyarlıkla (fp32) "
                   "eğitildi; diğer BERT modelleri yarım duyarlıkla. Eğitim süreleri bu farkı içerir.")

    # Elle etiketlenmiş 200 yorum (altın standart)
    gold = safe_csv(config.RESULTS_DIR / "gold" / "gold_karsilastirma.csv")
    if gold is not None:
        st.header("Elle etiketlenmiş 200 yorumda başarı")
        uyum = read_json(config.RESULTS_DIR / "gold" / "gold_uyum.json") or {}
        st.markdown(
            "Eğitimde hiç kullanılmayan 200 kısa yorum proje sahibi tarafından **tek tek okunup** "
            "olumlu/olumsuz olarak etiketlendi (altın standart). Modeller bu etiketlere göre ölçüldü.")
        if uyum:
            c = st.columns(3)
            c[0].metric("Etiketlenen yorum", uyum.get("yorum_sayisi", 200))
            c[1].metric("IMDb etiketiyle aynı", f"%{100 * uyum.get('imdb_ile_ayni_oran', 0):.0f}")
            c[2].metric("Cohen kappa (uyum)", f"{uyum.get('cohen_kappa', 0):.2f}")
            st.caption("Kappa 0,81 ve üzeri 'neredeyse mükemmel uyum' sayılır (Landis ve Koch, 1977). "
                       "Ayrışan yorumların çoğu alaycı ya da karışık duygulu yorumlardır.")
        show = [c for c in ["Model", "Aile", "Accuracy", "Macro F1", "ROC AUC", "Hata sayısı"] if c in gold]
        st.dataframe(gold[show], hide_index=True)
        fig("g_1_gold_basarim.png")

# ---------------------------------------------------------------- 4. veri & hata
with tab4:
    st.header("Veri kümesi")
    rep = read_json(config.METRIC_DIR / "veri_raporu.json")
    if rep:
        c = st.columns(4)
        c[0].metric("Ham yorum", f"{rep['ham_satir']:,}")
        c[1].metric("Temizlenmiş yorum", f"{rep['temiz_satir']:,}")
        c[2].metric("Atılan tekrar", f"{rep['yinelenen']:,}")
        c[3].metric("Test kümesi", f"{rep['bolmeler']['test']:,}")
    c1, c2 = st.columns(2)
    with c1:
        fig("eda_1_sinif_dagilimi.png")
        fig("eda_3_uzunluk_kutu.png")
    with c2:
        fig("eda_2_uzunluk_dagilimi.png")
        fig("eda_5_token_kapsami.png")
    fig("eda_4_ayirt_edici_kelimeler.png")
    fig("eda_6_puan_dagilimi.png")

    st.header("Modeller nerede yanılıyor?")
    fig("k_5_uzunluk_hata.png")
    err_dir = config.RESULTS_DIR / "hata_analizi"
    opts = {"tum_modellerin_yanildigi.csv": "Bütün modellerin yanıldığı yorumlar",
            "bert_dogru_klasik_yanlis.csv": "BERT'in doğru, klasik yöntemlerin yanlış bildiği yorumlar"}
    for f, title in opts.items():
        ex = safe_csv(err_dir / f)
        if ex is not None:
            with st.expander(f"{title} ({len(ex)} örnek)"):
                st.dataframe(ex, hide_index=True)

# ---------------------------------------------------------------- 5. öneriler
with tab5:
    st.header("Bu sonuçlar ne işe yarar?")
    if comparison.exists():
        t = pd.read_csv(comparison)
        best = t.iloc[0]
        fastest = t.sort_values("1000 yorum çıkarım (sn)").iloc[0]
        st.markdown(f"""
**1. Yüksek doğruluk gereken işlerde {best['Model']} kullanılmalı.**
Bir yapım şirketi ya da dağıtıcı, filmin vizyondaki ilk haftasında gelen yorumları bu modelle
otomatik sınıflandırarak izleyici tepkisini günler yerine dakikalar içinde ölçebilir.

**2. Hız ve maliyet önemliyse {fastest['Model']} yeterli olabilir.**
1000 yorumu yaklaşık {fastest['1000 yorum çıkarım (sn)']:.2f} saniyede işler. GPU gerektirmeyen
bir ön filtre olarak kullanılıp yalnızca kararsız yorumlar BERT modeline gönderilebilir.

**3. Modellerin ayrıştığı ya da olasılığın %40-60 arasında kaldığı yorumlar insan tarafından okunmalı.**
Hata analizi, bütün modellerin yanıldığı yorumların çoğunlukla ironi, karışık duygu
("oyunculuk harika ama senaryo berbat") ya da çok uzun yorumlar olduğunu gösterir.

**4. Uzun yorumlar için daha uzun bağlam destekleyen modeller tercih edilmeli.**
Modeller en fazla {config.MAX_LEN} alt kelime okuyor; daha uzun yorumların sonu kesiliyor.
""")
    else:
        st.info("Öneriler, modeller karşılaştırıldıktan sonra sonuçlara göre burada gösterilir.")
    st.subheader("Sınırlılıklar")
    st.markdown(
        "- Model yalnızca **olumlu/olumsuz** ayrımı yapar; nötr yorumlar için eğitilmedi.\n"
        "- Eğitim verisi film yorumlarıdır; ürün ya da otel yorumlarında başarı düşebilir.\n"
        "- İroni ve alay içeren yorumlarda hata oranı yüksektir.\n"
        f"- {config.MAX_LEN} alt kelimeden uzun yorumların yalnızca başı okunur.")
