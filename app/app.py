"""Film Yorumu Duygu Analizi: üç güncel BERT modelini klasik yöntemlerle karşılaştıran arayüz.

Çalıştırma (proje kök klasöründe):
    streamlit run app/app.py
"""
import json
import re
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config  # noqa: E402
from src.predict import available_models, predict_proba  # noqa: E402

st.set_page_config(page_title="Film Yorumu Duygu Analizi", page_icon="🎬", layout="wide")

# ---------------------------------------------------------------- görünüm
st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1250px;}
.hero {background: linear-gradient(120deg, #1f2a44 0%, #3b2a4f 55%, #8e1b2e 100%);
       color: #fff; border-radius: 18px; padding: 28px 34px; margin-bottom: 18px;}
.hero h1 {color: #fff; font-size: 2.1rem; margin: 0 0 6px 0; padding: 0;}
.hero p {color: #e9e6f2; font-size: 1.05rem; margin: 0;}
.kpi {background: #fff; border: 1px solid #ececf1; border-radius: 14px; padding: 14px 18px;
      box-shadow: 0 1px 3px rgba(20,20,50,.06); height: 100%;}
.kpi .v {font-size: 1.7rem; font-weight: 700; color: #1f2a44; line-height: 1.2;}
.kpi .l {font-size: .86rem; color: #6b6b80; margin-top: 2px;}
.verdict {border-radius: 16px; padding: 22px 26px; color: #fff; margin: 8px 0 14px 0;}
.verdict.pos {background: linear-gradient(120deg, #1b5e20, #2e7d32);}
.verdict.neg {background: linear-gradient(120deg, #8e1b2e, #c62828);}
.verdict .big {font-size: 2rem; font-weight: 700;}
.verdict .small {font-size: 1rem; opacity: .92;}
.note {background: #f6f5fb; border-left: 4px solid #3b2a4f; border-radius: 8px;
       padding: 10px 14px; color: #33334a; font-size: .93rem;}
.stTabs [data-baseweb="tab-list"] {gap: 6px;}
.stTabs [data-baseweb="tab"] {background: #f4f3f8; border-radius: 10px 10px 0 0; padding: 8px 16px;}
.stTabs [aria-selected="true"] {background: #1f2a44 !important; color: #fff !important;}
.flow {display: flex; gap: 10px; margin: 4px 0 18px 0; flex-wrap: wrap;}
.flow .st {flex: 1 1 200px; background: #fff; border: 1px solid #ececf1; border-radius: 14px;
           padding: 12px 16px; position: relative; box-shadow: 0 1px 3px rgba(20,20,50,.06);}
.flow .st .n {font-size: .78rem; font-weight: 700; color: #8e1b2e; letter-spacing: .04em;}
.flow .st .t {font-size: 1.05rem; font-weight: 700; color: #1f2a44;}
.flow .st .d {font-size: .84rem; color: #55556a; margin-top: 2px;}
footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- yardımcılar
def read_json(path):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def safe_csv(path):
    """Dosya yoksa ya da boşsa None döndürür (arayüz çökmesin diye)."""
    try:
        df = pd.read_csv(path)
        return df if len(df) else None
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return None


def fig(name, caption=None):
    p = config.FIG_DIR / name
    if p.exists():
        st.image(str(p), caption=caption, width="stretch")


def kpi(col, value, label):
    col.markdown(f'<div class="kpi"><div class="v">{value}</div><div class="l">{label}</div></div>',
                 unsafe_allow_html=True)


def note(text):
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


EN_WORDS = {"the", "a", "an", "and", "is", "was", "it", "this", "of", "to", "in", "i", "but",
            "film", "movie", "not", "very", "so", "with", "for", "that", "are", "be", "bad", "good"}


def looks_english(text):
    """Kaba dil denetimi: Türkçe harf yoksa ve kelimelerin bir kısmı sık İngilizce kelimeyse."""
    if re.search(r"[çğışöüÇĞİŞÖÜ]", text):
        return False
    words = re.findall(r"[a-zA-Z']+", text.lower())
    return bool(words) and sum(w in EN_WORDS for w in words) / len(words) >= 0.08


def pct(x):
    return f"%{100 * x:.1f}".replace(".", ",")


BERT_KEYS = list(config.BERT_MODELS["en"])


@st.cache_resource(show_spinner=False)
def agirliklari_hazirla():
    from src.agirlik_indir import eksik_modeller, eksikleri_indir
    if not eksik_modeller():
        return {}
    with st.spinner("Site ilk kez açılıyor: BERT modelleri indiriliyor (1-3 dakika sürebilir)..."):
        return eksikleri_indir()


indirme_hatalari = agirliklari_hazirla()
if indirme_hatalari:
    st.warning("Şu BERT modelleri indirilemedi, şimdilik onlarsız çalışılıyor: "
               + ", ".join(config.BERT_MODELS["en"][k]["ad"] for k in indirme_hatalari)
               + ". Sayfayı birkaç dakika sonra yenileyin.")
    agirliklari_hazirla.clear()
models = available_models()
# Sıra: önce BERT modelleri, sonra klasik yöntemler
models = dict(sorted(models.items(), key=lambda kv: (kv[0] not in BERT_KEYS, kv[0])))
comparison = safe_csv(config.RESULTS_DIR / "karsilastirma.csv")
gold = safe_csv(config.RESULTS_DIR / "gold" / "gold_karsilastirma.csv")
uyum = read_json(config.RESULTS_DIR / "gold" / "gold_uyum.json") or {}
rep = read_json(config.METRIC_DIR / "veri_raporu.json") or {}

EXAMPLES = {
    "😊 Olumlu örnek": "One of the best films I have seen in years. The acting is superb, the story "
                       "is moving and the music stayed with me long after the credits.",
    "😞 Olumsuz örnek": "A complete waste of time. The plot makes no sense, the dialogue is painful "
                        "and I nearly fell asleep halfway through.",
    "🤔 Karışık örnek": "The acting was brilliant, but the story dragged on forever and the ending "
                        "was a real disappointment.",
}

# ---------------------------------------------------------------- kenar çubuğu
with st.sidebar:
    st.markdown("### 🎬 Film Yorumu Duygu Analizi")
    st.markdown("Bir film yorumunun **olumlu mu olumsuz mu** olduğunu yapay zekâ ile tahmin eder ve "
                "üç güncel BERT modelini klasik yöntemlerle karşılaştırır.")
    st.markdown("**Nasıl kullanılır?**\n"
                "1. **Yorum analizi**: bir yorum yazın ya da örneklerden birini seçin.\n"
                "2. **Toplu analiz**: yorum dosyası yükleyin.\n"
                "3. **Karşılaştırma**: hangi modelin daha iyi olduğunu görün.\n"
                "4. **Öneriler**: sonuçların pratikte ne işe yaradığını okuyun.")
    st.divider()
    if models:
        nb = sum(k in BERT_KEYS for k in models)
        st.success(f"{len(models)} model hazır ({nb} BERT, {len(models) - nb} klasik).")
    else:
        st.error("Kullanılabilir model bulunamadı.")
    st.caption("Veri: Stanford IMDb film yorumları (Maas vd., 2011). Yorumlar İngilizcedir.")

# ---------------------------------------------------------------- üst bölüm
st.markdown("""
<div class="hero">
  <h1>🎬 Film Yorumlarında Duygu Analizi</h1>
  <p>Üç güncel BERT modeli (DeBERTa-v3, ModernBERT, Ettin) ile klasik TF-IDF yöntemlerinin
  aynı veri ve aynı koşullarda karşılaştırılması</p>
</div>""", unsafe_allow_html=True)

if comparison is not None:
    best = comparison.iloc[0]
    kl = comparison[comparison["Aile"] == "Klasik"]
    c = st.columns(4)
    kpi(c[0], pct(best["Accuracy"]), f"en iyi doğruluk ({best['Model']})")
    if len(kl):
        kpi(c[1], f"+{100 * (best['Accuracy'] - kl.iloc[0]['Accuracy']):.1f} puan".replace(".", ","),
            "en iyi klasik yönteme göre kazanç")
    if gold is not None:
        g = gold.iloc[0]
        kpi(c[2], pct(g["Accuracy"]), f"elle etiketlenen 200 yorumda ({g['Model']})")
    if rep:
        kpi(c[3], f"{rep.get('temiz_satir', 0):,}".replace(",", "."), "temizlenmiş film yorumu")
    st.write("")

st.markdown("""
<div class="flow">
  <div class="st"><div class="n">1 · VERİ</div><div class="t">25.000 ham film yorumu</div>
    <div class="d">Stanford IMDb yorumları, olumlu / olumsuz etiketli</div></div>
  <div class="st"><div class="n">2 · ENFORMASYON</div><div class="t">Temizleme ve keşifsel analiz</div>
    <div class="d">Tekrarlar atıldı, HTML temizlendi, 6 grafik yorumlandı → <i>Veri ve hatalar</i></div></div>
  <div class="st"><div class="n">3 · BİLGİ</div><div class="t">6 modelin karşılaştırılması</div>
    <div class="d">3 BERT ve 3 klasik model aynı koşullarda ölçüldü → <i>Model karşılaştırması</i></div></div>
  <div class="st"><div class="n">4 · BİLGELİK</div><div class="t">Karar ve eylem önerileri</div>
    <div class="d">Hangi durumda hangi model kullanılmalı → <i>Öneriler</i></div></div>
</div>""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    ["📝 Yorum analizi", "📂 Toplu analiz", "🔍 Veri ve hatalar", "📊 Model karşılaştırması",
     "💡 Öneriler", "ℹ️ Proje hakkında"])
# Sekmeler veri → enformasyon → bilgi → bilgelik sırasını izler
tab3, tab4 = tab4, tab3

# ---------------------------------------------------------------- 1. tek yorum
with tab1:
    st.subheader("Bir yorumun duygusunu öğrenin")
    st.caption("Modeller İngilizce yorumlarla eğitildi; en iyi sonucu İngilizce yorumlarda verir.")
    if "yorum" not in st.session_state:
        st.session_state["yorum"] = ""
    ex = st.columns(len(EXAMPLES))
    for col, (name, txt) in zip(ex, EXAMPLES.items()):
        if col.button(name, width="stretch"):
            st.session_state["yorum"] = txt
    text = st.text_area("Film yorumu", key="yorum", height=140,
                        placeholder="Örnek: The acting was brilliant but the plot dragged on forever...")
    with st.expander("Kullanılacak modeller (isteğe bağlı)"):
        chosen = st.multiselect("Modeller", list(models), default=list(models),
                                format_func=lambda k: models[k], label_visibility="collapsed")
    if st.button("🔎 Analiz et", type="primary"):
        if not models:
            st.error("Kullanılabilir model yok.")
        elif len(text.split()) < 3:
            st.warning("Lütfen en az birkaç kelimelik bir yorum yazın.")
        elif not chosen:
            st.warning("En az bir model seçin.")
        else:
            if not looks_english(text):
                st.warning("Yorum İngilizce görünmüyor. Modeller İngilizce yorumlarla eğitildiği için sonuç "
                           "güvenilir olmayabilir; yorumu İngilizceye çevirip yeniden denemeniz önerilir.")
            rows = []
            with st.spinner("Modeller yorumu okuyor..."):
                for k in chosen:
                    try:
                        p = float(predict_proba(k, [text])[0])
                        rows.append({"Model": models[k],
                                     "Tür": "BERT" if k in BERT_KEYS else "Klasik",
                                     "Tahmin": "Olumlu 😊" if p >= 0.5 else "Olumsuz 😞",
                                     "Olumlu olasılığı": p})
                    except Exception as e:  # noqa: BLE001
                        st.error(f"{models[k]} çalıştırılamadı: {e}")
            if rows:
                res = pd.DataFrame(rows)
                votes = int((res["Olumlu olasılığı"] >= 0.5).sum())
                final_pos = votes > len(res) / 2
                agree = votes in (0, len(res))
                conf = res["Olumlu olasılığı"].mean() if final_pos else 1 - res["Olumlu olasılığı"].mean()
                cls = "pos" if final_pos else "neg"
                label = "Olumlu 😊" if final_pos else "Olumsuz 😞"
                agree_txt = ("Bütün modeller aynı fikirde." if agree else
                             f"Modeller ayrıştı: {len(res)} modelden {votes} tanesi olumlu dedi. "
                             "Yorum karışık duygu ya da ironi içeriyor olabilir.")
                st.markdown(f'<div class="verdict {cls}"><div class="big">Sonuç: {label}</div>'
                            f'<div class="small">Ortalama güven {pct(conf)} · {agree_txt}</div></div>',
                            unsafe_allow_html=True)
                chart = alt.Chart(res).mark_bar(cornerRadiusEnd=4).encode(
                    x=alt.X("Olumlu olasılığı:Q", scale=alt.Scale(domain=[0, 1]),
                            axis=alt.Axis(format="%", title="Olumlu olasılığı")),
                    y=alt.Y("Model:N", sort=None, title=None),
                    color=alt.condition(alt.datum["Olumlu olasılığı"] >= 0.5,
                                        alt.value("#2e7d32"), alt.value("#c62828")),
                    tooltip=["Model", "Tahmin", alt.Tooltip("Olumlu olasılığı:Q", format=".1%")])
                rule = alt.Chart(pd.DataFrame({"x": [0.5]})).mark_rule(
                    strokeDash=[4, 4], color="#555").encode(x="x:Q")
                st.altair_chart(chart + rule, width="stretch")
                st.dataframe(res.style.format({"Olumlu olasılığı": "{:.1%}"}), hide_index=True,
                             width="stretch")
                note("Olumlu olasılığı %50'nin üzerindeyse yorum <b>olumlu</b> sayılır (kesikli çizgi). "
                     "%50'ye yakın değerler modelin kararsız kaldığını gösterir; böyle yorumların bir "
                     "insan tarafından okunması önerilir.")

# ---------------------------------------------------------------- 2. toplu analiz
with tab2:
    st.subheader("Bir dosyadaki bütün yorumları analiz edin")
    st.markdown("CSV ya da Excel dosyası yükleyin. Dosyada yorumların bulunduğu bir sütun olmalı. "
                "Gerçek etiketler (olumlu/olumsuz) de varsa modelin doğruluğu ayrıca hesaplanır.")
    sample = config.DATA_DIR / "gold" / "gold_200_metinler.csv"
    if sample.exists():
        st.download_button("📥 Denemek için örnek dosya indir (200 yorum)", sample.read_bytes(),
                           "ornek_yorumlar.csv", "text/csv")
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
            text_cols = [c for c in df.columns if df[c].dtype == object or str(df[c].dtype) == "str"]
            if not text_cols:
                st.error("Dosyada metin içeren bir sütun bulunamadı.")
            else:
                c1, c2, c3 = st.columns(3)
                col = c1.selectbox("Yorumlar hangi sütunda?", text_cols)
                label_col = c2.selectbox("Gerçek etiket sütunu (varsa)", ["(yok)"] + list(df.columns))
                key = c3.selectbox("Model", list(models), format_func=lambda k: models[k]) if models else None
                limit = st.number_input("En fazla kaç satır analiz edilsin?", 1, len(df), min(len(df), 500))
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
                        m = st.columns(3)
                        kpi(m[0], pct((probs >= 0.5).mean()), "olumlu yorum")
                        kpi(m[1], pct((probs < 0.5).mean()), "olumsuz yorum")
                        kpi(m[2], pct(((probs > .4) & (probs < .6)).mean()), "kararsız (%40-60 arası)")
                        if label_col != "(yok)":
                            from src.data import normalize_label
                            try:
                                y = part[label_col].map(normalize_label)
                                acc = ((probs >= 0.5).astype(int) == y).mean()
                                st.info(f"Gerçek etiketlere göre doğruluk: **{pct(acc)}**")
                            except ValueError as e:
                                st.warning(f"Etiket sütunu okunamadı: {e}")
                        st.dataframe(part[[col, "tahmin", "olumlu_olasiligi"]], hide_index=True,
                                     width="stretch")
                        st.download_button("Sonuçları indir (CSV)", part.to_csv(index=False).encode("utf-8"),
                                           "duygu_tahminleri.csv", "text/csv")

# ---------------------------------------------------------------- 3. karşılaştırma
with tab3:
    st.subheader("Hangi model daha başarılı, hangisi daha verimli?")
    if comparison is None:
        st.info("Karşılaştırma sonuçları bulunamadı.")
    else:
        t = comparison.copy()
        best = t.iloc[0]
        kl = t[t["Aile"] == "Klasik"]
        n_test = f"{rep.get('bolmeler', {}).get('test', 3736):,}".replace(",", ".")
        st.success(f"En başarılı model **{best['Model']}**: test kümesindeki {n_test} "
                   f"yorumun **{pct(best['Accuracy'])}**'ini doğru sınıflandırdı.")
        if len(kl):
            kb = kl.iloc[0]
            st.markdown(f"En iyi klasik yöntem **{kb['Model']}** ile kıyaslandığında hata oranı "
                        f"{pct(1 - kb['Accuracy'])}'dan {pct(1 - best['Accuracy'])}'e düştü; yani her 1000 yorumda "
                        f"yaklaşık **{1000 * (best['Accuracy'] - kb['Accuracy']):.0f}** yorum daha doğru bilindi.")
        simple = pd.DataFrame({
            "Model": t["Model"], "Tür": t["Aile"],
            "Doğruluk (Accuracy)": t["Accuracy"], "Macro F1": t["Macro F1"], "ROC AUC": t["ROC AUC"],
            "Eğitim süresi (dk)": t["Eğitim süresi (sn)"] / 60,
            "1000 yorum tahmin süresi (sn)": t["1000 yorum çıkarım (sn)"],
            "Parametre sayısı (milyon)": t["Parametre / özellik sayısı"] / 1e6,
        })
        st.markdown("##### Performans ve verimlilik özeti")
        st.dataframe(simple.style.format({
            "Doğruluk (Accuracy)": "{:.2%}", "Macro F1": "{:.4f}", "ROC AUC": "{:.4f}",
            "Eğitim süresi (dk)": "{:.1f}", "1000 yorum tahmin süresi (sn)": "{:.2f}",
            "Parametre sayısı (milyon)": "{:.1f}"}).background_gradient(
            subset=["Doğruluk (Accuracy)"], cmap="Greens"), hide_index=True, width="stretch")
        note("<b>Doğruluk (accuracy)</b>: doğru bilinen yorumların oranı. <b>Macro F1</b>: olumlu ve olumsuz "
             "sınıflardaki başarının ortalaması. <b>ROC AUC</b>: modelin olumluyu olumsuzdan ayırma gücü "
             "(1 = kusursuz). BERT modelleri 2 adet Tesla T4 GPU ile, klasik modeller işlemciyle eğitildi. "
             "DeBERTa-v3 yarım duyarlıkta sayısal taşma yaptığı için tam duyarlıkla (fp32) eğitildi; "
             "eğitim süresi bu farkı içerir.")
        st.markdown("##### Sınıf bazında kesinlik (precision) ve duyarlılık (recall)")
        pc = pd.DataFrame({
            "Model": t["Model"],
            "Olumsuz: kesinlik": t["Precision (Olumsuz)"], "Olumsuz: duyarlılık": t["Recall (Olumsuz)"],
            "Olumlu: kesinlik": t["Precision (Olumlu)"], "Olumlu: duyarlılık": t["Recall (Olumlu)"],
            "Macro F1 %95 güven aralığı": t["Macro F1 %95 GA"]})
        st.dataframe(pc.style.format({c: "{:.2%}" for c in pc.columns[1:5]}), hide_index=True, width="stretch")
        st.caption("Kesinlik: modelin 'olumlu' dediklerinin ne kadarı gerçekten olumlu. Duyarlılık: gerçek "
                   "olumluların ne kadarını yakaladığı. İki sınıfta da değerler birbirine yakın; modeller bir "
                   "sınıfı kayırmıyor.")
        with st.expander("Doğrulama düzeni ve hiperparametre ayarı"):
            hp = []
            for k in ["tfidf_lr", "tfidf_svm", "tfidf_nb"]:
                m = read_json(config.METRIC_DIR / f"{k}.json")
                if m:
                    prm = ", ".join(f"{a.split('__')[-1]} = {b}" for a, b in m["en_iyi_parametreler"].items())
                    hp.append(f"- **{m['model']}**: 5 katlı çapraz doğrulamada en iyi ayar {prm} "
                              f"(çapraz doğrulama macro F1 = {m['cv_macro_f1']:.3f})".replace("0.", "0,"))
            st.markdown(
                "- Veri, sınıf oranı korunarak **%70 eğitim, %15 doğrulama, %15 test** olarak bölündü "
                "(random_state = 42). Test kümesine yalnızca en sonda bir kez bakıldı.\n"
                "- Sınıflar dengeli (%50 olumlu, %50 olumsuz) olduğu için sınıf ağırlığı ya da yeniden "
                "örnekleme gerekmedi.\n"
                "- Klasik modellerin ayarları **GridSearchCV** ile seçildi (ölçüt: macro F1):\n"
                + "\n".join("  " + h for h in hp) + "\n"
                "- BERT modellerinde öğrenme oranı 2e-5, 2 tur (epoch) kullanıldı; her turdan sonra doğrulama "
                "kümesinde ölçüldü ve en iyi tur seçildi. Ayarlar üç model için aynı tutuldu ki karşılaştırma adil olsun.\n"
                "- Sonuçların rastlantı olup olmadığı McNemar testi ve %95 güven aralığıyla (bootstrap) sınandı.")
        with st.expander("Bütün ölçütler (sınıf bazında precision / recall, %95 güven aralığı, donanım)"):
            st.dataframe(t, hide_index=True, width="stretch")
        st.write("")
        c1, c2 = st.columns(2)
        with c1:
            fig("k_1_basarim.png")
            fig("k_3_roc.png")
        with c2:
            fig("k_2_karisiklik.png")
            fig("k_4_hiz_basarim.png")

        mc = safe_csv(config.RESULTS_DIR / "mcnemar.csv")
        if mc is not None:
            st.markdown("##### Farklar gerçek mi, şans mı? (McNemar testi)")
            bert_pairs = mc[mc["Model A"].isin(t[t["Aile"] != "Klasik"]["Model"])
                            & mc["Model B"].isin(t[t["Aile"] != "Klasik"]["Model"])]
            for _, r in bert_pairs.iterrows():
                sig = r["Anlamlı (p<0.05)"] == "Evet"
                st.markdown(f"- **{r['Model A']}** ile **{r['Model B']}**: p = {r['p değeri']:.3f} → ".replace("0.", "0,")
                            + ("fark **istatistiksel olarak anlamlı**." if sig else
                               "fark anlamlı **değil**, iki model pratikte eşit."))
            with st.expander("Bütün model çiftleri"):
                st.dataframe(mc, hide_index=True, width="stretch")
            st.caption("p değeri 0,05'ten küçükse iki modelin başarı farkı rastlantıyla açıklanamaz.")

    if gold is not None:
        st.divider()
        st.subheader("Elle etiketlenmiş 200 yorumda başarı (altın standart)")
        st.markdown("Eğitimde hiç kullanılmayan 200 kısa yorum, proje sahibi tarafından **tek tek okunup** "
                    "olumlu ya da olumsuz olarak etiketlendi. Modeller bu insan etiketlerine göre ölçüldü.")
        if uyum:
            c = st.columns(3)
            kpi(c[0], uyum.get("yorum_sayisi", 200), "elle etiketlenen yorum")
            kpi(c[1], pct(uyum.get("imdb_ile_ayni_oran", 0)), "IMDb etiketiyle aynı")
            kpi(c[2], f"{uyum.get('cohen_kappa', 0):.2f}".replace(".", ","), "Cohen kappa (etiket uyumu)")
            st.caption("Kappa 0,81 ve üzeri 'neredeyse mükemmel uyum' sayılır (Landis ve Koch, 1977). "
                       "Ayrışan yorumların çoğu alaycı ya da karışık duygulu yorumlardır.")
        gs = gold[[c for c in ["Model", "Aile", "Accuracy", "Macro F1", "ROC AUC", "Hata sayısı"] if c in gold]]
        gs = gs.rename(columns={"Aile": "Tür", "Accuracy": "Doğruluk (Accuracy)",
                                "Hata sayısı": "Hata sayısı (200'de)"})
        c1, c2 = st.columns([1, 1])
        with c1:
            st.dataframe(gs.style.format({"Doğruluk (Accuracy)": "{:.1%}", "Macro F1": "{:.4f}",
                                          "ROC AUC": "{:.4f}"}), hide_index=True, width="stretch")
        with c2:
            fig("g_1_gold_basarim.png")

# ---------------------------------------------------------------- 4. veri & hata
with tab4:
    st.subheader("Veri kümesi")
    if rep:
        c = st.columns(4)
        kpi(c[0], f"{rep['ham_satir']:,}".replace(",", "."), "ham yorum")
        kpi(c[1], f"{rep['yinelenen']:,}".replace(",", "."), "atılan tekrar yorum")
        kpi(c[2], f"{rep['temiz_satir']:,}".replace(",", "."), "temizlenmiş yorum")
        b = rep["bolmeler"]
        kpi(c[3], f"{b['egitim']:,} / {b['dogrulama']:,} / {b['test']:,}".replace(",", "."),
            "eğitim / doğrulama / test")
        st.write("")
    with st.expander("Veri kaynağı, kullanım izni ve ön işleme adımları", expanded=True):
        st.markdown(f"""
**Kaynak ve izin.** Stanford Üniversitesi'nin yayımladığı *Large Movie Review Dataset* (Maas vd., 2011),
ai.stanford.edu/~amaas/data/sentiment adresinden herkese açık olarak indirilebilir ve araştırma amaçlı
kullanım için yayımlanmıştır; kullananların Maas vd. (2011) çalışmasına atıf yapması istenir.
Her yorumun kullanıcı puanı (1-10) vardır: 7 ve üstü **olumlu**, 4 ve altı **olumsuz** etiketlenmiştir
(5-6 puanlı kararsız yorumlar veri setine alınmamıştır).

| Adım | Ne yapıldı | Neden |
|---|---|---|
| Eksik değer | Eksik metin {rep.get('eksik_metin', 0)}, eksik etiket {rep.get('eksik_etiket', 0)} bulundu | Silinecek ya da doldurulacak satır yok |
| Tekrar eden yorum | {rep.get('yinelenen', 0)} yorum atıldı | Aynı yorum hem eğitimde hem testte olursa başarı olduğundan yüksek görünür |
| Metin temizleme | HTML etiketleri (`<br />`), bağlantılar ve fazla boşluk silindi | Duygu taşımayan biçim kalıntıları modeli yanıltmasın |
| Büyük/küçük harf, noktalama | Korundu | BERT modelleri "GREAT!!!" gibi vurguları kendi sözlükleriyle okur |
| Aykırı (çok uzun) yorumlar | Yorumların %{100 * 0.0739:.1f}'i çok uzun; atılmadı | Gerçek kullanıcı yorumlarıdır; BERT ilk {config.MAX_LEN} alt kelimeyi okur |
""".replace("%7.4", "%7,4"))

    EDA = [
        ("eda_1_sinif_dagilimi.png", "Olumlu ve olumsuz yorum sayısı neredeyse eşit (%50,1 olumlu). "
         "Bu yüzden doğruluk (accuracy) yanıltıcı değildir ve sınıf dengeleme gerekmez."),
        ("eda_2_uzunluk_dagilimi.png", "Yorumların çoğu 100-300 kelime arasında; sağa çarpık bir dağılım var, "
         "az sayıda çok uzun yorum bulunuyor. Ortanca uzunluk iki sınıfta da 173 kelime."),
        ("eda_3_uzunluk_kutu.png", "Olumlu ve olumsuz yorumların uzunlukları birbirine çok yakın. Yani yorumun "
         "uzunluğu tek başına duyguyu ele vermez; model kelimelerin anlamına bakmak zorundadır."),
        ("eda_4_ayirt_edici_kelimeler.png", "Olumlu yorumlarda 'superb, wonderful, excellent', olumsuzlarda "
         "'waste, worst, awful' öne çıkıyor. Klasik TF-IDF modelleri tam olarak bu kelimelere dayanır; "
         "'not bad' gibi kalıpları ise kaçırabilir."),
        ("eda_5_token_kapsami.png", "Yorumların %86,4'ü BERT'in okuyabildiği 512 alt kelime sınırının içinde "
         "kalıyor; geri kalanların yalnızca başı okunuyor."),
        ("eda_6_puan_dagilimi.png", "En çok 1 ve 10 puanlı uç yorumlar var. 4 ve 7 puanlı ılımlı yorumlar "
         "daha az ve en zor sınıflandırılanlar bunlar."),
    ]
    st.markdown("##### Keşifsel veri analizi: grafikler ve ne anlattıkları")
    for i in range(0, len(EDA), 2):
        cols = st.columns(2)
        for col, (f, yorum) in zip(cols, EDA[i:i + 2]):
            with col:
                fig(f)
                note(yorum)
                st.write("")

    st.subheader("Modeller nerede yanılıyor?")
    fig("k_5_uzunluk_hata.png")
    err_dir = config.RESULTS_DIR / "hata_analizi"
    opts = {"tum_modellerin_yanildigi.csv": "Bütün modellerin yanıldığı yorumlar",
            "bert_dogru_klasik_yanlis.csv": "BERT'in doğru, klasik yöntemlerin yanlış bildiği yorumlar"}
    for f, title in opts.items():
        ex = safe_csv(err_dir / f)
        if ex is not None:
            with st.expander(f"{title} ({len(ex)} örnek)"):
                st.dataframe(ex, hide_index=True, width="stretch")
    st.markdown("##### Bir modelin yanlış bildiği yorumları inceleyin")
    err_models = {k: v for k, v in {**{k: s["ad"] for k, s in config.BERT_MODELS["en"].items()},
                                    "tfidf_lr": "TF-IDF + Lojistik Regresyon", "tfidf_svm": "TF-IDF + Doğrusal SVM",
                                    "tfidf_nb": "TF-IDF + Naive Bayes"}.items()
                  if (err_dir / f"{k}_hatalar.csv").exists()}
    if err_models:
        ek = st.selectbox("Model", list(err_models), format_func=lambda k: err_models[k])
        ed = safe_csv(err_dir / f"{ek}_hatalar.csv")
        if ed is not None:
            st.caption(f"{err_models[ek]} test kümesinde {len(ed)} yorumu yanlış bildi. "
                       "'guven' sütunu modelin yanlış kararından ne kadar emin olduğunu gösterir.")
            st.dataframe(ed, hide_index=True, width="stretch", height=260)
    note("<b>Hata incelemesinden çıkan sonuç:</b> 3.736 test yorumundan yalnızca 46'sında altı modelin hepsi "
         "yanıldı. Bunlar çoğunlukla karışık duygulu yorumlar ('Loved the movie... but her stiff acting makes it "
         "very hard to watch'), filmi değil başka bir şeyi (yönetmenin eski filmlerini, oyuncuyu) öven ya da "
         "eleştiren yorumlar ve olayı uzun uzun anlatıp kendi görüşünü sona bırakan yorumlardır. Bu yorumlar "
         "insanlar için de zordur.")
    st.write("")
    diff = safe_csv(config.RESULTS_DIR / "gold" / "gold_imdb_farkli.csv")
    if diff is not None:
        with st.expander(f"İnsan etiketi ile IMDb etiketinin ayrıştığı yorumlar ({len(diff)} örnek)"):
            st.dataframe(diff, hide_index=True, width="stretch")

# ---------------------------------------------------------------- 5. öneriler
with tab5:
    st.subheader("Bu sonuçlar ne işe yarar?")
    if comparison is not None:
        t = comparison
        best = t.iloc[0]
        bert = t[t["Aile"] != "Klasik"]
        kl = t[t["Aile"] == "Klasik"]
        fastest = t.sort_values("1000 yorum çıkarım (sn)").iloc[0]
        cheap_bert = bert.sort_values("Parametre / özellik sayısı").iloc[0] if len(bert) else best
        st.markdown(f"""
**1. Yüksek doğruluk gereken işlerde {best['Model']} kullanılmalı.**
Bir yapım şirketi ya da dağıtıcı, vizyondaki ilk haftada gelen binlerce yorumu bu modelle otomatik
sınıflandırarak izleyici tepkisini günler yerine dakikalar içinde ölçebilir.

**2. Daha az kaynakla benzer başarı için {cheap_bert['Model']} yeterlidir.**
{cheap_bert['Parametre / özellik sayısı'] / 1e6:.0f} milyon parametreyle {pct(cheap_bert['Accuracy'])} doğruluğa
ulaşır; istatistik testine göre en iyi modelle farkı küçüktür.

**3. Hız ve maliyet öncelikliyse {fastest['Model']} bir ön filtre olarak kullanılabilir.**
GPU gerektirmez ve 1000 yorumu yaklaşık {fastest['1000 yorum çıkarım (sn)']:.2f} saniyede işler
(doğruluğu {pct(fastest['Accuracy'])}). Yalnızca kararsız kaldığı yorumlar BERT modeline gönderilebilir.

**4. Modellerin ayrıştığı ya da olasılığın %40-60 arasında kaldığı yorumlar insan tarafından okunmalı.**
Hata analizi, bütün modellerin yanıldığı yorumların çoğunlukla ironi, karışık duygu
("oyunculuk harika ama senaryo berbat") ya da çok uzun yorumlar olduğunu gösteriyor.
""")
    st.subheader("Sınırlılıklar")
    st.markdown(
        "- Model yalnızca **olumlu / olumsuz** ayrımı yapar; nötr yorumlar için eğitilmedi.\n"
        "- Eğitim verisi İngilizce film yorumlarıdır; başka dillerde ya da ürün/otel yorumlarında başarı düşebilir.\n"
        "- İroni ve alay içeren yorumlarda hata oranı yüksektir.\n"
        f"- {config.MAX_LEN} alt kelimeden (token) uzun yorumların yalnızca başı okunur.")

# ---------------------------------------------------------------- 6. proje hakkında
with tab6:
    st.subheader("Proje hakkında")
    st.markdown("""
**Problem.** Film yapımcıları, dağıtıcılar ve platformlar her gün binlerce izleyici yorumu alır; bunları
tek tek okumak günler sürer. Hangi yapay zekâ modelinin bu yorumları en doğru ve en ekonomik biçimde
olumlu/olumsuz diye ayırdığı ise açık değildir: yeni BERT modelleri sürekli çıkıyor, ama aynı koşullarda
karşılaştırmaları az.

**Hedef kullanıcı ve karar noktası.** Yorumları izleyen pazarlama/içerik ekibi ve duygu analizi sistemi
kuracak veri analisti. Karar: *"Hangi modeli kullanmalıyım; BERT'in getirdiği ek doğruluk, ek donanım
ve süre maliyetine değer mi?"*

**Katkı türü: bilimsel katkı.** Aynı problem için birden çok yöntem aynı veri, aynı bölme ve aynı ayarlarla
karşılaştırıldı. Pang, Lee ve Vaithyanathan (2002) film yorumlarında Naive Bayes, maksimum entropi ve
SVM'yi karşılaştırmıştı. **Aynı olan:** film yorumu, olumlu/olumsuz sınıflandırma, klasik yöntemler.
**Farklı olan:** (1) 2023-2025 yılında çıkmış üç BERT modeli eklendi, (2) yalnızca doğruluk değil
verimlilik (süre, model büyüklüğü) de ölçüldü, (3) çok daha büyük veri (24.902 yorum) kullanıldı,
(4) sonuçlar elle etiketlenmiş 200 yorumla ve istatistik testiyle (McNemar) doğrulandı.

**Gösterge.** Test kümesinde doğruluk ve macro F1 farkı (en iyi BERT, en iyi klasik yöntemden
**+5,1 puan** daha doğru), 1000 yorumu tahmin süresi ve eğitim süresi.

**Amaç.** Duygu analizinde güncel BERT tabanlı modelleri **performans** (doğruluk, F1) ve **verimlilik**
(eğitim süresi, tahmin hızı, model büyüklüğü) açısından aynı veri ve aynı koşullarda karşılaştırmak.

**Veri.** Stanford IMDb film yorumları (Maas vd., 2011). 25.000 yorumluk eğitim bölümü temizlendi
(HTML etiketleri, bağlantılar ve tekrar eden yorumlar çıkarıldı) ve sınıf oranı korunarak
%70 eğitim, %15 doğrulama, %15 test olarak bölündü (sabit rastgelelik tohumu: 42).
Ayrıca eğitimde hiç kullanılmayan 200 yorum elle etiketlenerek altın standart küme oluşturuldu.

**Yöntem.** Bütün BERT modelleri aynı ayarlarla ince ayar (fine-tuning) yapıldı: 2 tur (epoch),
öğrenme oranı 2e-5, etkin yığın boyutu 16, en fazla 512 alt kelime. En iyi tur doğrulama kümesine göre
seçildi; test kümesine yalnızca en sonda bir kez bakıldı. Klasik modeller (TF-IDF + Lojistik Regresyon,
Naive Bayes, Doğrusal SVM) 5 katlı çapraz doğrulama ile ayarlandı.
""")
    st.markdown("##### Karşılaştırılan BERT modelleri")
    st.markdown("\n".join(f"- **{spec['ad']}** ({spec['kaynak']}): {spec.get('aciklama', '')}"
                          for spec in config.BERT_MODELS["en"].values()))
    st.markdown("""
##### Kaynakça
- He, P., Gao, J. ve Chen, W. (2023). DeBERTaV3: Improving DeBERTa using ELECTRA-style pre-training with gradient-disentangled embedding sharing. *ICLR 2023*.
- Landis, J. R. ve Koch, G. G. (1977). The measurement of observer agreement for categorical data. *Biometrics, 33*(1), 159-174.
- Maas, A. L. vd. (2011). Learning word vectors for sentiment analysis. *ACL 2011*, 142-150.
- Pang, B., Lee, L. ve Vaithyanathan, S. (2002). Thumbs up? Sentiment classification using machine learning techniques. *EMNLP 2002*, 79-86.
- Warner, B. vd. (2024). Smarter, better, faster, longer: A modern bidirectional encoder for fast, memory efficient, and long context finetuning and inference. *arXiv:2412.13663*.
- Weller, O. vd. (2025). Seq vs seq: An open suite of paired encoders and decoders. *arXiv:2507.11412*.
""")
    st.caption("Kaynak kod: github.com/novarenttr/film-yorumu-duygu-bert")
