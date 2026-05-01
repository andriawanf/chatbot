import json
import os
import uuid
from io import BytesIO
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import pandas as pd
import streamlit as st
from langchain.agents import create_agent
from langchain_community.vectorstores import FAISS
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass


ROOT = Path(__file__).resolve().parent
CSV_FILENAME = "_Jumlah Pelayanan Pencatatan Sipil Kabupaten Ciamis yang Sudah Dilakukan, 2025.csv"
INDEX_DIR = ROOT / "data_index"
META_PATH = INDEX_DIR / "meta.json"
EMBED_MODEL = "gemini-embedding-2"
UPLOADS_DIR = ROOT / "uploads"
CIAMIS_LAT = -7.3250
CIAMIS_LON = 108.3486


def google_api_key() -> str | None:
    return (
        (os.getenv("GOOGLE_API_KEY") or "").strip()
        or (os.getenv("GEMINI") or "").strip()
        or (os.getenv("GEMINI_API_KEY") or "").strip()
    ) or None


def groq_api_key() -> str | None:
    v = (os.getenv("GROQ_API_KEY") or "").strip()
    return v or None


def csv_path() -> Path:
    return ROOT / CSV_FILENAME


def csv_signature(p: Path) -> str | None:
    if not p.is_file():
        return None
    st_ = p.stat()
    return f"{st_.st_mtime_ns}:{st_.st_size}"


def faiss_matches_csv(sig: str | None) -> bool:
    # Back-compat: jika meta masih single csv_signature
    if sig is None or not (INDEX_DIR / "index.faiss").is_file():
        return False
    if not META_PATH.is_file():
        return False
    try:
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if meta.get("embedding_model") != EMBED_MODEL:
        return False
    sources = meta.get("sources")
    if isinstance(sources, list) and sources:
        return any(isinstance(s, dict) and s.get("signature") == sig for s in sources)
    return meta.get("csv_signature") == sig


def load_meta() -> dict:
    if not META_PATH.is_file():
        return {"embedding_model": EMBED_MODEL, "sources": []}
    try:
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"embedding_model": EMBED_MODEL, "sources": []}
    if not isinstance(meta, dict):
        return {"embedding_model": EMBED_MODEL, "sources": []}
    if meta.get("embedding_model") != EMBED_MODEL:
        return {"embedding_model": EMBED_MODEL, "sources": []}
    if "sources" not in meta or not isinstance(meta.get("sources"), list):
        meta = {"embedding_model": EMBED_MODEL, "sources": []}
    return meta


def save_meta(meta: dict) -> None:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def dataframe_to_texts(df: pd.DataFrame) -> list[str]:
    texts = df.apply(
        lambda row: " | ".join(str(v) for v in row.values.tolist()),
        axis=1,
    ).tolist()
    return [t for t in texts if isinstance(t, str) and t.strip()]


def index_exists() -> bool:
    return (INDEX_DIR / "index.faiss").is_file()


def load_vectorstore(embeddings: GoogleGenerativeAIEmbeddings) -> FAISS:
    return FAISS.load_local(str(INDEX_DIR), embeddings, allow_dangerous_deserialization=True)


def save_vectorstore(vs: FAISS) -> None:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    vs.save_local(str(INDEX_DIR))


def safe_embed_documents(
    embeddings: GoogleGenerativeAIEmbeddings, texts: list[str]
) -> list[list[float]]:
    if not texts:
        return []
    vectors = embeddings.embed_documents(texts)
    if len(vectors) == len(texts):
        return vectors

    # Fallback per-item jika provider mengembalikan jumlah vector tidak konsisten.
    vectors = [embeddings.embed_query(t) for t in texts]
    if len(vectors) != len(texts):
        raise RuntimeError(
            f"Embedding mismatch: len(texts)={len(texts)} len(vectors)={len(vectors)}"
        )
    return vectors


def add_texts_to_index(
    embeddings: GoogleGenerativeAIEmbeddings,
    texts: list[str],
    source_name: str,
    signature: str,
) -> None:
    if not texts:
        return

    metadatas = [{"source": source_name, "signature": signature} for _ in texts]
    vectors = safe_embed_documents(embeddings, texts)
    text_embeddings = list(zip(texts, vectors))

    if index_exists():
        vs = load_vectorstore(embeddings)
        vs.add_embeddings(text_embeddings=text_embeddings, metadatas=metadatas)
    else:
        vs = FAISS.from_embeddings(
            text_embeddings=text_embeddings,
            embedding=embeddings,
            metadatas=metadatas,
        )

    save_vectorstore(vs)

    meta = load_meta()
    meta["embedding_model"] = EMBED_MODEL
    sources = meta.get("sources", [])
    if not any(isinstance(s, dict) and s.get("signature") == signature for s in sources):
        sources.append({"name": source_name, "signature": signature})
    meta["sources"] = sources
    save_meta(meta)


def build_faiss_index(embeddings: GoogleGenerativeAIEmbeddings, p: Path) -> None:
    df = pd.read_csv(p)
    texts = dataframe_to_texts(df)
    sig = csv_signature(p) or "unknown"
    add_texts_to_index(embeddings, texts, source_name=p.name, signature=sig)
    sig = csv_signature(p)
    meta = load_meta()
    # Back-compat field, keep last base signature
    meta["csv_signature"] = sig
    save_meta(meta)


def check_embedding_ready(embeddings: GoogleGenerativeAIEmbeddings) -> None:
    """Fast-fail jika API key/model embedding bermasalah."""
    embeddings.embed_query("tes koneksi embedding")


@tool
def calculate_growth(initial: float, final: float) -> str:
    """Menghitung persentase pertumbuhan dari initial ke final."""
    if initial == 0:
        return "Nilai awal nol — pertumbuhan relatif tidak terdefinisi."
    growth = ((final - initial) / abs(initial)) * 100
    return f"Pertumbuhan ≈ {growth:.2f}%."


@tool
def get_data_recommendation(topic: str) -> str:
    """Rekomendasi dataset/metrik singkat untuk topik user."""
    recommendations = {
        "kesehatan": "Korelasi durasi aktivitas fisik dengan indikator kesehatan; distribusi BMI berdasarkan kelompok umur.",
        "bisnis": "CAC vs LTV, churn bulanan, margin per SKU, runway kas.",
        "hobi": "Win-rate per mode/karakter atau frekuensi vs skor kesenangan.",
        "edukasi": "Kompletensi per mata pelajaran, distribusi nilai ujian, retensi siswa tiap tingkat.",
        "pelayanan_publik": "Volume layanan per jenis dokumen/waktu tunggu, proporsi jenis akta.",
    }
    return recommendations.get(topic.lower(), "Definisikan KPI utama dulu (volume, rasio, tren waktu); lalu kumpulkan serie historis konsisten.")


@tool
def fetch_current_weather_ciamis() -> str:
    """Perkiraan cuaca Open-Meteo untuk Kabupaten Ciamis — konteks eksternal opsional."""
    url = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={CIAMIS_LAT}&longitude={CIAMIS_LON}"
        "&current=temperature_2m,relative_humidity_2m,weather_code,rain,precipitation"
        "&timezone=Asia%2FJakarta"
    )
    try:
        with urlopen(url, timeout=6) as r:
            payload = json.loads(r.read().decode("utf-8"))
    except (URLError, TimeoutError, json.JSONDecodeError, OSError) as e:
        return f"Tidak dapat mengambil cuaca ({e})."
    cur = payload.get("current") or {}
    t = cur.get("temperature_2m")
    h = cur.get("relative_humidity_2m")
    wc = cur.get("weather_code")
    return (
        f"Ciamis kini (Open-Meteo): suhu_2m={t} °C, kelembapan={h}%, "
        f"code_cuaca(WMO)={wc}, precip={cur.get('precipitation')}, rain={cur.get('rain')}."
    )


def make_query_local_data(embeddings: GoogleGenerativeAIEmbeddings):
    @tool
    def query_local_data(query: str, k: int = 5) -> str:
        """Cari fakta dalam semua CSV yang terindeks (embedding + FAISS)."""
        if not index_exists():
            return "Basis vektor belum ada; jalankan pembangunan indeks dari sidebar."
        k = max(1, min(int(k), 20))
        db = load_vectorstore(embeddings)
        docs = db.similarity_search(query, k=k)
        if not docs:
            return "Tidak ada potongan relevan."
        out = []
        for d in docs:
            src = (d.metadata or {}).get("source")
            prefix = f"[{src}] " if src else ""
            out.append(prefix + d.page_content)
        return "\n\n".join(out)

    return query_local_data


def compose_system_instruction(tone: str, domain: str) -> str:
    analyst = (
        "Kamu adalah ahli pembantu analis data pengguna berbahasa Indonesia. "
        "Bantu interpretasi numerik, saran grafik/visual, dan struktur pemikiran analitis."
    )
    if tone == "Formal":
        tone_block = (
            "Gunakan ragam formal (Saya untuk pembicara pertama), struktur kalimat lugas, hindari slang."
        )
    else:
        tone_block = (
            "Gunakan ragam santai dan ringan (boleh 'gue/kamu/nih/deh'), tetap sopan dan faktual pada angka/data."
        )
    domains = {
        "Pelayanan sipil & publik": (
            "Fokus pemikiran ke volume layanan, proporsi jenis akta, temuan layanan penduduk, penyederhanaan indikator kebijakan."
        ),
        "Statistik deskriptif": (
            "Tegaskan mean/median/modus, sebaran, outlier minimal, serta perbandingan proporsional sebelum menyimpulkan."
        ),
        "Visualisasi & komunikasi data": (
            "Rekomendasikan jenis grafik (batang/garis/pie sparingly), aksis, serta narasi satu kalimat untuk stakeholder."
        ),
    }
    dom_block = domains.get(domain, domains["Pelayanan sipil & publik"])
    rules = (
        "Tanpa kalimat pembuka ceremonial. Tanpa blok kesimpulan/validasi/ringkasan laporan di akhir pesan "
        "(jangan menyatakan bahwa Anda menyelesaikan tugas atau memvalidasi)."
        " Langsung isi utama jawaban sesuai pertanyaan."
    )
    return "\n".join([analyst, tone_block, dom_block, rules])


def build_chat_model(
    provider: str,
    temperature: float,
    gem_model: str,
    groq_model: str,
):
    if provider == "Groq":
        key = groq_api_key()
        if not key:
            raise ValueError("GROQ_API_KEY tidak ada di environment.")
        return ChatGroq(model=groq_model, temperature=temperature, api_key=key)
    key = google_api_key()
    if not key:
        raise ValueError("GOOGLE_API_KEY / GEMINI tidak ada untuk Gemini.")
    return ChatGoogleGenerativeAI(
        model=gem_model, temperature=temperature, google_api_key=key
    )


def last_assistant_content(response: dict) -> str:
    msg = response["messages"][-1]
    content = getattr(msg, "content", None)
    if content is None and isinstance(msg, dict):
        content = msg.get("content", "")
    if isinstance(content, list):
        pieces = []
        for p in content:
            if isinstance(p, dict):
                pieces.append(str(p.get("text", "")))
            else:
                pieces.append(str(getattr(p, "text", p)))
        return "".join(pieces).strip()
    return (content if content is not None else "").strip()


def main() -> None:
    st.set_page_config(page_title="Analyst Data Service", page_icon="🤖", layout="centered")
    st.title("Chatbot Layanan analisis data")
    st.caption("Percakapan + tools + Retrieval untuk analisa data dari file yang diberikan.")

    gkey = google_api_key()
    with st.sidebar:
        st.subheader("Parameter")
        provider = st.radio("Provider LLM", ["Gemini", "Groq"], horizontal=True)
        gem_model = st.selectbox(
            "Model Gemini",
            ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"],
            index=0,
        )
        groq_model = st.selectbox(
            "Model Groq",
            ["llama-3.3-70b-versatile", "mixtral-8x7b-32768", "gemma2-9b-it"],
            index=0,
        )
        temperature = st.slider("Temperature", 0.0, 1.0, 0.35, 0.05)
        tone = st.selectbox("Gaya bahasa", ["Santai", "Formal"])
        domain = st.selectbox(
            "Domain pemikiran",
            [
                "Pelayanan sipil & publik",
                "Statistik deskriptif",
                "Visualisasi & komunikasi data",
            ],
        )
        st.divider()
        st.subheader("Data (CSV)")

        uploaded_files = st.file_uploader(
            "Tambah CSV",
            type=["csv"],
            accept_multiple_files=True,
        )
        add_uploaded = st.button("Masukkan data ke database")
        # rebuild_now = st.button("Bangun ulang indeks dasar (Ciamis)")
        clear_index = st.button("Hapus semua data")

        meta_preview = load_meta()
        srcs = meta_preview.get("sources", [])
        if srcs:
            st.caption(f"Terindeks: {len(srcs)} sumber")
            with st.expander("Daftar sumber", expanded=False):
                for s in srcs:
                    if isinstance(s, dict):
                        st.write(f"- {s.get('name')} ({s.get('signature')})")
        else:
            st.caption("Belum ada sumber terindeks.")

        if st.button("Mulai percakapan baru"):
            st.session_state.messages = []
            st.session_state.thread_id = str(uuid.uuid4())

    if not gkey:
        st.error(
            "Set `GOOGLE_API_KEY` atau `GEMINI` di environment (untuk embedding + opsi Gemini LLM)."
        )
        return

    p = csv_path()
    if not p.is_file():
        st.error(f"CSV tidak ditemukan: `{p}`")
        return

    if "messages" not in st.session_state:
        st.session_state.messages = []

    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBED_MODEL,
        google_api_key=gkey,
        request_options={"timeout": 20},
    )

    if clear_index:
        # hapus folder index (dan metadata)
        try:
            if INDEX_DIR.is_dir():
                for child in INDEX_DIR.glob("*"):
                    try:
                        if child.is_file():
                            child.unlink()
                        else:
                            # index directory biasanya flat, tapi handle safe
                            pass
                    except OSError:
                        pass
        except OSError:
            pass

    if add_uploaded and uploaded_files:
        status_u = st.status("Menambahkan CSV ke index…", expanded=True)
        try:
            status_u.write("Cek koneksi embedding…")
            check_embedding_ready(embeddings)

            UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
            for uf in uploaded_files:
                raw = uf.getvalue()
                # simpan file agar signature stabil & bisa dibaca ulang
                save_path = UPLOADS_DIR / uf.name
                save_path.write_bytes(raw)
                df_up = pd.read_csv(BytesIO(raw))
                texts_up = dataframe_to_texts(df_up)
                sig_up = csv_signature(save_path) or f"mem:{len(raw)}"
                status_u.write(f"Indexing: {uf.name} (rows={len(df_up)}) …")
                add_texts_to_index(
                    embeddings,
                    texts_up,
                    source_name=uf.name,
                    signature=sig_up,
                )

            status_u.update(label="CSV berhasil ditambahkan ke index.", state="complete")
        except Exception as exc:
            status_u.update(label="Gagal menambahkan CSV.", state="error")
            st.error(f"Upload/index gagal. Detail: {exc}")
            return

    sig = csv_signature(p)
    # needs_build = rebuild_now or not faiss_matches_csv(sig)
    # if needs_build:
    #     status = st.status("Membangun indeks FAISS dari CSV…", expanded=True)
    #     try:
    #         status.write("1/3 Cek koneksi embedding ke Google…")
    #         check_embedding_ready(embeddings)
    #         status.write("2/3 Memproses baris CSV menjadi dokumen…")
    #         build_faiss_index(embeddings, p)
    #         status.write("3/3 Menyimpan indeks lokal…")
    #         if rebuild_now:
    #             status.update(label="Indeks FAISS berhasil dibuat ulang.", state="complete")
    #         else:
    #             status.update(label="Indeks FAISS berhasil dibuat.", state="complete")
    #     except Exception as exc:
    #         status.update(label="Gagal membuat indeks FAISS.", state="error")
    #         st.error(
    #             "Indexing gagal. Periksa API key Google/akses model embedding dan koneksi internet. "
    #             f"Detail: {exc}"
    #         )
    #         return

    query_tool = make_query_local_data(embeddings)
    tools_list = [
        calculate_growth,
        get_data_recommendation,
        fetch_current_weather_ciamis,
        query_tool,
    ]

    if provider == "Groq" and not groq_api_key():
        st.error("Groq dipilih tetapi `GROQ_API_KEY` kosong.")
        return

    system_prompt = compose_system_instruction(tone, domain)
    cfg_key = (
        provider,
        gem_model if provider == "Gemini" else groq_model,
        float(temperature),
        tone,
        domain,
    )

    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())

    if st.session_state.get("_agent_cfg") != cfg_key:
        try:
            model = build_chat_model(
                provider, temperature, gem_model, groq_model
            )
        except ValueError as e:
            st.error(str(e))
            return

        checker = InMemorySaver()
        st.session_state.agent = create_agent(
            model=model,
            tools=tools_list,
            system_prompt=system_prompt,
            checkpointer=checker,
        )
        st.session_state._agent_cfg = cfg_key
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.messages = []

    agent = st.session_state.agent

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    prompt = st.chat_input("Pertanyaan tentang angka/analisis…")
    if not prompt:
        return

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    cfg = {"configurable": {"thread_id": st.session_state.thread_id}}
    with st.chat_message("assistant"):
        placeholder = st.empty()
        with st.spinner("AI sedang memproses jawaban…"):
            try:
                response = agent.invoke(
                    {"messages": [{"role": "user", "content": prompt}]},
                    config=cfg,
                )
                reply = last_assistant_content(response)
                if not reply:
                    reply = "(Respons kosong.)"
            except Exception as exc:
                reply = f"Error: {exc}"
        placeholder.markdown(reply)
    st.session_state.messages.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
