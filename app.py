import streamlit as st
import arxiv
import fitz  # PyMuPDF
import nltk
import networkx as nx
import matplotlib.pyplot as plt
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords

# --- KONFIGURASI HALAMAN ---
st.set_page_config(page_title="ArXiv Keyword Extractor", layout="wide")

# --- FUNGSI CACHING (Agar tidak download berulang-ulang) ---
@st.cache_resource
def download_nltk_data():
    """Mengunduh resource NLTK sekali saja."""
    try:
        nltk.data.find('tokenizers/punkt')
        nltk.data.find('tokenizers/punkt_tab')
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('punkt')
        nltk.download('punkt_tab')
        nltk.download('stopwords')

@st.cache_resource
def get_paper_data(arxiv_id):
    """Mengambil metadata dan teks PDF dari ArXiv."""
    try:
        # Cari paper
        client = arxiv.Client()
        search = arxiv.Search(id_list=[arxiv_id])
        results = list(client.results(search))
        
        if not results:
            return None, None, "Paper tidak ditemukan."
            
        paper = results[0]
        
        # Download PDF ke memory
        pdf_path = paper.download_pdf()
        doc = fitz.open(pdf_path)
        text = ""
        for page in doc:
            text += page.get_text()
            
        return paper, text, None
    except Exception as e:
        return None, None, str(e)

def process_text(text, custom_stopwords_list):
    """Membersihkan teks dan melakukan tokenisasi."""
    sentences = sent_tokenize(text)
    lowercase_sentences = [s.lower() for s in sentences]

    stop_words = set(stopwords.words('english'))
    stop_words.update(custom_stopwords_list)

    processed_tokens = []
    for sentence in lowercase_sentences:
        word_tokens = word_tokenize(sentence)
        for w in word_tokens:
            if w.isalpha() and w not in stop_words and len(w) > 2:
                processed_tokens.append(w)
                
    return processed_tokens

def build_graph(tokens, window_size):
    """Membangun graph ko-okurensi."""
    G = nx.Graph()
    G.add_nodes_from(set(tokens))
    
    for i, word1 in enumerate(tokens):
        for j in range(i + 1, min(i + 1 + window_size, len(tokens))):
            word2 = tokens[j]
            if word1 != word2:
                if G.has_edge(word1, word2):
                    G[word1][word2]['weight'] += 1
                else:
                    G.add_edge(word1, word2, weight=1)
    return G

# --- TAMPILAN UTAMA (UI) ---
def main():
    # Download NLTK di awal
    download_nltk_data()

    st.title("📚 ArXiv GraphRAG Keyword Extractor")
    st.markdown("Aplikasi ini mengekstrak kata kunci penting dari paper ArXiv menggunakan metode **TextRank (Graph-based)**.")

    # Sidebar untuk Input
    with st.sidebar:
        st.header("Pengaturan")
        arxiv_id = st.text_input("Masukkan ArXiv ID", value="2404.16130")
        
        st.subheader("Parameter Graph")
        window_size = st.slider("Window Size", 2, 10, 3)
        top_n = st.slider("Jumlah Keyword", 5, 20, 10)
        
        st.subheader("Stopwords Tambahan")
        default_custom = "et, al, doi, figure, table, fig, url, cid, proceedings"
        custom_sw_input = st.text_area("Tambah kata yang diabaikan (pisahkan koma)", value=default_custom)
        
        process_btn = st.button("🔍 Analisis Paper")

    # Logika Utama saat tombol ditekan
    if process_btn:
        with st.spinner('Sedang mengunduh dan memproses paper...'):
            # 1. Ambil Data
            paper, text, error = get_paper_data(arxiv_id)
            
            if error:
                st.error(f"Terjadi kesalahan: {error}")
                return

            # Tampilkan Info Paper
            st.success(f"Berhasil memuat: **{paper.title}**")
            with st.expander("Lihat Abstrak"):
                st.write(paper.summary)

            # 2. Proses Teks
            custom_stopwords = [x.strip() for x in custom_sw_input.split(',')]
            tokens = process_text(text, custom_stopwords)
            
            st.info(f"Total token bersih yang dianalisis: {len(tokens)} kata.")

            # 3. Bangun Graph & Hitung PageRank
            G = build_graph(tokens, window_size)
            pagerank_scores = nx.pagerank(G)
            sorted_keywords = sorted(pagerank_scores.items(), key=lambda item: item[1], reverse=True)

            # 4. Tampilkan Hasil (Dua Kolom)
            col1, col2 = st.columns([1, 2])

            with col1:
                st.subheader(f"Top {top_n} Keywords")
                # Tampilkan sebagai tabel
                top_data = [{"Rank": i+1, "Keyword": k, "Score": f"{v:.4f}"} for i, (k, v) in enumerate(sorted_keywords[:top_n])]
                st.table(top_data)

            with col2:
                st.subheader("Visualisasi Network")
                # Gambar Graph
                fig, ax = plt.subplots(figsize=(10, 8))
                
                # Ambil subgraph untuk visualisasi agar tidak berat
                top_nodes = [k for k, v in sorted_keywords[:50]]
                subgraph = G.subgraph(top_nodes)
                
                pos = nx.spring_layout(subgraph, k=0.6, seed=42)
                nx.draw_networkx_nodes(subgraph, pos, node_size=[v * 10000 for k, v in pagerank_scores.items() if k in top_nodes], node_color='skyblue', ax=ax)
                nx.draw_networkx_edges(subgraph, pos, alpha=0.2, ax=ax)
                nx.draw_networkx_labels(subgraph, pos, font_size=8, ax=ax)
                
                ax.axis('off')
                st.pyplot(fig)

if __name__ == "__main__":
    main()