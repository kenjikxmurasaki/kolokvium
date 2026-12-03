"""
Колоквіум, Дослідження 4 (лаб. 7): стрес-злам RAG.
 Варіант А: ChromaDB без collection_metadata (L2 замість cosine) + формула 1.0 - distance.
 Варіант Б: конфігурації спліттера B (800/150), C (800/400), D (2000/200), RR і Top-1 Cosine Similarity.
Запуск (у папці з нормативним PDF):  python study4_rag_stress.py   (або --pdf файл.pdf)
Скрипт самостійний: від rag_engine.py не залежить, але повторює його очищення, ембеддинги та спліттер.
"""
import difflib
import re
import shutil
import tempfile

IN_Q = "Які основні правила академічної доброчесності визначені для педагогічної та наукової діяльності?"
OUT_Q = "Який розмір стипендії Президента України виплачується у цьому місяці?"
CONFIGS = {"B": (800, 150), "C": (800, 400), "D": (2000, 200)}


# ---------- Чисті функції (перевіряються окремо) ----------
def redundancy_ratio(chunk_lengths, clean_len):
    """RR = (sum(len(chunk_i)) - len(Text_clean)) / len(Text_clean) * 100%"""
    return (sum(chunk_lengths) - clean_len) / clean_len * 100


def cos_from_l2_sq(d):
    """Для нормалізованих векторів ||q-d||^2 = 2 - 2cos  =>  cos = 1 - d/2."""
    return 1 - d / 2


def overlap_ratio(a, b):
    m = difflib.SequenceMatcher(None, a, b).find_longest_match(0, len(a), 0, len(b))
    return m.size / max(1, min(len(a), len(b)))


def near_duplicate_pairs(texts, thr=0.3):
    n = 0
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            if overlap_ratio(texts[i], texts[j]) >= thr:
                n += 1
    return n


# ---------- Робота з ChromaDB ----------
def split_raw(docs, size, overlap):
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    sp = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap,
                                        separators=["\n\n", "\n", ". ", " ", ""])
    return sp.split_documents(docs)


def dedup(chunks):
    seen, out = set(), []
    for c in chunks:
        k = re.sub(r"\s+", " ", c.page_content).strip().lower()
        if k and k not in seen:
            seen.add(k)
            out.append(c)
    return out


def build_store(chunks, embeddings, metric):
    from langchain_community.vectorstores import Chroma
    tmp = tempfile.mkdtemp(prefix="chroma_exp_")      # окрема директорія: стара колекція не підвантажується
    meta = {"hnsw:space": "cosine"} if metric == "cosine" else None
    store = Chroma.from_documents(documents=chunks, embedding=embeddings,
                                  persist_directory=tmp, collection_metadata=meta)
    return store, tmp


MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def find_pdf(cli_path=None):
    """PDF береться з аргументу --pdf, інакше шукається в поточній папці (пріоритет: 'kodeks' у назві)."""
    import glob
    import os
    if cli_path:
        return cli_path
    pdfs = sorted(glob.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"У папці {os.getcwd()} немає PDF. Покладіть нормативний PDF поруч зі скриптом "
                                "або запустіть: python study4_rag_stress.py --pdf шлях.pdf")
    kodeks = [p for p in pdfs if "kodeks" in p.lower() or "кодекс" in p.lower()]
    return (kodeks or pdfs)[0]


def load_documents(pdf_path):
    """Те саме очищення, що й у rag_engine.py: PyPDFLoader + прибирання nbsp та зайвих пробілів."""
    from langchain_community.document_loaders import PyPDFLoader
    docs = PyPDFLoader(pdf_path).load()
    for d in docs:
        t = d.page_content.replace("\u00a0", " ")
        d.page_content = re.sub(r"\s+", " ", t).strip()
    return docs


def get_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(model_name=MODEL_NAME, model_kwargs={"device": "cpu"},
                                 encode_kwargs={"normalize_embeddings": True})


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", default=None, help="шлях до нормативного PDF (за замовчуванням шукається в папці)")
    args, _ = ap.parse_known_args()
    pdf_path = find_pdf(args.pdf)

    print(f"=== Файл: {pdf_path} | embeddings: {MODEL_NAME} ===")
    docs = load_documents(pdf_path)
    clean_len = sum(len(d.page_content) for d in docs)
    print(f"Сторінок: {len(docs)}, len(Text_clean) = {clean_len}")
    emb = get_embeddings()

    print("\n##### Варіант Б: конфігурації спліттера (метрика cosine) #####")
    print(f"{'cfg':>3} {'size/ov':>9} | {'чанків':>6} {'RR,%':>7} | {'після dedup':>11} | "
          f"{'Top-1 cos':>9} | {'пар з overlap у top-8':>21}")
    for name, (size, ov) in CONFIGS.items():
        raw = split_raw(docs, size, ov)
        rr = redundancy_ratio([len(c.page_content) for c in raw], clean_len)
        uniq = dedup(raw)
        store, tmp = build_store(raw, emb, "cosine")          # без dedup, щоб побачити дублікати
        res = store.similarity_search_with_score(IN_Q, k=8)
        top1 = 1 - res[0][1]
        pairs = near_duplicate_pairs([d.page_content for d, _ in res])
        print(f"{name:>3} {f'{size}/{ov}':>9} | {len(raw):>6} {rr:>7.1f} | {len(uniq):>11} | "
              f"{top1:>9.3f} | {pairs:>21}   (стор. {res[0][0].metadata.get('page', 0) + 1})")
        shutil.rmtree(tmp, ignore_errors=True)

    print("\n##### Варіант А: L2 замість cosine (конфігурація B, 800/150) #####")
    chunks = dedup(split_raw(docs, *CONFIGS["B"]))
    for metric in ("cosine", "l2"):
        store, tmp = build_store(chunks, emb, metric)
        print(f"\n[metric = {metric}]")
        for label, q in (("In-Domain", IN_Q), ("Out-of-Domain", OUT_Q)):
            res = store.similarity_search_with_score(q, k=4)
            d = res[0][1]
            sim_formula = 1.0 - d
            extra = f" | cos за формулою 1 - d/2 = {cos_from_l2_sq(d):.3f}" if metric == "l2" else ""
            print(f"  {label:<14} top-1 distance={d:.4f} | 1.0 - distance = {sim_formula:.4f}{extra}")
            for doc, dist in res:
                print(f"      стор. {doc.metadata.get('page', 0) + 1:>2} | distance={dist:.4f} | 1-d={1 - dist:.4f}")
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
