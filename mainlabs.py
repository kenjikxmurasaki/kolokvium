import os
import re
import shutil
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq

load_dotenv()

PDF_PATH = "kodeks-akademichnoi-dobrochesnosti-ta-korporatyvnoi-etyky.docx.pdf"
CHROMA_PERSIST_DIR = "./chroma_db_storage"
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def load_documents():
    loader = PyPDFLoader(PDF_PATH)
    documents = loader.load()

    for doc in documents:
        text = doc.page_content.replace("\u00a0", " ")
        text = re.sub(r"\s+", " ", text)
        doc.page_content = text.strip()

    return documents


def split_documents(documents, chunk_size=800, chunk_overlap=150):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = splitter.split_documents(documents)

    unique_chunks = []
    seen = set()

    for chunk in chunks:
        normalized = re.sub(r"\s+", " ", chunk.page_content).strip().lower()
        if normalized and normalized not in seen:
            seen.add(normalized)
            unique_chunks.append(chunk)

    return unique_chunks


def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )


def create_vector_store(chunks):
    embeddings = get_embeddings()

    if os.path.exists(CHROMA_PERSIST_DIR):
        shutil.rmtree(CHROMA_PERSIST_DIR)

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_PERSIST_DIR,
        collection_metadata={"hnsw:space": "cosine"}
    )

    return vector_store


def search_documents(vector_store, question, top_k=4):
    results = vector_store.similarity_search_with_score(
        question, k=top_k * 2
    )

    selected = []
    seen = set()

    for document, distance in results:
        normalized = document.page_content.strip().lower()

        if normalized in seen:
            continue

        seen.add(normalized)
        similarity = 1 - distance

        selected.append({
            "text": document.page_content,
            "page": document.metadata.get("page", 0) + 1,
            "similarity": similarity
        })

        if len(selected) >= top_k:
            break

    return selected


def generate_answer(question, context):
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("Не знайдено GROQ_API_KEY у файлі .env")

    llm = ChatGroq(
        groq_api_key=api_key,
        model_name="openai/gpt-oss-120b",
        temperature=0
    )

    prompt = f"""
Ти — корпоративний RAG-асистент університету.

Відповідай виключно на основі наданого контексту.
Не вигадуй фактів і не використовуй зовнішні знання.
Якщо інформації недостатньо, напиши точно:
"У наданому нормативному документі інформація з цього питання відсутня."

Відповідай українською мовою.
Обов'язково вказуй сторінки джерел у форматі [Сторінка X].

Контекст:
{context}

Запитання:
{question}
"""

    response = llm.invoke(prompt)
    return response.content


def ask_question(vector_store, question):
    sources = search_documents(vector_store, question)

    context = "\n\n".join(
        f"[Сторінка {item['page']}]\n{item['text']}"
        for item in sources
    )

    answer = generate_answer(question, context)

    return answer, sources

if __name__ == "__main__":
    print("Завантаження документа...")

    documents = load_documents()
    print(f"Завантажено сторінок: {len(documents)}")

    chunks = split_documents(documents)
    print(f"Створено фрагментів: {len(chunks)}")

    vector_store = create_vector_store(chunks)
    print("Векторну базу створено!")

    while True:
        question = input("\nВведіть запитання (або exit для виходу): ")

        if question.lower() == "exit":
            break

        answer, sources = ask_question(vector_store, question)

        print("\nВІДПОВІДЬ:")
        print(answer)

        print("\nДЖЕРЕЛА:")
        for source in sources:
            print(f"Сторінка {source['page']} | Схожість: {source['similarity']:.3f}")