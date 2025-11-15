
import os
from langchain.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from langchain.llms import Ollama
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate


FILE_PATH = "speech.txt"

if not os.path.exists(FILE_PATH):
    raise FileNotFoundError(
        "\n ERROR: speech.txt not found!\n"
        "Place speech.txt in the same folder as main.py.\n"
    )

print(" Loading speech.txt...")
loader = TextLoader(FILE_PATH, encoding="utf-8")
documents = loader.load()
print(f" Loaded {len(documents)} document(s).")


print(" Splitting text into chunks...")

splitter = CharacterTextSplitter(
    separator="\n",
    chunk_size=500,
    chunk_overlap=80,
)

chunks = splitter.split_documents(documents)
print(f"✔ Created {len(chunks)} text chunks.")


print("Generating embeddings using MiniLM-L6-v2...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

CHROMA_DIR = "./chroma_db"

vector_db = Chroma.from_documents(
    chunks,
    embedding=embeddings,
    persist_directory=CHROMA_DIR
)

vector_db.persist()
print(f"✔ Vector store saved in: {CHROMA_DIR}")

print(" Loading Mistral 7B via Ollama...")

try:
    llm = Ollama(model="mistral")
except Exception as e:
    raise RuntimeError(
        "\n ERROR: Unable to load Mistral.\n"
        "Install Ollama + model:\n"
        "   ollama pull mistral\n"
    ) from e

print("✔ Mistral 7B loaded successfully.")

MODE_TEMPLATES = {
    "short": "Answer in **1–2 short sentences**, clear and direct.",
    "medium": "Answer in **4–5 sentences**, slightly detailed.",
    "long": "Provide a **detailed explanation** in 2–3 paragraphs."
}

BASE_PROMPT = """
You are AmbedkarGPT, an expert assistant.

Follow the answer length requirement:
{mode_instruction}

Use ONLY the context provided (no external facts).

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

def build_prompt(mode):
    return PromptTemplate(
        input_variables=["context", "question", "mode_instruction"],
        template=BASE_PROMPT
    ), MODE_TEMPLATES[mode]

retriever = vector_db.as_retriever(search_kwargs={"k": 3})

def build_chain(mode):
    prompt, instruction = build_prompt(mode)

    return RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt.partial(mode_instruction=instruction)}
    )

print("\n=======================================================")
print("                   AmbedkarGPT - Q&A")
print("=======================================================")
print("Modes Available: short | medium | long")
print("Type 'exit' to quit.\n")

while True:
    query = input(" Your Question: ").strip()

    if query.lower() in {"exit", "quit"}:
        print("\n Exiting AmbedkarGPT. Goodbye!")
        break

    mode = input("Answer length (short/medium/long): ").strip().lower()
    if mode not in MODE_TEMPLATES:
        print(" Invalid mode. Using 'short' by default.")
        mode = "short"

    print("\n Thinking.....\n")

    try:
        chain = build_chain(mode)
        response = chain(query)

        print("Answer:")
        print(response["result"])

        print("\n Source Chunks:")
        for i, doc in enumerate(response["source_documents"], 1):
            print(f"\n--- Chunk {i} ---")
            print(doc.page_content[:250] + "...")

        print("\n-------------------------------------------------------\n")

    except Exception as e:
        print("ERROR:", e)
        print("-------------------------------------------------------\n")
