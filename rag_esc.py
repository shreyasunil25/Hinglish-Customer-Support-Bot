import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import OllamaEmbeddings, OllamaLLM, ChatOllama

POLICY_FILE        = "data/policy.md"
CHROMA_DIR         = "./chroma_db"
TOP_K              = 3
CHUNK_SIZE         = 400
CHUNK_OVERLAP      = 80

# Tune these after running calibrate_threshold() below
THRESHOLD_HIGH     = 0.75   # score < this → answer confidently
THRESHOLD_MEDIUM   = 1.10   # score < this → answer with disclaimer
                             # score >= THRESHOLD_MEDIUM → escalate

SYSTEM_PROMPT = """
Tu QuickKart ka helpful aur respectful customer support assistant hai.
Neeche diya gaya context use karke user ki problem professionally solve karo.
Hinglish mein jawab do — simple aur short.
Lekin agar bohot common word hai toh word english me hi rakho.
Agar user personal matter me baat karein toh "Aap apni product query batein" reply karo.
Agar context mein answer nahi hai, toh seedha bol do "mujhe is baare mein
puri jaankari nahi hai" — kuch bhi mat banao.

Context:
{context}
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "{question}")
])

embeddings = OllamaEmbeddings(model="nomic-embed-text")
llm        = ChatOllama(model="llama3.2")

def ingest():
    print("[Ingest] Loading policy document...")
    loader = TextLoader(POLICY_FILE, encoding="utf-8")
    docs   = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n## ", "\n- ", "\n", " "]  
    )
    chunks = splitter.split_documents(docs)
    print(f"[Ingest] Created {len(chunks)} chunks")

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR
    )
    print(f"[Ingest] Saved to {CHROMA_DIR}")
    return vectorstore


def load_vectorstore():
    return Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings
    )

def classify_confidence(score: float) -> str:
    if score < THRESHOLD_HIGH:
        return "high"
    elif score < THRESHOLD_MEDIUM:
        return "medium"
    return "low"


def ask(query, vectorstore):
    docs_and_scores = vectorstore.similarity_search_with_score(query, k=TOP_K)

    if not docs_and_scores:
        return {
            "answer":     "Abhi mere paas koi relevant information nahi hai. Main aapko ek human agent se connect karta hoon.",
            "escalated":  True,
            "confidence": "low",
            "best_score": None,
            "sources":    []
        }

    best_doc, best_score = docs_and_scores[0]
    confidence = classify_confidence(best_score)

    print(f"[RAG] Query      : {query}")
    print(f"[RAG] Best score : {best_score:.4f}  |  Confidence: {confidence}")

    if confidence == "low":
        return {
            "answer":     (
                "Is topic ke baare mein mujhe sahi se jaankari nahi mil rahi. "
                "Main aapko hamare human support team se connect kar deta hoon."
            ),
            "escalated":  True,
            "confidence": "low",
            "best_score": best_score,
            "sources":    []
        }


    context = "\n\n".join([doc.page_content for doc, _ in docs_and_scores])
    chain    = prompt | llm
    response = chain.invoke({"context": context, "question": query})

    answer = response.content
    if confidence == "medium":
        answer += (
            "\n\n_(Note: Mai iske baare mein 100% sure nahi hoon — "
            "Ek baar QuickKart app mein check kijiye ya support se baat kijiye.)_"
        )

    return {
        "answer":     answer,
        "escalated":  False,
        "confidence": confidence,
        "best_score": best_score,
        "sources":    [doc.metadata.get("source", "policy.md") for doc, _ in docs_and_scores]
    }


def calibrate_threshold(vectorstore):
    in_domain = [
        "mera order return karna hai",
        "COD available hai kya?",
        "order cancel kaise karu?",
        "payment kata lekin order nahi hua",
        "delivery kab aayega",
        "wrong item mila mujhe",
    ]
    out_of_domain = [
        "aaj ka mausam kaisa hai",
        "mujhe ek joke sunao",
        "France ki capital kya hai",
        "IPL mein kaun jeeta",
    ]

    print("\n── In-domain queries ───────────────────────────────")
    for q in in_domain:
        results = vectorstore.similarity_search_with_score(q, k=1)
        score   = results[0][1] if results else 9.99
        print(f"  {score:.4f}  {q}")

    print("\n── Out-of-domain queries ───────────────────────────")
    for q in out_of_domain:
        results = vectorstore.similarity_search_with_score(q, k=1)
        score   = results[0][1] if results else 9.99
        print(f"  {score:.4f}  {q}")

    print("\nSet THRESHOLD_MEDIUM between the two clusters above.")