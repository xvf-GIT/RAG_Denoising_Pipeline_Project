

##pip install -r requirements.txt

# =========================
# IMPORTS (libraries used)
# =========================

from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# ChatGroq → connects to LLM (LLaMA / Mixtral)
# PyPDFLoader → reads PDF file
# TextSplitter → breaks document into chunks
# HuggingFaceEmbeddings → converts text into vectors
# Chroma → vector database for search


# =========================
# CONFIGURATION (LLM setup)
# =========================

GROQ_API_KEY = "your_api_key_here"

llm = ChatGroq(
    api_key=GROQ_API_KEY,
    model="llama-3.1-8b-instant",
    temperature=0  # 0 = more accurate, less creative
)

# This is your AI brain (LLM)


# =========================
# STEP 1: LOAD AND CONVERT PDF
# =========================

def build_vector_db(pdf_path: str):

    # Load PDF file
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    # Split big document into small chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,      # each chunk size
        chunk_overlap=100    # overlap helps context continuity
    )

    chunks = splitter.split_documents(documents)

    # Convert text → vectors (numbers AI understands)
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Store vectors in database (for search later)
    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )

    return vector_db


# =========================
# AGENT 1: RETRIEVAL AGENT
# =========================

class RetrievalAgent:
    """
    Finds relevant chunks from PDF using similarity search
    """

    def __init__(self, vector_db):
        self.vector_db = vector_db

    def retrieve(self, query):
        # Get top 3 most similar chunks
        return self.vector_db.similarity_search(query, k=3)


# =========================
# AGENT 2: VERIFICATION AGENT
# =========================

class VerificationAgent:
    """
    Checks if retrieval worked properly
    """

    def verify(self, docs):
        # If we got documents → PASS
        return len(docs) > 0


# =========================
# AGENT 3: CONTRADICTION AGENT
# =========================

class ContradictionAgent:
    """
    Detects conflicting information (simplified version)
    """

    def check(self, docs):
        # For now always False (no conflict logic implemented)
        return False


# =========================
# AGENT 4: CONFIDENCE AGENT
# =========================

class ConfidenceAgent:
    """
    Calculates confidence score of answer
    """

    def calculate(self, verified, contradiction):

        score = 0.6  # base confidence

        if verified:
            score += 0.3   # good retrieval increases confidence

        if contradiction:
            score -= 0.2   # conflict reduces confidence

        return round(min(score, 1.0), 2)


# =========================
# AGENT 5: GENERATION AGENT
# =========================

class GenerationAgent:
    """
    Uses LLM to generate final answer using only context
    """

    def generate(self, query, context):

        # If no context found → stop
        if not context.strip():
            return "No relevant information found in PDF."

        # Prompt engineering (VERY IMPORTANT)
        prompt = f"""
You are a helpful assistant.
Use ONLY the context below to answer.

CONTEXT:
{context}

QUESTION:
{query}

ANSWER clearly and simply:
"""

        # Call LLM
        return llm.invoke(prompt).content


# =========================
# PIPELINE CONTROLLER (MAIN SYSTEM)
# =========================

class RAGSystem:
    """
    This is the full pipeline that connects all agents
    """

    def __init__(self, vector_db):
        self.retrieval = RetrievalAgent(vector_db)
        self.verification = VerificationAgent()
        self.contradiction = ContradictionAgent()
        self.confidence = ConfidenceAgent()
        self.generator = GenerationAgent()

    def run(self, query):

        # STEP 1: Retrieve relevant chunks
        docs = self.retrieval.retrieve(query)

        # STEP 2: Verify retrieval
        verified = self.verification.verify(docs)

        # STEP 3: Check contradictions
        contradiction = self.contradiction.check(docs)

        # STEP 4: Build context
        context = "\n".join([d.page_content for d in docs])

        # STEP 5: Generate answer
        answer = self.generator.generate(query, context)

        # STEP 6: Confidence score
        confidence = self.confidence.calculate(verified, contradiction)

        # STEP 7: Risk level
        risk = "LOW" if verified else "HIGH"

        return {
            "query": query,
            "answer": answer,
            "confidence": confidence,
            "verified": verified,
            "contradiction": contradiction,
            "risk": risk,
            "chunks": [d.page_content for d in docs],
        }


# =========================
# RUN EXAMPLE (TERMINAL APP)
# =========================

if __name__ == "__main__":

    # STEP A: Load PDF and create vector database
    pdf_path = "sample.pdf"
    vector_db = build_vector_db(pdf_path)

    # STEP B: Initialize full RAG system
    rag = RAGSystem(vector_db)

    print("\n🚀 RAG System Ready! Ask questions below:\n")

    # STEP C: Chat loop
    while True:

        query = input("Ask question (type 'exit'): ")

        if query.lower() == "exit":
            break

        # Run full pipeline
        result = rag.run(query)

        # Print results
        print("\n====================")
        print("💡 ANSWER:\n", result["answer"])
        print("\n📊 Confidence:", result["confidence"])
        print("✅ Verified:", result["verified"])
        print("⚠ Risk:", result["risk"])
        print("====================\n")