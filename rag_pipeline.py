from sentence_transformers import SentenceTransformer
import faiss
import numpy as np 
import requests
import os
from dotenv import load_dotenv

load_dotenv()

HF_API_KEY = os.getenv("HF_API_KEY")
HF_MODEL_ID = os.getenv("HF_MODEL_ID", "openai/gpt-oss-120b:groq")

model = SentenceTransformer('all-MiniLM-L6-v2')

index = None
stored_chunks = []

def create_vector_store(chunks):
    global index, stored_chunks

    if not chunks:
        raise ValueError("No text found to index. Please upload a valid PDF.")

    embeddings = model.encode(chunks)
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings))

    stored_chunks = chunks

def retrieve(query, k=3):
    global index, stored_chunks

    if index is None or not stored_chunks:
        raise ValueError("Vector store is not ready. Please upload a resume first.")

    query_embedding  = model.encode([query])
    distances, indices = index.search(np.array(query_embedding),k)

    results = [stored_chunks[i] for i in indices[0] if i != -1]
    return "\n".join(results)

def generate_answer(context, question):
    if not HF_API_KEY:
        raise ValueError("HF_API_KEY is missing. Add it to your .env file.")

    instructions = "Answer professionally using the provided resume context."
    user_input = f"Resume context:\n{context}\n\nQuestion: {question}"

    response = requests.post(
        # HuggingFace Router Responses API (OpenAI-compatible).
        "https://router.huggingface.co/v1/responses",
        headers={"Authorization": f"Bearer {HF_API_KEY}"},
        json={
            "model": HF_MODEL_ID,
            "instructions": instructions,
            "input": user_input,
        },
        timeout=120,
    )

    try:
        data = response.json()
    except ValueError:
        raise RuntimeError(
            f"HuggingFace returned non-JSON response (status {response.status_code}). "
            f"Body head: {response.text[:200]}"
        )

    if response.status_code != 200:
        # Responses API returns a JSON error object.
        err = data.get("error") if isinstance(data, dict) else None
        raise RuntimeError(str(err or data))

   
    output = data.get("output", []) if isinstance(data, dict) else []
    texts = []
    for item in output:
        if item.get("type") == "message":
            for part in item.get("content", []):
                if part.get("type") == "output_text" and part.get("text"):
                    texts.append(part["text"])
    if texts:
        return "\n".join(texts)

    return str(data)