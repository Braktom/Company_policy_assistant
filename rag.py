from pathlib import Path
import re
import numpy as np
from sentence_transformers import SentenceTransformer

def load_documents(policy_folder="policies"):
    documents = []
    folder = Path(policy_folder)

    for file_path in folder.glob("*.md"):
        content = file_path.read_text(encoding="utf-8")

        documents.append({
            "doc_id": file_path.stem,
            "content": content
        })

    return documents

def chunk_documents(documents):
    chunks = []

    for doc in documents:
        content = doc["content"]

        heading_pattern = r"(?m)^##\s+(\d+)\.\s+(.+)$"
        matches = list(re.finditer(heading_pattern, content))

        for i, match in enumerate(matches):
            start = match.start()

            if i + 1 < len(matches):
                end = matches[i + 1].start()
            else:
                end = len(content)

            section_text = content[start:end].strip()

            chunks.append({
                "doc_id": doc["doc_id"],
                "section": match.group(1),
                "section_title": match.group(2).strip(),
                "text": section_text
            })

    return chunks

def create_embeddings(chunks):
    model = SentenceTransformer("all-MiniLM-L6-v2")
    texts = [chunk["text"] for chunk in chunks]
    embeddings = model.encode(
        texts,
        normalize_embeddings=True
    )

    return model, embeddings

def search_policies(question, chunks, model, embeddings, top_k=3):
    question_embedding = model.encode(
        question,
        normalize_embeddings=True
    )

    # Calculate similarity scores
    scores = np.dot(embeddings, question_embedding)

    # Get the indices of the top matching chunks
    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []

    for index in top_indices:
        results.append({
            "doc_id": chunks[index]["doc_id"],
            "section": chunks[index]["section"],
            "section_title": chunks[index]["section_title"],
            "text": chunks[index]["text"],
            "score": float(scores[index])
        })

    return results


def prepare_context(results):
    """
    Prepare retrieved policy sections for the language model.
    """

    context = []

    for result in results:
        context.append(
            f"""
Document: {result['doc_id']}
Section: {result['section']}
Section Title: {result['section_title']}

Policy Content:
{result['text']}
"""
        )

    return "\n".join(context)


def build_prompt(question, context):
    prompt = f"""
You are Kestrel Nova Ltd's employee policy assistant.

Answer the employee's question using ONLY the policy
information provided below.

STRICT RULES:
1. Do not use outside knowledge.
2. Do not invent company policies or information.
3. If the policies do not contain enough information,
   refuse to answer.
4. Every factual claim must be supported by the
   supplied policy text.
5. Use the exact policy document ID and section number.
6. Never invent quotations.
7. If the answer is unsupported, say:
   "I could not find sufficient information in the
   available company policies to answer this question."

EMPLOYEE QUESTION:
{question}

RETRIEVED POLICY INFORMATION:
{context}

Provide a concise answer supported by the policy.
"""

    return prompt

if __name__ == "__main__":
    docs = load_documents()
    chunks = chunk_documents(docs)

    model, embeddings = create_embeddings(chunks)

    question = "How many days of annual leave am I entitled to?"

    results = search_policies(
        question,
        chunks,
        model,
        embeddings
    )

    print("\nEmployee Question:", question)
    print("\nTop Matching Policy Sections:\n")

    for result in results:
        print("Document:", result["doc_id"])
        print("Section:", result["section_title"])
        print("Similarity Score:", round(result["score"], 4))
        print("-" * 50)
