from pathlib import Path
import re
import numpy as np
from sentence_transformers import SentenceTransformer


# 1. Read the policy files
def load_documents(policy_folder="policies"):
    documents = []

    for file_path in Path(policy_folder).glob("*.md"):
        documents.append({
            "doc_id": file_path.stem,
            "content": file_path.read_text(encoding="utf-8")
        })

    return documents


# 2. Cut each policy into its numbered sections
def chunk_documents(documents):
    chunks = []

    for doc in documents:
        content = doc["content"]
        matches = list(re.finditer(r"(?m)^##\s+(\d+)\.\s+(.+)$", content))

        for i, match in enumerate(matches):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(content)

            chunks.append({
                "doc_id": doc["doc_id"],
                "section": match.group(1),
                "section_title": match.group(2).strip(),
                "text": content[match.start():end].strip()
            })

    return chunks


# 3. Find the sections closest in meaning to the question
def search_policies(question, chunks, model, embeddings, top_k=5):
    question_embedding = model.encode(question, normalize_embeddings=True)
    scores = np.dot(embeddings, question_embedding)
    top_indices = np.argsort(scores)[::-1][:top_k]

    return [{**chunks[i], "score": float(scores[i])} for i in top_indices]


# 4. Show the policy's own words as the answer
def build_evidence_answer(chunk):
    text = chunk["text"].replace("**", "")

    # Remove the heading line(s), keep everything else as written
    lines = [line for line in text.splitlines() if not line.startswith("#")]
    body = "\n".join(lines).strip()

    return (
        f"{body}\n\n"
        f"Source: {chunk['doc_id']}, section {chunk['section']} "
        f"({chunk['section_title']})"
    )


if __name__ == "__main__":
    chunks = chunk_documents(load_documents())

    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(
        [chunk["text"] for chunk in chunks],
        normalize_embeddings=True
    )

    while True:
        question = input("\nType a question (or just press Enter to stop): ").strip()
        if not question:
            break

        results = search_policies(question, chunks, model, embeddings)

        print("\nQuestion:", question)
        print("\nSections found:")
        for result in results:
            print(f"- {result['doc_id']} | {result['section_title']} "
                  f"| score {result['score']:.4f}")

        # Introductory sections rarely hold the answer, so skip them
        useful = [
            r for r in results
            if not any(word in r["section_title"].lower()
                       for word in ("purpose", "scope"))
        ]

        print("\nAnswer:")
        if useful:
            print(build_evidence_answer(useful[0]))
        else:
            print("I could not find this in the company policies.")