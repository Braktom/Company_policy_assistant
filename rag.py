from pathlib import Path
import re
import numpy as np
from sentence_transformers import SentenceTransformer
import requests
import json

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
    return f"""
You are an assistant answering employee questions
about Kestrel Nova Ltd company policies.

Answer the question using the policy information below.

IMPORTANT:
- The policy information is your only source.
- If the policy provides different conditions or categories,
  list all the relevant conditions.
- Do not assume which category the employee belongs to.
- Do not omit alternative entitlements.
- Do not invent information.
- Do not refuse if the supplied information answers the question.
- Do not include unrelated policy information.
- Keep your answer short and clear.

If the information does not answer the question, respond exactly:
I could not find sufficient information in the available
company policies to answer this question.

QUESTION:
{question}

POLICY INFORMATION:
{context}

ANSWER:
"""

# 6. Extract supporting quotations from retrieved policy sections
def extract_citations(answer, results):
    stop_words = {
        "the", "is", "a", "an", "of", "to", "for", "and",
        "or", "in", "on", "are", "after", "before", "with",
        "per", "by", "be", "am", "i", "my", "you", "your",
        "employee", "employees", "entitled", "according",
        "policy", "working", "days"
    }

    answer_words = set(
        re.findall(r"\b[a-zA-Z]+\b", answer.lower())
    ) - stop_words

    answer_numbers = set(re.findall(r"\b\d+\b", answer))

    candidates = []

    for result in results:
        # Divide the original policy section into sentences
        lines = result["text"].splitlines()

        for line in lines:
            line = line.strip()

            if not line:
                continue

            # Remove common Markdown bullet prefixes
            line = re.sub(r"^[-*]\s+", "", line)

            sentences = re.split(r"(?<=[.!?])\s+", line)

            for sentence in sentences:
                sentence = sentence.strip()

                if len(sentence) < 15:
                    continue

                sentence_words = set(
                    re.findall(r"\b[a-zA-Z]+\b", sentence.lower())
                ) - stop_words

                sentence_numbers = set(
                    re.findall(r"\b\d+\b", sentence)
                )

                # If the answer contains numbers, the quotation
                # must support at least one of those numbers.
                if answer_numbers and not (
                    answer_numbers & sentence_numbers
                ):
                    continue

                overlap = answer_words & sentence_words

                if len(overlap) < 2:
                    continue

                candidates.append({
                    "doc_id": result["doc_id"],
                    "section": result["section"],
                    "quote": sentence,
                    "score": len(overlap)
                })

    # Rank the quotations by their matching words
    candidates.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    citations = []
    seen = set()

    for candidate in candidates:
        key = (
            candidate["doc_id"],
            candidate["section"],
            candidate["quote"]
        )

        if key in seen:
            continue

        seen.add(key)

        citations.append({
            "doc_id": candidate["doc_id"],
            "section": candidate["section"],
            "quote": candidate["quote"]
        })

        if len(citations) == 3:
            break

    return citations


# 7. Validate quotations against the original retrieved text

def validate_citations(citations, results):

    # An answer without citations must not pass validation
    if not citations:
        return False

    def normalize(text):
        text = re.sub(r"[*_`#>]", "", text)
        return " ".join(text.split()).lower()

    for citation in citations:
        matching_sections = [
            result for result in results
            if result["doc_id"] == citation["doc_id"]
            and result["section"] == citation["section"]
        ]

        if not matching_sections:
            return False

        original_text = matching_sections[0]["text"]

        if normalize(citation["quote"]) not in normalize(original_text):
            return False

    return True


def generate_answer(prompt):
    url = "http://localhost:11434/api/generate"

    payload = {
        "model": "qwen2.5:0.5b",
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0,
            "num_predict": 200
        }
    }

    response = requests.post(
        url,
        json=payload,
        timeout=120
    )

    response.raise_for_status()

    return response.json()["response"].strip()

if __name__ == "__main__":

    # Load policy documents
    docs = load_documents()

    print("Documents loaded:", len(docs))

    # Split documents into sections
    chunks = chunk_documents(docs)

    print("Total chunks:", len(chunks))

    # Create embeddings
    model, embeddings = create_embeddings(chunks)

    print("Embedding shape:", embeddings.shape)

    # Test policy retrieval
    question = "How many days of annual leave am I entitled to?"

    results = search_policies(
        question,
        chunks,
        model,
        embeddings,
        top_k = 5
    )

    print("\nEmployee Question:", question)
    print("\nTop Matching Policy Sections:\n")

    for result in results:
        print("Document:", result["doc_id"])
        print("Section:", result["section_title"])
        print("Similarity Score:", round(result["score"], 4))
        print("-" * 50)

    # Prepare retrieved context
    context = prepare_context(results)
    print("\nRetrieved Context:")
    print(context) 

    # Build the prompt
    prompt = build_prompt(question, context)

    # Generate an answer using Ollama
    print("\nGenerating answer using Ollama...")

    answer = generate_answer(prompt)

print("\nModel Response:")
print(answer)

# Extract supporting quotations
citations = extract_citations(answer, results)

# Validate citations
is_valid = validate_citations(citations, results)

print("\nCitations:")
print(json.dumps(citations, indent=4))

print("\nCitation Validation:")
print("Valid" if is_valid else "Invalid or missing citations")
