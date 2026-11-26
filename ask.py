
import json
import torch
import faiss

from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM


EMBEDDING_MODEL = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)

GENERATION_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

TOP_K = 4

device = torch.device("cpu")


print("Loading embedding model...")
embedding_model = SentenceTransformer(EMBEDDING_MODEL)

print("Loading FAISS index...")
index = faiss.read_index("rag_index.faiss")

with open("chunks.json", "r", encoding="utf-8") as file:
    chunks = json.load(file)


print("Loading language model...")
tokenizer = AutoTokenizer.from_pretrained(GENERATION_MODEL)

model = AutoModelForCausalLM.from_pretrained(
    GENERATION_MODEL,
    torch_dtype=torch.float32
)

model.to(device)
model.eval()


def retrieve(question, top_k=TOP_K):
    query_vector = embedding_model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    k = min(top_k, index.ntotal)

    scores, positions = index.search(query_vector, k)

    results = []

    for score, position in zip(scores[0], positions[0]):
        if position == -1:
            continue

        item = dict(chunks[position])
        item["score"] = float(score)

        results.append(item)

    return results


def generate_answer(question, retrieved):
    if not retrieved:
        return "No relevant information was found."

    context_parts = []

    for number, item in enumerate(retrieved, start=1):
        context_parts.append(
            f"[{number}] Source: {item['source']}, "
            f"Page: {item['page']}\n"
            f"{item['text']}"
        )

    context = "\n\n".join(context_parts)

    messages = [
        {
            "role": "system",
            "content": (
                "Answer using only the supplied context. "
                "Do not invent facts. "
                "If the context does not contain the answer, "
                "say there is not enough information. "
                "Refer to the source numbers when possible."
            )
        },
        {
            "role": "user",
            "content": (
                f"Context:\n{context}\n\n"
                f"Question: {question}"
            )
        }
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=180,
            do_sample=False
        )

    new_tokens = output[0][
        inputs["input_ids"].shape[1]:
    ]

    answer = tokenizer.decode(
        new_tokens,
        skip_special_tokens=True
    )

    return answer.strip()


def main():
    print("\n===== Intelligent PDF Assistant =====")

    while True:
        question = input("\nAsk a question (or type exit): ")

        if question.lower().strip() == "exit":
            print("Goodbye!")
            break

        if not question.strip():
            continue

        print("\nSearching documents...")

        retrieved = retrieve(question)

        answer = generate_answer(
            question,
            retrieved
        )

        print("\n===== ANSWER =====")
        print(answer)

        print("\n===== SOURCES =====")

        for item in retrieved:
            print(
                f"- {item['source']} | "
                f"Page {item['page']} | "
                f"Score: {item['score']:.4f}"
            )

            print(item["text"][:300])
            print("-" * 40)


if __name__ == "__main__":
    main()
