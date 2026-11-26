
import json
import faiss

from sentence_transformers import SentenceTransformer


EMBEDDING_MODEL = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)

TOP_K = 4


embedding_model = SentenceTransformer(EMBEDDING_MODEL)

index = faiss.read_index("rag_index.faiss")

with open("chunks.json", "r", encoding="utf-8") as file:
    chunks = json.load(file)


def retrieve_ids(question, top_k=TOP_K):
    query_vector = embedding_model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    k = min(top_k, index.ntotal)

    scores, positions = index.search(query_vector, k)

    return [
        chunks[position]["chunk_uid"]
        for position in positions[0]
        if position != -1
    ]


def precision_at_k(retrieved_ids, relevant_ids, k):
    top_k = retrieved_ids[:k]

    if not top_k:
        return 0.0

    relevant_count = sum(
        item in relevant_ids for item in top_k
    )

    return relevant_count / len(top_k)


def recall_at_k(retrieved_ids, relevant_ids, k):
    if not relevant_ids:
        return 0.0

    top_k = retrieved_ids[:k]

    relevant_count = sum(
        item in relevant_ids for item in top_k
    )

    return relevant_count / len(relevant_ids)


def reciprocal_rank(retrieved_ids, relevant_ids):
    for rank, item in enumerate(retrieved_ids, start=1):
        if item in relevant_ids:
            return 1.0 / rank

    return 0.0


def main():
    with open("evaluation.json", "r", encoding="utf-8") as file:
        dataset = json.load(file)

    precision_scores = []
    recall_scores = []
    reciprocal_scores = []

    for example in dataset:
        question = example["question"]
        relevant_ids = example["relevant_chunks"]

        retrieved_ids = retrieve_ids(question)

        precision_scores.append(
            precision_at_k(
                retrieved_ids,
                relevant_ids,
                TOP_K
            )
        )

        recall_scores.append(
            recall_at_k(
                retrieved_ids,
                relevant_ids,
                TOP_K
            )
        )

        reciprocal_scores.append(
            reciprocal_rank(
                retrieved_ids,
                relevant_ids
            )
        )

    count = len(dataset)

    if count == 0:
        print("Evaluation dataset is empty.")
        return

    print("\n===== EVALUATION RESULTS =====")

    print(
        "Precision@4:",
        round(sum(precision_scores) / count, 4)
    )

    print(
        "Recall@4:",
        round(sum(recall_scores) / count, 4)
    )

    print(
        "MRR:",
        round(sum(reciprocal_scores) / count, 4)
    )


if __name__ == "__main__":
    main()
