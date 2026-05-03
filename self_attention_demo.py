import math
import numpy as np


def softmax(matrix):
    shifted = matrix - np.max(matrix, axis=-1, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / np.sum(exp_values, axis=-1, keepdims=True)


def main():
    tokens = ["What", "are", "the", "symptoms", "of", "diabetes"]

    embeddings = np.array(
        [
            [0.10, 0.20, 0.30, 0.40],
            [0.20, 0.10, 0.00, 0.30],
            [0.05, 0.10, 0.15, 0.20],
            [0.60, 0.70, 0.80, 0.90],
            [0.10, 0.00, 0.10, 0.20],
            [0.90, 0.80, 0.70, 0.60],
        ],
        dtype=float,
    )

    # Simple weight matrices for a basic self-attention example.
    w_q = np.array(
        [
            [0.2, 0.1, 0.0, 0.1],
            [0.1, 0.3, 0.1, 0.0],
            [0.0, 0.1, 0.2, 0.1],
            [0.1, 0.0, 0.1, 0.3],
        ]
    )
    w_k = np.array(
        [
            [0.1, 0.0, 0.2, 0.1],
            [0.0, 0.2, 0.1, 0.1],
            [0.1, 0.1, 0.2, 0.0],
            [0.2, 0.1, 0.0, 0.2],
        ]
    )
    w_v = np.array(
        [
            [0.3, 0.1, 0.0, 0.2],
            [0.1, 0.2, 0.1, 0.0],
            [0.0, 0.1, 0.3, 0.1],
            [0.2, 0.0, 0.1, 0.2],
        ]
    )

    queries = embeddings @ w_q
    keys = embeddings @ w_k
    values = embeddings @ w_v

    scale = math.sqrt(keys.shape[1])
    attention_scores = (queries @ keys.T) / scale
    attention_weights = softmax(attention_scores)
    context_vectors = attention_weights @ values

    np.set_printoptions(precision=3, suppress=True)

    print("Tokens:")
    print(tokens)
    print("\nEmbeddings:")
    print(embeddings)
    print("\nQuery matrix:")
    print(queries)
    print("\nKey matrix:")
    print(keys)
    print("\nValue matrix:")
    print(values)
    print("\nSelf-attention scores:")
    print(attention_scores)
    print("\nAttention weights after softmax:")
    print(attention_weights)
    print("\nContext vectors:")
    print(context_vectors)

    focus_index = tokens.index("symptoms")
    print("\nAttention distribution for token 'symptoms':")
    for token, weight in zip(tokens, attention_weights[focus_index]):
        print(f"{token}: {weight:.3f}")


if __name__ == "__main__":
    main()
