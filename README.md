# Transformer Assignment Solution

This submission answers both parts of the assignment in a simple student-style format.

## Part 1

### 1. How the encoder processes the question

Input question:

`"What are the symptoms of diabetes?"`

The encoder first splits the sentence into tokens such as:

`[What, are, the, symptoms, of, diabetes]`

Each token is converted into an embedding vector. Positional encoding is then added so the model knows the order of the words in the sentence.

After that, the encoder applies self-attention. In this step, every word compares itself with the other words to understand which words are more related. For example, the word `symptoms` will pay strong attention to `diabetes` because they are closely connected in meaning.

### 2. Result of attention scores in the encoder stage

The attention scores are values that show how much focus each word gives to the other words.

For this question, higher scores would likely appear between:

- `symptoms` and `diabetes`
- `what` and `symptoms`
- `the` and `symptoms`

After applying softmax, these scores become attention weights. The weights help produce new contextual representations for each token.

### 3. Role and significance of self-attention

Self-attention helps the model understand relationships between words even if they are not next to each other. It allows each word to gather useful information from the full sentence.

Its significance is that it:

- captures context better than looking at words one by one
- helps the model understand the main meaning of the question
- improves the quality of the final answer

### 4. How encoder-decoder attention extracts the answer

The encoder reads the passage:

`"Diabetes is a chronic condition characterized by high blood sugar levels. Common symptoms include increased thirst, frequent urination, extreme fatigue, and blurred vision."`

During decoding, encoder-decoder attention helps the decoder look back at the encoder output of the passage and focus on the most relevant words.

Because the question asks about symptoms of diabetes, the decoder will attend more strongly to:

- `increased thirst`
- `frequent urination`
- `extreme fatigue`
- `blurred vision`

This allows the model to generate an answer using the important symptom words instead of unrelated parts of the sentence.

### 5. Final generated answer from the decoder probabilities

At each step, the token with the highest probability is selected:

1. `Increased` with probability `0.75`
2. `thirst` with probability `0.8`
3. `urination` with probability `0.6`
4. `fatigue` with probability `0.7`

So the final generated answer is:

`Increased thirst urination fatigue`

If written in a more natural language form, it means the symptoms include increased thirst, urination, and fatigue.

## Part 2

The Python code in `self_attention_demo.py` computes self-attention scores for a simple sentence using NumPy.

It shows:

- token embeddings
- query, key, and value matrices
- raw attention scores
- softmax attention weights
- final contextual output

## Files

- `README.md`: written explanation for Part 1
- `self_attention_demo.py`: Python solution for Part 2
- `requirements.txt`: package used by the code
