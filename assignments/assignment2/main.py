from embedder import Embedder

embed = Embedder('D:\\llm-zoomcamp-onnx\\models\\Xenova\\all-MiniLM-L6-v2')

q1 = "How does approximate nearest neighbor search work?"
# q1 = "What metric do we use to evaluate a search engine?"
# q1 = "How do I store vectors in PostgreSQL?"
# q1="How do I give the model access to tools?"

v1 = embed.encode(q1)

print(v1.shape)
print(v1[0])


from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
# openai_client = OpenAI()

from rag_helper import RAGBase
from ingest import load_faq_data, build_index

documents = load_faq_data()

docs = []
for docment in documents:
    q2 = docment['content']
    docs.append(q2)
#     print(q2)
#     break
#     # v2 = embed.encode(q2)

#     # print(v1.dot(v2))

from tqdm.auto import tqdm

batch_size = 50
vectors = []

for i in tqdm(range(0, len(docs), batch_size)):
    batch = docs[i:i + batch_size]
    batch_vectors = embed.encode_batch(batch)
    vectors.extend(batch_vectors)


scores = []

for i in range(len(vectors)):
    score = v1.dot(vectors[i])
    scores.append(score)

import numpy as np
X = np.array(vectors)

scores = X.dot(v1)

idx = np.argmax(scores)
print(f"{idx}, {scores[idx]}")

print(documents[idx])

