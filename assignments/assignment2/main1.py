from rag_helper import RAGBase
from ingest import load_faq_data, build_index

documents = load_faq_data()

from embedder import Embedder

embed = Embedder('D:\\llm-zoomcamp-onnx\\models\\Xenova\\all-MiniLM-L6-v2')


# q1 = "How does approximate nearest neighbor search work?"
# q1 = "What metric do we use to evaluate a search engine?"
q1 = "How do I store vectors in PostgreSQL?"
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

from minsearch import VectorSearch

vindex = VectorSearch(keyword_fields=['course'])
vindex.fit(X, documents)

vector_results = vindex.search(v1, num_results=5, filter_dict={})
print(vindex.search(v1, num_results=5, filter_dict={}))



from minsearch import Index

keyword_index = Index(
    text_fields=["content","filename"],
    keyword_fields=[]
)

keyword_index.fit(documents)
query = "How do I store vectors in PostgreSQL?"

keyword_results = keyword_index.search(
    query=query,
    num_results=5
)

for i, r in enumerate(keyword_results, 1):
    print(f"\n\n\n{i}")
    # print(r["content"])
    print(r["filename"])


def rrf(result_lists, k=60, num_results=5):
    scores = {}
    docs = {}

    for results in result_lists:
        for rank, doc in enumerate(results):
            key = (doc["filename"], doc["start"])
            scores[key] = scores.get(key, 0) + 1 / (k + rank)
            docs[key] = doc

    ranked = sorted(scores, key=scores.get, reverse=True)
    return [docs[key] for key in ranked[:num_results]]

results = rrf([vector_results, keyword_results])
print(results)