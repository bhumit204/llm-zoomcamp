import requests
from minsearch import Index
from gitsource import GithubRepositoryDataReader

from typing import Any, Dict, Iterable, List


def sliding_window(
    seq: Iterable[Any],
    size: int,
    step: int,
) -> List[Dict[str, Any]]:
    """Create overlapping chunks from a sequence using a sliding window approach.

    Args:
        seq: The input sequence (string or list) to be chunked.
        size: The size of each chunk/window.
        step: The step size between consecutive windows.

    Returns:
        A list of dictionaries, each containing:
            - 'start': The starting position of the chunk in the original sequence
            - 'content': The chunk content

    Raises:
        ValueError: If size or step are not positive integers.

    Example:
        >>> sliding_window("hello world", size=5, step=3)
        [{'start': 0, 'content': 'hello'}, {'start': 3, 'content': 'lo wo'}]
    """
    if size <= 0 or step <= 0:
        raise ValueError("size and step must be positive")

    n = len(seq)
    result = []
    for i in range(0, n, step):
        batch = seq[i : i + size]
        result.append({"start": i, "content": batch})
        if i + size > n:
            break

    return result

def chunk_documents(
    documents: Iterable[Dict[str, str]],
    size: int = 2000,
    step: int = 1000,
    content_field_name: str = "content",
) -> List[Dict[str, str]]:
    """Split a collection of documents into smaller chunks using sliding windows.

    Takes documents and breaks their content into overlapping chunks while preserving
    all other document metadata (filename, etc.) in each chunk.

    Args:
        documents: An iterable of document dictionaries. Each document must have a content field.
        size: The maximum size of each chunk. Defaults to 2000.
        step: The step size between chunks. Defaults to 1000.
        content_field_name: The name of the field containing document content.
            Defaults to 'content'.

    Returns:
        A list of chunk dictionaries. Each chunk contains:
            - All original document fields except the content field
            - 'start': Starting position of the chunk in original content
            - 'content': The chunk content

    Example:
        >>> documents = [{'content': 'long text...', 'filename': 'doc.txt'}]
        >>> chunks = chunk_documents(documents, size=100, step=50)
        >>> # Or with custom content field:
        >>> documents = [{'text': 'long text...', 'filename': 'doc.txt'}]
        >>> chunks = chunk_documents(documents, content_field_name='text')
    """
    results = []

    for doc in documents:
        doc_copy = doc.copy()
        doc_content = doc_copy.pop(content_field_name)
        chunks = sliding_window(doc_content, size=size, step=step)
        for chunk in chunks:
            chunk.update(doc_copy)
        results.extend(chunks)

    return results

def load_faq_data():
    reader = GithubRepositoryDataReader(
    repo_owner="DataTalksClub",
    repo_name="llm-zoomcamp",
    commit_id="8c1834d",
    allowed_extensions={"md"},
    # filename_filter=lambda x: x.endswith('02-vector-search/lessons/07-sqlitesearch-vector.md'))
    filename_filter=lambda path: "/lessons/" in path)

    files = reader.read()
    
    documents = []

    for file in files:
        doc = file.parse()
        documents.append(doc)
    # print(len(documents))
    chunks = chunk_documents(documents, size=2000, step=1000)
    # print(len(chunks))
    return chunks
    # return documents


def build_index(documents):
    index = Index(
        text_fields=['content'],
        keyword_fields=['filename']
    )
    index.fit(documents)
    return index

# print(len(load_faq_data()))