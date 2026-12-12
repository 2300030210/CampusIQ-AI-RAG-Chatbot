from src.hybrid_search import keyword_retrieve


def test_keyword_retrieval_returns_expected_record():
    documents = [
        {"record_id": "FAQ_1", "text": "Question: attendance requirement. Answer: 75 percent.", "category": "Attendance", "question": "attendance", "answer": "75 percent", "source": "Demo", "source_url": ""},
        {"record_id": "FAQ_2", "text": "Question: library hours. Answer: 8 AM.", "category": "Library", "question": "library", "answer": "8 AM", "source": "Demo", "source_url": ""},
    ]
    results = keyword_retrieve(documents, "What is the attendance requirement?", 1)
    assert results[0]["record_id"] == "FAQ_1"
