import pandas as pd

from src.preprocessing import clean_dataset


def test_duplicate_and_missing_records_are_cleaned():
    frame = pd.DataFrame([
        {"id": "faq_1", "category": "Fees", "question": "  What is the fee? ", "answer": "It is 100 credits.", "source": "Demo", "source_url": ""},
        {"id": "faq_1", "category": "Fees", "question": "What is the fee?", "answer": "It is 100 credits.", "source": "Demo", "source_url": ""},
        {"id": "", "category": "", "question": "", "answer": "", "source": "", "source_url": ""},
    ])
    cleaned, summary = clean_dataset(frame)
    assert len(cleaned) == 1
    assert summary["duplicate_records_removed"] == 1
    assert summary["cleaned_count"] == 1
