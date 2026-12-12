from src.grounding import (
    FALLBACK,
    is_underspecified_query,
    parse_and_verify_structured_answer,
)


def test_generic_help_and_fee_queries_are_underspecified():
    assert is_underspecified_query("Where can I get help?")
    assert is_underspecified_query("What is the fee?")
    assert not is_underspecified_query("What is the fee for hostel accommodation?")
    assert not is_underspecified_query("What is the minimum attendance requirement?")


def test_valid_evidence_is_verified():
    documents = [{"record_id": "FAQ_1", "text": "Answer: The fee is 100 credits.", "question": "fee", "answer": "The fee is 100 credits.", "category": "Fees"}]
    content = '{"answer":"The fee is 100 credits.","source_ids":["FAQ_1"],"evidence":["The fee is 100 credits."]}'
    verified = parse_and_verify_structured_answer(content, documents)
    assert verified["supported"] is True


def test_unverified_evidence_falls_back():
    documents = [{"record_id": "FAQ_1", "text": "Answer: Library hours.", "question": "library", "answer": "Library hours.", "category": "Library"}]
    content = '{"answer":"The fee is 500 credits.","source_ids":["FAQ_1"],"evidence":["invented fee"]}'
    verified = parse_and_verify_structured_answer(content, documents)
    assert verified["answer"] == FALLBACK
