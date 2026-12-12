from pathlib import Path


def test_assistant_source_expanders_use_unique_keys():
    source = Path("app_pages/assistant.py").read_text(encoding="utf-8")
    assert 'key=f"sources_{message[\'id\']}"' in source
    assert 'key=f"sources_{assistant_id}"' in source
    assert 'status.update(label="Evidence check failed", state="error")' in source
