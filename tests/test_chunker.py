from app.ingestion.chunker import chunk_text


def test_short_text_single_chunk():
    chunks = chunk_text("Hello world.", source="t.txt")
    assert len(chunks) == 1
    assert chunks[0].text == "Hello world."
    assert chunks[0].id == "t.txt::0"


def test_respects_chunk_size():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 40 for i in range(10))
    chunks = chunk_text(text, source="t.txt", chunk_size=400, chunk_overlap=50)
    assert len(chunks) > 1
    # allow slack for overlap seeding + joined paragraphs
    assert all(len(c.text) <= 400 + 250 for c in chunks)


def test_overlap_present_between_chunks():
    text = "\n\n".join("Sentence %d. " % i + "filler " * 30 for i in range(8))
    chunks = chunk_text(text, source="t.txt", chunk_size=300, chunk_overlap=80)
    assert len(chunks) >= 2
    # tail of chunk[0] should appear at the head of chunk[1]
    tail = chunks[0].text[-40:]
    assert tail[:20] in chunks[1].text


def test_oversized_paragraph_is_split():
    text = "This is a sentence. " * 100  # one giant paragraph
    chunks = chunk_text(text, source="t.txt", chunk_size=300, chunk_overlap=50)
    assert len(chunks) > 1


def test_invalid_overlap_raises():
    import pytest
    with pytest.raises(ValueError):
        chunk_text("x", source="t.txt", chunk_size=100, chunk_overlap=100)
