from mlops_lifecycle.adr import generate_adr


def test_adr_contains_sections():
    text = generate_adr(
        title="Use Postgres",
        context="We need a database.",
        decision="Use Postgres.",
        consequences="Operational complexity.",
    )
    assert "# ADR: Use Postgres" in text
    assert "## Context" in text
    assert "## Decision" in text
    assert "## Consequences" in text


def test_adr_includes_alternatives():
    text = generate_adr(
        title="X",
        context="c",
        decision="d",
        consequences="e",
        alternatives=["MySQL", "SQLite"],
    )
    assert "## Alternatives considered" in text
    assert "- MySQL" in text


def test_adr_no_alternatives_section():
    text = generate_adr(title="X", context="c", decision="d", consequences="e")
    assert "Alternatives" not in text


def test_adr_invalid():
    for kwargs in (
        {"title": " ", "context": "c", "decision": "d", "consequences": "e"},
        {"title": "t", "context": " ", "decision": "d", "consequences": "e"},
        {"title": "t", "context": "c", "decision": " ", "consequences": "e"},
    ):
        try:
            generate_adr(**kwargs)
        except ValueError:
            continue
        raise AssertionError(f"accepted invalid: {kwargs}")


def test_adr_deterministic():
    kwargs = {
        "title": "t",
        "context": "c",
        "decision": "d",
        "consequences": "e",
        "date_str": "2026-01-01",
    }
    assert generate_adr(**kwargs) == generate_adr(**kwargs)
