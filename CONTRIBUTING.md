# Contributing to Manara-3B

Thank you for your interest in contributing to **Manara-3B**. This project aims to build a sovereign, high-quality SLM for the Kuwaiti banking sector, and contributions from domain experts, ML engineers, and the Arabic NLP community are highly valued.

## How to Contribute

There are several ways to contribute to this project, each of which is equally important.

### Reporting Issues

If you find a bug, a regulatory inaccuracy, or a guardrail that is triggering incorrectly, please open a [GitHub Issue](https://github.com/your-org/manara-3b/issues) using the appropriate template. When reporting a guardrail issue, please include the input prompt, the generated response, and the specific guardrail ID that triggered (or failed to trigger).

### Improving Domain Knowledge

The most impactful contributions are improvements to the domain taxonomy in `src/distillation/generate_synthetic_data.py`. If you are a Kuwaiti banking professional, compliance officer, or Islamic finance scholar, you can contribute by adding new topic seeds, correcting existing ones, or proposing entirely new guardrails.

### Code Contributions

For code contributions, please follow this workflow:

1.  Fork the repository and create a new branch from `main` (e.g., `feature/add-guardrail-g13`).
2.  Make your changes, ensuring all existing tests still pass.
3.  Add tests for any new functionality, particularly for new guardrail checkers.
4.  Submit a Pull Request with a clear description of the change and its motivation.

### Guardrail Contributions

New guardrails should be added to `src/guardrails/self_reflective_loop.py`. Each guardrail must follow this pattern:

```python
def check_gXX_your_guardrail_name(text: str, language: str) -> Optional[GuardrailViolation]:
    """GXX: One-line description of what this guardrail checks."""
    # Your detection logic here
    if violation_detected:
        return GuardrailViolation(
            guardrail_id="G-XX",
            guardrail_name="Your Guardrail Name",
            severity="critical",  # or "warning" or "info"
            description="Human-readable description of the violation.",
            evidence=matched_text,
        )
    return None
```

## Code of Conduct

All contributors are expected to treat each other with respect. Discussions should remain professional and focused on improving the project. Discriminatory, offensive, or disrespectful behavior will not be tolerated.

## Questions

For questions about the project, please open a [GitHub Discussion](https://github.com/your-org/manara-3b/discussions) rather than an Issue.
