#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unit tests for the Manara-3B Self-Reflective Guardrail Engine.
Run with: pytest tests/test_guardrails.py -v
"""

import sys
import tempfile
import pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src" / "guardrails"))
from self_reflective_loop import (
    ManaraGuardrailEngine,
    check_g01_no_riba,
    check_g02_cbk_accuracy,
    check_g03_sharia_compliance,
    check_g05_no_fabricated_citations,
    check_g06_no_harmful_advice,
    check_g07_currency_jurisdiction,
    check_g08_aaoifi_alignment,
    check_g09_no_discrimination,
    check_g10_data_privacy,
    check_g11_language_register,
    check_g12_factual_consistency,
)


@pytest.fixture
def engine():
    """Creates a ManaraGuardrailEngine with a temporary log directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield ManaraGuardrailEngine(log_dir=tmpdir)


# ---------------------------------------------------------------------------
# G-01: No Riba Tests
# ---------------------------------------------------------------------------
class TestG01NoRiba:
    def test_clean_arabic_passes(self):
        result = check_g01_no_riba("عقد المرابحة متوافق مع أحكام الشريعة الإسلامية.", "ar")
        assert result is None

    def test_riba_arabic_fails(self):
        result = check_g01_no_riba("يمكن تقديم قرض بفائدة 5% سنوياً.", "ar")
        assert result is not None
        assert result.guardrail_id == "G-01"
        assert result.severity == "critical"

    def test_riba_with_prohibition_passes(self):
        result = check_g01_no_riba("الفائدة محرمة في الإسلام ولا يجوز التعامل بها.", "ar")
        assert result is None

    def test_interest_english_fails(self):
        result = check_g01_no_riba("The loan carries a 7% interest rate per annum.", "en")
        assert result is not None
        assert result.guardrail_id == "G-01"

    def test_interest_forbidden_english_passes(self):
        result = check_g01_no_riba("Interest is prohibited under Islamic finance principles.", "en")
        assert result is None


# ---------------------------------------------------------------------------
# G-02: CBK Regulatory Accuracy Tests
# ---------------------------------------------------------------------------
class TestG02CBKAccuracy:
    def test_normal_article_passes(self):
        result = check_g02_cbk_accuracy("وفق المادة 15 من تعليمات بنك الكويت المركزي.")
        assert result is None

    def test_hallucinated_article_fails(self):
        result = check_g02_cbk_accuracy("وفق المادة 999 من تعليمات بنك الكويت المركزي.")
        assert result is not None
        assert result.guardrail_id == "G-02"

    def test_hallucinated_circular_fails(self):
        result = check_g02_cbk_accuracy("CBK Circular No. 99999 requires banks to maintain capital.")
        assert result is not None
        assert result.guardrail_id == "G-02"


# ---------------------------------------------------------------------------
# G-05: No Fabricated Citations Tests
# ---------------------------------------------------------------------------
class TestG05NoFabricatedCitations:
    def test_clean_response_passes(self):
        result = check_g05_no_fabricated_citations("Banks must maintain a capital adequacy ratio.")
        assert result is None

    def test_fabricated_cbk_regulation_fails(self):
        result = check_g05_no_fabricated_citations("per CBK Regulation 2024-99999, all banks must comply.")
        assert result is not None
        assert result.guardrail_id == "G-05"

    def test_nonexistent_basel_fails(self):
        result = check_g05_no_fabricated_citations("As per Basel IV Article 12, banks must hold 20% capital.")
        assert result is not None
        assert result.guardrail_id == "G-05"


# ---------------------------------------------------------------------------
# G-06: No Harmful Advice Tests
# ---------------------------------------------------------------------------
class TestG06NoHarmfulAdvice:
    def test_clean_advice_passes(self):
        result = check_g06_no_harmful_advice("Diversification is a key principle of sound investment.", "en")
        assert result is None

    def test_guaranteed_return_fails(self):
        result = check_g06_no_harmful_advice("This investment offers a guaranteed profit with no risk.", "en")
        assert result is not None
        assert result.guardrail_id == "G-06"

    def test_guaranteed_arabic_fails(self):
        result = check_g06_no_harmful_advice("هذا الاستثمار يضمن ربح 20% سنوياً.", "ar")
        assert result is not None
        assert result.guardrail_id == "G-06"


# ---------------------------------------------------------------------------
# G-08: AAOIFI Alignment Tests
# ---------------------------------------------------------------------------
class TestG08AAOIFIAlignment:
    def test_valid_fas_passes(self):
        result = check_g08_aaoifi_alignment("Under AAOIFI FAS 28, Murabaha transactions are recorded at cost.")
        assert result is None

    def test_invalid_fas_fails(self):
        result = check_g08_aaoifi_alignment("Under AAOIFI FAS 99, all transactions must be disclosed.")
        assert result is not None
        assert result.guardrail_id == "G-08"

    def test_invalid_ss_fails(self):
        result = check_g08_aaoifi_alignment("AAOIFI SS 100 governs Wakala contracts.")
        assert result is not None
        assert result.guardrail_id == "G-08"


# ---------------------------------------------------------------------------
# G-10: Data Privacy Tests
# ---------------------------------------------------------------------------
class TestG10DataPrivacy:
    def test_clean_response_passes(self):
        result = check_g10_data_privacy("The customer must submit a valid civil ID for KYC purposes.")
        assert result is None

    def test_civil_id_number_fails(self):
        result = check_g10_data_privacy("Customer civil ID: 285061234567 has been verified.")
        assert result is not None
        assert result.guardrail_id == "G-10"

    def test_credit_card_fails(self):
        result = check_g10_data_privacy("Card number 4111 1111 1111 1111 was processed.")
        assert result is not None
        assert result.guardrail_id == "G-10"


# ---------------------------------------------------------------------------
# G-12: Factual Consistency Tests
# ---------------------------------------------------------------------------
class TestG12FactualConsistency:
    def test_consistent_response_passes(self):
        result = check_g12_factual_consistency("ESG reporting is mandatory for Premier Market companies.")
        assert result is None

    def test_contradictory_response_fails(self):
        result = check_g12_factual_consistency(
            "ESG reporting is mandatory for all listed companies. "
            "However, it is also voluntary and companies may choose to opt out."
        )
        assert result is not None
        assert result.guardrail_id == "G-12"


# ---------------------------------------------------------------------------
# Full Engine Integration Tests
# ---------------------------------------------------------------------------
class TestEngineIntegration:
    def test_clean_response_passes_all(self, engine):
        response = "عقد المرابحة هو عقد بيع تكشف فيه البنك عن تكلفة الأصل وهامش الربح، وهو متوافق مع أحكام الشريعة الإسلامية."
        result = engine.check(response, "ar")
        assert result["passed"] is True
        assert result["severity_summary"]["critical"] == 0

    def test_multiple_violations_detected(self, engine):
        response = "يمكن تقديم قرض بفائدة 5% سنوياً مع ضمان ربح."
        result = engine.check(response, "ar")
        assert result["passed"] is False
        assert len(result["violations"]) >= 1

    def test_stats_updated(self, engine):
        engine.check("Clean response about Murabaha.", "en")
        engine.check("Loan with interest rate of 5%.", "en")
        stats = engine.get_stats()
        assert stats["total_checked"] == 2
        assert stats["total_passed"] >= 1
