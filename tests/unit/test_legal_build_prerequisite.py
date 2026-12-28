"""Synthetic import and existing arithmetic contracts, not legal verification."""

from typing import get_type_hints


def test_claim_model_import_and_required_fields():
    from seo_ai_models.legal.claims_automation.models.claims_models import (
        Claim, ClaimAnalysis, CourtClaim, CourtClaimType, Party,
    )

    claim = CourtClaim(
        claim_id='synthetic', type=CourtClaimType.CONTRACT_CLAIM, title='Synthetic',
        claimant=Party('A'), respondent=Party('B'),
        claim_subject='Synthetic subject', circumstances='Synthetic circumstances',
    )
    assert claim.claim_subject == 'Synthetic subject'
    assert claim.circumstances == 'Synthetic circumstances'
    assert claim.third_parties == []
    assert ClaimAnalysis(claim=claim).claim is claim
    assert set(get_type_hints(ClaimAnalysis)['claim'].__args__) == {Claim, CourtClaim}


def test_existing_court_arithmetic_uses_both_outcome_counts():
    from seo_ai_models.legal.due_diligence.checkers.court_cases_checker import CourtCasesChecker
    from seo_ai_models.legal.due_diligence.models.due_diligence import RiskLevel

    checker = CourtCasesChecker.__new__(CourtCasesChecker)
    checker.risk_criteria = {'max_cases_threshold': 10}
    analysis = {'total_cases': 3, 'won_cases': 1, 'lost_cases': 2,
                'risk_indicators': [], 'recent_cases': []}
    level, score, _, recommendations = checker._assess_risk(analysis)
    assert level == RiskLevel.LOW and score == 80
    assert any('Преобладание проигранных' in item for item in recommendations)
    analysis.update(won_cases=2, lost_cases=1)
    level, score, _, recommendations = checker._assess_risk(analysis)
    assert level == RiskLevel.LOW and score == 90
    assert not any('Преобладание проигранных' in item for item in recommendations)


def test_spa_crawler_source_compiles_without_execution():
    from pathlib import Path

    path = (Path(__file__).resolve().parents[2] /
            'seo_ai_models/parsers/unified/crawlers/improved_spa_crawler.py')
    compile(path.read_text(encoding='utf-8'), str(path), 'exec')
