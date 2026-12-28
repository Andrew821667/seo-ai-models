"""Synthetic unsupported-contract tests; no screening, providers or real records."""

import inspect

import pytest

from seo_ai_models.legal.due_diligence.analyzers.due_diligence_analyzer import DueDiligenceAnalyzer
from seo_ai_models.legal.due_diligence.checkers.sanctions_checker import SanctionsChecker
from seo_ai_models.legal.due_diligence.models.due_diligence import (
    CheckType, CompanyInfo, DueDiligenceCheck, DueDiligenceReport, DueDiligenceRequest, RiskLevel,
)


def test_checker_refuses_before_mock_search(monkeypatch):
    checker = SanctionsChecker.__new__(SanctionsChecker)
    checker.sanctions_lists = {'synthetic': {'name': 'Synthetic'}}
    calls = []

    def forbidden(*args, **kwargs):
        calls.append(True)
        raise AssertionError('Mock/provider search must not run')

    monkeypatch.setattr(checker, '_check_single_list', forbidden)
    with pytest.raises(RuntimeError, match='Sanctions verification unavailable'):
        checker.check_sanctions('Synthetic record')
    assert not calls


def test_summary_refuses_without_checker_call(monkeypatch):
    checker = SanctionsChecker.__new__(SanctionsChecker)

    def forbidden(*args, **kwargs):
        raise AssertionError('Checker must not run')

    monkeypatch.setattr(checker, 'check_sanctions', forbidden)
    with pytest.raises(RuntimeError, match='Sanctions verification unavailable'):
        checker.get_sanctions_summary('Synthetic record')


def test_requested_sanctions_stops_before_provider_or_other_checks(monkeypatch):
    analyzer = DueDiligenceAnalyzer.__new__(DueDiligenceAnalyzer)
    req = DueDiligenceRequest(company_name='Synthetic record', checks_to_perform=[CheckType.SANCTIONS])
    company = CompanyInfo(name='Synthetic record')
    calls = []

    def forbidden(*args, **kwargs):
        calls.append(True)
        raise AssertionError('Lookup must not run')

    class ForbiddenChecker:
        check_sanctions = staticmethod(forbidden)

    analyzer.sanctions_checker = ForbiddenChecker()
    monkeypatch.setattr(analyzer, '_get_company_info', forbidden)
    with pytest.raises(RuntimeError, match='Sanctions verification unavailable'):
        analyzer.perform_due_diligence(req)
    with pytest.raises(RuntimeError, match='Sanctions verification unavailable'):
        analyzer._perform_checks(req, company)
    assert not calls


def test_omitted_or_unverified_sanctions_are_not_reported_as_clear_or_match():
    def check(kind):
        return DueDiligenceCheck(check_type=kind, status='pending', score=100)

    analyzer = DueDiligenceAnalyzer.__new__(DueDiligenceAnalyzer)
    report = DueDiligenceReport(
        company=CompanyInfo(name='Synthetic record'), overall_risk_level=RiskLevel.LOW,
        overall_score=90, summary='', court_cases=check(CheckType.COURT_CASES),
        sanctions=check(CheckType.SANCTIONS), tax_debt=check(CheckType.TAX_DEBT),
        affiliations=check(CheckType.AFFILIATES), licenses=check(CheckType.LICENSES),
        reputation=check(CheckType.REGISTRATION),
    )
    report.generate_summary()
    assert 'Санкции: не проверено' in report.summary
    assert 'Санкции: Не найдены' not in report.summary
    assert 'Можно заключать сделку' not in ' '.join(analyzer._generate_overall_recommendations(report))
    # Historical/unverified demo metadata is not evidence of an actual match.
    report.sanctions.status = "completed"
    report.sanctions.risk_level = RiskLevel.CRITICAL
    report.sanctions.data = {'is_sanctioned': True}
    report.generate_summary()
    assert 'Санкции: не проверено' in report.summary
    assert 'Нахождение в санкционных списках' not in analyzer._identify_risk_factors(report)
    assert 'Санкционные ограничения - сделка невозможна' not in analyzer._generate_deal_warnings(report)
    assert any('не проверен' in item for item in analyzer._generate_deal_warnings(report))


def test_no_random_demo_search_remains_in_checker():
    # Inspect source only; never invoke the old demonstration search.
    source = inspect.getsource(SanctionsChecker._check_single_list)
    assert 'random.' not in source


@pytest.mark.parametrize('method,args', [
    ('_check_single_list', ('synthetic', {}, 'Synthetic record', None, None, None)),
    ('_analyze_sanctions_results', ([],)),
    ('_get_ofac_data', ()),
    ('_get_eu_sanctions_data', ()),
    ('update_sanctions_cache', ()),
])
def test_former_demo_helpers_are_explicitly_unavailable(method, args):
    # Only the now-disabled helpers are called; no provider, random result or cache operation.
    from seo_ai_models.legal.due_diligence.checkers.sanctions_checker import SanctionsVerificationUnavailable

    checker = SanctionsChecker.__new__(SanctionsChecker)
    with pytest.raises(SanctionsVerificationUnavailable, match='Sanctions verification unavailable'):
        getattr(checker, method)(*args)
