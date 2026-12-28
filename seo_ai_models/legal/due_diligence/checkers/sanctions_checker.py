"""
Чекер санкционных списков для due diligence контрагентов.
"""

from typing import Dict, List, Optional, Any

from seo_ai_models.legal.due_diligence.models.due_diligence import (
    DueDiligenceCheck, SanctionsCheck
)

class SanctionsVerificationUnavailable(RuntimeError):
    """The unsupported checker has no verified source."""

    def __init__(self):
        super().__init__("Sanctions verification unavailable")


class SanctionsChecker:
    """
    Проверка контрагентов на наличие в санкционных списках.
    """

    def __init__(self):
        """Инициализация чекера санкций."""
        # Списки санкций для проверки
        self.sanctions_lists = {
            'us_ofac': {
                'name': 'OFAC SDN List (США)',
                'url': 'https://www.treasury.gov/ofac/downloads/sdnlist.txt',
                'country': 'US',
                'update_frequency': 'daily'
            },
            'eu_sanctions': {
                'name': 'EU Sanctions List',
                'url': 'https://webgate.ec.europa.eu/europeaid/fsd/fsf/public/files/xmlFullSanctionsList_1_1/content/EN',
                'country': 'EU',
                'update_frequency': 'weekly'
            },
            'uk_sanctions': {
                'name': 'UK Sanctions List',
                'url': 'https://ofsistorage.blob.core.windows.net/publishlive/2023format/ConList.xml',
                'country': 'UK',
                'update_frequency': 'weekly'
            },
            'russia_criminal': {
                'name': 'Перечень террористов и экстремистов (Россия)',
                'url': 'https://fsb.ru/fsb/npd/terror.htm',  # пример URL
                'country': 'RU',
                'update_frequency': 'monthly'
            },
            'interpol': {
                'name': 'Interpol Red Notices',
                'url': 'https://www.interpol.int/How-we-work/Notices/Red-Notices/View-Red-Notices',
                'country': 'INTERPOL',
                'update_frequency': 'daily'
            }
        }

        # Ключевые слова для различных типов санкций
        self.sanction_types = {
            'terrorism': ['terrorism', 'terrorist', 'экстремизм', 'терроризм'],
            'corruption': ['corruption', 'коррупция', 'взятка', 'bribe'],
            'money_laundering': ['money laundering', 'отмывание', 'laundering'],
            'fraud': ['fraud', 'мошенничество', 'fraudulent'],
            'weapons': ['weapons', 'оружие', 'arms'],
            'narcotics': ['narcotics', 'наркотики', 'drugs']
        }

    def check_sanctions(
        self,
        company_name: str,
        inn: Optional[str] = None,
        director_name: Optional[str] = None,
        address: Optional[str] = None
    ) -> DueDiligenceCheck:
        """No verified sanctions provider exists; do not produce a screening verdict."""
        raise SanctionsVerificationUnavailable()

    def _check_single_list(
        self,
        list_key: str,
        list_info: Dict[str, Any],
        company_name: str,
        inn: Optional[str],
        director_name: Optional[str],
        address: Optional[str]
    ) -> Dict[str, Any]:
        raise SanctionsVerificationUnavailable()

    def _analyze_sanctions_results(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        raise SanctionsVerificationUnavailable()

    def get_sanctions_summary(self, company_name: str) -> SanctionsCheck:
        # The existing summary type cannot represent unknown without an ambiguous false value.
        raise SanctionsVerificationUnavailable()

    def _get_ofac_data(self) -> List[Dict[str, Any]]:
        raise SanctionsVerificationUnavailable()

    def _get_eu_sanctions_data(self) -> List[Dict[str, Any]]:
        raise SanctionsVerificationUnavailable()

    def update_sanctions_cache(self):
        raise SanctionsVerificationUnavailable()
