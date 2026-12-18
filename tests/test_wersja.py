from src.wersja import WERSJA_API, pobierz_wersje


def test_wersja_semver():
    """Wersja ma postac GLOWNA.MNIEJSZA.POPRAWKA."""
    assert pobierz_wersje() == WERSJA_API
    assert len(WERSJA_API.split(".")) == 3
