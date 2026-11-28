from app.config import Settings


def test_environment_overrides_yaml_settings(monkeypatch):
    monkeypatch.setenv("NAME", "Environment override")

    assert Settings().name == "Environment override"


def test_request_body_limit_can_be_configured(monkeypatch):
    monkeypatch.setenv("MAX_REQUEST_BODY_SIZE", "2097152")

    assert Settings().max_request_body_size == 2_097_152
