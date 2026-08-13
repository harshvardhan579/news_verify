import socket

import pytest


PAID_SERVICE_ENV_VARS = (
    "OPENAI_API_KEY",
    "SERPAPI_API_KEY",
    "SUPABASE_URL",
    "SUPABASE_KEY",
)


def pytest_addoption(parser):
    parser.addoption(
        "--run-live",
        action="store_true",
        default=False,
        help="run tests marked live (may use paid APIs)",
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-live"):
        return
    reason = "live smoke tests require --run-live and explicit environment credentials"
    for item in items:
        if "live" in item.keywords:
            item.add_marker(pytest.mark.skip(reason=reason))


@pytest.fixture(autouse=True)
def block_external_services(monkeypatch, request):
    """Make every ordinary test credential-free and fail on network access."""
    if request.node.get_closest_marker("live") and request.config.getoption("--run-live"):
        return

    for name in PAID_SERVICE_ENV_VARS:
        monkeypatch.delenv(name, raising=False)

    def blocked(*args, **kwargs):
        raise AssertionError("offline test attempted external network access")

    monkeypatch.setattr(socket, "create_connection", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)
    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)
