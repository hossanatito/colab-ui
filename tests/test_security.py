import pytest

from colab_bridge.auth.secrets import FileBackend, SecretStore
from colab_bridge.proxy.security import (
    KEY_PREFIX,
    AccessPolicy,
    generate_api_key,
    get_or_create_api_key,
    host_name,
    rotate_api_key,
)

KEY = "cob_test-key"


def check(policy, *, host="127.0.0.1:11434", origin=None, auth=None, xkey=None, method="POST", path="/api/chat"):
    return policy.check(method=method, path=path, host=host, origin=origin, authorization=auth, x_api_key=xkey)


@pytest.fixture
def policy():
    return AccessPolicy(api_key=KEY, require_key=True, allowed_origins=["http://localhost:3000"])


def test_generated_keys_are_long_and_distinct():
    a, b = generate_api_key(), generate_api_key()
    assert a.startswith(KEY_PREFIX) and len(a) > 40 and a != b


def test_key_is_created_once_then_reused_and_rotates(tmp_path):
    store = SecretStore(FileBackend(tmp_path / "s.dat"))
    first = get_or_create_api_key(store)
    assert get_or_create_api_key(SecretStore(FileBackend(tmp_path / "s.dat"))) == first
    rotated = rotate_api_key(store)
    assert rotated != first and get_or_create_api_key(store) == rotated


def test_file_secrets_are_not_plain_text(tmp_path):
    path = tmp_path / "s.dat"
    SecretStore(FileBackend(path)).set("k", "super-secret-value")
    assert b"super-secret-value" not in path.read_bytes()
    assert SecretStore(FileBackend(path)).get("k") == "super-secret-value"


@pytest.mark.parametrize("header,name", [("localhost:11434", "localhost"), ("[::1]:11434", "::1"),
                                         ("127.0.0.1", "127.0.0.1"), ("", ""), ("Evil.Example:80", "evil.example"),
                                         ("[::1", ""), ("[nonsense]:80", "")])
def test_host_name(header, name):
    assert host_name(header) == name


def test_rejects_non_loopback_host_even_with_key(policy):
    denied = check(policy, host="attacker.example:11434", auth=f"Bearer {KEY}")
    assert denied and denied.status == 403


def test_rejects_unknown_browser_origin(policy):
    denied = check(policy, origin="https://evil.example", auth=f"Bearer {KEY}")
    assert denied and denied.status == 403
    assert check(policy, origin="http://LOCALHOST:3000/", auth=f"Bearer {KEY}") is None


def test_key_required(policy):
    assert check(policy).status == 401
    assert check(policy, auth="Bearer wrong").status == 401
    assert check(policy, auth=f"Bearer {KEY}") is None
    assert check(policy, auth=f"bearer  {KEY}") is None
    assert check(policy, xkey=KEY) is None


def test_open_paths_and_preflight_need_no_key(policy):
    assert check(policy, method="GET", path="/") is None
    assert check(policy, method="OPTIONS", origin="http://localhost:3000") is None
    assert check(policy, method="OPTIONS", origin="https://evil.example").status == 403


def test_key_can_be_turned_off():
    p = AccessPolicy(api_key=KEY, require_key=False, allowed_origins=[])
    assert check(p) is None
    assert check(p, host="evil.example").status == 403  # host check stays on


def test_docker_desktop_host_name_allowed():
    p = AccessPolicy(api_key=KEY, require_key=True, allowed_origins=[])
    assert check(p, host="host.docker.internal:11434", auth=f"Bearer {KEY}") is None
