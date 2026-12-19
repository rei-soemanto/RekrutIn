import re
from pathlib import Path

from fastapi.testclient import TestClient

from rekrutin.config import load_features

STATIC = Path(__file__).resolve().parents[2] / "app" / "static"


def test_the_form_page_is_served_at_the_root(client: TestClient) -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert 'id="candidate"' in response.text
    assert "form.js" in response.text


def test_the_result_page_and_the_scripts_are_served(client: TestClient) -> None:
    for path in (
        "/result.html",
        "/form.js",
        "/result.js",
        "/shared.js",
        "/vendor/tailwind-4.3.5.js",
    ):
        assert client.get(path).status_code == 200


def test_the_form_has_a_field_for_every_feature() -> None:
    groups = (STATIC / "shared.js").read_text(encoding="utf-8").split("const GROUPS")[1]
    keys = re.findall(r'"(\w+)"', groups.split("];")[0])

    assert sorted(key for key in keys if key in load_features().keys) == sorted(
        load_features().keys
    )


def test_the_pages_ask_the_api_and_not_an_example() -> None:
    scripts = "".join(path.read_text(encoding="utf-8") for path in STATIC.glob("*.js"))

    assert '"/predict"' in scripts
    assert '"/model"' in scripts
    assert "example" not in scripts.lower()


def test_the_pages_have_no_personal_identifier_fields() -> None:
    pages = "".join(path.read_text(encoding="utf-8") for path in STATIC.glob("*.*"))

    assert not re.search(r'name="(name|email|phone|nik|id)"', pages)
