from pathlib import Path

FRONTEND_DIR = Path("frontend")


def test_frontend_directory_exists():
    assert FRONTEND_DIR.exists(), "Le dossier frontend doit exister"


def test_index_html_exists():
    index = FRONTEND_DIR / "index.html"
    assert index.exists(), "index.html doit exister"


def test_index_html_content():
    index = FRONTEND_DIR / "index.html"
    content = index.read_text(encoding="utf-8")
    
    assert "<!DOCTYPE html>" in content or "<!doctype html>" in content.lower()
    assert 'id="chatWindow"' in content
    assert 'id="chatForm"' in content
    assert 'id="questionInput"' in content
    assert 'id="sendBtn"' in content
    assert 'id="status"' in content


def test_app_js_exists():
    app_js = FRONTEND_DIR / "app.js"
    assert app_js.exists(), "app.js doit exister"


def test_app_js_content():
    app_js = FRONTEND_DIR / "app.js"
    content = app_js.read_text(encoding="utf-8")
    
    assert "API_URL" in content
    assert "/ask" in content
    assert "addMessage" in content
    assert "setLoading" in content
    assert "fetch(" in content


def test_style_css_exists():
    style = FRONTEND_DIR / "style.css"
    assert style.exists(), "style.css doit exister"


def test_style_css_content():
    style = FRONTEND_DIR / "style.css"
    content = style.read_text(encoding="utf-8")
    
    assert "--accent" in content
    assert ".chat-window" in content
    assert ".message" in content
    assert ".bubble" in content


def test_required_ids_in_html():
    index = FRONTEND_DIR / "index.html"
    html = index.read_text(encoding="utf-8")
    
    required_ids = ["chatWindow", "chatForm", "questionInput", "sendBtn", "status"]
    for id_name in required_ids:
        assert f'id="{id_name}"' in html, f"ID '{id_name}' manquant dans index.html"