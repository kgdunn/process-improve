"""The introductions in other languages (``web/fr/``, ``web/it/``, ``web/zh/``): they stay in step with the app.

The app is in English, so each page names the headings and buttons of the app's page in English and explains them in
its own language. A button renamed in the app fails here until the three pages say its new name.
"""

from __future__ import annotations

import html
import re

import pytest

from tests.web._support import source

#: Each page's folder and the language its text is in.
LANGUAGES = {"fr": "fr", "it": "it", "zh": "zh-Hans"}
ALTERNATES = {"en": "", **{language: f"{folder}/" for folder, language in LANGUAGES.items()}}
APP = " ".join(source("index.html").split())


def page(folder: str) -> str:
    return source(f"{folder}/index.html")


@pytest.mark.parametrize("folder", LANGUAGES)
def test_each_english_name_on_the_page_is_one_the_app_shows(folder):
    named = re.findall(r'<b lang="en">([^<]+)</b>', page(folder))
    assert len(named) == 12, "the four stages, and the eight headings and buttons of a first study"
    for name in named:
        assert re.search(rf"> ?{re.escape(name)}<", html.unescape(APP)), name


@pytest.mark.parametrize("folder", LANGUAGES)
def test_the_page_says_its_language_and_names_the_others(folder):
    text = page(folder)
    assert f'<html lang="{LANGUAGES[folder]}">' in text
    for where in (text, source("index.html")):
        alternates = dict(
            re.findall(r'<link rel="alternate" hreflang="([^"]+)" href="https://factori\.al/([^"]*)">', where)
        )
        assert alternates == ALTERNATES
    links = re.findall(r'<a href="\.\./([^"]*)" hreflang="([^"]+)"', text)
    assert {language: path for path, language in links} == ALTERNATES
    assert f'<a href="{folder}/" hreflang="{LANGUAGES[folder]}"' in APP, "the welcome leads to it"


def test_the_pages_translate_the_same_words():
    words = {
        folder: re.findall(r'<th scope="row" lang="en">([^<]+)</th><td>[^<]+</td>', page(folder))
        for folder in LANGUAGES
    }
    assert len(words["fr"]) == 24
    assert words["fr"] == words["it"] == words["zh"]
