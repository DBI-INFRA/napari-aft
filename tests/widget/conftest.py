"""Fixtures of the widget tests."""

import pytest

from napari_aft._widget import input as input_section


@pytest.fixture
def no_companion(monkeypatch):
    monkeypatch.setattr(input_section, "cellpose_companion", lambda: None)
