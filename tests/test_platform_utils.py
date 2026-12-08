"""Tests for the macOS version gate."""

import pytest

from whispermlx import platform_utils


def _set_macos(monkeypatch, version: str) -> None:
    monkeypatch.setattr(platform_utils.sys, "platform", "darwin")
    monkeypatch.setattr(
        platform_utils.platform,
        "mac_ver",
        lambda: (version, ("", "", ""), ""),
    )


@pytest.mark.unit
def test_macos_14_is_rejected(monkeypatch):
    _set_macos(monkeypatch, "14.7.5")

    with pytest.raises(RuntimeError, match="macOS 15"):
        platform_utils.require_supported_platform()


@pytest.mark.unit
def test_macos_15_is_accepted(monkeypatch):
    _set_macos(monkeypatch, "15.0.1")

    platform_utils.require_supported_platform()


@pytest.mark.unit
def test_newer_macos_is_accepted(monkeypatch):
    _set_macos(monkeypatch, "27.0.1")

    platform_utils.require_supported_platform()


@pytest.mark.unit
def test_non_darwin_is_ignored(monkeypatch):
    monkeypatch.setattr(platform_utils.sys, "platform", "linux")
    monkeypatch.setattr(
        platform_utils.platform,
        "mac_ver",
        lambda: ("14.7.5", ("", "", ""), ""),
    )

    platform_utils.require_supported_platform()
