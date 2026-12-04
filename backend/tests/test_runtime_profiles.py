"""The runtime profile decides how speech runs, so a new platform stays a new file."""

from pathlib import Path

import pytest

from app.runtime import profiles as profile_package
from app.runtime.host import HostInfo
from app.runtime.registry import NoProfileAvailable, profile_for
from app.services import stt

LINUX = HostInfo(system="linux", machine="x86_64")
WINDOWS = HostInfo(system="win32", machine="amd64")
APPLE_SILICON = HostInfo(system="darwin", machine="arm64")
APPLE_INTEL = HostInfo(system="darwin", machine="x86_64")


def test_every_profile_is_discovered():
    names = {profile.name for profile in profile_package.discover()}
    assert {"apple-silicon", "windows", "generic"} <= names


def test_a_windows_host_leads_with_a_portable_backend():
    profile = profile_for(WINDOWS)

    assert profile.name == "windows"
    assert "mlx-whisper" not in profile.stt_backends, "MLX has no non-Metal wheel"
    assert profile.stt_backends[0] == "faster-whisper"


def test_apple_silicon_leads_with_mlx():
    profile = profile_for(APPLE_SILICON)

    assert profile.name == "apple-silicon"
    assert profile.stt_backends[0] == "mlx-whisper"


def test_apple_under_rosetta_falls_through_to_the_generic_profile():
    """An x86_64 Python on an Apple laptop cannot use Metal, so MLX must not be offered first."""
    profile = profile_for(APPLE_INTEL)

    assert profile.name == "generic"
    assert profile.stt_backends[0] == "faster-whisper"


def test_linux_is_served_by_the_generic_profile_without_a_linux_file():
    """The point of the catch-all: supporting Linux needs no edit to any existing file."""
    profile = profile_for(LINUX)

    assert profile.name == "generic"
    assert "mlx-whisper" not in profile.stt_backends


def test_the_narrowest_claim_wins():
    broad = profile_package.RuntimeProfile(
        name="broad", systems=("linux",), machines=(), stt_backends=("faster-whisper",), tts_backends=()
    )
    narrow = profile_package.RuntimeProfile(
        name="narrow",
        systems=("linux",),
        machines=("aarch64",),
        stt_backends=("faster-whisper",),
        tts_backends=(),
    )

    assert profile_for(HostInfo(system="linux", machine="aarch64"), [broad, narrow]).name == "narrow"
    assert profile_for(HostInfo(system="linux", machine="x86_64"), [broad, narrow]).name == "broad"


def test_an_unclaimed_host_with_no_catch_all_says_what_to_do():
    only_apple = [
        profile_package.RuntimeProfile(
            name="apple",
            systems=("darwin",),
            machines=("arm64",),
            stt_backends=("mlx-whisper",),
            tts_backends=(),
        )
    ]

    with pytest.raises(NoProfileAvailable, match="profiles/"):
        profile_for(LINUX, only_apple)


def test_every_profile_names_a_backend_that_exists():
    """A typo in a profile would silently remove that backend, so fail loudly instead."""
    known = {backend.name for backend in stt.discover()}

    for profile in profile_package.discover():
        assert set(profile.stt_backends) <= known, profile.name


def test_profiles_are_the_only_place_platform_names_appear():
    """No module under app/ except the profiles and the host probe may compare a platform string."""
    app_root = Path(__file__).resolve().parents[1] / "app"
    allowed = {
        app_root / "runtime" / "host.py",
        app_root / "runtime" / "profiles" / "apple_silicon.py",
        app_root / "runtime" / "profiles" / "windows.py",
    }
    markers = ('"darwin"', "'darwin'", '"win32"', "'win32'", '"arm64"', "'arm64'", '"x86_64"')

    offenders = [
        str(path.relative_to(app_root))
        for path in app_root.rglob("*.py")
        if path not in allowed and any(marker in path.read_text(encoding="utf-8") for marker in markers)
    ]

    assert offenders == []
