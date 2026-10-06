import pytest

from convurl_audit.common.ids import (
    assert_injective, domain_of, natural_key, sanitize_id, stable_id, stable_seed,
)
from convurl_audit.common.timecodes import (
    PrecisionError, cs_to_frames, cs_to_sec, fmt_hms_ms, parse_cs, parse_cs_lenient, sec_to_cs,
)


@pytest.mark.parametrize("text,cs", [
    ("12.34", 1234), ("0.50", 50), ("7.5", 750), ("2574", 257400), ("0.00", 0), ("5.", 500),
    ("-0.50", -50), ("-3", -300), (" 1.20\r", 120), ("310.85", 31085), (".5", 50),
])
def test_parse_cs(text, cs):
    assert parse_cs(text) == cs


@pytest.mark.parametrize("text", ["7.000", "0.505", "-1.234"])
def test_parse_cs_precision_error(text):
    with pytest.raises(PrecisionError):
        parse_cs(text)
    assert issubclass(PrecisionError, ValueError)


@pytest.mark.parametrize("text", ["", "abc", ".", "1.2.3", "<NA>"])
def test_parse_cs_garbage(text):
    with pytest.raises(ValueError):
        parse_cs(text)


@pytest.mark.parametrize("text,cs,exact", [
    ("0.505", 51, False), ("0.504", 50, False), ("7.000", 700, False), ("0.999", 100, False),
    ("-0.505", -51, False), ("1.23", 123, True), ("4", 400, True),
])
def test_parse_cs_lenient(text, cs, exact):
    assert parse_cs_lenient(text) == (cs, exact)


def test_sec_cs_conversions():
    assert cs_to_sec(1234) == 12.34
    assert sec_to_cs(12.34) == 1234
    assert sec_to_cs(0.1 + 0.2) == 30


def test_cs_to_frames():
    assert cs_to_frames(100, 8000) == 8000
    assert cs_to_frames(1, 8000) == 80
    assert cs_to_frames(-50, 16000) == -8000
    with pytest.raises(ValueError):
        cs_to_frames(1, 22050)


def test_fmt_hms_ms():
    assert fmt_hms_ms(871.2) == "00-14-31.200"
    assert fmt_hms_ms(1234.5) == "00-20-34.500"
    assert fmt_hms_ms(0) == "00-00-00.000"
    assert fmt_hms_ms(3661.25) == "01-01-01.250"
    assert fmt_hms_ms(4474.2, sep=":") == "01:14:34.200"


def test_sanitize_id():
    assert sanitize_id("politics(17)") == "politics-17"
    assert sanitize_id("scholar(2)") == "scholar-2"
    assert sanitize_id("synth(1)") == "synth-1"
    assert sanitize_id("weird id/with:chars") == "weird_id_with_chars"


def test_sanitize_injective_over_corpus_ids():
    ids = [f"politics({i})" for i in range(1, 21)] + [f"scholar({i})" for i in range(1, 19)]
    assert_injective(ids)
    assert len({sanitize_id(i) for i in ids}) == 38
    with pytest.raises(ValueError, match=r"politics-1.*politics\(1\)"):
        assert_injective(["politics(1)", "politics-1"])
    assert_injective(["politics(1)", "politics(1)"])  # repeats of one ID are not a collision


def test_domain_of():
    assert domain_of("politics(3)") == "politics"
    assert domain_of("scholar(18)") == "scholar"
    assert domain_of("synth(1)") == "synth"
    assert domain_of("no-parens") == "unknown"


def test_natural_key():
    spk = ["speaker_10", "speaker_2", "speaker_1", "speaker_16"]
    assert sorted(spk, key=natural_key) == ["speaker_1", "speaker_2", "speaker_10", "speaker_16"]
    recs = ["politics(10)", "scholar(1)", "politics(2)"]
    assert sorted(recs, key=natural_key) == ["politics(2)", "politics(10)", "scholar(1)"]


def test_stable_id_and_seed_deterministic():
    assert stable_id("a", 1) == stable_id("a", 1)
    assert stable_id("a", 1) != stable_id("a1")
    assert len(stable_id("x", length=16)) == 16
    assert stable_seed("politics(1)", 20261005) == stable_seed("politics(1)", 20261005)
    assert stable_seed("a") != stable_seed("b")
    # golden value guards against accidental algorithm changes
    assert stable_id("politics(17)") == "de32d7af40"
    assert stable_seed("politics(17)", 20261005) == 396942202415845157
    assert 0 <= stable_seed("x") < 2 ** 64
