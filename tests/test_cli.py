import json

import numpy as np
import pytest
from typer.testing import CliRunner

from autotaste import Audio
from autotaste.cli import app
from conftest import fixture

run = CliRunner()


@pytest.fixture
def files(tmp_path):
    a = fixture("rock").audio
    a.save(tmp_path / "ok.wav")
    Audio(np.clip(a.samples * 4, -1, 1), a.sr).save(tmp_path / "bad.wav")
    return tmp_path


def ok(*args, code=0):
    r = run.invoke(app, [str(a) for a in args])
    assert r.exit_code == code, r.output + str(r.exception)
    return r.stdout


def test_analyze_json(files):
    d = json.loads(ok("analyze", files / "ok.wav", "-e", "levels", "--json"))
    assert d["results"][0]["metrics"]["integrated_lufs"]["unit"] == "LUFS"
    d = json.loads(ok("analyze", files, "-e", "levels", "--json"))
    assert len(d) == 2


def test_config_file_and_override(files):
    c = files / "c.yaml"
    c.write_text("evaluators: [levels]\nwindows: 'sliding:5'\nseed: 3\n")
    d = json.loads(ok("analyze", files / "ok.wav", "--config", c, "--seed", 4, "--json"))
    assert d["seed"] == 4 and d["windows"] == "sliding:5" and len(d["results"]) == 3


def test_html_and_report(files):
    ok(
        "analyze",
        files / "bad.wav",
        "-e",
        "levels,defects",
        "--html",
        files / "h.html",
        "-o",
        files / "out" / "r.json",
    )
    html = (files / "h.html").read_text()
    assert "data:audio/mpeg;base64" in html and "clipped" in html and "http" not in html
    ok(
        "compare",
        files / "ok.wav",
        files / "bad.wav",
        "-e",
        "defects",
        "-o",
        files / "out" / "p.json",
    )
    ok("report", files / "out")
    assert "Comparison" in (files / "out" / "report.html").read_text()


def test_html_escapes_names(files):
    name = "<img src=x onerror=alert(1)>.wav"
    fixture("rock").audio.save(files / name)
    ok("analyze", files / name, "-e", "levels", "--html", files / "h.html")
    assert "<img src=x" not in (files / "h.html").read_text()


def test_regression_exit_code(files):
    t = files / "t.yaml"
    t.write_text("name: x\naudio: ok.wav\nassertions: [{metric: clipped_samples_pct, max: 0.01}]\n")
    assert "PASS" in ok("test", t)
    t.write_text(t.read_text().replace("ok.wav", "bad.wav"))
    assert "FAIL" in ok("test", t, code=1)


def test_transition_command(mix, tmp_path):
    mix.audio.save(tmp_path / "m.wav")
    mix.a.audio.save(tmp_path / "a.wav")
    mix.b.audio.save(tmp_path / "b.wav")
    d = json.loads(
        ok(
            "transition",
            tmp_path / "m.wav",
            "--start",
            mix.start,
            "--end",
            mix.end,
            "--track-a",
            tmp_path / "a.wav",
            "--track-b",
            tmp_path / "b.wav",
            "--b-at",
            f"{mix.b_mix_time}:0",
            "--beats",
            "onset",
            "--json",
        )
    )
    v = d["results"][0]["metrics"]["beat_alignment_error_ms"]["value"]
    assert v == pytest.approx(40, abs=5)


def test_transition_prints_where_it_looked(mix, tmp_path):
    mix.audio.save(tmp_path / "m.wav")
    out = ok("transition", tmp_path / "m.wav", "--start", 20, "--end", 24.5, "--beats", "onset")
    assert "transition  20.00-24.50 s" in out


def test_errors(files):
    r = run.invoke(app, ["analyze", str(files / "missing.wav")])
    assert r.exit_code != 0


def test_evaluator_list():
    names = {i["name"] for i in json.loads(ok("evaluators", "--json"))}
    assert {"levels", "rhythm", "transition", "tunejury"} <= names


def test_synth(tmp_path):
    ok("synth", tmp_path / "s", "--styles", "rock", "--seconds", 6)
    assert json.loads((tmp_path / "s" / "truth.json").read_text())["rock.wav"]["bpm"]


@pytest.mark.parametrize(
    "args",
    [
        ["synth", "out", "--styles", "nope"],
        ["synth", "out", "--transition", "house"],
        ["test", "bad.yaml"],
        ["analyze", "x.wav", "--config", "list.yaml"],
        ["validate-evaluators", "--suites", "foo", "--min-accuracy", "0.9"],
    ],
)
def test_wrong_input_exits_with_2(args, tmp_path, monkeypatch):
    from autotaste import cli

    monkeypatch.chdir(tmp_path)
    (tmp_path / "bad.yaml").write_text("a: [")
    (tmp_path / "list.yaml").write_text("- a\n")
    monkeypatch.setattr("sys.argv", ["music-eval", *args])
    with pytest.raises(SystemExit) as e:
        cli.main()
    assert e.value.code == 2


def test_folder_without_readable_audio(tmp_path):
    for n in "ab":
        (tmp_path / f"{n}.wav").write_bytes(b"x")
    r = CliRunner().invoke(app, ["analyze", str(tmp_path), "--html", str(tmp_path / "r.html")])
    assert r.exit_code == 1 and r.output.count("error:") == 2
    assert not (tmp_path / "r.html").exists()
