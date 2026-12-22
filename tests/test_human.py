import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest
import yaml

from autotaste import Audio, dsp
from autotaste.dataset import benchmark, load_manifest
from autotaste.human.server import serve
from autotaste.human.session import (
    analyze,
    export_parquet,
    load_study,
    order_for,
    read_ratings,
)
from conftest import fixture


@pytest.fixture
def study(tmp_path):
    pairs = []
    for i in range(6):
        a = fixture("rock", i % 2, 6.0).audio
        clean, bad = tmp_path / f"clean{i}.wav", tmp_path / f"clipped{i}.wav"
        Audio(a.samples * (1 - i / 100), a.sr).save(clean)
        Audio(np.clip(a.samples * (4 + i), -1, 1), a.sr).save(bad)
        x, y = (clean, bad) if i % 2 else (bad, clean)
        pairs.append({"id": f"p{i}", "a": x.name, "b": y.name, "track": f"t{i}"})
    (tmp_path / "study.yaml").write_text(yaml.safe_dump({"name": "clip", "pairs": pairs}))
    return tmp_path


@pytest.fixture
def server(study):
    box, up = {}, threading.Event()

    def ready(s):
        box["s"] = s
        up.set()

    t = threading.Thread(
        target=serve,
        args=(
            load_study(study / "study.yaml"),
            study,
            study / "ratings.jsonl",
            "127.0.0.1",
            0,
            ready,
        ),
    )
    t.start()
    assert up.wait(60)
    yield f"http://127.0.0.1:{box['s'].server_address[1]}"
    box["s"].shutdown()
    t.join()


def post(url, body, kind="application/json"):
    r = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": kind})
    with urllib.request.urlopen(r) as f:
        return json.load(f)


def get(url, **headers):
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers)) as f:
        return f.status, f.read()


def test_session_round_trip(server, study):
    s = post(server + "/api/start", {})
    text = json.dumps(s)
    assert "clipped" not in text and "clean" not in text and '"p0"' not in text
    order = order_for(load_study(study / "study.yaml"), s["rater"])
    scores = [dict.fromkeys(s["scales"], 4), dict.fromkeys(s["scales"], 2)]
    post(
        server + "/api/rate",
        {
            "rater": s["rater"],
            "trial": 0,
            "preference": "1",
            "scores": scores,
            "problems": [[], [1.234]],
        },
    )
    (row,) = read_ratings(study / "ratings.jsonl")
    pair, a_first = order[0]
    assert row.pair == pair.id and row.a_shown_first == a_first
    assert row.preference == ("a" if a_first else "b")
    assert (row.scores_b if a_first else row.scores_a)["overall_quality"] == 2
    assert (row.problems_b if a_first else row.problems_a) == [1.23]


def test_clips_are_loudness_matched_and_seekable(server, tmp_path):
    s = post(server + "/api/start", {})
    level = []
    for k, clip in enumerate(s["trials"][0]["clips"]):
        code, raw = get(server + clip)
        (tmp_path / f"c{k}.wav").write_bytes(raw)
        level.append(dsp.integrated_loudness(Audio.load(tmp_path / f"c{k}.wav")))
        code, part = get(server + clip, Range="bytes=100-199")
        assert code == 206 and part == raw[100:200]
    assert level[0] == pytest.approx(level[1], abs=0.1)


@pytest.mark.parametrize(
    "path,body,kind",
    [
        ("/api/rate", {"rater": "x", "trial": 0, "preference": "1"}, "application/json"),
        ("/api/rate", [], "application/json"),
        ("/api/start", {}, "text/plain"),
    ],
)
def test_bad_requests(server, path, body, kind):
    with pytest.raises(urllib.error.HTTPError) as e:
        post(server + path, body, kind)
    assert e.value.code == 400


def test_unknown_paths(server):
    for path in ("/clip/../study.yaml", "/study.yaml", "/clip/x.wav"):
        with pytest.raises(urllib.error.HTTPError) as e:
            get(server + path)
        assert e.value.code == 404


def fake_ratings(study, raters=4):
    s = load_study(study / "study.yaml")
    rows = []
    for r in range(raters):
        for p in s.pairs:
            good = "a" if p.a.startswith("clean") else "b"
            rows.append(
                {
                    "study": "clip",
                    "rater": f"r{r}",
                    "pair": p.id,
                    "a_shown_first": r % 2 == 0,
                    "preference": good,
                    "created": "2026-01-01T00:00:00+00:00",
                    "scores_a": {"overall_quality": 5 if good == "a" else 1},
                    "scores_b": {"overall_quality": 5 if good == "b" else 1},
                }
            )
    path = study / "r.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return s, read_ratings(path)


def test_agreement(study):
    s, ratings = fake_ratings(study)
    r = analyze(s, ratings, study, ["defects"])
    assert r["inter_rater"]["preference"] == pytest.approx(1)
    clip = next(m for m in r["metrics"] if m["metric"] == "clipped_samples_pct")
    assert clip["pairwise_accuracy"] == 1
    assert r["scales"]["overall_quality"][0]["spearman"] > 0.8


def test_parquet(study, tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    _, ratings = fake_ratings(study)
    export_parquet(ratings, tmp_path / "r.parquet")
    assert pq.read_table(tmp_path / "r.parquet").num_rows == len(ratings)


def test_dataset_benchmark(study):
    lines = [
        {
            "audio_a": f"clean{i}.wav",
            "audio_b": f"clipped{i}.wav",
            "preference": "a",
            "genre": "rock",
            "artist": f"x{i}",
        }
        for i in range(6)
    ]
    (study / "manifest.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    r = benchmark(study, ["defects"])
    row = next(m for m in r["metrics"] if m["metric"] == "clipped_samples_pct")
    assert row["pairwise_accuracy"] == 1 and row["n_pairs"] == 6
    assert row["pairwise_by_genre"]["rock"]["n"] == 6


def test_manifest_errors_name_the_line(tmp_path):
    (tmp_path / "manifest.jsonl").write_text(
        '{"audio": "x.wav", "rating": 1}\n{"audio": "y.wav"}\n'
    )
    with pytest.raises(ValueError, match=":2:"):
        load_manifest(tmp_path)


def test_ratings_of_another_study_are_ignored(study):
    s = load_study(study / "study.yaml")
    row = {"rater": "r", "pair": "p0", "a_shown_first": True, "preference": "a", "created": "x"}
    lines = [json.dumps(row | {"study": n, "rater": n}) for n in ("clip", "other")]
    (study / "r.jsonl").write_text("\n".join(lines))
    r = analyze(s, read_ratings(study / "r.jsonl"), study, ["levels"])
    assert r["raters"] == r["ratings"] == 1


def test_requests_for_another_host_are_refused(server):
    with pytest.raises(urllib.error.HTTPError) as e:
        get(server + "/", Host="evil.example")
    assert e.value.code == 403


def test_problem_time_must_be_finite(server):
    s = post(server + "/api/start", {})
    body = {"rater": s["rater"], "trial": 0, "preference": "1", "problems": [[float("nan")], []]}
    with pytest.raises(urllib.error.HTTPError) as e:
        post(server + "/api/rate", body)
    assert e.value.code == 400
