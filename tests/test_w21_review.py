import hashlib
import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest


spec = spec_from_file_location("w21_review", Path(__file__).resolve().parents[1] / "scripts/w21_review.py")
review = module_from_spec(spec)
spec.loader.exec_module(review)


def put(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


@pytest.fixture
def pilot(tmp_path):
    pids = ["P001", "P002", "P003"]
    packets = [dict(pid=pid, qa_id="internal-" + pid, type=t,
                    states=[dict(k=1, state_id=40), dict(k=2, state_id=90)])
               for pid, t in zip(pids, ["T1", "T2", "T2"])]
    put(tmp_path / "packets.json", packets)
    put(tmp_path / "auto_labels.json", {p["qa_id"]: {"accepted_states": [90]} for p in packets})

    def export(name, assignments):
        answers = {pid: dict(legible_states=ks, none_legible=not ks,
                             multi_state="yes" if pid == "P002" else "no", one_slide="yes",
                             key_ok="unsure" if pid == "P003" else "yes",
                             note="private comment", text_only="no",
                             saved_at="2026-11-26T10:00:00Z", text_only_saved_at="2026-11-26T10:01:00Z")
                   for pid, ks in assignments.items()}
        return put(tmp_path / f"{name}.json", dict(pseudonym=name, form_version=2, answers=answers,
                                                   exported_at="2026-11-26T10:02:00Z"))

    files = [export("H1", dict(zip(pids, [[1, 2], [1], [2]]))),
             export("H2", dict(zip(pids, [[2], [1], []])))]
    return tmp_path, tmp_path / "report.json", files, export


def test_ingest(pilot):
    folder, path, files, _ = pilot
    report = review.ingest(folder, path, files)
    assert report == review.read(path)
    assert "private comment" not in path.read_text() and "internal-" not in path.read_text()
    one, two, three = report["questions"]
    assert one["agreement"]["legible_states"] and one["jaccard"] == 0.5
    assert one["human"]["state_ids"] == [90]
    assert two["human"]["state_ids"] == [40]
    assert three["human"] is None
    assert review.read(folder / "disagreements.json") == ["P003"]
    stats = report["summary"]["overall"]
    assert stats["reviewer_agreement"]["count"] == 2
    assert stats["multi_state_agreement"]["cohens_kappa"] == 1
    metric = stats["human_automatic_disagreement"]
    assert (metric["count"], metric["n"], metric["percent"]) == (1, 2, 50)
    assert metric["wilson95_percent"] == pytest.approx([9.4531, 90.5469], abs=0.001)
    assert stats["fix_labels_over_15_percent"] is None
    records = review.read(folder / "answers/receipts.json")
    receipt = records["H1"][0]
    assert receipt["sha256"] == hashlib.sha256(files[0].read_bytes()).hexdigest()
    assert (folder / "answers" / receipt["file"]).read_bytes() == files[0].read_bytes()
    review.ingest(folder, path, files)                          # the same files again: no second receipt
    assert review.read(folder / "answers/receipts.json") == records
    changed = json.loads(files[0].read_text())
    changed["answers"]["P001"]["legible_states"] = [1]
    put(files[0], changed)                                      # a changed file of a known reviewer is refused
    with pytest.raises(ValueError, match="already received"):
        review.ingest(folder, path, files)
    assert review.read(folder / "answers/receipts.json") == records


def test_tiebreak_arrives_later_without_replace(pilot):
    folder, path, files, export = pilot
    review.ingest(folder, path, files)
    report = review.ingest(folder, path, files, export("H3", {"P003": [1]}))
    assert report["questions"][2]["human"]["state_ids"] == [40]
    assert len(review.read(folder / "answers/receipts.json")["H1"]) == 1


def test_both_none_legible_is_agreement(pilot):
    folder, path, _, export = pilot
    pids = ["P001", "P002", "P003"]
    files = [export(n, dict(zip(pids, [[2], [1], []]))) for n in ("H1", "H2")]
    row = review.ingest(folder, path, files)["questions"][2]
    assert row["agreement"]["legible_states"] and row["human"]["state_ids"] == []
    assert row["human"]["automatic_agreement"] is False


def test_tiebreak_and_replace(pilot):
    folder, path, files, export = pilot
    review.ingest(folder, path, files)
    tie = export("H3", {"P003": [1]})
    report = review.ingest(folder, path, files, tie, replace=True)
    assert report["questions"][2]["human"]["state_ids"] == [40]
    stats = report["summary"]["overall"]
    assert stats["human_automatic_disagreement"]["count"] == 2
    assert stats["fix_labels_over_15_percent"] and stats["m5_at_least_10_percent"]
    assert report["summary"]["by_type"]["T2"]["human_automatic_disagreement"]["percent"] == 100


def test_categorical_dispute_needs_complete_tiebreak(pilot):
    folder, path, files, export = pilot
    second = review.read(files[1])
    second["answers"]["P001"]["key_ok"] = "no"
    put(files[1], second)
    with pytest.raises(ValueError, match="P001"):
        review.ingest(folder, path, files, export("H3", {"P003": []}))
    assert not path.exists()
