"""Unit tests for ``scripts/data/export_olmo_mix_reference_slices.py`` helpers."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


def _load_export_module():
    root = Path(__file__).resolve().parents[2]
    path = root / "scripts" / "data" / "export_olmo_mix_reference_slices.py"
    spec = importlib.util.spec_from_file_location(
        "export_olmo_mix_reference_slices", path
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_detect_text_field_explicit() -> None:
    mod = _load_export_module()
    assert mod._detect_text_field({"text": "a", "foo": "b"}, "foo") == "foo"


def test_detect_text_field_auto_prefers_text() -> None:
    mod = _load_export_module()
    assert mod._detect_text_field({"text": "hello", "content": "x"}, None) == "text"


def test_detect_text_field_auto_falls_back_to_content() -> None:
    mod = _load_export_module()
    assert mod._detect_text_field({"content": "only"}, None) == "content"


def test_row_to_jsonl_obj() -> None:
    mod = _load_export_module()
    out = mod._row_to_jsonl_obj({"text": "  hi  "}, "text")
    assert out == {"text": "  hi  "}


def test_atomic_write_jsonl_roundtrip(tmp_path: Path) -> None:
    mod = _load_export_module()
    out_path = tmp_path / "out.jsonl"
    n, sha256 = mod._atomic_write_jsonl(
        rows=[{"text": "a"}, {"text": "b"}],
        out_path=out_path,
        tmp_dir=tmp_path,
    )
    assert n == 2
    assert sha256 == hashlib.sha256(out_path.read_bytes()).hexdigest()
    lines = out_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0]) == {"text": "a"}


def _set_export_args(monkeypatch, out_dir: Path, *options: str) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "export_olmo_mix_reference_slices.py",
            "--out-dir",
            str(out_dir),
            "--num-documents",
            "2",
            *options,
        ],
    )


@pytest.mark.parametrize(
    "existing",
    [
        "olmo_mix_1124_wiki_train_n2_seed0.jsonl",
        "olmo_mix_1124_starcoder_train_n2_seed0.jsonl",
        "olmo_mix_1124_starcoder_train_n2_seed0.jsonl.metadata.json",
        "olmo_mix_export_summary_seed0.json",
    ],
)
def test_collision_refuses_whole_export_before_hub_lookup(
    monkeypatch, tmp_path: Path, existing: str
) -> None:
    mod = _load_export_module()
    _set_export_args(monkeypatch, tmp_path)
    target = tmp_path / existing
    target.write_bytes(b"retained bytes")
    monkeypatch.setattr(mod, "HfApi", lambda: pytest.fail("unexpected Hub lookup"))

    with pytest.raises(SystemExit, match="Export target already exists"):
        mod.main()

    assert list(tmp_path.iterdir()) == [target]
    assert target.read_bytes() == b"retained bytes"


def test_collision_refuses_dangling_symlink(monkeypatch, tmp_path: Path) -> None:
    mod = _load_export_module()
    _set_export_args(monkeypatch, tmp_path)
    missing = tmp_path / "absent"
    target = tmp_path / "olmo_mix_1124_starcoder_train_n2_seed0.jsonl"
    target.symlink_to(missing)
    monkeypatch.setattr(mod, "HfApi", lambda: pytest.fail("unexpected Hub lookup"))

    with pytest.raises(SystemExit, match="Export target already exists"):
        mod.main()

    assert target.readlink() == missing
    assert not missing.exists()


@pytest.mark.parametrize(
    ("options", "error"),
    [
        (["--subsets", "WIKI", "wiki"], "same output path"),
        (["--subsets", "x/y", "x_y"], "same output path"),
        (["--split", "train/../../nested"], "single filename"),
        (["--split", r"train\nested"], "single filename"),
    ],
)
def test_invalid_output_paths_fail_before_hub_lookup(
    monkeypatch, tmp_path: Path, options: list[str], error: str
) -> None:
    mod = _load_export_module()
    _set_export_args(monkeypatch, tmp_path, *options)
    monkeypatch.setattr(mod, "HfApi", lambda: pytest.fail("unexpected Hub lookup"))

    with pytest.raises(SystemExit, match=error):
        mod.main()

    assert list(tmp_path.iterdir()) == []


def test_target_created_while_writing_is_preserved(tmp_path: Path) -> None:
    mod = _load_export_module()
    out_path = tmp_path / "out.jsonl"

    def rows():
        yield {"text": "new"}
        out_path.write_bytes(b"concurrent output")

    with pytest.raises(FileExistsError):
        mod._atomic_write_jsonl(rows=rows(), out_path=out_path, tmp_dir=tmp_path)

    assert out_path.read_bytes() == b"concurrent output"
    assert list(tmp_path.iterdir()) == [out_path]


def test_empty_selection_leaves_no_output_file(tmp_path: Path) -> None:
    mod = _load_export_module()
    with pytest.raises(RuntimeError, match="No rows streamed"):
        mod._atomic_write_jsonl(
            rows=[], out_path=tmp_path / "out.jsonl", tmp_dir=tmp_path
        )
    assert list(tmp_path.iterdir()) == []


def test_exports_pin_source_and_record_deterministic_bytes(
    monkeypatch, tmp_path: Path
) -> None:
    mod = _load_export_module()
    repo = "allenai/olmo-mix-1124"
    commit = "c" * 40
    remote_calls = []

    class MockStream:
        def __init__(self, subset: str):
            self.rows = [
                {"content": f"  {subset} é\nfirst  "},
                {"content": f"{subset} second"},
                {"content": f"{subset} third"},
            ][: 3 if subset == "wiki" else 1]

        def shuffle(self, *, seed, buffer_size):
            assert (seed, buffer_size) == (9, 11)
            random.Random(seed).shuffle(self.rows)
            return self

        def take(self, count):
            assert count == 2
            return self.rows[:count]

    def dataset_info(repo_id, *, revision):
        remote_calls.append(("resolve", repo_id, revision))
        return SimpleNamespace(sha=commit)

    def make_builder(repo_id, subset, *, revision, cache_dir):
        remote_calls.append(("load", repo_id, subset, revision, cache_dir))

        def as_streaming_dataset(*, split):
            assert split == "validation"
            return MockStream(subset)

        return SimpleNamespace(
            base_path=f"https://huggingface.co/datasets/{repo}/resolve/{commit}",
            config=SimpleNamespace(
                data_files={
                    "validation": [f"hf://datasets/{repo}@{commit}/{subset}.parquet"],
                }
            ),
            as_streaming_dataset=as_streaming_dataset,
        )

    monkeypatch.setattr(
        mod, "HfApi", lambda: SimpleNamespace(dataset_info=dataset_info)
    )
    monkeypatch.setattr(mod, "load_dataset_builder", make_builder)
    monkeypatch.setattr(mod, "version", lambda package: f"mock-{package}")
    options = [
        "--revision",
        "release-tag",
        "--split",
        "validation",
        "--seed",
        "9",
        "--shuffle-buffer-size",
        "11",
        "--cache-dir",
        str(tmp_path / "cache"),
    ]

    first, second = tmp_path / "first", tmp_path / "second"
    staging = tmp_path / "staging"
    for out_dir in (first, second):
        _set_export_args(monkeypatch, out_dir, *options, "--tmp-dir", str(staging))
        assert mod.main() == 0

    assert list(staging.iterdir()) == []
    assert (
        remote_calls
        == [
            ("resolve", repo, "release-tag"),
            ("load", repo, "wiki", commit, str(tmp_path / "cache")),
            ("load", repo, "starcoder", commit, str(tmp_path / "cache")),
        ]
        * 2
    )

    for directory in (first, second):
        summary_path = directory / "olmo_mix_export_summary_seed9.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        assert summary["subsets"] == ["wiki", "starcoder"]
        assert summary["num_documents"] == 2
        for subset, count in [("wiki", 2), ("starcoder", 1)]:
            name = f"olmo_mix_1124_{subset}_validation_n2_seed9.jsonl"
            path = directory / name
            data = path.read_bytes()
            assert data == (first / name).read_bytes()
            assert len(data.splitlines()) == count
            assert all(set(json.loads(row)) == {"text"} for row in data.splitlines())
            sidecar = directory / f"{name}.metadata.json"
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
            assert metadata in summary["exports"]
            assert metadata == {
                "repo_id": repo,
                "requested_revision": "release-tag",
                "resolved_revision": commit,
                "subset": subset,
                "split": "validation",
                "seed": 9,
                "shuffle_buffer_size": 11,
                "selection": "streaming_shuffle_then_take",
                "num_documents_requested": 2,
                "num_documents_written": count,
                "text_field_used": "content",
                "jsonl_path": str(path),
                "jsonl_sha256": hashlib.sha256(data).hexdigest(),
                "versions": {
                    "python": mod.platform.python_version(),
                    "datasets": "mock-datasets",
                    "huggingface_hub": "mock-huggingface_hub",
                    "numpy": "mock-numpy",
                    "pyarrow": "mock-pyarrow",
                },
            }

    assert (
        first / "olmo_mix_1124_starcoder_validation_n2_seed9.jsonl"
    ).read_bytes() == ('{"text": "  starcoder é\\nfirst  "}\n'.encode())


def test_builder_without_resolved_pin_is_rejected(monkeypatch, tmp_path: Path) -> None:
    mod = _load_export_module()
    _set_export_args(monkeypatch, tmp_path)
    monkeypatch.setattr(
        mod,
        "HfApi",
        lambda: SimpleNamespace(
            dataset_info=lambda *args, **kw: SimpleNamespace(sha="a" * 40)
        ),
    )
    monkeypatch.setattr(
        mod,
        "load_dataset_builder",
        lambda *args, **kw: SimpleNamespace(
            base_path="/unverified/cache",
            as_streaming_dataset=lambda **kw: pytest.fail("unexpected streaming"),
        ),
    )

    with pytest.raises(RuntimeError, match="Could not verify"):
        mod.main()

    assert list(tmp_path.iterdir()) == []


def test_export_rejects_shard_outside_the_resolved_commit(
    monkeypatch, tmp_path: Path
) -> None:
    mod = _load_export_module()
    repo, commit, other_commit = "allenai/olmo-mix-1124", "c" * 40, "d" * 40
    _set_export_args(monkeypatch, tmp_path, "--subsets", "wiki")
    monkeypatch.setattr(
        mod,
        "HfApi",
        lambda: SimpleNamespace(
            dataset_info=lambda *a, **kw: SimpleNamespace(sha=commit)
        ),
    )
    monkeypatch.setattr(
        mod,
        "load_dataset_builder",
        lambda *a, **kw: SimpleNamespace(
            base_path=f"https://huggingface.co/datasets/{repo}/resolve/{commit}",
            config=SimpleNamespace(
                data_files={
                    "train": [f"hf://datasets/{repo}@{other_commit}/wiki.parquet"],
                }
            ),
            as_streaming_dataset=lambda **kwargs: pytest.fail(
                "streamed a mismatched shard"
            ),
        ),
    )
    with pytest.raises(RuntimeError, match="Could not verify the shards"):
        mod.main()
    assert list(tmp_path.iterdir()) == []
