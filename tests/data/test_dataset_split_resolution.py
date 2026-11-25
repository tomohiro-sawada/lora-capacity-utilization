"""Dataset providers must never substitute the training split for an unknown one.

A requested split that the provider does not serve has to fail. Falling back to
``train`` would let a mistyped or unavailable held-out split be evaluated on
training data without any visible sign.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from data.datasets import (
    aya_dataset,
    gsm8k_dataset,
    wmt19_dataset,
)

from data.datasets.provenance import capture_hub_dataset_provenance

# Documented mapping from requested split name to the source split it reads.
DOCUMENTED_SPLITS = {
    gsm8k_dataset: {"train": "train", "test": "test", "validation": "test"},
    aya_dataset: {"train": "train", "test": "test", "validation": "test"},
    wmt19_dataset: {"train": "train", "validation": "validation"},
}
PROVIDERS = list(DOCUMENTED_SPLITS)
PROVIDER_IDS = [m.__name__.rsplit(".", 1)[-1] for m in PROVIDERS]

UNKNOWN_SPLITS = ["tset", "dev", "val", "Train", "new_train", ""]


@pytest.mark.parametrize("module", PROVIDERS, ids=PROVIDER_IDS)
def test_documented_split_names_resolve(module) -> None:
    for requested, source_split in DOCUMENTED_SPLITS[module].items():
        assert module._resolve_split(requested) == source_split


@pytest.mark.parametrize("split_name", UNKNOWN_SPLITS)
@pytest.mark.parametrize("module", PROVIDERS, ids=PROVIDER_IDS)
def test_unknown_split_name_raises(module, split_name: str) -> None:
    with pytest.raises(ValueError, match="split"):
        module._resolve_split(split_name)


def test_wmt19_has_no_test_split_to_fall_back_from() -> None:
    """``wmt/wmt19`` serves train and validation only; ``test`` must not read train."""
    with pytest.raises(ValueError, match="split"):
        wmt19_dataset._resolve_split("test")


@pytest.mark.parametrize(
    ("module", "make_source"),
    [
        (gsm8k_dataset, lambda: gsm8k_dataset.Gsm8kDocumentSource()),
        (wmt19_dataset, lambda: wmt19_dataset.Wmt19DocumentSource("cs-en")),
        (aya_dataset, lambda: aya_dataset.AyaLanguageDocumentSource("Hausa")),
    ],
    ids=["gsm8k", "wmt19", "aya"],
)
def test_unknown_split_never_reaches_the_loader(
    monkeypatch: pytest.MonkeyPatch, module, make_source
) -> None:
    """The paper's three sources fail before any data is requested."""
    requested_splits: list[object] = []

    def fake_load_dataset(*_args, **kwargs):
        requested_splits.append(kwargs.get("split"))
        return []

    monkeypatch.setattr(module, "load_dataset", fake_load_dataset)
    source = make_source()
    with pytest.raises(ValueError, match="split"):
        list(source.iter_serialized_documents("tset"))
    with pytest.raises(ValueError, match="split"):
        list(source.iter_segmented_documents("tset"))
    assert requested_splits == []


@pytest.mark.parametrize(
    ("module", "construct", "repo_id", "config_name", "expected_split"),
    [
        (
            gsm8k_dataset,
            gsm8k_dataset.Gsm8kDocumentSource,
            "openai/gsm8k",
            "main",
            "test",
        ),
        (
            wmt19_dataset,
            lambda **kw: wmt19_dataset.Wmt19DocumentSource("cs-en", **kw),
            "wmt/wmt19",
            "cs-en",
            "validation",
        ),
        (
            aya_dataset,
            lambda **kw: aya_dataset.AyaLanguageDocumentSource("Hausa", **kw),
            "CohereLabs/aya_dataset",
            "default",
            "test",
        ),
    ],
)
def test_pinned_provider_records_observed_evaluation_split(
    monkeypatch, module, construct, repo_id, config_name, expected_split
):
    revision = "a" * 40
    url = f"hf://datasets/{repo_id}@{revision}/data.parquet"

    class FakeDataset(list):
        info = SimpleNamespace(download_checksums={url: {}})
        _fingerprint = "test-fingerprint"
        num_rows = 0

    requests = []

    def fake_load(*args, **kwargs):
        requests.append((args, kwargs))
        return FakeDataset()

    monkeypatch.setattr(module, "load_dataset", fake_load)
    source = construct(revision=revision)
    records = []
    with capture_hub_dataset_provenance(records):
        assert list(source.iter_serialized_documents("validation")) == []
        assert list(source.iter_segmented_documents("validation")) == []
    assert len(requests) == 2
    assert all(args == (repo_id, config_name) for args, _ in requests)
    assert all(
        kw["revision"] == revision and kw["split"] == expected_split
        for _, kw in requests
    )
    assert len(records) == 1
    assert records[0]["requested_split"] == "validation"
    assert records[0]["source_split"] == expected_split
    assert records[0]["requested_revision"] == revision
    assert records[0]["resolved_revision"] == revision
    assert records[0]["fingerprint"] == "test-fingerprint"
    assert records[0]["revision_evidence"] == {url: revision}

    with pytest.raises(ValueError, match="loaded dataset identifies source revisions"):
        list(construct(revision="b" * 40).iter_segmented_documents("validation"))

    records.clear()
    monkeypatch.setattr(module, "load_dataset", lambda *args, **kw: [])
    with capture_hub_dataset_provenance(records):
        list(source.iter_segmented_documents("validation"))
    assert records[0]["requested_revision"] == revision
    assert records[0]["resolved_revision"] is None
    assert records[0]["revision_status"] == "unresolved"
