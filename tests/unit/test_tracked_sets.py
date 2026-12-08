"""discovery.tracked_sets() — the documented single owner of the
tracked-set derivation (record ids / HF repo_ids / Civitai model
dirs) every discover_untracked() call site feeds from the
st.models(strip_files=True) view (themed review, Arch Minor-6).

Direct unit pin (themed review, Tests m6): the derivation was
previously exercised only INDIRECTLY through the discover/import
paths; this file pins the three set comprehensions against records
with all the key shapes plus the empty-records case."""
from hf_ui import discovery


def test_tracked_sets_derives_all_three_sets():
    records = {
        "org--a": {
            "id": "org--a",
            "source": "huggingface",
            "repo_id": "org/a",
        },
        "org--b": {
            "id": "org--b",
            "source": "huggingface",
            "repo_id": "org/b",
            "civitai_dir": None,   # HF records carry no civitai_dir
        },
        "civitai-7-slug": {
            "id": "civitai-7-slug",
            "source": "civitai.com",
            "civitai_model_id": 7,
            "civitai_dir": "7-slug",
        },
        "civitai-8-slug2": {
            "id": "civitai-8-slug2",
            "source": "civitai.red",
            "civitai_model_id": 8,
            "civitai_dir": "8-slug2",
        },
    }
    sets = discovery.tracked_sets(records)
    assert sets["ids"] == {"org--a", "org--b", "civitai-7-slug",
                          "civitai-8-slug2"}
    assert sets["repo_ids"] == {"org/a", "org/b"}
    assert sets["civitai_dirs"] == {"7-slug", "8-slug2"}


def test_tracked_sets_skips_records_missing_optional_keys():
    """A record lacking repo_id/civitai_dir (or even the id key)
    contributes to none of the sets it lacks — the derivations are
    .get()-guarded (hand-edited state.json shapes)."""
    records = {
        "no-id-key": {"source": "huggingface"},        # no id key at all
        "org--c": {"id": "org--c", "source": "huggingface"},   # no repo_id
    }
    sets = discovery.tracked_sets(records)
    assert sets["ids"] == {"org--c"}
    assert sets["repo_ids"] == set()
    assert sets["civitai_dirs"] == set()


def test_tracked_sets_empty_records():
    sets = discovery.tracked_sets({})
    assert sets["ids"] == set()
    assert sets["repo_ids"] == set()
    assert sets["civitai_dirs"] == set()
