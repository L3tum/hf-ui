"""Arch #3 (themed review, Medium): the ModelSource discovery-side contract.

"Add a provider by implementing ModelSource" was false for anything
touching disk layout: discovery.py imported seven concrete HF/Civitai
functions and reconcile.py imported Civitai's model_dirname, so a third
source could never be listed, imported, or reconciled without editing
those modules. The hooks added to hf_ui/sources/base.py
(discover_roots / owns_dir_entry / is_tracked_dir / discover_row /
import_discovered / sweep_stale_temp_files + the DiscoverMeasure /
ImportServices bags) are the contract now, and these tests prove it
with a THIRD provider implemented in this file only — no hf_ui file
was touched to add it.

Also pinned here (the migration's compatibility surface):
  * discovery.ImportRefusal IS sources.base.ImportRefusal (identity, not
    a copy) — the class moved so provider modules never import their
    dispatcher (the reverse edge was the tangle), and every consumer
    binding (server.py, workflows.py, tests) keeps working;
  * the fake's import NEVER calls a concrete provider path — the
    dispatcher goes through the registered object's import_discovered
    only;
  * the compat shims stay intact (tests/api/test_poll_perf.py,
    tests/api/test_import_all.py, tests/unit/test_round12_pins.py,
    tests/unit/test_dest_dirs.py monkeypatch discovery.hf_* — those
    pins are green unchanged and are the real guarantee);
  * a static guard: discovery.py / reconcile.py contain no
    hf_ui.sources.huggingface / hf_ui.sources.civitai import node at
    ANY nesting level (ast.walk sees function-body imports too).

The five compat shims on discovery.py are deliberate and NOT asserted
away here: they exist only for the existing monkeypatch pins listed in
their comment block and retire together with those pins.
"""
import ast
import contextlib
import os

import pytest

from hf_ui import config, discovery, reconcile, sources
from hf_ui import state as state_mod
from hf_ui.sources import base as sources_base
from hf_ui.sources import civitai as civitai_mod
from hf_ui.sources import huggingface as hf_mod
from hf_ui.sources.base import ImportRefusal, ModelSource
from hf_ui.util import dir_size


class FakeSource(ModelSource):
    """A complete third provider written ONLY to this file.

    Everything hf_ui needs from a disk-layout provider: its roots, how
    it claims entries, how the tracked sets apply to it, its row shape,
    its import body, its temp-residue convention. Six abstract download
    methods + seven discovery hooks; nothing else.
    """

    PREFIX = "zz-"
    TMP_EXT = ".tmpdl"

    def __init__(self):
        self.sweeps = []  # every sweep_stale_temp_files() records arg

    # ---- the six abstract download-side methods (never exercised here)
    def resolve(self, name):
        raise ValueError("fake provider cannot resolve")

    def start_download(self, record, *, fresh=True):
        raise NotImplementedError

    def make_hot(self, record, *, hardlink=True):
        raise NotImplementedError

    def unhot(self, record):
        raise NotImplementedError

    def start_delete(self, record):
        raise NotImplementedError

    def record_size(self, record):
        return None

    # ---- the discovery-side contract (Arch #3)
    def discover_roots(self):
        return (os.path.join(config.MODEL_ROOT, "fakehub"),
                os.path.join(config.HOT_MODEL_ROOT, "fakehub"))

    def owns_dir_entry(self, name):
        return name.startswith(self.PREFIX)

    def is_tracked_dir(self, name, tracked):
        # fake record ids ARE their dir names; the ids view is the one
        # generic piece of the tracked bag every provider can use.
        return name in tracked.get("ids", ())

    def discover_row(self, name, *, cold_root, hot, measure):
        return {"source": "fakeprovider",
                "cache_dir": name,
                "model_dir": name,
                "size_bytes": measure.dir_size(os.path.join(cold_root, name)),
                "hot": hot}

    def import_discovered(self, *, source, repo_id, model_dir, services):
        model_dir = (model_dir or "").strip()
        cold = self.discover_roots()[0]
        bad = (not model_dir or "/" in model_dir
               or model_dir in (".", "..")
               or not os.path.isdir(os.path.join(cold, model_dir)))
        if bad:
            return None, None, ImportRefusal(
                "model_dir must be an existing directory directly under "
                "$MODEL_ROOT/fakehub", 400)
        if services.get_record(model_dir):
            return None, None, ImportRefusal(
                f"model already tracked: {model_dir}", 409)
        fields = {"id": model_dir, "source": "fakeprovider",
                  "name": model_dir, "status": "done",
                  "message": "imported (pre-existing model)"}
        return fields, f"Fake model dir: {model_dir}", None

    def sweep_stale_temp_files(self, records):
        self.sweeps.append(records)
        root = self.discover_roots()[0]
        if not os.path.isdir(root):
            return
        for entry in os.listdir(root):
            d = os.path.join(root, entry)
            if not os.path.isdir(d):
                continue
            for f in os.listdir(d):
                if f.endswith(self.TMP_EXT):
                    with contextlib.suppress(OSError):
                        os.unlink(os.path.join(d, f))


class MinSource(ModelSource):
    """The bare MINIMUM: only the six abstract methods. Everything the
    discovery contract adds must default to a NEUTRAL no-op — a minimal
    download-only provider must not change what discovery lists."""

    def resolve(self, name):
        raise ValueError("min provider cannot resolve")

    def start_download(self, record, *, fresh=True):
        raise NotImplementedError

    def make_hot(self, record, *, hardlink=True):
        raise NotImplementedError

    def unhot(self, record):
        raise NotImplementedError

    def start_delete(self, record):
        raise NotImplementedError

    def record_size(self, record):
        return None


def _boom_factory(label):
    calls = []

    def _boom(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError(
            f"discovery/reconcile reached a concrete provider path: {label}")

    return _boom, calls


def _seed_fake_dir(name, nbytes=16):
    d = os.path.join(config.MODEL_ROOT, "fakehub", name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "weights.fakebin"), "wb") as f:
        f.write(b"z" * nbytes)
    return d


# ---------------------------------------------------------------------------
# 1. refusal type identity
# ---------------------------------------------------------------------------

def test_import_refusal_is_the_base_class_not_a_copy():
    assert discovery.ImportRefusal is sources_base.ImportRefusal
    r = discovery.ImportRefusal("reason", 409)
    assert (r.reason, r.status_code) == ("reason", 409)


# ---------------------------------------------------------------------------
# 2. listing: the fake is listed through the registry, in order
# ---------------------------------------------------------------------------

def test_third_provider_listed_by_registry_scan(fake_registered):
    fake, boom_calls = fake_registered
    # poison the import hooks: LISTING must not reach them (neither the
    # fake's nor Civitai's — listing runs roots/owns/is_tracked/row only).
    _seed_fake_dir("zz-11")
    civ_cold = os.path.join(config.CIVITAI_DIR_COLD, "42-mix")
    os.makedirs(civ_cold, exist_ok=True)
    open(os.path.join(civ_cold, "v.safetensors"), "wb").close()
    dest = os.path.join(config.MODEL_ROOT, "gguf-drop")
    os.makedirs(dest, exist_ok=True)
    open(os.path.join(dest, "m.safetensors"), "wb").close()

    rows = discovery.discover_untracked(set(), set(), set(), set())
    fake_rows = [r for r in rows if r["source"] == "fakeprovider"]
    assert [r["cache_dir"] for r in fake_rows] == ["zz-11"]
    row = fake_rows[0]
    assert row["model_dir"] == "zz-11" and "repo_id" not in row
    assert row["size_bytes"] == dir_size(os.path.join(
        config.MODEL_ROOT, "fakehub", "zz-11"))
    assert row["hot"] is False

    # Registry order (huggingface, civitai.com, civitai.red, fake) is the
    # row order — Civitai rows land before the fake's, the destination-dir
    # row stays last.
    sources_in_order = [r["source"] for r in rows]
    civ_i = sources_in_order.index("civitai.com")
    fake_i = sources_in_order.index("fakeprovider")
    dest_i = sources_in_order.index("huggingface")  # dest rows are HF rows
    assert civ_i < fake_i < dest_i

    # tracked filtering through the fake's OWN is_tracked_dir (R10-H1
    # shape: matching by record id):
    rec = state_mod.new_record(id="zz-11", source="fakeprovider",
                               name="zz-11", status="done")
    state_mod.store().upsert(rec)
    rows2 = discovery.discover_untracked(set(), set(), {"zz-11"}, set())
    assert not [r for r in rows2 if r["source"] == "fakeprovider"]
    # ...and the fake's temp residue is NOT touched by listing (that is
    # reconcile's hook):
    tmp = os.path.join(config.MODEL_ROOT, "fakehub", "zz-11", "x.tmpdl")
    open(tmp, "wb").close()
    discovery.invalidate_discover_listing()
    discovery.discover_untracked(set(), set(), set(), set())
    assert os.path.isfile(tmp)
    assert boom_calls == []  # no import hook fired during listing


# ---------------------------------------------------------------------------
# 3. import: import_one adopts the fake's dir with zero concrete calls
# ---------------------------------------------------------------------------

def test_import_one_adopts_third_provider_dir_through_the_abc(
        fake_registered):
    fake, boom_calls = fake_registered
    d = _seed_fake_dir("zz-11")

    st = state_mod.store()
    rec, refusal = discovery.import_one(st, "fakeprovider",
                                        model_dir="zz-11")
    assert refusal is None
    assert rec["id"] == "zz-11" and rec["source"] == "fakeprovider"
    assert rec["status"] == "done"
    assert rec["message"] == "imported (pre-existing model)"
    assert st.get("zz-11") is rec or st.get("zz-11")["id"] == "zz-11"
    # settle semantics: the discovery caches were invalidated (a re-list
    # must NOT see it, even with the listing cache primed).
    rows = discovery.discover_untracked(set(), set(), {"zz-11"}, set())
    assert not [r for r in rows if r["cache_dir"] == "zz-11"]

    # the whole import ran WITHOUT touching a concrete provider path:
    assert boom_calls == []

    # refusals come back as base.ImportRefusal with the hook's codes:
    _rec, refusal = discovery.import_one(st, "fakeprovider",
                                         model_dir="zz-11")
    assert isinstance(refusal, ImportRefusal)
    assert refusal.status_code == 409
    assert refusal.reason == "model already tracked: zz-11"

    _rec, refusal = discovery.import_one(st, "fakeprovider",
                                         model_dir="no/such")
    assert refusal.status_code == 400
    _rec, refusal = discovery.import_one(st, "fakeprovider")
    assert refusal.status_code == 400  # hook: no dir, nothing to adopt

    # the dispatcher still refuses UNKNOWN sources exactly as before
    # (no source-file branch needed the fake):
    _rec, refusal = discovery.import_one(st, "nosuchsource",
                                         model_dir="whatever")
    assert (refusal.status_code, refusal.reason) == (
        400, "cannot import source: nosuchsource")
    assert st.get("whatever") is None
    assert os.path.isdir(d)  # refusals never delete provider data


# ---------------------------------------------------------------------------
# 4. reconciliation: startup covers the fake through its hook only
# ---------------------------------------------------------------------------

def test_startup_reconciliation_covers_third_provider(fake_registered,
                                                      monkeypatch):
    fake, boom_calls = fake_registered
    st = state_mod.store()
    st.upsert(state_mod.new_record(id="zz-stuck", source="fakeprovider",
                                   name="zz-stuck", status="downloading",
                                   message="downloading"))
    d = _seed_fake_dir("zz-x")
    residue = os.path.join(d, "partial.tmpdl")
    open(residue, "wb").close()

    # The pre-Arch #3 weld: reconcile.py imported model_dirname from
    # sources/civitai.py. Its hook may still run legitimately (the
    # registry sweeps Civitai too), but THIS test's records carry no
    # Civitai fields, so reaching the function proves a re-weld.
    _boom, dirname_calls = _boom_factory("sources.civitai.model_dirname")
    monkeypatch.setattr(civitai_mod, "model_dirname", _boom)
    reconcile.run_startup_reconciliation()

    # generic busy-record recovery covers the fake (it never needed
    # provider code — but pin it: a fake record must settle too)
    rec = st.get("zz-stuck")
    assert rec["status"] == "error"
    # the fake's residue is gone, swept BY the fake's hook, and the hook
    # got the records dict as a parameter (no state-singleton reach-in).
    assert not os.path.exists(residue)
    assert len(fake.sweeps) == 1
    assert "zz-stuck" in fake.sweeps[0]
    # and discovery/reconcile never reached the concrete path:
    assert dirname_calls == []
    assert boom_calls == []


# ---------------------------------------------------------------------------
# 5. defaults are neutral for a download-only provider
# ---------------------------------------------------------------------------

def test_minimal_provider_defaults_change_nothing():
    base_rows = discovery.discover_untracked(set(), set(), set(), set())
    min_src = MinSource()
    # instantiable: the ABC's NEW hooks are all concrete-defaulted; only
    # the six download-side methods had to be written.
    assert min_src.discover_roots() is None
    assert min_src.owns_dir_entry("anything") is False
    assert min_src.is_tracked_dir("x", {"ids": {"x"}}) is False
    assert min_src.hot_size({}) == 0
    _fields, _label, refusal = min_src.import_discovered(
        source="min", repo_id=None, model_dir=None,
        services=sources_base.ImportServices(get_record=lambda i: None,
                                             head_commit_at_dir=lambda d: None))
    assert refusal.reason == "cannot import source: min"
    assert refusal.status_code == 400
    min_src.sweep_stale_temp_files({})  # no-op, must not raise

    sources.SOURCES["minprovider"] = min_src
    try:
        assert discovery.discover_untracked(set(), set(), set(),
                                            set()) == base_rows
    finally:
        del sources.SOURCES["minprovider"]


# ---------------------------------------------------------------------------
# 6. static guard: no concrete-module imports left in the dispatcher
# ---------------------------------------------------------------------------

def _module_import_modules(path):
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=str(path))
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mods.add(node.module or "")
        elif isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
    return mods


@pytest.mark.parametrize("rel", ["hf_ui/discovery.py", "hf_ui/reconcile.py"])
def test_dispatcher_modules_never_import_concrete_providers(rel):
    import hf_ui

    path = os.path.join(os.path.dirname(os.path.abspath(hf_ui.__file__)),
                        os.path.basename(rel))
    mods = _module_import_modules(path)
    assert not {m for m in mods
                if m.endswith("sources.civitai")
                or m.endswith("sources.huggingface")}, (
        f"{rel} imports a concrete provider: {sorted(mods)}")


# ---------------------------------------------------------------------------
# fixture: register the fake + poison the concrete import hooks
# ---------------------------------------------------------------------------

@pytest.fixture
def fake_registered(monkeypatch):
    fake = FakeSource()
    monkeypatch.setitem(sources.SOURCES, "fakeprovider", fake)
    # Importing a fake dir must never walk INTO a concrete provider's
    # import hook (the hooks are what the old seven imports implemented;
    # listing hooks stay live — the fake shares the scan with them in
    # test 2). The poison records every call and blows up.
    _hf_boom, hf_calls = _boom_factory("HuggingFaceSource.import_discovered")
    _cv_boom, cv_calls = _boom_factory("CivitaiSource.import_discovered")
    monkeypatch.setattr(hf_mod.HuggingFaceSource, "import_discovered",
                        _hf_boom)
    monkeypatch.setattr(civitai_mod.CivitaiSource, "import_discovered",
                        _cv_boom)
    yield fake, hf_calls + cv_calls
