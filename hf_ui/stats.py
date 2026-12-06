"""Size computation + update-check dispatch.

Round-13 split (Arch H-3): the four responsibilities this module used
to carry now live in focused modules —

- ``sizes.py``         measurement dispatch (record_size / hot_size) +
                       poll-path TTL caches (poll_record_size /
                       poll_hot_size) + the shared measurement-result
                       TTL machinery (_discover_cache + _ttl_lookup /
                       _ttl_store)
- ``discovery.py``     discover-path TTL caches (discover_repo_size /
                       discover_dir_size / discover_listing /
                       discover_head_commit), next to their only caller
                       (discover_untracked)
- ``update_checks.py`` update-check logic (check_record + the
                       CHECK_INTERVAL_SECONDS throttle)

This module remains a re-export façade so existing import sites
(routes, tests) keep working unchanged — the same precedent as the
Arch Major-1 re-export from stats.py. New code should import from the
owning module.

.. note::
   Round-13 H-2 (Security LOW-1 / Ponytail S1): the _ttl_lookup() miss
   answer is now the _TTL_MISS sentinel instead of None, so a cached
   None answer (an unmeasurable size, an absent HEAD) stays cached
   instead of being recomputed — and hf_repo_size's 'not a git sha'
   warning re-logged — on every 5-15 s UI poll, forever. The value
   sentinels that worked around this (_SIZE_UNMEASURABLE / _HEAD_MISS)
   and the _POLL_SIZE_FAIL failure tag are gone.
"""
from .discovery import (  # noqa: F401
    DISCOVER_LIST_TTL_SECONDS,
    DISCOVER_TTL_SECONDS,
    HEAD_MISS_TTL_SECONDS,
    discover_dir_size,
    discover_head_commit,
    discover_listing,
    discover_repo_size,
)
from .sizes import (  # noqa: F401
    POLL_SIZE_TTL_SECONDS,
    _discover_cache,
    _discover_cache_lock,
    _size_fail_warned,
    _ttl_lookup,
    _ttl_store,
    hot_size,
    poll_hot_size,
    poll_record_size,
    record_size,
)
from .update_checks import (  # noqa: F401
    CHECK_INTERVAL_SECONDS,
    check_record,
)
