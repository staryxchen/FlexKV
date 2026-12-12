# External backend adapters for FlexKV.
# Mooncake imports the native extension, so the names below stay lazy: a
# pure-Python helper such as mooncake_store_keys can be imported without it.
# ``from flexkv.external import MooncakeStoreConfig`` still resolves via __getattr__.

__all__ = [
    "MooncakeStoreConfig",
    "MooncakeStoreClient",
    "MooncakeStoreCacheEngine",
    "inject_mooncake_fault",
    "is_mooncake_fault_inject_enabled",
    "reset_mooncake_fault_rng",
]


def __getattr__(name):
    if name in ("MooncakeStoreConfig", "MooncakeStoreClient", "MooncakeStoreCacheEngine"):
        from . import mooncake_store_utils as _m
        return getattr(_m, name)
    if name in (
        "inject_mooncake_fault",
        "is_mooncake_fault_inject_enabled",
        "reset_mooncake_fault_rng",
    ):
        from . import mooncake_fault_inject as _m
        return getattr(_m, name)
    raise AttributeError(name)