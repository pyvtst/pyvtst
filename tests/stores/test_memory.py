import pytest

from pyvtst.stores import MemoryStore
from tests.stores.contract import StoreContract, ThreadContract


class TestMemoryStore(StoreContract):
    @pytest.fixture
    def store(self):
        return MemoryStore()


class TestMemoryThreads(ThreadContract):
    @pytest.fixture
    def store(self):
        return MemoryStore()


def test_stores_are_independent():
    a, b = MemoryStore(), MemoryStore()
    a.put("k", {"x": 1})
    assert "k" not in b


def test_repr_counts_the_records():
    store = MemoryStore()
    store.put("a", {"x": 1})
    store.put("b", {"x": 2})
    assert repr(store) == "MemoryStore(<2 records>)"
