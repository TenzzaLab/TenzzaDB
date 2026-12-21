#pragma once

#include "tenzza_expr_api.h"

#include <cstddef>
#include <list>
#include <memory>
#include <string>
#include <utility>

namespace tenzza::jit {

struct StructuralJitProgram;
class CompiledJitModule;
using JitModuleHandle = std::shared_ptr<CompiledJitModule>;

template <class Key, class Value>
class LruCache {
public:
    using Handle = std::shared_ptr<Value>;

    explicit LruCache(std::size_t max_entries = 64) : capacity_(max_entries) {}

    Handle Get(const Key& key) {
        auto item = Find(key);
        if (item == entries_.end()) return {};
        entries_.splice(entries_.begin(), entries_, item);
        return item->second;
    }

    Handle Put(const Key& key, Handle value) {
        if (capacity_ == 0) return value;
        auto item = Find(key);
        if (item != entries_.end()) {
            entries_.splice(entries_.begin(), entries_, item);
            return std::exchange(item->second, std::move(value));
        }
        entries_.emplace_front(key, std::move(value));
        if (Size() <= capacity_) return {};
        auto displaced = std::move(entries_.back().second);
        entries_.pop_back();
        return displaced;
    }

    std::size_t Size() const noexcept { return entries_.size(); }
    void Clear() noexcept { entries_.clear(); }
    void Swap(LruCache& other) noexcept {
        entries_.swap(other.entries_);
        std::swap(capacity_, other.capacity_);
    }

private:
    using Entries = std::list<std::pair<Key, Handle>>;
    typename Entries::iterator Find(const Key& key) {
        auto item = entries_.begin();
        while (item != entries_.end() && !(item->first == key)) ++item;
        return item;
    }

    std::size_t capacity_;
    Entries entries_;
};

int Acquire(const StructuralJitProgram& program, int device, const std::string& arch,
            bool block, JitModuleHandle& result);
void CacheStats(TenzzaExprJitStats& stats);
void ClearCache();

}
