// SPDX-License-Identifier: Apache-2.0
// Pure backend-agnostic JIT module cache primitives: generic bounded LruCache<Key, Value>,
// JitCacheKey identity struct, and canonical 128-bit hex signature formatter.
// Portable pure C++20/C++23 (zero CUDA/HIP/Metal runtime headers).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <list>
#include <memory>
#include <string>
#include <utility>

namespace tenzza::common::runtime_utils {

template <class Key, class Value>
class LruCache {
public:
    using Handle = std::shared_ptr<Value>;

    explicit LruCache(std::size_t max_entries = 64u) : capacity_(max_entries) {}

    Handle Get(const Key &key) {
        auto item = Find(key);
        if (item == entries_.end()) return {};
        entries_.splice(entries_.begin(), entries_, item);
        return item->second;
    }

    Handle Put(const Key &key, Handle value) {
        if (capacity_ == 0u) return value;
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
    void Swap(LruCache &other) noexcept {
        entries_.swap(other.entries_);
        std::swap(capacity_, other.capacity_);
    }

private:
    using Entries = std::list<std::pair<Key, Handle>>;
    typename Entries::iterator Find(const Key &key) {
        auto item = entries_.begin();
        while (item != entries_.end() && !(item->first == key)) ++item;
        return item;
    }

    std::size_t capacity_;
    Entries entries_;
};

struct JitCacheKey {
    std::uint64_t lo = 0ULL;
    std::uint64_t hi = 0ULL;
    int device = 0;
    std::string arch;

    bool operator==(const JitCacheKey &) const = default;
};

inline std::string FormatSignatureHex(std::uint64_t hi, std::uint64_t lo) {
    char buf[33];
    std::snprintf(buf, sizeof(buf), "%016llx%016llx", static_cast<unsigned long long>(hi),
                  static_cast<unsigned long long>(lo));
    return std::string(buf);
}

} // namespace tenzza::common::runtime_utils
