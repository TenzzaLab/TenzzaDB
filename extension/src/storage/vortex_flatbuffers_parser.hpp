// SPDX-License-Identifier: Apache-2.0
// Zero-dependency, strictly bounds-checked C++11 FlatBuffers, Protobuf, FastLanes,
// and flat-segment wire readers for Vortex VTXF files.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {
namespace vortex_fb {

constexpr uint32_t kFastLanesOrder[8] = {0u, 4u, 2u, 6u, 1u, 5u, 3u, 7u};

constexpr double kAlpF10F64[24] = {
    1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11,
    1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22, 1e23,
};

constexpr double kAlpIF10F64[24] = {
    1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11,
    1e-12, 1e-13, 1e-14, 1e-15, 1e-16, 1e-17, 1e-18, 1e-19, 1e-20, 1e-21, 1e-22, 1e-23,
};

constexpr float kAlpF10F32[11] = {
    1.0f, 1e1f, 1e2f, 1e3f, 1e4f, 1e5f, 1e6f, 1e7f, 1e8f, 1e9f, 1e10f,
};

constexpr float kAlpIF10F32[11] = {
    1.0f, 1e-1f, 1e-2f, 1e-3f, 1e-4f, 1e-5f, 1e-6f, 1e-7f, 1e-8f, 1e-9f, 1e-10f,
};

// Overflow-safe range check for [offset, offset + length) inside [0, total_size).
inline bool CheckRange(size_t offset, size_t length, size_t total_size) {
    return offset <= total_size && length <= total_size - offset;
}

inline uint16_t LoadLE16(const uint8_t *p) {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
                                 (static_cast<uint16_t>(p[1]) << 8));
}

inline int16_t LoadLEI16(const uint8_t *p) {
    uint16_t u = LoadLE16(p);
    int16_t v = 0;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

inline uint32_t LoadLE32(const uint8_t *p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

inline int32_t LoadLEI32(const uint8_t *p) {
    uint32_t u = LoadLE32(p);
    int32_t v = 0;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

inline uint64_t LoadLE64(const uint8_t *p) {
    return static_cast<uint64_t>(LoadLE32(p)) | (static_cast<uint64_t>(LoadLE32(p + 4)) << 32);
}

inline int64_t LoadLEI64(const uint8_t *p) {
    uint64_t u = LoadLE64(p);
    int64_t v = 0;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

inline float LoadLEF32(const uint8_t *p) {
    uint32_t u = LoadLE32(p);
    float v = 0.0f;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

inline double LoadLEF64(const uint8_t *p) {
    uint64_t u = LoadLE64(p);
    double v = 0.0;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

class FlatBufTable;

// Non-owning bounds-checked view over a FlatBuffers message buffer.
class FlatBufView {
public:
    FlatBufView() : data_(nullptr), size_(0) {}
    FlatBufView(const uint8_t *data, size_t size) : data_(data), size_(size) {}

    const uint8_t *Data() const { return data_; }
    size_t Size() const { return size_; }

    bool ReadU32(size_t pos, uint32_t &out) const {
        if (!CheckRange(pos, 4u, size_)) {
            return false;
        }
        out = LoadLE32(data_ + pos);
        return true;
    }

    bool GetRootTable(FlatBufTable &out) const;
    bool GetTableAt(size_t table_pos, FlatBufTable &out) const;

private:
    const uint8_t *data_;
    size_t size_;
};

// Bounds-checked FlatBuffers table accessor with validated vtable and object bounds.
class FlatBufTable {
public:
    FlatBufTable()
        : data_(nullptr),
          size_(0),
          table_pos_(0),
          vtable_pos_(0),
          vtable_size_(0),
          object_size_(0) {}

    bool Init(const uint8_t *data, size_t size, size_t table_pos) {
        if (!data || !CheckRange(table_pos, 4u, size)) {
            return false;
        }
        const int32_t vtable_soffset = LoadLEI32(data + table_pos);
        if (vtable_soffset > 0) {
            const size_t diff = static_cast<size_t>(vtable_soffset);
            if (diff > table_pos) {
                return false;
            }
            vtable_pos_ = table_pos - diff;
        } else {
            const uint64_t abs_off =
                static_cast<uint64_t>(-static_cast<int64_t>(vtable_soffset));
            if (abs_off > size - table_pos) {
                return false;
            }
            vtable_pos_ = table_pos + static_cast<size_t>(abs_off);
        }
        if (!CheckRange(vtable_pos_, 4u, size)) {
            return false;
        }
        const uint16_t vt_size = LoadLE16(data + vtable_pos_);
        const uint16_t obj_size = LoadLE16(data + vtable_pos_ + 2u);
        if (vt_size < 4u || (vt_size & 1u) != 0u || obj_size < 4u) {
            return false;
        }
        if (!CheckRange(vtable_pos_, vt_size, size) || !CheckRange(table_pos, obj_size, size)) {
            return false;
        }
        data_ = data;
        size_ = size;
        table_pos_ = table_pos;
        vtable_size_ = vt_size;
        object_size_ = obj_size;
        return true;
    }

    bool FieldPos(uint16_t slot, size_t width, size_t &out_pos, bool &present) const {
        present = false;
        out_pos = 0;
        if (!data_) {
            return false;
        }
        const size_t entry_off = 4u + static_cast<size_t>(slot) * 2u;
        if (entry_off + 2u > vtable_size_) {
            return true;
        }
        const uint16_t field_off = LoadLE16(data_ + vtable_pos_ + entry_off);
        if (field_off == 0u) {
            return true;
        }
        if (!CheckRange(field_off, width, object_size_)) {
            return false;
        }
        const size_t abs_pos = table_pos_ + static_cast<size_t>(field_off);
        if (!CheckRange(abs_pos, width, size_)) {
            return false;
        }
        out_pos = abs_pos;
        present = true;
        return true;
    }

    bool GetU8(uint16_t slot, uint8_t default_val, uint8_t &out) const {
        size_t pos = 0;
        bool present = false;
        if (!FieldPos(slot, 1u, pos, present)) {
            return false;
        }
        out = present ? data_[pos] : default_val;
        return true;
    }

    bool GetBool(uint16_t slot, bool default_val, bool &out) const {
        uint8_t v = 0;
        if (!GetU8(slot, default_val ? 1u : 0u, v)) {
            return false;
        }
        out = (v != 0u);
        return true;
    }

    bool GetU16(uint16_t slot, uint16_t default_val, uint16_t &out) const {
        size_t pos = 0;
        bool present = false;
        if (!FieldPos(slot, 2u, pos, present)) {
            return false;
        }
        out = present ? LoadLE16(data_ + pos) : default_val;
        return true;
    }

    bool GetU32(uint16_t slot, uint32_t default_val, uint32_t &out) const {
        size_t pos = 0;
        bool present = false;
        if (!FieldPos(slot, 4u, pos, present)) {
            return false;
        }
        out = present ? LoadLE32(data_ + pos) : default_val;
        return true;
    }

    bool GetU64(uint16_t slot, uint64_t default_val, uint64_t &out) const {
        size_t pos = 0;
        bool present = false;
        if (!FieldPos(slot, 8u, pos, present)) {
            return false;
        }
        out = present ? LoadLE64(data_ + pos) : default_val;
        return true;
    }

    bool GetTable(uint16_t slot, FlatBufTable &out, bool &present) const {
        size_t pos = 0;
        if (!FieldPos(slot, 4u, pos, present)) {
            return false;
        }
        if (!present) {
            return true;
        }
        const uint32_t rel = LoadLE32(data_ + pos);
        if (rel == 0u || rel > size_ - pos) {
            return false;
        }
        return out.Init(data_, size_, pos + static_cast<size_t>(rel));
    }

    bool GetString(uint16_t slot, std::string &out, bool &present) const {
        out.clear();
        size_t pos = 0;
        if (!FieldPos(slot, 4u, pos, present)) {
            return false;
        }
        if (!present) {
            return true;
        }
        const uint32_t rel = LoadLE32(data_ + pos);
        if (rel == 0u || rel > size_ - pos) {
            return false;
        }
        const size_t str_pos = pos + static_cast<size_t>(rel);
        if (!CheckRange(str_pos, 4u, size_)) {
            return false;
        }
        const uint32_t len = LoadLE32(data_ + str_pos);
        if (!CheckRange(str_pos + 4u, len, size_)) {
            return false;
        }
        out.assign(reinterpret_cast<const char *>(data_ + str_pos + 4u), len);
        return true;
    }

    bool GetVectorHeader(uint16_t slot, size_t elem_size, size_t &elem_base, uint32_t &count,
                         bool &present) const {
        elem_base = 0;
        count = 0;
        size_t pos = 0;
        if (!FieldPos(slot, 4u, pos, present)) {
            return false;
        }
        if (!present) {
            return true;
        }
        const uint32_t rel = LoadLE32(data_ + pos);
        if (rel == 0u || rel > size_ - pos) {
            return false;
        }
        const size_t vec_pos = pos + static_cast<size_t>(rel);
        if (!CheckRange(vec_pos, 4u, size_)) {
            return false;
        }
        const uint32_t n = LoadLE32(data_ + vec_pos);
        const size_t base = vec_pos + 4u;
        if (elem_size > 0u && static_cast<size_t>(n) > (size_ - base) / elem_size) {
            return false;
        }
        elem_base = base;
        count = n;
        return true;
    }

    bool GetBytes(uint16_t slot, const uint8_t *&ptr, size_t &len, bool &present) const {
        ptr = nullptr;
        len = 0;
        size_t base = 0;
        uint32_t count = 0;
        if (!GetVectorHeader(slot, 1u, base, count, present)) {
            return false;
        }
        if (present) {
            ptr = data_ + base;
            len = static_cast<size_t>(count);
        }
        return true;
    }

    bool GetU16Vector(uint16_t slot, std::vector<uint16_t> &out) const {
        out.clear();
        size_t base = 0;
        uint32_t count = 0;
        bool present = false;
        if (!GetVectorHeader(slot, 2u, base, count, present)) {
            return false;
        }
        if (!present) {
            return true;
        }
        out.resize(count);
        for (uint32_t i = 0; i < count; ++i) {
            out[i] = LoadLE16(data_ + base + static_cast<size_t>(i) * 2u);
        }
        return true;
    }

    bool GetU32Vector(uint16_t slot, std::vector<uint32_t> &out) const {
        out.clear();
        size_t base = 0;
        uint32_t count = 0;
        bool present = false;
        if (!GetVectorHeader(slot, 4u, base, count, present)) {
            return false;
        }
        if (!present) {
            return true;
        }
        out.resize(count);
        for (uint32_t i = 0; i < count; ++i) {
            out[i] = LoadLE32(data_ + base + static_cast<size_t>(i) * 4u);
        }
        return true;
    }

    bool GetStringVector(uint16_t slot, std::vector<std::string> &out) const {
        out.clear();
        size_t base = 0;
        uint32_t count = 0;
        bool present = false;
        if (!GetVectorHeader(slot, 4u, base, count, present)) {
            return false;
        }
        if (!present) {
            return true;
        }
        out.reserve(count);
        for (uint32_t i = 0; i < count; ++i) {
            const size_t ep = base + static_cast<size_t>(i) * 4u;
            const uint32_t rel = LoadLE32(data_ + ep);
            if (rel == 0u || rel > size_ - ep) {
                return false;
            }
            const size_t sp = ep + static_cast<size_t>(rel);
            if (!CheckRange(sp, 4u, size_)) {
                return false;
            }
            const uint32_t slen = LoadLE32(data_ + sp);
            if (!CheckRange(sp + 4u, slen, size_)) {
                return false;
            }
            out.push_back(std::string(reinterpret_cast<const char *>(data_ + sp + 4u), slen));
        }
        return true;
    }

    bool GetTableVector(uint16_t slot, std::vector<FlatBufTable> &out) const {
        out.clear();
        size_t base = 0;
        uint32_t count = 0;
        bool present = false;
        if (!GetVectorHeader(slot, 4u, base, count, present)) {
            return false;
        }
        if (!present) {
            return true;
        }
        out.resize(count);
        for (uint32_t i = 0; i < count; ++i) {
            const size_t ep = base + static_cast<size_t>(i) * 4u;
            const uint32_t rel = LoadLE32(data_ + ep);
            if (rel == 0u || rel > size_ - ep) {
                return false;
            }
            if (!out[i].Init(data_, size_, ep + static_cast<size_t>(rel))) {
                return false;
            }
        }
        return true;
    }

    bool GetStructVectorBytes(uint16_t slot, size_t struct_size, const uint8_t *&ptr,
                              uint32_t &count, bool &present) const {
        ptr = nullptr;
        count = 0;
        size_t base = 0;
        if (!GetVectorHeader(slot, struct_size, base, count, present)) {
            return false;
        }
        if (present) {
            ptr = data_ + base;
        }
        return true;
    }

private:
    const uint8_t *data_;
    size_t size_;
    size_t table_pos_;
    size_t vtable_pos_;
    uint16_t vtable_size_;
    uint16_t object_size_;
};

inline bool FlatBufView::GetRootTable(FlatBufTable &out) const {
    uint32_t root_off = 0;
    return ReadU32(0u, root_off) && GetTableAt(static_cast<size_t>(root_off), out);
}

inline bool FlatBufView::GetTableAt(size_t table_pos, FlatBufTable &out) const {
    return out.Init(data_, size_, table_pos);
}

// Bounds-checked minimal Protobuf wire decoder for Vortex metadata & ScalarValue blobs.
class ProtoReader {
public:
    ProtoReader(const uint8_t *data, size_t size) : data_(data), size_(size), pos_(0) {}
    bool HasMore() const { return pos_ < size_; }

    bool ReadVarint(uint64_t &out) {
        out = 0;
        unsigned shift = 0;
        for (int step = 0; step < 10; ++step) {
            if (pos_ >= size_) {
                return false;
            }
            const uint8_t b = data_[pos_++];
            if (step == 9 && (b & 0xFEu) != 0u) {
                return false;
            }
            out |= static_cast<uint64_t>(b & 0x7Fu) << shift;
            if ((b & 0x80u) == 0u) {
                return true;
            }
            shift += 7u;
        }
        return false;
    }

    bool ReadTag(uint32_t &field_num, uint8_t &wire_type) {
        uint64_t tag = 0;
        if (!ReadVarint(tag) || tag == 0u) {
            return false;
        }
        field_num = static_cast<uint32_t>(tag >> 3);
        wire_type = static_cast<uint8_t>(tag & 7u);
        return field_num != 0u;
    }

    bool ReadBytes(const uint8_t *&ptr, size_t &len) {
        uint64_t n = 0;
        if (!ReadVarint(n) || n > size_ - pos_) {
            return false;
        }
        ptr = data_ + pos_;
        len = static_cast<size_t>(n);
        pos_ += len;
        return true;
    }

    bool ReadFixed32(uint32_t &out) {
        if (!CheckRange(pos_, 4u, size_)) {
            return false;
        }
        out = LoadLE32(data_ + pos_);
        pos_ += 4u;
        return true;
    }

    bool ReadFixed64(uint64_t &out) {
        if (!CheckRange(pos_, 8u, size_)) {
            return false;
        }
        out = LoadLE64(data_ + pos_);
        pos_ += 8u;
        return true;
    }

    bool SkipField(uint8_t wire_type) {
        uint64_t d64 = 0;
        uint32_t d32 = 0;
        const uint8_t *p = nullptr;
        size_t l = 0;
        if (wire_type == 0u) {
            return ReadVarint(d64);
        }
        if (wire_type == 1u) {
            return ReadFixed64(d64);
        }
        if (wire_type == 2u) {
            return ReadBytes(p, l);
        }
        if (wire_type == 5u) {
            return ReadFixed32(d32);
        }
        return false;
    }

    static int64_t Unzigzag64(uint64_t u) {
        const uint64_t decoded = (u >> 1) ^ (~(u & 1u) + 1u);
        int64_t s = 0;
        std::memcpy(&s, &decoded, sizeof(s));
        return s;
    }

private:
    const uint8_t *data_;
    size_t size_;
    size_t pos_;
};

// Generic helper extracting up to 4 varint fields (slots 1..4) and up to 3 bytes slices (slots 1..3).
struct ProtoSimpleFields {
    uint64_t v[6];
    bool has_v[6];
    const uint8_t *b_ptr[4];
    size_t b_len[4];
    bool has_b[4];

    ProtoSimpleFields() {
        std::memset(v, 0, sizeof(v));
        std::memset(has_v, 0, sizeof(has_v));
        std::memset(b_ptr, 0, sizeof(b_ptr));
        std::memset(b_len, 0, sizeof(b_len));
        std::memset(has_b, 0, sizeof(has_b));
    }
};

inline bool ParseProtoSimpleFields(const uint8_t *buf, size_t len, ProtoSimpleFields &out) {
    out = ProtoSimpleFields();
    if (!buf || len == 0u) {
        return true;
    }
    ProtoReader pr(buf, len);
    while (pr.HasMore()) {
        uint32_t fnum = 0;
        uint8_t wt = 0;
        if (!pr.ReadTag(fnum, wt)) {
            return false;
        }
        if (wt == 0u && fnum >= 1u && fnum <= 5u) {
            if (!pr.ReadVarint(out.v[fnum])) {
                return false;
            }
            out.has_v[fnum] = true;
        } else if (wt == 2u && fnum >= 1u && fnum <= 3u) {
            if (!pr.ReadBytes(out.b_ptr[fnum], out.b_len[fnum])) {
                return false;
            }
            out.has_b[fnum] = true;
        } else if (!pr.SkipField(wt)) {
            return false;
        }
    }
    return true;
}

struct VortexScalarValue {
    bool is_null;
    bool has_bool;
    bool has_i64;
    bool has_u64;
    bool has_f32;
    bool has_f64;
    bool has_str;
    bool bool_val;
    int64_t i64_val;
    uint64_t u64_val;
    float f32_val;
    double f64_val;
    std::string str_val;

    VortexScalarValue()
        : is_null(false),
          has_bool(false),
          has_i64(false),
          has_u64(false),
          has_f32(false),
          has_f64(false),
          has_str(false),
          bool_val(false),
          i64_val(0),
          u64_val(0),
          f32_val(0.0f),
          f64_val(0.0) {}

    bool AsU64(uint64_t &out) const {
        if (has_u64) {
            out = u64_val;
            return true;
        }
        if (has_i64) {
            out = static_cast<uint64_t>(i64_val);
            return true;
        }
        return false;
    }

    bool AsI64(int64_t &out) const {
        if (has_i64) {
            out = i64_val;
            return true;
        }
        if (has_u64) {
            out = static_cast<int64_t>(u64_val);
            return true;
        }
        return false;
    }
};

inline bool ParseScalarValueProto(const uint8_t *buf, size_t len, VortexScalarValue &out) {
    out = VortexScalarValue();
    if (!buf || len == 0u) {
        out.is_null = true;
        return true;
    }
    ProtoReader pr(buf, len);
    while (pr.HasMore()) {
        uint32_t fnum = 0;
        uint8_t wt = 0;
        if (!pr.ReadTag(fnum, wt)) {
            return false;
        }
        if (fnum == 1u && wt == 0u) {
            uint64_t v = 0;
            if (!pr.ReadVarint(v)) {
                return false;
            }
            out.is_null = true;
        } else if (fnum == 2u && wt == 0u) {
            uint64_t v = 0;
            if (!pr.ReadVarint(v)) {
                return false;
            }
            out.has_bool = true;
            out.bool_val = (v != 0u);
        } else if (fnum == 3u && wt == 0u) {
            uint64_t v = 0;
            if (!pr.ReadVarint(v)) {
                return false;
            }
            out.has_i64 = true;
            out.i64_val = ProtoReader::Unzigzag64(v);
        } else if (fnum == 4u && wt == 0u) {
            uint64_t v = 0;
            if (!pr.ReadVarint(v)) {
                return false;
            }
            out.has_u64 = true;
            out.u64_val = v;
        } else if (fnum == 5u && wt == 5u) {
            uint32_t bits = 0;
            if (!pr.ReadFixed32(bits)) {
                return false;
            }
            out.has_f32 = true;
            std::memcpy(&out.f32_val, &bits, sizeof(out.f32_val));
        } else if (fnum == 6u && wt == 1u) {
            uint64_t bits = 0;
            if (!pr.ReadFixed64(bits)) {
                return false;
            }
            out.has_f64 = true;
            std::memcpy(&out.f64_val, &bits, sizeof(out.f64_val));
        } else if ((fnum == 7u || fnum == 8u) && wt == 2u) {
            const uint8_t *p = nullptr;
            size_t slen = 0;
            if (!pr.ReadBytes(p, slen)) {
                return false;
            }
            out.has_str = true;
            out.str_val.assign(reinterpret_cast<const char *>(p), slen);
        } else if (!pr.SkipField(wt)) {
            return false;
        }
    }
    return true;
}

struct VortexPatchesMeta {
    bool present;
    uint64_t len;
    uint64_t offset;
    uint8_t indices_ptype;
    uint64_t chunk_offsets_len;
    uint8_t chunk_offsets_ptype;

    VortexPatchesMeta()
        : present(false),
          len(0),
          offset(0),
          indices_ptype(0),
          chunk_offsets_len(0),
          chunk_offsets_ptype(0) {}
};

inline bool ParsePatchesMetaProto(const uint8_t *buf, size_t len, VortexPatchesMeta &out) {
    out = VortexPatchesMeta();
    ProtoSimpleFields f;
    if (!ParseProtoSimpleFields(buf, len, f)) {
        return false;
    }
    if (f.v[3] > 7u || f.v[5] > 7u) {
        return false;
    }
    out.present = true;
    out.len = f.v[1];
    out.offset = f.v[2];
    out.indices_ptype = static_cast<uint8_t>(f.v[3]);
    out.chunk_offsets_len = f.v[4];
    out.chunk_offsets_ptype = static_cast<uint8_t>(f.v[5]);
    return true;
}

struct SegmentBufferSlice {
    const uint8_t *ptr;
    size_t len;
    uint8_t alignment_exponent;
    uint8_t compression;

    SegmentBufferSlice() : ptr(nullptr), len(0), alignment_exponent(0), compression(0) {}
};

struct ParsedFlatSegment {
    std::vector<uint8_t> raw;
    FlatBufView fb_view;
    FlatBufTable root_node;
    std::vector<SegmentBufferSlice> buffers;
};

inline bool ParseFlatSegmentBuffer(std::vector<uint8_t> &raw_bytes, ParsedFlatSegment &out,
                                   std::string *error_out) {
    out.raw.swap(raw_bytes);
    if (out.raw.size() < 8u) {
        if (error_out) {
            *error_out = "UNSUPPORTED_VORTEX_LAYOUT: flat segment truncated (< 8 bytes)";
        }
        return false;
    }
    const size_t total = out.raw.size();
    const uint32_t fb_len = LoadLE32(out.raw.data() + total - 4u);
    if (fb_len < 4u || static_cast<size_t>(fb_len) > total - 4u) {
        if (error_out) {
            *error_out = "UNSUPPORTED_VORTEX_LAYOUT: flat segment FlatBuffer length out of bounds";
        }
        return false;
    }
    const size_t fb_off = total - 4u - static_cast<size_t>(fb_len);
    out.fb_view = FlatBufView(out.raw.data() + fb_off, static_cast<size_t>(fb_len));
    FlatBufTable arr_tbl;
    bool root_present = false;
    const uint8_t *buf_structs = nullptr;
    uint32_t buf_count = 0;
    bool bufs_present = false;
    if (!out.fb_view.GetRootTable(arr_tbl) ||
        !arr_tbl.GetTable(0u, out.root_node, root_present) || !root_present ||
        !arr_tbl.GetStructVectorBytes(1u, 8u, buf_structs, buf_count, bufs_present)) {
        if (error_out) {
            *error_out = "UNSUPPORTED_VORTEX_LAYOUT: flat segment Array header corrupt";
        }
        return false;
    }
    out.buffers.clear();
    out.buffers.reserve(buf_count);
    size_t cursor = 0;
    for (uint32_t i = 0; i < buf_count; ++i) {
        const uint8_t *bs = buf_structs + static_cast<size_t>(i) * 8u;
        const uint16_t pad = LoadLE16(bs);
        const uint8_t align_exp = bs[2];
        const uint8_t comp = bs[3];
        const uint32_t blen = LoadLE32(bs + 4u);
        if (comp != 0u || static_cast<size_t>(pad) > fb_off - cursor) {
            if (error_out) {
                *error_out = "UNSUPPORTED_VORTEX_LAYOUT: unsupported or out-of-bounds segment buffer";
            }
            return false;
        }
        cursor += static_cast<size_t>(pad);
        if (static_cast<size_t>(blen) > fb_off - cursor) {
            if (error_out) {
                *error_out = "UNSUPPORTED_VORTEX_LAYOUT: flat segment buffer exceeds data region";
            }
            return false;
        }
        SegmentBufferSlice sl;
        sl.ptr = out.raw.data() + cursor;
        sl.len = static_cast<size_t>(blen);
        sl.alignment_exponent = align_exp;
        sl.compression = comp;
        out.buffers.push_back(sl);
        cursor += static_cast<size_t>(blen);
    }
    return true;
}

inline bool UnpackFastLanesChunk(const uint8_t *packed, size_t packed_len, size_t chunk_idx,
                                 uint8_t width_bytes, uint32_t bit_width,
                                 uint64_t out_chunk[1024]) {
    if (bit_width == 0u) {
        std::memset(out_chunk, 0, sizeof(uint64_t) * 1024u);
        return true;
    }
    const uint32_t elem_bits = static_cast<uint32_t>(width_bytes) * 8u;
    if (bit_width > elem_bits || elem_bits == 0u) {
        return false;
    }
    const uint32_t lanes = 1024u / elem_bits;
    const size_t chunk_bytes = static_cast<size_t>(128u) * static_cast<size_t>(bit_width);
    const size_t base = chunk_idx * chunk_bytes;
    if (!CheckRange(base, chunk_bytes, packed_len)) {
        return false;
    }
    const uint8_t *chunk_ptr = packed + base;
    const uint64_t mask = (bit_width == 64u) ? ~uint64_t(0) : ((uint64_t(1) << bit_width) - 1u);
    auto load_word = [&](uint32_t wi) -> uint64_t {
        const uint8_t *wp = chunk_ptr + static_cast<size_t>(wi) * width_bytes;
        if (width_bytes == 1u) {
            return wp[0];
        }
        if (width_bytes == 2u) {
            return LoadLE16(wp);
        }
        if (width_bytes == 4u) {
            return LoadLE32(wp);
        }
        return LoadLE64(wp);
    };
    for (uint32_t lane = 0; lane < lanes; ++lane) {
        for (uint32_t r = 0; r < elem_bits; ++r) {
            const uint32_t bit_pos = r * bit_width;
            const uint32_t w_idx = bit_pos / elem_bits;
            const uint32_t b_off = bit_pos % elem_bits;
            uint64_t val = (load_word(w_idx * lanes + lane) >> b_off) & mask;
            if (b_off + bit_width > elem_bits) {
                val |= (load_word((w_idx + 1u) * lanes + lane) << (elem_bits - b_off)) & mask;
            }
            out_chunk[(r & 7u) * 128u + kFastLanesOrder[r >> 3] * 16u + lane] = val;
        }
    }
    return true;
}

} // namespace vortex_fb
} // namespace tenzza
} // namespace duckdb
