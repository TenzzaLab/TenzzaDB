// SPDX-License-Identifier: Apache-2.0
// Direct zero-copy Vortex VTXF storage adapter with AsyncIoTransport (io_uring/pread + optional
// O_DIRECT & coalesced batch reads), LocalFileMetadataCache reuse, and vortex.zoned / vortex.stats
// ZoneMap extraction.
// Strict -std=c++11; zero external library dependencies; zero third_party/duckdb patches.

#include "storage/vortex_direct_adapter.hpp"

#include "storage/local_file_metadata_cache.hpp"
#include "storage/vortex_flatbuffers_parser.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <limits>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

#if defined(__linux__)
#include <sys/vfs.h>
#endif

namespace duckdb {
namespace tenzza {

namespace {

using namespace vortex_fb;

static const uint16_t kVortexSupportedVersion = 1u;
static const uint32_t kMaxRecursionDepth = 24u;
static const uint64_t kVortexInitialTailBytes = 64ULL * 1024ULL;
static const uint64_t kVortexDirectIoMinFileBytes = 1024ULL * 1024ULL;
static const uint64_t kVortexDirectIoAlign = 4096ULL;
static const uint64_t kVortexCoalesceGapBytes = 128ULL * 1024ULL;
static const uint64_t kVortexMaxCoalescedSpanBytes = 8ULL * 1024ULL * 1024ULL;

bool SetFail(std::string *out, const std::string &msg) {
    if (out) {
        *out = (msg.compare(0, 25, "UNSUPPORTED_VORTEX_LAYOUT") == 0)
                   ? msg
                   : (std::string("UNSUPPORTED_VORTEX_LAYOUT: ") + msg);
    }
    return false;
}

uint64_t Fnv1a64(const void *data, size_t len, uint64_t seed = 14695981039346656037ULL) {
    const uint8_t *p = static_cast<const uint8_t *>(data);
    uint64_t h = seed;
    for (size_t i = 0; i < len; ++i) {
        h = (h ^ static_cast<uint64_t>(p[i])) * 1099511628211ULL;
    }
    return h;
}

std::string ToLowerAsciiLocal(const char *s) {
    std::string out;
    if (!s) { return out; }
    for (const unsigned char *p = reinterpret_cast<const unsigned char *>(s); *p != '\0'; ++p) {
        out.push_back(static_cast<char>(std::tolower(*p)));
    }
    return out;
}

bool EnvAllowsVortexDirectIo() {
    const char *v = std::getenv("TENZZA_VORTEX_DIRECT_IO");
    if (!v || v[0] == '\0') {
        v = std::getenv("TENZZA_PARQUET_DIRECT_IO");
    }
    if (!v || v[0] == '\0') {
        return true;
    }
    const std::string low = ToLowerAsciiLocal(v);
    return !(low == "0" || low == "false" || low == "off" || low == "no");
}

int TryOpenVortexDirectFd(const std::string &path, uint64_t file_size) {
#if defined(__linux__) && defined(O_DIRECT)
    if (file_size < kVortexDirectIoMinFileBytes || !EnvAllowsVortexDirectIo()) {
        return -1;
    }
    struct statfs sfs;
    if (::statfs(path.c_str(), &sfs) != 0) {
        return -1;
    }
    const uint64_t fs_type = static_cast<uint64_t>(sfs.f_type);
    static const uint64_t kTmpfsMagic = 0x01021994ULL;
    static const uint64_t kRamfsMagic = 0x858458f6ULL;
    static const uint64_t kOverlayfsMagic = 0x794c7630ULL;
    static const uint64_t kV9fsMagic = 0x01021997ULL;
    static const uint64_t kFuseMagic = 0x65735546ULL;
    if (fs_type == kTmpfsMagic || fs_type == kRamfsMagic ||
        fs_type == kOverlayfsMagic || fs_type == kV9fsMagic || fs_type == kFuseMagic) {
        return -1;
    }
    int flags = O_RDONLY | O_DIRECT;
#ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#endif
    const int dfd = ::open(path.c_str(), flags);
    if (dfd < 0) {
        return -1;
    }
    void *probe = nullptr;
    if (::posix_memalign(&probe, kVortexDirectIoAlign, kVortexDirectIoAlign) != 0 || !probe) {
        ::close(dfd);
        return -1;
    }
    const ssize_t n = ::pread(dfd, probe, kVortexDirectIoAlign, 0);
    std::free(probe);
    if (n != static_cast<ssize_t>(kVortexDirectIoAlign)) {
        ::close(dfd);
        return -1;
    }
    return dfd;
#else
    (void)path;
    (void)file_size;
    return -1;
#endif
}

struct VortexAlignedBuf {
    uint8_t *data;
    size_t capacity;

    VortexAlignedBuf() : data(nullptr), capacity(0u) {}
    ~VortexAlignedBuf() { Reset(); }

    void Reset() {
        if (data) {
            std::free(data);
            data = nullptr;
        }
        capacity = 0u;
    }

    bool Allocate(size_t bytes, bool align_4k) {
        Reset();
        if (bytes == 0u) {
            return true;
        }
        if (align_4k) {
            const size_t padded =
                (bytes + static_cast<size_t>(kVortexDirectIoAlign - 1ULL)) &
                ~static_cast<size_t>(kVortexDirectIoAlign - 1ULL);
            void *raw = nullptr;
            if (::posix_memalign(&raw, static_cast<size_t>(kVortexDirectIoAlign), padded) != 0 ||
                !raw) {
                return false;
            }
            data = static_cast<uint8_t *>(raw);
            capacity = padded;
            return true;
        }
        data = static_cast<uint8_t *>(std::malloc(bytes));
        if (!data) {
            return false;
        }
        capacity = bytes;
        return true;
    }

private:
    VortexAlignedBuf(const VortexAlignedBuf &) = delete;
    VortexAlignedBuf &operator=(const VortexAlignedBuf &) = delete;
};

bool FillColumnWithScalar(VortexDecodedColumn &col, VortexTypeKind kind, VortexPType ptype,
                          uint64_t row_count, const VortexScalarValue &sv, std::string *err) {
    col.InitEmpty(kind, ptype, row_count);
    const size_t n = static_cast<size_t>(row_count);
    if (sv.is_null || kind == VortexTypeKind::NULL_TYPE) {
        col.validity.assign(n, 0u);
        return true;
    }
    if (kind == VortexTypeKind::BOOL) {
        if (!sv.has_bool) return SetFail(err, "constant scalar missing bool");
        col.bool_values.assign(n, sv.bool_val ? 1u : 0u);
        return true;
    }
    if (kind == VortexTypeKind::PRIMITIVE) {
        const uint8_t wb = VortexPTypeWidthBytes(ptype);
        if (VortexPTypeIsUnsignedInt(ptype)) {
            uint64_t v = 0;
            if (!sv.AsU64(v)) return SetFail(err, "constant scalar missing uint");
            col.u64_values.assign(n, VortexMaskWidthBits(v, wb));
            return true;
        }
        if (VortexPTypeIsSignedInt(ptype)) {
            int64_t v = 0;
            if (!sv.AsI64(v)) return SetFail(err, "constant scalar missing sint");
            col.i64_values.assign(n, VortexSignExtendBits(static_cast<uint64_t>(v), wb));
            return true;
        }
        if (ptype == VortexPType::F32 && (sv.has_f32 || sv.has_f64)) {
            col.f32_values.assign(n, sv.has_f32 ? sv.f32_val : static_cast<float>(sv.f64_val));
            return true;
        }
        if (ptype == VortexPType::F64 && (sv.has_f64 || sv.has_f32)) {
            col.f64_values.assign(n, sv.has_f64 ? sv.f64_val : static_cast<double>(sv.f32_val));
            return true;
        }
        return SetFail(err, "constant scalar missing float");
    }
    if (kind == VortexTypeKind::UTF8 || kind == VortexTypeKind::BINARY) {
        if (!sv.has_str) return SetFail(err, "constant scalar missing string");
        const size_t slen = sv.str_val.size();
        if (n > 0u && slen > (static_cast<size_t>(0xFFFFFFFFu) / n)) {
            return SetFail(err, "constant string > 4 GB");
        }
        col.str_bytes.resize(n * slen);
        col.str_offsets.resize(n + 1u);
        col.str_offsets[0] = 0u;
        for (size_t i = 0; i < n; ++i) {
            if (slen > 0u) std::memcpy(col.str_bytes.data() + i * slen, sv.str_val.data(), slen);
            col.str_offsets[i + 1u] = static_cast<uint32_t>((i + 1u) * slen);
        }
        return true;
    }
    return SetFail(err, "unsupported constant type");
}

bool ApplyPatchesToColumn(const VortexDecodedColumn &indices, const VortexDecodedColumn &values,
                          uint64_t patch_offset, VortexDecodedColumn &target, std::string *err) {
    if (indices.row_count != values.row_count || values.kind != target.kind ||
        values.ptype != target.ptype) {
        return SetFail(err, "patch shape mismatch");
    }
    const size_t np = static_cast<size_t>(indices.row_count);
    if (np == 0u) return true;
    if (!values.validity.empty()) target.EnsureValidity();
    if (target.kind == VortexTypeKind::UTF8 || target.kind == VortexTypeKind::BINARY) {
        std::vector<int64_t> pmap(static_cast<size_t>(target.row_count), -1);
        for (size_t k = 0; k < np; ++k) {
            uint64_t ridx = 0;
            if (!indices.ReadIntIndex(k, ridx) || ridx < patch_offset ||
                (ridx - patch_offset) >= target.row_count) {
                return SetFail(err, "patch index out of bounds");
            }
            pmap[static_cast<size_t>(ridx - patch_offset)] = static_cast<int64_t>(k);
        }
        VortexDecodedColumn rebuilt;
        rebuilt.InitEmpty(target.kind, target.ptype, target.row_count);
        rebuilt.validity = target.validity;
        for (size_t i = 0; i < static_cast<size_t>(target.row_count); ++i) {
            const VortexDecodedColumn *src = (pmap[i] >= 0) ? &values : &target;
            const size_t si = (pmap[i] >= 0) ? static_cast<size_t>(pmap[i]) : i;
            if (pmap[i] >= 0 && !rebuilt.validity.empty()) {
                rebuilt.validity[i] = src->IsValid(si) ? 1u : 0u;
            }
            if (src->IsValid(si) && !rebuilt.AppendStrFrom(*src, si)) {
                return SetFail(err, "string column > 4 GB");
            }
            rebuilt.str_offsets[i + 1u] = static_cast<uint32_t>(rebuilt.str_bytes.size());
        }
        target = rebuilt;
        return true;
    }
    for (size_t k = 0; k < np; ++k) {
        uint64_t ridx = 0;
        if (!indices.ReadIntIndex(k, ridx) || ridx < patch_offset ||
            (ridx - patch_offset) >= target.row_count) {
            return SetFail(err, "patch index out of bounds");
        }
        const size_t row = static_cast<size_t>(ridx - patch_offset);
        if (!target.validity.empty()) target.validity[row] = values.IsValid(k) ? 1u : 0u;
        target.CopyFixedFrom(values, k, row);
    }
    return true;
}

bool GatherDictionary(const VortexDecodedColumn &codes, const VortexDecodedColumn &values,
                      VortexDecodedColumn &out, std::string *err) {
    if (!VortexPTypeIsInt(codes.ptype)) return SetFail(err, "dict codes must be int");
    const size_t n = static_cast<size_t>(codes.row_count);
    out.InitEmpty(values.kind, values.ptype, codes.row_count);
    const bool need_v = !codes.validity.empty() || !values.validity.empty();
    if (need_v) out.validity.assign(n, 0u);
    const bool is_str = (values.kind == VortexTypeKind::UTF8 ||
                         values.kind == VortexTypeKind::BINARY);
    for (size_t i = 0; i < n; ++i) {
        bool ok = false;
        size_t c = 0;
        if (codes.IsValid(i)) {
            uint64_t code = 0;
            if (!codes.ReadIntIndex(i, code) || code >= values.row_count) {
                return SetFail(err, "dict code out of bounds");
            }
            c = static_cast<size_t>(code);
            ok = values.IsValid(c);
        }
        if (need_v) out.validity[i] = ok ? 1u : 0u;
        if (ok) {
            if (is_str) {
                if (!out.AppendStrFrom(values, c)) return SetFail(err, "string column > 4 GB");
            } else {
                out.CopyFixedFrom(values, c, i);
            }
        }
        if (is_str) out.str_offsets[i + 1u] = static_cast<uint32_t>(out.str_bytes.size());
    }
    return true;
}

bool DecodeArrayNodeRecursive(const ParsedFlatSegment &seg,
                              const std::vector<std::string> &array_specs,
                              const FlatBufTable &node, VortexTypeKind kind, VortexPType ptype,
                              uint64_t row_count, uint32_t depth, VortexDecodedColumn &out,
                              std::string *err);

bool DecodeAndApplyValidity(const ParsedFlatSegment &seg,
                            const std::vector<std::string> &array_specs,
                            const FlatBufTable &vnode, uint64_t row_count, uint32_t depth,
                            VortexDecodedColumn &target, std::string *err) {
    VortexDecodedColumn vcol;
    if (!DecodeArrayNodeRecursive(seg, array_specs, vnode, VortexTypeKind::BOOL,
                                  VortexPType::INVALID, row_count, depth + 1u, vcol, err)) {
        return false;
    }
    return target.ApplyValidity(vcol) ? true : SetFail(err, "validity child mismatch");
}

bool DecodeArrayNodeRecursive(const ParsedFlatSegment &seg,
                              const std::vector<std::string> &array_specs,
                              const FlatBufTable &node, VortexTypeKind kind, VortexPType ptype,
                              uint64_t row_count, uint32_t depth, VortexDecodedColumn &out,
                              std::string *err) {
    if (depth > kMaxRecursionDepth) return SetFail(err, "encoding nesting exceeds max depth");
    uint16_t enc_idx = 0;
    const uint8_t *mptr = nullptr;
    size_t mlen = 0;
    bool mpres = false;
    std::vector<FlatBufTable> ch;
    std::vector<uint16_t> bi;
    if (!node.GetU16(0u, 0u, enc_idx) || enc_idx >= array_specs.size() ||
        !node.GetBytes(1u, mptr, mlen, mpres) || !node.GetTableVector(2u, ch) ||
        !node.GetU16Vector(3u, bi)) {
        return SetFail(err, "corrupt ArrayNode header");
    }
    for (size_t i = 0; i < bi.size(); ++i) {
        if (bi[i] >= seg.buffers.size()) return SetFail(err, "buffer index out of bounds");
    }
    const std::string &enc = array_specs[enc_idx];

    if (enc == "vortex.null") {
        out.InitEmpty(kind, ptype, row_count);
        out.validity.assign(static_cast<size_t>(row_count), 0u);
        return true;
    }
    if (enc == "vortex.constant") {
        VortexScalarValue sv;
        if (bi.size() != 1u || !ParseScalarValueProto(seg.buffers[bi[0]].ptr, seg.buffers[bi[0]].len, sv)) {
            return SetFail(err, "corrupt vortex.constant");
        }
        return FillColumnWithScalar(out, kind, ptype, row_count, sv, err);
    }
    if (enc == "vortex.primitive") {
        const uint8_t wb = VortexPTypeWidthBytes(ptype);
        if (kind != VortexTypeKind::PRIMITIVE || bi.size() != 1u || wb == 0u ||
            ptype == VortexPType::F16 || ch.size() > 1u) {
            return SetFail(err, "invalid vortex.primitive");
        }
        const SegmentBufferSlice &sb = seg.buffers[bi[0]];
        if (row_count > sb.len / wb) return SetFail(err, "vortex.primitive buffer truncated");
        out.InitEmpty(kind, ptype, row_count);
        for (size_t i = 0; i < static_cast<size_t>(row_count); ++i) {
            const uint8_t *p = sb.ptr + i * wb;
            if (VortexPTypeIsUnsignedInt(ptype)) {
                out.u64_values[i] = (wb == 1u) ? p[0] : (wb == 2u) ? LoadLE16(p)
                                    : (wb == 4u) ? LoadLE32(p) : LoadLE64(p);
            } else if (VortexPTypeIsSignedInt(ptype)) {
                out.i64_values[i] = (wb == 1u) ? static_cast<int8_t>(p[0]) : (wb == 2u) ? LoadLEI16(p)
                                    : (wb == 4u) ? LoadLEI32(p) : LoadLEI64(p);
            } else if (ptype == VortexPType::F32) out.f32_values[i] = LoadLEF32(p);
            else out.f64_values[i] = LoadLEF64(p);
        }
        return ch.empty() || DecodeAndApplyValidity(seg, array_specs, ch[0], row_count, depth, out, err);
    }
    if (enc == "vortex.bool") {
        ProtoSimpleFields mf;
        if (kind != VortexTypeKind::BOOL || bi.size() != 1u || ch.size() > 1u ||
            !ParseProtoSimpleFields(mptr, mlen, mf)) {
            return SetFail(err, "invalid vortex.bool");
        }
        const SegmentBufferSlice &sb = seg.buffers[bi[0]];
        if ((mf.v[1] + row_count + 7u) / 8u > sb.len) return SetFail(err, "vortex.bool truncated");
        out.InitEmpty(kind, ptype, row_count);
        for (size_t i = 0; i < static_cast<size_t>(row_count); ++i) {
            const uint64_t bp = mf.v[1] + i;
            out.bool_values[i] = static_cast<uint8_t>((sb.ptr[bp >> 3] >> (bp & 7u)) & 1u);
        }
        return ch.empty() || DecodeAndApplyValidity(seg, array_specs, ch[0], row_count, depth, out, err);
    }
    if (enc == "vortex.sequence") {
        ProtoSimpleFields mf;
        VortexScalarValue bsv;
        VortexScalarValue msv;
        uint64_t bu = 0;
        uint64_t mu = 0;
        if (kind != VortexTypeKind::PRIMITIVE || !VortexPTypeIsInt(ptype) ||
            !ParseProtoSimpleFields(mptr, mlen, mf) || !mf.has_b[1] || !mf.has_b[2] ||
            !ParseScalarValueProto(mf.b_ptr[1], mf.b_len[1], bsv) ||
            !ParseScalarValueProto(mf.b_ptr[2], mf.b_len[2], msv) || !bsv.AsU64(bu) || !msv.AsU64(mu)) {
            return SetFail(err, "invalid vortex.sequence");
        }
        const uint8_t wb = VortexPTypeWidthBytes(ptype);
        out.InitEmpty(kind, ptype, row_count);
        for (size_t i = 0; i < static_cast<size_t>(row_count); ++i) {
            const uint64_t raw = bu + static_cast<uint64_t>(i) * mu;
            if (VortexPTypeIsUnsignedInt(ptype)) out.u64_values[i] = VortexMaskWidthBits(raw, wb);
            else out.i64_values[i] = VortexSignExtendBits(raw, wb);
        }
        return true;
    }
    if (enc == "vortex.sparse") {
        ProtoSimpleFields mf;
        VortexScalarValue fsv;
        VortexPatchesMeta pm;
        if (bi.size() != 1u || ch.size() < 2u ||
            !ParseScalarValueProto(seg.buffers[bi[0]].ptr, seg.buffers[bi[0]].len, fsv) ||
            !ParseProtoSimpleFields(mptr, mlen, mf) || !mf.has_b[1] ||
            !ParsePatchesMetaProto(mf.b_ptr[1], mf.b_len[1], pm)) {
            return SetFail(err, "invalid vortex.sparse");
        }
        VortexDecodedColumn ic;
        VortexDecodedColumn vc;
        return FillColumnWithScalar(out, kind, ptype, row_count, fsv, err) &&
               DecodeArrayNodeRecursive(seg, array_specs, ch[0], VortexTypeKind::PRIMITIVE,
                                        static_cast<VortexPType>(pm.indices_ptype), pm.len,
                                        depth + 1u, ic, err) &&
               DecodeArrayNodeRecursive(seg, array_specs, ch[1], kind, ptype, pm.len, depth + 1u,
                                        vc, err) &&
               ApplyPatchesToColumn(ic, vc, pm.offset, out, err);
    }
    if (enc == "fastlanes.bitpacked") {
        ProtoSimpleFields mf;
        VortexPatchesMeta pm;
        if (kind != VortexTypeKind::PRIMITIVE || !VortexPTypeIsInt(ptype) ||
            !ParseProtoSimpleFields(mptr, mlen, mf) || mf.v[1] > 64u || mf.v[2] >= 1024u) {
            return SetFail(err, "invalid fastlanes.bitpacked");
        }
        if (mf.has_b[3] && !ParsePatchesMetaProto(mf.b_ptr[3], mf.b_len[3], pm)) {
            return SetFail(err, "corrupt fastlanes.bitpacked patches");
        }
        const uint32_t bw = static_cast<uint32_t>(mf.v[1]);
        const uint32_t off = static_cast<uint32_t>(mf.v[2]);
        const uint8_t wb = VortexPTypeWidthBytes(ptype);
        const uint8_t *pptr = nullptr;
        size_t plen = 0;
        if (bw > 0u) {
            if (bi.empty()) return SetFail(err, "fastlanes.bitpacked missing buffer");
            pptr = seg.buffers[bi[0]].ptr;
            plen = seg.buffers[bi[0]].len;
        }
        out.InitEmpty(kind, ptype, row_count);
        const size_t nchunks =
            static_cast<size_t>((static_cast<uint64_t>(off) + row_count + 1023u) / 1024u);
        uint64_t cvals[1024];
        uint64_t written = 0;
        for (size_t c = 0; c < nchunks && written < row_count; ++c) {
            if (!UnpackFastLanesChunk(pptr, plen, c, wb, bw, cvals)) {
                return SetFail(err, "fastlanes.bitpacked buffer truncated");
            }
            const size_t sc = (c == 0u) ? static_cast<size_t>(off) : 0u;
            const size_t take = static_cast<size_t>(
                std::min<uint64_t>(static_cast<uint64_t>(1024u - sc), row_count - written));
            for (size_t j = 0; j < take; ++j) {
                if (VortexPTypeIsUnsignedInt(ptype)) {
                    out.u64_values[static_cast<size_t>(written) + j] =
                        VortexMaskWidthBits(cvals[sc + j], wb);
                } else {
                    out.i64_values[static_cast<size_t>(written) + j] =
                        VortexSignExtendBits(cvals[sc + j], wb);
                }
            }
            written += take;
        }
        size_t next_ch = 0;
        if (pm.present) {
            VortexDecodedColumn pi;
            VortexDecodedColumn pv;
            if (ch.size() < 2u ||
                !DecodeArrayNodeRecursive(seg, array_specs, ch[0], VortexTypeKind::PRIMITIVE,
                                          static_cast<VortexPType>(pm.indices_ptype), pm.len,
                                          depth + 1u, pi, err) ||
                !DecodeArrayNodeRecursive(seg, array_specs, ch[1], kind, ptype, pm.len, depth + 1u,
                                          pv, err) ||
                !ApplyPatchesToColumn(pi, pv, pm.offset, out, err)) {
                return false;
            }
            next_ch = (pm.chunk_offsets_len > 0u) ? 3u : 2u;
        }
        if (next_ch < ch.size()) {
            if (ch.size() != next_ch + 1u) return SetFail(err, "fastlanes.bitpacked child count");
            return DecodeAndApplyValidity(seg, array_specs, ch[next_ch], row_count, depth, out, err);
        }
        return true;
    }
    if (enc == "fastlanes.for") {
        VortexScalarValue rsv;
        uint64_t ref_u = 0;
        if (kind != VortexTypeKind::PRIMITIVE || !VortexPTypeIsInt(ptype) || ch.size() != 1u ||
            !mpres || !ParseScalarValueProto(mptr, mlen, rsv) || !rsv.AsU64(ref_u) ||
            !DecodeArrayNodeRecursive(seg, array_specs, ch[0], kind, ptype, row_count, depth + 1u,
                                      out, err)) {
            return SetFail(err, "invalid fastlanes.for");
        }
        const uint8_t wb = VortexPTypeWidthBytes(ptype);
        for (size_t i = 0; i < static_cast<size_t>(row_count); ++i) {
            if (VortexPTypeIsUnsignedInt(ptype)) {
                out.u64_values[i] = VortexMaskWidthBits(out.u64_values[i] + ref_u, wb);
            } else {
                out.i64_values[i] =
                    VortexSignExtendBits(static_cast<uint64_t>(out.i64_values[i]) + ref_u, wb);
            }
        }
        return true;
    }
    if (enc == "fastlanes.delta") {
        ProtoSimpleFields mf;
        if (kind != VortexTypeKind::PRIMITIVE || !VortexPTypeIsInt(ptype) || ch.size() != 2u ||
            !ParseProtoSimpleFields(mptr, mlen, mf) || mf.v[2] + row_count > mf.v[1]) {
            return SetFail(err, "invalid fastlanes.delta");
        }
        const uint64_t dlen = mf.v[1];
        const uint64_t off = mf.v[2];
        const uint8_t wb = VortexPTypeWidthBytes(ptype);
        const uint32_t ebits = static_cast<uint32_t>(wb) * 8u;
        const uint32_t lanes = 1024u / ebits;
        const uint64_t nchunks = (dlen + 1023u) / 1024u;
        VortexDecodedColumn bcol;
        VortexDecodedColumn dcol;
        if (!DecodeArrayNodeRecursive(seg, array_specs, ch[0], kind, ptype, nchunks * lanes,
                                      depth + 1u, bcol, err) ||
            !DecodeArrayNodeRecursive(seg, array_specs, ch[1], kind, ptype, dlen, depth + 1u, dcol,
                                      err)) {
            return false;
        }
        auto get_u = [&](const VortexDecodedColumn &c, size_t idx) -> uint64_t {
            return VortexPTypeIsUnsignedInt(ptype) ? c.u64_values[idx]
                                                   : static_cast<uint64_t>(c.i64_values[idx]);
        };
        std::vector<uint64_t> full(static_cast<size_t>(dlen), 0u);
        for (uint64_t c = 0; c < nchunks; ++c) {
            const uint64_t cs = c * 1024u;
            const uint64_t cl = std::min<uint64_t>(1024u, dlen - cs);
            if (cl == 1024u) {
                for (uint32_t l = 0; l < lanes; ++l) {
                    uint64_t prev = get_u(bcol, static_cast<size_t>(c * lanes + l));
                    for (uint32_t r = 0; r < ebits; ++r) {
                        const size_t idx = static_cast<size_t>(
                            cs + (r & 7u) * 128u + kFastLanesOrder[r >> 3] * 16u + l);
                        prev = VortexMaskWidthBits(prev + get_u(dcol, idx), wb);
                        full[idx] = prev;
                    }
                }
            } else {
                uint64_t prev = get_u(bcol, static_cast<size_t>(c * lanes));
                for (uint64_t j = 0; j < cl; ++j) {
                    prev = VortexMaskWidthBits(prev + get_u(dcol, static_cast<size_t>(cs + j)), wb);
                    full[static_cast<size_t>(cs + j)] = prev;
                }
            }
        }
        out.InitEmpty(kind, ptype, row_count);
        if (!dcol.validity.empty()) out.validity.assign(static_cast<size_t>(row_count), 1u);
        for (size_t i = 0; i < static_cast<size_t>(row_count); ++i) {
            const size_t si = static_cast<size_t>(off + i);
            if (VortexPTypeIsUnsignedInt(ptype)) out.u64_values[i] = full[si];
            else out.i64_values[i] = VortexSignExtendBits(full[si], wb);
            if (!out.validity.empty()) out.validity[i] = dcol.validity[si];
        }
        return true;
    }
    if (enc == "vortex.runend" || enc == "vortex.rle") {
        ProtoSimpleFields mf;
        VortexPType ends_pt = VortexPType::U8;
        if (ch.size() != 2u || !ParseProtoSimpleFields(mptr, mlen, mf) ||
            !VortexByteToPType(mf.v[1], ends_pt)) {
            return SetFail(err, "invalid vortex.runend");
        }
        VortexDecodedColumn ec;
        VortexDecodedColumn vc;
        if (!DecodeArrayNodeRecursive(seg, array_specs, ch[0], VortexTypeKind::PRIMITIVE, ends_pt,
                                      mf.v[2], depth + 1u, ec, err) ||
            !DecodeArrayNodeRecursive(seg, array_specs, ch[1], kind, ptype, mf.v[2], depth + 1u, vc,
                                      err)) {
            return false;
        }
        out.InitEmpty(kind, ptype, row_count);
        const bool need_v = !vc.validity.empty();
        if (need_v) out.validity.assign(static_cast<size_t>(row_count), 0u);
        const bool is_str = (kind == VortexTypeKind::UTF8 || kind == VortexTypeKind::BINARY);
        uint64_t cursor = mf.v[3];
        uint64_t opos = 0;
        for (size_t r = 0; r < static_cast<size_t>(mf.v[2]) && opos < row_count; ++r) {
            uint64_t rend = 0;
            if (!ec.ReadIntIndex(r, rend) || rend < cursor) return SetFail(err, "corrupt runend");
            const uint64_t tend = std::min<uint64_t>(rend - mf.v[3], row_count);
            const bool v_ok = vc.IsValid(r);
            for (; opos < tend; ++opos) {
                const size_t oi = static_cast<size_t>(opos);
                if (need_v) out.validity[oi] = v_ok ? 1u : 0u;
                if (is_str) {
                    if (v_ok && !out.AppendStrFrom(vc, r)) return SetFail(err, "string > 4 GB");
                    out.str_offsets[oi + 1u] = static_cast<uint32_t>(out.str_bytes.size());
                } else {
                    out.CopyFixedFrom(vc, r, oi);
                }
            }
            cursor = rend;
        }
        return (opos == row_count) ? true : SetFail(err, "vortex.runend truncated");
    }
    if (enc == "vortex.dict") {
        ProtoSimpleFields mf;
        VortexPType cpt = VortexPType::U8;
        if (ch.size() != 2u || !ParseProtoSimpleFields(mptr, mlen, mf) ||
            !VortexByteToPType(mf.v[2], cpt)) {
            return SetFail(err, "invalid vortex.dict");
        }
        VortexDecodedColumn cc;
        VortexDecodedColumn vc;
        return DecodeArrayNodeRecursive(seg, array_specs, ch[0], VortexTypeKind::PRIMITIVE, cpt,
                                        row_count, depth + 1u, cc, err) &&
               DecodeArrayNodeRecursive(seg, array_specs, ch[1], kind, ptype, mf.v[1], depth + 1u,
                                        vc, err) &&
               GatherDictionary(cc, vc, out, err);
    }
    if (enc == "vortex.fsst") {
        ProtoSimpleFields mf;
        VortexPType ul_pt = VortexPType::U8;
        VortexPType co_pt = VortexPType::U8;
        if ((kind != VortexTypeKind::UTF8 && kind != VortexTypeKind::BINARY) || bi.size() != 3u ||
            ch.size() < 2u || ch.size() > 3u || !ParseProtoSimpleFields(mptr, mlen, mf) ||
            !VortexByteToPType(mf.v[1], ul_pt) || !VortexByteToPType(mf.v[2], co_pt)) {
            return SetFail(err, "invalid vortex.fsst");
        }
        const SegmentBufferSlice &sb = seg.buffers[bi[0]];
        const SegmentBufferSlice &lb = seg.buffers[bi[1]];
        const SegmentBufferSlice &cb = seg.buffers[bi[2]];
        const size_t nsyms = sb.len / 8u;
        if ((sb.len % 8u) != 0u || nsyms > 255u || lb.len != nsyms) {
            return SetFail(err, "corrupt vortex.fsst symbol table");
        }
        uint64_t syms[256] = {};
        uint8_t slens[256] = {};
        for (size_t s = 0; s < nsyms; ++s) {
            syms[s] = LoadLE64(sb.ptr + s * 8u);
            slens[s] = lb.ptr[s];
            if (slens[s] > 8u) return SetFail(err, "vortex.fsst symbol len > 8");
        }
        VortexDecodedColumn ulc;
        VortexDecodedColumn coc;
        VortexDecodedColumn vcol;
        const bool has_v = (ch.size() == 3u);
        if (!DecodeArrayNodeRecursive(seg, array_specs, ch[0], VortexTypeKind::PRIMITIVE, ul_pt,
                                      row_count, depth + 1u, ulc, err) ||
            !DecodeArrayNodeRecursive(seg, array_specs, ch[1], VortexTypeKind::PRIMITIVE, co_pt,
                                      row_count + 1u, depth + 1u, coc, err) ||
            (has_v && !DecodeArrayNodeRecursive(seg, array_specs, ch[2], VortexTypeKind::BOOL,
                                                VortexPType::INVALID, row_count, depth + 1u, vcol,
                                                err))) {
            return false;
        }
        out.InitEmpty(kind, ptype, row_count);
        if (has_v) out.validity.assign(static_cast<size_t>(row_count), 0u);
        for (size_t i = 0; i < static_cast<size_t>(row_count); ++i) {
            const bool valid = !has_v || (vcol.IsValid(i) && vcol.bool_values[i] != 0u);
            if (has_v) out.validity[i] = valid ? 1u : 0u;
            if (valid) {
                uint64_t cs = 0;
                uint64_t ce = 0;
                uint64_t ulen = 0;
                if (!coc.ReadIntIndex(i, cs) || !coc.ReadIntIndex(i + 1u, ce) ||
                    !ulc.ReadIntIndex(i, ulen) || cs > ce || ce > cb.len) {
                    return SetFail(err, "vortex.fsst offset out of bounds");
                }
                const size_t before = out.str_bytes.size();
                for (size_t p = static_cast<size_t>(cs); p < static_cast<size_t>(ce);) {
                    const uint8_t code = cb.ptr[p++];
                    if (code == 255u) {
                        if (p >= static_cast<size_t>(ce)) return SetFail(err, "fsst escape eof");
                        out.str_bytes.push_back(cb.ptr[p++]);
                    } else if (code < nsyms) {
                        uint64_t sym = syms[code];
                        for (uint8_t b = 0; b < slens[code]; ++b) {
                            out.str_bytes.push_back(static_cast<uint8_t>(sym & 0xFFu));
                            sym >>= 8;
                        }
                    } else {
                        return SetFail(err, "vortex.fsst symbol code out of bounds");
                    }
                }
                if (out.str_bytes.size() - before != static_cast<size_t>(ulen)) {
                    return SetFail(err, "vortex.fsst decoded length mismatch");
                }
            }
            out.str_offsets[i + 1u] = static_cast<uint32_t>(out.str_bytes.size());
        }
        return true;
    }
    if (enc == "vortex.varbinview") {
        if ((kind != VortexTypeKind::UTF8 && kind != VortexTypeKind::BINARY) || bi.empty() ||
            ch.size() > 1u || row_count > seg.buffers[bi.back()].len / 16u) {
            return SetFail(err, "invalid vortex.varbinview");
        }
        const SegmentBufferSlice &vb = seg.buffers[bi.back()];
        out.InitEmpty(kind, ptype, row_count);
        if (!ch.empty() && !DecodeAndApplyValidity(seg, array_specs, ch[0], row_count, depth, out, err)) {
            return false;
        }
        const size_t ndb = bi.size() - 1u;
        for (size_t i = 0; i < static_cast<size_t>(row_count); ++i) {
            if (out.IsValid(i)) {
                const uint8_t *vp = vb.ptr + i * 16u;
                const uint32_t sl = LoadLE32(vp);
                if (sl <= 12u) {
                    out.str_bytes.insert(out.str_bytes.end(), vp + 4u, vp + 4u + sl);
                } else {
                    const uint32_t db_i = LoadLE32(vp + 8u);
                    const uint32_t db_o = LoadLE32(vp + 12u);
                    if (db_i >= ndb || !CheckRange(db_o, sl, seg.buffers[bi[db_i]].len)) {
                        return SetFail(err, "vortex.varbinview slice out of bounds");
                    }
                    const uint8_t *dp = seg.buffers[bi[db_i]].ptr;
                    out.str_bytes.insert(out.str_bytes.end(), dp + db_o, dp + db_o + sl);
                }
            }
            out.str_offsets[i + 1u] = static_cast<uint32_t>(out.str_bytes.size());
        }
        return true;
    }
    if (enc == "vortex.varbin") {
        ProtoSimpleFields mf;
        VortexPType opt = VortexPType::U8;
        if ((kind != VortexTypeKind::UTF8 && kind != VortexTypeKind::BINARY) || bi.size() != 1u ||
            ch.empty() || ch.size() > 2u || !ParseProtoSimpleFields(mptr, mlen, mf) ||
            !VortexByteToPType(mf.v[1], opt)) {
            return SetFail(err, "invalid vortex.varbin");
        }
        VortexDecodedColumn ocol;
        if (!DecodeArrayNodeRecursive(seg, array_specs, ch[0], VortexTypeKind::PRIMITIVE, opt,
                                      row_count + 1u, depth + 1u, ocol, err)) {
            return false;
        }
        out.InitEmpty(kind, ptype, row_count);
        if (ch.size() == 2u && !DecodeAndApplyValidity(seg, array_specs, ch[1], row_count, depth, out, err)) {
            return false;
        }
        const SegmentBufferSlice &db = seg.buffers[bi[0]];
        for (size_t i = 0; i < static_cast<size_t>(row_count); ++i) {
            if (out.IsValid(i)) {
                uint64_t s = 0;
                uint64_t e = 0;
                if (!ocol.ReadIntIndex(i, s) || !ocol.ReadIntIndex(i + 1u, e) || s > e || e > db.len) {
                    return SetFail(err, "vortex.varbin offset out of bounds");
                }
                if (e > s) out.str_bytes.insert(out.str_bytes.end(), db.ptr + s, db.ptr + e);
            }
            out.str_offsets[i + 1u] = static_cast<uint32_t>(out.str_bytes.size());
        }
        return true;
    }
    if (enc == "vortex.alp") {
        ProtoSimpleFields mf;
        VortexPatchesMeta pm;
        if (kind != VortexTypeKind::PRIMITIVE || !VortexPTypeIsFloat(ptype) || ch.empty() ||
            !ParseProtoSimpleFields(mptr, mlen, mf)) {
            return SetFail(err, "invalid vortex.alp");
        }
        if (mf.has_b[3] && !ParsePatchesMetaProto(mf.b_ptr[3], mf.b_len[3], pm)) {
            return SetFail(err, "corrupt vortex.alp patches");
        }
        const VortexPType ept = (ptype == VortexPType::F32) ? VortexPType::I32 : VortexPType::I64;
        VortexDecodedColumn ecol;
        if (!DecodeArrayNodeRecursive(seg, array_specs, ch[0], VortexTypeKind::PRIMITIVE, ept,
                                      row_count, depth + 1u, ecol, err)) {
            return false;
        }
        out.InitEmpty(kind, ptype, row_count);
        out.validity = ecol.validity;
        if (ptype == VortexPType::F64) {
            if (mf.v[1] >= 24u || mf.v[2] >= 24u) return SetFail(err, "vortex.alp f64 exp");
            for (size_t i = 0; i < static_cast<size_t>(row_count); ++i) {
                out.f64_values[i] =
                    static_cast<double>(ecol.i64_values[i]) * kAlpF10F64[mf.v[2]] * kAlpIF10F64[mf.v[1]];
            }
        } else {
            if (mf.v[1] >= 11u || mf.v[2] >= 11u) return SetFail(err, "vortex.alp f32 exp");
            for (size_t i = 0; i < static_cast<size_t>(row_count); ++i) {
                out.f32_values[i] =
                    static_cast<float>(ecol.i64_values[i]) * kAlpF10F32[mf.v[2]] * kAlpIF10F32[mf.v[1]];
            }
        }
        if (pm.present) {
            VortexDecodedColumn pi;
            VortexDecodedColumn pv;
            if (ch.size() < 3u ||
                !DecodeArrayNodeRecursive(seg, array_specs, ch[1], VortexTypeKind::PRIMITIVE,
                                          static_cast<VortexPType>(pm.indices_ptype), pm.len,
                                          depth + 1u, pi, err) ||
                !DecodeArrayNodeRecursive(seg, array_specs, ch[2], kind, ptype, pm.len, depth + 1u,
                                          pv, err) ||
                !ApplyPatchesToColumn(pi, pv, pm.offset, out, err)) {
                return false;
            }
        }
        return true;
    }
    if (enc == "vortex.zigzag") {
        VortexDecodedColumn ucol;
        if (kind != VortexTypeKind::PRIMITIVE || !VortexPTypeIsSignedInt(ptype) || ch.size() != 1u ||
            !DecodeArrayNodeRecursive(seg, array_specs, ch[0], VortexTypeKind::PRIMITIVE,
                                      VortexSignedToUnsignedPType(ptype), row_count, depth + 1u,
                                      ucol, err)) {
            return SetFail(err, "invalid vortex.zigzag");
        }
        out.InitEmpty(kind, ptype, row_count);
        out.validity = ucol.validity;
        const uint8_t wb = VortexPTypeWidthBytes(ptype);
        for (size_t i = 0; i < static_cast<size_t>(row_count); ++i) {
            out.i64_values[i] = VortexSignExtendBits(
                static_cast<uint64_t>(ProtoReader::Unzigzag64(ucol.u64_values[i])), wb);
        }
        return true;
    }
    if (enc == "vortex.masked") {
        return (ch.size() == 2u) &&
               DecodeArrayNodeRecursive(seg, array_specs, ch[0], kind, ptype, row_count, depth + 1u,
                                        out, err) &&
               DecodeAndApplyValidity(seg, array_specs, ch[1], row_count, depth, out, err);
    }
    return SetFail(err, std::string("unsupported array encoding '") + enc + "'");
}

struct VortexSegmentPinGuard : public StoragePinGuard {
    std::vector<uint8_t> raw_segment;
    std::vector<uint64_t> validity_words;
    std::vector<uint32_t> str_offsets;
    std::vector<uint8_t> str_bytes;
    uint64_t fsst_sym_table[256];
    uint8_t fsst_sym_len[256];
    uint8_t fsst_sym_utf8_len[256];
    uint64_t fsst_sym_has_nl[4];

    VortexSegmentPinGuard() {
        std::memset(fsst_sym_table, 0, sizeof(fsst_sym_table));
        std::memset(fsst_sym_len, 0, sizeof(fsst_sym_len));
        std::memset(fsst_sym_utf8_len, 0, sizeof(fsst_sym_utf8_len));
        std::memset(fsst_sym_has_nl, 0, sizeof(fsst_sym_has_nl));
    }
};

void PopulateValidityWords(const std::vector<uint8_t> &validity, uint64_t row_count,
                           VortexSegmentPinGuard &guard, StorageValidityView &out,
                           bool &seg_has_null) {
    if (validity.empty()) {
        out.encoding = StorageValidityEncoding::ALL_VALID;
        seg_has_null = false;
        return;
    }
    uint64_t vcnt = 0;
    for (size_t i = 0; i < validity.size(); ++i) vcnt += (validity[i] != 0u) ? 1u : 0u;
    if (vcnt == row_count) {
        out.encoding = StorageValidityEncoding::ALL_VALID;
        seg_has_null = false;
        return;
    }
    if (vcnt == 0u) {
        out.encoding = StorageValidityEncoding::ALL_NULL;
        seg_has_null = true;
        return;
    }
    const size_t nw = static_cast<size_t>((row_count + 63u) / 64u);
    guard.validity_words.assign(nw, 0u);
    for (size_t i = 0; i < validity.size(); ++i) {
        if (validity[i] != 0u) guard.validity_words[i >> 6] |= (uint64_t(1) << (i & 63u));
    }
    out.encoding = StorageValidityEncoding::BITMASK_LSB;
    out.bitmask_words = guard.validity_words.data();
    out.bitmask_bytes = static_cast<uint32_t>(nw * sizeof(uint64_t));
    seg_has_null = true;
}

typedef std::function<bool(uint32_t, std::vector<uint8_t> &, std::string *)> SegReaderFn;

void CollectDataSegmentIds(const VortexLayoutNode &node, uint32_t depth,
                           std::vector<uint32_t> &seg_ids) {
    if (depth > kMaxRecursionDepth) {
        return;
    }
    if (node.encoding == "vortex.zoned" || node.encoding == "vortex.stats") {
        if (!node.children.empty()) {
            CollectDataSegmentIds(node.children[0], depth + 1u, seg_ids);
        }
        return;
    }
    if (node.encoding == "vortex.flat") {
        if (node.segments.size() == 1u) {
            seg_ids.push_back(node.segments[0]);
        }
        return;
    }
    for (size_t i = 0u; i < node.children.size(); ++i) {
        CollectDataSegmentIds(node.children[i], depth + 1u, seg_ids);
    }
}

void CollectStatsSegmentIds(const VortexLayoutNode &node, uint32_t depth,
                            std::vector<uint32_t> &seg_ids) {
    if (depth > kMaxRecursionDepth) {
        return;
    }
    if (node.encoding == "vortex.flat") {
        if (node.segments.size() == 1u) {
            seg_ids.push_back(node.segments[0]);
        }
        return;
    }
    if (node.encoding == "vortex.chunked") {
        for (size_t i = 0u; i < node.children.size(); ++i) {
            CollectStatsSegmentIds(node.children[i], depth + 1u, seg_ids);
        }
    }
}

const VortexLayoutNode *FindStatsWrapperNode(const VortexLayoutNode &node, uint32_t depth) {
    if (depth > kMaxRecursionDepth) {
        return nullptr;
    }
    if ((node.encoding == "vortex.stats" || node.encoding == "vortex.zoned") &&
        node.children.size() >= 2u) {
        return &node;
    }
    return nullptr;
}

// Parses Vortex `vortex.stats` / `vortex.zoned` layout metadata into present_stats bitset.
bool ParseVortexZonedStatsBitset(const std::vector<uint8_t> &meta, uint16_t &bitset_out) {
    bitset_out = 0u;
    if (meta.size() == 6u) {
        const uint32_t zone_len = LoadLE32(meta.data());
        const uint16_t bits = LoadLE16(meta.data() + 4u);
        if (zone_len > 0u) {
            bitset_out = bits;
            return true;
        }
    }
    if (!meta.empty()) {
        ProtoSimpleFields mf;
        if (ParseProtoSimpleFields(meta.data(), meta.size(), mf)) {
            if (mf.has_b[2] && mf.b_len[2] >= 1u && mf.b_len[2] <= 2u) {
                bitset_out = (mf.b_len[2] == 2u) ? LoadLE16(mf.b_ptr[2])
                                                 : static_cast<uint16_t>(mf.b_ptr[2][0]);
                return true;
            }
            if (mf.has_v[2] && mf.v[2] <= 0xFFFFULL) {
                bitset_out = static_cast<uint16_t>(mf.v[2]);
                return true;
            }
        }
    }
    if (meta.size() >= 6u) {
        const uint32_t zone_len = LoadLE32(meta.data());
        const uint16_t bits = LoadLE16(meta.data() + 4u);
        if (zone_len > 0u && (bits & 0xFE00u) == 0u) {
            bitset_out = bits;
            return true;
        }
    }
    return false;
}

struct VortexZonedStatFieldPlan {
    int max_field;
    int min_field;
    int null_count_field;
    int nan_count_field;
    size_t total_fields;

    VortexZonedStatFieldPlan()
        : max_field(-1),
          min_field(-1),
          null_count_field(-1),
          nan_count_field(-1),
          total_fields(0u) {}
};

bool BuildZonedStatFieldPlan(uint16_t bitset, bool with_truncated_flags,
                             VortexZonedStatFieldPlan &out) {
    out = VortexZonedStatFieldPlan();
    // Standard Vortex Stat enum IDs in ascending bit order:
    //   0: IsConstant, 1: IsSorted, 2: IsStrictSorted,
    //   3: Max (+ optional max_is_truncated), 4: Min (+ optional min_is_truncated),
    //   5: Sum, 6: NullCount, 7: UncompressedSizeInBytes, 8: NaNCount.
    if ((bitset & 0xFE00u) != 0u) {
        return false;
    }
    size_t cur = 0u;
    for (unsigned bit = 0u; bit <= 8u; ++bit) {
        if ((bitset & (1u << bit)) == 0u) {
            continue;
        }
        if (bit == 3u) {
            out.max_field = static_cast<int>(cur);
            cur += with_truncated_flags ? 2u : 1u;
        } else if (bit == 4u) {
            out.min_field = static_cast<int>(cur);
            cur += with_truncated_flags ? 2u : 1u;
        } else if (bit == 6u) {
            out.null_count_field = static_cast<int>(cur);
            cur += 1u;
        } else if (bit == 8u) {
            out.nan_count_field = static_cast<int>(cur);
            cur += 1u;
        } else {
            cur += 1u;
        }
    }
    out.total_fields = cur;
    return true;
}

bool ExtractScalarToNumeric(const VortexScalarValue &sv, const VortexColumnSchema &col,
                            bool &is_flt_out, int64_t &i64_out, double &f64_out) {
    is_flt_out = false;
    i64_out = 0;
    f64_out = 0.0;
    if (sv.is_null) {
        return false;
    }
    if (col.kind == VortexTypeKind::BOOL) {
        if (!sv.has_bool) { return false; }
        i64_out = sv.bool_val ? 1 : 0;
        return true;
    }
    if (col.kind == VortexTypeKind::PRIMITIVE) {
        if (VortexPTypeIsSignedInt(col.ptype)) {
            int64_t v = 0;
            if (!sv.AsI64(v)) { return false; }
            i64_out = VortexSignExtendBits(static_cast<uint64_t>(v), VortexPTypeWidthBytes(col.ptype));
            return true;
        }
        if (VortexPTypeIsUnsignedInt(col.ptype)) {
            uint64_t u = 0ULL;
            if (!sv.AsU64(u)) { return false; }
            u = VortexMaskWidthBits(u, VortexPTypeWidthBytes(col.ptype));
            if (u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                return false;
            }
            i64_out = static_cast<int64_t>(u);
            return true;
        }
        if (col.ptype == VortexPType::F32 && (sv.has_f32 || sv.has_f64)) {
            const double d = sv.has_f32 ? static_cast<double>(sv.f32_val) : sv.f64_val;
            if (std::isnan(d)) { return false; }
            is_flt_out = true;
            f64_out = d;
            return true;
        }
        if (col.ptype == VortexPType::F64 && (sv.has_f64 || sv.has_f32)) {
            const double d = sv.has_f64 ? sv.f64_val : static_cast<double>(sv.f32_val);
            if (std::isnan(d)) { return false; }
            is_flt_out = true;
            f64_out = d;
            return true;
        }
    }
    return false;
}

bool ExtractZonedStatsForColumn(const VortexLayoutNode &stats_wrapper,
                                const VortexColumnSchema &col,
                                const std::vector<std::string> &array_specs,
                                const std::unordered_map<uint32_t, std::vector<uint8_t> > &seg_cache,
                                StorageBlockStats &out_stats) {
    if (stats_wrapper.children.size() < 2u) {
        return false;
    }
    uint16_t bitset = 0u;
    if (!ParseVortexZonedStatsBitset(stats_wrapper.metadata, bitset)) {
        return false;
    }

    // Collect leaf flat segments of children[1] (the zone stats table).
    std::vector<const VortexLayoutNode *> zone_leaves;
    const VortexLayoutNode &stats_node = stats_wrapper.children[1];
    if (stats_node.encoding == "vortex.flat") {
        zone_leaves.push_back(&stats_node);
    } else if (stats_node.encoding == "vortex.chunked") {
        for (size_t i = 0u; i < stats_node.children.size(); ++i) {
            if (stats_node.children[i].encoding != "vortex.flat") {
                return false;
            }
            zone_leaves.push_back(&stats_node.children[i]);
        }
    } else {
        return false;
    }
    if (zone_leaves.empty()) {
        return false;
    }

    bool have_null_count = false;
    bool all_leaves_null = true;
    uint64_t total_nulls = 0ULL;
    bool have_nan_count = false;
    bool all_leaves_nan = true;
    uint64_t total_nans = 0ULL;
    bool have_min_i64 = false;
    bool have_max_i64 = false;
    int64_t min_i64 = std::numeric_limits<int64_t>::max();
    int64_t max_i64 = std::numeric_limits<int64_t>::min();
    bool have_min_f64 = false;
    bool have_max_f64 = false;
    double min_f64 = std::numeric_limits<double>::infinity();
    double max_f64 = -std::numeric_limits<double>::infinity();
    bool min_max_aborted = false;

    const bool numeric_supported =
        (col.kind == VortexTypeKind::BOOL) ||
        (col.kind == VortexTypeKind::PRIMITIVE && col.ptype != VortexPType::F16);

    for (size_t li = 0u; li < zone_leaves.size(); ++li) {
        const VortexLayoutNode *leaf = zone_leaves[li];
        if (leaf->segments.size() != 1u || leaf->row_count == 0u) {
            return false;
        }
        std::unordered_map<uint32_t, std::vector<uint8_t> >::const_iterator it =
            seg_cache.find(leaf->segments[0]);
        if (it == seg_cache.end()) {
            return false;
        }
        std::vector<uint8_t> copy = it->second;
        ParsedFlatSegment parsed;
        if (!ParseFlatSegmentBuffer(copy, parsed, nullptr)) {
            return false;
        }
        uint16_t eidx = 0u;
        std::vector<FlatBufTable> struct_fields;
        if (!parsed.root_node.GetU16(0u, 0u, eidx) || eidx >= array_specs.size() ||
            array_specs[eidx] != "vortex.struct" ||
            !parsed.root_node.GetTableVector(2u, struct_fields)) {
            return false;
        }

        VortexZonedStatFieldPlan plan;
        VortexZonedStatFieldPlan plan_with_t;
        VortexZonedStatFieldPlan plan_no_t;
        if (BuildZonedStatFieldPlan(bitset, true, plan_with_t) &&
            plan_with_t.total_fields == struct_fields.size()) {
            plan = plan_with_t;
        } else if (BuildZonedStatFieldPlan(bitset, false, plan_no_t) &&
                   plan_no_t.total_fields == struct_fields.size()) {
            plan = plan_no_t;
        } else {
            return false;
        }

        const uint64_t nzones = leaf->row_count;
        if (plan.null_count_field >= 0) {
            VortexDecodedColumn nc;
            if (!DecodeArrayNodeRecursive(parsed, array_specs,
                                          struct_fields[static_cast<size_t>(plan.null_count_field)],
                                          VortexTypeKind::PRIMITIVE, VortexPType::U64, nzones, 0u,
                                          nc, nullptr)) {
                return false;
            }
            bool all_valid = true;
            for (size_t z = 0u; z < static_cast<size_t>(nzones); ++z) {
                if (!nc.IsValid(z)) {
                    all_valid = false;
                    break;
                }
                total_nulls += nc.u64_values[z];
            }
            if (all_valid) {
                have_null_count = true;
            } else {
                all_leaves_null = false;
            }
        } else {
            all_leaves_null = false;
        }
        bool leaf_nan_ok = false;
        if (plan.nan_count_field >= 0) {
            VortexDecodedColumn nanc;
            if (DecodeArrayNodeRecursive(parsed, array_specs,
                                         struct_fields[static_cast<size_t>(plan.nan_count_field)],
                                         VortexTypeKind::PRIMITIVE, VortexPType::U64, nzones, 0u,
                                         nanc, nullptr)) {
                bool all_valid = true;
                for (size_t z = 0u; z < static_cast<size_t>(nzones); ++z) {
                    if (!nanc.IsValid(z)) {
                        all_valid = false;
                        break;
                    }
                    total_nans += nanc.u64_values[z];
                }
                if (all_valid) {
                    have_nan_count = true;
                    leaf_nan_ok = true;
                }
            }
        }
        if (!leaf_nan_ok) {
            all_leaves_nan = false;
        }

        if (numeric_supported && !min_max_aborted && (plan.min_field < 0 || plan.max_field < 0)) {
            min_max_aborted = true;
        } else if (numeric_supported && !min_max_aborted) {
            VortexDecodedColumn mn_col;
            VortexDecodedColumn mx_col;
            if (!DecodeArrayNodeRecursive(parsed, array_specs,
                                          struct_fields[static_cast<size_t>(plan.min_field)],
                                          col.kind, col.ptype, nzones, 0u, mn_col, nullptr) ||
                !DecodeArrayNodeRecursive(parsed, array_specs,
                                          struct_fields[static_cast<size_t>(plan.max_field)],
                                          col.kind, col.ptype, nzones, 0u, mx_col, nullptr)) {
                min_max_aborted = true;
            } else {
                for (size_t z = 0u; z < static_cast<size_t>(nzones); ++z) {
                    const bool mn_v = mn_col.IsValid(z);
                    const bool mx_v = mx_col.IsValid(z);
                    if (!mn_v && !mx_v) {
                        continue; // All-null zone
                    }
                    if (!mn_v || !mx_v) {
                        min_max_aborted = true;
                        break;
                    }
                    if (col.kind == VortexTypeKind::BOOL) {
                        const int64_t lo = (mn_col.bool_values[z] != 0u) ? 1 : 0;
                        const int64_t hi = (mx_col.bool_values[z] != 0u) ? 1 : 0;
                        min_i64 = have_min_i64 ? std::min(min_i64, lo) : lo;
                        max_i64 = have_max_i64 ? std::max(max_i64, hi) : hi;
                        have_min_i64 = true;
                        have_max_i64 = true;
                    } else if (VortexPTypeIsSignedInt(col.ptype)) {
                        const int64_t lo = mn_col.i64_values[z];
                        const int64_t hi = mx_col.i64_values[z];
                        min_i64 = have_min_i64 ? std::min(min_i64, lo) : lo;
                        max_i64 = have_max_i64 ? std::max(max_i64, hi) : hi;
                        have_min_i64 = true;
                        have_max_i64 = true;
                    } else if (VortexPTypeIsUnsignedInt(col.ptype)) {
                        const uint64_t lo_u = mn_col.u64_values[z];
                        const uint64_t hi_u = mx_col.u64_values[z];
                        const uint64_t lim =
                            static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
                        if (lo_u > lim || hi_u > lim) {
                            min_max_aborted = true;
                            break;
                        }
                        const int64_t lo = static_cast<int64_t>(lo_u);
                        const int64_t hi = static_cast<int64_t>(hi_u);
                        min_i64 = have_min_i64 ? std::min(min_i64, lo) : lo;
                        max_i64 = have_max_i64 ? std::max(max_i64, hi) : hi;
                        have_min_i64 = true;
                        have_max_i64 = true;
                    } else if (col.ptype == VortexPType::F32 || col.ptype == VortexPType::F64) {
                        const double lo = (col.ptype == VortexPType::F32)
                                              ? static_cast<double>(mn_col.f32_values[z])
                                              : mn_col.f64_values[z];
                        const double hi = (col.ptype == VortexPType::F32)
                                              ? static_cast<double>(mx_col.f32_values[z])
                                              : mx_col.f64_values[z];
                        if (std::isnan(lo) || std::isnan(hi)) {
                            min_max_aborted = true;
                            break;
                        }
                        min_f64 = have_min_f64 ? std::min(min_f64, lo) : lo;
                        max_f64 = have_max_f64 ? std::max(max_f64, hi) : hi;
                        have_min_f64 = true;
                        have_max_f64 = true;
                    }
                }
            }
        }
    }

    const bool exact_null_count = all_leaves_null && have_null_count;
    if (exact_null_count) {
        out_stats.has_null = (total_nulls > 0ULL);
        out_stats.all_null = (out_stats.row_count > 0u &&
                              total_nulls >= static_cast<uint64_t>(out_stats.row_count));
        out_stats.committed_exact = true;
    }

    if (!min_max_aborted && !out_stats.all_null) {
        if (have_min_i64 && have_max_i64 && min_i64 <= max_i64) {
            out_stats.has_min_max = true;
            out_stats.is_floating = false;
            out_stats.min_i64 = min_i64;
            out_stats.max_i64 = max_i64;
            out_stats.committed_exact = true;
        } else if (have_min_f64 && have_max_f64 && min_f64 <= max_f64 &&
                   all_leaves_nan && have_nan_count && total_nans == 0ULL) {
            out_stats.has_min_max = true;
            out_stats.is_floating = true;
            out_stats.min_f64 = min_f64;
            out_stats.max_f64 = max_f64;
            out_stats.committed_exact = true;
        }
    }
    return exact_null_count || out_stats.has_min_max;
}

void ApplyFileStatisticsFallback(const uint8_t *stats_buf, size_t stats_len,
                                 const std::vector<VortexColumnSchema> &columns,
                                 VortexBlockLayout &single_block) {
    if (!stats_buf || stats_len == 0u || single_block.col_stats.size() != columns.size()) {
        return;
    }
    FlatBufView view(stats_buf, stats_len);
    FlatBufTable root;
    std::vector<FlatBufTable> col_tables;
    if (!view.GetRootTable(root) || !root.GetTableVector(0u, col_tables) ||
        col_tables.size() != columns.size()) {
        return;
    }

    for (size_t c = 0u; c < columns.size(); ++c) {
        StorageBlockStats &st = single_block.col_stats[c];
        if (st.has_min_max) {
            continue; // Already populated from per-block vortex.stats / vortex.zoned.
        }
        const FlatBufTable &ct = col_tables[c];
        size_t pos_nc = 0u;
        bool has_nc = false;
        if (ct.FieldPos(8u, 8u, pos_nc, has_nc) && has_nc) {
            const uint64_t nc = LoadLE64(stats_buf + pos_nc);
            st.has_null = (nc > 0ULL);
            st.all_null = (st.row_count > 0u && nc >= static_cast<uint64_t>(st.row_count));
            st.committed_exact = true;
        }
        bool has_nan = false;
        size_t pos_nan = 0u;
        bool nan_present = false;
        if (ct.FieldPos(10u, 8u, pos_nan, nan_present) && nan_present) {
            has_nan = (LoadLE64(stats_buf + pos_nan) > 0ULL);
        }
        if (st.all_null || has_nan) {
            continue;
        }
        const uint8_t *mn_ptr = nullptr;
        size_t mn_len = 0u;
        bool mn_pres = false;
        const uint8_t *mx_ptr = nullptr;
        size_t mx_len = 0u;
        bool mx_pres = false;
        if (!ct.GetBytes(0u, mn_ptr, mn_len, mn_pres) || !mn_pres ||
            !ct.GetBytes(2u, mx_ptr, mx_len, mx_pres) || !mx_pres) {
            continue;
        }
        VortexScalarValue mn_sv;
        VortexScalarValue mx_sv;
        if (!ParseScalarValueProto(mn_ptr, mn_len, mn_sv) ||
            !ParseScalarValueProto(mx_ptr, mx_len, mx_sv)) {
            continue;
        }
        bool mn_flt = false, mx_flt = false;
        int64_t mn_i = 0, mx_i = 0;
        double mn_f = 0.0, mx_f = 0.0;
        if (ExtractScalarToNumeric(mn_sv, columns[c], mn_flt, mn_i, mn_f) &&
            ExtractScalarToNumeric(mx_sv, columns[c], mx_flt, mx_i, mx_f) &&
            mn_flt == mx_flt) {
            if (mn_flt && mn_f <= mx_f && nan_present && !has_nan) {
                st.has_min_max = true;
                st.is_floating = true;
                st.min_f64 = mn_f;
                st.max_f64 = mx_f;
                st.committed_exact = true;
            } else if (!mn_flt && mn_i <= mx_i) {
                st.has_min_max = true;
                st.is_floating = false;
                st.min_i64 = mn_i;
                st.max_i64 = mx_i;
                st.committed_exact = true;
            }
        }
    }
}

bool DecodeColumnLayoutRecursive(const VortexLayoutNode &node, VortexTypeKind kind,
                                 VortexPType ptype, const std::vector<std::string> &array_specs,
                                 const std::vector<VortexSegmentSpec> &segment_specs,
                                 uint32_t depth, const SegReaderFn &read_seg,
                                 VortexDecodedColumn &out, std::string *err) {
    if (depth > kMaxRecursionDepth) return SetFail(err, "layout nesting too deep");
    if (node.encoding == "vortex.zoned" || node.encoding == "vortex.stats") {
        return !node.children.empty()
                   ? DecodeColumnLayoutRecursive(node.children[0], kind, ptype, array_specs,
                                                 segment_specs, depth + 1u, read_seg, out, err)
                   : SetFail(err, "zoned/stats layout missing child");
    }
    if (node.encoding == "vortex.chunked") {
        out = VortexDecodedColumn();
        for (size_t i = 0; i < node.children.size(); ++i) {
            VortexDecodedColumn part;
            if (!DecodeColumnLayoutRecursive(node.children[i], kind, ptype, array_specs,
                                             segment_specs, depth + 1u, read_seg, part, err) ||
                !out.AppendColumn(part)) {
                return SetFail(err, "chunked column append failed");
            }
        }
        if (out.kind == VortexTypeKind::UNSUPPORTED) out.InitEmpty(kind, ptype, 0u);
        return true;
    }
    if (node.encoding == "vortex.dict") {
        ProtoSimpleFields mf;
        VortexPType cpt = VortexPType::U8;
        if (node.children.size() != 2u ||
            !ParseProtoSimpleFields(node.metadata.data(), node.metadata.size(), mf) ||
            !VortexByteToPType(mf.v[1], cpt) || !VortexPTypeIsInt(cpt)) {
            return SetFail(err, "invalid vortex.dict layout");
        }
        VortexDecodedColumn vc;
        VortexDecodedColumn cc;
        return DecodeColumnLayoutRecursive(node.children[0], kind, ptype, array_specs,
                                           segment_specs, depth + 1u, read_seg, vc, err) &&
               DecodeColumnLayoutRecursive(node.children[1], VortexTypeKind::PRIMITIVE, cpt,
                                           array_specs, segment_specs, depth + 1u, read_seg, cc,
                                           err) &&
               GatherDictionary(cc, vc, out, err);
    }
    if (node.encoding == "vortex.flat") {
        std::vector<uint8_t> raw;
        ParsedFlatSegment parsed;
        if (node.segments.size() != 1u || node.segments[0] >= segment_specs.size() ||
            !read_seg(node.segments[0], raw, err) || !ParseFlatSegmentBuffer(raw, parsed, err)) {
            return false;
        }
        return DecodeArrayNodeRecursive(parsed, array_specs, parsed.root_node, kind, ptype,
                                        node.row_count, 0u, out, err);
    }
    return SetFail(err, std::string("unsupported column layout '") + node.encoding + "'");
}

bool ParseFooterIntoMeta(const uint8_t *buf, size_t len, uint64_t file_size,
                         VortexCachedMetadata &meta, std::string *err) {
    FlatBufView view(buf, len);
    FlatBufTable root;
    std::vector<FlatBufTable> atbls;
    std::vector<FlatBufTable> ltbls;
    const uint8_t *sptr = nullptr;
    uint32_t scnt = 0;
    bool spres = false;
    if (!view.GetRootTable(root) || !root.GetTableVector(0u, atbls) ||
        !root.GetTableVector(1u, ltbls) ||
        !root.GetStructVectorBytes(2u, 16u, sptr, scnt, spres)) {
        return SetFail(err, "corrupt Footer FlatBuffer");
    }
    meta.array_specs.clear();
    meta.layout_specs.clear();
    meta.segment_specs.clear();
    for (size_t i = 0; i < atbls.size(); ++i) {
        std::string id;
        bool pres = false;
        if (!atbls[i].GetString(0u, id, pres) || !pres) return SetFail(err, "corrupt ArraySpec");
        meta.array_specs.push_back(id);
    }
    for (size_t i = 0; i < ltbls.size(); ++i) {
        std::string id;
        bool pres = false;
        if (!ltbls[i].GetString(0u, id, pres) || !pres) return SetFail(err, "corrupt LayoutSpec");
        meta.layout_specs.push_back(id);
    }
    meta.segment_specs.reserve(scnt);
    for (uint32_t i = 0; i < scnt; ++i) {
        const uint8_t *p = sptr + static_cast<size_t>(i) * 16u;
        VortexSegmentSpec sp;
        sp.offset = LoadLE64(p);
        sp.length = LoadLE32(p + 8u);
        sp.alignment_exponent = p[12];
        if (sp.offset > file_size || sp.length > file_size - sp.offset) {
            return SetFail(err, "Footer segment spec exceeds file size");
        }
        meta.segment_specs.push_back(sp);
    }
    return true;
}

bool ParseDTypeIntoMeta(const uint8_t *buf, size_t len, VortexCachedMetadata &meta,
                        std::string *err) {
    FlatBufView view(buf, len);
    FlatBufTable root;
    FlatBufTable stbl;
    uint8_t rtag = 0;
    bool spres = false;
    std::vector<std::string> names;
    std::vector<FlatBufTable> dtypes;
    if (!view.GetRootTable(root) || !root.GetU8(0u, 0u, rtag) || !root.GetTable(1u, stbl, spres) ||
        !spres || rtag != static_cast<uint8_t>(VortexTypeKind::STRUCT) ||
        !stbl.GetStringVector(0u, names) || !stbl.GetTableVector(1u, dtypes) ||
        names.size() != dtypes.size() || names.empty()) {
        return SetFail(err, "root DType must be a non-empty Struct schema");
    }
    meta.columns.clear();
    meta.columns.reserve(names.size());
    for (size_t i = 0; i < names.size(); ++i) {
        uint8_t tag = 0;
        FlatBufTable inner;
        bool ipres = false;
        if (!dtypes[i].GetU8(0u, 0u, tag) || !dtypes[i].GetTable(1u, inner, ipres) || !ipres) {
            return SetFail(err, "corrupt column DType");
        }
        VortexColumnSchema col;
        col.name = names[i];
        if (tag == static_cast<uint8_t>(VortexTypeKind::NULL_TYPE)) {
            col.kind = VortexTypeKind::NULL_TYPE;
            col.nullable = true;
        } else if (tag == static_cast<uint8_t>(VortexTypeKind::BOOL) ||
                   tag == static_cast<uint8_t>(VortexTypeKind::UTF8) ||
                   tag == static_cast<uint8_t>(VortexTypeKind::BINARY)) {
            col.kind = static_cast<VortexTypeKind>(tag);
            if (!inner.GetBool(0u, false, col.nullable)) return SetFail(err, "corrupt DType");
        } else if (tag == static_cast<uint8_t>(VortexTypeKind::PRIMITIVE)) {
            uint8_t ptr = 0;
            col.kind = VortexTypeKind::PRIMITIVE;
            if (!inner.GetU8(0u, 0u, ptr) || !inner.GetBool(1u, false, col.nullable) ||
                !VortexByteToPType(ptr, col.ptype) || col.ptype == VortexPType::F16) {
                return SetFail(err, "unsupported Primitive DType");
            }
        } else {
            return SetFail(err, std::string("unsupported nested column DType '") + names[i] + "'");
        }
        meta.columns.push_back(col);
    }
    return true;
}

bool ParseLayoutNodeInto(const FlatBufTable &tbl, const VortexCachedMetadata &meta,
                         VortexLayoutNode &out, uint32_t depth, std::string *err) {
    if (depth > kMaxRecursionDepth) return SetFail(err, "Layout tree too deep");
    uint16_t eidx = 0;
    const uint8_t *mptr = nullptr;
    size_t mlen = 0;
    bool mpres = false;
    std::vector<FlatBufTable> ctbls;
    if (!tbl.GetU16(0u, 0u, eidx) || eidx >= meta.layout_specs.size() ||
        !tbl.GetU64(1u, 0u, out.row_count) || !tbl.GetBytes(2u, mptr, mlen, mpres) ||
        !tbl.GetTableVector(3u, ctbls) || !tbl.GetU32Vector(4u, out.segments)) {
        return SetFail(err, "corrupt Layout node");
    }
    out.encoding = meta.layout_specs[eidx];
    out.metadata.assign(mptr, (mpres && mlen > 0u) ? (mptr + mlen) : mptr);
    for (size_t i = 0; i < out.segments.size(); ++i) {
        if (out.segments[i] >= meta.segment_specs.size()) return SetFail(err, "invalid segment index");
    }
    out.children.resize(ctbls.size());
    for (size_t i = 0; i < ctbls.size(); ++i) {
        if (!ParseLayoutNodeInto(ctbls[i], meta, out.children[i], depth + 1u, err)) return false;
    }
    return true;
}

bool ValidateColumnLayoutNode(const VortexLayoutNode &node, uint32_t depth, std::string *err) {
    if (depth > kMaxRecursionDepth) return SetFail(err, "column layout nesting too deep");
    if (node.encoding == "vortex.flat") {
        return (node.segments.size() == 1u) ? true : SetFail(err, "vortex.flat needs 1 segment");
    }
    if (node.encoding == "vortex.zoned" || node.encoding == "vortex.stats") {
        return !node.children.empty() ? ValidateColumnLayoutNode(node.children[0], depth + 1u, err)
                                      : SetFail(err, "zoned/stats missing child");
    }
    if (node.encoding == "vortex.chunked") {
        for (size_t i = 0; i < node.children.size(); ++i) {
            if (!ValidateColumnLayoutNode(node.children[i], depth + 1u, err)) return false;
        }
        return true;
    }
    if (node.encoding == "vortex.dict") {
        return (node.children.size() == 2u)
                   ? (ValidateColumnLayoutNode(node.children[0], depth + 1u, err) &&
                      ValidateColumnLayoutNode(node.children[1], depth + 1u, err))
                   : SetFail(err, "vortex.dict needs 2 children");
    }
    return SetFail(err, std::string("unsupported column layout '") + node.encoding + "'");
}

bool NormalizeRootLayoutIntoMeta(const VortexLayoutNode &root, VortexCachedMetadata &meta,
                                 std::string *err) {
    const VortexLayoutNode *cur = &root;
    for (uint32_t g = 0; cur->encoding == "vortex.zoned" || cur->encoding == "vortex.stats"; ++g) {
        if (cur->children.empty() || g >= kMaxRecursionDepth) return SetFail(err, "bad zoned root");
        cur = &cur->children[0];
    }
    meta.blocks.clear();
    meta.total_row_count = 0;
    auto add_blk = [&](const VortexLayoutNode &sn, uint64_t rs) -> bool {
        if (sn.encoding != "vortex.struct" || sn.children.size() != meta.columns.size()) {
            return SetFail(err, "struct layout column count mismatch");
        }
        VortexBlockLayout blk;
        blk.row_start = rs;
        blk.row_count = sn.row_count;
        blk.col_layouts = sn.children;
        blk.col_stats.resize(meta.columns.size());
        for (size_t c = 0; c < blk.col_layouts.size(); ++c) {
            if (!ValidateColumnLayoutNode(blk.col_layouts[c], 0u, err)) return false;
            StorageBlockStats &st = blk.col_stats[c];
            st.row_start = rs;
            st.row_count = static_cast<uint32_t>(sn.row_count);
            st.is_floating = (meta.columns[c].kind == VortexTypeKind::PRIMITIVE &&
                              VortexPTypeIsFloat(meta.columns[c].ptype));
            st.has_null = meta.columns[c].nullable;
            st.all_null = (meta.columns[c].kind == VortexTypeKind::NULL_TYPE);
        }
        meta.blocks.push_back(blk);
        meta.total_row_count += blk.row_count;
        return true;
    };
    if (cur->encoding == "vortex.struct") return add_blk(*cur, 0u);
    if (cur->encoding == "vortex.chunked") {
        for (size_t i = 0; i < cur->children.size(); ++i) {
            const VortexLayoutNode *ch = &cur->children[i];
            if (ch->encoding == "vortex.zoned" || ch->encoding == "vortex.stats") {
                if (ch->children.empty()) return SetFail(err, "chunked zoned missing child");
                ch = &ch->children[0];
            }
            if (!add_blk(*ch, meta.total_row_count)) return false;
        }
        return true;
    }
    return SetFail(err, std::string("unsupported root layout '") + cur->encoding + "'");
}

bool PinColumnLeavesFromSegMap(
    const VortexBlockLayout &blk, const VortexColumnSchema &col, uint32_t col_idx,
    const std::vector<std::string> &array_specs,
    const std::vector<VortexSegmentSpec> &segment_specs,
    const std::unordered_map<uint32_t, std::vector<uint8_t> > &seg_map,
    std::vector<StorageChunkView> &out_chunks, std::string *fail_reason) {
    out_chunks.clear();
    std::vector<const VortexLayoutNode *> leaves;
    std::vector<uint64_t> leaf_rs;
    std::function<bool(const VortexLayoutNode *, uint64_t, uint32_t)> collect;
    collect = [&](const VortexLayoutNode *n, uint64_t rs, uint32_t d) -> bool {
        if (d > kMaxRecursionDepth) return SetFail(fail_reason, "layout nesting too deep");
        if (n->encoding == "vortex.zoned" || n->encoding == "vortex.stats") {
            return !n->children.empty() && collect(&n->children[0], rs, d + 1u);
        }
        if (n->encoding == "vortex.chunked") {
            uint64_t cur = rs;
            for (size_t i = 0; i < n->children.size(); ++i) {
                if (!collect(&n->children[i], cur, d + 1u)) return false;
                cur += n->children[i].row_count;
            }
            return true;
        }
        if (n->encoding == "vortex.flat" || n->encoding == "vortex.dict") {
            leaves.push_back(n);
            leaf_rs.push_back(rs);
            return true;
        }
        return SetFail(fail_reason, std::string("unsupported column layout '") + n->encoding + "'");
    };
    if (!collect(&blk.col_layouts[col_idx], blk.row_start, 0u)) return false;

    auto seg_reader = [&](uint32_t sidx, std::vector<uint8_t> &buf, std::string *err) -> bool {
        std::unordered_map<uint32_t, std::vector<uint8_t> >::const_iterator it = seg_map.find(sidx);
        if (it == seg_map.end()) {
            return SetFail(err, "missing prefetched Vortex segment");
        }
        buf = it->second;
        return true;
    };

    for (size_t li = 0; li < leaves.size(); ++li) {
        const VortexLayoutNode *leaf = leaves[li];
        StorageChunkView view;
        view.row_start = leaf_rs[li];
        view.row_count = static_cast<uint32_t>(leaf->row_count);
        view.outer_codec = TENZZA_CODEC_NONE;
        view.is_floating = (col.kind == VortexTypeKind::PRIMITIVE && VortexPTypeIsFloat(col.ptype));
        view.is_signed = (col.kind == VortexTypeKind::PRIMITIVE && VortexPTypeIsSignedInt(col.ptype));
        view.value_width_bytes = (col.kind == VortexTypeKind::PRIMITIVE)
                                     ? VortexPTypeWidthBytes(col.ptype)
                                     : ((col.kind == VortexTypeKind::BOOL) ? 1u : 0u);
        view.seg_has_null = col.nullable;

        if (leaf->encoding == "vortex.dict") {
            VortexDecodedColumn decoded;
            if (!DecodeColumnLayoutRecursive(*leaf, col.kind, col.ptype, array_specs,
                                             segment_specs, 0u, seg_reader, decoded,
                                             fail_reason)) {
                return false;
            }
            std::shared_ptr<VortexSegmentPinGuard> guard(new VortexSegmentPinGuard());
            PopulateValidityWords(decoded.validity, decoded.row_count, *guard, view.validity,
                                  view.seg_has_null);
            if (col.kind == VortexTypeKind::UTF8 || col.kind == VortexTypeKind::BINARY) {
                guard->str_offsets.swap(decoded.str_offsets);
                guard->str_bytes.swap(decoded.str_bytes);
                view.encoding = StorageEncodingTag::UNCOMPRESSED_VARCHAR_FORWARD;
                view.idx_ptr = guard->str_offsets.data();
                view.idx_count = static_cast<uint32_t>(guard->str_offsets.size());
                view.bytes_ptr = guard->str_bytes.data();
                view.bytes_len = static_cast<uint32_t>(guard->str_bytes.size());
                view.uncompressed_bytes = guard->str_bytes.size();
            } else {
                view.encoding = StorageEncodingTag::LOCAL_DICT;
                view.uncompressed_bytes =
                    decoded.row_count * std::max<uint8_t>(1u, view.value_width_bytes);
            }
            view.pin_handle = guard;
            out_chunks.push_back(view);
            continue;
        }

        const uint32_t sidx = leaf->segments[0];
        view.file_offset = segment_specs[sidx].offset;
        view.file_bytes = segment_specs[sidx].length;
        std::vector<uint8_t> raw;
        ParsedFlatSegment parsed;
        uint16_t eidx = 0;
        const uint8_t *mptr = nullptr;
        size_t mlen = 0;
        bool mpres = false;
        std::vector<FlatBufTable> ch;
        std::vector<uint16_t> bufs;
        if (!seg_reader(sidx, raw, fail_reason) ||
            !ParseFlatSegmentBuffer(raw, parsed, fail_reason) ||
            !parsed.root_node.GetU16(0u, 0u, eidx) || eidx >= array_specs.size() ||
            !parsed.root_node.GetBytes(1u, mptr, mlen, mpres) ||
            !parsed.root_node.GetTableVector(2u, ch) || !parsed.root_node.GetU16Vector(3u, bufs)) {
            return SetFail(fail_reason, "corrupt flat segment ArrayNode");
        }
        const std::string &enc = array_specs[eidx];
        std::shared_ptr<VortexSegmentPinGuard> guard(new VortexSegmentPinGuard());
        guard->raw_segment.swap(parsed.raw);
        view.uncompressed_bytes =
            static_cast<uint64_t>(view.row_count) * std::max<uint8_t>(1u, view.value_width_bytes);

        if (enc == "vortex.constant" || enc == "vortex.null") {
            view.encoding = StorageEncodingTag::CONSTANT;
            if (enc == "vortex.null") {
                view.validity.encoding = StorageValidityEncoding::ALL_NULL;
                view.seg_has_null = true;
            } else if (!bufs.empty() && bufs[0] < parsed.buffers.size()) {
                VortexScalarValue sv;
                if (!ParseScalarValueProto(parsed.buffers[bufs[0]].ptr, parsed.buffers[bufs[0]].len,
                                           sv)) {
                    return SetFail(fail_reason, "corrupt vortex.constant scalar");
                }
                view.validity.encoding = sv.is_null ? StorageValidityEncoding::ALL_NULL
                                                    : StorageValidityEncoding::ALL_VALID;
                view.seg_has_null = sv.is_null;
                int64_t iv = 0;
                if (!sv.is_null && sv.AsI64(iv)) view.const_i64 = iv;
            }
        } else if (enc == "vortex.primitive") {
            if (bufs.empty() || bufs[0] >= parsed.buffers.size()) {
                return SetFail(fail_reason, "vortex.primitive missing buffer");
            }
            view.encoding = StorageEncodingTag::UNCOMPRESSED_FIXED;
            view.data_ptr = parsed.buffers[bufs[0]].ptr;
            view.data_bytes = parsed.buffers[bufs[0]].len;
            view.uncompressed_bytes = view.data_bytes;
        } else if (enc == "fastlanes.bitpacked") {
            ProtoSimpleFields mf;
            ParseProtoSimpleFields(mptr, mlen, mf);
            view.encoding = StorageEncodingTag::BITPACKING_FOR;
            view.bit_width = static_cast<uint8_t>(std::min<uint64_t>(mf.v[1], 64u));
            if (!bufs.empty() && bufs[0] < parsed.buffers.size()) {
                view.data_ptr = parsed.buffers[bufs[0]].ptr;
                view.data_bytes = parsed.buffers[bufs[0]].len;
            }
        } else if (enc == "fastlanes.for") {
            view.encoding = StorageEncodingTag::BITPACKING_FOR;
            VortexScalarValue rsv;
            int64_t ri = 0;
            if (mpres && ParseScalarValueProto(mptr, mlen, rsv) && rsv.AsI64(ri)) view.const_i64 = ri;
            if (!ch.empty()) {
                const uint8_t *cm = nullptr;
                size_t cl = 0;
                bool cp = false;
                std::vector<uint16_t> cbufs;
                if (ch[0].GetBytes(1u, cm, cl, cp) && cp) {
                    ProtoSimpleFields cmf;
                    ParseProtoSimpleFields(cm, cl, cmf);
                    view.bit_width = static_cast<uint8_t>(std::min<uint64_t>(cmf.v[1], 64u));
                }
                if (ch[0].GetU16Vector(3u, cbufs) && !cbufs.empty() &&
                    cbufs[0] < parsed.buffers.size()) {
                    view.data_ptr = parsed.buffers[cbufs[0]].ptr;
                    view.data_bytes = parsed.buffers[cbufs[0]].len;
                }
            }
        } else if (enc == "fastlanes.delta") {
            view.encoding = StorageEncodingTag::BITPACKING_DELTA_FOR;
        } else if (enc == "vortex.rle" || enc == "vortex.runend" || enc == "fastlanes.rle") {
            view.encoding = StorageEncodingTag::RLE;
        } else if (enc == "vortex.fsst") {
            if (bufs.size() < 3u || bufs[0] >= parsed.buffers.size() ||
                bufs[1] >= parsed.buffers.size() || bufs[2] >= parsed.buffers.size()) {
                return SetFail(fail_reason, "vortex.fsst missing buffers");
            }
            const SegmentBufferSlice &sb = parsed.buffers[bufs[0]];
            const SegmentBufferSlice &lb = parsed.buffers[bufs[1]];
            const SegmentBufferSlice &cb = parsed.buffers[bufs[2]];
            const size_t nsyms = sb.len / 8u;
            if ((sb.len % 8u) != 0u || nsyms > 255u || lb.len != nsyms) {
                return SetFail(fail_reason, "corrupt vortex.fsst symbols");
            }
            for (size_t s = 0; s < nsyms; ++s) {
                const uint64_t sym = LoadLE64(sb.ptr + s * 8u);
                const uint8_t sl = lb.ptr[s];
                guard->fsst_sym_table[s] = sym;
                guard->fsst_sym_len[s] = sl;
                uint8_t u8c = 0;
                for (uint8_t b = 0; b < sl && b < 8u; ++b) {
                    const uint8_t cch = static_cast<uint8_t>((sym >> (b * 8u)) & 0xFFu);
                    u8c += ((cch & 0xC0u) != 0x80u) ? 1u : 0u;
                    if (cch == '\n') guard->fsst_sym_has_nl[s >> 6] |= (uint64_t(1) << (s & 63u));
                }
                guard->fsst_sym_utf8_len[s] = u8c;
            }
            view.encoding = StorageEncodingTag::FSST;
            view.has_symtable = (nsyms > 0u) ? 1u : 0u;
            view.entry_count = static_cast<uint32_t>(nsyms);
            view.bytes_ptr = cb.ptr;
            view.bytes_len = static_cast<uint32_t>(cb.len);
            view.data_ptr = cb.ptr;
            view.data_bytes = cb.len;
            view.fsst_sym_table = guard->fsst_sym_table;
            view.fsst_sym_len = guard->fsst_sym_len;
            view.fsst_sym_utf8_len = guard->fsst_sym_utf8_len;
            view.fsst_sym_has_nl = guard->fsst_sym_has_nl;
        } else if (enc == "vortex.varbinview" || enc == "vortex.varbin") {
            view.encoding = StorageEncodingTag::UNCOMPRESSED_VARCHAR_FORWARD;
            if (!bufs.empty() && bufs[0] < parsed.buffers.size()) {
                view.bytes_ptr = parsed.buffers[bufs[0]].ptr;
                view.bytes_len = static_cast<uint32_t>(parsed.buffers[bufs[0]].len);
                view.data_ptr = view.bytes_ptr;
                view.data_bytes = view.bytes_len;
            }
        } else if (enc == "vortex.bool" || enc == "vortex.alp" || enc == "vortex.dict" ||
                   enc == "vortex.sparse" || enc == "vortex.sequence" || enc == "vortex.zigzag" ||
                   enc == "vortex.masked") {
            view.encoding = (col.kind == VortexTypeKind::UTF8 || col.kind == VortexTypeKind::BINARY)
                                ? StorageEncodingTag::UNCOMPRESSED_VARCHAR_FORWARD
                                : StorageEncodingTag::UNCOMPRESSED_FIXED;
            if (!bufs.empty() && bufs[0] < parsed.buffers.size()) {
                view.data_ptr = parsed.buffers[bufs[0]].ptr;
                view.data_bytes = parsed.buffers[bufs[0]].len;
            }
        } else {
            view.encoding = StorageEncodingTag::UNSUPPORTED_FAIL_CLOSED;
            view.fail_reason =
                std::string("UNSUPPORTED_VORTEX_LAYOUT: unsupported array encoding '") + enc + "'";
            return SetFail(fail_reason, view.fail_reason);
        }
        view.pin_handle = guard;
        out_chunks.push_back(view);
    }
    return true;
}

} // namespace

// ============================================================================
// VortexDirectAdapter Implementation
// ============================================================================

VortexDirectAdapter::VortexDirectAdapter()
    : fd_(-1), direct_fd_(-1), is_open_(false), metadata_cache_hit_(false), file_size_(0ULL) {}

VortexDirectAdapter::~VortexDirectAdapter() { Close(); }

void VortexDirectAdapter::Close() {
    if (direct_fd_ >= 0) {
        ::close(direct_fd_);
        direct_fd_ = -1;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    is_open_ = false;
    metadata_cache_hit_ = false;
    path_.clear();
    file_size_ = 0ULL;
    transport_.reset();
    meta_.reset();
}

IoTransportKind VortexDirectAdapter::TransportKind() const {
    return transport_ ? transport_->Kind() : IoTransportKind::PREAD;
}
uint16_t VortexDirectAdapter::FormatVersion() const { return meta_ ? meta_->format_version : 0u; }
uint64_t VortexDirectAdapter::GetTableIdentityHash() const { return meta_ ? meta_->table_identity_hash : 0ULL; }
uint64_t VortexDirectAdapter::GetTotalRowCount() const { return meta_ ? meta_->total_row_count : 0ULL; }
uint32_t VortexDirectAdapter::GetColumnCount() const {
    return meta_ ? static_cast<uint32_t>(meta_->columns.size()) : 0u;
}
uint32_t VortexDirectAdapter::GetBlockCount() const {
    return meta_ ? static_cast<uint32_t>(meta_->blocks.size()) : 0u;
}
const std::vector<VortexColumnSchema> &VortexDirectAdapter::Columns() const {
    static const std::vector<VortexColumnSchema> kEmpty;
    return meta_ ? meta_->columns : kEmpty;
}
const std::vector<std::string> &VortexDirectAdapter::ArraySpecs() const {
    static const std::vector<std::string> kEmpty;
    return meta_ ? meta_->array_specs : kEmpty;
}
const std::vector<std::string> &VortexDirectAdapter::LayoutSpecs() const {
    static const std::vector<std::string> kEmpty;
    return meta_ ? meta_->layout_specs : kEmpty;
}
const std::vector<VortexSegmentSpec> &VortexDirectAdapter::SegmentSpecs() const {
    static const std::vector<VortexSegmentSpec> kEmpty;
    return meta_ ? meta_->segment_specs : kEmpty;
}

bool VortexDirectAdapter::ReadFileSpansCoalesced(
    const std::vector<std::pair<uint64_t, uint64_t> > &spans,
    std::vector<std::vector<uint8_t> > &out_buffers, std::string *err) const {
    out_buffers.clear();
    out_buffers.resize(spans.size());
    if (spans.empty()) return true;
    if (fd_ < 0 || !transport_) return SetFail(err, "VortexDirectAdapter is not open");

    struct IndexedSpan { size_t orig_idx; uint64_t off; uint64_t len; };
    std::vector<IndexedSpan> sorted;
    sorted.reserve(spans.size());
    for (size_t i = 0u; i < spans.size(); ++i) {
        const uint64_t off = spans[i].first;
        const uint64_t len = spans[i].second;
        if (off > file_size_ || len > file_size_ - off) {
            return SetFail(err, "read range exceeds file size (truncated file)");
        }
        if (len == 0ULL) continue;
        IndexedSpan is = {i, off, len};
        sorted.push_back(is);
    }
    if (sorted.empty()) return true;

    std::sort(sorted.begin(), sorted.end(), [](const IndexedSpan &a, const IndexedSpan &b) {
        return (a.off != b.off) ? (a.off < b.off) : (a.len < b.len);
    });

    struct Group {
        uint64_t start, end, read_off, read_len;
        bool use_direct;
        size_t first_idx, end_idx;
        std::shared_ptr<VortexAlignedBuf> buf;
    };
    std::vector<Group> groups;
    const uint64_t direct_safe_limit = file_size_ & ~(kVortexDirectIoAlign - 1ULL);

    size_t idx = 0u;
    while (idx < sorted.size()) {
        Group g;
        g.start = sorted[idx].off;
        g.end = sorted[idx].off + sorted[idx].len;
        g.first_idx = idx++;
        while (idx < sorted.size()) {
            const uint64_t noff = sorted[idx].off;
            const uint64_t mend = std::max(g.end, noff + sorted[idx].len);
            if ((noff > g.end && noff - g.end >= kVortexCoalesceGapBytes) ||
                (mend - g.start) > kVortexMaxCoalescedSpanBytes) {
                break;
            }
            g.end = mend;
            ++idx;
        }
        g.end_idx = idx;
        const uint64_t astart = g.start & ~(kVortexDirectIoAlign - 1ULL);
        const uint64_t aend =
            (g.end + (kVortexDirectIoAlign - 1ULL)) & ~(kVortexDirectIoAlign - 1ULL);
        g.use_direct = (direct_fd_ >= 0) && (aend <= direct_safe_limit);
        g.read_off = g.use_direct ? astart : g.start;
        g.read_len = g.use_direct ? (aend - astart) : (g.end - g.start);
        g.buf.reset(new VortexAlignedBuf());
        if (!g.buf->Allocate(static_cast<size_t>(g.read_len), g.use_direct)) {
            return SetFail(err, "failed to allocate Vortex I/O buffer");
        }
        groups.push_back(g);
    }

    std::vector<IoReadRequest> reqs(groups.size());
    bool any_direct = false;
    for (size_t gi = 0u; gi < groups.size(); ++gi) {
        reqs[gi].fd = groups[gi].use_direct ? direct_fd_ : fd_;
        reqs[gi].file_offset = groups[gi].read_off;
        reqs[gi].byte_length = groups[gi].read_len;
        reqs[gi].dst_buffer = groups[gi].buf->data;
        reqs[gi].dst_is_device = false;
        any_direct = any_direct || groups[gi].use_direct;
    }

    std::string io_err;
    if (!transport_->ReadBatch(reqs, &io_err)) {
        if (any_direct && fd_ >= 0) {
            for (size_t gi = 0u; gi < groups.size(); ++gi) reqs[gi].fd = fd_;
            io_err.clear();
            if (!transport_->ReadBatch(reqs, &io_err)) {
                return SetFail(err, std::string("async I/O read failed: ") + io_err);
            }
        } else {
            return SetFail(err, std::string("async I/O read failed: ") + io_err);
        }
    }

    for (size_t gi = 0u; gi < groups.size(); ++gi) {
        const Group &g = groups[gi];
        for (size_t si = g.first_idx; si < g.end_idx; ++si) {
            const IndexedSpan &sp = sorted[si];
            const uint8_t *p = g.buf->data + static_cast<size_t>(sp.off - g.read_off);
            out_buffers[sp.orig_idx].assign(p, p + static_cast<size_t>(sp.len));
        }
    }
    return true;
}

bool VortexDirectAdapter::ReadFileRange(uint64_t offset, size_t length, std::vector<uint8_t> &out,
                                        std::string *err) const {
    if (fd_ < 0 || offset > file_size_ || length > static_cast<size_t>(file_size_ - offset)) {
        return SetFail(err, "read range exceeds file size (truncated file)");
    }
    out.resize(length);
    if (length == 0u) {
        return true;
    }
    std::vector<std::pair<uint64_t, uint64_t> > single;
    single.push_back(std::make_pair(offset, static_cast<uint64_t>(length)));
    std::vector<std::vector<uint8_t> > bufs;
    if (!ReadFileSpansCoalesced(single, bufs, err)) {
        return false;
    }
    out.swap(bufs[0]);
    return true;
}

bool VortexDirectAdapter::ReadSegmentBytes(uint32_t seg_idx, std::vector<uint8_t> &out,
                                           std::string *err) const {
    if (!meta_ || seg_idx >= meta_->segment_specs.size()) {
        return SetFail(err, "segment index out of bounds");
    }
    return ReadFileRange(meta_->segment_specs[seg_idx].offset, meta_->segment_specs[seg_idx].length,
                         out, err);
}

bool VortexDirectAdapter::ReadSegmentsCoalesced(
    const std::vector<uint32_t> &seg_indices,
    std::vector<std::vector<uint8_t> > &out_buffers, std::string *err) const {
    if (!meta_) {
        return SetFail(err, "VortexDirectAdapter is not open");
    }
    std::vector<std::pair<uint64_t, uint64_t> > spans;
    spans.reserve(seg_indices.size());
    for (size_t i = 0u; i < seg_indices.size(); ++i) {
        if (seg_indices[i] >= meta_->segment_specs.size()) {
            return SetFail(err, "segment index out of bounds");
        }
        const VortexSegmentSpec &sp = meta_->segment_specs[seg_indices[i]];
        spans.push_back(std::make_pair(sp.offset, static_cast<uint64_t>(sp.length)));
    }
    return ReadFileSpansCoalesced(spans, out_buffers, err);
}

bool VortexDirectAdapter::Open(const std::string &path, std::string *err) {
    return Open(path, std::shared_ptr<AsyncIoTransport>(), err);
}

bool VortexDirectAdapter::Open(const std::string &path,
                               std::shared_ptr<AsyncIoTransport> transport, std::string *err) {
    Close();
    int open_flags = O_RDONLY;
#ifdef O_CLOEXEC
    open_flags |= O_CLOEXEC;
#endif
    const int fd = ::open(path.c_str(), open_flags);
    if (fd < 0) {
        return SetFail(err, std::string("cannot open '") + path + "': " + std::strerror(errno));
    }
    struct stat st;
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        ::close(fd);
        return SetFail(err, std::string("not a regular file: '") + path + "'");
    }
    fd_ = fd;
    path_ = path;
    file_size_ = static_cast<uint64_t>(st.st_size);
    direct_fd_ = TryOpenVortexDirectFd(path_, file_size_);
    transport_ = transport ? transport : CreateBestAsyncIoTransport(path_);

    auto fail_close = [&](const std::string &msg) -> bool {
        Close();
        return msg.empty() ? false : SetFail(err, msg);
    };

    if (file_size_ < 12u) {
        return fail_close("file too small (< 12 bytes) to be valid VTXF");
    }

    const FileMetaCacheKey cache_key = MakeFileMetaCacheKeyFromStat(st, StorageBackendKind::VORTEX);
    std::shared_ptr<const VortexCachedMetadata> cached =
        LocalFileMetadataCache::Instance().LookupVortex(cache_key);
    if (cached) {
        meta_ = cached;
        metadata_cache_hit_ = true;
        is_open_ = true;
        return true;
    }

    // Batch 1: read leading 4-byte magic and up to 64 KiB tail in a single AsyncIoTransport batch.
    const uint64_t tail_len = std::min<uint64_t>(file_size_, kVortexInitialTailBytes);
    const uint64_t tail_off = file_size_ - tail_len;
    std::vector<std::pair<uint64_t, uint64_t> > probe_spans;
    probe_spans.push_back(std::make_pair(0ULL, 4ULL));
    probe_spans.push_back(std::make_pair(tail_off, tail_len));
    std::vector<std::vector<uint8_t> > probe_bufs;
    if (!ReadFileSpansCoalesced(probe_spans, probe_bufs, err)) {
        return fail_close("");
    }
    const std::vector<uint8_t> &head_magic = probe_bufs[0];
    const std::vector<uint8_t> &tail_buf = probe_bufs[1];
    if (head_magic.size() < 4u || tail_buf.size() < 8u) {
        return fail_close("truncated VTXF header/footer");
    }
    const uint8_t *eof_bytes = tail_buf.data() + (tail_buf.size() - 8u);
    if (std::memcmp(head_magic.data(), "VTXF", 4u) != 0 ||
        std::memcmp(eof_bytes + 4u, "VTXF", 4u) != 0) {
        return fail_close("invalid VTXF magic bytes");
    }

    const uint16_t format_ver = LoadLE16(eof_bytes);
    const uint16_t ps_len = LoadLE16(eof_bytes + 2u);
    if (format_ver != kVortexSupportedVersion) {
        return fail_close(std::string("unsupported VTXF footer version ") +
                          std::to_string(format_ver));
    }
    if (ps_len < 8u || static_cast<uint64_t>(ps_len) > file_size_ - 12u) {
        return fail_close("postscript length exceeds file bounds");
    }

    const uint64_t ps_off = file_size_ - 8u - static_cast<uint64_t>(ps_len);
    std::vector<uint8_t> ps_bytes;
    if (ps_off >= tail_off) {
        const size_t rel = static_cast<size_t>(ps_off - tail_off);
        ps_bytes.assign(tail_buf.begin() + rel, tail_buf.begin() + rel + ps_len);
    } else if (!ReadFileRange(ps_off, ps_len, ps_bytes, err)) {
        return fail_close("");
    }

    FlatBufTable ps_root;
    if (!FlatBufView(ps_bytes.data(), ps_bytes.size()).GetRootTable(ps_root)) {
        return fail_close("corrupt Postscript FlatBuffer");
    }

    auto read_ps = [&](uint16_t slot, VortexSegmentSpec &sp, bool required, bool &present_out) -> bool {
        present_out = false;
        FlatBufTable tbl;
        bool pres = false;
        if (!ps_root.GetTable(slot, tbl, pres)) {
            return SetFail(err, "corrupt Postscript segment");
        }
        if (!pres) {
            return required ? SetFail(err, "corrupt Postscript segment") : true;
        }
        if (!tbl.GetU64(0u, 0u, sp.offset) || !tbl.GetU32(1u, 0u, sp.length) ||
            !tbl.GetU8(2u, 0u, sp.alignment_exponent) || sp.offset > file_size_ ||
            sp.length > file_size_ - sp.offset) {
            return SetFail(err, "corrupt Postscript segment");
        }
        present_out = true;
        return true;
    };

    VortexSegmentSpec dt_seg, ly_seg, st_seg, ft_seg;
    bool dt_pres = false, ly_pres = false, st_pres = false, ft_pres = false;
    if (!read_ps(0u, dt_seg, true, dt_pres) || !read_ps(1u, ly_seg, true, ly_pres) ||
        !read_ps(2u, st_seg, false, st_pres) || !read_ps(3u, ft_seg, true, ft_pres)) {
        return fail_close("");
    }

    // Batch 2: slice any metadata segment already inside tail_buf; fetch missing ones in ONE ReadBatch.
    std::vector<uint8_t> ft_buf, dt_buf, ly_buf, st_buf;
    std::vector<std::pair<uint64_t, uint64_t> > missing_spans;
    int ft_mi = -1, dt_mi = -1, ly_mi = -1, st_mi = -1;
    auto schedule_meta_seg = [&](const VortexSegmentSpec &sp, std::vector<uint8_t> &dst,
                                 int &miss_idx) {
        if (sp.length == 0u) {
            return;
        }
        if (sp.offset >= tail_off && sp.offset + sp.length <= file_size_) {
            const size_t rel = static_cast<size_t>(sp.offset - tail_off);
            dst.assign(tail_buf.begin() + rel, tail_buf.begin() + rel + sp.length);
        } else {
            miss_idx = static_cast<int>(missing_spans.size());
            missing_spans.push_back(std::make_pair(sp.offset, static_cast<uint64_t>(sp.length)));
        }
    };
    schedule_meta_seg(ft_seg, ft_buf, ft_mi);
    schedule_meta_seg(dt_seg, dt_buf, dt_mi);
    schedule_meta_seg(ly_seg, ly_buf, ly_mi);
    if (st_pres) {
        schedule_meta_seg(st_seg, st_buf, st_mi);
    }
    if (!missing_spans.empty()) {
        std::vector<std::vector<uint8_t> > fetched;
        if (!ReadFileSpansCoalesced(missing_spans, fetched, err)) {
            return fail_close("");
        }
        if (ft_mi >= 0) { ft_buf.swap(fetched[static_cast<size_t>(ft_mi)]); }
        if (dt_mi >= 0) { dt_buf.swap(fetched[static_cast<size_t>(dt_mi)]); }
        if (ly_mi >= 0) { ly_buf.swap(fetched[static_cast<size_t>(ly_mi)]); }
        if (st_mi >= 0) { st_buf.swap(fetched[static_cast<size_t>(st_mi)]); }
    }

    std::shared_ptr<VortexCachedMetadata> built(new VortexCachedMetadata());
    built->format_version = format_ver;
    FlatBufTable ly_root_tbl;
    VortexLayoutNode root_layout;
    if (!ParseFooterIntoMeta(ft_buf.data(), ft_buf.size(), file_size_, *built, err) ||
        !ParseDTypeIntoMeta(dt_buf.data(), dt_buf.size(), *built, err) ||
        !FlatBufView(ly_buf.data(), ly_buf.size()).GetRootTable(ly_root_tbl) ||
        !ParseLayoutNodeInto(ly_root_tbl, *built, root_layout, 0u, err) ||
        !NormalizeRootLayoutIntoMeta(root_layout, *built, err)) {
        return fail_close("");
    }

    // Batch-read all vortex.zoned / vortex.stats ZoneMap segments across blocks & columns (fail-open).
    std::vector<uint32_t> stat_seg_ids;
    for (size_t b = 0u; b < built->blocks.size(); ++b) {
        for (size_t c = 0u; c < built->blocks[b].col_layouts.size(); ++c) {
            const VortexLayoutNode *sw = FindStatsWrapperNode(built->blocks[b].col_layouts[c], 0u);
            if (sw && sw->children.size() >= 2u) {
                CollectStatsSegmentIds(sw->children[1], 0u, stat_seg_ids);
            }
        }
    }
    if (!stat_seg_ids.empty()) {
        std::sort(stat_seg_ids.begin(), stat_seg_ids.end());
        stat_seg_ids.erase(std::unique(stat_seg_ids.begin(), stat_seg_ids.end()), stat_seg_ids.end());
        std::vector<std::pair<uint64_t, uint64_t> > stat_spans;
        stat_spans.reserve(stat_seg_ids.size());
        bool spans_valid = true;
        for (size_t i = 0u; i < stat_seg_ids.size(); ++i) {
            if (stat_seg_ids[i] >= built->segment_specs.size()) {
                spans_valid = false;
                break;
            }
            const VortexSegmentSpec &sp = built->segment_specs[stat_seg_ids[i]];
            stat_spans.push_back(std::make_pair(sp.offset, static_cast<uint64_t>(sp.length)));
        }
        std::vector<std::vector<uint8_t> > stat_bufs;
        if (spans_valid && ReadFileSpansCoalesced(stat_spans, stat_bufs, nullptr) &&
            stat_bufs.size() == stat_seg_ids.size()) {
            std::unordered_map<uint32_t, std::vector<uint8_t> > seg_cache;
            for (size_t i = 0u; i < stat_seg_ids.size(); ++i) {
                seg_cache[stat_seg_ids[i]] = std::move(stat_bufs[i]);
            }
            for (size_t b = 0u; b < built->blocks.size(); ++b) {
                for (size_t c = 0u; c < built->blocks[b].col_layouts.size(); ++c) {
                    const VortexLayoutNode *sw =
                        FindStatsWrapperNode(built->blocks[b].col_layouts[c], 0u);
                    if (sw) {
                        (void)ExtractZonedStatsForColumn(*sw, built->columns[c], built->array_specs,
                                                         seg_cache, built->blocks[b].col_stats[c]);
                    }
                }
            }
        }
    }

    if (built->blocks.size() == 1u && !st_buf.empty()) {
        ApplyFileStatisticsFallback(st_buf.data(), st_buf.size(), built->columns, built->blocks[0]);
    }

    built->table_identity_hash = Fnv1a64(
        ps_bytes.data(), ps_bytes.size(),
        Fnv1a64(&file_size_, sizeof(file_size_), Fnv1a64(path_.data(), path_.size())));
    built->estimated_bytes =
        sizeof(VortexCachedMetadata) + (ps_bytes.size() + ft_buf.size() + dt_buf.size() +
                                        ly_buf.size() + st_buf.size()) *
                                           4u +
        built->segment_specs.size() * sizeof(VortexSegmentSpec) +
        built->blocks.size() * built->columns.size() * sizeof(StorageBlockStats);

    LocalFileMetadataCache::Instance().InsertVortex(cache_key, built);
    meta_ = built;
    metadata_cache_hit_ = false;
    is_open_ = true;
    return true;
}

bool VortexDirectAdapter::GetBlockRange(uint32_t block_idx, uint64_t &row_start,
                                        uint64_t &row_count) const {
    if (!is_open_ || !meta_ || block_idx >= meta_->blocks.size()) return false;
    row_start = meta_->blocks[block_idx].row_start;
    row_count = meta_->blocks[block_idx].row_count;
    return true;
}

bool VortexDirectAdapter::GetBlockStats(uint32_t block_idx, uint32_t col_idx,
                                        StorageBlockStats &out) const {
    out = StorageBlockStats();
    if (!is_open_ || !meta_ || block_idx >= meta_->blocks.size() ||
        col_idx >= meta_->columns.size()) {
        return false;
    }
    const VortexBlockLayout &blk = meta_->blocks[block_idx];
    if (col_idx < blk.col_stats.size()) {
        out = blk.col_stats[col_idx];
        return true;
    }
    out.row_start = blk.row_start;
    out.row_count = static_cast<uint32_t>(blk.row_count);
    out.is_floating = (meta_->columns[col_idx].kind == VortexTypeKind::PRIMITIVE &&
                       VortexPTypeIsFloat(meta_->columns[col_idx].ptype));
    out.has_null = meta_->columns[col_idx].nullable;
    out.all_null = (meta_->columns[col_idx].kind == VortexTypeKind::NULL_TYPE);
    return true;
}

bool VortexDirectAdapter::PinCompressedSegment(uint32_t block_idx, uint32_t col_idx,
                                               std::vector<StorageChunkView> &out_chunks,
                                               std::string *fail_reason) const {
    out_chunks.clear();
    std::vector<std::pair<uint32_t, uint32_t> > single(1u, std::make_pair(block_idx, col_idx));
    std::vector<std::vector<StorageChunkView> > per_pair;
    if (!PinCompressedSegmentsBatch(single, per_pair, fail_reason)) return false;
    if (!per_pair.empty()) out_chunks.swap(per_pair[0]);
    return true;
}

bool VortexDirectAdapter::PinCompressedSegmentsBatch(
    const std::vector<std::pair<uint32_t, uint32_t> > &block_col_pairs,
    std::vector<std::vector<StorageChunkView> > &out_per_pair,
    std::string *fail_reason) const {
    out_per_pair.clear();
    out_per_pair.resize(block_col_pairs.size());
    if (block_col_pairs.empty()) return true;
    if (!is_open_ || !meta_) return SetFail(fail_reason, "VortexDirectAdapter is not open");

    std::vector<uint32_t> seg_ids;
    for (size_t i = 0u; i < block_col_pairs.size(); ++i) {
        const uint32_t b = block_col_pairs[i].first, c = block_col_pairs[i].second;
        if (b >= meta_->blocks.size() || c >= meta_->columns.size()) {
            out_per_pair.clear();
            return SetFail(fail_reason, "invalid block or column index");
        }
        CollectDataSegmentIds(meta_->blocks[b].col_layouts[c], 0u, seg_ids);
    }
    std::sort(seg_ids.begin(), seg_ids.end());
    seg_ids.erase(std::unique(seg_ids.begin(), seg_ids.end()), seg_ids.end());

    std::unordered_map<uint32_t, std::vector<uint8_t> > seg_map;
    if (!seg_ids.empty()) {
        std::vector<std::vector<uint8_t> > bufs;
        if (!ReadSegmentsCoalesced(seg_ids, bufs, fail_reason)) {
            out_per_pair.clear();
            return false;
        }
        for (size_t i = 0u; i < seg_ids.size(); ++i) seg_map[seg_ids[i]] = std::move(bufs[i]);
    }
    for (size_t i = 0u; i < block_col_pairs.size(); ++i) {
        const uint32_t b = block_col_pairs[i].first, c = block_col_pairs[i].second;
        if (!PinColumnLeavesFromSegMap(meta_->blocks[b], meta_->columns[c], c,
                                       meta_->array_specs, meta_->segment_specs, seg_map,
                                       out_per_pair[i], fail_reason)) {
            out_per_pair.clear();
            return false;
        }
    }
    return true;
}

bool VortexDirectAdapter::DecodeColumnBlock(uint32_t block_idx, uint32_t col_idx,
                                            VortexDecodedColumn &out, std::string *err) const {
    std::vector<uint32_t> cols(1u, col_idx);
    std::vector<VortexDecodedColumn> decoded;
    if (!DecodeBlockColumnsBatch(block_idx, cols, decoded, err)) return false;
    if (!decoded.empty()) out = std::move(decoded[0]);
    return true;
}

bool VortexDirectAdapter::DecodeBlockColumnsBatch(uint32_t block_idx,
                                                  const std::vector<uint32_t> &col_indices,
                                                  std::vector<VortexDecodedColumn> &out_cols,
                                                  std::string *err) const {
    out_cols.clear();
    if (!is_open_ || !meta_ || block_idx >= meta_->blocks.size()) {
        return SetFail(err, "invalid block or column index");
    }
    out_cols.resize(col_indices.size());
    if (col_indices.empty()) return true;

    std::vector<uint32_t> seg_ids;
    for (size_t i = 0u; i < col_indices.size(); ++i) {
        if (col_indices[i] >= meta_->columns.size()) {
            out_cols.clear();
            return SetFail(err, "invalid block or column index");
        }
        CollectDataSegmentIds(meta_->blocks[block_idx].col_layouts[col_indices[i]], 0u, seg_ids);
    }
    std::sort(seg_ids.begin(), seg_ids.end());
    seg_ids.erase(std::unique(seg_ids.begin(), seg_ids.end()), seg_ids.end());

    std::unordered_map<uint32_t, std::vector<uint8_t> > seg_map;
    if (!seg_ids.empty()) {
        std::vector<std::vector<uint8_t> > bufs;
        if (!ReadSegmentsCoalesced(seg_ids, bufs, err)) {
            out_cols.clear();
            return false;
        }
        for (size_t i = 0u; i < seg_ids.size(); ++i) seg_map[seg_ids[i]] = std::move(bufs[i]);
    }
    auto seg_reader = [&](uint32_t sidx, std::vector<uint8_t> &buf, std::string *e) -> bool {
        std::unordered_map<uint32_t, std::vector<uint8_t> >::const_iterator it = seg_map.find(sidx);
        if (it == seg_map.end()) return SetFail(e, "missing prefetched Vortex segment");
        buf = it->second;
        return true;
    };
    for (size_t i = 0u; i < col_indices.size(); ++i) {
        const uint32_t c = col_indices[i];
        if (!DecodeColumnLayoutRecursive(meta_->blocks[block_idx].col_layouts[c],
                                         meta_->columns[c].kind, meta_->columns[c].ptype,
                                         meta_->array_specs, meta_->segment_specs, 0u, seg_reader,
                                         out_cols[i], err)) {
            out_cols.clear();
            return false;
        }
    }
    return true;
}

} // namespace tenzza
} // namespace duckdb
