// SPDX-License-Identifier: Apache-2.0
#include "storage/vortex_direct_adapter.hpp"
#include "storage/vortex_flatbuffers_parser.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <sys/stat.h>
#include <unistd.h>

namespace duckdb {
namespace tenzza {

namespace {

using namespace vortex_fb;

constexpr uint16_t kVortexSupportedVersion = 1u;
constexpr uint32_t kMaxRecursionDepth = 24u;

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

using SegReaderFn = std::function<bool(uint32_t, std::vector<uint8_t> &, std::string *)>;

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

} // namespace

VortexDirectAdapter::VortexDirectAdapter()
    : fd_(-1), is_open_(false), file_size_(0), format_version_(0),
      table_identity_hash_(0), total_row_count_(0) {}

VortexDirectAdapter::~VortexDirectAdapter() { Close(); }

void VortexDirectAdapter::Close() {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    is_open_ = false;
    path_.clear();
    file_size_ = 0;
    format_version_ = 0;
    table_identity_hash_ = 0;
    total_row_count_ = 0;
    columns_.clear();
    array_specs_.clear();
    layout_specs_.clear();
    segment_specs_.clear();
    blocks_.clear();
}

bool VortexDirectAdapter::ReadFileRange(uint64_t offset, size_t length, std::vector<uint8_t> &out,
                                        std::string *err) const {
    if (fd_ < 0 || offset > file_size_ || length > static_cast<size_t>(file_size_ - offset)) {
        return SetFail(err, "read range exceeds file size (truncated file)");
    }
    out.resize(length);
    size_t done = 0;
    while (done < length) {
        const ssize_t n =
            ::pread(fd_, out.data() + done, length - done, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return SetFail(err, std::string("pread failed: ") + std::strerror(errno));
        }
        if (n == 0) return SetFail(err, "unexpected EOF while reading Vortex file");
        done += static_cast<size_t>(n);
    }
    return true;
}

bool VortexDirectAdapter::ReadSegmentBytes(uint32_t seg_idx, std::vector<uint8_t> &out,
                                           std::string *err) const {
    if (seg_idx >= segment_specs_.size()) return SetFail(err, "segment index out of bounds");
    return ReadFileRange(segment_specs_[seg_idx].offset, segment_specs_[seg_idx].length, out, err);
}

bool VortexDirectAdapter::ParseFooter(const uint8_t *buf, size_t len, std::string *err) {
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
    array_specs_.clear();
    layout_specs_.clear();
    segment_specs_.clear();
    for (size_t i = 0; i < atbls.size(); ++i) {
        std::string id;
        bool pres = false;
        if (!atbls[i].GetString(0u, id, pres) || !pres) return SetFail(err, "corrupt ArraySpec");
        array_specs_.push_back(id);
    }
    for (size_t i = 0; i < ltbls.size(); ++i) {
        std::string id;
        bool pres = false;
        if (!ltbls[i].GetString(0u, id, pres) || !pres) return SetFail(err, "corrupt LayoutSpec");
        layout_specs_.push_back(id);
    }
    segment_specs_.reserve(scnt);
    for (uint32_t i = 0; i < scnt; ++i) {
        const uint8_t *p = sptr + static_cast<size_t>(i) * 16u;
        VortexSegmentSpec sp;
        sp.offset = LoadLE64(p);
        sp.length = LoadLE32(p + 8u);
        sp.alignment_exponent = p[12];
        if (sp.offset > file_size_ || sp.length > file_size_ - sp.offset) {
            return SetFail(err, "Footer segment spec exceeds file size");
        }
        segment_specs_.push_back(sp);
    }
    return true;
}

bool VortexDirectAdapter::ParseDTypeStruct(const uint8_t *buf, size_t len, std::string *err) {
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
    columns_.clear();
    columns_.reserve(names.size());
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
        columns_.push_back(col);
    }
    return true;
}

bool VortexDirectAdapter::ParseLayoutNode(const void *fb_table_ptr, VortexLayoutNode &out,
                                          uint32_t depth, std::string *err) const {
    if (depth > kMaxRecursionDepth) return SetFail(err, "Layout tree too deep");
    const FlatBufTable &tbl = *static_cast<const FlatBufTable *>(fb_table_ptr);
    uint16_t eidx = 0;
    const uint8_t *mptr = nullptr;
    size_t mlen = 0;
    bool mpres = false;
    std::vector<FlatBufTable> ctbls;
    if (!tbl.GetU16(0u, 0u, eidx) || eidx >= layout_specs_.size() ||
        !tbl.GetU64(1u, 0u, out.row_count) || !tbl.GetBytes(2u, mptr, mlen, mpres) ||
        !tbl.GetTableVector(3u, ctbls) || !tbl.GetU32Vector(4u, out.segments)) {
        return SetFail(err, "corrupt Layout node");
    }
    out.encoding = layout_specs_[eidx];
    out.metadata.assign(mptr, (mpres && mlen > 0u) ? (mptr + mlen) : mptr);
    for (size_t i = 0; i < out.segments.size(); ++i) {
        if (out.segments[i] >= segment_specs_.size()) return SetFail(err, "invalid segment index");
    }
    out.children.resize(ctbls.size());
    for (size_t i = 0; i < ctbls.size(); ++i) {
        if (!ParseLayoutNode(&ctbls[i], out.children[i], depth + 1u, err)) return false;
    }
    return true;
}

bool VortexDirectAdapter::ValidateColumnLayout(const VortexLayoutNode &node, uint32_t depth,
                                               std::string *err) const {
    if (depth > kMaxRecursionDepth) return SetFail(err, "column layout nesting too deep");
    if (node.encoding == "vortex.flat") {
        return (node.segments.size() == 1u) ? true : SetFail(err, "vortex.flat needs 1 segment");
    }
    if (node.encoding == "vortex.zoned" || node.encoding == "vortex.stats") {
        return !node.children.empty() ? ValidateColumnLayout(node.children[0], depth + 1u, err)
                                      : SetFail(err, "zoned/stats missing child");
    }
    if (node.encoding == "vortex.chunked") {
        for (size_t i = 0; i < node.children.size(); ++i) {
            if (!ValidateColumnLayout(node.children[i], depth + 1u, err)) return false;
        }
        return true;
    }
    if (node.encoding == "vortex.dict") {
        return (node.children.size() == 2u)
                   ? (ValidateColumnLayout(node.children[0], depth + 1u, err) &&
                      ValidateColumnLayout(node.children[1], depth + 1u, err))
                   : SetFail(err, "vortex.dict needs 2 children");
    }
    return SetFail(err, std::string("unsupported column layout '") + node.encoding + "'");
}

bool VortexDirectAdapter::NormalizeRootLayout(const VortexLayoutNode &root, std::string *err) {
    const VortexLayoutNode *cur = &root;
    for (uint32_t g = 0; cur->encoding == "vortex.zoned" || cur->encoding == "vortex.stats"; ++g) {
        if (cur->children.empty() || g >= kMaxRecursionDepth) return SetFail(err, "bad zoned root");
        cur = &cur->children[0];
    }
    blocks_.clear();
    total_row_count_ = 0;
    auto add_blk = [&](const VortexLayoutNode &sn, uint64_t rs) -> bool {
        if (sn.encoding != "vortex.struct" || sn.children.size() != columns_.size()) {
            return SetFail(err, "struct layout column count mismatch");
        }
        BlockLayout blk;
        blk.row_start = rs;
        blk.row_count = sn.row_count;
        blk.col_layouts = sn.children;
        for (size_t c = 0; c < blk.col_layouts.size(); ++c) {
            if (!ValidateColumnLayout(blk.col_layouts[c], 0u, err)) return false;
        }
        blocks_.push_back(blk);
        total_row_count_ += blk.row_count;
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
            if (!add_blk(*ch, total_row_count_)) return false;
        }
        return true;
    }
    return SetFail(err, std::string("unsupported root layout '") + cur->encoding + "'");
}

bool VortexDirectAdapter::Open(const std::string &path, std::string *err) {
    Close();
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return SetFail(err, std::string("cannot open '") + path + "': " + std::strerror(errno));
    struct stat st;
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        ::close(fd);
        return SetFail(err, std::string("not a regular file: '") + path + "'");
    }
    fd_ = fd;
    path_ = path;
    file_size_ = static_cast<uint64_t>(st.st_size);
    auto fail_close = [&](const std::string &msg) -> bool {
        Close();
        return msg.empty() ? false : SetFail(err, msg);
    };
    if (file_size_ < 12u) return fail_close("file too small (< 12 bytes) to be valid VTXF");
    std::vector<uint8_t> head_magic, eof_bytes, ps_bytes, ft_buf, dt_buf, ly_buf;
    if (!ReadFileRange(0u, 4u, head_magic, err) ||
        !ReadFileRange(file_size_ - 8u, 8u, eof_bytes, err)) {
        return fail_close("");
    }
    if (std::memcmp(head_magic.data(), "VTXF", 4u) != 0 ||
        std::memcmp(eof_bytes.data() + 4u, "VTXF", 4u) != 0) {
        return fail_close("invalid VTXF magic bytes");
    }
    format_version_ = LoadLE16(eof_bytes.data());
    const uint16_t ps_len = LoadLE16(eof_bytes.data() + 2u);
    if (format_version_ != kVortexSupportedVersion) {
        return fail_close(std::string("unsupported VTXF footer version ") +
                          std::to_string(format_version_));
    }
    if (ps_len < 8u || static_cast<uint64_t>(ps_len) > file_size_ - 12u) {
        return fail_close("postscript length exceeds file bounds");
    }
    FlatBufTable ps_root, ly_root_tbl;
    if (!ReadFileRange(file_size_ - 8u - static_cast<uint64_t>(ps_len), ps_len, ps_bytes, err)) {
        return fail_close("");
    }
    if (!FlatBufView(ps_bytes.data(), ps_bytes.size()).GetRootTable(ps_root)) {
        return fail_close("corrupt Postscript FlatBuffer");
    }
    auto read_ps = [&](uint16_t slot, VortexSegmentSpec &sp) -> bool {
        FlatBufTable tbl;
        bool pres = false;
        if (!ps_root.GetTable(slot, tbl, pres) || !pres || !tbl.GetU64(0u, 0u, sp.offset) ||
            !tbl.GetU32(1u, 0u, sp.length) || !tbl.GetU8(2u, 0u, sp.alignment_exponent) ||
            sp.offset > file_size_ || sp.length > file_size_ - sp.offset) {
            return SetFail(err, "corrupt Postscript segment");
        }
        return true;
    };
    VortexSegmentSpec dt_seg, ly_seg, ft_seg;
    VortexLayoutNode root_layout;
    if (!read_ps(0u, dt_seg) || !read_ps(1u, ly_seg) || !read_ps(3u, ft_seg) ||
        !ReadFileRange(ft_seg.offset, ft_seg.length, ft_buf, err) ||
        !ReadFileRange(dt_seg.offset, dt_seg.length, dt_buf, err) ||
        !ReadFileRange(ly_seg.offset, ly_seg.length, ly_buf, err) ||
        !ParseFooter(ft_buf.data(), ft_buf.size(), err) ||
        !ParseDTypeStruct(dt_buf.data(), dt_buf.size(), err) ||
        !FlatBufView(ly_buf.data(), ly_buf.size()).GetRootTable(ly_root_tbl) ||
        !ParseLayoutNode(&ly_root_tbl, root_layout, 0u, err) ||
        !NormalizeRootLayout(root_layout, err)) {
        return fail_close("");
    }
    table_identity_hash_ = Fnv1a64(ps_bytes.data(), ps_bytes.size(),
                                   Fnv1a64(&file_size_, sizeof(file_size_),
                                           Fnv1a64(path_.data(), path_.size())));
    is_open_ = true;
    return true;
}

bool VortexDirectAdapter::GetBlockRange(uint32_t block_idx, uint64_t &row_start,
                                        uint64_t &row_count) const {
    if (!is_open_ || block_idx >= blocks_.size()) return false;
    row_start = blocks_[block_idx].row_start;
    row_count = blocks_[block_idx].row_count;
    return true;
}

bool VortexDirectAdapter::GetBlockStats(uint32_t block_idx, uint32_t col_idx,
                                        StorageBlockStats &out) const {
    out = StorageBlockStats();
    if (!is_open_ || block_idx >= blocks_.size() || col_idx >= columns_.size()) return false;
    out.row_start = blocks_[block_idx].row_start;
    out.row_count = static_cast<uint32_t>(blocks_[block_idx].row_count);
    out.is_floating =
        (columns_[col_idx].kind == VortexTypeKind::PRIMITIVE && VortexPTypeIsFloat(columns_[col_idx].ptype));
    out.has_null = columns_[col_idx].nullable;
    out.all_null = (columns_[col_idx].kind == VortexTypeKind::NULL_TYPE);
    return true;
}

bool VortexDirectAdapter::PinCompressedSegment(uint32_t block_idx, uint32_t col_idx,
                                               std::vector<StorageChunkView> &out_chunks,
                                               std::string *fail_reason) const {
    out_chunks.clear();
    if (!is_open_ || block_idx >= blocks_.size() || col_idx >= columns_.size()) {
        return SetFail(fail_reason, "invalid block or column index");
    }
    const BlockLayout &blk = blocks_[block_idx];
    const VortexColumnSchema &col = columns_[col_idx];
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
        return ReadSegmentBytes(sidx, buf, err);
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
            if (!DecodeColumnLayoutRecursive(*leaf, col.kind, col.ptype, array_specs_,
                                             segment_specs_, 0u, seg_reader, decoded,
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
        view.file_offset = segment_specs_[sidx].offset;
        view.file_bytes = segment_specs_[sidx].length;
        std::vector<uint8_t> raw;
        ParsedFlatSegment parsed;
        uint16_t eidx = 0;
        const uint8_t *mptr = nullptr;
        size_t mlen = 0;
        bool mpres = false;
        std::vector<FlatBufTable> ch;
        std::vector<uint16_t> bufs;
        if (!ReadSegmentBytes(sidx, raw, fail_reason) ||
            !ParseFlatSegmentBuffer(raw, parsed, fail_reason) ||
            !parsed.root_node.GetU16(0u, 0u, eidx) || eidx >= array_specs_.size() ||
            !parsed.root_node.GetBytes(1u, mptr, mlen, mpres) ||
            !parsed.root_node.GetTableVector(2u, ch) || !parsed.root_node.GetU16Vector(3u, bufs)) {
            return SetFail(fail_reason, "corrupt flat segment ArrayNode");
        }
        const std::string &enc = array_specs_[eidx];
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

bool VortexDirectAdapter::DecodeColumnBlock(uint32_t block_idx, uint32_t col_idx,
                                            VortexDecodedColumn &out, std::string *err) const {
    if (!is_open_ || block_idx >= blocks_.size() || col_idx >= columns_.size()) {
        return SetFail(err, "invalid block or column index");
    }
    auto seg_reader = [&](uint32_t sidx, std::vector<uint8_t> &buf, std::string *e) -> bool {
        return ReadSegmentBytes(sidx, buf, e);
    };
    return DecodeColumnLayoutRecursive(blocks_[block_idx].col_layouts[col_idx],
                                       columns_[col_idx].kind, columns_[col_idx].ptype,
                                       array_specs_, segment_specs_, 0u, seg_reader, out, err);
}

} // namespace tenzza
} // namespace duckdb
