// SPDX-License-Identifier: Apache-2.0
// Substream-level `.tzdb` readers for VARCHAR dictionary/length queries and fixed RLE uniques.
// Strict -std=c++11; zero patches to third_party/duckdb.
#include "storage/tzdb_store_internal.hpp"

namespace duckdb {
namespace tenzza {

using namespace tzdb_detail;

namespace {

// Reads and decompresses ONLY the outer micro-blocks intersecting requested inner byte ranges
// `[start, end)` of a single `.tzdb` chunk (0 format break; works for NONE and framed codecs).
class TzdbOuterChunkSubstreamReader {
public:
    TzdbOuterChunkSubstreamReader()
        : fd_(-1),
          file_size_(0ULL),
          is_framed_(false),
          hdr_total_(0ULL),
          blk0_ready_(false),
          disk_bytes_read_(0ULL) {
        std::memset(&cd_, 0, sizeof(cd_));
    }

    uint64_t disk_bytes_read() const { return disk_bytes_read_; }

    bool Open(int fd_buffered, uint64_t file_size, const TzdbChunkDesc &cd, std::string &err) {
        fd_ = fd_buffered;
        file_size_ = file_size;
        cd_ = cd;
        is_framed_ = false;
        hdr_total_ = 0ULL;
        bdescs_.clear();
        blk_in_start_.clear();
        blk_in_end_.clear();
        probe_buf_.clear();
        blk0_buf_.clear();
        blk0_ready_ = false;
        disk_bytes_read_ = 0ULL;

        if (cd_.compressed_bytes == 0u || cd_.uncompressed_bytes == 0u) {
            return true;
        }
        if (cd_.file_offset > file_size_ ||
            static_cast<uint64_t>(cd_.compressed_bytes) > file_size_ - cd_.file_offset) {
            err = "tzdb substream chunk exceeds file size";
            return false;
        }

        const uint32_t init_probe =
            std::min<uint32_t>(cd_.compressed_bytes,
                               (cd_.outer_codec == TENZZA_CODEC_NONE) ? 4096u : 16384u);
        probe_buf_.resize(init_probe);
        if (!PreadAll(fd_, probe_buf_.data(), init_probe, cd_.file_offset, err)) {
            return false;
        }
        disk_bytes_read_ += init_probe;

        if (cd_.outer_codec == TENZZA_CODEC_NONE) {
            if (cd_.compressed_bytes != cd_.uncompressed_bytes) {
                err = "tzdb uncompressed chunk size mismatch";
                return false;
            }
            return true;
        }

        is_framed_ = true;
        if (probe_buf_.size() < sizeof(TzdbOuterFrameHeader)) {
            err = "tzdb outer frame header truncated";
            return false;
        }
        TzdbOuterFrameHeader fhdr;
        std::memcpy(&fhdr, probe_buf_.data(), sizeof(fhdr));
        if (fhdr.magic != TZDB_OUTER_FRAME_MAGIC || fhdr.num_blocks == 0u ||
            fhdr.uncompressed_bytes != cd_.uncompressed_bytes) {
            err = "tzdb outer frame header invalid";
            return false;
        }
        hdr_total_ = sizeof(TzdbOuterFrameHeader) +
                     static_cast<uint64_t>(fhdr.num_blocks) * sizeof(TzdbOuterBlockDesc);
        if (hdr_total_ > cd_.compressed_bytes) {
            err = "tzdb outer block descriptor table truncated";
            return false;
        }
        if (probe_buf_.size() < hdr_total_) {
            const size_t prev_sz = probe_buf_.size();
            probe_buf_.resize(static_cast<size_t>(hdr_total_));
            const size_t rem = probe_buf_.size() - prev_sz;
            if (!PreadAll(fd_, probe_buf_.data() + prev_sz, rem, cd_.file_offset + prev_sz, err)) {
                return false;
            }
            disk_bytes_read_ += rem;
        }

        const uint64_t pay_avail = static_cast<uint64_t>(cd_.compressed_bytes) - hdr_total_;
        bdescs_.resize(fhdr.num_blocks);
        blk_in_start_.resize(fhdr.num_blocks);
        blk_in_end_.resize(fhdr.num_blocks);
        uint32_t in_cur = 0u;
        for (uint32_t b = 0u; b < fhdr.num_blocks; ++b) {
            TzdbOuterBlockDesc bd;
            std::memcpy(&bd, probe_buf_.data() + sizeof(fhdr) + static_cast<size_t>(b) * sizeof(bd),
                        sizeof(bd));
            if (static_cast<uint64_t>(bd.payload_offset) > pay_avail ||
                static_cast<uint64_t>(bd.compressed_bytes) > pay_avail - bd.payload_offset ||
                bd.uncompressed_bytes > cd_.uncompressed_bytes - in_cur) {
                err = "tzdb outer block bounds invalid";
                return false;
            }
            bdescs_[b] = bd;
            blk_in_start_[b] = in_cur;
            in_cur += bd.uncompressed_bytes;
            blk_in_end_[b] = in_cur;
        }
        if (in_cur != cd_.uncompressed_bytes) {
            err = "tzdb outer block uncompressed size sum mismatch";
            return false;
        }
        return true;
    }

    bool ReadInnerRange(uint32_t range_start, uint32_t range_end, std::vector<uint8_t> &out,
                        std::string &err) {
        if (range_start > range_end || range_end > cd_.uncompressed_bytes) {
            err = "tzdb substream inner range out of bounds";
            return false;
        }
        const uint32_t want = range_end - range_start;
        out.resize(want);
        if (want == 0u) return true;

        if (!is_framed_) {
            const uint32_t cached = static_cast<uint32_t>(probe_buf_.size());
            uint32_t copied = 0u;
            if (range_start < cached) {
                const uint32_t take = std::min<uint32_t>(range_end, cached) - range_start;
                std::memcpy(out.data(), probe_buf_.data() + range_start, take);
                copied = take;
            }
            if (copied < want) {
                const uint32_t rem = want - copied;
                if (!PreadAll(fd_, out.data() + copied, rem, cd_.file_offset + range_start + copied,
                              err)) {
                    return false;
                }
                disk_bytes_read_ += rem;
            }
            return true;
        }

        // Find contiguous overlapping outer block range [b_lo, b_hi].
        const uint32_t nb = static_cast<uint32_t>(bdescs_.size());
        uint32_t b_lo = nb;
        uint32_t b_hi = 0u;
        for (uint32_t b = 0u; b < nb; ++b) {
            if (blk_in_end_[b] <= range_start) continue;
            if (blk_in_start_[b] >= range_end) break;
            if (b_lo == nb) b_lo = b;
            b_hi = b;
        }
        if (b_lo == nb) {
            err = "tzdb substream range matched zero outer blocks";
            return false;
        }

        // Reuse cached block 0 (header + ends) if already decompressed.
        if (b_lo == 0u && blk0_ready_) {
            const uint32_t is0 = std::max<uint32_t>(range_start, blk_in_start_[0]);
            const uint32_t is1 = std::min<uint32_t>(range_end, blk_in_end_[0]);
            if (is1 > is0) {
                std::memcpy(out.data() + (is0 - range_start),
                            blk0_buf_.data() + (is0 - blk_in_start_[0]), is1 - is0);
            }
            ++b_lo;
            if (b_lo > b_hi) return true;
        }

        // Compute minimal contiguous disk span for blocks [b_lo .. b_hi].
        uint64_t disk_lo = std::numeric_limits<uint64_t>::max();
        uint64_t disk_hi = 0ULL;
        for (uint32_t b = b_lo; b <= b_hi; ++b) {
            const uint64_t lo = hdr_total_ + bdescs_[b].payload_offset;
            const uint64_t hi = lo + bdescs_[b].compressed_bytes;
            if (lo < disk_lo) disk_lo = lo;
            if (hi > disk_hi) disk_hi = hi;
        }

        const uint8_t *comp_base = nullptr;
        uint64_t comp_base_rel = 0ULL;
        std::vector<uint8_t> comp_tmp;
        if (disk_hi <= probe_buf_.size()) {
            comp_base = probe_buf_.data();
            comp_base_rel = 0ULL;
        } else {
            const size_t span_len = static_cast<size_t>(disk_hi - disk_lo);
            comp_tmp.resize(span_len);
            size_t pre = 0u;
            if (disk_lo < probe_buf_.size()) {
                pre = static_cast<size_t>(
                    std::min<uint64_t>(disk_hi, probe_buf_.size()) - disk_lo);
                std::memcpy(comp_tmp.data(), probe_buf_.data() + disk_lo, pre);
            }
            if (pre < span_len) {
                const size_t rem = span_len - pre;
                if (!PreadAll(fd_, comp_tmp.data() + pre, rem, cd_.file_offset + disk_lo + pre,
                              err)) {
                    return false;
                }
                disk_bytes_read_ += rem;
            }
            comp_base = comp_tmp.data();
            comp_base_rel = disk_lo;
        }

        std::vector<uint8_t> blk_tmp;
        for (uint32_t b = b_lo; b <= b_hi; ++b) {
            const TzdbOuterBlockDesc &bd = bdescs_[b];
            const uint8_t *bsrc =
                comp_base + static_cast<size_t>((hdr_total_ + bd.payload_offset) - comp_base_rel);
            const uint8_t *dec_ptr = nullptr;
            if (b == 0u) {
                blk0_buf_.resize(bd.uncompressed_bytes);
                const int32_t rc = FallbackCpuBlockDecompress(
                    static_cast<int32_t>(bd.codec), bsrc, bd.compressed_bytes,
                    blk0_buf_.empty() ? nullptr : blk0_buf_.data(), bd.uncompressed_bytes);
                if (rc != TENZZA_CODEC_OK) {
                    err = "tzdb substream block 0 decompress failed (" + std::to_string(rc) + ")";
                    return false;
                }
                blk0_ready_ = true;
                dec_ptr = blk0_buf_.data();
            } else if (bd.codec == TENZZA_CODEC_NONE) {
                if (bd.compressed_bytes != bd.uncompressed_bytes) {
                    err = "tzdb substream raw block length mismatch";
                    return false;
                }
                dec_ptr = bsrc;
            } else {
                blk_tmp.resize(bd.uncompressed_bytes);
                const int32_t rc = FallbackCpuBlockDecompress(
                    static_cast<int32_t>(bd.codec), bsrc, bd.compressed_bytes,
                    blk_tmp.empty() ? nullptr : blk_tmp.data(), bd.uncompressed_bytes);
                if (rc != TENZZA_CODEC_OK) {
                    err = "tzdb substream block decompress failed (" + std::to_string(rc) + ")";
                    return false;
                }
                dec_ptr = blk_tmp.data();
            }
            const uint32_t is0 = std::max<uint32_t>(range_start, blk_in_start_[b]);
            const uint32_t is1 = std::min<uint32_t>(range_end, blk_in_end_[b]);
            if (is1 > is0) {
                std::memcpy(out.data() + (is0 - range_start), dec_ptr + (is0 - blk_in_start_[b]),
                            is1 - is0);
            }
        }
        return true;
    }

private:
    int fd_;
    uint64_t file_size_;
    TzdbChunkDesc cd_;
    bool is_framed_;
    uint64_t hdr_total_;
    std::vector<TzdbOuterBlockDesc> bdescs_;
    std::vector<uint32_t> blk_in_start_;
    std::vector<uint32_t> blk_in_end_;
    std::vector<uint8_t> probe_buf_;
    std::vector<uint8_t> blk0_buf_;
    bool blk0_ready_;
    uint64_t disk_bytes_read_;
};

} // namespace

bool TzdbTableHandle::ReadVarcharDictEntriesCpu(uint32_t col_idx, const uint32_t *rg_ids,
                                                uint32_t num_rgs,
                                                std::vector<uint32_t> &out_offsets,
                                                std::vector<uint8_t> &out_bytes,
                                                uint64_t &out_non_null_rows,
                                                bool &out_used_dict_only, std::string &err,
                                                uint64_t *out_disk_bytes_read) const {
    out_offsets.assign(1u, 0u);
    out_bytes.clear();
    out_non_null_rows = 0ULL;
    out_used_dict_only = false;
    if (out_disk_bytes_read) *out_disk_bytes_read = 0ULL;

    if (col_idx >= num_cols() || col_schemas_[col_idx].logical_type != TZDB_TYPE_VARCHAR) {
        err = "ReadVarcharDictEntriesCpu: invalid VARCHAR column index";
        return false;
    }
    const uint32_t eff_n = (rg_ids == nullptr) ? total_rgs_ : num_rgs;
    if (eff_n == 0u) {
        out_used_dict_only = true;
        return true;
    }
    if (!EnsureColumnChunksLoaded(col_idx, err)) {
        return false;
    }

    // Zero-I/O metadata pre-check: ensure every requested RG is dictionary/constant/all-null
    // and total dictionary payload fits in 32-bit offsets.
    uint64_t est_bytes = 0ULL;
    uint64_t est_entries = 0ULL;
    for (uint32_t i = 0u; i < eff_n; ++i) {
        const uint32_t rg = rg_ids ? rg_ids[i] : i;
        if (rg >= total_rgs_) {
            err = "ReadVarcharDictEntriesCpu: RG index out of range";
            return false;
        }
        const TzdbChunkDesc &cd = chunk(col_idx, rg);
        if (cd.row_count == 0u || cd.validity_mode == TZDB_VAL_ALL_NULL) {
            continue;
        }
        if (cd.zone_map.null_count > cd.row_count) {
            return true;
        }
        if (cd.inner_codec == TZDB_INNER_VARCHAR_CONSTANT) {
            if (cd.zone_map.null_count < cd.row_count) {
                est_entries += 1ULL;
                est_bytes += cd.extra_u32_1;
            }
        } else if (cd.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM) {
            if (cd.extra_u32_0 > 1u) {
                est_entries += static_cast<uint64_t>(cd.extra_u32_0 - 1u);
                est_bytes += cd.extra_u32_1;
            }
        } else {
            return true;
        }
        if (est_bytes > 0xFFFFFFFFULL) {
            return true;
        }
    }

    struct RgDictResult {
        std::vector<uint32_t> lens;
        std::vector<uint8_t> bytes;
        uint64_t non_null_rows;
        uint64_t disk_read;
        RgDictResult() : non_null_rows(0ULL), disk_read(0ULL) {}
    };
    std::vector<RgDictResult> results(eff_n);
    std::atomic<bool> failed(false);
    std::atomic<bool> fallback(false);
    std::mutex err_mu;
    std::string first_err;

    auto worker = [&](size_t i) {
        if (failed.load(std::memory_order_acquire) || fallback.load(std::memory_order_acquire)) {
            return;
        }
        const uint32_t rg = rg_ids ? rg_ids[i] : static_cast<uint32_t>(i);
        const TzdbChunkDesc &cd = chunk(col_idx, rg);
        if (cd.row_count == 0u || cd.validity_mode == TZDB_VAL_ALL_NULL) {
            return;
        }
        RgDictResult &res = results[i];
        res.non_null_rows = static_cast<uint64_t>(cd.row_count) - cd.zone_map.null_count;
        if (res.non_null_rows == 0ULL) {
            return;
        }

        std::string lerr;
        TzdbOuterChunkSubstreamReader reader;
        if (!reader.Open(fd_buffered_, file_size_, cd, lerr)) {
            if (!failed.exchange(true, std::memory_order_acq_rel)) {
                std::lock_guard<std::mutex> lk(err_mu);
                first_err = lerr;
            }
            return;
        }

        if (cd.inner_codec == TZDB_INNER_VARCHAR_CONSTANT) {
            std::vector<uint8_t> hdr_buf;
            if (!reader.ReadInnerRange(0u, static_cast<uint32_t>(sizeof(TzdbInnerVarcharConstHeader)),
                                       hdr_buf, lerr)) {
                if (!failed.exchange(true, std::memory_order_acq_rel)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    first_err = lerr;
                }
                return;
            }
            TzdbInnerVarcharConstHeader chdr;
            std::memcpy(&chdr, hdr_buf.data(), sizeof(chdr));
            if (chdr.num_rows != cd.row_count ||
                sizeof(chdr) + static_cast<uint64_t>(chdr.str_len) > cd.uncompressed_bytes) {
                if (!failed.exchange(true, std::memory_order_acq_rel)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    first_err = "ReadVarcharDictEntriesCpu: invalid VARCHAR_CONSTANT header";
                }
                return;
            }
            res.lens.push_back(chdr.str_len);
            if (chdr.str_len > 0u) {
                if (!reader.ReadInnerRange(static_cast<uint32_t>(sizeof(chdr)),
                                           static_cast<uint32_t>(sizeof(chdr)) + chdr.str_len,
                                           res.bytes, lerr)) {
                    if (!failed.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        first_err = lerr;
                    }
                    return;
                }
            }
            res.disk_read = reader.disk_bytes_read();
            return;
        }

        // TZDB_INNER_VARCHAR_DICT_SUBSTREAM: read ONLY substream 0 + substream 1 (skip codes!).
        std::vector<uint8_t> sh_buf;
        if (!reader.ReadInnerRange(0u,
                                   static_cast<uint32_t>(sizeof(TzdbInnerVarcharDictSubstreamHeader)),
                                   sh_buf, lerr)) {
            if (!failed.exchange(true, std::memory_order_acq_rel)) {
                std::lock_guard<std::mutex> lk(err_mu);
                first_err = lerr;
            }
            return;
        }
        TzdbInnerVarcharDictSubstreamHeader sh;
        std::memcpy(&sh, sh_buf.data(), sizeof(sh));
        const uint64_t codes_bytes =
            static_cast<uint64_t>(sh.code_bytes) * static_cast<uint64_t>(cd.row_count);
        if (sh.num_rows != cd.row_count || sh.dict_entries == 0u ||
            sh.code_bytes < 1u || sh.code_bytes > 3u) {
            if (!failed.exchange(true, std::memory_order_acq_rel)) {
                std::lock_guard<std::mutex> lk(err_mu);
                first_err = "ReadVarcharDictEntriesCpu: invalid VARCHAR_DICT_SUBSTREAM header";
            }
            return;
        }
        if (sh.dict_entries <= 1u) {
            res.disk_read = reader.disk_bytes_read();
            return;
        }

        const uint64_t off_bytes =
            sizeof(sh) + tzdb_align_up_u64(sh.ends_bytes, 8u);
        const uint64_t payload_len =
            (sh.ends_mode == 2u) ? static_cast<uint64_t>(sh.fc_stream_bytes)
                                 : static_cast<uint64_t>(sh.total_dict_bytes);
        const uint64_t off_codes = off_bytes + tzdb_align_up_u64(payload_len, 8u);
        if (off_codes + codes_bytes > cd.uncompressed_bytes) {
            if (!failed.exchange(true, std::memory_order_acq_rel)) {
                std::lock_guard<std::mutex> lk(err_mu);
                first_err = "ReadVarcharDictEntriesCpu: substream offsets out of bounds";
            }
            return;
        }

        std::vector<uint8_t> sub01;
        if (!reader.ReadInnerRange(0u, static_cast<uint32_t>(off_codes), sub01, lerr)) {
            if (!failed.exchange(true, std::memory_order_acq_rel)) {
                std::lock_guard<std::mutex> lk(err_mu);
                first_err = lerr;
            }
            return;
        }
        res.disk_read = reader.disk_bytes_read();

        const uint8_t *in = sub01.data();
        const size_t off_ends = sizeof(sh);
        const uint32_t num_u = sh.dict_entries - 1u;
        res.lens.resize(num_u);

        if (sh.ends_mode == 2u) {
            const uint32_t ng =
                (sh.dict_entries + TZDB_FC_RESTART_INTERVAL - 1u) / TZDB_FC_RESTART_INTERVAL;
            if (sh.bytes_backwards != 2u || sh.ends_bytes != ng * 8u) {
                fallback.store(true, std::memory_order_release);
                return;
            }
            res.bytes.resize(sh.total_dict_bytes);
            const size_t off_ro = off_ends;
            const size_t off_roo = off_ro + static_cast<size_t>(ng) * 4u;
            const uint8_t *fc = in + off_bytes;
            for (uint32_t g = 0u; g < ng; ++g) {
                const uint32_t e_begin = g * TZDB_FC_RESTART_INTERVAL;
                const uint32_t e_end =
                    std::min<uint32_t>(e_begin + TZDB_FC_RESTART_INTERVAL, sh.dict_entries);
                uint32_t fpos = tzdb_read_u32_le(in + off_ro + static_cast<size_t>(g) * 4u);
                uint32_t opos = tzdb_read_u32_le(in + off_roo + static_cast<size_t>(g) * 4u);
                if (fpos > sh.fc_stream_bytes || opos > sh.total_dict_bytes) {
                    if (!failed.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        first_err = "ReadVarcharDictEntriesCpu: corrupt FC restart offset";
                    }
                    return;
                }
                uint32_t prev_off = 0u;
                uint32_t prev_len = 0u;
                for (uint32_t e = e_begin; e < e_end; ++e) {
                    if (fpos + 2u > sh.fc_stream_bytes) {
                        if (!failed.exchange(true, std::memory_order_acq_rel)) {
                            std::lock_guard<std::mutex> lk(err_mu);
                            first_err = "ReadVarcharDictEntriesCpu: truncated FC entry";
                        }
                        return;
                    }
                    const uint32_t lcp = fc[fpos++];
                    uint32_t slen = fc[fpos++];
                    if (slen == 255u) {
                        if (fpos + 4u > sh.fc_stream_bytes) {
                            if (!failed.exchange(true, std::memory_order_acq_rel)) {
                                std::lock_guard<std::mutex> lk(err_mu);
                                first_err = "ReadVarcharDictEntriesCpu: truncated FC long len";
                            }
                            return;
                        }
                        slen = tzdb_read_u32_le(fc + fpos);
                        fpos += 4u;
                    }
                    if (lcp > prev_len || slen > sh.fc_stream_bytes - fpos) {
                        if (!failed.exchange(true, std::memory_order_acq_rel)) {
                            std::lock_guard<std::mutex> lk(err_mu);
                            first_err = "ReadVarcharDictEntriesCpu: corrupt FC entry len";
                        }
                        return;
                    }
                    const uint32_t flen = lcp + slen;
                    if (flen > sh.total_dict_bytes - opos) {
                        if (!failed.exchange(true, std::memory_order_acq_rel)) {
                            std::lock_guard<std::mutex> lk(err_mu);
                            first_err = "ReadVarcharDictEntriesCpu: FC output overflow";
                        }
                        return;
                    }
                    if (lcp > 0u) {
                        std::memcpy(res.bytes.data() + opos, res.bytes.data() + prev_off, lcp);
                    }
                    if (slen > 0u) {
                        std::memcpy(res.bytes.data() + opos + lcp, fc + fpos, slen);
                    }
                    if (e >= 1u) res.lens[e - 1u] = flen;
                    prev_off = opos;
                    prev_len = flen;
                    fpos += slen;
                    opos += flen;
                }
            }
            return;
        }

        const uint32_t exp_ends_bytes =
            (sh.ends_mode == 1u) ? (sh.dict_entries * 2u) : (sh.dict_entries * 4u);
        if ((sh.ends_mode != 0u && sh.ends_mode != 1u) || sh.ends_bytes != exp_ends_bytes) {
            fallback.store(true, std::memory_order_release);
            return;
        }
        const uint8_t *db = in + off_bytes;
        res.bytes.resize(sh.total_dict_bytes);
        uint32_t out_pos = 0u;
        uint32_t prev_end = 0u;
        for (uint32_t e = 1u; e < sh.dict_entries; ++e) {
            uint32_t dlen = 0u;
            uint32_t e1 = 0u;
            if (sh.ends_mode == 1u) {
                dlen = static_cast<uint32_t>(ReadU16Le(in + off_ends + static_cast<size_t>(e) * 2u));
                e1 = prev_end + dlen;
            } else {
                e1 = tzdb_read_u32_le(in + off_ends + static_cast<size_t>(e) * 4u);
                if (e1 < prev_end) {
                    if (!failed.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        first_err = "ReadVarcharDictEntriesCpu: non-monotonic dict_ends";
                    }
                    return;
                }
                dlen = e1 - prev_end;
            }
            if (e1 > sh.total_dict_bytes) {
                if (!failed.exchange(true, std::memory_order_acq_rel)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    first_err = "ReadVarcharDictEntriesCpu: dict_ends exceeds total_dict_bytes";
                }
                return;
            }
            res.lens[e - 1u] = dlen;
            if (dlen > 0u) {
                const uint8_t *sp =
                    (sh.bytes_backwards != 0u) ? (db + (sh.total_dict_bytes - e1)) : (db + prev_end);
                std::memcpy(res.bytes.data() + out_pos, sp, dlen);
                out_pos += dlen;
            }
            prev_end = e1;
        }
        res.bytes.resize(out_pos);
    };

    if (eff_n < 2u) {
        for (size_t i = 0u; i < eff_n; ++i) worker(i);
    } else {
        TzdbDecompPool().ParallelFor(eff_n, worker);
    }
    if (failed.load(std::memory_order_acquire)) {
        err = first_err;
        return false;
    }
    if (fallback.load(std::memory_order_acquire)) {
        return true;
    }

    uint64_t total_entries = 0ULL;
    uint64_t total_bytes = 0ULL;
    uint64_t total_nn = 0ULL;
    uint64_t total_disk = 0ULL;
    for (uint32_t i = 0u; i < eff_n; ++i) {
        total_entries += results[i].lens.size();
        total_bytes += results[i].bytes.size();
        total_nn += results[i].non_null_rows;
        total_disk += results[i].disk_read;
    }
    if (total_bytes > 0xFFFFFFFFULL) {
        return true;
    }

    out_offsets.resize(static_cast<size_t>(total_entries) + 1u);
    out_bytes.resize(static_cast<size_t>(total_bytes));
    out_offsets[0] = 0u;
    size_t ent_cur = 0u;
    uint32_t byte_cur = 0u;
    for (uint32_t i = 0u; i < eff_n; ++i) {
        const RgDictResult &res = results[i];
        if (!res.bytes.empty()) {
            std::memcpy(out_bytes.data() + byte_cur, res.bytes.data(), res.bytes.size());
        }
        for (size_t k = 0u; k < res.lens.size(); ++k) {
            byte_cur += res.lens[k];
            out_offsets[++ent_cur] = byte_cur;
        }
    }
    out_non_null_rows = total_nn;
    if (out_disk_bytes_read) *out_disk_bytes_read = total_disk;
    out_used_dict_only = true;
    return true;
}

bool TzdbTableHandle::ReadVarcharDictLensAndCodesForRgs(
    uint32_t col_idx, const uint32_t *rg_ids, uint32_t num_rgs,
    std::vector<TzdbVarcharRgLenCodes> &out_rgs, bool &out_used_substream_only, std::string &err,
    uint64_t *out_disk_bytes_read, bool utf8_char_lengths) const {
    out_rgs.clear();
    out_used_substream_only = false;
    if (out_disk_bytes_read) *out_disk_bytes_read = 0ULL;

    if (col_idx >= num_cols() || col_schemas_[col_idx].logical_type != TZDB_TYPE_VARCHAR) {
        err = "ReadVarcharDictLensAndCodesForRgs: invalid VARCHAR column index";
        return false;
    }
    const uint32_t eff_n = (rg_ids == nullptr) ? total_rgs_ : num_rgs;
    if (eff_n == 0u) {
        out_used_substream_only = true;
        return true;
    }
    if (!EnsureColumnChunksLoaded(col_idx, err)) {
        return false;
    }

    // Zero-I/O metadata pre-check.
    for (uint32_t i = 0u; i < eff_n; ++i) {
        const uint32_t rg = rg_ids ? rg_ids[i] : i;
        if (rg >= total_rgs_) {
            err = "ReadVarcharDictLensAndCodesForRgs: RG index out of range";
            return false;
        }
        const TzdbChunkDesc &cd = chunk(col_idx, rg);
        if (cd.row_count == 0u || cd.validity_mode == TZDB_VAL_ALL_NULL) {
            continue;
        }
        if (cd.inner_codec != TZDB_INNER_VARCHAR_DICT_SUBSTREAM &&
            cd.inner_codec != TZDB_INNER_VARCHAR_CONSTANT) {
            return true;
        }
    }

    out_rgs.resize(eff_n);
    std::vector<uint64_t> disk_reads(eff_n, 0ULL);
    std::atomic<bool> failed(false);
    std::atomic<bool> fallback(false);
    std::mutex err_mu;
    std::string first_err;

    auto worker = [&](size_t i) {
        if (failed.load(std::memory_order_acquire) || fallback.load(std::memory_order_acquire)) {
            return;
        }
        const uint32_t rg = rg_ids ? rg_ids[i] : static_cast<uint32_t>(i);
        const TzdbChunkDesc &cd = chunk(col_idx, rg);
        TzdbVarcharRgLenCodes &out = out_rgs[i];
        out.rg_idx = rg;
        out.row_count = cd.row_count;
        out.all_ascii = IsVarcharRgAllAscii(col_idx, rg) ? 1u : 0u;

        if (cd.row_count == 0u || cd.validity_mode == TZDB_VAL_ALL_NULL) {
            out.dict_entries = 1u;
            out.empty_code = TZDB_NO_EMPTY_CODE;
            out.has_null = (cd.row_count > 0u) ? 1u : 0u;
            out.code_bytes = 1u;
            out.all_ascii = 1u;
            out.dict_lens.assign(1u, 0u);
            out.codes.assign(cd.row_count, 0u);
            if (cd.row_count > 0u) {
                out.valid_bits.assign((cd.row_count + 63u) / 64u, 0ULL);
            }
            return;
        }

        std::string lerr;
        TzdbOuterChunkSubstreamReader reader;
        if (!reader.Open(fd_buffered_, file_size_, cd, lerr)) {
            if (!failed.exchange(true, std::memory_order_acq_rel)) {
                std::lock_guard<std::mutex> lk(err_mu);
                first_err = lerr;
            }
            return;
        }

        if (cd.inner_codec == TZDB_INNER_VARCHAR_CONSTANT) {
            std::vector<uint8_t> hdr_buf;
            if (!reader.ReadInnerRange(0u, static_cast<uint32_t>(sizeof(TzdbInnerVarcharConstHeader)),
                                       hdr_buf, lerr)) {
                if (!failed.exchange(true, std::memory_order_acq_rel)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    first_err = lerr;
                }
                return;
            }
            TzdbInnerVarcharConstHeader chdr;
            std::memcpy(&chdr, hdr_buf.data(), sizeof(chdr));
            const uint32_t vbytes =
                (cd.validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(cd.row_count) : 0u;
            if (chdr.num_rows != cd.row_count ||
                sizeof(chdr) + static_cast<uint64_t>(chdr.str_len) + vbytes >
                    cd.uncompressed_bytes) {
                if (!failed.exchange(true, std::memory_order_acq_rel)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    first_err = "ReadVarcharDictLensAndCodesForRgs: invalid VARCHAR_CONSTANT header";
                }
                return;
            }
            out.dict_entries = 2u;
            out.dict_lens.resize(2u);
            out.dict_lens[0] = 0u;
            uint32_t const_len = chdr.str_len;
            if (utf8_char_lengths && !out.all_ascii && chdr.str_len > 0u) {
                std::vector<uint8_t> sbuf;
                if (!reader.ReadInnerRange(
                        static_cast<uint32_t>(sizeof(chdr)),
                        static_cast<uint32_t>(sizeof(chdr) + chdr.str_len), sbuf, lerr)) {
                    if (!failed.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        first_err = lerr;
                    }
                    return;
                }
                uint32_t cp = 0u;
                for (uint32_t k = 0u; k < chdr.str_len; ++k) {
                    cp += ((sbuf[k] & 0xC0u) != 0x80u) ? 1u : 0u;
                }
                const_len = cp;
            }
            out.dict_lens[1] = const_len;
            out.empty_code = (chdr.str_len == 0u) ? 1u : TZDB_NO_EMPTY_CODE;
            out.code_bytes = 1u;
            out.codes.resize(cd.row_count);
            if (vbytes == 0u) {
                out.has_null = 0u;
                std::fill(out.codes.begin(), out.codes.end(), 1u);
            } else {
                std::vector<uint8_t> vbuf;
                if (!reader.ReadInnerRange(cd.uncompressed_bytes - vbytes, cd.uncompressed_bytes,
                                           vbuf, lerr)) {
                    if (!failed.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        first_err = lerr;
                    }
                    return;
                }
                out.has_null = 1u;
                out.valid_bits.resize((cd.row_count + 63u) / 64u, 0ULL);
                std::memcpy(out.valid_bits.data(), vbuf.data(), vbytes);
                for (uint32_t r = 0u; r < cd.row_count; ++r) {
                    out.codes[r] = BitValid(out.valid_bits.data(), r) ? 1u : 0u;
                }
            }
            disk_reads[i] = reader.disk_bytes_read();
            return;
        }

        // TZDB_INNER_VARCHAR_DICT_SUBSTREAM: read ONLY substream 0 (hdr+ends) + substream 2 (codes),
        // skipping 100% of substream 1 (dict_bytes)!
        std::vector<uint8_t> sh_buf;
        if (!reader.ReadInnerRange(0u,
                                   static_cast<uint32_t>(sizeof(TzdbInnerVarcharDictSubstreamHeader)),
                                   sh_buf, lerr)) {
            if (!failed.exchange(true, std::memory_order_acq_rel)) {
                std::lock_guard<std::mutex> lk(err_mu);
                first_err = lerr;
            }
            return;
        }
        TzdbInnerVarcharDictSubstreamHeader sh;
        std::memcpy(&sh, sh_buf.data(), sizeof(sh));
        if (sh.num_rows != cd.row_count || sh.dict_entries == 0u ||
            sh.code_bytes < 1u || sh.code_bytes > 3u) {
            if (!failed.exchange(true, std::memory_order_acq_rel)) {
                std::lock_guard<std::mutex> lk(err_mu);
                first_err = "ReadVarcharDictLensAndCodesForRgs: invalid dict substream header";
            }
            return;
        }
        if (sh.ends_mode != 0u && sh.ends_mode != 1u) {
            // Legacy Front-Coded dict (ends_mode == 2) stores lengths inside fc_stream -> fallback.
            fallback.store(true, std::memory_order_release);
            return;
        }
        const uint32_t exp_ends_bytes =
            (sh.ends_mode == 1u) ? (sh.dict_entries * 2u) : (sh.dict_entries * 4u);
        const uint64_t off_bytes = sizeof(sh) + tzdb_align_up_u64(sh.ends_bytes, 8u);
        const uint64_t off_codes = off_bytes + tzdb_align_up_u64(sh.total_dict_bytes, 8u);
        const uint64_t codes_bytes =
            static_cast<uint64_t>(sh.code_bytes) * static_cast<uint64_t>(cd.row_count);
        if (sh.ends_bytes != exp_ends_bytes || off_codes + codes_bytes > cd.uncompressed_bytes) {
            if (!failed.exchange(true, std::memory_order_acq_rel)) {
                std::lock_guard<std::mutex> lk(err_mu);
                first_err = "ReadVarcharDictLensAndCodesForRgs: substream offsets out of bounds";
            }
            return;
        }

        // Substream 0: [0 .. off_bytes) (reuses cached block 0 when it fits in block 0!).
        std::vector<uint8_t> sub0;
        if (!reader.ReadInnerRange(0u, static_cast<uint32_t>(off_bytes), sub0, lerr)) {
            if (!failed.exchange(true, std::memory_order_acq_rel)) {
                std::lock_guard<std::mutex> lk(err_mu);
                first_err = lerr;
            }
            return;
        }

        // Substream 2: [off_codes .. off_codes + codes_bytes) — dict_bytes untouched for ASCII RGs!
        std::vector<uint8_t> sub2;
        if (!reader.ReadInnerRange(static_cast<uint32_t>(off_codes),
                                   static_cast<uint32_t>(off_codes + codes_bytes), sub2, lerr)) {
            if (!failed.exchange(true, std::memory_order_acq_rel)) {
                std::lock_guard<std::mutex> lk(err_mu);
                first_err = lerr;
            }
            return;
        }

        // For non-ASCII RGs when UTF-8 character lengths are requested, read dict_bytes ONLY for
        // this RG and count non-continuation bytes once per unique dictionary entry.
        std::vector<uint8_t> sub1;
        const bool need_utf8_dict_scan =
            utf8_char_lengths && (out.all_ascii == 0u) && (sh.total_dict_bytes > 0u);
        if (need_utf8_dict_scan) {
            if (!reader.ReadInnerRange(
                    static_cast<uint32_t>(off_bytes),
                    static_cast<uint32_t>(off_bytes + sh.total_dict_bytes), sub1, lerr)) {
                if (!failed.exchange(true, std::memory_order_acq_rel)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    first_err = lerr;
                }
                return;
            }
        }
        disk_reads[i] = reader.disk_bytes_read();

        out.dict_entries = sh.dict_entries;
        out.empty_code = sh.empty_code;
        out.has_null = sh.has_null;
        out.code_bytes = static_cast<uint8_t>(sh.code_bytes);
        out.dict_lens.resize(sh.dict_entries);
        out.dict_lens[0] = 0u;
        const uint8_t *ends_p = sub0.data() + sizeof(sh);
        if (sh.ends_mode == 1u) {
            uint32_t byte_cursor = 0u;
            for (uint32_t e = 1u; e < sh.dict_entries; ++e) {
                const uint32_t blen =
                    static_cast<uint32_t>(ReadU16Le(ends_p + static_cast<size_t>(e) * 2u));
                if (need_utf8_dict_scan) {
                    const uint32_t e1 = byte_cursor + blen;
                    if (e1 > sh.total_dict_bytes) {
                        if (!failed.exchange(true, std::memory_order_acq_rel)) {
                            std::lock_guard<std::mutex> lk(err_mu);
                            first_err = "ReadVarcharDictLensAndCodesForRgs: dict_lens exceeds dict_bytes";
                        }
                        return;
                    }
                    const uint8_t *sp = (sh.bytes_backwards != 0u)
                                            ? (sub1.data() + (sh.total_dict_bytes - e1))
                                            : (sub1.data() + byte_cursor);
                    uint32_t cp = 0u;
                    for (uint32_t k = 0u; k < blen; ++k) {
                        cp += ((sp[k] & 0xC0u) != 0x80u) ? 1u : 0u;
                    }
                    out.dict_lens[e] = cp;
                    byte_cursor = e1;
                } else {
                    out.dict_lens[e] = blen;
                }
            }
        } else {
            uint32_t prev = tzdb_read_u32_le(ends_p);
            if (prev != 0u) {
                if (!failed.exchange(true, std::memory_order_acq_rel)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    first_err = "ReadVarcharDictLensAndCodesForRgs: dict_ends[0] != 0";
                }
                return;
            }
            for (uint32_t e = 1u; e < sh.dict_entries; ++e) {
                const uint32_t cur = tzdb_read_u32_le(ends_p + static_cast<size_t>(e) * 4u);
                if (cur < prev || cur > sh.total_dict_bytes) {
                    if (!failed.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        first_err = "ReadVarcharDictLensAndCodesForRgs: corrupt dict_ends";
                    }
                    return;
                }
                const uint32_t blen = cur - prev;
                if (need_utf8_dict_scan) {
                    const uint8_t *sp = (sh.bytes_backwards != 0u)
                                            ? (sub1.data() + (sh.total_dict_bytes - cur))
                                            : (sub1.data() + prev);
                    uint32_t cp = 0u;
                    for (uint32_t k = 0u; k < blen; ++k) {
                        cp += ((sp[k] & 0xC0u) != 0x80u) ? 1u : 0u;
                    }
                    out.dict_lens[e] = cp;
                } else {
                    out.dict_lens[e] = blen;
                }
                prev = cur;
            }
        }

        const uint32_t n = cd.row_count;
        out.codes.resize(n);
        const uint8_t *cp = sub2.data();
        if (sh.code_bytes == 1u) {
            for (uint32_t r = 0u; r < n; ++r) {
                const uint32_t c = static_cast<uint32_t>(cp[r]);
                if (c >= sh.dict_entries) {
                    if (!failed.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        first_err = "ReadVarcharDictLensAndCodesForRgs: code out of range";
                    }
                    return;
                }
                out.codes[r] = c;
            }
        } else if (sh.code_bytes == 2u) {
            const uint8_t *p1 = cp + n;
            for (uint32_t r = 0u; r < n; ++r) {
                const uint32_t c =
                    static_cast<uint32_t>(cp[r]) | (static_cast<uint32_t>(p1[r]) << 8u);
                if (c >= sh.dict_entries) {
                    if (!failed.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        first_err = "ReadVarcharDictLensAndCodesForRgs: code out of range";
                    }
                    return;
                }
                out.codes[r] = c;
            }
        } else {
            const uint8_t *p1 = cp + n;
            const uint8_t *p2 = cp + static_cast<size_t>(n) * 2u;
            for (uint32_t r = 0u; r < n; ++r) {
                const uint32_t c = static_cast<uint32_t>(cp[r]) |
                                   (static_cast<uint32_t>(p1[r]) << 8u) |
                                   (static_cast<uint32_t>(p2[r]) << 16u);
                if (c >= sh.dict_entries) {
                    if (!failed.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        first_err = "ReadVarcharDictLensAndCodesForRgs: code out of range";
                    }
                    return;
                }
                out.codes[r] = c;
            }
        }

        if (sh.has_null != 0u) {
            out.valid_bits.assign((n + 63u) / 64u, 0ULL);
            for (uint32_t r = 0u; r < n; ++r) {
                if (out.codes[r] != 0u) {
                    out.valid_bits[r >> 6u] |= (1ULL << (r & 63u));
                }
            }
        }
    };

    if (eff_n < 2u) {
        for (size_t i = 0u; i < eff_n; ++i) worker(i);
    } else {
        TzdbDecompPool().ParallelFor(eff_n, worker);
    }
    if (failed.load(std::memory_order_acquire)) {
        out_rgs.clear();
        err = first_err;
        return false;
    }
    if (fallback.load(std::memory_order_acquire)) {
        out_rgs.clear();
        return true;
    }

    if (out_disk_bytes_read) {
        uint64_t sum_disk = 0ULL;
        for (uint32_t i = 0u; i < eff_n; ++i) sum_disk += disk_reads[i];
        *out_disk_bytes_read = sum_disk;
    }
    out_used_substream_only = true;
    return true;
}

bool TzdbTableHandle::ReadVarcharLengthsOnlyCpu(uint32_t col_idx, const uint32_t *rg_ids,
                                                uint32_t num_rgs,
                                                std::vector<uint32_t> &out_lengths,
                                                std::vector<uint64_t> &out_valid_bits,
                                                bool &out_used_len_only, std::string &err,
                                                uint64_t *out_disk_bytes_read) const {
    out_lengths.clear();
    out_valid_bits.clear();
    out_used_len_only = false;

    std::vector<TzdbVarcharRgLenCodes> rgs;
    if (!ReadVarcharDictLensAndCodesForRgs(col_idx, rg_ids, num_rgs, rgs, out_used_len_only, err,
                                           out_disk_bytes_read)) {
        return false;
    }
    if (!out_used_len_only) {
        return true;
    }

    uint64_t total_rows = 0ULL;
    bool any_null = false;
    for (size_t i = 0u; i < rgs.size(); ++i) {
        total_rows += rgs[i].row_count;
        if (rgs[i].has_null != 0u) any_null = true;
    }

    out_lengths.resize(static_cast<size_t>(total_rows), 0u);
    if (any_null && total_rows > 0ULL) {
        out_valid_bits.assign(static_cast<size_t>((total_rows + 63ULL) / 64ULL), 0ULL);
    }

    uint64_t dst_row = 0ULL;
    for (size_t i = 0u; i < rgs.size(); ++i) {
        const TzdbVarcharRgLenCodes &rg = rgs[i];
        const uint32_t n = rg.row_count;
        const uint32_t *dlens = rg.dict_lens.data();
        const uint32_t *codes = rg.codes.data();
        if (!any_null) {
            for (uint32_t r = 0u; r < n; ++r) {
                out_lengths[static_cast<size_t>(dst_row + r)] = dlens[codes[r]];
            }
        } else {
            for (uint32_t r = 0u; r < n; ++r) {
                const uint32_t code = codes[r];
                const uint64_t gr = dst_row + r;
                if (code != 0u) {
                    out_lengths[static_cast<size_t>(gr)] = dlens[code];
                    out_valid_bits[static_cast<size_t>(gr >> 6u)] |= (1ULL << (gr & 63u));
                } else {
                    out_lengths[static_cast<size_t>(gr)] = 0u;
                }
            }
        }
        dst_row += n;
    }
    return true;
}

bool TzdbTableHandle::ReadFixedRleUniqueValuesCpu(uint32_t col_idx, const uint32_t *rg_ids,
                                                  uint32_t num_rgs, std::vector<int64_t> &out_vals,
                                                  bool &out_all_rle, std::string &err) const {
    out_vals.clear();
    out_all_rle = true;
    if (col_idx >= num_cols()) {
        err = "ReadFixedRleUniqueValuesCpu: column index out of range";
        return false;
    }
    const TzdbColSchema &sc = col_schemas_[col_idx];
    const uint32_t eb = sc.type_width;
    if (sc.logical_type == TZDB_TYPE_VARCHAR || IsTzdbFixedFloating(sc.logical_type) ||
        (eb != 1u && eb != 2u && eb != 4u && eb != 8u)) {
        err = "ReadFixedRleUniqueValuesCpu: requires 1/2/4/8-byte non-floating fixed column";
        return false;
    }
    const uint32_t eff_n = (rg_ids == nullptr) ? total_rgs_ : num_rgs;
    if (eff_n == 0u) {
        return true;
    }
    if (!EnsureColumnChunksLoaded(col_idx, err)) {
        return false;
    }
    for (uint32_t i = 0u; i < eff_n; ++i) {
        const uint32_t rg = rg_ids ? rg_ids[i] : i;
        if (rg >= total_rgs_) {
            err = "ReadFixedRleUniqueValuesCpu: RG index out of range";
            return false;
        }
    }

    const bool is_signed = IsTzdbFixedSigned(sc.logical_type);
    std::vector<std::vector<int64_t>> per_rg(eff_n);
    std::atomic<bool> all_rle(true);
    std::atomic<bool> failed(false);
    std::mutex err_mu;
    std::string first_err;

    auto worker = [&](size_t i) {
        if (failed.load(std::memory_order_acquire)) return;
        const uint32_t rg = rg_ids ? rg_ids[i] : static_cast<uint32_t>(i);
        const TzdbChunkDesc &cd = chunk(col_idx, rg);
        if (cd.row_count == 0u || cd.validity_mode == TZDB_VAL_ALL_NULL) {
            return;
        }
        std::vector<int64_t> &dst = per_rg[i];

        if (cd.inner_codec == TZDB_INNER_CONSTANT && cd.zone_map.has_min_max &&
            cd.zone_map.null_count < cd.row_count) {
            dst.push_back(cd.zone_map.min_i64);
            return;
        }

        std::string lerr;
        if (cd.inner_codec == TZDB_INNER_RLE) {
            TzdbOuterChunkSubstreamReader reader;
            if (!reader.Open(fd_buffered_, file_size_, cd, lerr)) {
                if (!failed.exchange(true, std::memory_order_acq_rel)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    first_err = lerr;
                }
                return;
            }
            std::vector<uint8_t> hdr_buf;
            if (!reader.ReadInnerRange(0u, static_cast<uint32_t>(sizeof(TzdbInnerRleHeader)),
                                       hdr_buf, lerr)) {
                if (!failed.exchange(true, std::memory_order_acq_rel)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    first_err = lerr;
                }
                return;
            }
            TzdbInnerRleHeader hdr;
            std::memcpy(&hdr, hdr_buf.data(), sizeof(hdr));
            const uint32_t vals_padded = tzdb_align_up_u32(hdr.num_runs * eb, 4u);
            const uint32_t vbytes =
                (cd.validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(cd.row_count) : 0u;
            const uint64_t need =
                sizeof(hdr) + vals_padded + static_cast<uint64_t>(hdr.num_runs) * 4ULL + vbytes;
            if (hdr.num_runs == 0u || hdr.num_rows != cd.row_count || hdr.elem_bytes != eb ||
                need > cd.uncompressed_bytes) {
                if (!failed.exchange(true, std::memory_order_acq_rel)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    first_err = "ReadFixedRleUniqueValuesCpu: corrupt RLE header";
                }
                return;
            }
            if (cd.validity_mode == TZDB_VAL_ALL_VALID) {
                // Non-null RLE: read ONLY substream 0 (hdr + run_vals), skipping run_lens!
                std::vector<uint8_t> sub0;
                if (!reader.ReadInnerRange(0u, static_cast<uint32_t>(sizeof(hdr)) + vals_padded,
                                           sub0, lerr)) {
                    if (!failed.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        first_err = lerr;
                    }
                    return;
                }
                const uint8_t *rv = sub0.data() + sizeof(hdr);
                dst.resize(hdr.num_runs);
                for (uint32_t r = 0u; r < hdr.num_runs; ++r) {
                    dst[r] = static_cast<int64_t>(
                        LoadFixedU64Cpu(rv + static_cast<size_t>(r) * eb, eb, is_signed));
                }
                return;
            }
            // Nullable RLE: inspect run_lens + valid_bits to emit only runs with >= 1 valid row.
            std::vector<uint8_t> full;
            if (!reader.ReadInnerRange(0u, cd.uncompressed_bytes, full, lerr)) {
                if (!failed.exchange(true, std::memory_order_acq_rel)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    first_err = lerr;
                }
                return;
            }
            const uint8_t *rv = full.data() + sizeof(hdr);
            const uint8_t *rl = rv + vals_padded;
            const uint64_t *vbits =
                reinterpret_cast<const uint64_t *>(full.data() + cd.uncompressed_bytes - vbytes);
            dst.reserve(hdr.num_runs);
            uint32_t row = 0u;
            for (uint32_t run = 0u; run < hdr.num_runs; ++run) {
                const uint32_t rlen = tzdb_read_u32_le(rl + static_cast<size_t>(run) * 4u);
                if (rlen > cd.row_count - row) {
                    if (!failed.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        first_err = "ReadFixedRleUniqueValuesCpu: RLE run_len overflow";
                    }
                    return;
                }
                bool any_valid = false;
                uint32_t r_cur = row;
                const uint32_t r_end = row + rlen;
                while (r_cur < r_end) {
                    const uint32_t widx = r_cur >> 6u;
                    const uint32_t bstart = r_cur & 63u;
                    const uint32_t take = std::min<uint32_t>(64u - bstart, r_end - r_cur);
                    const uint64_t mask =
                        (take == 64u) ? ~0ULL : (((1ULL << take) - 1ULL) << bstart);
                    if ((vbits[widx] & mask) != 0ULL) {
                        any_valid = true;
                        break;
                    }
                    r_cur += take;
                }
                if (any_valid) {
                    dst.push_back(static_cast<int64_t>(
                        LoadFixedU64Cpu(rv + static_cast<size_t>(run) * eb, eb, is_signed)));
                }
                row = r_end;
            }
            return;
        }

        // Non-RLE RG in a mixed column: mark out_all_rle = false, still extract exact values.
        all_rle.store(false, std::memory_order_release);

        if (cd.inner_codec == TZDB_INNER_DICT_BYTE_SPLIT &&
            cd.validity_mode == TZDB_VAL_ALL_VALID) {
            TzdbOuterChunkSubstreamReader reader;
            if (!reader.Open(fd_buffered_, file_size_, cd, lerr)) {
                if (!failed.exchange(true, std::memory_order_acq_rel)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    first_err = lerr;
                }
                return;
            }
            std::vector<uint8_t> hdr_buf;
            if (!reader.ReadInnerRange(0u, static_cast<uint32_t>(sizeof(TzdbInnerDictBsHeader)),
                                       hdr_buf, lerr)) {
                if (!failed.exchange(true, std::memory_order_acq_rel)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    first_err = lerr;
                }
                return;
            }
            TzdbInnerDictBsHeader hdr;
            std::memcpy(&hdr, hdr_buf.data(), sizeof(hdr));
            const uint32_t dpadded = tzdb_align_up_u32(hdr.num_dict * eb, 8u);
            if (hdr.num_dict > 0u && hdr.num_rows == cd.row_count && hdr.elem_bytes == eb &&
                sizeof(hdr) + dpadded <= cd.uncompressed_bytes) {
                std::vector<uint8_t> sub0;
                if (!reader.ReadInnerRange(0u, static_cast<uint32_t>(sizeof(hdr)) + dpadded, sub0,
                                           lerr)) {
                    if (!failed.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        first_err = lerr;
                    }
                    return;
                }
                const uint8_t *dv = sub0.data() + sizeof(hdr);
                dst.resize(hdr.num_dict);
                for (uint32_t d = 0u; d < hdr.num_dict; ++d) {
                    dst[d] = static_cast<int64_t>(
                        LoadFixedU64Cpu(dv + static_cast<size_t>(d) * eb, eb, is_signed));
                }
                return;
            }
        }

        std::vector<uint8_t> raw_vals(static_cast<size_t>(cd.row_count) * eb);
        std::vector<uint64_t> vbits;
        const bool has_null = (cd.validity_mode == TZDB_VAL_BITMASK);
        if (has_null) vbits.assign((cd.row_count + 63u) / 64u, 0ULL);
        if (!DecodeFixedRgCpu(col_idx, rg, raw_vals.data(), has_null ? vbits.data() : nullptr,
                              lerr)) {
            if (!failed.exchange(true, std::memory_order_acq_rel)) {
                std::lock_guard<std::mutex> lk(err_mu);
                first_err = lerr;
            }
            return;
        }
        dst.reserve(cd.row_count);
        for (uint32_t r = 0u; r < cd.row_count; ++r) {
            if (has_null && !BitValid(vbits.data(), r)) continue;
            dst.push_back(static_cast<int64_t>(
                LoadFixedU64Cpu(raw_vals.data() + static_cast<size_t>(r) * eb, eb, is_signed)));
        }
    };

    if (eff_n < 2u) {
        for (size_t i = 0u; i < eff_n; ++i) worker(i);
    } else {
        TzdbDecompPool().ParallelFor(eff_n, worker);
    }
    if (failed.load(std::memory_order_acquire)) {
        err = first_err;
        return false;
    }

    size_t total = 0u;
    for (uint32_t i = 0u; i < eff_n; ++i) total += per_rg[i].size();
    out_vals.reserve(total);
    for (uint32_t i = 0u; i < eff_n; ++i) {
        out_vals.insert(out_vals.end(), per_rg[i].begin(), per_rg[i].end());
    }
    out_all_rle = all_rle.load(std::memory_order_acquire);
    return true;
}

} // namespace tenzza
} // namespace duckdb
