// SPDX-License-Identifier: Apache-2.0
namespace {
struct AsyncContains {
    hipStream_t stream = nullptr;
    hipEvent_t events[2]{};
    uint8_t *host[2]{}, *device[2]{};
    tqex_literal::Pattern pattern{};
    bool pending[2]{};
    unsigned rows = 0, bytes = 0, length = 0;
    tqex_contains_slot view(uint8_t *p) const {
        auto data = p + (rows + 1) * sizeof(uint32_t);
        return {data, data + bytes, data + bytes + rows, reinterpret_cast<uint32_t *>(p)};
    }
    ~AsyncContains() {
        if (stream) (void)hipStreamSynchronize(stream);
        for (int i = 0; i < 2; ++i) {
            if (events[i]) (void)hipEventDestroy(events[i]);
            if (host[i]) (void)hipHostFree(host[i]);
            if (device[i]) (void)hipFree(device[i]);
        }
        if (stream) (void)hipStreamDestroy(stream);
    }
};
template<class F> int contains_checked(F fn, char *error) {
    try { fn(); return TQEX_COMPACT_OK; }
    catch (const Limit &) { return TQEX_COMPACT_RETRY; }
    catch (const std::bad_alloc &) { return TQEX_COMPACT_RETRY; }
    catch (const std::exception &e) { std::snprintf(error,256,"%s",e.what()); return TQEX_COMPACT_ERROR; }
}
int async_create(unsigned rows, unsigned bytes, const uint8_t *literal, unsigned length,
                 void **out, tqex_contains_slot slots[2], char *error) {
    return contains_checked([&] {
        if (!out || !slots) throw std::invalid_argument("missing contains slots");
        *out = nullptr;
        if (!rows || rows > contains_rows || !bytes || bytes > contains_bytes || !literal ||
            !length || length > contains_literal) throw std::invalid_argument("invalid contains capacity/literal");
        ok(hipSetDevice(0));
        auto w = std::make_unique<AsyncContains>();
        w->rows = rows; w->bytes = bytes; w->length = length;
        const size_t size = bytes + rows * 2 + (rows + 1) * sizeof(uint32_t);
        ok(hipStreamCreateWithFlags(&w->stream, hipStreamNonBlocking));
        w->pattern = tqex_literal::Prepare(literal, length);
        for (unsigned i = 0; i < 2; ++i) {
            ok(hipHostMalloc(&w->host[i], size)); ok(hipMalloc(&w->device[i], size));
            ok(hipEventCreateWithFlags(&w->events[i], hipEventDisableTiming));
            slots[i] = w->view(w->host[i]);
        }
        *out = w.release();
    }, error);
}
int async_submit(void *worker, unsigned slot, unsigned rows, char *error) {
    return contains_checked([&] {
        if (!worker || slot > 1) throw std::invalid_argument("invalid contains slot");
        auto &w = *static_cast<AsyncContains *>(worker);
        if (!rows || rows > w.rows || w.pending[slot]) throw std::invalid_argument("contains slot not writable");
        const auto h = w.view(w.host[slot]), d = w.view(w.device[slot]);
        if (h.ends[0] || h.ends[rows] > w.bytes || !std::is_sorted(h.ends,h.ends + rows + 1))
            throw std::invalid_argument("invalid contains offsets");
        ok(hipMemcpyAsync(d.bytes,h.bytes,h.ends[rows],hipMemcpyHostToDevice,w.stream));
        ok(hipMemcpyAsync(d.ends,h.ends,(rows+1)*sizeof(uint32_t),hipMemcpyHostToDevice,w.stream));
        ok(hipMemcpyAsync(d.valid,h.valid,rows,hipMemcpyHostToDevice,w.stream));
        literal_contains<<<(rows+255)/256,256,0,w.stream>>>(d,rows,w.pattern,d.flags);
        ok(hipGetLastError());
        ok(hipMemcpyAsync(h.flags,d.flags,rows,hipMemcpyDeviceToHost,w.stream));
        ok(hipEventRecord(w.events[slot],w.stream)); w.pending[slot] = true;
    }, error);
}
int async_wait(void *worker, unsigned slot, char *error) {
    return contains_checked([&] {
        if (!worker || slot > 1) throw std::invalid_argument("invalid contains slot");
        auto &w = *static_cast<AsyncContains *>(worker);
        if (!w.pending[slot]) throw std::invalid_argument("contains slot not submitted");
        ok(hipEventSynchronize(w.events[slot])); w.pending[slot] = false;
    }, error);
}
} // namespace
extern "C" const tqex_async_contains_api *tqex_rocm_async_contains_v1() {
    static const tqex_async_contains_api api{async_create,async_submit,async_wait,
        [](void *w) { delete static_cast<AsyncContains *>(w); }};
    return &api;
}
