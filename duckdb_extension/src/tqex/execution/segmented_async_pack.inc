// SPDX-License-Identifier: Apache-2.0
struct AsyncOwner {
    const tqex_async_contains_api *api;
    void *worker;
    ~AsyncOwner() { if (worker) api->destroy(worker); }
} owner{async_api, nullptr};
tqex_contains_slot slots[2]{};
char error[256]{};
auto check = [&](int rc) {
    if (rc == TQEX_COMPACT_RETRY) throw CompactScanLimit{};
    if (rc != TQEX_COMPACT_OK) throw ExecutorException("async contains: %s", error);
};
NativeHostColumnBuffer saved[2];
for (auto &k : saved) k.Initialize(LogicalTypeId::VARCHAR, TQEX_BATCH_SCALAR_STRING, batch_rows);
unsigned active = 0;
bool pending[2]{};
auto collect = [&](unsigned s) {
    if (!pending[s]) return;
    check(async_api->wait(owner.worker,s,error));
    auto &v = slots[s];
    for (idx_t i = 0; i < saved[s].RowCount(); ++i) {
        if (!v.flags[i]) continue;
        const auto len = v.ends[i+1] - v.ends[i];
        const auto bytes = len + saved[s].StringOffsets()[i+1] - saved[s].StringOffsets()[i];
        if (matching_rows.fetch_add(1) >= 8192 || matching_bytes.fetch_add(bytes) + bytes > text_cap)
            throw CompactScanLimit{};
        results[id].emplace_back(saved[s].ValueAt(i,LogicalType::VARCHAR),
            Value(string(reinterpret_cast<const char *>(v.bytes + v.ends[i]),len)));
    }
    saved[s].Reset(); pending[s] = false;
};
auto submit = [&] {
    if (!saved[active].RowCount()) return;
    plan.aggregate_backend.Wait();
    check(async_api->submit(owner.worker,active,NumericCast<uint32_t>(saved[active].RowCount()),error));
    pending[active] = true;
    active ^= 1; collect(active);
};
auto append = [&](Vector &keys, const string_t *values, idx_t count, const UnifiedVectorFormat *fmt) {
    if (!owner.worker) {
        check(async_api->create(batch_rows,text_cap,it->literal.data(),NumericCast<uint32_t>(it->literal.size()),
                                &owner.worker,slots,error));
        slots[0].ends[0] = slots[1].ends[0] = 0;
    }
    UnifiedVectorFormat kf;
    keys.ToUnifiedFormat(count,kf);
    const auto *ks = UnifiedVectorFormat::GetData<string_t>(kf);
    idx_t kb = 0, tb = 0;
    for (idx_t i=0; i<count; ++i) {
        const auto k = kf.sel->get_index(i);
        if (kf.validity.RowIsValid(k)) kb += ks[k].GetSize();
        const auto t = fmt ? fmt->sel->get_index(i) : i;
        if (!fmt || fmt->validity.RowIsValid(t)) tb += values[t].GetSize();
    }
    if (kb > text_cap || tb > text_cap || count > batch_rows) throw CompactScanLimit{};
    auto rows = saved[active].RowCount();
    if (rows + count > batch_rows || slots[active].ends[rows] + tb > text_cap ||
        saved[active].StringByteSize() + kb > text_cap) { submit(); rows = 0; }
    auto &v = slots[active];
    auto offset = v.ends[rows];
    for (idx_t i=0; i<count; ++i) {
        const auto t = fmt ? fmt->sel->get_index(i) : i;
        if ((v.valid[rows+i] = !fmt || fmt->validity.RowIsValid(t))) {
            const auto len = values[t].GetSize();
            if (len) std::memcpy(v.bytes+offset, values[t].GetData(),len);
            offset += len;
        }
        v.ends[rows+i+1] = offset;
    }
    saved[active].Append(keys,count,NumericCast<int64_t>(kb));
    if (rows+count == batch_rows || offset >= byte_target || saved[active].StringByteSize() >= byte_target) submit();
};
auto fragment_sink = [&](Vector &keys, const string_t *values, idx_t count) { append(keys,values,count,nullptr); };
while (!retry.load()) {
    input.Reset();
    if (cursor) { if (cursor->Read(input,key,text,fragment_sink)) continue; }
    else scan.function.function(ctx.client,in,input);
    if (!input.size()) break;
    UnifiedVectorFormat tf;
    input.data[text].ToUnifiedFormat(input.size(),tf);
    append(input.data[key],UnifiedVectorFormat::GetData<string_t>(tf),input.size(),&tf);
}
if (!retry.load()) { submit(); collect(active ^ 1); }
