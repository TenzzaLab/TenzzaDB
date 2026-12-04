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
std::vector<row_t> rowids[2];
vector<StorageIndex> key_column;
DataChunk fetched;
Vector ids(LogicalType::ROW_TYPE);
if (table) {
    key_column.push_back(ResolveLateFetchStorageIndex(*table,scan.column_ids[key]));
    fetched.Initialize(ctx.client,{LogicalType::VARCHAR});
}
auto count_rows = [&](unsigned s){return saved[s].RowCount()+rowids[s].size();};
auto collect = [&](unsigned s) {
    if (!pending[s]) return;
    check(async_api->wait(owner.worker,s,error));
    auto &v = slots[s];
    const bool late = !rowids[s].empty();
    idx_t used=0, base=results[id].size();
    auto fetch_keys = [&] {
        if (!used) return;
        ColumnFetchState pins;
        fetched.Reset();
        table->GetStorage().Fetch(DuckTransaction::Get(ctx.client,table->catalog),fetched,key_column,ids,used,pins);
        if (fetched.size()!=used) throw CompactScanLimit{};
        for (idx_t i=0;i<used;++i) {
            auto value=fetched.GetValue(0,i);
            const auto bytes=value.IsNull()?0:StringValue::Get(value).size();
            if (matching_bytes.fetch_add(bytes)+bytes>text_cap) throw CompactScanLimit{};
            results[id][base+i].first=std::move(value);
        }
        base+=used; used=0;
    };
    for (idx_t i = 0; i < count_rows(s); ++i) {
        if (!v.flags[i]) continue;
        const auto len = v.ends[i+1] - v.ends[i];
        const auto bytes = len + (late ? 0 : saved[s].StringOffsets()[i+1] - saved[s].StringOffsets()[i]);
        if (matching_rows.fetch_add(1) >= 8192 || matching_bytes.fetch_add(bytes) + bytes > text_cap)
            throw CompactScanLimit{};
        if (late) FlatVector::GetData<row_t>(ids)[used++]=rowids[s][i];
        results[id].emplace_back(late ? Value(LogicalType::VARCHAR) : saved[s].ValueAt(i,LogicalType::VARCHAR),
            Value(string(reinterpret_cast<const char *>(v.bytes + v.ends[i]),len)));
        if (used==STANDARD_VECTOR_SIZE) fetch_keys();
    }
    fetch_keys();
    saved[s].Reset(); rowids[s].clear(); pending[s] = false;
};
auto submit = [&] {
    if (!count_rows(active)) return;
    plan.aggregate_backend.Wait();
    check(async_api->submit(owner.worker,active,NumericCast<uint32_t>(count_rows(active)),error));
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
    const bool late = fmt == nullptr;
    const auto *ks = late ? nullptr : UnifiedVectorFormat::GetData<string_t>(kf);
    idx_t kb = 0, tb = 0;
    for (idx_t i=0; i<count; ++i) {
        const auto k = kf.sel->get_index(i);
        if (!late && kf.validity.RowIsValid(k)) kb += ks[k].GetSize();
        const auto t = fmt ? fmt->sel->get_index(i) : i;
        if (!fmt || fmt->validity.RowIsValid(t)) tb += values[t].GetSize();
    }
    if (kb > text_cap || tb > text_cap || count > batch_rows) throw CompactScanLimit{};
    if (count_rows(active) && late != !rowids[active].empty()) submit();
    auto rows = count_rows(active);
    if (rows + count > batch_rows || slots[active].ends[rows] + tb > text_cap ||
        saved[active].StringByteSize() + kb > text_cap) { submit(); rows = 0; }
    auto &v = slots[active];
    auto offset = v.ends[rows];
    for (idx_t i=0; i<count; ++i) {
        const auto t = fmt ? fmt->sel->get_index(i) : i;
        const bool valid = !fmt || fmt->validity.RowIsValid(t);
        v.valid[rows+i] = valid;
        if (valid) {
            const auto len = values[t].GetSize();
            if (len) std::memcpy(v.bytes+offset, values[t].GetData(),len);
            offset += len;
        }
        v.ends[rows+i+1] = offset;
    }
    if (late) {
        const auto *ids=UnifiedVectorFormat::GetData<row_t>(kf);
        for (idx_t i=0;i<count;++i) {
            const auto j=kf.sel->get_index(i);
            if (!kf.validity.RowIsValid(j) || ids[j]<0 || ids[j]>=MAX_ROW_ID) throw CompactScanLimit{};
            rowids[active].push_back(ids[j]);
        }
    } else saved[active].Append(keys,count,NumericCast<int64_t>(kb));
    if (rows+count == batch_rows || offset >= byte_target || saved[active].StringByteSize() >= byte_target) submit();
};
auto fragment_sink = [&](Vector &keys, const string_t *values, idx_t count) { append(keys,values,count,nullptr); };
while (!retry.load()) {
    input.Reset();
    if (cursor) { if (cursor->Read<true>(input,key,text,fragment_sink)) continue; }
    else scan.function.function(ctx.client,in,input);
    if (!input.size()) break;
    UnifiedVectorFormat tf;
    input.data[text].ToUnifiedFormat(input.size(),tf);
    append(input.data[key],UnifiedVectorFormat::GetData<string_t>(tf),input.size(),&tf);
}
if (!retry.load()) { submit(); collect(active ^ 1); }
