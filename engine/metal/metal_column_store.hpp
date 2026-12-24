#pragma once

#include "metal_fixed_comp.hpp"
#include "tenzza_storage_api.h"
#include "tenzza_types.h"
#include <cstdint>
#include <memory>

namespace m8 {

// Pin a resident fixed column as a flat GPU buffer matching `view.dtype` (unpacking/widening
// on GPU into a detachable Tier-1.5 soft cache if stored as COL_FIXED_COMP).
std::shared_ptr<void> pinFixed(TenzzaColumnView &view);

// Pin a resident fixed column by (tableHash, rows, colIdx) into `viewOut` (flat GPU buffer).
std::shared_ptr<void> pinFixedByKey(uint64_t tableHash, uint64_t rows, uint32_t colIdx,
                                    TenzzaColumnView &viewOut);

// Pin a resident fixed column directly in compressed 32-row FOR+BP format (ZERO flat decode!).
// Returns non-null pin iff the column is currently stored in compressed FOR+BP form.
std::shared_ptr<void> pinFixedComp(const TenzzaColumnView &view, FixedCompView &out);

uint64_t fixedSoftCacheReclaim(uint64_t bytesNeeded);
uint64_t fixedEvictUnpinned(uint64_t bytesNeeded);
uint64_t pinnedStoreBytes();
void noteCompressedSegsLoaded(uint64_t delta, int32_t layout);
const TenzzaColumnStoreAPI *residentStore();

} // namespace m8
