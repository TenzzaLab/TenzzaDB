#pragma once

#include "tenzza_storage_api.h"
#include <memory>
#include <string>

namespace duckdb {
class Connection;
namespace tenzza {

const char *ReadStorageRangesToGpu(const TenzzaLakehouseIoReadReq *ranges, uint32_t count,
                                   TenzzaStream stream = nullptr, int32_t device_id = 0);

void RegisterLakehouseFileSystem(const Connection &con);

struct LakehouseFileState;

class LakehouseParquetFile {
public:
    explicit LakehouseParquetFile(const std::string &path);
    ~LakehouseParquetFile();
    LakehouseParquetFile(const LakehouseParquetFile &) = delete;
    LakehouseParquetFile &operator=(const LakehouseParquetFile &) = delete;

    std::string Path() const;
    const char *Transport() const;

private:
    std::string token;
    std::shared_ptr<LakehouseFileState> state;
};

}
}
