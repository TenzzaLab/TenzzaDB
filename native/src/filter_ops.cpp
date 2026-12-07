#include <ATen/ATen.h>
#include <torch/library.h>

namespace tqex {

at::Tensor filter_indices(const at::Tensor &mask) {
    TORCH_CHECK(mask.dim() == 1, "tqex::filter_indices expects a one-dimensional mask");
    TORCH_CHECK(mask.scalar_type() == at::kBool, "tqex::filter_indices expects a boolean mask");
    return at::nonzero(mask).reshape({-1});
}

at::Tensor filter_values(const at::Tensor &data, const at::Tensor &mask) {
    TORCH_CHECK(data.dim() == 1, "tqex::filter_values expects one-dimensional data");
    TORCH_CHECK(mask.dim() == 1, "tqex::filter_values expects a one-dimensional mask");
    TORCH_CHECK(mask.scalar_type() == at::kBool, "tqex::filter_values expects a boolean mask");
    TORCH_CHECK(data.size(0) == mask.size(0), "tqex::filter_values data and mask lengths differ");
    TORCH_CHECK(data.device() == mask.device(), "tqex::filter_values data and mask devices differ");
    return at::masked_select(data, mask);
}

at::Tensor gather_rows(const at::Tensor &data, const at::Tensor &index) {
    TORCH_CHECK(data.dim() >= 1, "tqex::gather_rows expects data with at least one dimension");
    TORCH_CHECK(index.dim() == 1, "tqex::gather_rows expects a one-dimensional index");
    TORCH_CHECK(index.scalar_type() == at::kInt || index.scalar_type() == at::kLong,
                "tqex::gather_rows expects int32 or int64 indices");
    TORCH_CHECK(data.device() == index.device(), "tqex::gather_rows data and index devices differ");
    auto normalized_index = index.scalar_type() == at::kLong ? index : index.to(at::kLong);
    return at::index_select(data, 0, normalized_index);
}

at::Tensor count_distinct(const at::Tensor &data, const at::Tensor &group_id, int64_t group_num) {
    TORCH_CHECK(data.dim() == 1, "tqex::count_distinct expects one-dimensional data");
    TORCH_CHECK(group_id.dim() == 1, "tqex::count_distinct expects one-dimensional group ids");
    TORCH_CHECK(data.size(0) == group_id.size(0), "tqex::count_distinct data and group lengths differ");
    TORCH_CHECK(data.device() == group_id.device(), "tqex::count_distinct data and groups devices differ");
    TORCH_CHECK(group_num >= 0, "tqex::count_distinct group count must be non-negative");

    auto groups = group_id.to(at::kLong);
    auto group_order = at::argsort(groups, true, -1, false);
    auto grouped_data = at::index_select(data, 0, group_order);
    auto grouped_groups = at::index_select(groups, 0, group_order);
    auto order = at::argsort(grouped_data, true, -1, false);
    auto sorted_data = at::index_select(grouped_data, 0, order);
    auto sorted_groups = at::index_select(grouped_groups, 0, order);
    auto keep = at::ones({sorted_data.size(0)}, sorted_data.options().dtype(at::kBool));
    if (sorted_data.size(0) > 1) {
        auto previous_end = sorted_data.size(0) - 1;
        auto same_value = sorted_data.slice(0, 1).eq(sorted_data.slice(0, 0, previous_end));
        auto same_group = sorted_groups.slice(0, 1).eq(sorted_groups.slice(0, 0, previous_end));
        keep.slice(0, 1).copy_(at::logical_not(at::logical_and(same_value, same_group)));
    }
    auto kept_groups = at::masked_select(sorted_groups, keep);
    auto result = at::zeros({group_num}, groups.options().dtype(at::kLong));
    result.scatter_add_(0, kept_groups, at::ones_like(kept_groups, kept_groups.options().dtype(at::kLong)));
    return result;
}

at::Tensor grouped_numeric_reduce(const at::Tensor &data, const at::Tensor &group_id, int64_t group_num,
                                  const std::string &reduce) {
    TORCH_CHECK(data.dim() == 1, "tqex::grouped_numeric_reduce expects one-dimensional data");
    TORCH_CHECK(group_id.dim() == 1, "tqex::grouped_numeric_reduce expects one-dimensional group ids");
    TORCH_CHECK(data.size(0) == group_id.size(0),
                "tqex::grouped_numeric_reduce data and group lengths differ");
    TORCH_CHECK(data.device() == group_id.device(),
                "tqex::grouped_numeric_reduce data and groups devices differ");
    TORCH_CHECK(group_num >= 0, "tqex::grouped_numeric_reduce group count must be non-negative");
    TORCH_CHECK(
        data.scalar_type() == at::kInt || data.scalar_type() == at::kLong || data.scalar_type() == at::kFloat ||
            data.scalar_type() == at::kDouble,
        "tqex::grouped_numeric_reduce expects int32, int64, float32, or float64 data");
    TORCH_CHECK(
        group_id.scalar_type() == at::kInt || group_id.scalar_type() == at::kLong,
        "tqex::grouped_numeric_reduce expects int32 or int64 group ids");
    TORCH_CHECK(reduce == "sum" || reduce == "min" || reduce == "max",
                "tqex::grouped_numeric_reduce expects reduce to be one of sum, min, or max");

    auto result = at::zeros({group_num}, data.options());
    if (data.numel() == 0) {
        return result;
    }

    auto groups = group_id.scalar_type() == at::kLong ? group_id : group_id.to(at::kLong);
    if (reduce == "sum") {
        result.scatter_add_(0, groups, data);
    } else {
        result.scatter_reduce_(0, groups, data, reduce, false);
    }
    return result;
}

at::Tensor string_minmax_representatives(const at::Tensor &encode, const at::Tensor &group_id,
                                         int64_t group_num, bool is_enum, bool is_min) {
    TORCH_CHECK(encode.dim() == 1, "tqex::string_minmax_representatives expects one-dimensional encodes");
    TORCH_CHECK(group_id.dim() == 1, "tqex::string_minmax_representatives expects one-dimensional group ids");
    TORCH_CHECK(encode.size(0) == group_id.size(0),
                "tqex::string_minmax_representatives encode and group lengths differ");
    TORCH_CHECK(encode.device() == group_id.device(),
                "tqex::string_minmax_representatives encode and groups devices differ");
    TORCH_CHECK(group_num >= 0, "tqex::string_minmax_representatives group count must be non-negative");
    if (group_num == 0) {
        return at::empty({0}, encode.options().dtype(at::kLong));
    }
    TORCH_CHECK(encode.numel() > 0, "tqex::string_minmax_representatives cannot reduce empty groups");

    auto encode64 = encode.to(at::kLong);
    auto groups = group_id.to(at::kLong);
    auto unique_result = at::_unique2(encode64, true, true, false);
    auto unique_codes = std::get<0>(unique_result);
    auto compact = std::get<1>(unique_result);
    auto code_count = unique_codes.numel();

    at::Tensor first;
    if (is_enum) {
        first = unique_codes;
    } else {
        first = at::full({code_count}, encode64.numel(), encode64.options());
        auto rows = at::arange(encode64.numel(), encode64.options());
        first.scatter_reduce_(0, compact, rows, "amin", false);
    }

    auto initial = is_min ? code_count : -1;
    auto reduced = at::full({group_num}, initial, encode64.options());
    reduced.scatter_reduce_(0, groups, compact, is_min ? "amin" : "amax", false);
    return at::index_select(first, 0, reduced);
}

} // namespace tqex

TORCH_LIBRARY(tqex, library) {
    library.def("filter_indices(Tensor mask) -> Tensor");
    library.def("filter_values(Tensor data, Tensor mask) -> Tensor");
    library.def("gather_rows(Tensor data, Tensor index) -> Tensor");
    library.def("count_distinct(Tensor data, Tensor group_id, int group_num) -> Tensor");
    library.def("grouped_numeric_reduce(Tensor data, Tensor group_id, int group_num, str reduce) -> Tensor");
    library.def(
        "string_minmax_representatives(Tensor encode, Tensor group_id, int group_num, bool is_enum, bool is_min) "
        "-> Tensor");
}

TORCH_LIBRARY_IMPL(tqex, CompositeExplicitAutograd, library) {
    library.impl("filter_indices", TORCH_FN(tqex::filter_indices));
    library.impl("filter_values", TORCH_FN(tqex::filter_values));
    library.impl("gather_rows", TORCH_FN(tqex::gather_rows));
    library.impl("count_distinct", TORCH_FN(tqex::count_distinct));
    library.impl("grouped_numeric_reduce", TORCH_FN(tqex::grouped_numeric_reduce));
    library.impl("string_minmax_representatives", TORCH_FN(tqex::string_minmax_representatives));
}
