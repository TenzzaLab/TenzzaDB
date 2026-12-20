# SPDX-License-Identifier: Apache-2.0
list(APPEND _tenzza_mod_gpu_sources
    storage/tzdb_codec_workspace.hip
    storage/tzdb_encode_fixed.hip
    storage/tzdb_encode_varchar.hip
    storage/tzdb_decode_fixed.hip
    storage/tzdb_decode_varchar.hip
    storage/tzdb_decode_varchar_async.hip
    storage/tzdb_decode_cpu_ref.hip
    storage/column_store_registry.hip
    storage/column_store_dict_builder.hip
    storage/column_store_local_dict_weights.hip
    storage/fixed_comp_upload.hip
    storage/fixed_comp_tzdb_upload.hip
    storage/fixed_comp_unpack.hip
    storage/fixed_comp_agg_helpers.hip
    storage/varchar_native_upload.hip
    storage/varchar_native_tzdb_upload.hip)
