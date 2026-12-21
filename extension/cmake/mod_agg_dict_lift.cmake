# SPDX-License-Identifier: Apache-2.0
# Modular build drop-in for dictionary-as-integer group-key lifting
# (`ops_agg_dict_lift.cpp`, strict -std=c++11).

list(
  APPEND
  EXTENSION_SOURCES
  src/executor/ops_agg_dict_lift.cpp)
