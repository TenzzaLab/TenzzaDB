# SPDX-License-Identifier: Apache-2.0
# Modular build drop-in for Single-Pass GPU ARG_MIN/ARG_MAX Ordered DISTINCT ON
# execution (`ops_distinct_on_argmax.cpp`, strict -std=c++11).
list(APPEND EXTENSION_SOURCES
    src/executor/ops_distinct_on_argmax.cpp
)
