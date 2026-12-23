# SPDX-License-Identifier: Apache-2.0
# Modular build drop-in for algebraic residual SEMI/ANTI/MARK extremal reduction,
# build-tuple deduplication, and disjunctive OR equi-join decomposition
# (`ops_join_residual_rewrite.cpp`, strict -std=c++11).
list(APPEND EXTENSION_SOURCES
    src/executor/ops_join_residual_rewrite.cpp
)
