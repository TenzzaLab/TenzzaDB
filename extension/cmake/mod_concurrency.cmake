# SPDX-License-Identifier: Apache-2.0
# M3.3 Concurrency, Cancellation Bridge & Fast Pinned D2H Result Emitter.
list(
  APPEND
  EXTENSION_SOURCES
  src/executor/cancel_bridge.cpp
  src/abi/result_emit.cpp)
