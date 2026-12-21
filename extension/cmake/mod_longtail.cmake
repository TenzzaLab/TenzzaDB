set(_tenzza_longtail_sources
  src/abi/m6_longtail_loader.cpp
  src/executor/ops_m6_longtail.cpp)
list(APPEND TENZZA_EXTENSION_SOURCES ${_tenzza_longtail_sources})
list(APPEND EXTENSION_SOURCES ${_tenzza_longtail_sources})
unset(_tenzza_longtail_sources)
