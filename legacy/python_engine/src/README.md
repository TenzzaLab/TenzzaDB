# Source Layout

The detailed architecture and SQL entrypoint live in the top-level documentation:

- [Architecture overview](../docs/architecture.md)
- [SQL interface guide](../docs/sql-interface.md)

## Package map

- `storage/` - tables, columns, datatypes, and storage helpers
- `execution/operator/` - filter, projection, aggregate, and join operators
- `Query_Context/` - execution contexts and table loading
- `Metadata_Controller/` - database metadata and persistence
- `Reader/` - CSV and table import helpers
- `parser/` - legacy parser utilities kept for compatibility
- `planner/` - DuckDB bridge and plan execution

The source tree still contains older implementation notes in the operator and parser packages. Prefer the top-level docs for current behavior and benchmark entry points.
