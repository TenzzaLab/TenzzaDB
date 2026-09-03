"""Table context: lightweight table container and storage-backed context manager."""

import os

from src.catalog import MetadataManager
import config

# Import the canonical manifest-addressed storage implementation.
try:
    from src.storage.io.columnar_storage import get_storage
    COLUMNAR_AVAILABLE = True
except ImportError:
    COLUMNAR_AVAILABLE = False
    get_storage = None


class DB_Context:
    """Container for tables loaded into a single device.

    Attributes:
        dict (dict): name -> Table
        device (str): device id (e.g. 'cuda:0')
    """

    def __init__(self, device, table_names, table_list, parallel=False):
        self.dict = {}
        for table_name, table in zip(table_names, table_list):
            self.dict[table_name] = table
        self.device = device
        self.parallel = parallel

    def get_table_by_name(self, name):
        name = name.upper()
        return self.dict[name]

    def drop_table_by_name(self, name):
        del self.dict[name]

    def update_table(self, name, new_table):
        self.dict[name] = new_table


class Table_Manager:
    """Table manager for database operations.

    Handles table loading from columnar storage and context creation
    from compiled physical query plans.
    """

    def __init__(self, db: str):
        self.db = db
        self.metadata_controller = MetadataManager()
        self.dict = {}
        self.device = 'cpu'

        if not COLUMNAR_AVAILABLE:
            raise RuntimeError('Columnar storage backend is required but unavailable.')
        storage_path = self.metadata_controller.get_database_storage_path(db)
        self.columnar_storage = get_storage(storage_path)
        print(f'[COLUMNAR] Enabled for database {db}')

    def create_new_context_from_plan(
        self,
        plan,
        device,
        eager_string_columns=None,
        eager_string_paths=None,
    ):
        """Create a context from a compiled physical query plan.

        The plan carries explicit, operator-derived resource requirements, so
        this path does not rescan SQL text or infer requirements from query
        names.
        """
        table_name = str(plan.table_name).upper()
        available = {name.upper() for name in self.metadata_controller.list_tables(self.db)}
        if table_name not in available:
            raise KeyError(f"Table not found in database {self.db}: {table_name}")

        requirements = plan.requirement_maps()
        if os.getenv(
            "TCR_EXPERIMENT_FORCE_FULL_PATH_LOAD", ""
        ).strip().lower() in {"1", "true", "yes", "on"}:
            requirements = {
                "selected_columns": None,
                "json_paths": None,
                "array_metadata_paths": None,
                "variant_type_paths": None,
                "array_element_kinds": None,
                "string_literal_paths": None,
                "validity_only_columns": None,
                "validity_only_paths": None,
                "eager_string_paths": None,
            }
        elif os.getenv(
            "TCR_EXPERIMENT_FORCE_FULL_COMPONENT_LOAD", ""
        ).strip().lower() in {"1", "true", "yes", "on"}:
            # Preserve column/path pruning while disabling projection inside
            # each selected physical path. This experiment-only boundary
            # isolates path projection from component projection.
            requirements.update({
                "array_metadata_paths": None,
                "variant_type_paths": None,
                "array_element_kinds": None,
                "string_literal_paths": None,
                "validity_only_columns": None,
                "validity_only_paths": None,
                "eager_string_paths": None,
            })

        planned_eager_string_paths = requirements.pop(
            "eager_string_paths", None
        )
        if eager_string_paths is None:
            eager_string_paths = planned_eager_string_paths

        print('[LOG] Init context from physical query plan')
        loaded_table = self.columnar_storage.load_table(
            table_name=table_name,
            eager_string_columns=eager_string_columns,
            eager_string_paths=eager_string_paths,
            device=device,
            **requirements,
        )
        context = DB_Context(
            device=device,
            table_list=[loaded_table],
            table_names=[table_name],
        )
        print(f'[SUCCESS] Finish init context from plan([{table_name}])')
        return context
