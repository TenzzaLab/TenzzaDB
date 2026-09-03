import os
import json
import time
import shutil
from typing import Optional, Dict
import config
from src.ddl import parse_column_data

# Import the canonical manifest-addressed storage implementation.
try:
    from src.storage.io.columnar_storage import ColumnarStorage, get_storage
    COLUMNAR_AVAILABLE = True
except ImportError:
    COLUMNAR_AVAILABLE = False
    get_storage = None
    ColumnarStorage = None  # type: ignore
class MetadataManager:
    def __init__(self, root_dir: str = config.metadata_root):
        """
        Initialize the file-based metadata manager (creates root directory if not exists)
        
        Args:
            root_dir (str): Root directory for storing all metadata (default: "metadata_root" in current path)
        """
        self.root_dir = root_dir
        # Create root directory if it doesn't exist
        if not os.path.exists(self.root_dir):
            os.makedirs(self.root_dir)
            print(f" [SUCCESS] Metadata root directory created: {self.root_dir}")
        else:
            print(f" [SUCCESS] Init Metadata controller")

    def _get_db_dir(self, database_name: str) -> str:
        """
        Internal method: Get the directory path for a specific database
        
        Args:
            database_name (str): Name of the target database
        
        Returns:
            str: Full path to the database directory (root_dir/database_name)
        """
        return os.path.join(self.root_dir, database_name)

    def _get_db_meta_path(self, database_name: str) -> str:
        """
        Internal method: Get the file path for database metadata (db_meta.json)
        
        Args:
            database_name (str): Name of the target database
        
        Returns:
            str: Full path to the database metadata file
        """
        return os.path.join(self._get_db_dir(database_name), "db_meta.json")

    def _get_table_dir(self, database_name: str) -> str:
        """
        Internal method: Get the directory path for storing table metadata of a database
        
        Args:
            database_name (str): Name of the target database
        
        Returns:
            str: Full path to the table metadata directory (database_dir/tables)
        """
        return os.path.join(self._get_db_dir(database_name), "tables")

    def _get_table_meta_path(self, database_name: str, table_name: str) -> str:
        """
        Internal method: Get the file path for a specific table's metadata
        
        Args:
            database_name (str): Name of the database the table belongs to
            table_name (str): Name of the target table
        
        Returns:
            str: Full path to the table metadata file (table_dir/table_name.json)
        """
        return os.path.join(self._get_table_dir(database_name), f"{table_name}.json")

    def _read_json(self, file_path: str) -> Optional[Dict]:
        """
        Internal method: Read data from a JSON file and return as a dictionary
        
        Args:
            file_path (str): Full path to the JSON file
        
        Returns:
            Optional[Dict]: Parsed JSON data as dictionary if successful; None if file not found/format error
        """
        if not os.path.exists(file_path):
            print(f" [FAIL] File not found: {file_path}")
            return None
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except json.JSONDecodeError:
            print(f" [FAIL] Invalid JSON format: {file_path}")
            return None
        except Exception as e:
            print(f" [FAIL] Failed to read file {file_path}: {str(e)}")
            return None

    def _write_json(self, file_path: str, data: Dict) -> bool:
        """
        Internal method: Write dictionary data to a JSON file
        
        Args:
            file_path (str): Full path to the target JSON file
            data (Dict): Data to be written (must be JSON-serializable)
        
        Returns:
            bool: True if write successful; False otherwise
        """
        # Create parent directory if it doesn't exist (e.g., tables directory)
        parent_dir = os.path.dirname(file_path)
        if not os.path.exists(parent_dir):
            os.makedirs(parent_dir)
        try:
            with open(file_path, "w", encoding="utf-8") as f:
                # Use indent=2 for human-readable formatting
                json.dump(data, f, ensure_ascii=False, indent=2)
            return True
        except Exception as e:
            print(f" [FAIL] Failed to write file {file_path}: {str(e)}")
            return False

    def exists_database(self, database_name: str) -> bool:
        database_name = database_name.upper()
        if "/" in database_name or "\\" in database_name:
            print(f" [FAIL] Invalid database name '{database_name}': Contains / or \\")
            return False

        # Check both directory and metadata file existence
        db_dir = self._get_db_dir(database_name)
        db_meta_path = self._get_db_meta_path(database_name)
        return os.path.exists(db_dir) and os.path.exists(db_meta_path)

    def create_database(self, database_name: str,  description: str = "") -> bool:
        database_name = database_name.upper()
        """
        Create a new database (creates database directory + writes db_meta.json)
        
        Args:
            database_name (str): Unique name of the database (no / or \\ allowed)
            storage_path (str): Physical storage path of the database (e.g., /data/json)
            description (str): Optional description of the database
        
        Returns:
            bool: True if creation successful; False otherwise
        """
        # Validate database name (prevent path traversal)
        if self.exists_database(database_name):
            print(f" [FAIL] Database '{database_name}' already exists ")
            return False

        db_dir = self._get_db_dir(database_name)
        db_meta_path = self._get_db_meta_path(database_name)

        storage_path = os.path.join(config.storage_root, database_name)

        # Construct database metadata
        current_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        db_meta = {
            "database_name": database_name,
            "storage_path": storage_path,
            "create_time": current_time,
            "description": description,
            "last_update_time": current_time
        }

        # Create database directory and write metadata
        os.makedirs(db_dir, exist_ok=True)
        # storage_path 可能已由外部准备好（例如手动拷贝/挂载的 columnar 数据目录）
        os.makedirs(storage_path, exist_ok=True)

        if self._write_json(db_meta_path, db_meta):
            print(f" [SUCCESS] Database '{database_name}' created successfully")
            print(f"   - Metadata directory: {db_dir}")
            print(f"   - Physical storage path: {storage_path}")
            return True
        else:
            # Rollback: Delete empty directory if metadata write fails
            os.rmdir(db_dir)
            print(f" [FAIL] Failed to create database '{database_name}' (metadata write failed)")
            return False

    def drop_database(self, database_name: str, force: bool = False) -> bool:
        """
        Drop a database and all its tables, including metadata and storage files
        
        Args:
            database_name (str): Name of the database to drop
            force (bool): If True, skip confirmation prompt
            
        Returns:
            bool: True if drop successful; False otherwise
        """
        database_name = database_name.upper()
        
        # Check if database exists
        if not self.exists_database(database_name):
            print(f" [FAIL] Database '{database_name}' does not exist")
            return False
        
        # Get database info
        db_meta_path = self._get_db_meta_path(database_name)
        db_meta = self._read_json(db_meta_path)
        if not db_meta:
            print(f" [FAIL] Cannot read metadata for database '{database_name}'")
            return False
        
        # List all tables in the database
        tables = self.list_tables(database_name)
        
        # Confirmation prompt (unless force=True)
        if not force:

            print(f"\n [WARNING] You are about to drop database '{database_name}'")
            print(f"   - Database metadata: {self._get_db_dir(database_name)}")
            print(f"   - Storage path: {db_meta.get('storage_path', 'Unknown')}")
            print(f"   - Tables to be deleted: {tables if tables else 'None'}")
            
            confirm = input("\n Are you sure you want to proceed? (yes/no): ").strip().lower()
            if confirm not in ['yes', 'y']:
                print(f" [CANCELLED] Database drop cancelled by user")
                return False
        
        try:
            storage_path = db_meta.get('storage_path')
            # 1. Delete table metadata files
            table_dir = self._get_table_dir(database_name)
            if os.path.exists(table_dir):
                deleted_metadata = []
                for table_name in tables:
                    table_meta_file = os.path.join(table_dir, f'{table_name}.json')
                    if os.path.exists(table_meta_file):
                        os.remove(table_meta_file)
                        deleted_metadata.append(table_name)
                        print(f" [SUCCESS] Deleted table metadata: {table_name}.json")
                
                # Remove tables directory if empty
                try:
                    os.rmdir(table_dir)
                    print(f" [SUCCESS] Removed tables metadata directory")
                except OSError:
                    print(f" [WARNING] Tables directory not empty, keeping it")
            
            # 2. Delete database storage directory (recursively for columnar storage)
            if isinstance(storage_path, str) and os.path.exists(storage_path):
                try:
                    shutil.rmtree(storage_path)
                    print(f" [SUCCESS] Deleted database storage directory: {storage_path}")
                except OSError as e:
                    print(f" [WARNING] Could not remove storage directory: {e}")
            
            # 3. Delete database metadata file
            if os.path.exists(db_meta_path):
                os.remove(db_meta_path)
                print(f" [SUCCESS] Deleted database metadata: {db_meta_path}")

            # 4. Delete database metadata directory (recursively)
            db_dir = self._get_db_dir(database_name)
            if os.path.exists(db_dir):
                try:
                    # Use shutil.rmtree to handle any remaining files/subdirectories
                    shutil.rmtree(db_dir)
                    print(f" [SUCCESS] Deleted database directory: {db_dir}")
                except OSError as e:
                    print(f" [WARNING] Could not remove database directory: {e}")
            
            print(f" [SUCCESS] Database '{database_name}' dropped successfully")
            return True
            
        except Exception as e:
            print(f" [FAIL] Error dropping database '{database_name}': {str(e)}")
            return False

    def create_table_using_DDL(self, database_name: str, ddl: str) -> bool:
        """
        Create a new table metadata entry for a specific database
        
        Args:
            database_name (str): Name of the parent database (must exist)
            table_name (str): Unique name of the table (no /, \\, or . allowed)
            ddl (str): DDL statement for table creation (e.g., CREATE TABLE user(id INT))
        
        Returns:
            bool: True if creation successful; False otherwise
        """
        database_name = database_name.upper()
        table_name, column_names, column_types, nullable = parse_column_data(ddl)

        # Validate table name
        invalid_chars = ["/", "\\", "."]
        if any(char in table_name for char in invalid_chars):
            print(f" [FAIL] Invalid table name '{table_name}': Contains /, \\, or .")
            return False

        # Check if parent database exists
        db_dir = self._get_db_dir(database_name)
        if not os.path.exists(db_dir):
            print(f" [FAIL] Database '{database_name}' does not exist; cannot create table")
            return False

        table_meta_path = self._get_table_meta_path(database_name, table_name)

        # Check if table already exists
        if os.path.exists(table_meta_path):
            print(f" [FAIL] Table '{table_name}' already exists in database '{database_name}'")
            return False


        # Construct table metadata
        current_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        table_meta = {
            "table_name": table_name.upper(),
            "database_name": database_name,
            "storage_path": db_dir,
            "ddl": ddl.strip(),  # Remove leading/trailing whitespace from DDL
            "create_time": current_time,
            "last_update_time": current_time,
            "column_names": column_names,
            "column_types": column_types,
            "nullable": nullable
        }

        # Write table metadata to file
        if self._write_json(table_meta_path, table_meta):
            print(f" [SUCCESS] Table '{database_name}.{table_name}' created successfully")
            return True
        else:
            print(f" [FAIL] Failed to create table '{database_name}.{table_name}'")
            return False

    def get_table_info(self, database_name: str, table_name: str) -> Optional[Dict]:
        """Retrieve the table metadata dict for a specific table."""
        table_meta_path = self._get_table_meta_path(database_name, table_name)
        table_meta = self._read_json(table_meta_path)
        return table_meta

    def load_table(self, database_name: str, table_name: str, input_file_path: str) -> bool:
        """Load a scalar-plus-JSON table through the unified streaming Init.

        The schema must contain at least one JSON column and may contain any
        number of supported scalar columns. This is the only Init path.
        """
        database_name = database_name.upper()
        table_name = table_name.upper()
        storage_path = self.get_database_storage_path(database_name)
        if not storage_path:
            raise RuntimeError(f"Cannot resolve storage path for database '{database_name}'")

        table_dir = os.path.join(storage_path, table_name)
        manifest_path = os.path.join(table_dir, '_manifest.json')
        if os.path.exists(manifest_path):
            raise RuntimeError(f'Table {table_name} already exists')

        table_info = self.get_table_info(database_name, table_name)
        if not table_info:
            raise RuntimeError(f"Table metadata not found for {database_name}.{table_name}")

        json_columns = [
            name for name, dtype in zip(
                table_info["column_names"], table_info["column_types"])
            if str(dtype).upper() == 'JSON'
        ]
        if not json_columns:
            raise RuntimeError(
                'Streaming Init requires at least one JSON column; '
                f'Table {table_name} has JSON columns: {json_columns}'
            )

        if not COLUMNAR_AVAILABLE:
            raise RuntimeError('Columnar storage backend is unavailable.')

        from src.init.streaming import stream_table_to_storage
        columnar_storage = get_storage(storage_path)
        materialized_paths = {
            path.strip()
            for path in os.getenv('TCR_JSON_MATERIALIZED_PATHS', '').split(',')
            if path.strip()
        }
        stream_table_to_storage(
            input_path=input_file_path,
            storage=columnar_storage,
            table_name=table_name,
            column_names=table_info["column_names"],
            column_types=table_info["column_types"],
            device='cpu',
            materialized_paths=materialized_paths,
        )
        print(f'[SUCCESS] Table {database_name}.{table_name} loaded (streamed columnar storage)')
        return True


    def get_database_storage_path(self, database_name: str) -> Optional[str]:
        """
        Retrieve the physical storage path of a specific database.

        NOTE:
        - 早期版本会把 storage_path 写死成相对路径(如 storage/JSON_TEST)，但运行时实际数据可能在
          config.storage_root 下（如 storage/JSON_TEST）。
        - 为避免 metadata 与真实数据脱节，这里优先使用 config.storage_root/<DB>（如果存在）。
        """
        database_name = database_name.upper()

        # Preferred runtime storage path
        preferred = os.path.join(config.storage_root, database_name)
        if os.path.exists(preferred):
            # 如果 metadata 里记录不同，尽量修正（不影响并发：写失败也无妨）
            db_meta_path = self._get_db_meta_path(database_name)
            db_meta = self._read_json(db_meta_path) or {}
            if db_meta.get('storage_path') != preferred:
                db_meta['database_name'] = database_name
                db_meta['storage_path'] = preferred
                db_meta['last_update_time'] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
                try:
                    self._write_json(db_meta_path, db_meta)
                except Exception:
                    pass
            print(f"[GET] Physical path for database '{database_name}': {preferred}")
            return preferred

        # Fallback to metadata
        db_meta_path = self._get_db_meta_path(database_name)
        db_meta = self._read_json(db_meta_path)

        if db_meta and "storage_path" in db_meta:
            print(f"[GET] Physical path for database '{database_name}': {db_meta['storage_path']}")
            return db_meta["storage_path"]
        else:
            print(f" [FAIL] Metadata for database '{database_name}' not found")
            return None


    def list_tables(self, database_name: str) -> list:
        """List all tables in a specific database.

        Priority:
        1) metadata/<DB>/tables/*.json (schema registry)
        2) storage_path directory scanning (columnar table directories)

        Return: union(metadata_tables, storage_tables)
        """
        database_name = database_name.upper()

        inferred = set()

        # 1) metadata-based listing
        table_dir = self._get_table_dir(database_name)
        if os.path.exists(table_dir):
            for item in os.listdir(table_dir):
                if item.endswith('.json'):
                    inferred.add(item[:-5].upper())

        # 2) storage-based listing
        storage_path = self.get_database_storage_path(database_name)
        if storage_path and os.path.exists(storage_path):
            try:
                for item in os.listdir(storage_path):
                    # columnar storage directory (heuristic: directory name is table name)
                    item_path = os.path.join(storage_path, item)
                    if os.path.isdir(item_path) and not item.startswith('.'):
                        inferred.add(item.upper())
            except Exception:
                pass

        return sorted(inferred)
