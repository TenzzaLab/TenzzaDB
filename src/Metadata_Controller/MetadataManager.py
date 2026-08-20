import os
import json
import pickle
import time
from typing import Optional, Dict
import config
from src.parser.table_parser import parse_column_data
from src.Reader.chunked_table_reader import chunk_read_table_from_disk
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

        db_dir = self._get_db_dir(database_name)
        return os.path.exists(db_dir)

    def create_database(self, database_name: str,  description: str = "") -> bool:
        database_name = database_name.upper()
        """
        Create a new database (creates database directory + writes db_meta.json)
        
        Args:
            database_name (str): Unique name of the database (no / or \\ allowed)
            storage_path (str): Physical storage path of the database (e.g., /root/data/tpch)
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
        os.makedirs(db_dir)
        os.makedirs(storage_path)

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
            # 1. Delete all table storage files (.tt files)
            storage_path = db_meta.get('storage_path')
            if storage_path and os.path.exists(storage_path):
                deleted_tables = []
                for table_name in tables:
                    table_file = os.path.join(storage_path, f'{table_name}.tt')
                    if os.path.exists(table_file):
                        os.remove(table_file)
                        deleted_tables.append(table_name)
                        print(f" [SUCCESS] Deleted table storage: {table_name}.tt")
                
                if deleted_tables:
                    print(f" [SUCCESS] Deleted {len(deleted_tables)} table storage files")
                else:
                    print(f" [INFO] No table storage files found to delete")
            
            # 2. Delete table metadata files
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
            
            # 3. Delete database storage directory
            if storage_path and os.path.exists(storage_path):
                try:
                    os.rmdir(storage_path)
                    print(f" [SUCCESS] Deleted database storage directory: {storage_path}")
                except OSError as e:
                    print(f" [WARNING] Could not remove storage directory: {e}")
            
            # 4. Delete database metadata file
            if os.path.exists(db_meta_path):
                os.remove(db_meta_path)
                print(f" [SUCCESS] Deleted database metadata: {db_meta_path}")
            
            # 5. Delete database directory
            db_dir = self._get_db_dir(database_name)
            if os.path.exists(db_dir):
                try:
                    os.rmdir(db_dir)
                    print(f" [SUCCESS] Deleted database directory: {db_dir}")
                except OSError as e:
                    print(f" [WARNING] Could not remove database directory: {e}")
            
            print(f" [SUCCESS] Database '{database_name}' dropped successfully")
            return True
            
        except Exception as e:
            print(f" [FAIL] Error dropping database '{database_name}': {str(e)}")
            return False

    def remove_database(self, database_name: str) -> bool:
        """
        Legacy method - use drop_database instead
        """
        print(f" [WARNING] remove_database is deprecated, use drop_database instead")
        return self.drop_database(database_name, force=True)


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

    def get_table_info(self, database_name: str, table_name: str) -> dict:
        """
        Retrieve the DDL statement of a specific table
        
        Args:
            database_name (str): Name of the database the table belongs to
            table_name (str): Name of the target table
        
        Returns:
            Optional[str]: DDL statement if found; None otherwise
        """
        table_meta_path = self._get_table_meta_path(database_name, table_name)
        table_meta = self._read_json(table_meta_path)

        return table_meta

    def load_table(self, database_name: str, table_name: str, input_file_path:str) -> bool:
        database_name = database_name.upper()
        table_name = table_name.upper()
        res_path = os.path.join(self.get_database_storage_path(database_name), f'{table_name}.tt')
        if os.path.exists(res_path):
            print('[FAIL] Table already exists')
            return False
        table_info = self.get_table_info(database_name, table_name)
        table = chunk_read_table_from_disk(input_file_path,column_names=table_info["column_names"],
                                   column_types=table_info["column_types"])
        with open(res_path,'wb') as f:
            pickle.dump(table,f)

        print(f'[SUCCESS] Table {database_name}.{table_name} loaded')
        return True


    def get_database_storage_path(self, database_name: str) -> Optional[str]:
        """
        Retrieve the physical storage path of a specific database
        
        Args:
            database_name (str): Name of the target database
        
        Returns:
            Optional[str]: Physical storage path if found; None otherwise
        """
        db_meta_path = self._get_db_meta_path(database_name)
        db_meta = self._read_json(db_meta_path)

        if db_meta and "storage_path" in db_meta:
            print(f"[GET] Physical path for database '{database_name}': {db_meta['storage_path']}")
            return db_meta["storage_path"]
        else:
            print(f" [FAIL] Metadata for database '{database_name}' not found")
            return None


    def list_databases(self) -> list:
        """
        List all existing databases (validated by presence of db_meta.json)
        
        Returns:
            list: List of database names (empty list if no databases exist)
        """
        databases = []
        for item in os.listdir(self.root_dir):
            item_path = os.path.join(self.root_dir, item)
            # Only count directories that contain db_meta.json (avoid invalid folders)
            if os.path.isdir(item_path) and os.path.exists(os.path.join(item_path, "db_meta.json")):
                databases.append(item)
        
        if databases:
            print(f" [FAIL] Currently existing databases: {databases}")
        else:
            print(" [FAIL] No databases exist yet")
        return databases

    def list_tables(self, database_name: str) -> list:
        """
        List all tables in a specific database
        
        Args:
            database_name (str): Name of the target database
        
        Returns:
            list: List of table names (empty list if no tables or database not found)
        """
        database_name = database_name.upper()
        table_dir = self._get_table_dir(database_name)
        if not os.path.exists(table_dir):
            print(f" [FAIL] Database '{database_name}' does not exist or has no table directory")
            return []

        # Collect all .json files (table names = filenames without .json suffix)
        tables = []
        for item in os.listdir(table_dir):
            if item.endswith(".json"):
                table_name = item[:-5]  # Remove ".json" extension
                tables.append(table_name)

        return tables


# ------------------------------ Usage# Example Usage
# ------------------------------
if __name__ == "__main__":
    # 1. Initialize metadata manager (uses default root directory "metadata_root")
    meta_manager = MetadataManager()

    # 2. Create a new database (name: tpch, physical path: /root/data/tpch)
    meta_manager.create_database(
        database_name="tpch",
        storage_path="/root/data/tpch",
        description="TPC-H benchmark database (contains customer, order tables)"
    )

    # 3. Create "customer" table in "tpch" database
    customer_ddl = """
    CREATE TABLE customer (
        c_custkey INT PRIMARY KEY,
        c_name STRING NOT NULL,
        c_address STRING,
        c_nationkey INT,
        c_phone STRING,
        c_acctbal DECIMAL(15,2),
        c_mktsegment STRING,
        c_comment STRING
    )
    """
    meta_manager.create_table(
        database_name="tpch",
        table_name="customer",
        ddl=customer_ddl
    )

    # 4. Create "orders" table in "tpch" database
    orders_ddl = """
    CREATE TABLE orders (
        o_orderkey INT PRIMARY KEY,
        o_custkey INT,
        o_orderstatus CHAR(1),
        o_totalprice DECIMAL(15,2),
        o_orderdate DATE,
        o_orderpriority CHAR(15),
        o_clerk CHAR(15),
        o_shippriority INT,
        o_comment STRING,
        FOREIGN KEY (o_custkey) REFERENCES customer(c_custkey)
    )
    """
    meta_manager.create_table(
        database_name="tpch",
        table_name="orders",
        ddl=orders_ddl
    )

    # 5. Retrieve physical path of "tpch" database
    meta_manager.get_database_storage_path("tpch")

    # 6. Retrieve DDL of "tpch.customer" table
    customer_ddl_retrieved = meta_manager.get_table_ddl("tpch", "customer")
    if customer_ddl_retrieved:
        print(customer_ddl_retrieved)

    # 7. Update physical path of "tpch" database
    meta_manager.update_database_path("tpch", "/root/new_data/tpch")

    # 8. List all existing databases
    meta_manager.list_databases()

    # 9. List all tables in "tpch" database
    meta_manager.list_tables("tpch")
    