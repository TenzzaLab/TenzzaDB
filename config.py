import os

mode = 'New'
parallel = False

# Anchor all paths to test_workloads/TPCH so behavior no longer depends on the CWD.
_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
metadata_root = os.path.join(_REPO_ROOT, 'test_workloads', 'TPCH', 'metadata')
storage_root = os.path.join(_REPO_ROOT, 'test_workloads', 'TPCH', 'storage')

master_device = 'cuda:0'
device_list = ['cuda:0', 'cuda:0']
# ablation tests
disable_agg_opt = False
disable_join_opt = False
