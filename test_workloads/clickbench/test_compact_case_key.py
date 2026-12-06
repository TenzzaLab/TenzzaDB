"""Cross-check the shared HIP/host key normalization against SQL GROUP BY."""
from collections import Counter
import ctypes
from itertools import product
from pathlib import Path
import shutil
import sqlite3
import struct
import subprocess
import tempfile
import unittest


class CompactCaseKeys(unittest.TestCase):
    def test_conditional_group_identity(self):
        compiler = shutil.which('c++')
        if not compiler:
            self.skipTest('requires a C++ compiler')
        include = Path(__file__).resolve().parents[2] / 'native' / 'include'
        with tempfile.TemporaryDirectory() as tmp:
            dll = Path(tmp) / 'normalize.so'
            subprocess.run([compiler, '-std=c++17', '-fPIC', '-shared', '-I', str(include),
                            '-x', 'c++', '-', '-o', str(dll)], input='''
                #include "tqex_compact_case_key.hpp"
                extern "C" uint32_t encode(uint8_t *p, uint32_t size) {
                    if (!tqex_compact_case::valid_layout(p, size)) return 0;
                    tqex_compact_case::normalize(p, size);
                    return tqex_compact_case::read<uint32_t>(p);
                }''', text=True, check=True)
            lib = ctypes.CDLL(str(dll))
            encode = lib.encode
            encode.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            encode.restype = ctypes.c_uint32
            sql = sqlite3.connect(':memory:')
            try:
                sql.execute('create table t(a integer,b integer,c integer,d blob,s blob)')
                groups = Counter()
                strings = [None, b'', b'x', b'x\0', b'x\0y', b'a' * 500 + b'x', b'a' * 500 + b'y']
                for a,b,c,d,s in product([None,0,1], [None,0,-1], [None,0,2**63-1], strings, strings):
                    sql.execute('insert into t values (?,?,?,?,?)', (a,b,c,d,s))
                    flags = sum((v is not None) << i for i,v in enumerate((a,b,c,d,s)))
                    raw = struct.pack('=IBHIqqq', 0, 3, flags, len(d or b''),
                                      *[n if n is not None else -777 for n in (a,b,c)]) + (d or b'') + (s or b'')
                    buf = ctypes.create_string_buffer(raw)
                    size = encode(buf, len(raw))
                    self.assertGreaterEqual(size, 35)
                    groups[buf.raw[:size]] += 1
                decoded = {}
                for key, count in groups.items():
                    size,n,flags,dlen,*nums = struct.unpack_from('=IBHIqqq', key)
                    self.assertEqual((size,n), (len(key),3))
                    identity = (*[x if flags & 1<<i else None for i,x in enumerate(nums)],
                                key[35:35+dlen] if flags & 8 else None,
                                key[35+dlen:] if flags & 16 else None)
                    self.assertNotIn(identity, decoded)
                    decoded[identity] = count
                oracle = sql.execute("select a,b,c,d,case when a=0 and b=0 then s else x'' end,count(*) "
                                     'from t group by 1,2,3,4,5')
                self.assertEqual(decoded, {tuple(row[:-1]): row[-1] for row in oracle})
            finally:
                sql.close()
