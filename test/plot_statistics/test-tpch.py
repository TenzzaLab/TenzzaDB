
import pandas as pd
import numpy as np
path = '/Users/zhanghaitao/Downloads/tpch-dbgen-master/sf1/lineitem.tbl'
df = pd.read_csv(path, delimiter='|', header=None)
series = df[0].values
# pd.to_pickle(series, 'lineitem.pkl')

unique_val,counts = np.unique(series, return_counts=True)
_,cc = np.unique(counts, return_counts=True)
print(cc)