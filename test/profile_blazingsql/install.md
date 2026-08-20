requirement:
+ cuda11.0
+ python3.8


```bash
conda install https://anaconda.org/rapidsai/ucx/1.9.0+gcd9efd3/download/linux-64/ucx-1.9.0+gcd9efd3-cuda11.0_0.tar.bz2 -y
```
```bash
mamba install -c blazingsql -c rapidsai -c nvidia -c conda-forge     blazingsql=21.8.2     ucx-py=0.21     ucx=1.9.0     python=3.8     cudatoolkit=11.0