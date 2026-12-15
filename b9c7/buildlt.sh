ltroot=/opt/conda/lib/python3.12/site-packages/nvidia/cublas
cp buildlt.sh "$OUT/"
time g++ -O3 -fPIC -shared -std=c++17 -I"$ltroot/include" -I/usr/local/cuda/include columns.cpp "$ltroot/lib/libcublasLt.so.12" -o /tmp/b9c7/$(cat round)_lt.so
