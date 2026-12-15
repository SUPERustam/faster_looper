hdr=/tmp/b9c7/flash-2.8.3
mkdir -p "$hdr"
for f in flash.h namespace_config.h; do
 if [ ! -f "$hdr/$f" ]; then
    curl -fsSL "https://raw.githubusercontent.com/Dao-AILab/flash-attention/v2.8.3/csrc/flash_attn/src/$f" -o "$hdr/$f"
 fi
done
echo "8aff12bf7cab089990eb4a0b87349df8445c04515b7e64a47a934e7478fb2130  $hdr/flash.h" | sha256sum -c
echo "2f50a22748285224426a7d374715fc63123ad4b4153e1f46b455a87a8a07f4a5  $hdr/namespace_config.h" | sha256sum -c
root=/opt/conda/lib/python3.12/site-packages
cp *.cpp buildsib.sh "$OUT/"
time g++ -O3 -fPIC -shared -std=c++17 -I"$hdr" -I"$root/torch/include" -I/usr/local/cuda/include sibling.cpp "$root"/flash_attn_2_cuda*.so -L/usr/local/cuda/lib64 -lcudart -o /tmp/b9c7/$(cat round)_sib.so
