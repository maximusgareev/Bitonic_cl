#!/bin/bash

make

echo "=== Sort Benchmark ==="
echo ""
echo ""
echo "=== Running benchmarks ==="
echo ""

SIZES=(65536 1048576 16777216 33554432 67108864)

for size in "${SIZES[@]}"; do
    echo "N =" $size 2>&1
    echo ""
    echo ""
    echo "=== CPU Sort quick ==="
    ./cpu_qsort $size 2>&1
    echo ""
    sleep 5s
    echo "=== GPU Sort ==="
    ./gpu_sort $size 2>&1
    echo ""
    sleep 5s
    echo "=== CPU Sort ==="
    ./cpu_sort $size 2>&1
    echo ""
    echo ""
done

