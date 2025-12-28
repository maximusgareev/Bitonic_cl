CC = gcc
CFLAGS = -O3 -std=c11 -march=native
LDFLAGS = -lOpenCL

all: gpu_sort cpu_qsort cpu_sort

gpu_sort: gpu_sort.c bitonic.cl
	$(CC) $(CFLAGS) gpu_sort.c $(LDFLAGS) -o gpu_sort

cpu_qsort: cpu_qsort.c
	$(CC) $(CFLAGS) cpu_qsort.c -fopenmp -o cpu_qsort

cpu_sort: cpu_sort.c
	$(CC) $(CFLAGS) cpu_sort.c -fopenmp -o cpu_sort

clean:
	rm -f gpu_sort cpu_qsort cpu_sort

