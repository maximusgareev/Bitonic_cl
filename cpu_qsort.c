#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>
#include <string.h>
#include <omp.h>

static double now_sec() {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec*1e-9;
}

static inline void insertion_sort(uint32_t *a, size_t n) {
    for (size_t i=1;i<n;i++){
        uint32_t v=a[i]; size_t j=i;
        while (j && a[j-1]>v) { a[j]=a[j-1]; j--; }
        a[j]=v;
    }
}

static int cmp_uint32(const void *pa, const void *pb) {
    uint32_t a = *(const uint32_t*)pa;
    uint32_t b = *(const uint32_t*)pb;
    return (a < b) ? -1 : (a > b) ? 1 : 0;
}

void parallel_quicksort(uint32_t *a, size_t n, int depth) {
    const size_t threshold = 1024; 
    if (n <= threshold) { insertion_sort(a, n); return; }
    if (depth <= 0) {
        qsort(a, n, sizeof(uint32_t), cmp_uint32);
        return;
    }
    uint32_t pivot = a[n/2];
    size_t i=0, j=n-1;
    while (i <= j) {
        while (a[i] < pivot) i++;
        while (a[j] > pivot) j--;
        if (i <= j) { uint32_t t=a[i]; a[i]=a[j]; a[j]=t; i++; j--;}
    }
    #pragma omp task if (i > 1)
    parallel_quicksort(a, i, depth-1);
    #pragma omp task if (n-i > 1)
    parallel_quicksort(a+i, n-i, depth-1);
    #pragma omp taskwait
}

int main(int argc, char **argv) {
    double strt = now_sec();
    if (argc < 2) { fprintf(stderr,"Usage: %s <N_pow2>\n", argv[0]); return 1; }
    size_t N = (size_t)strtoull(argv[1], NULL, 10);
    uint32_t *a = malloc(sizeof(uint32_t)*N);

    if (!a) { perror("malloc"); return 1; }
    srand(12345);
    for (size_t i=0;i<N;i++) a[i] =  (uint32_t)rand();
    
    #pragma omp parallel
    {
        #pragma omp single nowait
        parallel_quicksort(a, N, 40);
    }

    int ok = 1;
    for (size_t i=1;i<N;i++){ 
        if (a[i-1] > a[i]) { 
            ok = 0; 
            break; 
        } 
    }
    fprintf(stdout, "Verification: %s\n", ok ? "OK" : "FAILED");
    free(a);
    
    double endd = now_sec();
    printf("CPU quick time: %.6f s\n", endd - strt);
    
    return 0;
}

