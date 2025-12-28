#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>
#include <string.h>


static double now_sec() {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec*1e-9;
}

static int cmp_uint32(const void *pa, const void *pb) {
    uint32_t a = *(const uint32_t*)pa;
    uint32_t b = *(const uint32_t*)pb;
    return (a < b) ? -1 : (a > b) ? 1 : 0;
}

int main(int argc, char **argv) {
    double strt = now_sec();
    if (argc < 2) { fprintf(stderr,"Usage: %s <N_pow2>\n", argv[0]); return 1; }
    size_t N = (size_t)strtoull(argv[1], NULL, 10);
    uint32_t *a = malloc(sizeof(uint32_t)*N);
    if (!a) { perror("malloc"); return 1; }
    srand(12345);
    for (size_t i=0;i<N;i++) a[i] = (uint32_t)rand();
    
    qsort(a, N, sizeof(uint32_t), cmp_uint32);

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
    printf("CPU time: %.6f s\n", endd - strt);
    
    return 0;
}

