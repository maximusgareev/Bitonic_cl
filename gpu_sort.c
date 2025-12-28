#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

#ifdef __APPLE__
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif

#define DEFAULT_BLOCK 512u
#define DEFAULT_MERGE_WG 128u

static double now_sec() {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec*1e-9;
}

static void die(const char *msg, cl_int err) {
    fprintf(stderr, "ERROR: %s (err=%d)\n", msg, (int)err);
    exit(1);
}

static void print_build_log(cl_program program, cl_device_id device) {
    size_t log_size = 0;
    clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, NULL, &log_size);
    if (log_size > 1) {
        char *log = (char*)malloc(log_size+1);
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, log_size, log, NULL);
        log[log_size] = '\0';
        fprintf(stderr, "Build log:\n%s\n", log);
        free(log);
    }
}

char *read_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    size_t len = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = malloc(len + 1);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1, len, f) != len) { free(buf); fclose(f); return NULL; }
    buf[len] = '\0';
    if (out_len) *out_len = len;
    fclose(f);
    return buf;
}

int main(int argc, char **argv) {
    double strt = now_sec();
    
    size_t N = 1<<20;
    if (argc >= 2) N = (size_t)atoi(argv[1]);

    cl_int err;
    cl_uint num_platforms;
    err = clGetPlatformIDs(0, NULL, &num_platforms);
    if (err != CL_SUCCESS || num_platforms == 0) die("No OpenCL platform", err);
    cl_platform_id *platforms = malloc(sizeof(cl_platform_id)*num_platforms);
    clGetPlatformIDs(num_platforms, platforms, NULL);

    cl_platform_id chosen_platform = platforms[0];
    cl_device_id device = NULL;
    // поиск первого GPU (в случае ошибки используем CPU)
    for (cl_uint pi = 0; pi < num_platforms; ++pi) {
        cl_uint num_devices = 0;
        clGetDeviceIDs(platforms[pi], CL_DEVICE_TYPE_GPU, 0, NULL, &num_devices);
        if (num_devices > 0) {
            cl_device_id *devices = malloc(sizeof(cl_device_id)*num_devices);
            clGetDeviceIDs(platforms[pi], CL_DEVICE_TYPE_GPU, num_devices, devices, NULL);
            device = devices[0];
            chosen_platform = platforms[pi];
            free(devices);
            break;
        }
    }
    if (!device) {
        clGetDeviceIDs(chosen_platform, CL_DEVICE_TYPE_ALL, 1, &device, NULL);
    }

    char devname[256];
    clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(devname), devname, NULL);
    fprintf(stdout, "Using device: %s\n", devname);

    cl_context_properties props[] = {
        CL_CONTEXT_PLATFORM, (cl_context_properties)chosen_platform,
        0
    };

    cl_context ctx = clCreateContext(props, 1, &device, NULL, NULL, &err);
    if (err != CL_SUCCESS) die("clCreateContext failed", err);

    // делаем очередь из команд
    #if defined(CL_VERSION_2_0)
    cl_command_queue queue = clCreateCommandQueueWithProperties(ctx, device, (cl_queue_properties[]){CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0}, &err);
    #else
    cl_command_queue queue = clCreateCommandQueue(ctx, device, CL_QUEUE_PROFILING_ENABLE, &err);
    #endif
    if (err != CL_SUCCESS) die("clCreateCommandQueue failed", err);

    // запускаем cl программу
    size_t src_len;
    char *src = read_file("bitonic.cl", &src_len);
    if (!src) die("Failed to read bitonic.cl", -1);
    const char *sources[1] = { src };
    cl_program program = clCreateProgramWithSource(ctx, 1, sources, &src_len, &err);
    if (err != CL_SUCCESS) die("clCreateProgramWithSource", err);

    // передача BLOCK от хоста к сборке кернела
    char build_opts[128];
    snprintf(build_opts, sizeof(build_opts), "-DBLOCK=%u -DMERGE_WG_SIZE=%u -cl-fast-relaxed-math", (unsigned)DEFAULT_BLOCK, (unsigned)DEFAULT_MERGE_WG);

    err = clBuildProgram(program, 1, &device, build_opts, NULL, NULL);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "clBuildProgram failed: %d\n", err);
        print_build_log(program, device);
        die("Build error", err);
    }

    cl_kernel k_local = clCreateKernel(program, "local_bitonic_sort", &err);
    if (err != CL_SUCCESS) die("clCreateKernel local_bitonic_sort", err);
    cl_kernel k_merge = clCreateKernel(program, "merge_pairs", &err);
    if (err != CL_SUCCESS) die("clCreateKernel merge_pairs", err);

    // выделяем память для хоста (по возможности aligned_alloc)
    size_t bytes = N * sizeof(uint32_t);
    uint32_t *host_data = (uint32_t*)aligned_alloc(4096, bytes);
    if (!host_data) host_data = malloc(bytes);
    srand(12345);
    for (size_t i = 0; i < N; ++i) host_data[i] = (uint32_t)rand();

    // буферы устройств с помощью ALLOC_HOST_PTR для отображения/отмены отображения с нулевым копированием
    cl_mem buf_a = clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, bytes, NULL, &err);
    if (err != CL_SUCCESS) die("clCreateBuffer buf_a", err);
    cl_mem buf_b = clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, bytes, NULL, &err);
    if (err != CL_SUCCESS) die("clCreateBuffer buf_b", err);

    // сопоставим и скопируеи исходные данные в buf_a
    cl_event map_evt;
    uint32_t *mapped = (uint32_t*)clEnqueueMapBuffer(queue, buf_a, CL_TRUE, CL_MAP_WRITE, 0, bytes, 0, NULL, &map_evt, &err);
    if (err != CL_SUCCESS || !mapped) die("clEnqueueMapBuffer buf_a", err);
    memcpy(mapped, host_data, bytes);
    clEnqueueUnmapMemObject(queue, buf_a, mapped, 0, NULL, NULL);
    clFinish(queue);

    cl_event tev;

    // шаг 1: локально сортируем блоки
    const unsigned block_size = DEFAULT_BLOCK;
    size_t num_blocks = (N + block_size - 1) / block_size;
    size_t groups = num_blocks;
    size_t local_size =  (size_t) (block_size > 64 ? 64 : block_size);
    size_t global_size = groups * local_size;

    // ставим в очередь аргументы ядра 
    err  = clSetKernelArg(k_local, 0, sizeof(cl_mem), &buf_a);
    err |= clSetKernelArg(k_local, 1, sizeof(cl_uint), &((cl_uint){(cl_uint)N}));
    if (err != CL_SUCCESS) die("clSetKernelArg local", err);

    err = clEnqueueNDRangeKernel(queue, k_local, 1, NULL, &global_size, &local_size, 0, NULL, &tev);
    if (err != CL_SUCCESS) die("clEnqueueNDRangeKernel local", err);
    clWaitForEvents(1, &tev);
    clReleaseEvent(tev);

    // шаг 2: итеративное слияем
    cl_mem in_buf = buf_a;
    cl_mem out_buf = buf_b;

    size_t current_block = block_size;
    while (current_block < N) {
        // кол-во групп: одна группа объединяет два последовательных блока размером current_block
        size_t groups_merge = (N + current_block * 2 - 1) / (current_block * 2);

        size_t merge_local = (size_t) DEFAULT_MERGE_WG;
        size_t merge_global = groups_merge * merge_local;

        // задаем аргументы (вход, выход, размер массива и блока)
        err  = clSetKernelArg(k_merge, 0, sizeof(cl_mem), &in_buf);
        err |= clSetKernelArg(k_merge, 1, sizeof(cl_mem), &out_buf);
        cl_uint Nu = (cl_uint)N;
        cl_uint cb = (cl_uint)current_block;
        err |= clSetKernelArg(k_merge, 2, sizeof(cl_uint), &Nu);
        err |= clSetKernelArg(k_merge, 3, sizeof(cl_uint), &cb);
        if (err != CL_SUCCESS) die("clSetKernelArg merge", err);

        err = clEnqueueNDRangeKernel(queue, k_merge, 1, NULL, &merge_global, &merge_local, 0, NULL, &tev);
        if (err != CL_SUCCESS) die("clEnqueueNDRangeKernel merge", err);
        clWaitForEvents(1, &tev);
        clReleaseEvent(tev);

        // буфер подкачки (ping-pong)
        cl_mem tmp = in_buf; in_buf = out_buf; out_buf = tmp;
        current_block <<= 1;
    }

    // результат обратного считывания: map in_buf
    cl_event map_evt2;
    uint32_t *result = (uint32_t*)clEnqueueMapBuffer(queue, in_buf, CL_TRUE, CL_MAP_READ, 0, bytes, 0, NULL, &map_evt2, &err);
    if (err != CL_SUCCESS || !result) die("clEnqueueMapBuffer result", err);

    // проверка
    int ok = 1;
    for (size_t i=1;i<N;i++){ 
        if (result[i-1] > result[i]) { 
            ok = 0; 
            break; 
        } 
    }
    fprintf(stdout, "Verification: %s\n", ok ? "OK" : "FAILED");

    
    clEnqueueUnmapMemObject(queue, in_buf, result, 0, NULL, NULL);
    clFinish(queue);

    
    clReleaseMemObject(buf_a);
    clReleaseMemObject(buf_b);
    clReleaseKernel(k_local);
    clReleaseKernel(k_merge);
    clReleaseProgram(program);
    clReleaseCommandQueue(queue);
    clReleaseContext(ctx);

    free(src);
    free(host_data);
    free(platforms);

    double endd = now_sec();
    fprintf(stdout, "GPU time: %.6f s\n", endd - strt);

    return 0;
}
